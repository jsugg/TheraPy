"""Chromium's default capture producer: a track processor read in a worker.

Real browser, real `app.js`, real worker. The microphone is a 16 kHz WebAudio
source playing index ramps (-(base + 1), -(base + 2), ...), which survive
capture exactly, so every turn's wire PCM says which samples it kept. Each
request for the microphone gets its own track, as a device would.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Final, cast

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    PIN_WORKLET_CAPTURE,
    AppHarness,
)
from tests.suites.dom.ramp_microphone import WAIT_MS as _WAIT_MS
from tests.suites.dom.ramp_microphone import (
    ask_for_relay_clock,
    route_stallable_worker,
)
from tests.suites.dom.ramp_microphone import assert_whole_ramp as _assert_whole_ramp
from tests.suites.dom.ramp_microphone import go_live as _live
from tests.suites.dom.ramp_microphone import hold as _hold
from tests.suites.dom.ramp_microphone import open_ramp_microphone as _open
from tests.suites.dom.ramp_microphone import play as _play
from tests.suites.dom.ramp_microphone import reconnect_mid_turn as _reconnect_mid_turn
from tests.suites.dom.ramp_microphone import release as _release
from tests.suites.dom.ramp_microphone import wait_for_phase as _wait_for_phase
from tests.suites.dom.ramp_microphone import wire_turn_order as _turn_order
from tests.suites.dom.ramp_microphone import wire_turns as _turns
from tests.suites.dom.render_relay import RENDER_RELAY, ruled_render_turn
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _assert_sent_by_the_outbox,  # pyright: ignore[reportPrivateUsage]
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
    _retained_drafts,  # pyright: ignore[reportPrivateUsage]
    _spy_on_retained_drafts,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)
from tests.utils.page_waits import wait_for_async_predicate

pytestmark = pytest.mark.dom

STATIC: Final = Path(__file__).parents[3] / "src" / "therapy" / "server" / "static"
_EXACT_RAMP_CONTEXT = """(() => {
  const Platform = AudioContext;
  window.AudioContext = class extends Platform {
    constructor(options) { super({sampleRate: 16000, ...options}); }
  };
})();"""
_RAMP: Final = 8_000


def _ledger(app: AppHarness) -> dict[str, object]:
    return cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => ({
              workers: window.__captureLedger.workers,
              clones: window.__captureLedger.clones.map((clone) => clone.readyState),
            })"""
        ),
    )


def _attached_worker(app: AppHarness) -> dict[str, object]:
    """The one capture worker that was handed a microphone (others were standbys)."""
    workers = cast("list[dict[str, object]]", _ledger(app)["workers"])
    attached = [
        worker
        for worker in workers
        if any(
            "attach" in (command["cmd"], command["type"])
            for command in cast("list[dict[str, object]]", worker["commands"])
        )
    ]
    assert len(attached) == 1, workers
    return attached[0]


# Needs the track processor: asserts it is Chromium's default.
@pytest.mark.mstp
def test_chromium_captures_with_the_track_processor_by_default(app: AppHarness) -> None:
    _open(app)
    app.page.wait_for_function("() => captureStandbyGraph !== null", timeout=_WAIT_MS)
    descriptor = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => {
              const property = Object.getOwnPropertyDescriptor(window, "__therapyCaptureKind");
              window.__therapyCaptureKind = "worklet";
              return {
                kind: window.__therapyCaptureKind,
                settable: typeof property?.set === "function",
                standby: captureStandbyGraph?.kind ?? null,
              };
            }"""
        ),
    )
    assert descriptor == {"kind": "mstp", "settable": False, "standby": "mstp"}


# Every AudioContext the page constructs: its options, and whether it was closed
# before the task that made it ended (the next macrotask sees it closed).
_AUDIO_CONTEXT_LEDGER: Final = """
(() => {
  const Native = window.AudioContext;
  const ledger = [];
  window.__audioContexts = ledger;
  window.AudioContext = class extends Native {
    constructor(...args) {
      super(...args);
      const entry = { options: args[0] ?? null, closed: false, closedWithinTask: null };
      ledger.push(entry);
      this.__ledgerEntry = entry;
      setTimeout(() => { entry.closedWithinTask = entry.closed; }, 0);
    }
    close() {
      this.__ledgerEntry.closed = true;
      return super.close();
    }
  };
})();
"""


def _contexts_made_at_boot(app: AppHarness) -> list[dict[str, object]]:
    app.page.add_init_script(_AUDIO_CONTEXT_LEDGER)
    app.reopen()
    app.page.wait_for_function(
        "() => window.__audioContexts.every((entry) => entry.closedWithinTask !== null)"
    )
    return cast(
        "list[dict[str, object]]", app.page.evaluate("() => window.__audioContexts")
    )


# Needs the track processor: the boot prelaunch runs only when it is supported.
@pytest.mark.mstp
def test_boot_launches_the_audio_service_once_before_any_connect(
    app: AppHarness,
) -> None:
    """The first microphone request launches the browser's audio service; not on a connect.

    Left to the connect's getUserMedia, the launch held the offer answer behind it
    (AC-1 first connect, 77-372 ms at `55986e0`). Boot makes one context for it and
    closes it in the same task, before any connect.
    """
    contexts = _contexts_made_at_boot(app)

    assert app.page.evaluate("() => window.__therapyCaptureKind") == "mstp"
    assert app.offers == [], "a connect started during boot"
    assert [entry for entry in contexts if entry["closedWithinTask"]] == [
        {"options": None, "closed": True, "closedWithinTask": True}
    ], f"boot did not make exactly one audio context and close it at once: {contexts}"
    # The others are the 16 kHz contexts its capture graphs mark their frames in.
    assert all(
        entry["options"] == {"sampleRate": 16_000} for entry in contexts if not entry["closedWithinTask"]
    ), contexts


@pytest.mark.parametrize("producer", ["worklet_pinned", "track_processor_unsupported"])
def test_no_audio_service_prelaunch_without_the_track_processor(
    app: AppHarness, producer: str
) -> None:
    """The worklet producer's own context already launches the service at boot."""
    app.page.add_init_script(
        PIN_WORKLET_CAPTURE
        if producer == "worklet_pinned"
        else "window.MediaStreamTrackProcessor = undefined;"
    )
    contexts = _contexts_made_at_boot(app)

    assert app.page.evaluate("() => window.__therapyCaptureKind") == "worklet"
    assert [entry for entry in contexts if entry["closedWithinTask"]] == [], contexts


# Needs the track processor: `prelaunchAudioService` returns at once unless it is supported.
@pytest.mark.mstp
@pytest.mark.parametrize(
    "capturing",
    [
        "captureArmRequested = true",
        "captureRequested = true",
        "captureActive = true",
        "captureStreamMode = 'pre-roll'",
        "captureStreamMode = 'turn'",
    ],
)
def test_the_audio_service_prelaunch_never_runs_while_capture_is_armed_or_active(
    app: AppHarness, capturing: str
) -> None:
    """Opening an AudioContext while capture starts glitches the live sinks."""
    _contexts_made_at_boot(app)
    made = app.page.evaluate(
        f"""() => {{
          const made = () => window.__audioContexts.length;
          const before = made();
          prelaunchAudioService();
          const idle = made() - before;
          {capturing};
          prelaunchAudioService();
          return {{ idle, capturing: made() - before - idle }};
        }}"""
    )

    assert made == {"idle": 1, "capturing": 0}, made


def test_the_worker_and_every_module_it_imports_are_precached() -> None:
    """Offline, a cold worker must load from the shell cache like the worklet."""
    service_worker = (STATIC / "sw.js").read_text(encoding="utf-8")
    shell_match = re.search(r"const SHELL = \[(.*?)\];", service_worker, re.S)
    assert shell_match is not None
    shell = set(re.findall(r'"(/[^"]*)"', shell_match.group(1)))
    pending = [Path("") / "mic-capture-worker.js", Path("capture-v61/mic-capture-worker.js")]
    seen: set[Path] = set()
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        seen.add(module)
        source = (STATIC / module).read_text(encoding="utf-8")
        pending.extend(module.parent / imported for imported in re.findall(r'from\s+"\./([\w.-]+\.js)"', source))
    assert seen == {
        Path(root) / f"mic-capture-{module}.js"
        for root in ("", "capture-v61")
        for module in ("worker", "boundaries", "pcm")
    }
    assert {f"/{module}" for module in seen} <= shell
    assert "/mic-capture-worklet.js" in shell, "the fallback producer left the cache"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_press_before_the_worker_is_ready_waits_for_it_and_then_loses_nothing(
    app: AppHarness, kind: str
) -> None:
    """The page says the microphone is starting and holds the press until audio is read. Every
    sample from the turn's opening on is in it."""
    held: list[Route] = []

    def hold_worker(route: Route) -> None:
        held.append(route)

    app.page.context.route(
        lambda url: url.endswith("/mic-capture-worker.js"), hold_worker
    )
    if kind == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
        app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    # Whether anything is lost is the property: on the worklet the ramp plays in the capture context.
    _open(app, in_capture_context=kind == "worklet")
    # The worklet keeps 2.3 s of sound for a worker that is not there yet.
    _live(app, kind, microphone_delivers=False)
    _spy_on_retained_drafts(app)
    _hold(app)
    app.page.wait_for_function("() => captureGraph.ledger.waitingForMicrophone", timeout=_WAIT_MS)
    app.page.get_by_text("Starting microphone…").wait_for(state="visible", timeout=_WAIT_MS)
    app.page.wait_for_timeout(300)
    assert app.page.evaluate("""() => {
      const worker = __captureLedger.workers.find(w=>w.commands.some(c=>c.type==='attach'));
      return worker && !worker.effects.some(effect=>effect.type==='ready');
    }"""), "the worker was ready before the press"
    assert held, "the worker script was never requested"
    assert not _turn_order(app), "a turn opened before anything could be recorded"
    for route in held:
        route.fallback()
    _wait_for_phase(app, "begin")
    _play(app, _RAMP, 0)
    _release(app)
    _wait_for_phase(app, "end")

    turns = _turns(app)
    assert len(turns) == 1, [(draft["disposition"], draft["reason"]) for draft in _retained_drafts(app)]
    _assert_whole_ramp(next(iter(turns.values())), 0, _RAMP)


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_release_while_the_worker_is_stalled_delivers_everything_before_it(
    app: AppHarness, kind: str,
) -> None:
    route_stallable_worker(app)
    if kind == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
        app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    # Everything before the release is the property: on the worklet the ramp plays in the capture context.
    _open(app, in_capture_context=kind == "worklet")
    _live(app, kind)
    app.page.wait_for_function(
        """() => captureGraph.ledger
          ? __captureLedger.workers.some(worker => worker.commands.some(c=>c.type==='attach')
              && worker.effects.some(e=>e.type==='ready'))
          : captureGraph.ready === true""",
        timeout=_WAIT_MS,
    )
    _hold(app)
    _wait_for_phase(app, "begin")
    app.page.evaluate(
        """([n, base]) => {
          setTimeout(() => captureGraph.worker.postMessage({ cmd: "__stall", ms: 900 }), 150);
          return window.__rampMic.play(n, base);
        }""",
        [_RAMP, 0],
    )
    # The ramp ended inside the stall: the release reaches a busy worker.
    _release(app)
    _wait_for_phase(app, "end")

    turns = _turns(app)
    assert len(turns) == 1, {
        "effects": _attached_worker(app)["effects"],
        "wire": [(m.get("turn_id"), m.get("phase")) for m in app.sent_on_every_peer()],
    }
    (turn,) = turns.values()
    _assert_whole_ramp(turn, 0, _RAMP)
    if app.page.evaluate("() => !!captureGraph?.ledger"):
        app.page.wait_for_function(
            """() => __captureLedger.workers.some(w=>w.effects.some(e=>e.type==='sealed'))""",
            timeout=_WAIT_MS,
        )
        return
    runs = cast(
        "list[dict[str, object]]", app.page.evaluate("() => window.__captureRuns")
    )
    assert runs[-1]["tail"] == "confirmed", runs


# Needs the track processor: waits on `captureSource.id`, its numbered clone source.
@pytest.mark.mstp
def test_a_new_microphone_mid_turn_waits_for_the_next_turn(app: AppHarness) -> None:
    """No mid-run source switch: the held turn stays on its own clone, whole."""
    _open(app)
    _live(app)
    _spy_on_retained_drafts(app)
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    _reconnect_mid_turn(app)
    app.page.wait_for_function(
        "() => window.__rampMic.requests === 2 && captureSource?.mediaStream?.getAudioTracks()[0] === micTrack",
        timeout=_WAIT_MS,
    )
    assert app.page.evaluate("() => captureSource.id") == 1, "the held turn changed microphones"
    _play(app, 4_000, 10_000)
    _release(app)
    _wait_for_phase(app, "end")
    ledger = app.page.evaluate("() => !!captureGraph?.ledger") is True
    if ledger:
        (first_id,) = _turn_order(app)
        app.receive({
            "type": "audio_turn_ack", "status": "accepted", "acceptance": "durable_audio",
            "session_id": "test-session", "turn_id": first_id,
        })
        # A press within some 30 ms of the swap finds a block with no sound and is posted later.
        app.page.wait_for_function(
            """() => window.__captureLedger.workers.some(({effects}) => effects.some(
              ({type, source}) => type === 'native-first-pcm' && source === 2))""",
            timeout=_WAIT_MS,
        )
    _hold(app)
    _wait_for_phase(app, "begin", 2)
    _play(app, 4_000, 20_000)
    _release(app)
    _wait_for_phase(app, "end", 2)

    turns = _turns(app)
    assert list(turns) == _turn_order(app), [
        (draft["id"], draft["disposition"], draft["reason"]) for draft in _retained_drafts(app)
    ]
    first, second = turns.values()
    _assert_whole_ramp(first, 0, 4_000)
    _assert_whole_ramp(first, 10_000, 4_000)
    _assert_whole_ramp(second, 20_000, 4_000)
    if ledger:
        effects = cast("list[dict[str, object]]", _attached_worker(app)["effects"])
        sealed = [(i, effect) for i, effect in enumerate(effects) if effect["type"] == "sealed"]
        assert [effect["id"] for _, effect in sealed] == _turn_order(app), effects
        assert [effect["source"] for _, effect in sealed] == [1, 2], effects
        retired_at = next(i for i, e in enumerate(effects) if e["type"] == "release-source" and e["source"] == 1)
        assert retired_at > sealed[0][0], effects
        assert _ledger(app)["clones"] == ["ended", "live"]
        return
    messages = cast("list[dict[str, object]]", _attached_worker(app)["messages"])
    sources_by_run: dict[object, set[object]] = {}
    for message in messages:
        if message["pcm"] is not None:
            sources_by_run.setdefault(message["run"], set()).add(message["source"])
    assert list(sources_by_run.values()) == [{1}, {2}], sources_by_run
    done_at = next(i for i, m in enumerate(messages) if m["done"] and m["run"] == 1)
    release_at = next(
        i for i, m in enumerate(messages) if m["release"] and m["source"] == 1
    )
    assert release_at > done_at, "the first clone was released before its run finished"


# Needs the track processor: asserts `captureGraph.kind == "mstp"` on its native row.
@pytest.mark.mstp
def test_stale_batches_and_a_done_no_stop_owns_never_reach_the_turn(
    app: AppHarness,
) -> None:
    _open(app)
    _live(app)
    _spy_on_retained_drafts(app)
    _hold(app)
    _wait_for_phase(app, "begin")
    if app.page.evaluate("() => !!captureGraph?.ledger"):
        current = app.page.evaluate("""() => {
          const deliver=data=>captureGraph.worker.dispatchEvent(new MessageEvent('message',{data}));
          const gesture=nativeGesture;
          deliver({type:'pcm',id:777,part:0,offset:0,pcm:Int16Array.of(31111,31112)});
          deliver({type:'effect-end',id:777});
          deliver({type:'effect-end',id:778});
          return {gesture,capturing:nativeGesture===gesture && Turn.state==='capturing',
            ended:nativeRows.get(gesture)?.ended,kind:captureGraph?.kind};
        }""")
        assert current["capturing"] is True, current
        assert current["ended"] is False, current
        assert current["kind"] == "mstp", current
        _play(app, 4_000, 0)
        _release(app)
        _wait_for_phase(app, "end")
        turns = _turns(app)
        assert list(turns) == [current["gesture"]], [
            (draft["id"], draft["disposition"], draft["reason"]) for draft in _retained_drafts(app)
        ]
        assert 31111 not in turns[current["gesture"]]
        _assert_whole_ramp(turns[current["gesture"]], 0, 4_000)
        return
    stale = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => {
              const deliver = (data) => captureGraph.worker.onmessage(
                new MessageEvent("message", { data }),
              );
              const before = capturedChunks.length;
              deliver({ pcm: Int16Array.of(31111, 31112), run: captureRun + 7, source: 1 });
              deliver({ done: true, run: captureRun + 7, stop: null });
              // The open run was never stopped, so no stopping record owns it.
              deliver({ done: true, run: captureRun, stop: null });
              return {
                chunksAdded: capturedChunks.length - before,
                mode: captureStreamMode,
                stopping: stoppingTurns.length,
              };
            }"""
        ),
    )
    _play(app, 4_000, 0)
    _release(app)
    _wait_for_phase(app, "end")

    assert stale == {"chunksAdded": 0, "mode": "turn", "stopping": 0}
    (turn,) = _turns(app).values()
    assert 31111 not in turn
    _assert_whole_ramp(turn, 0, 4_000)


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_disabled_shared_track_puts_no_zeros_in_the_recording(
    app: AppHarness, kind: str,
) -> None:
    """The RTP route disables the shared track; the producer's own clone keeps recording."""
    if kind == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
        app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    # No zeros in the recording is the property: on the worklet the ramp plays in the capture context.
    _open(app, in_capture_context=kind == "worklet")
    _live(app, kind)
    _hold(app)
    _wait_for_phase(app, "begin")
    toggled = cast(
        "bool",
        app.page.evaluate(
            """([n, base]) => {
              const track = micTrack;
              const played = window.__rampMic.play(n, base);
              return new Promise((resolve) => setTimeout(() => {
                track.enabled = false;
                resolve(played.then(() => track.enabled === false));
              }, 150));
            }""",
            [_RAMP, 0],
        ),
    )
    _release(app)
    _wait_for_phase(app, "end")

    assert toggled is True
    (turn,) = _turns(app).values()
    _assert_whole_ramp(turn, 0, _RAMP)


# Needs the track processor: the gap is seen in `AudioData` timestamps; a worklet renders the pause as silence.
@pytest.mark.mstp
@pytest.mark.realtime_audio
def test_a_pause_in_delivery_keeps_every_word_and_the_outbox_posts_them(app: AppHarness) -> None:
    _open(app)
    deliveries = _Deliveries(app)
    _live(app)
    _spy_on_retained_drafts(app)
    _hold(app)
    _wait_for_phase(app, "begin")
    app.page.evaluate(
        """([n, base]) => {
          const mic = window.__rampMic;
          const played = mic.play(n, base);
          setTimeout(async () => {
            await mic.context.suspend();
            setTimeout(() => void mic.context.resume(), 250);
          }, 200);
          return played;
        }""",
        [_RAMP, 0],
    )
    # The WebAudio source can end before its resumed tail reaches the processor.
    wait_for_async_predicate(app.page, """async last => {
        const saved = await captureRecoveryStore.recoverCheckpoint(nativeGesture);
        return saved?.raw.pcm.includes(last);
    }""", -_RAMP, timeout=_WAIT_MS)
    _release(app)
    _wait_for_phase(app, "end")

    # The hole in the recording is no proof of a whole turn, and no reason to lose it.
    assert _turns(app) == {}
    app.page.wait_for_function("() => window.__retained.length > 0", timeout=_WAIT_MS)
    (draft,) = _retained_drafts(app)
    assert draft["reason"] == "producer_drop", draft["reason"]
    pcm = cast("list[int]", draft["pcm"])
    assert [sample for sample in pcm if sample] == [-index for index in range(1, _RAMP + 1)]
    _assert_sent_by_the_outbox(app, deliveries, draft, pcm)
    assert app.page.locator("[data-voice-capture-failed]").count() == 0
    assert app.turn["state"] != "failed", app.turn


@pytest.mark.parametrize("lifecycle", ["pagehide", "disconnect"])
@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_release_leaves_no_worker_clone_or_reader_behind(
    app: AppHarness, kind: str, lifecycle: str
) -> None:
    if kind == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
    _open(app)
    _live(app, kind)
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:voice-arm'))"
    )
    app.page.wait_for_function(
        """() => captureGraph.ledger ? nativeRows.get(nativeGesture)?.promoted === false
          : captureStreamMode === 'pre-roll'""", timeout=_WAIT_MS
    )
    if lifecycle == "pagehide":
        app.page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")
    else:
        app.page.evaluate(
            "() => disconnectConversation(true, { conversationEnded: true, releaseStandby: true })"
        )
    app.page.wait_for_function(
        "() => __captureLedger.workers.every(worker => worker.terminated)", timeout=_WAIT_MS
    )
    released = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => ({
              active: captureGraph !== null,
              standby: captureStandbyGraph !== null,
              source: captureSource !== null,
            })"""
        ),
    )
    ledger = _ledger(app)
    workers = cast("list[dict[str, object]]", ledger["workers"])
    clones = cast("list[str]", ledger["clones"])

    assert released == {"active": False, "standby": False, "source": False}
    assert workers, workers
    assert all(worker["terminated"] for worker in workers), workers
    # A processor's readable lives in its worker; an ended clone feeds nothing.
    assert clones, clones
    assert all(state == "ended" for state in clones), clones


def test_a_stale_preparation_is_terminated_not_published(app: AppHarness) -> None:
    _open(app)
    outcome = cast(
        "dict[str, object]",
        app.page.evaluate(
            """async () => {
              teardownAudioCapture({ closeGraph: true, closeStandby: true });
              const workersBefore = window.__captureLedger.workers.length;
              const preparation = prepareStandbyCaptureGraph();
              teardownAudioCapture({ closeGraph: true, closeStandby: true });
              const graph = await preparation;
              const created = window.__captureLedger.workers.slice(workersBefore);
              return {
                published: graph !== null || captureStandbyGraph !== null,
                created: created.length,
                terminated: created.every((worker) => worker.terminated),
              };
            }"""
        ),
    )
    assert outcome == {"published": False, "created": 1, "terminated": True}


def test_the_microphone_and_the_press_reach_the_producer_in_their_own_task(
    app: AppHarness,
) -> None:
    """Attach runs inside `setupAudioCapture`; start is posted by the press itself."""
    _open(app)
    app.page.wait_for_function("() => captureStandbyGraph !== null", timeout=5_000)
    app.page.evaluate(
        """() => {
          const original = setupAudioCapture;
          setupAudioCapture = function (stream) {
            window.__inCaptureSetup = true;
            try {
              return original.call(this, stream);
            } finally {
              window.__inCaptureSetup = false;
            }
          };
        }"""
    )
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        """() => captureSource !== null &&
          (captureGraph.ledger ? nativeGesture === null && voiceCaptureWasLive : captureStreamMode === 'idle')""",
        timeout=_WAIT_MS,
    )
    pressed = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => {
              const commands = window.__captureLedger.workers
                .find((worker) => worker.commands.some((c) => (c.type ?? c.cmd) === "attach"))
                .commands;
              const before = commands.length;
              const mic = document.getElementById("mic");
              const box = mic.getBoundingClientRect();
              mic.dispatchEvent(new PointerEvent("pointerdown", {
                pointerId: 1, isPrimary: true, button: 0, buttons: 1,
                clientX: box.left + box.width / 2, clientY: box.top + box.height / 2,
                bubbles: true,
              }));
              return {
                inPressTask: commands.slice(before).map(({type,cmd}) => type ?? cmd)
                  .filter(type => type !== 'discard-counter'),
                mode: captureGraph.ledger
                  ? (nativeRows.get(nativeGesture)?.promoted === false ? 'armed' : null)
                  : captureStreamMode,
              };
            }"""
        ),
    )
    attaches = [
        command
        for command in cast(
            "list[dict[str, object]]", _attached_worker(app)["commands"]
        )
        if "attach" in (command["cmd"], command["type"])
    ]
    assert len(attaches) == 1, attaches
    assert attaches[0]["inSetup"] is True, attaches
    if app.page.evaluate("() => !!captureGraph.ledger"):
        assert pressed == {"inPressTask": ["arm"], "mode": "armed"}
    else:
        assert pressed == {"inPressTask": ["start"], "mode": "pre-roll"}


def test_a_worker_that_cannot_load_falls_back_to_the_worklet_for_the_page(
    app: AppHarness,
) -> None:
    def refuse_worker(route: Route) -> None:
        route.fulfill(status=503, body="worker refused by the dom lane")

    app.page.context.route(
        lambda url: url.endswith("/mic-capture-worker.js"), refuse_worker
    )
    _open(app)
    app.page.wait_for_function(
        "() => captureStandbyGraph?.kind === 'worklet'", timeout=_WAIT_MS
    )
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && captureSource !== null",
        timeout=_WAIT_MS,
    )
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    _release(app)
    _wait_for_phase(app, "end")
    app.page.evaluate("() => telemetry.flush()")

    (turn,) = _turns(app).values()
    assert any(sample != 0 for sample in turn), "the fallback recorded silence"
    outcomes = [
        event.get("outcome")
        for event in app.telemetry_events
        if event.get("name") == "audio_capture_graph"
    ]
    assert outcomes == ["failed", "recovered"], outcomes
    assert app.page.evaluate("() => window.__therapyCaptureKind") == "worklet"


def test_a_worker_that_cannot_load_is_reported_once_when_the_standby_fails_first(
    app: AppHarness,
) -> None:
    """A worklet page builds its active graph and the next standby at load, each with a worker.
    The standby's load is refused first, then the active graph's: one failure, one recovery."""
    held: list[Route] = []

    def refuse_worker(route: Route) -> None:
        if not held:
            held.append(route)
            return
        route.fulfill(status=503, body="worker refused by the dom lane")

    app.page.context.route(
        lambda url: url.endswith("/mic-capture-worker.js"), refuse_worker
    )
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    _open(app)
    app.page.wait_for_function(
        "() => captureStandbyGraph?.worker instanceof CaptureV62.PageCaptureWorker",
        timeout=_WAIT_MS,
    )
    held[0].fulfill(status=503, body="worker refused by the dom lane")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && captureSource !== null",
        timeout=_WAIT_MS,
    )
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    _release(app)
    _wait_for_phase(app, "end")
    app.page.evaluate("() => telemetry.flush()")

    (turn,) = _turns(app).values()
    assert any(sample != 0 for sample in turn), "the fallback recorded silence"
    outcomes = [
        event.get("outcome")
        for event in app.telemetry_events
        if event.get("name") == "audio_capture_graph"
    ]
    assert outcomes == ["failed", "recovered"], outcomes


# Needs the track processor: silences its worker and asserts the fall back.
@pytest.mark.mstp
def test_a_worker_that_never_reports_ready_falls_back_to_the_worklet(
    app: AppHarness,
) -> None:
    """R4: a worker that loads but never answers is a failed producer."""

    def silent_worker(route: Route) -> None:
        route.fulfill(
            status=200,
            content_type="text/javascript",
            body="self.onmessage = () => {};\n",
        )

    app.page.context.route(
        lambda url: url.endswith("/mic-capture-worker.js"), silent_worker
    )
    _open(app)
    app.page.wait_for_function(
        "() => captureStandbyGraph?.kind === 'worklet'", timeout=15_000
    )
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && captureSource !== null",
        timeout=_WAIT_MS,
    )
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    _release(app)
    _wait_for_phase(app, "end")
    app.page.evaluate("() => telemetry.flush()")

    (turn,) = _turns(app).values()
    assert any(sample != 0 for sample in turn), "the fallback recorded silence"
    outcomes = [
        event.get("outcome")
        for event in app.telemetry_events
        if event.get("name") == "audio_capture_graph"
    ]
    assert outcomes == ["failed", "recovered"], outcomes


# Needs the track processor: makes `MediaStreamTrackProcessor` throw and asserts the fall back.
@pytest.mark.mstp
def test_an_attach_failure_reports_the_turn_and_recovers_on_the_worklet(
    app: AppHarness,
) -> None:
    """A processor that cannot be built fails that turn visibly, then never again."""
    app.page.add_init_script(
        """window.MediaStreamTrackProcessor = function () {
          throw new Error("refused by the dom lane");
        };"""
    )
    _open(app)
    # The microphone answers only once the press is already waiting for it.
    app.page.evaluate(
        """() => {
          const media = navigator.mediaDevices;
          const request = media.getUserMedia.bind(media);
          window.__micAnswers = [];
          media.getUserMedia = (...args) => new Promise((resolve, reject) => {
            window.__micAnswers.push(() => request(...args).then(resolve, reject));
          });
        }"""
    )
    app.begin_conversation()
    app.open_channel()
    app.drive("connected")
    assert app.page.evaluate("() => window.__micAnswers.length") == 0

    _hold(app)
    app.page.wait_for_function(
        "() => window.__micAnswers.length === 1", timeout=_WAIT_MS
    )
    app.page.evaluate("() => window.__micAnswers[0]()")
    app.page.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && captureSource !== null",
        timeout=_WAIT_MS,
    )
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    _release(app)
    _wait_for_phase(app, "end")
    app.page.evaluate("() => telemetry.flush()")

    (turn,) = _turns(app).values()
    assert any(sample != 0 for sample in turn), (
        "the recovered producer recorded silence"
    )
    outcomes = [
        event.get("outcome")
        for event in app.telemetry_events
        if event.get("name") == "audio_capture_graph"
    ]
    assert outcomes == ["failed", "recovered"], outcomes


# Needs the track processor: asserts `captureGraph.kind` stays `mstp` on an ended track.
@pytest.mark.mstp
def test_an_ended_microphone_is_silence_not_a_producer_failure(app: AppHarness) -> None:
    """A processor refuses an ended track; the worklet would just hear nothing."""
    _open(app)
    _live(app)
    attached = cast(
        "dict[str, object]",
        app.page.evaluate(
            """async () => {
              const warnings = [];
              const warn = console.warn;
              console.warn = (...args) => { warnings.push(String(args[0])); warn(...args); };
              const ended = micTrack.clone();
              ended.stop();
              await setupAudioCapture(new MediaStream([ended]));
              const state = {
                kind: captureGraph?.kind ?? null,
                unavailable: captureUnavailable,
                attached: captureSource !== null,
              };
              await setupAudioCapture(new MediaStream([micTrack]));
              console.warn = warn;
              return { ...state, warnings };
            }"""
        ),
    )
    assert attached == {
        "kind": "mstp",
        "unavailable": False,
        "attached": True,
        "warnings": [],
    }
    # Pressed before the new microphone is heard, a turn cannot prove its opening.
    app.page.wait_for_function(
        """() => __captureLedger.workers.some(worker => worker.effects.some(
          effect => effect.type === 'native-first-pcm' && effect.source === captureSource.id))""",
        timeout=_WAIT_MS,
    )
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    _release(app)
    _wait_for_phase(app, "end")
    (turn,) = _turns(app).values()
    _assert_whole_ramp(turn, 0, 4_000)


# Needs the track processor: reads the page clock `NativeCaptureClock` gives its worker.
@pytest.mark.mstp
def test_the_default_processor_receives_the_page_clock_its_relay_asks_for(
    app: AppHarness,
) -> None:
    _open(app)
    _live(app)
    assert app.page.evaluate("() => captureGraph.kind") == "mstp"
    _hold(app)
    _wait_for_phase(app, "begin")
    ask_for_relay_clock(app)
    app.page.wait_for_function("""() => __captureLedger.workers.some(worker =>
        worker.commands.some(c=>c.type==='attach') &&
        worker.commands.some(c=>c.type==='native-relay-clock' && c.upperUs !== null))""", timeout=8000)
    clock = cast("dict[str,float]", app.page.evaluate("""() => {
      const {lowerUs,upperUs} = __captureLedger.workers
        .find(worker=>worker.commands.some(c=>c.type==='attach'))
        .commands.find(c=>c.type==='native-relay-clock');
      return {lowerUs,upperUs};
    }"""))
    print("PAGE_CAPTURE_CLOCK " + json.dumps({"clock": clock, "maxWidthUs": 90000}), flush=True)
    assert 0 <= clock["upperUs"] - clock["lowerUs"] <= 90_000, clock


# Needs the track processor: reads `AudioData` timestamps in its worker.
@pytest.mark.mstp
def test_the_native_fake_microphone_uses_the_pages_clock_bound(app: AppHarness) -> None:
    # No WebAudio getUserMedia replacement: use Chromium's fixture fake device.
    # Observe the raw AudioData timestamp before the ledger maps it to its sample grid.
    def observe_worker(route: Route) -> None:
        instrument = """
        const observeNativeCopy = AudioData.prototype.copyTo;
        let nativeObservations = 0;
        AudioData.prototype.copyTo = function(...args) {
          const result = Reflect.apply(observeNativeCopy, this, args);
          if (nativeObservations++ < 128) {
            self.postMessage({type:'test-native-frame', timestampUs:this.timestamp});
          }
          return result;
        };
        """
        worker = STATIC / "capture-v62" / "mic-capture-worker.js"
        route.fulfill(content_type="application/javascript", body=instrument + worker.read_text())

    app.page.context.route("**/capture-v62/mic-capture-worker.js", observe_worker)
    app.page.add_init_script("""(() => {
      window.__nativeMicClock=[];
      window.__nativeClockEvidence=new WeakMap();
      const Native=window.Worker;
      window.Worker=class extends Native {
        constructor(...args){super(...args);if(!String(args[0]).includes('mic-capture-worker.js'))return;
          this.postMessage=(message,...rest)=>{
            if (message.type==='native-relay-clock' && Number.isFinite(message.lowerUs)) {
              __nativeClockEvidence.set(this,{lowerUs:message.lowerUs,upperUs:message.upperUs});
            }
            return super.postMessage(message,...rest);
          };
          this.addEventListener('message',({data})=>{
            if((data.type==='test-native-frame' || typeof data?.level==='number')
                && Number.isFinite(data.timestampUs)){
              if(window.__nativeMicClock.length<128)window.__nativeMicClock.push({timestampUs:data.timestampUs,receivedUs:(performance.timeOrigin+performance.now())*1000});
            }
          });
        }
      };
    })()""")
    app.reopen()
    _live(app)
    observe_native_capture(app)
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:voice-start',{detail:{mode:'tap'}}))"
    )
    wait_for_capture_progress(app)
    ask_for_relay_clock(app)
    app.page.wait_for_function(
        "() => __nativeClockEvidence.has(captureGraph.worker) && window.__nativeMicClock.length>0",
        timeout=8000,
    )
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{cancelled:false}}))"
    )
    _wait_for_phase(app, "end")
    result = cast(
        "dict[str,object]",
        app.page.evaluate("""()=>({
      kind:captureGraph.kind,evidence:__nativeClockEvidence.get(captureGraph.worker),
      observations:window.__nativeMicClock,
      chunks:(window.__rtc.channel()?.sent||[]).map(raw=>JSON.parse(raw)).filter(m=>m.type==='audio_turn'&&m.phase==='chunk').length,
      live:micTrack?.readyState==='live'
    })"""),
    )
    print("NATIVE_MIC_CLOCK " + json.dumps(result, sort_keys=True), flush=True)
    assert result["kind"] == "mstp", result
    assert result["live"] is True, result
    assert cast("int", result["chunks"]) > 0, result
    observations = cast("list[dict[str,float]]", result["observations"])
    assert observations, result
    lower = cast("dict[str,float]", result["evidence"])["lowerUs"]
    assert all(
        row["receivedUs"] - row["timestampUs"] >= lower - 1000 for row in observations
    ), result


# Needs the track processor: holds the `NativeCaptureClock` calibration only its graph leases.
@pytest.mark.mstp
def test_closing_the_last_native_graph_releases_pending_clock_audio(
    app: AppHarness,
) -> None:
    app.page.add_init_script("""(() => {
      const Native=window.AudioContext;
      window.AudioContext=class extends Native {
        resume(){if(window.__releaseClockCalibration)return super.resume();window.__pendingClockContext=this;return new Promise(()=>{});}
      };
    })()""")
    app.reopen()
    _live(app)
    app.page.wait_for_function(
        "() => window.__pendingClockContext != null", timeout=8000
    )
    assert app.page.evaluate("() => NativeCaptureClock.forPage().status") == "measuring"
    app.page.evaluate("() => teardownAudioCapture({closeGraph:true})")
    app.page.wait_for_function(
        "() => window.__pendingClockContext.state==='closed'", timeout=1000
    )
    app.page.evaluate("""async () => {
      window.__releaseClockCalibration=true;
      await setupAudioCapture(new MediaStream([micTrack]));
    }""")
    app.page.wait_for_function(
        """() => captureGraph?.ledger
          ? NativeCaptureClock.forPage().evidence != null
          : captureGraph?.clockEvidence != null""",
        timeout=8000,
    )
    assert app.page.evaluate(
        "() => captureGraph.kind === 'mstp' && !captureGraph.closing && !captureGraph.dead"
    )


# Needs the track processor: the refusal comes from `NativeCaptureClock`, which only its graph leases.
@pytest.mark.mstp
@pytest.mark.realtime_audio
def test_a_clock_failure_keeps_the_released_recording_and_recovers_next_capture(
    app: AppHarness,
) -> None:
    """The relay's clock is refused in the task that releases the hold. The words are kept whole
    and posted, and the next hold records whole on the worklet."""
    app.page.add_init_script(RENDER_RELAY)
    app.page.add_init_script(_EXACT_RAMP_CONTEXT)
    _open(app)
    deliveries = _Deliveries(app)
    app.page.evaluate("""() => {
      NativeCaptureClock.Provider.prototype.measure = () => new Promise((_, reject) => {
        window.__refuseClock = () => reject(new Error('capture_clock_timeout'));
      });
    }""")
    _live(app)
    _spy_on_retained_drafts(app)
    observe_native_capture(app)
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    turn_id, _ = wait_for_capture_progress(app, nonzero=True)
    wait_for_async_predicate(app.page, """async id => {
        const saved = await captureRecoveryStore.recoverCheckpoint(id);
        return saved?.raw.pcm.includes(-4000);
    }""", turn_id, timeout=_WAIT_MS)
    ask_for_relay_clock(app)
    app.page.wait_for_function("() => typeof window.__refuseClock === 'function'", timeout=_WAIT_MS)
    app.page.evaluate("""() => {
      document.dispatchEvent(new CustomEvent('therapy:voice-end', {detail: {cancelled: false}}));
      window.__refuseClock();
    }""")
    app.page.wait_for_function("() => window.__retained.length > 0", timeout=_WAIT_MS)
    (draft,) = _retained_drafts(app)
    assert draft["id"] == turn_id, draft["id"]
    assert draft["disposition"] == "unsent-incomplete", draft["disposition"]
    pcm = cast("list[int]", draft["pcm"])
    _assert_whole_ramp(pcm, 0, 4_000)
    _assert_sent_by_the_outbox(app, deliveries, draft, pcm)
    assert app.turn["state"] == "idle", app.turn
    prior = [message for message in app.sent() if message.get("type") == "audio_turn" and message.get("turn_id") == turn_id]
    assert [(message["phase"], message["seq"]) for message in prior] == [("begin", 0), ("end", 1)], prior
    assert all("pcm" not in message for message in prior), prior
    app.receive({"type": "audio_turn_ack", "status": "rejected", "reason": "empty", "turn_id": turn_id})

    app.page.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && captureSource !== null", timeout=_WAIT_MS
    )
    _hold(app)
    _wait_for_phase(app, "begin", 2)
    app.page.evaluate("""() => {
      window.__rampEndRead = false;
      captureGraph.worker.addEventListener('message', ({data}) => {
        if (data?.type === 'pcm' && data.pcm?.includes?.(-12000)) window.__rampEndRead = true;
      });
    }""")
    _play(app, 4_000, 8_000)
    app.page.wait_for_function("() => window.__rampEndRead", timeout=_WAIT_MS)
    _release(app)
    _wait_for_phase(app, "end", 2)
    (turn,) = _turns(app).values()
    _assert_whole_ramp(turn, 8_000, 4_000)
    (successor_id,) = _turns(app).keys()
    assert turn == ruled_render_turn(app, successor_id), (
        "the successor's wire turn is not what the render producer emitted between its cuts"
    )
    app.reopen()
    app.page.evaluate("async () => { await captureRecoveryStore.ready; }")
    assert app.page.evaluate("() => captureRecoveryStore.items().length") == 0
    assert app.page.locator("[data-voice-unsent]").count() == 0
    assert len(deliveries.posted) == 1, "the posted recording was sent again after a reload"



@pytest.mark.mstp
@pytest.mark.parametrize(
    ("scenario", "producer", "reason"),
    [
        ("available", "native-marked", None),
        ("no-ua-ch", "native-marked", None),
        ("no-generator", "render", "missing_generator"),
        ("no-processor", "render", "missing_mstp"),
        ("late-attach", "render", "attach_failed"),
        ("resume-rejects", "render", "resume_failed"),
    ],
)
def test_selected_backend_delivers_pcm_or_reports_reason(
    app: AppHarness, scenario: str, producer: str, reason: str | None
) -> None:
    app.page.add_init_script(
        script="""
        (() => {
          const scenario = SCENARIO;
          const Native = window.Worker;
          window.__firstCapturePcm = [];
          window.__workerFirstPcm = new WeakMap();
          window.Worker = class extends Native {
            constructor(...args) {
              super(...args);
              if (!String(args[0]).includes('mic-capture-worker.js')) return;
              const seen = [];
              window.__workerFirstPcm.set(this, seen);
              this.addEventListener('message', ({data}) => {
                const effect = data.effect;
                if (effect?.type === 'native-first-pcm') __firstCapturePcm.push(effect);
                if (effect?.type === 'native-first-pcm' || effect?.type === 'render-first-pcm') {
                  seen.push(effect);
                }
              });
            }
          };
          if (scenario === 'no-ua-ch')
            Object.defineProperty(navigator, 'userAgentData', {value: undefined, configurable: true});
          if (scenario === 'no-generator') window.MediaStreamTrackGenerator = undefined;
          if (scenario === 'no-processor') window.MediaStreamTrackProcessor = undefined;
          if (scenario === 'late-attach') {
            const addModule = AudioWorklet.prototype.addModule;
            AudioWorklet.prototype.addModule = function (...args) {
              return new Promise(resolve => setTimeout(resolve, 1600))
                .then(() => addModule.apply(this, args));
            };
            window.MediaStreamTrackGenerator = function () {
              window.__generatorFailedWithSource = Boolean(captureGraph?.source);
              throw new Error('generator construction fault');
            };
          }
          if (scenario === 'resume-rejects') {
            const resume = AudioContext.prototype.resume;
            AudioContext.prototype.resume = function (...args) {
              if (captureGraph?.kind === 'mstp' && captureGraph.ledger.renderContext === this) {
                window.__nativeResumeRejected = true;
                return Promise.reject(new DOMException('injected resume failure', 'NotSupportedError'));
              }
              return resume.apply(this, args);
            };
          }
        })()
        """.replace("SCENARIO", json.dumps(scenario))
    )
    _open(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    if scenario == "resume-rejects":
        app.page.wait_for_function(
            "() => captureGraph?.kind === 'mstp' && captureGraph.source && captureGraph.ledger.renderNode",
            timeout=_WAIT_MS,
        )
        app.page.evaluate("""async () => {
          await captureGraph.ledger.renderContext.suspend();
          resumeAudioCaptureGraph();
        }""")
    expected_kind = "mstp" if producer == "native-marked" else "worklet"
    expected_first_pcm = (
        "native-first-pcm" if expected_kind == "mstp" else "render-first-pcm"
    )
    app.page.wait_for_function(
        "(kind) => captureGraph?.kind === kind && captureGraph.source && captureGraph.ledger.renderNode",
        arg=expected_kind,
        timeout=_WAIT_MS,
    )
    # Wait for the active graph's own worker to emit its first valid PCM before pressing;
    # otherwise a press during fallback can hand over as incomplete with no live wire turn.
    app.page.wait_for_function(
        """([kind, firstPcmType]) => {
          if (captureGraph?.kind !== kind || !captureGraph.source) return false;
          const seen = window.__workerFirstPcm.get(captureGraph.worker);
          return Boolean(
            seen?.some(
              (effect) => effect.type === firstPcmType && effect.source === captureGraph.source.id,
            )
          );
        }""",
        arg=[expected_kind, expected_first_pcm],
        timeout=_WAIT_MS,
    )
    if scenario == "late-attach":
        assert app.page.evaluate("() => __generatorFailedWithSource") is True
    if scenario == "resume-rejects":
        assert app.page.evaluate("() => __nativeResumeRejected") is True
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 8_000, 2_000)
    _release(app)
    _wait_for_phase(app, "end")
    turns = _turns(app)
    assert len(turns) == 1, {
        "scenario": scenario,
        "producer": producer,
        "turn_count": len(turns),
        "turn_ids": list(turns),
        "turn_order": _turn_order(app),
        "turn_state": app.turn,
        "kept": app.page.evaluate(
            "() => (window.__rampMic?.kept ?? []).map(({id, disposition, reason, pcm}) => ({id, disposition, reason, samples: pcm.length}))"
        ),
        "effects": app.page.evaluate(
            "() => window.__captureLedger.workers.map((worker) => worker.effects)"
        ),
    }
    (pcm,) = turns.values()
    assert min(pcm) < -2_000, pcm[:20]
    if producer == "native-marked":
        markers = app.page.evaluate("() => __firstCapturePcm")
        assert any(
            event["producer"] == producer and event["rate"] == 16_000
            for event in markers
        ), markers
    app.page.evaluate("() => telemetry.flush()")
    events = [
        event for event in app.telemetry_events
        if event.get("name") == "audio_capture_backend"
    ]
    selected = [event for event in events if event.get("outcome") == "success"]
    assert selected[-1]["capture_producer"] == producer, events
    context_rate = selected[-1]["context_rate_hz"]
    assert isinstance(context_rate, int), events
    assert 8_000 <= context_rate <= 192_000, events
    assert {event.get("capture_reason") for event in events if event["outcome"] == "fallback"} == (
        {reason} if reason else set()
    ), events


@pytest.mark.mstp
@pytest.mark.parametrize("probe_accepts", [True, False], ids=["t0", "timeout-mid-hold"])
def test_a_hold_waits_for_the_first_audio_or_the_fallback(
    app: AppHarness, probe_accepts: bool
) -> None:
    """Hold back the worker's first-audio report. The press waits for it, or falls back to the
    worklet at the startup timeout."""
    worker = STATIC / "capture-v62" / "mic-capture-worker.js"

    def hold_probe_effect(route: Route) -> None:
        route.fulfill(
            content_type="application/javascript",
            body="""
              const send = self.postMessage.bind(self);
              let held;
              self.postMessage = (message, transfer) => {
                if (message.effect?.type === 'native-first-pcm') held = [message, transfer];
                else send(message, transfer);
              };
              self.addEventListener('message', event => {
                if (event.data.type === 'test-release-probe') {
                  event.stopImmediatePropagation();
                  if (!held) return;
                  send(...held);
                  held = null;
                }
              });
            """
            + worker.read_text(),
        )

    app.page.context.route("**/capture-v62/mic-capture-worker.js", hold_probe_effect)
    _open(app)
    _live(app)
    observe_native_capture(app)
    _hold(app)
    app.page.wait_for_function("() => captureGraph.ledger.waitingForMicrophone", timeout=_WAIT_MS)
    app.page.get_by_text("Starting microphone…").wait_for(state="visible", timeout=_WAIT_MS)
    assert app.page.evaluate("""() => !performance.getEntriesByName('capture.backend')
      .some(entry => entry.detail.outcome === 'success')""")
    if probe_accepts:
        app.page.wait_for_timeout(300)
        assert not _turn_order(app), "the turn opened before the first audio was reported"
        app.page.evaluate("() => captureGraph.worker.postMessage({type:'test-release-probe'})")
        app.page.wait_for_function(
            """() => performance.getEntriesByName('capture.backend')
              .some(entry => entry.detail.outcome === 'success' && entry.detail.capture_producer === 'native-marked')""",
            timeout=_WAIT_MS,
        )
    else:
        app.page.wait_for_function("""() => performance.getEntriesByName('capture.backend')
          .some(entry => entry.detail.capture_reason === 'startup_timeout')""", timeout=8000)
        assert not _turn_order(app), "a hold with no audio reached the server"
        _release(app)
        app.page.wait_for_function(
            "() => captureGraph?.kind === 'worklet' && captureSource !== null", timeout=_WAIT_MS
        )
        _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 8000, 0)
    _release(app)
    _wait_for_phase(app, "end")
    (pcm,) = _turns(app).values()
    if probe_accepts:
        _assert_whole_ramp(pcm, 0, 8000)
    else:
        assert any(sample != 0 for sample in pcm), "the fallback recorded silence"
