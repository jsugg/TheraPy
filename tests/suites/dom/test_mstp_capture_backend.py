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
from tests.suites.dom.ramp_microphone import assert_whole_ramp as _assert_whole_ramp
from tests.suites.dom.ramp_microphone import go_live as _live
from tests.suites.dom.ramp_microphone import hold as _hold
from tests.suites.dom.ramp_microphone import open_ramp_microphone as _open
from tests.suites.dom.ramp_microphone import play as _play
from tests.suites.dom.ramp_microphone import reconnect_mid_turn as _reconnect_mid_turn
from tests.suites.dom.ramp_microphone import release as _release
from tests.suites.dom.ramp_microphone import route_stallable_worker
from tests.suites.dom.ramp_microphone import wait_for_phase as _wait_for_phase
from tests.suites.dom.ramp_microphone import wire_turn_order as _turn_order
from tests.suites.dom.ramp_microphone import wire_turns as _turns
from tests.suites.dom.render_relay import RENDER_RELAY, ruled_render_turn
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

    On the track processor nothing else at boot opens an AudioContext, so the
    connect's getUserMedia launched the service and the browser held the offer
    answer behind it (AC-1 first connect, 77-372 ms at `55986e0`). Boot makes
    one context and closes it in the same task, before any connect.
    """
    contexts = _contexts_made_at_boot(app)

    assert app.page.evaluate("() => window.__therapyCaptureKind") == "mstp"
    assert app.offers == [], "a connect started during boot"
    assert contexts == [{"options": None, "closed": True, "closedWithinTask": True}], (
        f"boot did not make exactly one audio context and close it at once: {contexts}"
    )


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
def test_a_press_before_the_worker_is_ready_loses_nothing(app: AppHarness, kind: str) -> None:
    """The producer accepts the press at once; its queue holds the audio meanwhile."""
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
    _live(app, kind)
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, _RAMP, 0)
    _release(app)
    not_ready = app.page.evaluate("""() => {
      if (!captureGraph.ledger) return captureGraph.ready === false && captureStreamMode === 'turn-stopping';
      const worker = __captureLedger.workers.find(w=>w.commands.some(c=>c.type==='attach'));
      return worker && worker.commands.some(c=>c.type==='release')
        && !worker.effects.some(effect=>effect.type==='ready');
    }""")
    assert held, "the worker script was never requested"
    for route in held:
        route.fallback()
    _wait_for_phase(app, "end")

    assert not_ready is True, "the worker was ready before the release"
    (turn,) = _turns(app).values()
    _assert_whole_ramp(turn, 0, _RAMP)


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
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    _reconnect_mid_turn(app)
    app.page.wait_for_function(
        "() => window.__rampMic.requests === 2 && captureSource?.id === 2",
        timeout=_WAIT_MS,
    )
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
    _hold(app)
    _wait_for_phase(app, "begin", 2)
    _play(app, 4_000, 20_000)
    _release(app)
    _wait_for_phase(app, "end", 2)

    turns = _turns(app)
    first, second = (turns[turn_id] for turn_id in _turn_order(app))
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
        assert list(turns) == [current["gesture"]], turns.keys()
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
def test_a_paused_source_is_reported_as_a_gap_not_failed(app: AppHarness) -> None:
    _open(app)
    _live(app)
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
    if app.page.evaluate("() => !!captureGraph?.ledger"):
        # The WebAudio source can end before its resumed tail reaches the processor.
        wait_for_async_predicate(app.page, """async last => {
            const saved = await captureRecoveryStore.recoverCheckpoint(nativeGesture);
            return saved?.raw.pcm.includes(last);
        }""", -_RAMP, timeout=_WAIT_MS)
    _release(app)
    _wait_for_phase(app, "end")

    (turn,) = _turns(app).values()
    _assert_whole_ramp(turn, 0, _RAMP)
    if app.page.evaluate("() => !!captureGraph?.ledger"):
        app.page.wait_for_function(
            """() => performance.getEntriesByName('capture.continuity','mark').length>0""",
            timeout=_WAIT_MS,
        )
        continuity = app.page.evaluate(
            """() => performance.getEntriesByName('capture.continuity','mark').at(-1).detail"""
        )
        assert continuity["continuity"] in {"confirmed", "unverified"}, continuity
        assert continuity["gaps"] >= 1, continuity
        return
    runs = cast(
        "list[dict[str, object]]", app.page.evaluate("() => window.__captureRuns")
    )
    assert runs[-1]["tail"] == "confirmed", runs
    assert cast("int", runs[-1]["gaps"]) >= 1, runs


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
    app.begin_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        """() => captureSource !== null &&
          (captureGraph.ledger ? nativeGesture === null : captureStreamMode === 'idle')""",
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
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    _release(app)
    _wait_for_phase(app, "end")
    (turn,) = _turns(app).values()
    _assert_whole_ramp(turn, 0, 4_000)


# Needs the track processor: reads the `evidence` command its worker gets from `NativeCaptureClock`.
@pytest.mark.mstp
def test_the_default_processor_receives_independent_page_clock_evidence(
    app: AppHarness,
) -> None:
    _open(app)
    _live(app)
    assert app.page.evaluate("() => captureGraph.kind") == "mstp"
    app.page.wait_for_function("""() => __captureLedger.workers.some(worker =>
        worker.commands.some(c=>(c.type??c.cmd)==='attach') &&
        worker.commands.some(c=>(c.type??c.cmd)==='evidence'))""", timeout=8000)
    evidence = cast("dict[str,float]", app.page.evaluate("""() => {
      const {lowerUs,upperUs} = __captureLedger.workers
        .find(worker=>worker.commands.some(c=>(c.type??c.cmd)==='attach'))
        .commands.find(c=>(c.type??c.cmd)==='evidence');
      return {lowerUs,upperUs};
    }"""))
    assert 0 <= evidence["upperUs"] - evidence["lowerUs"] <= 90_000, evidence
    print(
        "PAGE_CAPTURE_CLOCK " + json.dumps({"evidence": evidence, "maxWidthUs": 90000}),
        flush=True,
    )
    worker = _attached_worker(app)
    commands = cast("list[dict[str,object]]", worker["commands"])
    assert any("attach" in (command["type"], command["cmd"]) for command in commands), commands
    assert any("evidence" in (command["type"], command["cmd"]) for command in commands), commands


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
            if ((message.type ?? message.cmd)==='evidence') {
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
    app.page.wait_for_function(
        """() => captureGraph?.worker && __nativeClockEvidence.has(captureGraph.worker)
          && window.__nativeMicClock.length>0""",
        timeout=8000,
    )
    observe_native_capture(app)
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:voice-start',{detail:{mode:'tap'}}))"
    )
    wait_for_capture_progress(app)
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
    """Window: real PCM, release, worker clock rejection, next turn, reload.

    Contradict the worker's accepted evidence while its stop is held. A partial
    end, changed PCM/identity, missing uncertainty marker or broken successor
    routing/persistence reddens this control. Successor input is admitted before
    release; this is not a worklet capture-time stop-boundary assertion. Only stop delivery is held, not failure or settlement.
    """
    app.page.add_init_script("""(() => {
      const Native = window.AudioWorkletNode;
      const outputs = window.__workletCaptureOutputs = new WeakMap();
      window.AudioWorkletNode = class extends Native {
        constructor(context, name, options) {
          super(context, name, options);
          if (name !== 'mic-capture') return;
          const pcm = [];
          outputs.set(this, pcm);
          this.port.addEventListener('message', ({data}) => {
            if (data instanceof Int16Array) pcm.push(...data);
          });
        }
      };
    })()""")
    app.page.add_init_script(RENDER_RELAY)
    _open(app)
    _live(app)
    native = app.page.evaluate("() => !!captureGraph.ledger") is True
    if native:
        _assert_native_clock_fault_keeps_draft_and_recovers(app)
        return
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    app.page.wait_for_function("() => capturedChunks.some(c => c.length > 0)")
    before = cast(
        "dict[str, object]",
        app.page.evaluate("""() => {
          const graph = captureGraph;
          const post = graph.post.bind(graph);
          graph.post = command => { if (command.cmd !== 'stop') post(command); };
          const entry = audioTurnOutbox.get(audioTurnId);
          return {id: audioTurnId, createdAt: entry.createdAt,
            owner: entry.ownershipToken, session: entry.sessionId ?? null,
            prefix: Array.from(concatenatePcmChunks(capturedChunks))};
        }"""),
    )
    _release(app)
    assert app.page.evaluate("() => stoppingTurns[0].chunks.some(c => c.length > 0)"), (
        "real producer delivered no PCM before the fault"
    )
    app.page.evaluate("""() => {
      const graph = captureGraph;
      window.__failedClockGraph = graph;
      const deliver = graph.worker.onmessage;
      graph.worker.onmessage = event => {
        if (event.data?.failure === 'clock_error') {
          window.__faultExpectedPcm = Array.from(concatenatePcmChunks(stoppingTurns[0].chunks));
        }
        deliver.call(graph.worker, event);
      };
      const upper = graph.clockEvidence.upperUs;
      graph.worker.postMessage({cmd: 'evidence', lowerUs: upper + 1e6, upperUs: upper + 2e6});
    }""")
    app.page.wait_for_function(
        "(id) => unsentAudioTurnDrafts.has(id)", arg=before["id"]
    )
    state = cast(
        "dict[str, object]",
        app.page.evaluate(
            """(id) => {
          const record = unsentAudioTurnDrafts.get(id).record;
          return {pcm: Array.from(record.pcm), createdAt: record.createdAt,
            owner: record.ownership_token, session: record.session_id,
            uncertain: record.capture_unconfirmed, outbox: audioTurnOutbox.has(id),
            failedKind: window.__failedClockGraph.kind,
            failedClosed: window.__failedClockGraph.closing};
        }""",
            before["id"],
        ),
    )
    expected = app.page.evaluate("() => window.__faultExpectedPcm")
    assert expected, "worker clock rejection was not positively witnessed"
    assert state["pcm"] == expected, state
    prefix = cast("list[int]", before["prefix"])
    assert prefix, before
    assert cast("list[int]", state["pcm"])[: len(prefix)] == prefix, state
    _assert_whole_ramp(cast("list[int]", state["pcm"]), 0, 4_000)
    for key in ("createdAt", "owner", "session"):
        assert state[key] == before[key], state
    assert state["uncertain"] is True, state
    assert state["outbox"] is False, state
    assert state["failedKind"] == "mstp", state
    assert state["failedClosed"] is True, state
    assert app.turn["state"] == "idle", app.turn
    prior = [m for m in app.sent() if m.get("turn_id") == before["id"]]
    assert [m["phase"] for m in prior] == ["begin"], prior

    # The next graph uses the existing worklet and real mic routing. Its PCM
    # reaches the wire while the uncertain predecessor remains an unsent draft.
    _hold(app)
    app.page.wait_for_function(
        "() => captureGraph?.kind === 'worklet' && captureActive && captureSource !== null",
        timeout=_WAIT_MS,
    )
    app.page.evaluate("""() => {
      window.__successorBatches=[];
      const deliver=captureGraph.node.port.onmessage;
      captureGraph.node.port.onmessage=event=>{
        if(event.data instanceof Int16Array)window.__successorBatches.push(Array.from(event.data));
        deliver.call(captureGraph.node.port,event);
      };
    }""")
    _play(app, 4_000, 8_000)
    # A separate MediaStream destination ending is not input admission by the
    # app's worklet. Positively admit the complete fixture for this routing
    # control, then verify both complete content and receipt-to-wire identity.
    app.page.wait_for_function(
        "() => capturedChunks.some(chunk => chunk.includes(-12000))", timeout=_WAIT_MS
    )
    successor_prefix = cast(
        "list[int]",
        app.page.evaluate("() => Array.from(concatenatePcmChunks(capturedChunks))"),
    )
    _release(app)
    _wait_for_phase(app, "end")
    (turn,) = _turns(app).values()
    batches = cast(
        "list[list[int]]", app.page.evaluate("() => window.__successorBatches")
    )
    produced = [sample for batch in batches for sample in batch]
    print(
        "SUCCESSOR_CAPTURE_OUTPUT "
        + json.dumps(
            {
                "wireLength": len(turn),
                "wireRemainder": len(turn) % 2048,
                "batchSizes": [len(batch) for batch in batches],
                "producerLength": len(produced),
                "lastRampSample": min(turn),
                "producerEqualsWire": produced == turn,
            }
        ),
        flush=True,
    )
    assert turn[: len(successor_prefix)] == successor_prefix
    assert produced == turn, "the worklet emitted PCM that settlement changed or lost"
    _assert_whole_ramp(turn, 8_000, 4_000)
    app.page.evaluate("""async () => {
      while (audioTurnStorageOperations.size) {
        await Promise.all([...audioTurnStorageOperations.values()]);
      }
    }""")
    app.reopen()
    app.page.wait_for_function(
        "(id) => unsentAudioTurnDrafts.has(id)", arg=before["id"]
    )
    restored = app.page.evaluate(
        """(id) => {
      const record = unsentAudioTurnDrafts.get(id).record;
      return {pcm: Array.from(record.pcm), createdAt: record.createdAt,
        owner: record.ownership_token, session: record.session_id,
        uncertain: record.capture_unconfirmed, outbox: audioTurnOutbox.has(id)};
    }""",
        before["id"],
    )
    assert restored == {
        key: value for key, value in state.items() if not key.startswith("failed")
    }
    assert app.page.locator("[data-voice-unsent]").count() == 1


_NATIVE_CLOCK_DRAFT = """id => {
  const record = captureRecoveryStore.items().find(item => item.durable && item.record.id === id)?.record;
  if (!record) return null;
  return {pcm:Array.from(record.effect.raw.pcm), createdAt:record.createdAt,
    owner:record.owner, session:record.session, uncertain:record.effect.disposition === 'unsent-incomplete',
    outbox:audioTurnOutbox.has(id)};
}"""


def _assert_native_clock_fault_keeps_draft_and_recovers(app: AppHarness) -> None:
    observe_native_capture(app)
    _hold(app)
    _wait_for_phase(app, "begin")
    _play(app, 4_000, 0)
    turn_id, _ = wait_for_capture_progress(app, nonzero=True)
    wait_for_async_predicate(app.page, """async id => {
        const saved = await captureRecoveryStore.recoverCheckpoint(id);
        return saved?.raw.pcm.includes(-4000);
    }""", turn_id, timeout=_WAIT_MS)
    before = cast("dict[str, object]", app.page.evaluate("""async id => {
        const saved = await captureRecoveryStore.recoverCheckpoint(id);
        const worker = captureGraph.worker;
        const post = worker.postMessage.bind(worker);
        const observation = __captureLedger.workers.find(entry => entry.commands.some(c => c.type === 'attach'));
        const {upperUs} = observation.commands.find(c => c.type === 'evidence');
        window.__clockFaultWorker = observation;
        worker.postMessage = (command, ...rest) => {
            if (command.type === 'release' && command.id === id) window.__withheldRelease = command;
            else post(command, ...rest);
        };
        window.__rejectNativeClock = () => {
            post({type:'evidence', lowerUs:upperUs + 1e6, upperUs:upperUs + 2e6});
            post(window.__withheldRelease);
        };
        window.__faultPcm = [];
        let transfer = null;
        worker.addEventListener('message', ({data}) => {
            if (data.type === 'effect-start' && data.effect.id === id && data.effect.type === 'draft'
                && data.effect.reason === 'invalid_clock') transfer = data.id;
            if (data.type === 'pcm' && data.id === transfer) window.__faultPcm.push(...data.pcm);
        });
        return {createdAt:saved.createdAt, owner:saved.owner, session:saved.session,
            prefix:Array.from(saved.raw.pcm)};
    }""", turn_id))
    _release(app)
    assert app.page.evaluate("() => !!window.__withheldRelease") is True
    app.page.evaluate("() => window.__rejectNativeClock()")
    app.page.wait_for_function(_NATIVE_CLOCK_DRAFT, arg=turn_id, timeout=_WAIT_MS)
    state = cast("dict[str, object]", app.page.evaluate(_NATIVE_CLOCK_DRAFT, turn_id))
    expected = app.page.evaluate("() => window.__faultPcm")
    assert expected, "the rejected clock did not produce a recoverable worker result"
    assert state["pcm"] == expected, state
    prefix = cast("list[int]", before["prefix"])
    assert prefix, before
    assert cast("list[int]", state["pcm"])[: len(prefix)] == prefix, state
    _assert_whole_ramp(cast("list[int]", state["pcm"]), 0, 4_000)
    for key in ("createdAt", "owner", "session"):
        assert state[key] == before[key], state
    assert state["uncertain"] is True, state
    assert state["outbox"] is False, state
    assert app.page.evaluate("() => window.__clockFaultWorker.terminated") is True
    assert app.turn["state"] == "idle", app.turn
    prior = [message for message in app.sent() if message.get("turn_id") == turn_id]
    assert [(message["phase"], message["seq"]) for message in prior] == [("begin", 0), ("end", 1)], prior
    assert all("pcm" not in message for message in prior), prior
    app.receive({"type": "audio_turn_ack", "status": "rejected", "reason": "empty", "turn_id": turn_id})

    _hold(app)
    app.page.wait_for_function("""() => captureGraph?.kind === 'worklet' && captureGraph.ledger
        && captureSource !== null && nativeRows.get(nativeGesture)?.promoted === true""", timeout=_WAIT_MS)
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
    app.page.wait_for_function(_NATIVE_CLOCK_DRAFT, arg=turn_id, timeout=_WAIT_MS)
    assert app.page.evaluate(_NATIVE_CLOCK_DRAFT, turn_id) == state
    # The journal keeps the draft on reload. Its card belongs to its original conversation.
    _live(app)
    assert app.page.evaluate("() => openSessionId") == before["session"]
    assert app.page.locator("[data-voice-unsent]").count() == 1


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
          window.Worker = class extends Native {
            constructor(...args) {
              super(...args);
              if (!String(args[0]).includes('mic-capture-worker.js')) return;
              this.addEventListener('message', ({data}) => {
                if (data.effect?.type === 'native-first-pcm') __firstCapturePcm.push(data.effect);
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
    app.page.wait_for_function(
        "(kind) => captureGraph?.kind === kind && captureGraph.source && captureGraph.ledger.renderNode",
        arg=expected_kind,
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
    (pcm,) = _turns(app).values()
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
def test_pending_capture_probe_preserves_the_hold(
    app: AppHarness, probe_accepts: bool
) -> None:
    """Pause only the readiness effect while the real worker keeps reading PCM."""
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
    _wait_for_phase(app, "begin")
    _play(app, 8000, 0)
    wait_for_capture_progress(app, nonzero=True)
    assert app.page.evaluate("""() => !performance.getEntriesByName('capture.backend')
      .some(entry => entry.detail.outcome === 'success')""")
    if probe_accepts:
        app.page.evaluate("() => captureGraph.worker.postMessage({type:'test-release-probe'})")
        app.page.wait_for_function(
            """() => performance.getEntriesByName('capture.backend')
              .some(entry => entry.detail.outcome === 'success' && entry.detail.capture_producer === 'native-marked')""",
            timeout=_WAIT_MS,
        )
        _release(app)
        _wait_for_phase(app, "end")
        (pcm,) = _turns(app).values()
        _assert_whole_ramp(pcm, 0, 8000)
    else:
        app.page.wait_for_function("""() => performance.getEntriesByName('capture.backend')
          .some(entry => entry.detail.capture_reason === 'startup_timeout')""", timeout=8000)
        app.page.wait_for_function("""() => captureRecoveryStore.items().some(
          ({record}) => record.effect.type === 'draft' && record.effect.pcm?.some(v => v !== 0))""",
          timeout=8000)
        assert not _turns(app)
        _release(app)
