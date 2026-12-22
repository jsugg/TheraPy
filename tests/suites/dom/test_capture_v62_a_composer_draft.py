"""Opening the composer mid-recording cuts the turn as an unreleased draft, on both producers.

The draft the ledger emits holds everything said up to the click and runs past it by at most the
100 ms render tail; the owner never released it, so the page lets it go: it leaves the recovery
store and is never posted. The turn's opening is closed on the wire with one empty `end`; the page
is left with no turn in flight; the next press is an ordinary turn; and a composer opened while
the capture graph is rebuilt cuts its recording exactly once.
"""

from __future__ import annotations

import json
import math
from typing import cast

import pytest
from playwright.sync_api import Error as PlaywrightError

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    PIN_WORKLET_CAPTURE,
    AppHarness,
)
from tests.suites.dom.ledger_diag import (
    CLOSE,
    MARK,
    install_ledger_diag,
    ledger_diag,
    poll_render,
)
from tests.suites.dom.ramp_microphone import (
    FRAME_SAMPLES,
    RAMP_MICROPHONE,
    RATE,
    decode_speech_band,
    ledger_reasons,
    observe_ledger_reasons,
    speak_in_band,
    wire_turns,
)
from tests.suites.dom.render_relay import (
    RENDER_TAIL_US,
    RESOLVED_MAPPING_JS,
    render_inputs,
    render_sources,
    resolved_mapping,
)
from tests.suites.dom.scheduled_render_ramp import (
    DEVICE_RATES,
    assert_scheduled_render_pcm,
    input_audibility,
    observe_scheduled_render,
    simulate_default_audio_rate,
)
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom

_HELD = "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true"

#: The 100 ms render tail at 16 kHz: how far past the click a draft may run (lead's ruling).
_TAIL_SAMPLES = 1_600
#: The cut falls at the end of the frame that holds the end of the tail.
_CUT_SAMPLES = _TAIL_SAMPLES + FRAME_SAMPLES
#: One worklet batch (16 quanta of 128): what an immediate cut may not have received yet.
_RENDER_BATCH = 2_048
#: Three 10 ms track frames: what a processor source that stalls may have framed but not delivered.
_STALLED_FRAMES = 480
#: Where the after-click marker starts: a ramp index the speech before the click never reaches,
#: so its samples are told apart by magnitude and stay exact (negative values survive capture).
_MARKER_BASE = 20_000

# Each turn's frames on every channel the page opened, counted by phase.
_WIRE = """() => {
  const turns = {};
  for (const peer of window.__rtc.peers || []) for (const channel of peer.channels || []) {
    for (const raw of channel.sent || []) {
      let m;
      try { m = JSON.parse(raw); } catch { continue; }
      if (m.type !== 'audio_turn') continue;
      const turn = turns[m.turn_id] ??= {begin: 0, chunk: 0, end: 0};
      turn[m.phase] = (turn[m.phase] ?? 0) + 1;
    }
  }
  return turns;
}"""

# What the ledger hands the recovery store, recorded as it is handed over: the outbox lets an
# unreleased draft go at once, so the store itself is empty by the time a test looks. Also every
# voice message the outbox posts.
KEPT_SPY = """() => {
  window.__retained = [];
  window.__voicePosts = [];
  const store = captureRecoveryStore;
  const retain = store.retain.bind(store);
  store.retain = (effect) => {
    if (effect.type === 'draft' || effect.type === 'overlap') {
      window.__retained.push({type: effect.type, id: effect.id, ids: effect.ids ?? [effect.id],
        disposition: effect.disposition ?? null, reason: effect.reason ?? null,
        pcm: effect.type === 'draft' ? Array.from(effect.pcm ?? [])
          : effect.parts.flatMap((part) => Array.from(part.pcm ?? []))});
    }
    return retain(effect);
  };
  const post = window.fetch;
  window.fetch = (input, init) => {
    const url = String(input?.url ?? input);
    if (url.includes('/voice-turns/')) window.__voicePosts.push(url);
    return post(input, init);
  };
}"""

DRAFTS_CUT = """() => window.__retained
    .filter((kept, i, all) => kept.type === 'draft' && all.findIndex((o) => o.id === kept.id) === i)
    .map(({id, disposition, reason, pcm}) => ({id, disposition, reason, pcm}))"""

_OVERLAPS = """() => window.__retained.filter((kept) => kept.type === 'overlap')
    .map(({ids, pcm}) => ({ids, pcm}))"""

# Ends the ramp at the click and plays 300 ms of marker from it, then opens the composer, all in
# one task: samples below the marker's base were said before the click, the rest after it.
_CLICK_WITH_MARKER = """() => {
    const mic = window.__rampMic;
    MARK
    const at = mic.indexNow();
    mic.source.stop();
    const marker = mic.context.createBuffer(1, 4_800, 16_000);
    const data = marker.getChannelData(0);
    for (let i = 0; i < data.length; i += 1) data[i] = mic.sample(MARKER_BASE + i + 1);
    const after = mic.context.createBufferSource();
    after.buffer = marker;
    after.connect(mic.destination);
    after.start();
    mic.source = after;
    document.getElementById("text-toggle").click();
    CLOSE
    return at;
}""".replace("MARKER_BASE", str(_MARKER_BASE)).replace("MARK\n", MARK + "\n").replace(
    "CLOSE", CLOSE.replace("NAME", "__clickDiag")
)


# The worklet's input fed inside the capture context (the D3 ramp input): the graph's clone of the
# microphone becomes a gain node in the render context and `__rampMic` plays there, so the ramp
# reaches the worklet without Chromium's cross-context MediaStream FIFO. Silence keeps the input
# producing frames between ramps, as the ramp microphone's own context does.
_IN_CONTEXT_RAMP = """(() => {
  const native = AudioContext.prototype.createMediaStreamSource;
  AudioContext.prototype.createMediaStreamSource = function (stream) {
    const mic = window.__rampMic;
    const track = stream?.getAudioTracks?.()[0] ?? null;
    if (!mic || !window.__captureLedger?.clones.includes(track)) {
      return native.call(this, stream);
    }
    const context = this;
    const input = context.createGain();
    const keepAlive = context.createConstantSource();
    const silent = context.createGain();
    silent.gain.value = 0;
    keepAlive.connect(silent).connect(input);
    keepAlive.start();
    mic.context = context;
    mic.destination = input;
    mic.play = (samples, base) => context.resume().then(() => new Promise((resolve) => {
      const buffer = context.createBuffer(1, samples, context.sampleRate);
      const data = buffer.getChannelData(0);
      for (let i = 0; i < samples; i += 1) data[i] = mic.sample(base + 1 + i);
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(input);
      source.onended = () => resolve(true);
      source.start();
      mic.source = source;
      mic.startedAt = context.currentTime;
    }));
    mic.indexNow = () => Math.round((context.currentTime - mic.startedAt) * context.sampleRate);
    return input;
  };
})();"""


def _connect_v62(app: AppHarness) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    app.page.evaluate(KEPT_SPY)


def _open_v62(
    request: pytest.FixtureRequest, *, in_context: bool = False, pin_pcm_rate: bool = False,
) -> AppHarness:
    app = cast("AppHarness", request.getfixturevalue("app"))
    if request.param == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
        if pin_pcm_rate:
            simulate_default_audio_rate(app, RATE)
    app.page.add_init_script(RAMP_MICROPHONE)
    if in_context and request.param == "worklet":
        app.page.add_init_script(_IN_CONTEXT_RAMP)
    install_ledger_diag(app)
    app.reopen()
    assert app.page.evaluate("() => window.__therapyCaptureKind") == request.param
    _connect_v62(app)
    if in_context and request.param == "worklet":
        # The worklet's input is fed inside the capture context.
        app.page.wait_for_function(
            "() => window.__rampMic.context === captureGraph.ledger.renderContext",
            timeout=8_000,
        )
    return app


@pytest.fixture(params=CAPTURE_KIND_PARAMS)
def v62_app(request: pytest.FixtureRequest) -> AppHarness:
    return _open_v62(request)


@pytest.fixture(params=CAPTURE_KIND_PARAMS)
def composer_pcm_app(request: pytest.FixtureRequest) -> AppHarness:
    return _open_v62(request, pin_pcm_rate=True)


@pytest.fixture(params=CAPTURE_KIND_PARAMS)
def hands_free_app(request: pytest.FixtureRequest) -> AppHarness:
    return _open_v62(request, in_context=True, pin_pcm_rate=True)


@pytest.fixture(params=DEVICE_RATES[1:])
def device_composer_app(request: pytest.FixtureRequest) -> tuple[AppHarness, int]:
    rate = cast("int", request.param)
    app = cast("AppHarness", request.getfixturevalue("app"))
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(RAMP_MICROPHONE)
    observe_scheduled_render(app, rate, direct_mic=True, tap_input=True)
    app.reopen()
    assert app.page.evaluate("() => window.__therapyCaptureKind") == "worklet"
    _connect_v62(app)
    app.page.wait_for_function(
        "() => window.__rampMic.input?.context === captureGraph.ledger.renderContext", timeout=8_000,
    )
    assert app.page.evaluate("() => window.__rampMic.input.context.sampleRate") == rate
    return app, rate


def _kind(app: AppHarness) -> str:
    return cast("str", app.page.evaluate("() => window.__therapyCaptureKind"))


def _wire(app: AppHarness) -> dict[str, dict[str, int]]:
    return cast("dict[str, dict[str, int]]", app.page.evaluate(_WIRE))


def _misframed(app: AppHarness) -> dict[str, dict[str, int]]:
    """Turns whose opening was not sent exactly once and ended exactly once."""
    return {
        turn_id: phases
        for turn_id, phases in _wire(app).items()
        if phases["begin"] != 1 or phases["end"] != 1
    }


def _drafts(app: AppHarness) -> list[dict[str, object]]:
    return cast("list[dict[str, object]]", app.page.evaluate(DRAFTS_CUT))


def _gesture(app: AppHarness) -> str:
    return cast("str", app.page.evaluate("() => nativeGesture ?? externalNativeId"))


def _tap_and_speak(app: AppHarness, samples: int = 80_000) -> str:
    app.page.locator("#mic").click()
    app.page.wait_for_function(_HELD, timeout=8_000)
    turn_id = _gesture(app)
    app.page.evaluate(f"() => {{ void window.__rampMic.play({samples}, 0); }}")
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 9_600", timeout=8_000
    )
    app.page.wait_for_function(
        f"(id) => ({_WIRE})()[id]?.begin === 1", arg=turn_id, timeout=8_000
    )
    return turn_id


def _open_composer(app: AppHarness) -> int:
    return cast("int", app.page.evaluate(_CLICK_WITH_MARKER))


def _one_draft(app: AppHarness) -> dict[str, object]:
    app.page.wait_for_function(f"() => ({DRAFTS_CUT})().length > 0", timeout=8_000)
    drafts = _drafts(app)
    assert len(drafts) == 1, f"{len(drafts)} drafts cut"
    _let_go(app, cast("str", drafts[0]["id"]))
    return drafts[0]


def _let_go(app: AppHarness, turn_id: str) -> None:
    """The unreleased draft leaves the store and is never posted."""
    app.page.wait_for_function(
        "(id) => !captureRecoveryStore.items().some(({record}) => record.ids.includes(id))",
        arg=turn_id, timeout=8_000,
    )
    posts = cast("list[str]", app.page.evaluate("() => window.__voicePosts"))
    assert not [url for url in posts if turn_id in url], ("an unreleased draft was posted", posts)


def _ack_empty(app: AppHarness, turn_id: object) -> None:
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "status": "rejected",
            "reason": "empty",
        }
    )


def _boundary(pcm: list[int], opened_at: int, through: int) -> dict[str, object]:
    """Where a draft ends against the click: it holds the ramp from its start through `through`
    unbroken, and the marker played from the click is what it holds after it."""
    after = [-sample - _MARKER_BASE for sample in pcm if -sample > _MARKER_BASE]
    return {
        "opened_at_ramp": opened_at,
        "through": through,
        "last_ramp": max(
            (-sample for sample in pcm if 0 < -sample <= _MARKER_BASE), default=0
        ),
        "after_click": len(after),
        "after_unbroken": after == list(range(1, len(after) + 1)),
        "after_edges": [after[:3], after[-3:]],
        "located": locate_with_whole_buffer_inserts(
            pcm, [-index for index in range(1, through + 1)]
        ),
    }


# The native ledger names every draft's end; the worklet's names only a fault.
_CUT_REASON = {"mstp": "source_ended", "worklet": None}


def test_a_composer_draft_holds_what_was_said_through_the_click(
    composer_pcm_app: AppHarness,
) -> None:
    """Everything through the click is in the draft, within the producer's tail bound."""
    app = composer_pcm_app
    poll_render(app, "__clickDiag", 8_000)
    turn_id = _tap_and_speak(app)
    opened_at = _open_composer(app)
    draft = _one_draft(app)
    print(f"CUT_DIAG {json.dumps(ledger_diag(app))}", flush=True)
    evidence = {
        **_boundary(cast("list[int]", draft["pcm"]), opened_at, opened_at),
        "disposition": draft["disposition"],
        "reason": draft["reason"],
    }
    print(f"COMPOSER_DRAFT {json.dumps(evidence)}", flush=True)
    assert draft["id"] == turn_id
    assert cast("dict[str, object]", evidence["located"])["mismatch"] is None, (
        "the draft lost audio said before the composer opened",
        evidence,
    )
    if _kind(app) == "worklet":
        frame_end = _composer_frame_end(app, turn_id, cast("list[int]", draft["pcm"]))
        assert frame_end["proved"], frame_end
        assert frame_end["actual"] == frame_end["expected"], frame_end
    else:
        assert cast("int", evidence["after_click"]) <= _CUT_SAMPLES, (
            "the draft ran past the frame 100 ms after the click",
            evidence,
        )
    assert evidence["after_unbroken"], evidence
    assert draft["disposition"] == "unsent-partial", evidence
    assert draft["reason"] == _CUT_REASON[_kind(app)], evidence
    assert not wire_turns(app), "the drafted turn was sent"
    assert _wire(app) == {turn_id: {"begin": 1, "chunk": 0, "end": 1}}


def test_a_composer_then_a_hide_in_one_task_ends_the_opening_before_teardown(
    v62_app: AppHarness,
) -> None:
    """The composer's own click closes the opening while the channel can still carry its `end`."""
    app = v62_app
    turn_id = _tap_and_speak(app)
    result = cast(
        "dict[str, object]",
        app.page.evaluate(
            """(id) => {
                const channel = window.__rtc.channel();
                const phases = () => channel.sent.map((raw) => JSON.parse(raw))
                    .filter((m) => m.type === 'audio_turn' && m.turn_id === id)
                    .map((m) => m.phase);
                const close = channel.close.bind(channel);
                window.__atClose = null;
                channel.close = () => {
                    window.__atClose ??= phases();
                    close();
                };
                document.getElementById("text-toggle").click();
                window.dispatchEvent(new Event("pagehide"));
                return {inTask: phases(), state: channel.readyState};
            }""",
            turn_id,
        ),
    )
    draft = _one_draft(app)
    at_close = app.page.evaluate("() => window.__atClose")
    state = app.page.evaluate("() => ({turn: Turn.state, rows: nativeRows.size})")
    evidence = {**result, "atClose": at_close, "page": state, "wire": _wire(app)}
    print(f"COMPOSER_THEN_HIDE {json.dumps(evidence)}", flush=True)
    assert result["inTask"] == ["begin", "end"], (
        "the composer's task left the opening unclosed",
        evidence,
    )
    assert at_close in (None, ["begin", "end"]), evidence
    assert draft["id"] == turn_id
    assert _wire(app) == {turn_id: {"begin": 1, "chunk": 0, "end": 1}}, evidence
    assert state == {"turn": "idle", "rows": 0}, evidence


def test_after_a_composer_draft_the_next_press_is_a_normal_turn(
    composer_pcm_app: AppHarness,
) -> None:
    app = composer_pcm_app
    _tap_and_speak(app)
    _open_composer(app)
    drafted = _one_draft(app)
    left = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => ({turn: Turn.state, gesture: nativeGesture ?? externalNativeId,
                rows: nativeRows.size, pressed: document.getElementById("mic")
                    .getAttribute("aria-pressed")})"""
        ),
    )
    assert left == {"turn": "idle", "gesture": None, "rows": 0, "pressed": "false"}, (
        "the composer draft left a turn in flight",
        left,
    )
    # The server's answer to the draft's empty `end`, which frees the channel for the next turn.
    _ack_empty(app, drafted["id"])

    app.page.locator("#mic").click()
    app.page.wait_for_function(_HELD, timeout=8_000)
    assert app.turn["state"] == "capturing"
    app.page.evaluate(
        "() => { window.__rampMic.source.stop(); void window.__rampMic.play(16_000, 16_000); }"
    )
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 8_000", timeout=8_000
    )
    app.page.locator("#mic").click()
    try:
        app.page.wait_for_function(
            """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
                .some((m) => m.type === 'audio_turn' && m.phase === 'end' && m.seq > 1)""",
            timeout=8_000,
        )
    except PlaywrightError:
        pass  # the assertions below name what happened instead
    sent = wire_turns(app)
    drafts = _drafts(app)
    assert len(sent) == 1, (sent.keys(), [d["id"] for d in drafts])
    [(turn_id, pcm)] = sent.items()
    assert turn_id != drafted["id"]
    assert [d["id"] for d in drafts] == [drafted["id"]], (
        "the next press was cut as a draft"
    )
    ramp = [-sample for sample in pcm if sample < 0]
    assert ramp
    assert ramp[0] > 16_000, "the next turn reached back into the drafted one"
    assert not _misframed(app), _wire(app)


@pytest.mark.parametrize("replayed", [False, True], ids=["same-task", "after-audio"])
def test_a_composer_draft_during_a_rebuild_is_cut_once(
    v62_app: AppHarness, replayed: bool
) -> None:
    """A tap pressed while the graph rebuilds, then the composer: one outcome, no recording left."""
    app = v62_app
    pending = cast(
        "dict[str, object] | None",
        app.page.evaluate(
            """(replayed) => {
                // Each press replayed into a graph, with the row id it got there.
                const arms = [];
                const arm = window.armExternalNativeGesture;
                window.armExternalNativeGesture = (atUs, again) => {
                    const ok = arm(atUs, again);
                    arms.push({atUs, replayed: again === true, id: ok ? externalNativeId : null});
                    return ok;
                };
                handleCaptureGraphFailure(captureGraph, "clock_domain");
                const mic = document.getElementById("mic");
                let pressUs = null;
                for (const type of ["pointerdown", "pointerup"]) {
                    const event = new PointerEvent(type, {pointerId: 1, isPrimary: true,
                        button: 0, buttons: type === "pointerdown" ? 1 : 0, clientY: 200,
                        bubbles: true});
                    if (type === "pointerdown") {
                        pressUs = performance.timeOrigin * 1000 + event.timeStamp * 1000;
                    }
                    mic.dispatchEvent(event);
                }
                void window.__rampMic.play(80_000, 0);
                if (replayed) return null;
                // The composer in the press's own task: held for the rebuild (mstp), replayed into
                // a standby promoted by the press and still open there (worklet), or handed with
                // its row to the graph's dock (b1af62b3): this tap's row, by its press time.
                const handed = arms.find((a) => a.replayed && a.atUs === pressUs && a.id);
                const row = handed && nativeRows.get(handed.id);
                const press = {held: pendingLedgerPress?.mode ?? null, replayed: externalNativeId,
                    handedOff: row && !row.ended ? handed.id : null};
                document.getElementById("text-toggle").click();
                return press;
            }""",
            replayed,
        ),
    )
    if replayed:
        app.page.wait_for_function(_HELD, timeout=8_000)
        start = cast("int", app.page.evaluate("() => window.__rampMic.indexNow()"))
        app.page.wait_for_function(
            f"() => window.__rampMic.indexNow() >= {start + 9_600}", timeout=8_000
        )
        app.page.evaluate('() => document.getElementById("text-toggle").click()')
    else:
        assert pending is not None
        assert (
            pending["held"] == "tap"
            or pending["replayed"] is not None
            or pending["handedOff"] is not None
        ), pending
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    try:
        app.page.wait_for_function(
            f"""() => !nativeRows.size && !pendingLedgerPress
                && (({DRAFTS_CUT})().length
                    || document.querySelector('[data-voice-capture-failed]') !== null)""",
            timeout=8_000,
        )
    except PlaywrightError:
        pass  # the assertions below name what was left
    state = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => ({turn: Turn.state, rows: nativeRows.size, pending: pendingLedgerPress,
                gesture: nativeGesture ?? externalNativeId,
                pressed: document.getElementById("mic").getAttribute("aria-pressed")})"""
        ),
    )
    drafts = _drafts(app)
    evidence = {
        "press": pending,
        "state": state,
        "drafts": [len(cast("list[int]", d["pcm"])) for d in drafts],
        "sent": list(wire_turns(app)),
        "wire": _wire(app),
    }
    print(f"REBUILD_DRAFT {json.dumps(evidence)}", flush=True)
    left = {k: state[k] for k in ("rows", "pending", "gesture")}
    assert left == {"rows": 0, "pending": None, "gesture": None}, (
        "the recording outlived the composer",
        evidence,
    )
    assert state["pressed"] == "false", evidence
    assert not wire_turns(app), ("the drafted recording was sent", evidence)
    assert not _misframed(app), evidence
    if replayed:
        assert len(drafts) == 1, ("the recording was not cut exactly once", evidence)
    else:
        assert len(drafts) <= 1, ("the recording was cut twice", evidence)
    for draft in drafts:
        assert draft["disposition"] == "unsent-partial", evidence
        _let_go(app, cast("str", draft["id"]))



def _composer_frame_end(app: AppHarness, turn_id: str, pcm: list[int]) -> dict[str, object]:
    return cast("dict[str, object]", app.page.evaluate("""({id, pcm}) => {
      RESOLVED_INPUT_HELPER
      const input = window.__ledgerDiag;
      const draft = input.inputs.find(event => event.type === 'draft' && event.id === id);
      const pending = draft?.frameMapping;
      const mapping = resolved_mapping(pending, input.inputs);
      if (!mapping?.mappingValid) return {proved: false, mapping};
      const reads = input.reads.filter(read => read.frameEpoch === mapping.epoch
        && read.sourceEpoch === mapping.sourceEpoch);
      const blocks = reads.flatMap(read => {let offset = read.first; return read.frameBlocks.map(block => {
        const positioned = {...block, offset}; offset += block.length; return positioned;
      });});
      const holding = blocks.find(block => block.firstFrame <= mapping.frameHigh
        && mapping.frameHigh < block.firstFrame + block.length);
      if (!holding) return {proved: false, mapping};
      const target = holding.firstFrame + holding.length + Math.ceil(mapping.rate * 0.100);
      const endBlock = blocks.find(block => block.firstFrame + block.length >= target);
      if (!endBlock) return {proved: false, mapping, target};
      const signal = [];
      for (const read of reads) for (const [offset, first, length, step] of read.runs) {
        for (let i = 0; i < length; i++) signal[read.first + offset + i] = first + step * i;
      }
      const sounded = pcm.findIndex(sample => sample < 0);
      const anchor = sounded < 0 ? -1 : signal.indexOf(pcm[sounded]);
      const first = anchor - sounded, end = first + pcm.length;
      const lastBlock = blocks.find(block => block.offset <= end - 1
        && end - 1 < block.offset + block.length);
      const proved = sounded >= 0 && anchor >= sounded && !!lastBlock
        && pcm.every((sample, i) => sample === signal[first + i]);
      return {proved, first, end, expected: endBlock.firstFrame + endBlock.length,
        actual: proved ? lastBlock.firstFrame + end - lastBlock.offset : null,
        mapping, holdingEnd: holding.firstFrame + holding.length, target,
        bufferEnd: endBlock.offset + endBlock.length};
    }""".replace("RESOLVED_INPUT_HELPER", RESOLVED_MAPPING_JS), {"id": turn_id, "pcm": pcm}))


def test_a_composer_draft_during_a_hands_free_turn_is_cut_there(
    hands_free_app: AppHarness,
) -> None:
    """A hands-free turn's bounds come from the voice meter: the worklet cuts it at once, short of
    the click by at most the batch not yet received; the processor, whose hands-free turn has no
    sample index, takes the release-style cut, at the end of the frame 100 ms past the click."""
    app = hands_free_app
    observe_ledger_reasons(app)
    app.page.locator("#hands-free").click()
    speak_in_band(app)
    app.page.evaluate("() => { void window.__rampMic.play(16_000, 0); }")
    app.page.wait_for_function(_HELD, timeout=8_000)
    turn_id = _gesture(app)
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 9_600", timeout=8_000
    )
    app.page.wait_for_function(
        f"(id) => ({_WIRE})()[id]?.begin === 1", arg=turn_id, timeout=8_000
    )
    opened_at = _open_composer(app)
    draft = _one_draft(app)
    through = opened_at - (_RENDER_BATCH if _kind(app) == "worklet" else 0)
    evidence = {
        **_boundary(decode_speech_band(cast("list[int]", draft["pcm"])), opened_at, through),
        "disposition": draft["disposition"],
        "reason": draft["reason"],
    }
    print(f"HANDS_FREE_DRAFT {json.dumps(evidence)}", flush=True)
    assert draft["id"] == turn_id
    assert cast("dict[str, object]", evidence["located"])["mismatch"] is None, (
        "the draft lost audio said before its cut",
        evidence,
    )
    if _kind(app) == "worklet":
        frame_end = _composer_frame_end(app, turn_id, cast("list[int]", draft["pcm"]))
        assert frame_end["proved"], frame_end
        assert frame_end["actual"] == frame_end["expected"], frame_end
    else:
        assert cast("int", evidence["after_click"]) <= _CUT_SAMPLES, evidence
    assert evidence["after_unbroken"], evidence
    assert draft["disposition"] == "unsent-partial", evidence
    reasons = {_CUT_REASON[_kind(app)]}
    if _kind(app) == "mstp":
        # The composer closes the microphone at the cut, perhaps before its count of lost frames
        # arrives. The ledger then calls the uncounted end a drop.
        reasons.add("producer_drop")
    assert draft["reason"] in reasons, evidence
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 16_000 + 32_000", timeout=8_000
    )
    assert not wire_turns(app), ("the drafted turn was sent", evidence)
    assert _wire(app) == {turn_id: {"begin": 1, "chunk": 0, "end": 1}}, evidence
    assert len(_drafts(app)) == 1, evidence
    _ack_empty(app, turn_id)

    app.page.evaluate("() => { void window.__rampMic.play(16_000, 16_000); }")
    try:
        app.page.wait_for_function(
            """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
                .some((m) => m.type === 'audio_turn' && m.phase === 'end' && m.seq > 1)""",
            timeout=8_000,
        )
    except PlaywrightError:
        pass  # the assertions below name what happened instead
    sent = wire_turns(app)
    assert len(sent) == 1, (list(sent), [d["id"] for d in _drafts(app)], ledger_reasons(app))
    [next_pcm] = sent.values()
    next_ramp = [-sample for sample in decode_speech_band(next_pcm) if sample < 0]
    assert next_ramp, "the next turn carried none of what was said"
    assert next_ramp[0] > 16_000, "the next turn reached back into the drafted one"
    assert len(_drafts(app)) == 1
    assert not _misframed(app), _wire(app)


_STALL = {
    "mstp": "window.__rampMic.context.suspend()",
    "worklet": "captureContext.suspend()",
}


def test_a_composer_draft_whose_audio_stops_arriving_still_ends(
    composer_pcm_app: AppHarness,
) -> None:
    """The cut waits for what was said through the click; if it never arrives, the draft ends with
    what had arrived: at the worklet source's end, or at the native release deadline (11 s)."""
    app = composer_pcm_app
    turn_id = _tap_and_speak(app)
    kind = _kind(app)
    opened_at = cast(
        "int",
        app.page.evaluate(
            f"""async () => {{
                await {_STALL[kind]};
                // A frame already on its way would prove the cut at once.
                await new Promise((resolve) => setTimeout(resolve, 100));
                const at = window.__rampMic.indexNow();
                document.getElementById("text-toggle").click();
                return at;
            }}"""
        ),
    )
    try:
        app.page.wait_for_function(f"() => ({DRAFTS_CUT})().length > 0", timeout=14_000)
    except PlaywrightError:
        pass  # the assertions below name what was left
    state = cast(
        "dict[str, object]",
        app.page.evaluate("() => ({turn: Turn.state, rows: nativeRows.size})"),
    )
    drafts = _drafts(app)
    evidence: dict[str, object] = {
        "state": state,
        "drafts": [(d["reason"], d["disposition"]) for d in drafts],
        "wire": _wire(app),
    }
    print(f"STALLED_DRAFT {json.dumps(evidence)}", flush=True)
    assert len(drafts) == 1, ("the draft never ended", evidence)
    [draft] = drafts
    # Worklet: the render lags capture by up to the tail, and its last batch never arrives.
    through = opened_at - (
        _TAIL_SAMPLES + _RENDER_BATCH if kind == "worklet" else _STALLED_FRAMES
    )
    evidence |= _boundary(cast("list[int]", draft["pcm"]), opened_at, through)
    print(f"STALLED_BOUNDARY {json.dumps(evidence)}", flush=True)
    assert draft["id"] == turn_id
    assert draft["reason"] == ("source_ended" if kind == "worklet" else "deadline"), evidence
    assert draft["disposition"] == "unsent-partial", evidence
    assert cast("dict[str, object]", evidence["located"])["mismatch"] is None, (
        "the draft lost audio that had arrived",
        evidence,
    )
    assert state == {"turn": "idle", "rows": 0}, evidence
    assert not wire_turns(app), evidence
    assert _wire(app) == {turn_id: {"begin": 1, "chunk": 0, "end": 1}}, evidence
    _let_go(app, turn_id)


@pytest.mark.parametrize("gap_ms", [50, 250])
def test_a_press_soon_after_a_composer_draft(composer_pcm_app: AppHarness, gap_ms: int) -> None:
    """R9.1: the press is an ordinary turn beside the draft. On the worklet a press inside the
    draft's 100 ms tail splits it at the press (F-1): the draft ends where the turn starts, and the
    turn is sent whole."""
    app = composer_pcm_app
    poll_render(app, "__clickDiag", 8_000)
    first = _tap_and_speak(app)
    opened_at = cast(
        "int",
        app.page.evaluate(
            """(gap) => {
                MARK
                const at = window.__rampMic.indexNow();
                document.getElementById("text-toggle").click();
                CLOSE
                setTimeout(() => {
                    const mic = document.getElementById("mic");
                    for (const type of ["pointerdown", "pointerup"]) {
                        mic.dispatchEvent(new PointerEvent(type, {pointerId: 2, isPrimary: true,
                            button: 0, buttons: type === "pointerdown" ? 1 : 0, clientY: 200,
                            bubbles: true}));
                    }
                }, gap);
                return at;
            }""".replace("MARK", MARK).replace("CLOSE", CLOSE.replace("NAME", "__clickDiag")),
            gap_ms,
        ),
    )
    app.page.wait_for_function(
        f"(id) => ({_WIRE})()[id]?.end === 1", arg=first, timeout=8_000
    )
    _ack_empty(app, first)
    app.page.wait_for_function(
        f"(first) => nativeGesture && nativeGesture !== first && ({_HELD})()",
        arg=first,
        timeout=8_000,
    )
    second = _gesture(app)
    start = cast("int", app.page.evaluate("() => window.__rampMic.indexNow()"))
    app.page.wait_for_function(
        f"() => window.__rampMic.indexNow() >= {start + 6_400}", timeout=8_000
    )
    poll_render(app, "__releaseDiag", 2_000)
    app.page.wait_for_function(
        f"() => window.__rampMic.indexNow() >= {start + 8_000}", timeout=8_000
    )
    released_at = cast(
        "int",
        app.page.evaluate(
            """() => {
                MARK
                const at = window.__rampMic.indexNow();
                const mic = document.getElementById("mic");
                for (const type of ["pointerdown", "pointerup"]) {
                    mic.dispatchEvent(new PointerEvent(type, {pointerId: 3, isPrimary: true,
                        button: 0, buttons: type === "pointerdown" ? 1 : 0, clientY: 200,
                        bubbles: true}));
                }
                CLOSE
                return at;
            }""".replace("MARK", MARK).replace("CLOSE", CLOSE.replace("NAME", "__releaseDiag"))
        ),
    )
    try:
        app.page.wait_for_function(
            f"""() => !nativeRows.size && (({_OVERLAPS})().length
                || (window.__rtc.channel()?.sent || []).map(JSON.parse)
                    .some((m) => m.type === 'audio_turn' && m.phase === 'end' && m.seq > 1))""",
            timeout=8_000,
        )
    except PlaywrightError:
        pass  # the assertions below name what happened instead
    sent = wire_turns(app)
    drafts = _drafts(app)
    overlaps = cast("list[dict[str, object]]", app.page.evaluate(_OVERLAPS))
    evidence = {
        "kind": _kind(app),
        "gap_ms": gap_ms,
        "opened_at": opened_at,
        "released_at": released_at,
        "sent": {k: len(v) for k, v in sent.items()},
        "drafts": [
            (d["id"] == first, max(-v for v in cast("list[int]", d["pcm"])))
            for d in drafts
        ],
        "overlaps": [(o["ids"], len(cast("list[int]", o["pcm"]))) for o in overlaps],
        "wire": _wire(app),
    }
    print(f"SUCCESSOR {json.dumps(evidence)}", flush=True)
    print(f"CUT_DIAG {json.dumps(ledger_diag(app))}", flush=True)
    assert not _misframed(app), ("an opening was left without its end", evidence)
    assert not overlaps, evidence
    assert [d["id"] for d in drafts] == [first], evidence
    assert list(sent) == [second], evidence
    draft_pcm = cast("list[int]", drafts[0]["pcm"])
    draft_ramp = [-sample for sample in draft_pcm if sample < 0]
    if _kind(app) == "worklet" and gap_ms == 250:
        frame_end = _composer_frame_end(app, first, draft_pcm)
        assert frame_end["proved"], frame_end
        assert frame_end["actual"] == frame_end["expected"], frame_end
    else:
        assert draft_ramp[-1] <= opened_at + _CUT_SAMPLES, evidence
    assert (
        locate_with_whole_buffer_inserts(
            draft_pcm, [-index for index in range(1, opened_at + 1)]
        )["mismatch"]
        is None
    ), ("the draft lost audio", evidence)
    sent_ramp = [-sample for sample in sent[second] if sample < 0]
    assert sent_ramp[0] > draft_ramp[-1], (
        "the turn reached into the draft",
        evidence,
    )
    assert (
        locate_with_whole_buffer_inserts(
            sent[second], [-index for index in range(sent_ramp[0], released_at + 1)]
        )["mismatch"]
        is None
    ), ("the sent turn lost audio", evidence)
    if gap_ms == 50 and evidence["kind"] == "worklet":
        # F-1: the press inside the draft's tail splits it there, so nothing between them is lost.
        assert sent_ramp[0] == draft_ramp[-1] + 1, ("a gap between the draft and the turn", evidence)


_SWITCH_RAMP = """(samples, base) => {
  const mic = window.__rampMic;
  const input = mic.input;
  const previous = input.scheduledRamp;
  const source = input.rampSource;
  void mic.play(samples, base);
  const next = input.scheduledRamp;
  source.stop(next.first / next.rate);
  previous.end = Math.min(previous.end, next.first);
  window.__composerRamps ??= [previous];
  window.__composerRamps.push(next);
}"""

_PRESS_MIC = """(pointerId) => {
  const mic = document.getElementById("mic");
  for (const type of ["pointerdown", "pointerup"]) {
    mic.dispatchEvent(new PointerEvent(type, {pointerId, isPrimary: true,
      button: 0, buttons: type === "pointerdown" ? 1 : 0, clientY: 200, bubbles: true}));
  }
}"""


def _device_click(app: AppHarness, *, marker: bool, gap: int | None) -> int:
    return cast("int", app.page.evaluate(
        """({marker, gap}) => {
          const {context} = window.__rampMic.input;
          const click = Math.round(context.currentTime * context.sampleRate);
          if (marker) (SWITCH_RAMP)(4800, 21);
          document.getElementById("text-toggle").click();
          if (gap !== null) setTimeout(() => (PRESS_MIC)(2), gap);
          return click;
        }""".replace("SWITCH_RAMP", _SWITCH_RAMP).replace("PRESS_MIC", _PRESS_MIC),
        {"marker": marker, "gap": gap},
    ))


def _device_mapping(
    app: AppHarness, events: list[dict[str, object]], kind: str,
) -> dict[str, object]:
    event = next(item for item in events if item["type"] == kind)
    mapping = cast("dict[str, object]", resolved_mapping(app, event["frameMapping"], events))
    assert mapping["mappingValid"], (kind, mapping)
    return mapping


def _device_cut(
    app: AppHarness, turn_id: str, closing: str, rate: int,
) -> tuple[int, int, int]:
    events = [item for item in render_inputs(app) if item["id"] == turn_id]
    arm = next(item for item in events if item["type"] == "arm")
    auto = arm.get("pressSample") is not None
    [source] = render_sources(app, include_pcm=False)
    frames = cast("list[int]", source["frames"])
    lengths = cast("list[int]", source["lengths"])
    blocks = list(zip(frames, lengths, strict=True))
    # Input-owned cuts. Manual gestures use their render marks. The voice meter supplies a
    # source index and the 400 ms lookback for auto; this fixture starts with one live source.
    if auto:
        assert arm["source"] == source["source"], arm
        assert all(frame + size == following for (frame, size), following in
                   zip(blocks[:-1], frames[1:], strict=True)), blocks
        lookback = rate * 400 // 1_000
        first = frames[0] + max(0, cast("int", arm["pressSample"]) - lookback)
        if closing == "release":
            release = next(item for item in events if item["type"] == closing)
            return first, frames[0] + cast("int", release["releaseSample"]), 0
    else:
        press = _device_mapping(app, events, "arm")
        assert press["epoch"] == source["frameEpoch"], press
        assert press["sourceEpoch"] == source["sourceEpoch"], press
        first = cast("int", press["frameLow"])
    end = _device_mapping(app, events, closing)
    assert end["epoch"] == source["frameEpoch"], end
    assert end["sourceEpoch"] == source["sourceEpoch"], end
    assert end["rate"] == rate, end
    high = cast("int", end["frameHigh"])
    held_end = next(frame + size for frame, size in blocks if frame <= high < frame + size)
    required = held_end + math.ceil(RENDER_TAIL_US * rate / 1_000_000)
    stop = next(frame + size for frame, size in blocks if frame + size >= required)
    return first, stop, high


def _assert_device_composer_pcm(
    app: AppHarness, pcm: list[int], first: int, end: int,
) -> None:
    [source] = render_sources(app, include_pcm=False)
    positions = [
        frame + offset
        for frame, length in zip(cast("list[int]", source["frames"]),
                                 cast("list[int]", source["lengths"]), strict=True)
        for offset in range(length)
    ]
    cut = {"source": cast("int", source["source"]), "first": positions.index(first),
           "end": positions.index(end - 1) + 1}
    schedules = cast("list[dict[str, int]]", app.page.evaluate("""() =>
      window.__composerRamps ?? [window.__rampMic.input.scheduledRamp]
    """))
    witness = input_audibility(app, first, end)
    assert assert_scheduled_render_pcm(
        app, pcm, cut, schedules[0], following=tuple(schedules[1:]), audibility=witness,
    ) == (first, end)


def _wait_device_wire(app: AppHarness) -> None:
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some(m => m.type === 'audio_turn' && m.phase === 'end' && m.seq > 1)""",
        timeout=8_000,
    )


@pytest.mark.parametrize("shape", ["click", "next", "hands-free", "50", "250"])
def test_a_composer_draft_holds_the_scheduled_device_rate_audio(
    device_composer_app: tuple[AppHarness, int], shape: str,
) -> None:
    app, rate = device_composer_app
    gap = int(shape) if shape in ("50", "250") else None
    if shape == "hands-free":
        app.page.locator("#hands-free").click()
        app.page.evaluate("() => { void window.__rampMic.play(16_000, 0); }")
        app.page.wait_for_function(_HELD, timeout=8_000)
        turn_id = _gesture(app)
        app.page.wait_for_function("() => window.__rampMic.indexNow() >= 9_600", timeout=8_000)
        app.page.wait_for_function(f"(id) => ({_WIRE})()[id]?.begin === 1", arg=turn_id, timeout=8_000)
    else:
        turn_id = _tap_and_speak(app)
    click = _device_click(app, marker=gap is None, gap=gap)
    second = None
    successor_at = None
    if gap is not None:
        app.page.wait_for_function(f"(id) => ({_WIRE})()[id]?.end === 1", arg=turn_id, timeout=8_000)
        _ack_empty(app, turn_id)
        app.page.wait_for_function(f"(id) => nativeGesture && nativeGesture !== id && ({_HELD})()",
                                   arg=turn_id, timeout=8_000)
        second = _gesture(app)
        successor_at = cast("int", app.page.evaluate("() => window.__rampMic.indexNow()"))
    draft = _one_draft(app)
    assert draft["id"] == turn_id
    assert draft["disposition"] == "unsent-partial", draft["disposition"]
    assert draft["reason"] is None, draft["reason"]
    assert _wire(app)[turn_id] == {"begin": 1, "chunk": 0, "end": 1}
    assert turn_id not in wire_turns(app)

    first, draft_end, high = _device_cut(app, turn_id, "draft", rate)
    if gap is not None:
        assert second is not None
        events = [item for item in render_inputs(app) if item["id"] == second]
        second_opening = cast("int", _device_mapping(app, events, "arm")["frameLow"])
        if gap == 50:
            assert click <= second_opening < draft_end, (click, second_opening, draft_end)
            draft_end = second_opening
        else:
            assert second_opening >= draft_end, (second_opening, draft_end)
    assert first <= click <= draft_end, (first, click, high, draft_end)
    print("COMPOSER_DRAFT_CUT", shape, rate, first, click, high, draft_end, flush=True)
    draft_pcm = cast("list[int]", draft["pcm"])
    if shape in ("click", "hands-free"):
        _assert_device_composer_pcm(app, draft_pcm, first, draft_end)
    if shape == "click":
        assert _wire(app) == {turn_id: {"begin": 1, "chunk": 0, "end": 1}}
        return

    if shape == "hands-free":
        app.page.wait_for_function("() => window.__rampMic.indexNow() >= 48_000", timeout=8_000)
        assert not wire_turns(app)
        assert len(_drafts(app)) == 1
        _ack_empty(app, turn_id)
        app.page.evaluate("() => { void (SWITCH_RAMP)(16_000, 39); }".replace("SWITCH_RAMP", _SWITCH_RAMP))
    elif shape == "next":
        left = app.page.evaluate("""() => ({turn: Turn.state, gesture: nativeGesture ?? externalNativeId,
          rows: nativeRows.size, pressed: document.getElementById("mic").getAttribute("aria-pressed")})""")
        assert left == {"turn": "idle", "gesture": None, "rows": 0, "pressed": "false"}, left
        _ack_empty(app, turn_id)
        app.page.locator("#mic").click()
        app.page.wait_for_function(_HELD, timeout=8_000)
        assert app.turn["state"] == "capturing"
        second = _gesture(app)
        app.page.evaluate(f"({_SWITCH_RAMP})(16_000, 39)")
        app.page.wait_for_function("() => window.__rampMic.indexNow() >= 8_000", timeout=8_000)
        app.page.locator("#mic").click()
    else:
        assert successor_at is not None
        app.page.wait_for_function("(at) => window.__rampMic.indexNow() >= at",
                                   arg=successor_at + 8_000, timeout=8_000)
        app.page.evaluate(_PRESS_MIC, 3)
    _wait_device_wire(app)
    sent = wire_turns(app)
    if shape == "hands-free":
        [second] = sent
    assert second is not None
    assert list(sent) == [second], list(sent)
    assert second != turn_id
    assert [item["id"] for item in _drafts(app)] == [turn_id]
    assert not app.page.evaluate(_OVERLAPS)
    assert not _misframed(app), _wire(app)
    opening, end, _ = _device_cut(app, second, "release", rate)
    assert opening >= draft_end, (opening, draft_end)
    if gap == 50:
        assert opening == draft_end, (opening, draft_end)
    print("COMPOSER_WIRE_CUT", shape, rate, opening, end, flush=True)
    _assert_device_composer_pcm(app, sent[second], opening, end)
    if shape != "hands-free":
        _assert_device_composer_pcm(app, draft_pcm, first, draft_end)
