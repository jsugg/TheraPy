"""One thought with a thinking pause stays one hands-free recording when Smart Turn says it goes on.

Speech, 1.8 s of silence and more speech are played into the shipped capture-v62 page. The
server's `/api/voice/turn-complete` answers each pause; with "extend" then "commit" the owner
sends one voice message holding both halves sample for sample. A failed check keeps the same
pause intact and ends a longer silence after two seconds.
Both detectors run: Silero (`neural_vad`) and the energy detector it falls back to.
"""

from __future__ import annotations

import json
import wave
from os import getenv
from pathlib import Path
from typing import TypedDict, cast

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    open_ramp_microphone,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.test_handsfree_silero_vad import (
    _uploads,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.worklet_capture import connect_worklet_ramp, open_worklet_ramp

pytestmark = [pytest.mark.dom, pytest.mark.realtime_audio]

_AUDIO = Path(__file__).resolve().parents[2] / "data/audio"
_RATE = 16_000
_WORKLET = bool(getenv("THERAPY_DOM_CAPTURE_WORKLET"))
_PAUSE_MS = 1_800

_PLAYER = """
window.__playPcm = pcm => {
  const mic = window.__rampMic;
  const {context, node} = mic.input ?? {context: mic.context, node: mic.destination};
  return context.resume().then(() => new Promise(resolve => {
    const buffer = context.createBuffer(1, pcm.length, 16000);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) data[i] = pcm[i] < 0 ? (pcm[i] - 0.5) / 32768 : (pcm[i] + 0.5) / 32767;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(node);
    source.onended = () => resolve(true);
    source.start();
  }));
};
window.__edges = [];
window.__checks = [];
window.__settled = [];
const applied = window.applyGraphEffect;
window.applyGraphEffect = (graph, effect) => {
  if (graph === captureGraph && (effect.type === "detector" || effect.name === "capture.vad")) {
    __edges.push({type: effect.type, edge: effect.edge, state: effect.state, at: performance.now()});
  }
  if (["publication", "sealed", "draft", "fault", "not-recorded", "refused", "capture-abandoned"].includes(effect.type)) {
    __settled.push({type: effect.type, reason: effect.reason, id: effect.id, at: performance.now()});
  }
  return applied(graph, effect);
};
const fetched = window.fetch;
window.fetch = async (url, options) => {
  if (String(url).includes("/api/voice/turn-complete")) {
    const check = {at: performance.now(), bytes: options?.body?.byteLength,
      type: options?.headers?.["Content-Type"]};
    __checks.push(check);
    options.signal.addEventListener("abort", () => {
      check.cancelledBySpeech = options.signal.reason === "abort";
    }, {once: true});
    const response = await fetched(url, options);
    if (response.ok && (await response.clone().json()).decision === "extend") {
      await new Promise(resolve => setTimeout(resolve, 1167));
    }
    return response;
  }
  return fetched(url, options);
};
"""


def _spoken(name: str) -> list[int]:
    with wave.open(str(_AUDIO / name)) as clip:
        assert clip.getframerate() == _RATE
        frames = clip.readframes(clip.getnframes())
    pcm = [int.from_bytes(frames[i : i + 2], "little", signed=True) for i in range(0, len(frames), 2)]
    loud = [i for i, v in enumerate(pcm) if abs(v) > 0.01 * 32768]
    return pcm[loud[0] : loud[-1] + 1]


#: What the owner says: a sentence, a 1.8 s thinking pause, and its continuation.
_SAID = _spoken("one_sentence_16k.wav") + [0] * (_RATE * _PAUSE_MS // 1000) + _spoken("dia-largo.wav")
_FIRST = len(_spoken("one_sentence_16k.wav"))


class _Check(TypedDict):
    cancelledBySpeech: bool
    at: float
    bytes: int
    type: str


class _Edge(TypedDict):
    type: str
    edge: str | None
    state: str | None
    at: float


class _Seen(TypedDict):
    edges: list[_Edge]
    checks: list[_Check]
    settled: list[dict[str, object]]


def _answer(answers: list[str | int | None], held: list[Route]):
    def answer(route: Route) -> None:
        outcome = answers.pop(0) if answers else "commit"
        if outcome is None:
            held.append(route)
        elif isinstance(outcome, int):
            route.fulfill(status=outcome, content_type="application/json", body='{"detail": "down"}')
        else:
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"decision": outcome, "probability": 0.9 if outcome == "commit" else 0.1}),
            )

    return answer


def _speak(app: AppHarness, answers: list[str | int | None], vad: str, *, long_pause: bool = False) -> tuple[dict[str, list[int]], _Seen]:
    held: list[Route] = []
    app.page.route("**/api/voice/turn-complete", _answer(answers, held))
    uploaded = _uploads(app)
    if _WORKLET:
        open_worklet_ramp(app, device_rate=_RATE)
        connect_worklet_ramp(app)
    else:
        open_ramp_microphone(app)
        go_live(app)
    p = app.page
    p.evaluate(_PLAYER)
    p.click("#hands-free")
    p.wait_for_function("() => __edges.some(e => e.state !== undefined)", timeout=30_000)
    assert p.evaluate("() => __edges.filter(e => e.state).map(e => e.state)") == [vad]
    said = _SAID[:_FIRST] + [0] * _RATE + _SAID[_FIRST:] if long_pause else _SAID
    p.evaluate("pcm => __playPcm(pcm)", said + [0] * (_RATE * 3))
    p.wait_for_function("() => Turn.state !== 'capturing'", timeout=10_000)
    # The server accepts each message, which lets the page send the next one.
    turns: dict[str, list[int]] = {}
    acked: set[str] = set()
    for _ in range(40):
        sent = wire_turns(app)
        spoken = cast("list[str]", p.evaluate("() => __settled.map(e => e.id)"))
        turns = dict(sorted((sent | uploaded).items(), key=lambda turn: spoken.index(turn[0])))
        ended = {m["turn_id"] for m in app.sent_on_every_peer() if m.get("type") == "audio_turn" and m.get("phase") == "end"}
        for turn in wire_turn_order(app):
            if turn in ended and turn in sent and turn not in acked:
                acked.add(turn)
                app.receive({"type": "audio_turn_ack", "turn_id": turn, "status": "accepted",
                             "acceptance": "durable_audio", "session_id": "test-session"})
        if (
            acked | uploaded.keys() >= turns.keys()
            and any(_at(pcm, _SAID[:_FIRST]) is not None for pcm in turns.values())
            and any(_at(pcm, _SAID[_FIRST + _RATE * _PAUSE_MS // 1000 :]) is not None for pcm in turns.values())
        ):
            break
        p.wait_for_timeout(250)
    for route in held:
        try:
            route.abort()
        except Exception:  # noqa: BLE001 - the page already gave up on it
            pass
    return turns, cast("_Seen", p.evaluate(
        "() => ({edges: __edges, checks: __checks, settled: __settled})"
    ))


def _at(pcm: list[int], part: list[int]) -> int | None:
    return next((
        i for i in range(len(pcm) - len(part) + 1)
        if pcm[i] == part[0] and pcm[i : i + len(part)] == part
    ), None)


_DETECTORS = [pytest.param("ready", marks=pytest.mark.neural_vad, id="silero"), pytest.param("failed", id="energy")]


@pytest.mark.parametrize("vad", _DETECTORS)
@pytest.mark.parametrize("answer", ["extend", 503, None], ids=["late-extend", "unavailable", "no-answer"])
def test_whole_thought_stays_one_message(app: AppHarness, vad: str, answer: str | int | None) -> None:
    turns, seen = _speak(app, [answer, "commit"], vad)

    assert len(turns) == 1, ({turn: len(pcm) for turn, pcm in turns.items()}, seen)
    (pcm,) = turns.values()
    assert _at(pcm, _SAID) is not None, "the message lost, changed or padded samples of what was said"
    assert len(seen["checks"]) == 2, seen
    app.page.evaluate("() => window.telemetry.flush()")
    sources = [e["provenance"] for e in app.telemetry_events if e["name"] == "voice_turn_check"]
    # On a busy relay the HTTP deadline can win before resumed speech reaches the page.
    no_answer = "abort" if seen["checks"][0]["cancelledBySpeech"] else "timeout"
    assert sources == [{503: "unavailable", None: no_answer, "extend": "model"}[answer], "model"]
    for check in seen["checks"]:
        assert check["type"] == "audio/pcmu"
        assert 0 < check["bytes"] <= 6 * _RATE


@pytest.mark.parametrize("vad", _DETECTORS)
@pytest.mark.parametrize("failure", [500, None], ids=["server-error", "no-answer"])
def test_a_check_that_fails_ends_the_turn_at_the_pause_within_its_bound(
    app: AppHarness, vad: str, failure: int | None
) -> None:
    turns, seen = _speak(app, [failure, "commit"], vad, long_pause=True)

    first_check = seen["checks"][0]["at"]
    first_endpoint = next(e["at"] for e in seen["edges"] if e["edge"] == "endpoint")
    waited = first_endpoint - first_check
    expected_ms = 1500
    assert expected_ms - 100 <= waited <= expected_ms + 150, (
        f"the turn ended {waited:.0f} ms after the check was sent"
    )
    assert len(turns) == 2, ({turn: len(pcm) for turn, pcm in turns.items()}, seen)
    first, second = turns.values()
    assert _at(first, _SAID[:_FIRST]) is not None, "the first half lost or changed samples"
    assert _at(second, _SAID[-len(_spoken("dia-largo.wav")) :]) is not None, "the second half lost samples"
