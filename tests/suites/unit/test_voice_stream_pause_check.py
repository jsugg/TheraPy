"""Pause-check wire, spool and Smart Turn HTTP parity."""

from __future__ import annotations

import asyncio
import json
import struct
import subprocess
import threading
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import HTTPException, Request
from starlette.types import Message

from tests.suites.unit.test_voice_stream_meta import (
    _Accepts,  # pyright: ignore[reportPrivateUsage]
    _drive,  # pyright: ignore[reportPrivateUsage]
    _Peer,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.unit.test_voice_stream_transport_js import (
    _node,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.voice_stream_client import CAPTURE, serve, sha256, speech
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore
from therapy.server import app as app_module
from therapy.voice import stream_ingest, stream_wire

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]


def test_spool_slice_keeps_present_pcm_across_gaps_and_cancellations() -> None:
    spool = stream_wire.TurnSpool()
    left, right = speech(1600), speech(1600, seed=2)
    assert spool.append(0, left) == "appended"
    assert spool.mark("gap", 1600, 1700) == "recorded"
    assert spool.append(1700, right) == "appended"
    assert spool.mark("cancelled", 1720, 1730) == "recorded"
    expected = left[2 * 1550:] + right[:40] + right[60:140]
    resident = spool.spooled_bytes
    assert spool.slice_pcm(1550, 1770) == expected
    assert spool.slice_pcm(1600, 1700) == b""
    assert spool.slice_pcm(1720, 1730) == b""
    assert spool.slice_pcm(0, 3301) is None
    assert spool.slice_pcm(-1, 1700) is None
    assert spool.slice_pcm(1700, 1700) is None
    assert spool.spooled_bytes == resident
    assert spool.acked_samples == 3300
    assert spool.end(1550, 1770, sha256(expected)).pcm == expected
    assert spool.slice_pcm(1550, 1770) is None

    too_long = stream_wire.TurnSpool()
    chunk = bytes(3200)
    for first in range(0, 129600, 1600):
        assert too_long.append(first, chunk) == "appended"
    assert too_long.slice_pcm(0, 129600) == b""
    too_long.refuse("capacity")
    assert too_long.slice_pcm(0, 1600) is None


def test_python_mulaw_matches_the_browser_at_every_pcm16_value() -> None:
    golden = struct.pack("<5h", 0, 1000, -1000, 32767, -32768)
    assert pipeline.encode_mulaw_pcm16(golden) == bytes([0xFF, 0xCE, 0x4E, 0x80, 0x00])
    script = """
        import {encodeMuLaw} from "./src/therapy/server/static/capture-v62/capture-pcm.js";
        const all = Int16Array.from({length: 65536}, (_, i) => i - 32768);
        process.stdout.write(encodeMuLaw(all.buffer));
    """
    result = subprocess.run([_node(), "--input-type=module", "-e", script], cwd=ROOT,
                            capture_output=True, check=True, timeout=10)
    assert pipeline.encode_mulaw_pcm16(struct.pack("<65536h", *range(-32768, 32768))) == result.stdout


def _pause(peer: _Peer, turn_id: str, check_id: int, first: int = 0, end: int = 1600) -> None:
    # Exercise the receiver from a raw client frame.
    peer.incoming.put_nowait(json.dumps({"type": "turn_pause_check", "turn_id": turn_id,
                                        "check_id": check_id, "first_sample": first, "end_sample": end}))


def test_pause_check_reports_frontier_absence_and_model_failure() -> None:
    async def check(pcm: bytes) -> tuple[bool, float]:
        if pcm == samples[200:400]:
            raise RuntimeError("model unavailable")
        assert pcm == samples[20:200]
        return False, 0.25

    samples = speech(1600)
    session = uuid4().hex

    async def scenario(peer: _Peer) -> None:
        assert peer.sent[0]["capabilities"] == ["voice_stream_v2", "voice_stream_v2_meta", "voice_stream_v2_pause_check"]
        await peer.begin("turn", session)
        _pause(peer, "turn", 1)
        assert (await peer.next("turn_pause_result"))["status"] == "incomplete"
        _pause(peer, "unknown", 2)
        assert (await peer.next("turn_pause_result"))["status"] == "unavailable"
        peer.frame(0, 0, samples)
        peer.say({"type": "turn_mark", "turn_id": "turn", "kind": "gap", "first_sample": 1600, "end_sample": 1700})
        _pause(peer, "turn", 3, 1600, 1700)
        assert (await peer.next("turn_pause_result"))["status"] == "unavailable"
        _pause(peer, "turn", 4, 100, 200)
        assert (await peer.next("turn_pause_result"))["status"] == "unavailable"
        _pause(peer, "turn", 5, 10, 100)
        assert await peer.next("turn_pause_result") == {
            "type": "turn_pause_result", "turn_id": "turn", "check_id": 5,
            "status": "ok", "decision": "extend", "probability": 0.25,
        }

    _drive(stream_ingest.IngestHub(_Accepts(), check_pause=check), scenario)


@pytest.mark.parametrize("bad_probability", [True, False, float("nan"), float("inf"), -0.1, 1.1])
def test_pause_check_rejects_boolean_and_non_unit_probabilities(bad_probability: object) -> None:
    session = uuid4().hex

    async def check(_pcm: bytes) -> tuple[bool, float]:
        return True, bad_probability  # type: ignore[return-value]

    async def scenario(peer: _Peer) -> None:
        await peer.begin("turn", session)
        peer.frame(0, 0, speech(1600))
        _pause(peer, "turn", 1, 0, 1600)
        assert await peer.next("turn_pause_result") == {
            "type": "turn_pause_result", "turn_id": "turn", "check_id": 1, "status": "unavailable",
        }

    _drive(stream_ingest.IngestHub(_Accepts(), check_pause=check), scenario)


def test_slow_pause_checks_allow_frames_and_end_replace_same_turn_and_drain() -> None:
    samples = speech(3200)
    session = uuid4().hex
    started: asyncio.Queue[bytes] = asyncio.Queue()
    cancelled: asyncio.Queue[bytes] = asyncio.Queue()

    async def check(pcm: bytes) -> tuple[bool, float]:
        started.put_nowait(pcm)
        try:
            await asyncio.sleep(3)
        finally:
            cancelled.put_nowait(pcm)
        return True, 1.0

    async def scenario(peer: _Peer) -> None:
        async with asyncio.timeout(2):
            await peer.begin("turn", session)
            peer.frame(0, 0, samples[:3200])
            _pause(peer, "turn", 1)
            assert await started.get() == samples[:3200]
            peer.frame(0, 1600, samples[3200:])
            _pause(peer, "turn", 2, 1600, 3200)
            assert await cancelled.get() == samples[:3200]
            assert await started.get() == samples[3200:]
            assert (await peer.end("turn", samples))["status"] == "accepted"

    peer = _drive(stream_ingest.IngestHub(_Accepts(), check_pause=check), scenario)
    assert cancelled.get_nowait() == samples[3200:]
    assert not any(frame["type"] == "turn_pause_result" for frame in peer.sent)


def test_live_node_spooled_pause_and_http_feed_the_same_pcm_to_smart_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _node()
    if subprocess.check_output([node, "-p", "typeof WebSocket"], text=True, timeout=5).strip() != "function":
        pytest.skip("requires Node's built-in WebSocket")

    store = MemoryStore(tmp_path)
    session = store.create_session()
    seen: list[tuple[bytes, str]] = []

    def predict(pcm: bytes, *, timing: str = "normal") -> tuple[bool, float]:
        seen.append((pcm, timing))
        return True, 0.875

    hub = stream_ingest.IngestHub(_Accepts(), check_pause=app_module.voice_stream_hub.check_pause)
    monkeypatch.setattr(app_module, "voice_stream_hub", hub)
    monkeypatch.setattr(app_module, "_store", lambda: store)
    monkeypatch.setattr(app_module, "_voice_gateway", None)
    monkeypatch.setattr(store, "get_voice_timing", lambda: "patient")
    monkeypatch.setattr(pipeline, "predict_turn_completion", predict)
    monkeypatch.setenv("THERAPY_VOICE_STREAM_V2", "1")
    script = """
        import assert from "node:assert/strict";
        import {setTimeout as sleep} from "node:timers/promises";
        import {VoiceStreamTransport} from "./src/therapy/server/static/capture-v62/voice-stream-transport.js";
        import {encodeMuLaw} from "./src/therapy/server/static/capture-v62/capture-pcm.js";
        import {turnDecisionWithProvenance} from "./src/therapy/server/static/capture-v62/capture-runtime.js";
        const [url, session, capture] = process.argv.slice(1);
        const id = "pause-turn";
        const transport = new VoiceStreamTransport({url});
        try {
          transport.negotiate(["voice_stream_v2", "voice_stream_v2_meta"]);
          for (let i = 0; !transport.ready && i < 200; i++) await sleep(10);
          assert.ok(transport.supportsPauseCheck);
          assert.ok(transport.begin({id, session, capture: JSON.parse(capture), live: true}, () => {}));
          const input = Int16Array.from({length: 3200}, (_, i) => i * 17 - 20000);
          transport.append(id, input.subarray(0, 1600));
          transport.mark(id, "gap", 1600, 1700);
          transport.append(id, input.subarray(1600));
          const span = {firstSample: 50, endSample: 3000};
          const pcm = input.slice(50, 2900).buffer;
          let result;
          for (let i = 0; !result && i < 200; i++) {
            result = transport.pauseCheck(id, 1, span);
            if (!result) await sleep(10);
          }
          assert.ok(result);
          const ws = await turnDecisionWithProvenance(() => {
            assert.fail("a successful WS check uploaded HTTP PCM");
          }, pcm, 1000, undefined, {inBand: () => result});
          const httpUrl = url.replace(/^ws/, "http").replace(/stream$/, "turn-complete");
          const response = await fetch(httpUrl, {method: "POST", headers: {"Content-Type": "audio/pcmu"},
            body: encodeMuLaw(pcm)});
          assert.equal(response.status, 200);
          assert.deepEqual(ws, {...await response.json(), provenance: "model"});
          assert.deepEqual(ws, {decision: "commit", probability: 0.875, provenance: "model"});
        } finally {
          transport.stop();
        }
    """
    with serve(app_module.app) as server:
        result = subprocess.run(
            [node, "--input-type=module", "-e", script, server.url, session, json.dumps(CAPTURE)],
            cwd=ROOT, capture_output=True, text=True, timeout=15, check=False,
        )
    assert result.returncode == 0, result.stdout + result.stderr
    raw = struct.pack("<2850h", *(i * 17 - 20000 for i in range(50, 2900)))
    expected = pipeline.decode_mulaw_pcm16(pipeline.encode_mulaw_pcm16(raw))
    assert expected != raw
    assert seen == [(expected, "patient"), (expected, "patient")]


def test_cancelled_pause_holds_the_only_native_slot_across_http_and_ws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    started, release = threading.Event(), threading.Event()
    threads: list[str] = []

    def predict(_pcm: bytes) -> tuple[bool, float]:
        threads.append(threading.current_thread().name)
        if len(threads) == 1:
            started.set()
            assert release.wait(5)
        return True, 0.8

    monkeypatch.setattr(app_module, "_store", lambda: store)
    monkeypatch.setattr(pipeline, "predict_turn_completion", predict)

    async def receive() -> Message:
        return {"type": "http.request", "body": b"\x01\x00"}

    def request() -> Request:
        return Request({"type": "http", "headers": [(b"content-type", b"application/octet-stream")]}, receive)

    async def scenario(peer: _Peer) -> None:
        await peer.begin("turn", uuid4().hex)
        peer.frame(0, 0, speech(1600))
        first = asyncio.create_task(app_module.voice_turn_complete(request()))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            async with asyncio.timeout(1):
                before = asyncio.get_running_loop().time()
                with pytest.raises(HTTPException) as busy:
                    await app_module.voice_turn_complete(request())
                assert busy.value.status_code == 503
                assert 0.13 <= asyncio.get_running_loop().time() - before < 0.5
                _pause(peer, "turn", 1)
                assert (await peer.next("turn_pause_result"))["status"] == "unavailable"
            assert len(threads) == 1
            assert threads[0].startswith("smart-turn")
        finally:
            release.set()
        _pause(peer, "turn", 2)
        assert (await peer.next("turn_pause_result"))["decision"] == "commit"
        assert threads == [threads[0]] * 2

    _drive(stream_ingest.IngestHub(_Accepts(), check_pause=app_module.voice_stream_hub.check_pause), scenario)
