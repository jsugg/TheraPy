"""Check the shipped JavaScript transport against the wire and the Python ingest route."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from tests.utils.voice_stream_client import serve
from therapy.memory import MemoryStore
from therapy.server import app as app_module
from therapy.voice import stream_ingest

pytestmark = pytest.mark.unit
RUNNER = Path(__file__).with_name("voice-stream-transport.test.mjs")
ROOT = RUNNER.parents[3]


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    return node


def test_voice_stream_transport_in_node() -> None:
    result = subprocess.run(
        [_node(), "--test", str(RUNNER)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_node_websocket_sends_exact_pcm_to_the_python_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = _node()
    probe = subprocess.run(
        [node, "-p", "typeof WebSocket"], capture_output=True, text=True, timeout=5, check=True
    )
    if probe.stdout.strip() != "function":
        pytest.skip("requires Node's built-in WebSocket")

    store = MemoryStore(tmp_path)
    session = store.create_session()
    woken: list[str] = []
    hub = stream_ingest.IngestHub(stream_ingest.StoreAcceptor(lambda: store, woken.append))
    monkeypatch.setenv("THERAPY_VOICE_STREAM_V2", "1")
    monkeypatch.setattr(app_module, "voice_stream_hub", hub)
    monkeypatch.setattr(app_module, "_store", lambda: store)
    monkeypatch.setattr(app_module, "_voice_gateway", None)
    turn_id = "node-transport-turn"
    script = """
        import assert from "node:assert/strict";
        import {setTimeout as sleep} from "node:timers/promises";
        import {VoiceStreamTransport} from "./src/therapy/server/static/capture-v62/voice-stream-transport.js";
        import {pcmDigest} from "./src/therapy/server/static/capture-v62/capture-pcm.js";
        const [url, session, id] = process.argv.slice(1);
        const transport = new VoiceStreamTransport({url});
        try {
          transport.negotiate(["voice_stream_v2", "voice_stream_v2_meta"]);
          for (let i = 0; !transport.ready && i < 200; i++) await sleep(10);
          const {promise, resolve} = Promise.withResolvers();
          const capture = {
            kind: "worklet",
            settings: {echoCancellation: null, noiseSuppression: false, autoGainControl: null,
              sampleRate: 48000, channelCount: 1},
            browser: {family: "node", version: process.versions.node},
            resampler: {id: "capture-v61-sinc16", version: "1"},
            build: "test",
          };
          assert.equal(transport.begin({id, session, capture, captureMode: "hands_free", live: true}, resolve), true);
          const input = Int16Array.from({length: 3700}, (_, index) => (index * 23) % 65536 - 32768);
          transport.append(id, input.subarray(0, 1700));
          transport.mark(id, "gap", 1700, 2020);
          transport.changeCapture(id, {...capture, build: "test-changed"});
          transport.append(id, input.subarray(1700, 3300));
          const pcm = input.subarray(137);
          assert.equal(await transport.publish(id, {pcm, digest: await pcmDigest(pcm)}, 137, [[2020, 4020]]), true);
          assert.deepEqual(await promise, {type: "accepted"});
          const unstored = Promise.withResolvers();
          const missing = `${id}-unstored`;
          assert.equal(transport.begin({id: missing, session: "b".repeat(32), capture, live: false},
            unstored.resolve), true);
          assert.equal(await transport.publish(missing, {pcm, digest: await pcmDigest(pcm)}), true);
          assert.deepEqual(await unstored.promise, {type: "fallback"});
        } finally {
          transport.stop();
        }
    """
    with serve(app_module.app) as server:
        result = subprocess.run(
            [node, "--input-type=module", "-e", script, server.url, session, turn_id],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    assert result.returncode == 0, result.stdout + result.stderr

    pcm = b"".join(struct.pack("<h", (i * 23) % 65536 - 32768) for i in range(137, 3700))
    intake = store.voice_intake(turn_id)
    assert intake is not None
    assert intake.pcm == pcm
    assert intake.sha256 == hashlib.sha256(pcm).hexdigest()
    assert intake.sample_count == 3700 - 137
    assert intake.hands_free is True
    assert woken == [session]
    assert not store.has_session("b" * 32)
    assert store.voice_intake(f"{turn_id}-unstored") is None
    record = json.loads(store.voice_stream_provenance(turn_id) or "null")
    assert [item["first_sample"] for item in record["captures"]] == [0, 2020]
    assert [item["capture"]["build"] for item in record["captures"]] == ["test", "test-changed"]
    assert {span["kind"] for span in record["marks"]} == {"gap", "trimmed", "reply_playing"}
    reply_spans = [(span["first_sample"], span["end_sample"]) for span in record["marks"] if span["kind"] == "reply_playing"]
    assert reply_spans == [(2020, 4020)]
