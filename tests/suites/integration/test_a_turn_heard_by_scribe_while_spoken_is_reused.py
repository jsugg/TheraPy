"""A turn streamed over /api/voice/stream is read by Scribe while spoken and reused at release.

The real route feeds `live_scribe` as the app attaches it; Scribe is a local
WebSocket server speaking the documented wire, and its transcript reaches a
real inference service process. The worker's recall, from its own client,
gets the words only for exactly the stored audio; the stored intake is the
audio as sent, byte for byte.
"""

from __future__ import annotations

import asyncio
import hashlib
import sys
import time
import uuid
import wave
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import numpy as np
import pytest

from tests.utils.inference_warm import started, warm_hello
from tests.utils.scribe_server import ScribeServer, scribe_server
from tests.utils.voice_stream_client import Client, frames, serve
from tests.utils.voice_stream_client import sha256 as ws_sha256
from therapy.inference.client import InferenceClient
from therapy.speech import scribe
from therapy.voice import live_scribe
from therapy.voice.fence import own_session

pytestmark = pytest.mark.integration

AUDIO = Path(__file__).resolve().parents[2] / "data" / "audio" / "streaming"
RATE = 16_000
_DECODER = "tests.suites.integration.streamed_turn_decoder_fixture:create_decoder"
_SYNTH = "tests.suites.integration.inference_decoder_fixture:create_synthesizer"


def _pcm(clip: str = "pt-12670_13511_000002.wav") -> bytes:
    with wave.open(str(AUDIO / clip)) as recording:
        return recording.readframes(recording.getnframes())


@asynccontextmanager
async def _service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[Path]:
    socket_path = Path("/tmp") / f"therapy-inference-{uuid.uuid4().hex}.sock"
    monkeypatch.setenv("THERAPY_INFERENCE_DECODER_FACTORY", _DECODER)
    monkeypatch.setenv("THERAPY_INFERENCE_SYNTHESIZER_FACTORY", _SYNTH)
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_LOG_PATH", str(tmp_path / "decodes.log"))
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "therapy.inference", "--socket", str(socket_path),
    )
    client = InferenceClient(socket_path, deadline_s=5.0)
    try:
        await started(socket_path.exists, "service socket was not created")
        await warm_hello(client)
        yield socket_path
    finally:
        await client.close()
        if process.returncode is None:
            process.terminate()
            with suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), 3.0)
        if process.returncode is None:
            process.kill()
            await process.wait()


async def _until(predicate: Callable[[], object], message: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(message)
        await asyncio.sleep(0.02)


@pytest.mark.parametrize("trim", [False, True], ids=["whole", "trimmed"])
def test_the_worker_recalls_scribes_live_words_only_for_the_stored_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trim: bool,
) -> None:
    from therapy.inference import client as client_module
    from therapy.memory import MemoryStore
    from therapy.server import app as app_module
    from therapy.voice import stream_ingest

    pcm = _pcm()
    session, turn_id = uuid.uuid4().hex, "t-scribe"
    end = len(pcm) // 2 - (RATE // 2 if trim else 0)
    stored = pcm[: end * 2]
    store = MemoryStore(tmp_path)
    hub = stream_ingest.IngestHub(stream_ingest.StoreAcceptor(lambda: store, lambda _: None))
    monkeypatch.setattr(app_module, "voice_stream_hub", hub)
    monkeypatch.setattr(app_module, "_store", lambda: store)
    monkeypatch.setattr(app_module, "_voice_gateway", None)
    monkeypatch.setattr(client_module, "_shared_client", None)

    async def exercise(socket_path: Path, server: ScribeServer) -> tuple[object, list[object]]:
        monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(socket_path))
        detach = live_scribe.attach(app_module.voice_stream_hub, scribe.ScribeSTT("k", url=server.url))
        assert detach is not None
        try:
            with serve(app_module.app) as running:
                client = await Client.open(running.url)
                await client.begin(turn_id, session)
                for first, chunk in frames(pcm):
                    await client.frame(0, first, chunk)
                    await asyncio.sleep(0.005)
                assert server.connections, "Scribe heard nothing while spoken"
                assert server.connections[0].chunks, "Scribe heard nothing while spoken"
                ack = await client.end(turn_id, 0, end, ws_sha256(stored))
                assert ack["status"] == "accepted", ack
                await client.ws.close()
                own_session(session)
                worker = InferenceClient(socket_path, deadline_s=5.0)
                lead = np.zeros(RATE // 2, dtype=np.int16).tobytes()
                tail = np.zeros(RATE * 3 // 2, dtype=np.int16).tobytes()
                replayed = lead + stored + tail
                speech_after = lead + stored + pcm[:3_200] + tail
                elsewhere: list[object] = []
                try:
                    if not trim:
                        await _until(lambda: server.connections[0].commits, "Scribe was never committed")
                        recalled: list[object] = []

                        async def poll() -> None:
                            while not recalled or recalled[-1] is None:
                                elsewhere.append(await worker.recall_transcript(speech_after, turn_id=turn_id))
                                recalled.append(await worker.recall_transcript(replayed, turn_id=turn_id))
                                await asyncio.sleep(0.02)

                        await asyncio.wait_for(poll(), 10.0)
                        heard = recalled[-1]
                        assert await worker.recall_transcript(replayed, turn_id=turn_id) is None, "kept after use"
                    else:
                        await asyncio.sleep(0.5)
                        elsewhere.append(await worker.recall_transcript(speech_after, turn_id=turn_id))
                        heard = await worker.recall_transcript(replayed, turn_id=turn_id)
                finally:
                    await worker.close()
                    shared = client_module._shared_client  # pyright: ignore[reportPrivateUsage]
                    if shared is not None:
                        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(shared.close(), running.loop))
                return heard, elsewhere
        finally:
            detach()

    async def run_all() -> tuple[object, list[object], ScribeServer]:
        async with (
            scribe_server(
                reply=lambda audio: (f"ouvi {hashlib.sha256(audio).hexdigest()[:8]}", "por"),
                words=[{"type": "word", "logprob": -1.4}],
            ) as server,
            _service(tmp_path, monkeypatch) as socket_path,
        ):
            heard, elsewhere = await exercise(socket_path, server)
            return heard, elsewhere, server

    heard, elsewhere, server = asyncio.run(run_all())

    intake = store.voice_intake(turn_id)
    assert intake is not None
    assert intake.pcm == stored
    [connection] = server.connections
    if trim:
        assert heard is None
        assert connection.commits == []
    else:
        assert connection.audio == stored
        assert heard == (f"ouvi {hashlib.sha256(stored).hexdigest()[:8]}", "pt", "low", None)
    assert elsewhere
    assert all(recalled is None for recalled in elsewhere)
