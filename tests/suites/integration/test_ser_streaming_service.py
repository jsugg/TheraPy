"""Concurrent users drive a single model through its production socket protocol."""

from __future__ import annotations

import asyncio
import hashlib
import threading
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from tests.utils.fake_ser import StreamingModel, StreamingSession, ser_record

PCM = b"\x00\x80\xff\x7f" * 3000
KEY = ("account-a", "session", "same-turn", "generation")
PROOF: dict[str, Any] = {"rate": 16_000, "samples": len(PCM) // 2, "digest": hashlib.sha256(PCM).hexdigest()}


def test_late_language_claim_while_hop_held_gets_only_accepted_stream(tmp_path: Path) -> None:
    asyncio.run(_exercise_late_claim(tmp_path))


async def _exercise_late_claim(tmp_path: Path) -> None:
    from therapy.perception import ser_streaming as ser

    model = StreamingModel()
    key = KEY
    async with (
        ser.StreamingService(model, batch=model).listen(tmp_path / "ser.sock"),
        ser.SerClient(tmp_path / "ser.sock") as ingest,
        ser.SerClient(tmp_path / "ser.sock") as worker,
    ):
        assert (await ingest.request("open", key, rate=16_000))["state"] == "open"
        await ingest.request("push_pcm", key, pcm=PCM[:134], seq=0)
        pushing = asyncio.create_task(ingest.request("push_pcm", key, pcm=PCM[134:], seq=1))
        try:
            assert await asyncio.to_thread(model.entered.wait, 2)
            answer = await asyncio.wait_for(worker.request("claim", key, language="pt", **PROOF), 1)
            assert answer["state"] == "pending"
            assert not pushing.done()
            assert model.sessions[0].language is None
        finally:
            model.release.set()
            await pushing
        await ingest.request("accepted_end", key, **PROOF)
        async with asyncio.timeout(3):
            while (answer := await worker.request("result", key))["state"] == "pending":
                await asyncio.sleep(0.005)
        assert answer["record"] == ser_record()
        assert model.sessions[0].language == "pt"
        assert model.sessions[0].heard == (np.frombuffer(PCM, dtype="<i2") / 32768.0).tolist()
        assert model.sessions[0].closed
        assert model.offline_calls == 0


def test_single_stream_enforces_one_live_utterance_and_sheds_second_with_capacity(
    tmp_path: Path,
) -> None:
    from therapy.perception.ser_streaming import SerClient, StreamingService

    async def run() -> None:
        path = tmp_path / "single.sock"
        model = StreamingModel()
        model.release.set()
        async with (
            StreamingService(model).listen(path),
            SerClient(path) as first,
            SerClient(path) as second,
        ):
            key1 = ("account-0", *KEY[1:])
            key2 = ("account-1", *KEY[1:])
            assert (await first.request("open", key1, rate=16_000))["state"] == "open"
            # OSS is single-stream: a second concurrent utterance sheds cleanly with capacity.
            refused = await second.request("open", key2, rate=16_000)
            assert refused["state"] == "shed"
            assert refused["reason"] == "capacity"
            assert len(model.sessions) == 1

            pcm = (1).to_bytes(2, "little") * 5200
            proof: dict[str, Any] = {
                "samples": 5200,
                "digest": hashlib.sha256(pcm).hexdigest(),
                "rate": 16_000,
            }
            assert (await first.request("push_pcm", key1, seq=0, pcm=pcm))["state"] == "pushed"
            assert (await first.request("accepted_end", key1, **proof))["state"] == "accepted"
            assert (await first.request("claim", key1, language="en", **proof))["state"] == "pending"
            async with asyncio.timeout(2):
                while (reply := await first.request("result", key1))["state"] == "pending":
                    await asyncio.sleep(0)
            assert reply["record"]["status"] == "ok"
            assert (
                await first.request("fallback", key1, pcm=pcm, language="en", rate=16_000)
            )["reason"] == "stale_claim"
            assert model.sessions[0].closed
            assert len(model.sessions[0].heard) == 5200

            # Once the first utterance settles, the next utterance opens immediately.
            assert (await second.request("open", key2, rate=16_000))["state"] == "open"
        assert all(s.closed for s in model.sessions)

    asyncio.run(run())


def test_oss_streaming_service_rejects_multi_stream_limit_and_extension_seam_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy import extensions
    from therapy.perception.ser_streaming import StreamingService
    from therapy.perception.ser_switch import stream_limit

    with pytest.raises(ValueError, match="one live stream"):
        StreamingService(StreamingModel(), limit=4)

    # Without an extension, OSS always returns 1 regardless of env vars.
    assert stream_limit({"THERAPY_SER_MAX_CONCURRENT_STREAMS": "8"}) == 1

    ext = extensions.Extension(ser_stream_limit=lambda _env: 6)
    monkeypatch.setattr(extensions, "_extensions", (ext,))
    assert stream_limit({}) == 6

    bad_ext = extensions.Extension(ser_stream_limit=lambda _env: 0)
    monkeypatch.setattr(extensions, "_extensions", (bad_ext,))
    with pytest.raises(ValueError, match="invalid SER stream limit"):
        stream_limit({})


@pytest.mark.parametrize("cause", ["digest", "sequence", "disconnect", "cancel", "expiry", "native_error"])
def test_rejected_or_disconnected_turn_releases_its_slot(tmp_path: Path, cause: str) -> None:
    from therapy.perception.ser_streaming import SerClient, StreamingService

    class BrokenSession(StreamingSession):
        def push_pcm(self, samples: npt.NDArray[np.float32], *, sample_rate_hz: int) -> None:
            raise RuntimeError("bad model")

    class FailingModel(StreamingModel):
        def open_stream(self, *, language: str | None) -> StreamingSession:
            session = BrokenSession(self, language)
            self.sessions.append(session)
            return session

    async def run() -> None:
        path = tmp_path / "cleanup.sock"
        model = FailingModel() if cause == "native_error" else StreamingModel()
        model.release.set()
        idle_s = 0.25 if cause == "expiry" else 5.0
        async with (
            StreamingService(model, idle_s=idle_s).listen(path),
            SerClient(path) as ingest,
            SerClient(path) as neighbour,
        ):
            assert (await ingest.request("open", KEY, rate=16_000))["state"] == "open"
            if cause == "digest":
                await ingest.request("push_pcm", KEY, seq=0, pcm=PCM)
                wrong: dict[str, Any] = {**PROOF, "digest": "a" * 64}
                assert (await ingest.request("accepted_end", KEY, **wrong))["reason"] == "digest_mismatch"
            elif cause == "sequence":
                assert (await ingest.request("push_pcm", KEY, seq=2, pcm=PCM))["reason"] == "not_accepted"
            elif cause == "disconnect":
                await ingest.aclose()
            elif cause == "cancel":
                assert (await neighbour.request("cancel", KEY))["reason"] == "stale_claim"
                assert (await ingest.request("cancel", KEY))["reason"] == "cancelled"
            elif cause == "native_error":
                assert (await ingest.request("push_pcm", KEY, seq=0, pcm=PCM))["reason"] == "sidecar_down"
            else:
                await ingest.request("push_pcm", KEY, seq=0, pcm=PCM)
                await ingest.request("accepted_end", KEY, **PROOF)
            async with asyncio.timeout(2):
                while not model.sessions[0].closed:
                    await asyncio.sleep(0.005)
            fresh = ("fresh", *KEY[1:])
            assert (await neighbour.request("open", fresh, rate=16_000))["state"] == "open"
            assert (await neighbour.request("claim", KEY, language="en", **PROOF))["state"] == "miss"
        assert all(session.closed for session in model.sessions)

    asyncio.run(run())


def test_unclaimed_old_finalizer_uses_only_a_matching_opening_hint(tmp_path: Path) -> None:
    from therapy.perception.ser_streaming import SerClient, StreamingService

    class OldSession(StreamingSession):
        def finalize(self, *, reset: bool) -> dict[str, Any]:  # pyright: ignore[reportIncompatibleMethodOverride]
            assert self.language == "es"
            return {"kind": "final", "record": ser_record("language_unproven")}

    class OldModel(StreamingModel):
        def open_stream(self, *, language: str | None) -> StreamingSession:
            session = OldSession(self, language)
            self.sessions.append(session)
            return session

    async def run() -> None:
        path = tmp_path / "old.sock"
        model = OldModel()
        model.release.set()
        async with StreamingService(model).listen(path), SerClient(path) as client:
            for i, opening_hint in enumerate((None, "en", "es")):
                key = (str(i), *KEY[1:])
                await client.request("open", key, rate=16_000, language=opening_hint)
                await client.request("push_pcm", key, seq=0, pcm=PCM)
                await client.request("accepted_end", key, **PROOF)
                await client.request("claim", key, **PROOF, language="es")
                async with asyncio.timeout(2):
                    while (reply := await client.request("result", key))["state"] == "pending":
                        await asyncio.sleep(0)
                if opening_hint == "es":
                    assert reply["record"] == ser_record("language_unproven")
                else:
                    assert reply["reason"] == "language_unavailable"
                assert model.sessions[-1].closed

    asyncio.run(run())


def test_post_fallback_is_bounded_across_accounts_and_queued_audio_can_be_cancelled(tmp_path: Path) -> None:
    from contextlib import AsyncExitStack

    from therapy.perception.ser_streaming import SerClient, StreamingService

    class Batch:
        def __init__(self) -> None:
            self.languages: list[str | None] = []
            self.entered = threading.Event()
            self.release = threading.Event()

        def analyze(
            self, samples: npt.NDArray[np.float32], *, sample_rate_hz: int, language: str | None
        ) -> dict[str, object]:
            self.languages.append(language)
            self.entered.set()
            assert self.release.wait(4)
            return ser_record("language_unproven")

    async def run() -> None:
        path = tmp_path / "batch.sock"
        model = Batch()
        async with (
            StreamingService(None, batch=model, native_timeout_s=0.02, per_audio_second=0).listen(path),
            AsyncExitStack() as stack,
        ):
            clients = [await stack.enter_async_context(SerClient(path)) for _ in range(5)]
            keys = [(str(i), *KEY[1:]) for i in range(5)]

            async def post(i: int) -> dict[str, Any]:
                return await clients[i].request("fallback", keys[i], rate=16_000, language="es", pcm=PCM)

            first = asyncio.create_task(post(0))
            try:
                assert await asyncio.to_thread(model.entered.wait, 2)
                others = [asyncio.create_task(post(i)) for i in (1, 2)]
                # The server processes requests in connection order. Observing
                # both reservations avoids using a scheduling sleep as a gate.
                async with asyncio.timeout(2):
                    while (await clients[4].request("claim", keys[2], language="es", **PROOF)).get(
                        "reason"
                    ) != "stale_claim":
                        await asyncio.sleep(0.005)
                assert (await post(3))["reason"] == "queue_full"
                await clients[1].aclose()
                async with asyncio.timeout(0.5):
                    while (await clients[4].request("claim", keys[1], language="es", **PROOF))[
                        "state"
                    ] != "miss":
                        await asyncio.sleep(0.005)
                async with asyncio.timeout(2):
                    while (await clients[4].hello())["native_healthy"]:
                        await asyncio.sleep(0.005)
                assert model.languages == ["es"]
            finally:
                model.release.set()
            assert (await first)["record"]["status"] == "language_unproven"
            replies = await asyncio.gather(*others, return_exceptions=True)
            assert isinstance(replies[0], (OSError, ValueError))
            assert isinstance(replies[1], dict)
            assert model.languages == ["es", "es"]
            assert (await post(0))["reason"] == "stale_claim"

    asyncio.run(run())


def test_post_only_note_uses_the_loaded_stream_model_and_real_language_once(tmp_path: Path) -> None:
    from therapy.perception.ser_streaming import SerClient, StreamingService

    async def run() -> None:
        model = StreamingModel()
        model.release.set()
        path = tmp_path / "post.sock"
        async with StreamingService(model).listen(path), SerClient(path) as worker:
            assert (await worker.request("claim", KEY, language="pt", **PROOF))["state"] == "miss"
            result = await worker.request("fallback", KEY, pcm=PCM, language="pt", rate=16_000)
            assert result["state"] == "result"
            assert result["record"] == ser_record()
            assert len(model.sessions) == 1
            session = model.sessions[0]
            assert session.closed
            assert session.language == "pt"
            assert session.heard == (np.frombuffer(PCM, dtype="<i2") / 32768.0).tolist()
            assert (await worker.request("fallback", KEY, pcm=PCM, language="pt", rate=16_000))[
                "reason"
            ] == "stale_claim"

    asyncio.run(run())


def test_oversized_declared_push_is_refused_before_waiting_for_pcm(tmp_path: Path) -> None:
    import json
    import struct

    from therapy.perception.ser_streaming import SerClient, StreamingService
    from therapy.perception.ser_wire import MAX_PUSH_BYTES

    async def run() -> None:
        path = tmp_path / "size.sock"
        async with StreamingService(StreamingModel()).listen(path):
            reader, writer = await asyncio.open_unix_connection(path)
            try:
                header = json.dumps(
                    {"op": "push_pcm", "key": KEY, "seq": 0, "payload_bytes": MAX_PUSH_BYTES + 2}
                ).encode()
                writer.write(struct.pack(">I", len(header)) + header)
                await writer.drain()
                assert await asyncio.wait_for(reader.read(1), 0.5) == b""
                assert (await SerClient(path).hello())["native_healthy"] is True
            finally:
                writer.close()
                await writer.wait_closed()

    asyncio.run(run())


def test_disconnect_during_native_hop_discards_queued_hops_before_native_returns(tmp_path: Path) -> None:
    from therapy.perception.ser_streaming import SerClient, StreamingService
    from therapy.perception.ser_wire import FIRST_HOP_BYTES, HOP_BYTES

    async def run() -> None:
        model = StreamingModel()
        path = tmp_path / "queued.sock"
        pcm = bytes(FIRST_HOP_BYTES + HOP_BYTES * 3)
        proof: dict[str, Any] = {
            "digest": hashlib.sha256(pcm).hexdigest(),
            "rate": 16_000,
            "samples": len(pcm) // 2,
        }
        async with StreamingService(model).listen(path), SerClient(path) as source, SerClient(path) as worker:
            await source.request("open", KEY, rate=16_000)
            sending = asyncio.create_task(source.request("push_pcm", KEY, seq=0, pcm=pcm))
            try:
                assert await asyncio.to_thread(model.entered.wait, 2)
                assert (await worker.request("claim", KEY, language="pt", **proof))["state"] == "pending"
                await source.aclose()
                async with asyncio.timeout(0.5):
                    while (reply := await worker.request("result", KEY))["state"] == "pending":
                        await asyncio.sleep(0.005)
                assert reply["reason"] == "cancelled"
                assert not model.sessions[0].closed, "must serialize close with the in-flight native call"
            finally:
                model.release.set()
                await asyncio.gather(sending, return_exceptions=True)
        assert len(model.sessions[0].heard) == FIRST_HOP_BYTES // 2
        assert model.sessions[0].closed

    asyncio.run(run())


@pytest.mark.parametrize("stop", ["deadline", "cancel", "close"])
def test_full_fallback_leaves_a_peer_that_never_reads_before_it_is_released(
    tmp_path: Path, stop: str
) -> None:
    import socket

    from therapy.perception.ser_wire import MAX_AUDIO_BYTES, SerClient

    async def run() -> None:
        loop = asyncio.get_running_loop()
        path = tmp_path / "unread.sock"
        with socket.socket(socket.AF_UNIX) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            listener.setblocking(False)
            listener.bind(str(path))
            listener.listen()
            client = SerClient(path, timeout_s=0.1 if stop == "deadline" else 10)
            sending = asyncio.create_task(
                client.request("fallback", KEY, pcm=bytes(MAX_AUDIO_BYTES), rate=16_000)
            )
            peer, _ = await loop.sock_accept(listener)
            tasks: set[asyncio.Task[Any]] = {sending}
            with peer:
                try:
                    # MSG_PEEK proves this peer received bytes without making any space for the sender.
                    async with asyncio.timeout(1):
                        while True:
                            try:
                                assert peer.recv(1, socket.MSG_PEEK)
                                break
                            except BlockingIOError:
                                await asyncio.sleep(0)
                    if stop == "cancel":
                        sending.cancel()
                    elif stop == "close":
                        tasks.add(asyncio.create_task(client.aclose()))
                    _, waiting = await asyncio.wait(tasks, timeout=0.7)
                    assert not waiting, "closing tried to flush buffered PCM to the held peer"
                    if stop == "deadline":
                        assert isinstance(sending.exception(), TimeoutError)
                    if stop == "cancel":
                        assert sending.cancelled()
                finally:
                    peer.close()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await client.aclose()

    asyncio.run(run())


def test_stream_loader_runs_one_hop_synthetic_sine_warmup_before_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sidecar startup warms streaming ONNX graphs with 5,200 -35 dBFS sine samples before serving."""
    import types

    from therapy.perception import ser_streaming as ser

    model = StreamingModel()
    model.release.set()
    closed = {"called": False}

    class FakeAnalyzer(StreamingModel):
        def __init__(self) -> None:
            super().__init__()
            self.release.set()

        def close(self) -> None:
            closed["called"] = True

    loaded_analyzer = FakeAnalyzer()

    class FakeStreamingAnalyzer:
        @staticmethod
        def load(**_kwargs: object) -> FakeAnalyzer:
            return loaded_analyzer

    def make_config(**kw: object) -> dict[str, object]:
        return dict(kw)

    fake_api = types.SimpleNamespace(
        StreamingAnalyzer=FakeStreamingAnalyzer,
        StreamConfig=make_config,
    )

    def import_fake(name: str) -> object:
        return fake_api if name == "ser.api" else None

    monkeypatch.setattr(ser.importlib, "import_module", import_fake)
    monkeypatch.setattr(
        "therapy.observability.inference_loads.install_inference_session_observer", lambda: None,
    )

    service, close_fn = ser._load({"profile": "medium"})  # pyright: ignore[reportPrivateUsage]
    assert service.batch is None
    assert len(loaded_analyzer.sessions) == 1
    warmup = loaded_analyzer.sessions[0]
    assert len(warmup.heard) == 5_200
    assert warmup.closed is True
    peak = max(abs(sample) for sample in warmup.heard)
    assert 0.015 < peak < 0.020, f"expected -35 dBFS sine peak (~0.0178), got {peak}"
    close_fn()
    assert closed["called"] is True


def test_unclaimed_accepted_end_expires_on_claim_wait_budget(tmp_path: Path) -> None:
    """An accepted_end stream not claimed by a worker releases on claim_wait_s, not idle_s."""
    from therapy.perception.ser_streaming import SerClient, StreamingService

    async def run() -> None:
        path = tmp_path / "claim-wait.sock"
        model = StreamingModel()
        model.release.set()
        async with (
            StreamingService(model, idle_s=120.0, claim_wait_s=0.15).listen(path),
            SerClient(path) as first,
            SerClient(path) as second,
        ):
            key1 = ("account-0", "session", "unclaimed-turn", "gen")
            key2 = ("account-1", "session", "next-turn", "gen")
            assert (await first.request("open", key1, rate=16_000))["state"] == "open"
            assert (await first.request("push_pcm", key1, seq=0, pcm=PCM))["state"] == "pushed"
            assert (await first.request("accepted_end", key1, **PROOF))["state"] == "accepted"
            assert (await second.request("open", key2, rate=16_000))["reason"] == "capacity"
            await asyncio.sleep(0.3)
            assert model.sessions[0].closed is True
            assert (await second.request("open", key2, rate=16_000))["state"] == "open"

    asyncio.run(run())


def test_cancel_with_matching_proof_frees_unclaimed_accepted_stream_immediately(tmp_path: Path) -> None:
    """Empty-turn worker cancel with matching proof frees the slot at once; wrong proof is refused."""
    from therapy.perception.ser_streaming import SerClient, StreamingService

    async def run() -> None:
        path = tmp_path / "cancel-proof.sock"
        model = StreamingModel()
        model.release.set()
        async with (
            StreamingService(model, idle_s=120.0, claim_wait_s=60.0).listen(path),
            SerClient(path) as ingest,
            SerClient(path) as worker,
            SerClient(path) as next_turn,
        ):
            key1 = ("account-0", "session", "empty-turn", "gen")
            key2 = ("account-1", "session", "next-turn", "gen")
            assert (await ingest.request("open", key1, rate=16_000))["state"] == "open"
            assert (await ingest.request("push_pcm", key1, seq=0, pcm=PCM))["state"] == "pushed"
            assert (await ingest.request("accepted_end", key1, **PROOF))["state"] == "accepted"

            bad_proof: dict[str, Any] = {**PROOF, "digest": "0" * 64}
            bad_reply = await worker.request("cancel", key1, **bad_proof)
            assert bad_reply["reason"] == "stale_claim"
            assert (await next_turn.request("open", key2, rate=16_000))["reason"] == "capacity"

            ok_reply = await worker.request("cancel", key1, **PROOF)
            assert ok_reply["state"] == "shed"
            assert ok_reply["reason"] == "cancelled"
            assert model.sessions[0].closed is True
            assert (await next_turn.request("open", key2, rate=16_000))["state"] == "open"

    asyncio.run(run())


def test_loader_falls_back_to_v3_batch_for_offline_medium_artifact_and_fails_closed_when_stream_onnx_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ser v1.7.0 installed, an offline medium .ser artifact falls back to
    UtteranceAnalyzer with schema_version='ser.utterance/v3' (preserving the
    batch expected_sha256), while explicit SER_STREAM_*_ONNX_PATH env vars or
    streaming ONNX graph errors fail closed."""
    import types

    from therapy.perception import ser_streaming as ser

    class FakeModelLoadError(Exception):
        pass

    batch_calls: list[dict[str, object]] = []
    batch_configs: list[dict[str, object]] = []

    class FakeBatch:
        def analyze(self, *_args: object, **_kwargs: object) -> dict[str, object]:
            return ser_record()

        def close(self) -> None:
            pass

    class FakeUtteranceAnalyzer:
        @staticmethod
        def load(**kwargs: object) -> FakeBatch:
            batch_calls.append(dict(kwargs))
            return FakeBatch()

    def make_analysis_config(
        *,
        min_duration_s: float = 0.3,
        max_duration_s: float = 120.0,
        max_threads: int = 2,
        isolation: str = "inline",
        timeout_floor_s: float = 10.0,
        timeout_per_audio_second: float = 2.0,
        worker_start_timeout_s: float = 120.0,
        schema_version: str = "ser.utterance/v2",
    ) -> dict[str, object]:
        cfg: dict[str, object] = {
            "min_duration_s": min_duration_s,
            "max_duration_s": max_duration_s,
            "max_threads": max_threads,
            "isolation": isolation,
            "timeout_floor_s": timeout_floor_s,
            "timeout_per_audio_second": timeout_per_audio_second,
            "worker_start_timeout_s": worker_start_timeout_s,
            "schema_version": schema_version,
        }
        batch_configs.append(cfg)
        return cfg

    def make_stream_config(**kw: object) -> dict[str, object]:
        return dict(kw)

    stream_error = [
        FakeModelLoadError(
            "StreamingAnalyzer requires a streaming model artifact (encoder_runtime.kind='onnx-stream-int8')."
        )
    ]

    class FakeStreamingAnalyzer:
        @staticmethod
        def load(**_kwargs: object) -> object:
            raise stream_error[0]

    fake_api = types.SimpleNamespace(
        AnalysisModelLoadError=FakeModelLoadError,
        StreamingAnalyzer=FakeStreamingAnalyzer,
        StreamConfig=make_stream_config,
        UtteranceAnalyzer=FakeUtteranceAnalyzer,
        AnalysisConfig=make_analysis_config,
    )

    def import_fake(name: str) -> object:
        return fake_api if name == "ser.api" else None

    monkeypatch.setattr(ser.importlib, "import_module", import_fake)
    monkeypatch.setattr(
        "therapy.observability.inference_loads.install_inference_session_observer", lambda: None,
    )
    monkeypatch.delenv("SER_STREAM_FRONTEND_ONNX_PATH", raising=False)
    monkeypatch.delenv("SER_STREAM_STEP_ONNX_PATH", raising=False)
    monkeypatch.delenv("THERAPY_SER_MODEL_SHA256", raising=False)

    # 1. Offline medium .ser without SER_STREAM_* env -> cleanly falls back to batch v3 preserving batch SHA.
    service, close_fn = ser._load({  # pyright: ignore[reportPrivateUsage]
        "profile": "medium",
        "model_path": "/models/parakeet.ser",
        "expected_sha256": "a" * 64,
    })
    assert service.model is None
    assert service.batch is not None
    assert len(batch_calls) == 1
    assert batch_calls[0]["expected_sha256"] == "a" * 64
    assert batch_configs[-1]["schema_version"] == "ser.utterance/v3"
    close_fn()

    # 2. Explicit SER_STREAM_FRONTEND_ONNX_PATH set -> non-streaming .ser MUST fail closed.
    monkeypatch.setenv("SER_STREAM_FRONTEND_ONNX_PATH", "/models/frontend.onnx")
    with pytest.raises(FakeModelLoadError, match="requires a streaming model artifact"):
        ser._load({"profile": "medium", "model_path": "/models/parakeet.ser"})  # pyright: ignore[reportPrivateUsage]

    # 3. Genuine streaming ONNX graph error -> MUST fail closed even without SER_STREAM_* env.
    monkeypatch.delenv("SER_STREAM_FRONTEND_ONNX_PATH", raising=False)
    stream_error[0] = FakeModelLoadError("Streaming ONNX graph digest does not match the model manifest pin.")
    with pytest.raises(FakeModelLoadError, match="digest does not match"):
        ser._load({"profile": "medium", "model_path": "/models/nemotron.ser"})  # pyright: ignore[reportPrivateUsage]


def test_loader_preserves_batch_startup_for_pathless_and_implicit_fast_installs_and_rejects_pathless_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upgrading to ser 1.7.0 must preserve existing batch installs:
    - Pathless startup (implicit fast OR explicit medium, no SER_STREAM_*) loads UtteranceAnalyzer
      without calling StreamingAnalyzer.load(model_path=None).
    - Implicit-profile fast artifact with its fast SHA preserves profile='fast' and expected_sha256.
    - Explicit SER_STREAM_*_ONNX_PATH without model_path fails closed with a clear ValueError.
    - Explicit profile='medium' with a fast artifact (ModelProfileMismatch) fails closed."""
    import types

    from therapy.perception import ser_streaming as ser

    class FakeModelLoadError(Exception):
        pass

    class ModelProfileMismatch(FakeModelLoadError):
        pass

    stream_calls: list[dict[str, object]] = []
    batch_calls: list[dict[str, object]] = []

    class FakeBatch:
        def analyze(self, *_args: object, **_kwargs: object) -> dict[str, object]:
            return ser_record()

        def close(self) -> None:
            pass

    class FakeUtteranceAnalyzer:
        @staticmethod
        def load(**kwargs: object) -> FakeBatch:
            batch_calls.append(dict(kwargs))
            return FakeBatch()

    class FakeStreamingAnalyzer:
        @staticmethod
        def load(**kwargs: object) -> object:
            stream_calls.append(dict(kwargs))
            if kwargs.get("model_path") is None:
                raise TypeError("expected str, bytes or os.PathLike object, not NoneType")
            raise ModelProfileMismatch("The model does not match the requested profile.")

    def make_analysis_config(**kw: object) -> dict[str, object]:
        return dict(kw)

    def make_stream_config(**kw: object) -> dict[str, object]:
        return dict(kw)

    fake_api = types.SimpleNamespace(
        AnalysisModelLoadError=FakeModelLoadError,
        StreamingAnalyzer=FakeStreamingAnalyzer,
        StreamConfig=make_stream_config,
        UtteranceAnalyzer=FakeUtteranceAnalyzer,
        AnalysisConfig=make_analysis_config,
    )

    def import_fake(name: str) -> object:
        return fake_api if name == "ser.api" else None

    monkeypatch.setattr(ser.importlib, "import_module", import_fake)
    monkeypatch.setattr(
        "therapy.observability.inference_loads.install_inference_session_observer", lambda: None,
    )
    monkeypatch.delenv("SER_STREAM_FRONTEND_ONNX_PATH", raising=False)
    monkeypatch.delenv("SER_STREAM_STEP_ONNX_PATH", raising=False)
    monkeypatch.delenv("THERAPY_SER_MODEL_SHA256", raising=False)

    # 1. Pathless implicit-profile (default fast) startup -> batch fast, never calls StreamingAnalyzer.
    fast_sha = "f" * 64
    svc1, close1 = ser._load({  # pyright: ignore[reportPrivateUsage]
        "profile": "fast",
        "profile_configured": False,
        "model_path": None,
        "expected_sha256": fast_sha,
    })
    assert svc1.model is None
    assert svc1.batch is not None
    assert stream_calls == []
    assert batch_calls[-1] == {
        "profile": "fast",
        "model_path": None,
        "expected_sha256": fast_sha,
        "config": batch_calls[-1]["config"],
    }
    close1()

    # 2. Pathless explicit medium startup without SER_STREAM_* -> batch medium, never calls StreamingAnalyzer.
    med_sha = "m" * 64
    svc2, close2 = ser._load({  # pyright: ignore[reportPrivateUsage]
        "profile": "medium",
        "profile_configured": True,
        "model_path": None,
        "expected_sha256": med_sha,
    })
    assert svc2.model is None
    assert svc2.batch is not None
    assert stream_calls == []
    assert batch_calls[-1]["profile"] == "medium"
    assert batch_calls[-1]["model_path"] is None
    assert batch_calls[-1]["expected_sha256"] == med_sha
    close2()

    # 3. Implicit-profile fast artifact with its fast SHA -> preserves profile='fast' and fast SHA.
    svc3, close3 = ser._load({  # pyright: ignore[reportPrivateUsage]
        "profile": "fast",
        "profile_configured": False,
        "model_path": "/models/fast.ser",
        "expected_sha256": fast_sha,
    })
    assert svc3.model is None
    assert svc3.batch is not None
    assert batch_calls[-1]["profile"] == "fast"
    assert batch_calls[-1]["model_path"] == "/models/fast.ser"
    assert batch_calls[-1]["expected_sha256"] == fast_sha
    close3()

    # 4. Explicit profile='medium' with a fast artifact -> ModelProfileMismatch MUST fail closed.
    with pytest.raises(ModelProfileMismatch):
        ser._load({  # pyright: ignore[reportPrivateUsage]
            "profile": "medium",
            "profile_configured": True,
            "model_path": "/models/fast.ser",
            "expected_sha256": med_sha,
        })

    # 5. Explicit SER_STREAM_FRONTEND_ONNX_PATH without model_path -> clear ValueError (not TypeError).
    monkeypatch.setenv("SER_STREAM_FRONTEND_ONNX_PATH", "/models/frontend.onnx")
    with pytest.raises(ValueError, match="THERAPY_SER_MODEL_PATH"):
        ser._load({  # pyright: ignore[reportPrivateUsage]
            "profile": "medium",
            "profile_configured": True,
            "model_path": None,
        })


@pytest.mark.parametrize(
    "failure_mode",
    ["model_error", "too_short", "too_long", "silent", "finalize_exception"],
)
def test_stream_warmup_rejects_unscored_statuses_and_propagates_finalize_exception_closing_analyzer(
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    """Warm-up must require final scoring (ok / low_confidence / language_unproven):
    unscored statuses (model_error, too_short, too_long, silent) or a finalize
    exception must cancel and close the session, close the analyzer, and propagate."""
    import types

    from therapy.perception import ser_streaming as ser

    events: list[str] = []

    class BrokenSession:
        def push_pcm(self, _samples: npt.NDArray[np.float32], *, sample_rate_hz: int) -> None:
            del sample_rate_hz
            events.append("push")

        def finalize(self, *, reset: bool = False, language: str | None = None) -> dict[str, object]:
            del reset, language
            events.append("finalize")
            if failure_mode == "finalize_exception":
                raise RuntimeError("onnx finalize boom")
            return {"record": {"status": failure_mode, "schema_version": "ser.utterance/v3"}}

        def cancel(self) -> None:
            events.append("cancel")

        def close(self) -> None:
            events.append("session_close")

    class BrokenAnalyzer:
        def open_stream(self, *, language: str | None) -> BrokenSession:
            del language
            events.append("open")
            return BrokenSession()

        def close(self) -> None:
            events.append("analyzer_close")

    class FakeStreamingAnalyzer:
        @staticmethod
        def load(**_kwargs: object) -> BrokenAnalyzer:
            return BrokenAnalyzer()

    def make_stream_config(**kw: object) -> dict[str, object]:
        return dict(kw)

    fake_api = types.SimpleNamespace(
        StreamingAnalyzer=FakeStreamingAnalyzer,
        StreamConfig=make_stream_config,
    )

    def import_fake(name: str) -> object:
        return fake_api if name == "ser.api" else None

    monkeypatch.setattr(ser.importlib, "import_module", import_fake)
    monkeypatch.setattr(
        "therapy.observability.inference_loads.install_inference_session_observer", lambda: None,
    )

    with pytest.raises(RuntimeError):
        ser._load({"profile": "medium", "model_path": "/models/nemotron.ser"})  # pyright: ignore[reportPrivateUsage]

    assert events == ["open", "push", "finalize", "cancel", "session_close", "analyzer_close"]


@pytest.mark.parametrize(
    ("min_s", "max_s", "expected_samples"),
    [
        (0.5, 120.0, 8_000),
        (0.1, 0.32, 5_120),
        (1.001, 1.001, 16_016),
    ],
)
def test_stream_warmup_respects_configured_duration_bounds_and_executes_encoder(
    monkeypatch: pytest.MonkeyPatch,
    min_s: float,
    max_s: float,
    expected_samples: int,
) -> None:
    """Warm-up probe duration must fall inside [min_duration_s, max_duration_s]
    so strict SER min/max duration bounds still exercise the encoder and reach
    final scoring (never short-circuiting with too_short or too_long)."""
    import types

    from therapy.perception import ser_streaming as ser

    seen_samples: list[int] = []
    encoder_calls = [0]

    class BoundsCheckedSession:
        def __init__(self, cfg: dict[str, float]) -> None:
            self._cfg = cfg
            self._samples = 0
            self._too_long = False

        def push_pcm(self, samples: npt.NDArray[np.float32], *, sample_rate_hz: int) -> None:
            self._samples += int(samples.size)
            seen_samples.append(int(samples.size))
            if self._samples / float(sample_rate_hz) > self._cfg["max_duration_s"]:
                self._too_long = True
                return
            encoder_calls[0] += 1

        def finalize(self, *, reset: bool = False, language: str | None = None) -> dict[str, object]:
            del reset, language
            if self._too_long:
                return {"record": {"status": "too_long", "schema_version": "ser.utterance/v3"}}
            if self._samples / 16_000.0 < self._cfg["min_duration_s"]:
                return {"record": {"status": "too_short", "schema_version": "ser.utterance/v3"}}
            return {"record": {"status": "language_unproven", "schema_version": "ser.utterance/v3"}}

        def cancel(self) -> None:
            pass

        def close(self) -> None:
            pass

    class BoundsCheckedAnalyzer:
        def __init__(self, cfg: dict[str, float]) -> None:
            self._cfg = cfg

        def open_stream(self, *, language: str | None) -> BoundsCheckedSession:
            del language
            return BoundsCheckedSession(self._cfg)

        def close(self) -> None:
            pass

    class FakeStreamingAnalyzer:
        @staticmethod
        def load(*, config: dict[str, float], **_kwargs: object) -> BoundsCheckedAnalyzer:
            return BoundsCheckedAnalyzer(config)

    def make_stream_config(**kw: object) -> dict[str, object]:
        return dict(kw)

    fake_api = types.SimpleNamespace(
        StreamingAnalyzer=FakeStreamingAnalyzer,
        StreamConfig=make_stream_config,
    )

    def import_fake(name: str) -> object:
        return fake_api if name == "ser.api" else None

    monkeypatch.setattr(ser.importlib, "import_module", import_fake)
    monkeypatch.setattr(
        "therapy.observability.inference_loads.install_inference_session_observer", lambda: None,
    )

    service, close_fn = ser._load({  # pyright: ignore[reportPrivateUsage]
        "profile": "medium",
        "model_path": "/models/nemotron.ser",
        "min_duration_s": min_s,
        "max_duration_s": max_s,
    })
    assert service.model is not None
    assert seen_samples == [expected_samples]
    assert encoder_calls[0] == 1
    close_fn()
