"""Host-wide streaming SER. Each live turn has one native session until final or cancellation."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import math
import os
import socket
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import numpy as np
import numpy.typing as npt

from therapy.inference.protocol import Frame
from therapy.observability import clock, telemetry
from therapy.perception.ser_wire import (
    FIRST_HOP_BYTES,
    HOP_BYTES,
    MAX_AUDIO_BYTES,
    MAX_RECORD_BYTES,
    RATE,
    read_request,
    send_reply,
)
from therapy.perception.ser_wire import (
    SerClient as SerClient,
)
from therapy.perception.ser_wire import (
    TurnKey as TurnKey,
)

type Record = Mapping[str, Any]
type Reply = dict[str, Any]
type _Proof = tuple[int, int, str]
type _Kind = Literal["hop", "final_tail"]
MAX_WAITING = 2
WARMUP_SAMPLES = 5_200  # 325 ms at 16 kHz (one first streaming hop)
_WARMUP_HZ = 440.0
_WARMUP_AMPLITUDE = float(10.0 ** (-35.0 / 20.0))  # -35 dBFS active-level tone
_WARMUP_SCORED_STATUSES = frozenset({"ok", "low_confidence", "language_unproven"})
CLAIM_WAIT_S = 25.0


def _warmup_sample_count(min_duration_s: float, max_duration_s: float) -> int:
    if (
        not math.isfinite(min_duration_s)
        or not math.isfinite(max_duration_s)
        or min_duration_s <= 0.0
        or max_duration_s < min_duration_s
    ):
        raise ValueError("invalid SER duration bounds for warm-up")
    min_samples = max(1, math.floor(min_duration_s * RATE))
    while min_samples / RATE < min_duration_s:
        min_samples += 1
    max_samples = math.ceil(max_duration_s * RATE)
    while max_samples > 0 and max_samples / RATE > max_duration_s:
        max_samples -= 1
    if max_samples < min_samples:
        raise ValueError("invalid SER duration bounds for warm-up")
    return min(max(WARMUP_SAMPLES, min_samples), max_samples)


def _warmup_sine(samples: int = WARMUP_SAMPLES) -> npt.NDArray[np.float32]:
    t = np.arange(samples, dtype=np.float32) / np.float32(RATE)
    return (_WARMUP_AMPLITUDE * np.sin(np.float32(2.0 * math.pi * _WARMUP_HZ) * t)).astype(np.float32)


def warm_up_stream_model(
    model: StreamModel,
    *,
    min_duration_s: float = 0.3,
    max_duration_s: float = 120.0,
) -> None:
    """Exercise frontend, step, and head graphs once before announcing serving."""
    probe = _warmup_sine(_warmup_sample_count(min_duration_s, max_duration_s))
    session = model.open_stream(language=None)
    try:
        try:
            session.push_pcm(probe, sample_rate_hz=RATE)
            record = _final_record(session, None, None)
            status = record.get("status")
            if not isinstance(status, str) or status not in _WARMUP_SCORED_STATUSES:
                raise RuntimeError(f"SER streaming warm-up did not reach scoring ({status!r})")
        except BaseException:
            session.cancel()
            raise
    finally:
        session.close()


_warm_up_stream_model = warm_up_stream_model


class NativeSession(Protocol):
    def push_pcm(self, samples: npt.NDArray[np.float32], *, sample_rate_hz: int) -> object: ...
    @property
    def finalize(self) -> Callable[..., Record]: ...
    def cancel(self) -> None: ...
    def close(self) -> None: ...


class StreamModel(Protocol):
    def open_stream(self, *, language: str | None) -> NativeSession: ...


class BatchModel(Protocol):
    def analyze(
        self, samples: npt.NDArray[np.float32], *, sample_rate_hz: int, language: str | None
    ) -> Record: ...


def _samples(pcm: bytes) -> npt.NDArray[np.float32]:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768.0)


class _LanguageUnavailable(Exception):
    pass


def _final_record(session: NativeSession, language: str | None, opening_hint: str | None) -> Record:
    finalize = session.finalize
    if "language" in inspect.signature(finalize).parameters:
        return finalize(reset=False, language=language)["record"]
    if opening_hint != language:
        raise _LanguageUnavailable
    return finalize(reset=False)["record"]


def _result(record: Record) -> Reply:
    # Native fields stay opaque here. Limit both the pending-result cache and
    # its eventual wire representation before retaining the result.
    if len(json.dumps(record, allow_nan=False, separators=(",", ":")).encode()) > MAX_RECORD_BYTES:
        return _shed("capacity")
    return {"state": "result", "record": record}


def _shed(reason: str) -> Reply:
    return {"state": "shed", "reason": reason}


def _proof(header: Mapping[str, object]) -> _Proof:
    return cast(int, header["rate"]), cast(int, header["samples"]), cast(str, header["digest"])


@dataclass
class _Turn:
    source: object | None
    hint: str | None
    session: NativeSession | None = None
    claimant: object | None = None
    claim_proof: _Proof | None = None
    claim_language: str | None = None
    accepted: _Proof | None = None
    heard: Any = field(default_factory=hashlib.sha256)
    tail: bytearray = field(default_factory=bytearray)
    samples: int = 0
    next_seq: int = 0
    hop_bytes: int = FIRST_HOP_BYTES
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    expired: asyncio.TimerHandle | None = None
    discarded: bool = False


class _Peer(asyncio.StreamReader):
    """Release a disconnected worker's fallback reservation while another is still running."""

    def __init__(self, disconnect: Callable[[_Peer], None]) -> None:
        super().__init__()
        self.disconnect = disconnect
        self.queued: asyncio.Task[Any] | None = None

    def feed_eof(self) -> None:
        super().feed_eof()
        self.disconnect(self)
        if self.queued:
            self.queued.cancel()

    def set_exception(self, exc: Exception) -> None:
        super().set_exception(exc)
        self.disconnect(self)
        if self.queued:
            self.queued.cancel()


class StreamingService:
    """Single-stream SER service. Native sessions run behind a FIFO, one hop per admission."""

    def __init__(
        self,
        model: StreamModel | None,
        *,
        batch: BatchModel | None = None,
        limit: int = 1,
        native_timeout_s: float = 10.0,
        per_audio_second: float = 2.0,
        idle_s: float = 120.0,
        claim_wait_s: float = CLAIM_WAIT_S,
    ) -> None:
        if limit != 1:
            raise ValueError("single-stream SER supports at most one live stream")
        self.model = model
        self.batch = batch
        self.limit = limit
        self.native_timeout_s = native_timeout_s
        self.per_audio_second = per_audio_second
        self.idle_s = idle_s
        self.claim_wait_s = min(claim_wait_s, idle_s)
        self._turns: dict[TurnKey, _Turn] = {}
        self._slots = 0
        self._broken = False
        self._gate = asyncio.Lock()
        self._batch_gate = asyncio.Lock()
        self._offline: set[TurnKey] = set()
        self._deadlines: dict[object, float] = {}
        self._answers: OrderedDict[TurnKey, tuple[float, object | None, Reply]] = OrderedDict()
        self._tasks: set[asyncio.Task[object]] = set()
        self._peers: set[asyncio.StreamWriter] = set()

    def _gauges(self) -> None:
        telemetry.record_metric("therapy_ser_stream_slots", self._slots, {"kind": "used"})
        telemetry.record_metric("therapy_ser_stream_slots", self.limit, {"kind": "limit"})
        telemetry.record_metric("therapy_ser_fallback_queue_depth", max(0, len(self._offline) - 1), {})

    def _task(self, work: Coroutine[Any, Any, object]) -> None:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _touch(self, key: TurnKey, turn: _Turn, *, timeout_s: float | None = None) -> None:
        if turn.expired:
            turn.expired.cancel()

        def expire() -> None:
            if not turn.discarded:
                if turn.claimant is None:
                    telemetry.record_metric("therapy_ser_shed_total", 1, {"reason": "deadline"})
                self._task(self._discard(key, turn, "deadline"))

        delay = self.idle_s if timeout_s is None else timeout_s
        turn.expired = asyncio.get_running_loop().call_later(delay, expire)

    def _remember(self, key: TurnKey, owner: object | None, reply: Reply) -> None:
        # Final answers belong to the claimant. A consumed result leaves a small
        # tombstone to fence automatic retries while releasing the native bytes.
        self._answers[key] = (clock.now() + self.idle_s, owner, reply)
        self._answers.move_to_end(key)
        while len(self._answers) > max(16, self.limit * 4):
            self._answers.popitem(last=False)

    def _prior(self, key: TurnKey) -> tuple[float, object | None, Reply] | None:
        now = clock.now()
        while self._answers and next(iter(self._answers.values()))[0] < now:
            self._answers.popitem(last=False)
        return self._answers.get(key)

    async def _native[T](self, fn: Callable[[], T], timeout: float | None = None) -> T:
        token = object()
        self._deadlines[token] = clock.now() + (timeout if timeout is not None else self.native_timeout_s)
        try:
            return await asyncio.to_thread(fn)
        finally:
            self._deadlines.pop(token)

    async def _hop[T](self, queued: float | None, kind: _Kind, fn: Callable[[], T]) -> T:
        async with self._gate:
            token = object()
            self._deadlines[token] = clock.now() + self.native_timeout_s
            try:
                return await telemetry.run_ser_hop(queued, kind, fn)
            finally:
                self._deadlines.pop(token)

    async def _release(self, key: TurnKey, turn: _Turn, *, cancel: bool) -> None:
        # The caller holds turn.lock. A cancellation requested during a native
        # call marks the turn discarded at once and waits here before touching it.
        if self._turns.get(key) is not turn:
            return
        try:
            if turn.session is not None:
                try:
                    if cancel:
                        await self._native(turn.session.cancel)
                finally:
                    await self._native(turn.session.close)
        except Exception:
            # The model's concurrency slot may still be held. The next health
            # probe replaces this process before it can accept another job.
            self._broken = True
        finally:
            self._turns.pop(key, None)
            if turn.expired:
                turn.expired.cancel()
            turn.tail.clear()
            self._slots -= 1
            self._gauges()

    async def _discard(self, key: TurnKey, turn: _Turn, reason: str) -> Reply:
        turn.discarded = True
        async with turn.lock:
            if self._turns.get(key) is turn:
                try:
                    await self._release(key, turn, cancel=True)
                finally:
                    # An unstreamable turn may use a separate whole-recording
                    # fallback, unless a worker already claimed this stream.
                    if turn.claimant is not None:
                        self._remember(key, turn.claimant, _shed(reason))
        return _shed(reason)

    async def _open(self, key: TurnKey, peer: object, hint: str | None) -> Reply:
        if self.model is None:
            return {"state": "miss"}
        if key in self._turns or key in self._offline or self._prior(key) is not None:
            return _shed("stale_claim")
        if self._slots >= self.limit:
            return _shed("capacity")
        turn = _Turn(peer, hint)
        self._turns[key] = turn
        self._slots += 1
        self._gauges()
        async with turn.lock:
            try:
                turn.session = await self._native(partial(self.model.open_stream, language=hint))
            except Exception:
                await self._release(key, turn, cancel=True)
                return _shed("sidecar_down")
        self._touch(key, turn)
        return {"state": "open"}

    async def _push(self, key: TurnKey, turn: _Turn, seq: int, pcm: bytes, queued: float | None) -> Reply:
        if turn.accepted or seq != turn.next_seq or (turn.samples * 2 + len(pcm)) > MAX_AUDIO_BYTES:
            return await self._discard(key, turn, "not_accepted")
        turn.next_seq += 1
        turn.heard.update(pcm)
        turn.samples += len(pcm) // 2
        turn.tail.extend(pcm)
        try:
            async with turn.lock:
                session = turn.session
                assert session is not None
                while not turn.discarded and len(turn.tail) >= turn.hop_bytes:
                    hop = bytes(turn.tail[: turn.hop_bytes])
                    del turn.tail[: turn.hop_bytes]
                    turn.hop_bytes = HOP_BYTES
                    await self._hop(
                        queued,
                        "hop",
                        lambda chunk=hop: session.push_pcm(_samples(chunk), sample_rate_hz=RATE),
                    )
        except Exception:
            return await self._discard(key, turn, "sidecar_down")
        return _shed("cancelled") if turn.discarded else {"state": "pushed"}

    def _maybe_finalize(self, key: TurnKey, turn: _Turn) -> None:
        if turn.accepted is not None and turn.claimant is not None and not turn.discarded:
            self._task(self._finish(key, turn, clock.now()))

    async def _finish(self, key: TurnKey, turn: _Turn, queued: float) -> None:
        async with turn.lock:
            if self._turns.get(key) is not turn or turn.discarded:
                return
            session = turn.session
            assert session is not None

            def finalize() -> Record:
                if turn.tail:
                    session.push_pcm(_samples(bytes(turn.tail)), sample_rate_hz=RATE)
                return _final_record(session, turn.claim_language, turn.hint)

            answer = _shed("sidecar_down")
            try:
                if turn.claim_proof != turn.accepted:
                    answer = _shed("digest_mismatch")
                else:
                    record = await self._hop(queued, "final_tail", finalize)
                    answer = _result(record)
            except _LanguageUnavailable:
                answer = _shed("language_unavailable")
            except Exception:
                pass
            finally:
                try:
                    await self._release(key, turn, cancel=answer["state"] != "result")
                finally:
                    self._remember(key, turn.claimant, _shed("cancelled") if turn.discarded else answer)

    def _collect(self, key: TurnKey, peer: object, *, querying: bool) -> Reply:
        prior = self._prior(key)
        if prior is None:
            return {"state": "miss"} if querying else _shed("stale_claim")
        _, owner, answer = prior
        if peer is not owner:
            return _shed("stale_claim")
        self._remember(key, None, _shed("stale_claim"))
        return answer

    async def _offline_stream(self, pcm: bytes, language: str | None, reader: _Peer, queued: float) -> Reply:
        if self.model is None or self._slots >= self.limit:
            return _shed("capacity")
        self._slots += 1
        self._gauges()
        try:
            session = await self._native(partial(self.model.open_stream, language=language))
            try:
                # Release the fair queue between hops even on a full-length POST.
                cursor, size = 0, FIRST_HOP_BYTES
                while len(pcm) - cursor >= size:
                    if reader.at_eof():
                        return _shed("cancelled")
                    chunk = pcm[cursor : cursor + size]
                    await self._hop(
                        queued,
                        "hop",
                        lambda part=chunk: session.push_pcm(_samples(part), sample_rate_hz=RATE),
                    )
                    cursor += size
                    size = HOP_BYTES
                    queued = clock.now()

                def finalize_tail() -> Record:
                    if cursor < len(pcm):
                        session.push_pcm(_samples(pcm[cursor:]), sample_rate_hz=RATE)
                    return _final_record(session, language, language)

                record = await self._hop(queued, "final_tail", finalize_tail)
                return _result(record)
            finally:
                try:
                    await self._native(session.close)
                except Exception:
                    self._broken = True
                    raise
        finally:
            self._slots -= 1
            self._gauges()

    async def _fallback(self, key: TurnKey, pcm: bytes, language: str | None, reader: _Peer) -> Reply:
        if key in self._turns or key in self._offline or self._prior(key) is not None:
            return _shed("stale_claim")
        if len(self._offline) >= 1 + MAX_WAITING:
            return _shed("queue_full")
        queued = clock.now()
        self._offline.add(key)
        self._gauges()
        reader.queued = asyncio.current_task()
        try:
            async with self._batch_gate:
                reader.queued = None  # A native call must finish before touching its session.
                if reader.at_eof():
                    return _shed("cancelled")
                if self.batch is None:
                    result = await self._offline_stream(pcm, language, reader, queued)
                else:
                    timeout = self.native_timeout_s + len(pcm) / (2 * RATE) * self.per_audio_second
                    batch = self.batch
                    record = await self._native(
                        lambda: batch.analyze(_samples(pcm), sample_rate_hz=RATE, language=language),
                        timeout,
                    )
                    result = _result(record)
                if result["state"] == "result":
                    self._remember(key, None, _shed("stale_claim"))
                return result
        except Exception:
            return _shed("sidecar_down")
        finally:
            reader.queued = None
            self._offline.remove(key)
            self._gauges()

    async def _request(self, reader: _Peer, frame: Frame) -> Reply:
        peer = reader
        h, pcm = frame.header, frame.payload
        op = h["op"]
        if op == "hello":
            return {
                "state": "hello",
                "warm": True,
                "native_healthy": not self._broken
                and all(deadline > clock.now() for deadline in self._deadlines.values()),
                "streaming": self.model is not None,
            }
        if self._broken:
            return _shed("sidecar_down")
        key = cast(TurnKey, tuple(cast(list[str], h["key"])))
        language = cast(str | None, h.get("language"))
        if op == "open":
            return await self._open(key, peer, language)
        if op == "fallback":
            return await self._fallback(key, pcm, language, reader)
        if key in self._offline:
            return _shed("stale_claim")
        turn = self._turns.get(key)
        if turn is None:
            return self._collect(key, peer, querying=op == "claim")
        if turn.discarded:
            return _shed("cancelled")
        if op == "claim":
            if turn.claimant is not None and (
                turn.claimant is not peer or turn.claim_proof != _proof(h) or turn.claim_language != language
            ):
                return _shed("stale_claim")
            if turn.claimant is None:
                turn.claimant, turn.claim_proof, turn.claim_language = peer, _proof(h), language
                self._maybe_finalize(key, turn)
            return {"state": "pending"}
        if op == "result":
            return {"state": "pending"} if turn.claimant is peer else _shed("stale_claim")
        if op == "cancel":
            if turn.source is peer or turn.claimant is peer:
                return await self._discard(key, turn, "cancelled")
            if (
                turn.source is None
                and turn.claimant is None
                and turn.accepted is not None
                and "digest" in h
                and _proof(h) == turn.accepted
            ):
                return await self._discard(key, turn, "cancelled")
            return _shed("stale_claim")
        if turn.source is not peer or turn.discarded:
            return _shed("stale_claim")
        self._touch(key, turn)
        if op == "push_pcm":
            stamp = cast(float | None, h.get("queued_at"))
            queued = clock.now() if stamp is None else stamp if clock.measure(stamp) is not None else None
            return await self._push(key, turn, cast(int, h["seq"]), pcm, queued)
        if op == "accepted_end":
            proof = _proof(h)
            if proof != (RATE, turn.samples, turn.heard.hexdigest()):
                return await self._discard(key, turn, "digest_mismatch")
            turn.source, turn.accepted = None, proof
            if turn.claimant is None:
                self._touch(key, turn, timeout_s=self.claim_wait_s)
            self._maybe_finalize(key, turn)
            return {"state": "accepted"}
        return _shed("not_accepted")

    def _disconnect(self, peer: _Peer) -> None:
        for turn in self._turns.values():
            if peer is turn.source or peer is turn.claimant:
                turn.discarded = True

    def _connected(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._task(self._serve_peer(reader, writer))

    async def _serve_peer(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if len(self._peers) >= self.limit * 2 + MAX_WAITING + 8:
            writer.close()
            return
        self._peers.add(writer)
        peer = reader
        try:
            while not reader.at_eof():
                frame = await read_request(reader)
                answer = await self._request(cast(_Peer, reader), frame)
                await send_reply(writer, answer)
        except (OSError, ValueError, RecursionError):
            pass
        finally:
            self._peers.discard(writer)
            writer.close()
            for key, turn in list(self._turns.items()):
                if peer is turn.source or peer is turn.claimant:
                    await self._discard(key, turn, "cancelled")
            for key, (_, owner, _) in tuple(self._answers.items()):
                if owner is peer:
                    self._remember(key, None, _shed("stale_claim"))

    @asynccontextmanager
    async def listen(self, path: Path) -> AsyncGenerator[None]:
        self._gauges()
        # asyncio.start_unix_server(path=...) may unlink an existing socket.
        # The parent's ownership check must remain authoritative at bind time.
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(os.fspath(path))
            os.chmod(path, 0o600)
            loop = asyncio.get_running_loop()
            server = await loop.create_unix_server(
                lambda: asyncio.StreamReaderProtocol(_Peer(self._disconnect), self._connected),
                sock=sock,
            )
            async with server:
                try:
                    yield
                finally:
                    server.close()
                    for writer in tuple(self._peers):
                        writer.close()
                    for key, turn in list(self._turns.items()):
                        await self._discard(key, turn, "cancelled")
                    if self._tasks:
                        await asyncio.gather(*self._tasks, return_exceptions=True)


def _stream_onnx_env_configured() -> bool:
    return bool(
        os.environ.get("SER_STREAM_FRONTEND_ONNX_PATH", "").strip()
        or os.environ.get("SER_STREAM_STEP_ONNX_PATH", "").strip()
    )


def _is_non_streaming_artifact_error(api: Any, exc: BaseException) -> bool:
    load_error = getattr(api, "AnalysisModelLoadError", None)
    if not isinstance(load_error, type) or not issubclass(load_error, BaseException):
        return False
    return isinstance(exc, load_error) and "requires a streaming model artifact" in str(exc)


def _is_profile_mismatch_error(api: Any, exc: BaseException) -> bool:
    load_error = getattr(api, "AnalysisModelLoadError", None)
    if not isinstance(load_error, type) or not issubclass(load_error, BaseException):
        return False
    return isinstance(exc, load_error) and (
        type(exc).__name__ == "ModelProfileMismatch"
        or "does not match the requested profile" in str(exc)
    )


_FRAMING_FIELDS: tuple[tuple[str, str], ...] = (
    ("stream_frame_mode", "frame_mode"),
    ("silence_rms_dbfs", "silence_rms_dbfs"),
    ("phrase_pause_hops", "phrase_pause_hops"),
    ("phrase_min_active_hops", "phrase_min_active_hops"),
    ("phrase_max_hops", "phrase_max_hops"),
)


def _framing_kwargs(
    config_cls: Any, options: Mapping[str, Any], *, utterance: bool
) -> dict[str, Any]:
    params = inspect.signature(config_cls).parameters
    accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if utterance and (accepts_kwargs or "schema_version" in params):
        kwargs["schema_version"] = "ser.utterance/v3"
    for opt_key, cfg_key in _FRAMING_FIELDS:
        value = options.get(opt_key)
        if value is None:
            continue
        if not accepts_kwargs and cfg_key not in params:
            name = "AnalysisConfig" if utterance else "StreamConfig"
            raise ValueError(f"Installed ser {name} does not support {cfg_key!r}")
        kwargs[cfg_key] = value
    return kwargs


def _stream_config_kwargs(
    config_cls: Any, common: Mapping[str, Any], options: Mapping[str, Any], *, limit: int
) -> dict[str, Any]:
    if options.get("stream_frame_mode") == "window":
        raise ValueError("frame_mode='window' is only valid for UtteranceAnalyzer")
    return {
        **common,
        "max_concurrent_streams": limit,
        **_framing_kwargs(config_cls, options, utterance=False),
    }


def _analysis_config_kwargs(
    config_cls: Any, common: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, Any]:
    if options.get("stream_frame_mode") == "hop":
        raise ValueError("frame_mode='hop' is only valid for StreamingAnalyzer")
    return {
        **common,
        "timeout_floor_s": options.get("timeout_floor_s", 10.0),
        "timeout_per_audio_second": options.get("timeout_per_audio_second", 2.0),
        "worker_start_timeout_s": options.get("start_timeout_s", 120.0),
        **_framing_kwargs(config_cls, options, utterance=True),
    }


def load_ser_analyzers(
    options: Mapping[str, Any], *, limit: int = 1
) -> tuple[StreamModel | None, BatchModel | None, Callable[[], None]]:
    """Load SER's streaming or batch analyzer with warm-up and v3 schema support."""
    from therapy.observability.inference_loads import install_inference_session_observer
    from therapy.perception.ser_adapter import (
        _FAST_MODEL_SHA256,  # pyright: ignore[reportPrivateUsage]
    )

    # The observer imports ORT first, so apply SER's first-import policy here.
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    install_inference_session_observer()
    api = importlib.import_module("ser.api")
    stream = getattr(api, "StreamingAnalyzer", None)
    config = getattr(api, "StreamConfig", None)
    profile_configured = bool(options.get("profile_configured", "profile" in options))
    batch_profile = options.get("profile", "medium")
    model_path = options.get("model_path")
    common = {
        "min_duration_s": options.get("min_duration_s", 0.3),
        "max_duration_s": options.get("max_duration_s", 120.0),
        "max_threads": options.get("max_threads", 2),
        "isolation": "inline",
    }
    batch_sha = options.get("expected_sha256")
    stream_sha = os.environ.get("THERAPY_SER_MODEL_SHA256") or options.get("stream_expected_sha256")
    medium_sha = stream_sha or (None if batch_sha == _FAST_MODEL_SHA256 else batch_sha)
    batch_args = {
        "profile": batch_profile,
        "model_path": model_path,
        "expected_sha256": batch_sha,
    }
    has_batch = getattr(api, "UtteranceAnalyzer", None) is not None
    stream_configured = _stream_onnx_env_configured()
    try_stream = (
        stream is not None
        and config is not None
        and (not profile_configured or batch_profile == "medium")
    )
    if options.get("stream_frame_mode") == "window":
        if stream_configured:
            raise ValueError(
                "THERAPY_SER_FRAME_MODE='window' is only valid for UtteranceAnalyzer, not streaming SER"
            )
        if has_batch:
            try_stream = False
    if try_stream and model_path is None:
        if stream_configured:
            raise ValueError(
                "THERAPY_SER_MODEL_PATH is required when streaming SER ONNX paths are configured"
            )
        if has_batch:
            try_stream = False
    if try_stream:
        assert stream is not None
        assert config is not None
        # The batch profile's default digest belongs to the old v2 artifact.
        # An explicit deployment pin still verifies the streaming artifact.
        stream_args = {
            "profile": "medium",
            "model_path": model_path,
            "expected_sha256": stream_sha,
        }
        stream_cfg = config(**_stream_config_kwargs(config, common, options, limit=limit))
        try:
            analyzer = stream.load(**stream_args, config=stream_cfg)
        except Exception as exc:
            non_streaming = _is_non_streaming_artifact_error(api, exc)
            allow_fallback = (
                not stream_configured
                and has_batch
                and (non_streaming or (not profile_configured and _is_profile_mismatch_error(api, exc)))
            )
            if not allow_fallback:
                raise
            # The probe verified a medium artifact. SER checks the digest before the profile.
            if non_streaming and not profile_configured and batch_sha == _FAST_MODEL_SHA256:
                batch_args["expected_sha256"] = medium_sha
        else:
            try:
                warm_up_stream_model(
                    analyzer,
                    min_duration_s=float(common["min_duration_s"]),
                    max_duration_s=float(common["max_duration_s"]),
                )
            except BaseException:
                analyzer.close()
                raise
            return analyzer, None, analyzer.close
    analysis_cfg = api.AnalysisConfig(**_analysis_config_kwargs(api.AnalysisConfig, common, options))
    try:
        batch = api.UtteranceAnalyzer.load(**batch_args, config=analysis_cfg)
    except Exception as exc:
        if (
            profile_configured or batch_profile == "medium" or model_path is None
            or not _is_profile_mismatch_error(api, exc)
        ):
            raise
        batch = api.UtteranceAnalyzer.load(
            profile="medium", model_path=model_path, expected_sha256=medium_sha, config=analysis_cfg
        )
    return None, batch, batch.close


def _load(options: Mapping[str, Any]) -> tuple[StreamingService, Callable[[], None]]:
    limit = 1
    native = options.get("native_deadline_s")
    timeout = float(native or options.get("timeout_floor_s", 10.0))
    per_second = 0.0 if native else float(options.get("timeout_per_audio_second", 2.0))
    model, batch, close = load_ser_analyzers(options, limit=limit)
    return StreamingService(
        model, batch=batch, limit=limit, native_timeout_s=timeout, per_audio_second=per_second
    ), close


async def run_sidecar(socket_path: Path, options: Mapping[str, Any]) -> None:
    from therapy import __version__
    from therapy.observability.config import ObservabilityConfig
    from therapy.observability.inference_loads import announce_serving
    from therapy.observability.logging import configure_stdout_json_logging
    from therapy.observability.stalls import watch_event_loop_stalls

    config = ObservabilityConfig.from_env()
    configure_stdout_json_logging(
        level=config.log_level,
        service_version=__version__,
        environment=config.environment,
        service_name="therapy-ser",
    )
    telemetry.initialize(
        config, service_version=__version__, instrument_http=False, service_name="therapy-ser"
    )
    try:
        async with watch_event_loop_stalls(
            threshold_s=config.stall_threshold_ms / 1000,
            poll_s=config.stall_poll_ms / 1000,
        ):
            runtime, close = await asyncio.to_thread(_load, options)
            try:
                announce_serving(component="ser")
                async with runtime.listen(socket_path):
                    await asyncio.Event().wait()
            finally:
                await asyncio.to_thread(close)
    finally:
        await asyncio.to_thread(telemetry.shutdown)
