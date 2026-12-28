# pyright: reportPrivateUsage=false
"""Attempt-based STT metering across batch Scribe, LiveScribe, and forced-language re-decodes."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal, cast
from urllib.parse import parse_qs, urlparse

import pytest
from pipecat.transcriptions.language import Language

from therapy import extensions
from therapy.extensions import (
    STTRoute,
    STTUsageReport,
    WorkerPolicy,
)
from therapy.inference import client as client_module
from therapy.inference.streamed_turns import StreamedTurns
from therapy.inference.types import DecodedUtterance
from therapy.inference_routing import report_stt_usage
from therapy.integrations.pipecat import pipeline
from therapy.speech import scribe
from therapy.voice import live_scribe, stream_ingest
from therapy.voice.fence import own_session
from therapy.voice.stream_wire import (
    PcmFrame,
    SpanMark,
    StreamEvent,
    TurnAudioStream,
    TurnEnded,
)

pytestmark = pytest.mark.unit

RATE = scribe.RATE
CHUNK = b"\x00\x04" * (RATE // 10)  # 100 ms loud 16 kHz mono PCM16 (3,200 bytes)
QUIET = b"\x00\x00" * (RATE // 10)  # 100 ms silence (3,200 bytes)


def _close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9)


def _const_stt(
    stt: scribe.ScribeSTT | None,
) -> Callable[[STTRoute | None, scribe.ScribeSTT | None], scribe.ScribeSTT | None]:
    def resolve(_route: STTRoute | None, _default: scribe.ScribeSTT | None = None) -> scribe.ScribeSTT | None:
        return stt

    return resolve


class _FakeScribeSocket:
    """In-memory Scribe WebSocket driving deterministic send/error/cancel behavior."""

    def __init__(
        self,
        *,
        fail_handshake: Exception | None = None,
        fail_on_send: int | None = None,
        send_error: Exception | None = None,
        server_error_after_send: tuple[int, str] | None = None,
        block_on_send: int | None = None,
        send_started: asyncio.Event | None = None,
        reply: Callable[[bytes, dict[str, str]], tuple[str, str]] | None = None,
    ) -> None:
        self._fail_handshake = fail_handshake
        self._fail_on_send = fail_on_send
        self._send_error = send_error
        self._server_error_after_send = server_error_after_send
        self._block_on_send = block_on_send
        self._send_started = send_started
        self._reply = reply
        self._incoming: asyncio.Queue[str] = asyncio.Queue()
        self.sends = 0
        self.received_pcm = bytearray()
        self.queries: list[dict[str, str]] = []
        self.closed = False

    @asynccontextmanager
    async def connect(self, url: str, _headers: dict[str, str]) -> AsyncGenerator[_FakeScribeSocket]:
        parsed = urlparse(url)
        query = {k: v[-1] for k, v in parse_qs(parsed.query).items()}
        self.queries.append(query)
        if self._fail_handshake is not None:
            raise self._fail_handshake
        self._incoming = asyncio.Queue()
        self._incoming.put_nowait(json.dumps({"message_type": "session_started"}))
        try:
            yield self
        finally:
            self.closed = True

    async def send(self, raw: str) -> None:
        self.sends += 1
        if self._block_on_send is not None and self.sends == self._block_on_send:
            if self._send_started is not None:
                self._send_started.set()
            await asyncio.Future()
        if self._fail_on_send is not None and self.sends == self._fail_on_send:
            assert self._send_error is not None
            raise self._send_error
        msg = json.loads(raw)
        pcm = base64.b64decode(msg["audio_base_64"])
        self.received_pcm.extend(pcm)
        if self._server_error_after_send is not None and self.sends == self._server_error_after_send[0]:
            self._incoming.put_nowait(json.dumps({"message_type": self._server_error_after_send[1]}))
            return
        if msg.get("commit"):
            query = self.queries[-1] if self.queries else {}
            if self._reply is not None:
                text, lang = self._reply(bytes(self.received_pcm), query)
            else:
                text, lang = "hello world", query.get("language_code") or "eng"
            self._incoming.put_nowait(json.dumps({"message_type": "committed_transcript", "text": text}))
            if "language_code" not in query:
                self._incoming.put_nowait(json.dumps({
                    "message_type": "committed_transcript_with_timestamps",
                    "text": text,
                    "language_code": lang,
                    "language_probability": 0.99,
                }))

    async def recv(self) -> str:
        return await self._incoming.get()

    async def close(self) -> None:
        self.closed = True


@dataclass
class _FakeStream:
    turn_id: str
    items: list[StreamEvent]
    session_id: str = "sess-1"
    account_id: str = "acct-1"
    rate: int = RATE
    on_frame: Callable[[int], None] | None = None

    def __aiter__(self) -> AsyncIterator[PcmFrame]:
        async def _frames() -> AsyncIterator[PcmFrame]:
            for item in self.items:
                if isinstance(item, PcmFrame):
                    yield item

        return _frames()

    async def events(self, *, require_continuity: bool = False) -> AsyncIterator[StreamEvent]:
        _ = require_continuity
        for index, item in enumerate(self.items):
            if self.on_frame is not None:
                self.on_frame(index)
            yield item

    async def final_span(self) -> tuple[int, int] | None:
        return None


def _ended(
    status: Literal["accepted", "rejected", "retryable", "abandoned"],
    pcm: bytes,
    *,
    sha256: str | None = None,
    reason: str | None = None,
) -> TurnEnded:
    samples = len(pcm) // 2
    return TurnEnded(
        status,
        reason,
        0,
        samples,
        samples,
        sha256 if sha256 is not None else (hashlib.sha256(pcm).hexdigest() if status == "accepted" else None),
    )


def _route(
    ref: str = "cred-1",
    *,
    route_id: str = "route-stt-1",
    stamp: str = "route-stt-1@prof-a:1:g:1",
    pool: bool = False,
    allow_local_fallback: bool = True,
) -> STTRoute:
    return STTRoute(
        "elevenlabs",
        api_key=f"key-{ref}",
        credential_ref=ref,
        credential_generation="gen-1",
        model="scribe_v3_live",
        route_id=route_id,
        route_stamp=stamp,
        credential_pool=pool,
        allow_local_fallback=allow_local_fallback,
    )


def test_report_stt_usage_filters_invalid_seconds_and_swallows_recorder_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[STTUsageReport] = []

    def boom(_report: STTUsageReport) -> None:
        raise RuntimeError("db busy")

    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (
            WorkerPolicy(record_stt_usage=boom),
            WorkerPolicy(record_stt_usage=seen.append),
        ),
    )

    bad_values: tuple[float, ...] = (0.0, -1.0, math.nan, math.inf, cast(float, True))
    for bad in bad_values:
        report_stt_usage(STTUsageReport(
            account_id="acct-1",
            attempt_id="att-bad",
            slot="batch_stt",
            provider="elevenlabs",
            model="scribe_v3_live",
            credential_ref="cred-1",
            route_id="route-1",
            route_stamp="stamp-1",
            audio_seconds=bad,
        ))
    assert seen == []

    valid = STTUsageReport(
        account_id="acct-1",
        attempt_id="att-good",
        slot="batch_stt",
        provider="elevenlabs",
        model="scribe_v3_live",
        credential_ref="cred-1",
        route_id="route-1",
        route_stamp="stamp-1",
        audio_seconds=1.5,
        disposition="delivered",
        turn_id="turn-good",
        session_id="sess-good",
        redecode=False,
    )
    report_stt_usage(valid)
    assert seen == [valid]


def test_batch_scribe_delivered_records_attempt_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    reports: list[STTUsageReport] = []
    route = _route("cred-batch", route_id="rt-batch", stamp="rt-batch@prof:1:g:1")
    sock = _FakeScribeSocket()
    stt = scribe.ScribeSTT("key-cred-batch", connect=sock.connect, credential_ref="cred-batch")
    monkeypatch.setattr(scribe, "for_route", _const_stt(stt))
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(
            resolve_stt=lambda _acct: route,
            record_stt_usage=reports.append,
        ),),
    )

    pcm = CHUNK * 4

    async def scenario() -> None:
        own_session("sess-batch", account_id="acct-1")
        heard = await pipeline._heard_by_scribe(pcm, None, 0.6, turn_id="turn-batch", recall=False)
        assert heard is not None
        assert heard.text == "hello world"

    asyncio.run(scenario())
    assert len(reports) == 1
    rep = reports[0]
    assert rep.account_id == "acct-1"
    assert rep.attempt_id
    assert rep.slot == "batch_stt"
    assert rep.provider == "elevenlabs"
    assert rep.model == "scribe_v3_live"
    assert rep.credential_ref == "cred-batch"
    assert rep.route_id == "rt-batch"
    assert rep.route_stamp == "rt-batch@prof:1:g:1"
    assert _close(rep.audio_seconds, 0.4)
    assert rep.disposition == "delivered"
    assert rep.turn_id == "turn-batch"
    assert rep.session_id == "sess-batch"
    assert rep.redecode is False


def test_batch_scribe_silent_clip_emits_no_report(monkeypatch: pytest.MonkeyPatch) -> None:
    reports: list[STTUsageReport] = []
    route = _route("cred-batch")
    sock = _FakeScribeSocket()
    stt = scribe.ScribeSTT("key", connect=sock.connect, credential_ref="cred-batch")
    monkeypatch.setattr(scribe, "for_route", _const_stt(stt))
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(resolve_stt=lambda _acct: route, record_stt_usage=reports.append),),
    )

    async def scenario() -> None:
        own_session("sess-silent", account_id="acct-1")
        heard = await pipeline._heard_by_scribe(QUIET * 5, None, 0.6, turn_id="turn-silent", recall=False)
        assert heard is not None
        assert heard.text == ""

    asyncio.run(scenario())
    assert reports == []


def test_batch_scribe_discarded_when_post_result_route_revoked(monkeypatch: pytest.MonkeyPatch) -> None:
    reports: list[STTUsageReport] = []
    route = _route("cred-1")
    sock = _FakeScribeSocket()
    stt = scribe.ScribeSTT("key", connect=sock.connect, credential_ref="cred-1")
    revoked = False

    def reply(audio: bytes, _query: dict[str, str]) -> tuple[str, str]:
        nonlocal revoked
        revoked = True
        assert audio
        return "revoked words", "eng"

    sock._reply = reply
    monkeypatch.setattr(scribe, "for_route", _const_stt(stt))
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(
            resolve_stt=lambda _acct: route,
            is_route_current=lambda _acct, _slot, _stamp: not revoked,
            record_stt_usage=reports.append,
        ),),
    )

    async def scenario() -> None:
        own_session("sess-disc", account_id="acct-1")
        heard = await pipeline._heard_by_scribe(CHUNK * 3, None, 0.6, turn_id="turn-disc", recall=False)
        assert heard is None

    asyncio.run(scenario())
    assert len(reports) == 1
    assert reports[0].disposition == "discarded"
    assert _close(reports[0].audio_seconds, 0.3)
    assert reports[0].turn_id == "turn-disc"


def test_batch_scribe_retried_and_pre_send_handshake_failure_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    reports: list[STTUsageReport] = []
    r1 = _route("cred-1", route_id="rt-pool", stamp="rt-pool@p:1:g:1", pool=True)
    r2 = _route("cred-2", route_id="rt-pool", stamp="rt-pool@p:1:g:2", pool=True)
    r3 = _route("cred-3", route_id="rt-pool", stamp="rt-pool@p:1:g:3", pool=True)

    # Attempt 1: handshake fails before session_started (0 audio sent -> NO report)
    s1 = _FakeScribeSocket(fail_handshake=scribe.ScribeError("HTTP 429", 429))
    # Attempt 2: sends 2 chunks (0.2 s), then server returns rate_limited (429) -> retried!
    s2 = _FakeScribeSocket(server_error_after_send=(2, "rate_limited"))
    # Attempt 3: succeeds on full 4 chunks (0.4 s) -> delivered!
    s3 = _FakeScribeSocket()

    sockets = {"cred-1": s1, "cred-2": s2, "cred-3": s3}
    routes_by_call = [r2, r3]

    def for_route(route: STTRoute | None, _default: scribe.ScribeSTT | None = None) -> scribe.ScribeSTT:
        assert route is not None
        assert route.credential_ref is not None
        return scribe.ScribeSTT(
            route.api_key or "k",
            connect=sockets[route.credential_ref].connect,
            credential_ref=route.credential_ref,
        )

    def next_alternate(_acct: str, _route: STTRoute, _slot: str) -> STTRoute | None:
        return routes_by_call.pop(0) if routes_by_call else None

    monkeypatch.setattr(scribe, "for_route", for_route)
    monkeypatch.setattr("therapy.inference_routing.alternate_stt_route", next_alternate)
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(
            resolve_stt=lambda _acct: r1,
            record_stt_usage=reports.append,
        ),),
    )

    async def scenario() -> None:
        own_session("sess-retry", account_id="acct-1")
        heard = await pipeline._heard_by_scribe(CHUNK * 4, None, 0.6, turn_id="turn-retry", recall=False)
        assert heard is not None
        assert heard.text == "hello world"

    asyncio.run(scenario())
    assert len(reports) == 2
    assert reports[0].credential_ref == "cred-2"
    assert reports[0].disposition == "retried"
    assert _close(reports[0].audio_seconds, 0.2)
    assert reports[1].credential_ref == "cred-3"
    assert reports[1].disposition == "delivered"
    assert _close(reports[1].audio_seconds, 0.4)
    assert reports[0].attempt_id != reports[1].attempt_id


def test_batch_scribe_unknown_billability_and_midstream_revocation_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports: list[STTUsageReport] = []
    route = _route("cred-1")

    # 1. Mid-stream network drop inside send #2 -> unknown_billability covering 0.2 s attempted
    s_drop = _FakeScribeSocket(fail_on_send=2, send_error=RuntimeError("socket reset"))
    monkeypatch.setattr(
        scribe,
        "for_route",
        _const_stt(scribe.ScribeSTT("k", connect=s_drop.connect, credential_ref="cred-1")),
    )
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(resolve_stt=lambda _acct: route, record_stt_usage=reports.append),),
    )

    async def run_drop() -> None:
        own_session("sess-drop", account_id="acct-1")
        assert await pipeline._heard_by_scribe(CHUNK * 4, None, 0.6, turn_id="turn-drop", recall=False) is None

    asyncio.run(run_drop())
    assert len(reports) == 1
    assert reports[0].disposition == "unknown_billability"
    assert _close(reports[0].audio_seconds, 0.2)

    # 2. Mid-stream route revocation before chunk 2 -> cancelled, counting ONLY chunk 1 (0.1 s)
    reports.clear()
    s_rev = _FakeScribeSocket()
    checks = 0

    def is_current(_acct: str, _slot: str, _stamp: str) -> bool:
        nonlocal checks
        checks += 1
        return checks < 3

    monkeypatch.setattr(
        scribe,
        "for_route",
        _const_stt(scribe.ScribeSTT("k", connect=s_rev.connect, credential_ref="cred-1")),
    )
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(
            resolve_stt=lambda _acct: route,
            is_route_current=is_current,
            record_stt_usage=reports.append,
        ),),
    )

    async def run_rev() -> None:
        own_session("sess-rev", account_id="acct-1")
        assert await pipeline._heard_by_scribe(CHUNK * 4, None, 0.6, turn_id="turn-rev", recall=False) is None

    asyncio.run(run_rev())
    assert len(reports) == 1
    assert reports[0].disposition == "cancelled"
    assert _close(reports[0].audio_seconds, 0.1)


def test_batch_scribe_task_cancellation_schedules_cancelled_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports: list[STTUsageReport] = []
    route = _route("cred-cancel")
    send_started = asyncio.Event()
    s_block = _FakeScribeSocket(block_on_send=2, send_started=send_started)
    monkeypatch.setattr(
        scribe,
        "for_route",
        _const_stt(scribe.ScribeSTT("k", connect=s_block.connect, credential_ref="cred-cancel")),
    )
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(resolve_stt=lambda _acct: route, record_stt_usage=reports.append),),
    )

    async def scenario() -> None:
        own_session("sess-cancel", account_id="acct-1")
        task = asyncio.create_task(
            pipeline._heard_by_scribe(CHUNK * 4, None, 0.6, turn_id="turn-cancel", recall=False)
        )
        await asyncio.wait_for(send_started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await scribe.drain_usage_reports(timeout=2.0)

    asyncio.run(scenario())
    assert len(reports) == 1
    assert reports[0].disposition == "cancelled"
    assert _close(reports[0].audio_seconds, 0.2)
    assert reports[0].turn_id == "turn-cancel"


def test_live_scribe_delivered_and_worker_recall_emits_single_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports: list[STTUsageReport] = []
    route = _route("cred-live", route_id="rt-live", stamp="rt-live@p:1:g:1")
    sock = _FakeScribeSocket()
    stt = scribe.ScribeSTT("k", connect=sock.connect, credential_ref="cred-live")
    monkeypatch.setattr(scribe, "for_route", _const_stt(stt))
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(resolve_stt=lambda _acct: route, record_stt_usage=reports.append),),
    )

    pcm = CHUNK * 4
    digest = hashlib.sha256(pcm).hexdigest()
    turns = StreamedTurns()

    class _RecallClient:
        async def recall_transcript(
            self, audio: bytes, *, turn_id: str, wait_s: float, route_stamp: str | None = None,
        ) -> Any:
            _ = wait_s
            return turns.recall_transcript(("acct-1", "sess-live", turn_id), audio, route_stamp=route_stamp)

    monkeypatch.setattr(client_module, "inference_client", lambda: _RecallClient())

    async def remember(
        sha256: str, samples: int, first_loud: int, text: str,
        language: str | None, quality: Any, language_probability: float | None = None,
        *, attempt_id: str | None = None,
    ) -> None:
        _ = attempt_id
        turns.remember_transcript(
            ("acct-1", "sess-live", "turn-live-1"),
            sha256=sha256,
            samples=samples,
            first_loud=first_loud,
            text=text,
            language=language,
            quality=quality,
            language_probability=language_probability,
            route_stamp=route.route_stamp,
        )

    stream: TurnAudioStream = _FakeStream(
        turn_id="turn-live-1",
        session_id="sess-live",
        account_id="acct-1",
        items=[
            PcmFrame(0, CHUNK),
            PcmFrame(1, CHUNK),
            PcmFrame(2, CHUNK),
            PcmFrame(3, CHUNK),
            _ended("accepted", pcm, sha256=digest),
        ],
    )

    async def scenario() -> None:
        await live_scribe.LiveScribe(stt, remember, account_id="acct-1", route=route).run(stream)
        assert len(reports) == 1
        own_session("sess-live", account_id="acct-1")
        recalled = await pipeline._heard_by_scribe(pcm, None, 0.6, turn_id="turn-live-1", recall=True)
        assert recalled is not None
        assert recalled.text == "hello world"

    asyncio.run(scenario())
    assert len(reports) == 1
    rep = reports[0]
    assert rep.slot == "live_stt"
    assert rep.disposition == "delivered"
    assert rep.credential_ref == "cred-live"
    assert rep.route_id == "rt-live"
    assert _close(rep.audio_seconds, 0.4)
    assert rep.turn_id == "turn-live-1"
    assert rep.session_id == "sess-live"
    assert rep.redecode is False


def test_live_scribe_cancelled_discarded_retried_and_unknown_billability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports: list[STTUsageReport] = []
    route = _route("cred-1", route_id="rt-live", stamp="rt-live@p:1:g:1")
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(record_stt_usage=reports.append),),
    )

    async def noop_remember(*_args: object, **_kwargs: object) -> None:
        return None

    # 1. SpanMark("cancelled") after 3 chunks (0.3 s) stops before trailing chunk 4 -> cancelled, 0.3 s
    s_cancel = _FakeScribeSocket()
    stream_cancel: TurnAudioStream = _FakeStream(
        "turn-c",
        [
            PcmFrame(0, CHUNK),
            PcmFrame(1, CHUNK),
            PcmFrame(2, CHUNK),
            SpanMark("cancelled", 3 * RATE // 10, 3 * RATE // 10),
            PcmFrame(3, CHUNK),
        ],
    )
    asyncio.run(live_scribe.LiveScribe(
        scribe.ScribeSTT("k", connect=s_cancel.connect, credential_ref="cred-1"),
        noop_remember, account_id="acct-1", route=route,
    ).run(stream_cancel))
    assert len(reports) == 1
    assert reports[0].slot == "live_stt"
    assert reports[0].disposition == "cancelled"
    assert _close(reports[0].audio_seconds, 0.3)

    # 2. TurnEnded("accepted") with mismatched sha256 -> discarded
    reports.clear()
    s_mismatch = _FakeScribeSocket()
    pcm3 = CHUNK * 3
    stream_mismatch: TurnAudioStream = _FakeStream(
        "turn-m",
        [PcmFrame(0, CHUNK), PcmFrame(1, CHUNK), PcmFrame(2, CHUNK), _ended("accepted", pcm3, sha256="0" * 64)],
    )
    asyncio.run(live_scribe.LiveScribe(
        scribe.ScribeSTT("k", connect=s_mismatch.connect, credential_ref="cred-1"),
        noop_remember, account_id="acct-1", route=route,
    ).run(stream_mismatch))
    assert len(reports) == 1
    assert reports[0].disposition == "discarded"
    assert _close(reports[0].audio_seconds, 0.3)

    # 3. remember() raises InferenceUnavailable after finish() -> discarded
    reports.clear()
    s_unavail = _FakeScribeSocket()
    stream_unavail: TurnAudioStream = _FakeStream(
        "turn-u",
        [PcmFrame(0, CHUNK), PcmFrame(1, CHUNK), PcmFrame(2, CHUNK), _ended("accepted", pcm3)],
    )

    async def fail_remember(*_args: object, **_kwargs: object) -> None:
        raise client_module.InferenceUnavailable("offline")

    asyncio.run(live_scribe.LiveScribe(
        scribe.ScribeSTT("k", connect=s_unavail.connect, credential_ref="cred-1"),
        fail_remember, account_id="acct-1", route=route,
    ).run(stream_unavail))
    assert len(reports) == 1
    assert reports[0].disposition == "discarded"
    assert _close(reports[0].audio_seconds, 0.3)

    # 4. Terminal provider error mid-stream (no retry) -> unknown_billability
    reports.clear()
    s_err = _FakeScribeSocket(fail_on_send=3, send_error=RuntimeError("ws drop"))
    stream_err: TurnAudioStream = _FakeStream(
        "turn-e",
        [PcmFrame(0, CHUNK), PcmFrame(1, CHUNK), PcmFrame(2, CHUNK), _ended("accepted", pcm3)],
    )
    asyncio.run(live_scribe.LiveScribe(
        scribe.ScribeSTT("k", connect=s_err.connect, credential_ref="cred-1"),
        noop_remember, account_id="acct-1", route=route,
    ).run(stream_err))
    assert len(reports) == 1
    assert reports[0].disposition == "unknown_billability"
    assert _close(reports[0].audio_seconds, 0.3)

    # 5. Pooled credential failover -> attempt 1 retried, attempt 2 delivered
    reports.clear()
    r1 = _route("cred-1", route_id="rt-pool", stamp="rt-pool@p:1:g:1", pool=True)
    r2 = _route("cred-2", route_id="rt-pool", stamp="rt-pool@p:1:g:2", pool=True)
    s_p1 = _FakeScribeSocket(server_error_after_send=(2, "rate_limited"))
    s_p2 = _FakeScribeSocket()

    def alt_live(_acct: str, _r: STTRoute, _slot: str) -> STTRoute | None:
        return r2

    def for_route_live(r: STTRoute | None, _d: scribe.ScribeSTT | None = None) -> scribe.ScribeSTT:
        return scribe.ScribeSTT("k2", connect=s_p2.connect, credential_ref=r.credential_ref if r else None)

    monkeypatch.setattr("therapy.inference_routing.alternate_stt_route", alt_live)
    monkeypatch.setattr(scribe, "for_route", for_route_live)
    stream_pool: TurnAudioStream = _FakeStream(
        "turn-p",
        [PcmFrame(0, CHUNK), PcmFrame(1, CHUNK), PcmFrame(2, CHUNK), _ended("accepted", pcm3)],
    )
    asyncio.run(live_scribe.LiveScribe(
        scribe.ScribeSTT("k1", connect=s_p1.connect, credential_ref="cred-1"),
        noop_remember, account_id="acct-1", route=r1,
    ).run(stream_pool))
    assert len(reports) == 2
    assert reports[0].credential_ref == "cred-1"
    assert reports[0].disposition == "retried"
    assert _close(reports[0].audio_seconds, 0.2)
    assert reports[1].credential_ref == "cred-2"
    assert reports[1].disposition == "delivered"
    assert _close(reports[1].audio_seconds, 0.3)
    assert reports[0].attempt_id != reports[1].attempt_id


def test_live_scribe_post_finish_revoke_held_tail_and_task_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports: list[STTUsageReport] = []
    route = _route("cred-live", route_id="rt-live", stamp="rt-live@p:1:g:1")
    revoked = False

    def reply(_audio: bytes, _query: dict[str, str]) -> tuple[str, str]:
        nonlocal revoked
        revoked = True
        return "revoked live", "eng"

    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(
            is_route_current=lambda _acct, _slot, _stamp: not revoked,
            record_stt_usage=reports.append,
        ),),
    )

    async def noop_remember(*_args: object, **_kwargs: object) -> None:
        return None

    # 1. Route revoked right after session.finish() -> discarded (never remembered)
    pcm3 = CHUNK * 3
    s_rev = _FakeScribeSocket(reply=reply)
    asyncio.run(live_scribe.LiveScribe(
        scribe.ScribeSTT("k", connect=s_rev.connect, credential_ref="cred-live"),
        noop_remember, account_id="acct-1", route=route,
    ).run(_FakeStream("turn-rev", [PcmFrame(0, CHUNK), PcmFrame(1, CHUNK), PcmFrame(2, CHUNK), _ended("accepted", pcm3)])))
    assert len(reports) == 1
    assert reports[0].disposition == "discarded"
    assert _close(reports[0].audio_seconds, 0.3)

    # 2. 20 s live turn cancelled while trailing 2 s sits in session._held -> only 18.0 s sent is metered
    reports.clear()
    revoked = False
    s_held = _FakeScribeSocket()
    frames_20s: list[StreamEvent] = [PcmFrame(i, CHUNK) for i in range(200)]
    frames_20s.append(SpanMark("cancelled", 200 * RATE // 10, 200 * RATE // 10))
    asyncio.run(live_scribe.LiveScribe(
        scribe.ScribeSTT("k", connect=s_held.connect, credential_ref="cred-live"),
        noop_remember, account_id="acct-1", route=route,
    ).run(_FakeStream("turn-20s", frames_20s)))
    assert len(reports) == 1
    assert reports[0].disposition == "cancelled"
    assert _close(reports[0].audio_seconds, 18.0)

    # 3. LiveScribe task cancelled mid-send -> schedules cancelled usage report
    reports.clear()
    send_started = asyncio.Event()
    s_block = _FakeScribeSocket(block_on_send=3, send_started=send_started)

    async def cancel_scenario() -> None:
        task = asyncio.create_task(live_scribe.LiveScribe(
            scribe.ScribeSTT("k", connect=s_block.connect, credential_ref="cred-live"),
            noop_remember, account_id="acct-1", route=route,
        ).run(_FakeStream("turn-task-cancel", [PcmFrame(0, CHUNK), PcmFrame(1, CHUNK), PcmFrame(2, CHUNK), _ended("accepted", pcm3)])))
        await asyncio.wait_for(send_started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await scribe.drain_usage_reports(timeout=2.0)

    asyncio.run(cancel_scenario())
    assert len(reports) == 1
    assert reports[0].disposition == "cancelled"
    assert _close(reports[0].audio_seconds, 0.3)


def test_batch_scribe_excludes_skipped_silent_window_from_metered_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports: list[STTUsageReport] = []
    route = _route("cred-win")
    sock = _FakeScribeSocket()
    stt = scribe.ScribeSTT("k", connect=sock.connect, credential_ref="cred-win")
    monkeypatch.setattr(scribe, "for_route", _const_stt(stt))
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(resolve_stt=lambda _acct: route, record_stt_usage=reports.append),),
    )
    pcm = CHUNK * 185 + QUIET * 85
    expected_sent_bytes = sum(len(w) for w in scribe._windows(pcm) if not scribe.silent(w))
    assert expected_sent_bytes < len(pcm)

    async def scenario() -> None:
        own_session("sess-win", account_id="acct-1")
        heard = await pipeline._heard_by_scribe(pcm, None, 0.6, turn_id="turn-win", recall=False)
        assert heard is not None

    asyncio.run(scenario())
    assert len(reports) == 1
    assert _close(reports[0].audio_seconds, expected_sent_bytes / (RATE * 2))
    assert reports[0].audio_seconds < len(pcm) / (RATE * 2)


def test_forced_language_and_whole_turn_redecodes_correlate_billing_without_reuse_turn_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports: list[STTUsageReport] = []
    route = _route("cred-redecode", route_id="rt-redecode", stamp="rt-redecode@p:1:g:1")
    sock = _FakeScribeSocket(reply=lambda _pcm, q: ("E quando tô cansado.", q.get("language_code") or "por"))
    stt_client = scribe.ScribeSTT("k", connect=sock.connect, credential_ref="cred-redecode")
    recall_calls: list[str] = []
    local_transcribe_turn_ids: list[str | None] = []

    class _FakeInference:
        async def recall_transcript(
            self, _audio: bytes, *, turn_id: str, wait_s: float, route_stamp: str | None = None,
        ) -> Any:
            _ = wait_s, route_stamp
            recall_calls.append(turn_id)
            return None

        async def transcribe(
            self, _audio: bytes, *, no_speech: float, priority: str, language: str | None = None,
            ended_ms_ago: float | None = None, turn_id: str | None = None, route_stamp: str | None = None,
        ) -> DecodedUtterance:
            _ = no_speech, priority, ended_ms_ago, route_stamp
            local_transcribe_turn_ids.append(turn_id)
            return DecodedUtterance(
                text="E quando tô cansado.",
                language=language or "pt",
                language_probability=1.0,
                segments=1,
                implausible=0,
                rejected=False,
                no_speech_threshold=0.6,
                quality="high",
                recognizer="faster-whisper",
            )

    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    monkeypatch.setattr(client_module, "inference_client", lambda: _FakeInference())
    monkeypatch.setattr(scribe, "for_route", _const_stt(stt_client))
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(resolve_stt=lambda _acct: route, record_stt_usage=reports.append),),
    )

    service = pipeline.MultilingualWhisperSTTService(initial_language="pt", language_established=True)
    pcm = CHUNK * 5

    async def scenario() -> None:
        own_session("sess-redecode", account_id="acct-1")
        redecoded = await service._redecode_anchored(
            pcm, len(pcm) // 2, 0.6,
            remote=True, claim="claim-1", turn_id="turn-42", peak=1024,
            reason="low_confidence", listening_pass="recogniser:language_redecode",
        )
        assert redecoded is not None
        assert redecoded.text == "E quando tô cansado."
        assert recall_calls == []
        assert sock.queries[-1].get("language_code") == "pt"

        drained = pipeline.DrainedTurn(
            text="",
            language=Language.PT,
            audio=pcm,
            client_turn_id="turn-99",
            claim_token="claim-2",
            had_rejection=True,
        )
        recovered = await service.redecode_whole_turn(drained)
        assert isinstance(recovered, DecodedUtterance)
        assert recall_calls == []

        monkeypatch.setattr(scribe, "for_route", _const_stt(None))
        local_redecode = await service._redecode_anchored(
            pcm, len(pcm) // 2, 0.6,
            remote=True, claim="claim-3", turn_id="turn-local-redecode", peak=1024,
            reason="low_confidence", listening_pass="recogniser:language_redecode",
        )
        assert local_redecode is not None
        assert local_transcribe_turn_ids == [None]

    asyncio.run(scenario())
    assert len(reports) == 2
    assert reports[0].turn_id == "turn-42"
    assert reports[0].redecode is True
    assert reports[0].slot == "batch_stt"
    assert reports[0].disposition == "delivered"
    assert reports[0].credential_ref == "cred-redecode"
    assert reports[0].route_id == "rt-redecode"
    assert _close(reports[0].audio_seconds, 0.5)

    assert reports[1].turn_id == "turn-99"
    assert reports[1].redecode is True
    assert reports[1].slot == "batch_stt"
    assert reports[1].disposition == "delivered"
    assert _close(reports[1].audio_seconds, 0.5)
    assert reports[0].attempt_id != reports[1].attempt_id


def test_live_scribe_registration_correlates_attempt_id_across_expect_remember_and_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports: list[STTUsageReport] = []
    expected_ids: list[str | None] = []
    remembered_ids: list[str | None] = []
    route = _route("cred-corr", route_id="rt-corr", stamp="rt-corr@p:1:g:1")
    sock = _FakeScribeSocket()
    stt = scribe.ScribeSTT("k", connect=sock.connect, credential_ref="cred-corr")
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(record_stt_usage=reports.append),),
    )

    class _FakeClient:
        async def expect_transcript(
            self, _turn_id: str, *, attempt_id: str, route_stamp: str | None = None,
        ) -> bool:
            _ = route_stamp
            expected_ids.append(attempt_id)
            return True

        async def abandon_transcript(self, _turn_id: str, *, attempt_id: str) -> None:
            _ = attempt_id

    async def remember(
        _sha256: str, _samples: int, _first_loud: int, _text: str,
        _language: str | None, _quality: Any, _language_probability: float | None = None,
        *, attempt_id: str | None = None,
    ) -> None:
        remembered_ids.append(attempt_id)

    pcm = CHUNK * 3
    stream = stream_ingest.LiveTurnStream("sess-corr", "turn-corr", account_id="acct-1")

    async def scenario() -> None:
        task = asyncio.create_task(
            live_scribe.LiveScribe(
                stt,
                remember,
                account_id="acct-1",
                route=route,
                client=cast(client_module.InferenceClient, _FakeClient()),
            ).run(stream)
        )
        stream.publish(PcmFrame(0, CHUNK))
        stream.publish(PcmFrame(len(CHUNK) // 2, CHUNK))
        await asyncio.sleep(0.05)
        stream.publish(PcmFrame(len(CHUNK), CHUNK))
        stream.publish(_ended("accepted", pcm))
        await task

    asyncio.run(scenario())
    assert len(reports) == 1
    assert len(expected_ids) == 1
    assert len(remembered_ids) == 1
    assert reports[0].attempt_id == expected_ids[0] == remembered_ids[0]
    assert reports[0].disposition == "delivered"
    assert reports[0].session_id == "sess-corr"
    assert reports[0].turn_id == "turn-corr"
