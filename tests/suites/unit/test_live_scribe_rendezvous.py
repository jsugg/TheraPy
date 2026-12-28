"""The worker's live transcript through the inference socket and durable ingest."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import tempfile
import threading
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import pytest

from tests.suites.unit.test_voice_stream_meta import (
    _Peer,  # pyright: ignore[reportPrivateUsage]
)
from therapy.extensions import InferenceRouteUnavailable, STTRoute
from therapy.inference import client as ipc
from therapy.inference import service as inference
from therapy.memory import MemoryStore
from therapy.speech import scribe
from therapy.voice import live_scribe, stream_ingest
from therapy.voice.fence import DEFAULT_ACCOUNT_ID, own_session
from therapy.voice.stream_wire import PcmFrame, SpanMark, TurnEnded

TURN = "released"
ATTEMPT = "live-1"
RATE = 16_000
QUIET = b"\x00\x00" * (RATE // 10)
VOICED = b"\x00\x04" * (RATE // 10)
PCM = QUIET + VOICED * 3
DIGEST = hashlib.sha256(PCM).hexdigest()
TRANSCRIPT = ("live words", "en", "unknown", None)


@asynccontextmanager
async def _inference() -> AsyncGenerator[tuple[ipc.InferenceClient, ipc.InferenceClient]]:
    with tempfile.TemporaryDirectory(prefix="scribe-ipc-") as directory:
        path = Path(directory) / "inference.sock"
        service = inference.InferenceService(path)
        server = await asyncio.start_unix_server(
            service._connection, path,  # pyright: ignore[reportPrivateUsage]
        )
        publisher = ipc.InferenceClient(path, deadline_s=3.0)
        worker = ipc.InferenceClient(path, deadline_s=3.0)
        async with server:
            try:
                yield publisher, worker
            finally:
                await worker.close()
                await publisher.close()


async def _remember(publisher: ipc.InferenceClient, *, attempt_id: str | None = ATTEMPT) -> None:
    await publisher.remember_transcript(
        TURN, sha256=DIGEST, samples=len(PCM) // 2, first_loud=len(QUIET) // 2,
        text=TRANSCRIPT[0], language=TRANSCRIPT[1], attempt_id=attempt_id,
    )


async def _waiting(worker: ipc.InferenceClient, turn: str = TURN) -> asyncio.Task[object]:
    async def recall() -> object:
        return await worker.recall_transcript(PCM, turn_id=turn, wait_s=2.0)

    waiter = asyncio.create_task(recall())
    try:
        await asyncio.sleep(0)
        await worker.hello(deadline_s=0.1)
        assert not waiter.done()
        return waiter
    except BaseException:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        raise


def test_worker_subscribes_before_live_transcript_is_remembered() -> None:
    async def scenario() -> None:
        async with _inference() as (publisher, worker):
            assert await publisher.expect_transcript(TURN, attempt_id=ATTEMPT)
            waiter = asyncio.create_task(worker.recall_transcript(PCM, turn_id=TURN, wait_s=2.0))
            await asyncio.sleep(0.15)
            assert not waiter.done()
            await _remember(publisher)
            assert await asyncio.wait_for(waiter, 0.1) == TRANSCRIPT

    asyncio.run(scenario())


def test_silence_or_unrouted_turn_does_not_wait() -> None:
    async def scenario() -> None:
        async with _inference() as (_, worker):
            await worker.hello()
            assert await asyncio.wait_for(worker.recall_transcript(PCM, turn_id=TURN, wait_s=2.0), 0.05) is None

    asyncio.run(scenario())


def test_stale_attempt_cannot_abandon_or_publish_into_new_attempt() -> None:
    async def scenario() -> None:
        async with _inference() as (publisher, worker):
            assert await publisher.expect_transcript(TURN, attempt_id=ATTEMPT)
            assert await publisher.expect_transcript(TURN, attempt_id="live-2")
            waiter = await _waiting(worker)
            await publisher.abandon_transcript(TURN, attempt_id=ATTEMPT)
            await _remember(publisher)
            await publisher.hello()
            assert await worker.recall_transcript(PCM, turn_id=TURN) is None
            assert not waiter.done()
            await _remember(publisher, attempt_id="live-2")
            assert await asyncio.wait_for(waiter, 0.1) == TRANSCRIPT

    asyncio.run(scenario())


def test_detached_recall_allows_other_requests_on_both_connections() -> None:
    async def scenario() -> None:
        async with _inference() as (publisher, worker):
            assert await publisher.expect_transcript(TURN, attempt_id=ATTEMPT)
            waiter = await _waiting(worker)
            assert await asyncio.wait_for(worker.recall_transcript(PCM, turn_id="other"), 0.1) is None
            await publisher.hello(deadline_s=0.1)
            await worker.remember_transcript(
                "other", sha256=DIGEST, samples=len(PCM) // 2, first_loud=len(QUIET) // 2,
                text=TRANSCRIPT[0], language=TRANSCRIPT[1],
            )
            assert await asyncio.wait_for(worker.recall_transcript(PCM, turn_id="other"), 0.1) == TRANSCRIPT
            await _remember(publisher)
            assert await asyncio.wait_for(waiter, 0.1) == TRANSCRIPT

    asyncio.run(scenario())


@pytest.mark.parametrize("deadline", [False, True], ids=["cancel", "timeout"])
def test_client_cancels_server_recall_task(monkeypatch: pytest.MonkeyPatch, deadline: bool) -> None:
    async def scenario() -> None:
        released = asyncio.Event()
        cancel = inference.InferenceService._cancel  # pyright: ignore[reportPrivateUsage]

        async def observe_cancel(
            service: inference.InferenceService, request_id: str,
            connection: inference._Connection,  # pyright: ignore[reportPrivateUsage]
        ) -> None:
            task = connection.recall_tasks.get(request_id)
            await cancel(service, request_id, connection)
            if task is not None:
                with pytest.raises(asyncio.CancelledError):
                    await task
                released.set()

        monkeypatch.setattr(inference.InferenceService, "_cancel", observe_cancel)
        async with _inference() as (publisher, worker):
            assert await publisher.expect_transcript(TURN, attempt_id=ATTEMPT)
            if deadline:
                worker._deadline_s = 0.05  # pyright: ignore[reportPrivateUsage]
                with pytest.raises(ipc.InferenceUnavailable, match="deadline"):
                    await worker.recall_transcript(PCM, turn_id=TURN, wait_s=2.0)
            else:
                waiter = await _waiting(worker)
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
            await asyncio.wait_for(released.wait(), 0.1)

    asyncio.run(scenario())


@pytest.mark.parametrize("release", ["abandon", "disconnect", "evict", "expire"])
def test_pending_waiter_wakes_when_its_attempt_is_released(monkeypatch: pytest.MonkeyPatch, release: str) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(inference, "_MAX_PENDING_TRANSCRIPTS", 1)
        if release == "expire":
            monkeypatch.setattr(inference, "_PENDING_TTL_S", 0.07)
        async with _inference() as (publisher, worker):
            assert await publisher.expect_transcript(TURN, attempt_id=ATTEMPT)
            waiter = await _waiting(worker)
            if release == "abandon":
                await publisher.abandon_transcript(TURN, attempt_id=ATTEMPT)
            elif release == "disconnect":
                await publisher.close()
            elif release == "evict":
                assert await publisher.expect_transcript("other", attempt_id=ATTEMPT)
            assert await asyncio.wait_for(waiter, 0.1) is None

    asyncio.run(scenario())


@pytest.mark.parametrize("matching", [True, False], ids=["same-audio", "different-audio"])
def test_fallback_clears_waiters_and_fences_late_publishers(matching: bool) -> None:
    async def scenario() -> None:
        session = uuid4().hex
        own_session(session)
        async with _inference() as (publisher, worker):
            await _remember(publisher, attempt_id=None)
            assert await publisher.expect_transcript("waiting", attempt_id=ATTEMPT)
            waiter = await _waiting(worker, "waiting")
            for turn in ("waiting", TURN):
                await worker.clear_pending_transcript(
                    turn, account_id=DEFAULT_ACCOUNT_ID, session_id=session, sha256=DIGEST if matching else "0" * 64,
                )
            assert await asyncio.wait_for(waiter, 0.1) is None
            assert not await publisher.expect_transcript("waiting", attempt_id="late")
            await _remember(publisher)
            assert await worker.recall_transcript(PCM, turn_id=TURN, wait_s=2.0) == (TRANSCRIPT if matching else None)

    asyncio.run(scenario())


class _ScribeSocket:
    def __init__(
        self,
        close_gate: asyncio.Event | None = None,
        *,
        connect_entered: asyncio.Event | None = None,
        connect_gate: asyncio.Event | None = None,
        on_send: object = None,
    ) -> None:
        self.opened = 0
        self.chunks: list[bytes] = []
        self.replies: asyncio.Queue[str] = asyncio.Queue()
        self.close_gate = close_gate
        self.connect_entered = connect_entered
        self.connect_gate = connect_gate
        self.on_send = on_send

    @asynccontextmanager
    async def connect(self, _url: str, _headers: Mapping[str, str]) -> AsyncGenerator[_ScribeSocket]:
        self.opened += 1
        if self.connect_entered is not None:
            self.connect_entered.set()
        if self.connect_gate is not None:
            await self.connect_gate.wait()
        self.replies.put_nowait('{"message_type":"session_started"}')
        try:
            yield self
        finally:
            if self.close_gate is not None:
                await self.close_gate.wait()

    async def recv(self) -> str:
        return await self.replies.get()

    async def close(self) -> None:
        pass

    async def send(self, raw: str | bytes) -> None:
        message = json.loads(raw)
        chunk = base64.b64decode(message["audio_base_64"])
        if callable(self.on_send):
            outcome = self.on_send(len(self.chunks), chunk, bool(message["commit"]))
            if asyncio.iscoroutine(outcome):
                await outcome
        self.chunks.append(chunk)
        if message["commit"]:
            self.replies.put_nowait('{"message_type":"committed_transcript","text":"live words"}')
            self.replies.put_nowait(
                '{"message_type":"committed_transcript_with_timestamps","text":"live words","language_code":"eng"}'
            )


def _feed(stream: stream_ingest.LiveTurnStream, pcm: bytes) -> None:
    for offset in range(0, len(pcm), len(VOICED)):
        stream.publish(PcmFrame(offset // 2, pcm[offset : offset + len(VOICED)]))


def _end(stream: stream_ingest.LiveTurnStream, audio: bytes) -> None:
    stream.publish(TurnEnded("accepted", None, 0, len(audio) // 2, len(audio) // 2, hashlib.sha256(audio).hexdigest()))


@pytest.mark.parametrize("audio", [QUIET + VOICED + QUIET, PCM], ids=["pop", "speech"])
def test_onset_requires_sustained_speech_and_replays_all_audio(audio: bytes) -> None:
    async def scenario() -> None:
        socket = _ScribeSocket()
        remembered: list[tuple[object, ...]] = []

        async def remember(*args: object) -> None:
            remembered.append(args)

        stream = stream_ingest.LiveTurnStream("session", TURN)
        _feed(stream, audio)
        _end(stream, audio)
        await live_scribe.LiveScribe(scribe.ScribeSTT("fixture", connect=socket.connect), remember).run(stream)
        if audio == PCM:
            assert socket.opened == 1
            assert b"".join(socket.chunks) == PCM
            assert remembered[0][:4] == (DIGEST, len(PCM) // 2, len(QUIET) // 2, TRANSCRIPT[0])
        else:
            assert socket.opened == 0
            assert not remembered

    asyncio.run(scenario())


@pytest.mark.parametrize("stop_at", [1, 181], ids=["startup-replay", "buffered-window"])
def test_each_scribe_wire_send_checks_revocation(monkeypatch: pytest.MonkeyPatch, stop_at: int) -> None:
    async def scenario() -> None:
        def check_route(*_args: object) -> None:
            if len(socket.chunks) >= stop_at:
                raise InferenceRouteUnavailable("not_admitted")

        async def unexpected(*_args: object) -> None:
            pytest.fail("a revoked route remembered a transcript")

        socket = _ScribeSocket()
        monkeypatch.setattr(scribe, "check_route_current", check_route)
        stream = stream_ingest.LiveTurnStream("session", TURN)
        pcm = VOICED * 250
        _feed(stream, pcm)
        _end(stream, pcm)
        await live_scribe.LiveScribe(
            scribe.ScribeSTT("fixture", connect=socket.connect), unexpected, account_id="owner",
        ).run(stream)
        assert len(socket.chunks) == stop_at

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["cancelled", "trimmed", "discontinuity", "task-cancel"])
def test_live_scribe_abandons_a_registered_attempt(failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        async with _inference() as (publisher, worker):
            registered = asyncio.Event()
            expect = publisher.expect_transcript

            async def observed_expect(turn_id: str, *, attempt_id: str, route_stamp: str | None = None) -> bool:
                accepted = await expect(turn_id, attempt_id=attempt_id, route_stamp=route_stamp)
                if accepted:
                    registered.set()
                return accepted

            monkeypatch.setattr(publisher, "expect_transcript", observed_expect)
            monkeypatch.setattr(ipc, "inference_client", lambda: publisher)
            session = uuid4().hex
            own_session(session)
            stream = stream_ingest.LiveTurnStream(session, TURN)
            close_gate = asyncio.Event()
            socket = _ScribeSocket(close_gate)
            watcher = asyncio.create_task(live_scribe._watch(  # pyright: ignore[reportPrivateUsage]
                stream, scribe.ScribeSTT("fixture", connect=socket.connect),
            ))
            try:
                _feed(stream, PCM)
                await asyncio.wait_for(registered.wait(), 0.4)
                waiter = await _waiting(worker)
                if failure == "task-cancel":
                    watcher.cancel()
                elif failure == "discontinuity":
                    stream.invalidate_continuity()
                elif failure in {"cancelled", "trimmed"}:
                    stream.publish(SpanMark("cancelled" if failure == "cancelled" else "trimmed", 0, 1_600))
                assert await asyncio.wait_for(waiter, 0.1) is None
                close_gate.set()
                await asyncio.gather(watcher, return_exceptions=True)
                assert b"" not in socket.chunks
            finally:
                close_gate.set()
                if not watcher.done():
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("gap_samples", [0, RATE // 100], ids=["whole", "android-10ms-gap"])
def test_sqlite_acceptance_waits_for_registration_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gap_samples: int,
) -> None:
    async def scenario() -> None:
        async with _inference() as (publisher, worker):
            monkeypatch.setattr(ipc, "inference_client", lambda: publisher)
            registration_sent = asyncio.Event()
            allow_registration = asyncio.Event()
            expect = publisher.expect_transcript

            async def delayed_expect(turn_id: str, *, attempt_id: str, route_stamp: str | None = None) -> bool:
                registration_sent.set()
                await allow_registration.wait()
                return await expect(turn_id, attempt_id=attempt_id, route_stamp=route_stamp)

            monkeypatch.setattr(publisher, "expect_transcript", delayed_expect)
            store = MemoryStore(tmp_path)
            hub = stream_ingest.IngestHub(stream_ingest.StoreAcceptor(lambda: store, lambda _: None))
            monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", "fixture")
            socket = _ScribeSocket()
            detach = live_scribe.attach(hub, scribe.ScribeSTT("fixture", connect=socket.connect))
            assert detach is not None
            peer = _Peer()
            session = uuid4().hex
            own_session(session)
            serving = asyncio.create_task(hub.serve(peer, admits=lambda: True))
            try:
                peer.say({"type": "hello", "version": 1, "capabilities": ["voice_stream_v2"]})
                await peer.next("hello")
                await peer.begin(TURN, session)
                for offset in range(0, len(PCM), len(VOICED)):
                    first = offset // 2
                    if gap_samples and offset == len(QUIET):
                        peer.say({
                            "type": "turn_mark", "turn_id": TURN, "kind": "gap",
                            "first_sample": first, "end_sample": first + gap_samples,
                        })
                    if offset >= len(QUIET):
                        first += gap_samples
                    peer.frame(0, first, PCM[offset : offset + len(VOICED)])
                await asyncio.wait_for(registration_sent.wait(), 0.4)
                peer.say({
                    "type": "turn_end", "turn_id": TURN, "first_sample": 0,
                    "end_sample": len(PCM) // 2 + gap_samples, "sha256": DIGEST,
                })
                await asyncio.sleep(0.1)
                assert store.voice_intake(TURN) is None
                allow_registration.set()
                assert (await peer.next("audio_turn_ack", TURN))["status"] == "accepted"
                assert await worker.recall_transcript(PCM, turn_id=TURN, wait_s=1.8) == TRANSCRIPT
                intake = store.voice_intake(TURN)
                assert intake is not None
                assert intake.pcm == b"".join(socket.chunks) == PCM
            finally:
                allow_registration.set()
                peer.incoming.put_nowait(None)
                await serving
                await detach.close(timeout=1.0)

    asyncio.run(scenario())


def test_post_waits_for_fallback_fence_before_sqlite_acceptance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import Request

    from therapy.server import app as server

    async def scenario() -> None:
        async with _inference() as (publisher, worker):
            session = uuid4().hex
            own_session(session)
            assert await publisher.expect_transcript(TURN, attempt_id=ATTEMPT)
            waiter = await _waiting(worker)
            store = MemoryStore(tmp_path)
            hub = stream_ingest.IngestHub(stream_ingest.StoreAcceptor(lambda: store, lambda _: None))
            monkeypatch.setattr(server, "_store", lambda: store)
            monkeypatch.setattr(server, "_voice_gateway", None)
            monkeypatch.setattr(server, "voice_stream_hub", hub)
            monkeypatch.setattr(ipc, "inference_client", lambda: publisher)

            async def receive() -> dict[str, object]:
                return {"type": "http.request", "body": PCM, "more_body": False}

            request = Request({"type": "http", "headers": []}, receive)
            original_accept = store.accept_voice_intake
            original_clear = publisher.clear_pending_transcript
            cleared = asyncio.Event()

            async def clear(
                turn_id: str, *, account_id: str, session_id: str, sha256: str | None = None,
            ) -> None:
                await original_clear(turn_id, account_id=account_id, session_id=session_id, sha256=sha256)
                cleared.set()

            def accept(*args: object, **kwargs: object) -> object:
                assert cleared.is_set(), "the worker could claim the POST while the WS attempt was pending"
                return original_accept(*args, **kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(publisher, "clear_pending_transcript", clear)
            monkeypatch.setattr(store, "accept_voice_intake", accept)
            try:
                assert (await server.deliver_voice_turn(session, TURN, request))["status"] == "accepted"
                assert await asyncio.wait_for(waiter, 0.1) is None
                assert not await publisher.expect_transcript(TURN, attempt_id="late")
            finally:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)

    asyncio.run(scenario())


def test_repeated_expect_keeps_existing_waiters_until_the_refreshed_attempt_finishes() -> None:
    async def scenario() -> None:
        async with _inference() as (publisher, worker):
            assert await publisher.expect_transcript(TURN, attempt_id=ATTEMPT)
            waiter = await _waiting(worker)
            assert await publisher.expect_transcript(TURN, attempt_id=ATTEMPT)
            await worker.hello(deadline_s=0.1)
            assert not waiter.done()
            await _remember(publisher)
            assert await asyncio.wait_for(waiter, 0.1) == TRANSCRIPT

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case",
    ["cancelled-during-connect", "discontinuity-during-connect", "cancelled-during-replay"],
)
def test_cancelled_or_discontinuous_turn_blocks_startup_replay(case: str) -> None:
    async def scenario() -> None:
        connect_entered = asyncio.Event()
        connect_gate = asyncio.Event()
        first_chunk_sent = asyncio.Event()
        allow_next_chunk = asyncio.Event()
        remembered: list[tuple[object, ...]] = []

        async def remember(*args: object) -> None:
            remembered.append(args)

        async def on_send(index: int, _chunk: bytes, _commit: bool) -> None:
            if case == "cancelled-during-replay" and index == 0:
                first_chunk_sent.set()
                await allow_next_chunk.wait()

        socket = _ScribeSocket(
            connect_entered=connect_entered,
            connect_gate=connect_gate if "connect" in case else None,
            on_send=on_send if case == "cancelled-during-replay" else None,
        )
        stream = stream_ingest.LiveTurnStream("session", TURN)
        _feed(stream, PCM)
        runner = asyncio.create_task(
            live_scribe.LiveScribe(scribe.ScribeSTT("fixture", connect=socket.connect), remember).run(stream)
        )
        try:
            if "connect" in case:
                await asyncio.wait_for(connect_entered.wait(), 0.4)
                if case == "cancelled-during-connect":
                    stream.erase(SpanMark("cancelled", 0, len(PCM) // 2))
                else:
                    stream.invalidate_continuity()
                connect_gate.set()
                await asyncio.wait_for(runner, 0.4)
                assert socket.chunks == []
            else:
                await asyncio.wait_for(first_chunk_sent.wait(), 0.4)
                stream.erase(SpanMark("cancelled", len(QUIET) // 2, len(PCM) // 2))
                allow_next_chunk.set()
                await asyncio.wait_for(runner, 0.4)
                assert len(socket.chunks) == 1
            assert not remembered
        finally:
            connect_gate.set()
            allow_next_chunk.set()
            if not runner.done():
                runner.cancel()
                await asyncio.gather(runner, return_exceptions=True)

    asyncio.run(scenario())


def test_disconnected_recall_blocked_in_route_check_does_not_consume_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        with tempfile.TemporaryDirectory(prefix="scribe-ipc-") as directory:
            path = Path(directory) / "inference.sock"
            service = inference.InferenceService(path)
            server = await asyncio.start_unix_server(
                service._connection, path,  # pyright: ignore[reportPrivateUsage]
            )
            publisher = ipc.InferenceClient(path, deadline_s=3.0)
            worker1 = ipc.InferenceClient(path, deadline_s=3.0)
            worker2 = ipc.InferenceClient(path, deadline_s=3.0)
            entered = threading.Event()
            release = threading.Event()
            block_next = False

            def check_route(_account: str, _stamp: str | None) -> bool:
                nonlocal block_next
                if block_next:
                    block_next = False
                    entered.set()
                    release.wait(timeout=2.0)
                return True

            monkeypatch.setattr(inference, "_transcript_route_current", check_route)
            async with server:
                try:
                    await publisher.remember_transcript(
                        TURN, sha256=DIGEST, samples=len(PCM) // 2, first_loud=len(QUIET) // 2,
                        text=TRANSCRIPT[0], language=TRANSCRIPT[1], route_stamp="stamp-1",
                    )
                    await publisher.hello()
                    block_next = True
                    recall1 = asyncio.create_task(
                        worker1.recall_transcript(PCM, turn_id=TURN, route_stamp="stamp-1")
                    )
                    for _ in range(100):
                        if entered.is_set():
                            break
                        await asyncio.sleep(0.01)
                    assert entered.is_set()
                    await worker1.close()
                    await asyncio.gather(recall1, return_exceptions=True)
                    await asyncio.sleep(0.02)
                    release.set()
                    await asyncio.sleep(0.05)
                    recalled = await asyncio.wait_for(
                        worker2.recall_transcript(PCM, turn_id=TURN, route_stamp="stamp-1"), 0.5,
                    )
                    assert recalled == TRANSCRIPT
                finally:
                    release.set()
                    await worker2.close()
                    await worker1.close()
                    await publisher.close()

    asyncio.run(scenario())


def test_credential_retry_after_first_ack_with_paused_sqlite_delivers_live_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async with _inference() as (publisher, worker):
            monkeypatch.setattr(ipc, "inference_client", lambda: publisher)
            monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", "fixture")
            first_route = STTRoute(
                provider="elevenlabs", api_key="key-1", model=scribe.SCRIBE_MODEL,
                route_id="pool-route", route_stamp="stamp-pool",
                credential_ref="cred-1", credential_pool=True,
            )
            second_route = STTRoute(
                provider="elevenlabs", api_key="key-2", model=scribe.SCRIBE_MODEL,
                route_id="pool-route", route_stamp="stamp-pool",
                credential_ref="cred-2", credential_pool=True,
            )
            first_acked = asyncio.Event()
            retry_connect_entered = asyncio.Event()
            allow_retry_connect = asyncio.Event()
            allow_first_failure = asyncio.Event()
            accept_entered = threading.Event()
            allow_accept = threading.Event()
            original_expect = publisher.expect_transcript

            async def observed_expect(turn_id: str, *, attempt_id: str, route_stamp: str | None = None) -> bool:
                accepted = await original_expect(turn_id, attempt_id=attempt_id, route_stamp=route_stamp)
                if accepted:
                    first_acked.set()
                return accepted

            def same_account(account: str) -> str:
                return account

            def resolved_first(_owner: str) -> STTRoute:
                return first_route

            def allow_route(*_args: object) -> None:
                return None

            def retry_second(
                _account: str | None,
                _slot: str,
                current: STTRoute | None,
                failure: BaseException,
                _tried: set[str],
            ) -> STTRoute | None:
                if current is first_route and isinstance(failure, scribe.ScribeError) and failure.credential_denied:
                    return second_route
                return None

            monkeypatch.setattr(publisher, "expect_transcript", observed_expect)
            monkeypatch.setattr(live_scribe, "voice_account_id", same_account)
            monkeypatch.setattr(live_scribe, "resolve_stt", resolved_first)
            monkeypatch.setattr(scribe, "admit_route", allow_route)
            monkeypatch.setattr(scribe, "check_route_current", allow_route)
            monkeypatch.setattr(scribe, "retry_route", retry_second)

            async def fail_on_fourth_chunk(index: int, _chunk: bytes, _commit: bool) -> None:
                if index == 3:
                    await allow_first_failure.wait()
                    raise scribe.ScribeError("auth_error", 401)

            first_socket = _ScribeSocket(on_send=fail_on_fourth_chunk)
            second_socket = _ScribeSocket(
                connect_entered=retry_connect_entered,
                connect_gate=allow_retry_connect,
            )

            def route_stt(route: STTRoute | None, _default: scribe.ScribeSTT | None = None) -> scribe.ScribeSTT | None:
                if route is first_route:
                    return scribe.ScribeSTT("key-1", connect=first_socket.connect, credential_ref="cred-1")
                if route is second_route:
                    return scribe.ScribeSTT("key-2", connect=second_socket.connect, credential_ref="cred-2")
                return None

            monkeypatch.setattr(scribe, "for_route", route_stt)
            store = MemoryStore(tmp_path)
            original_accept = store.accept_voice_intake

            def paused_accept(*args: object, **kwargs: object) -> object:
                accept_entered.set()
                allow_accept.wait(timeout=3.0)
                return original_accept(*args, **kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(store, "accept_voice_intake", paused_accept)
            hub = stream_ingest.IngestHub(stream_ingest.StoreAcceptor(lambda: store, lambda _: None))
            detach = live_scribe.attach(hub, scribe.ScribeSTT("key-1", connect=first_socket.connect))
            assert detach is not None
            peer = _Peer()
            session = uuid4().hex
            own_session(session)
            serving = asyncio.create_task(hub.serve(peer, admits=lambda: True))
            worker_recall: asyncio.Task[object] | None = None
            try:
                peer.say({"type": "hello", "version": 1, "capabilities": ["voice_stream_v2"]})
                await peer.next("hello")
                await peer.begin(TURN, session)
                for index in range(3):
                    chunk = PCM[index * len(VOICED) : (index + 1) * len(VOICED)]
                    peer.frame(0, index * len(VOICED) // 2, chunk)
                await asyncio.wait_for(first_acked.wait(), 0.5)
                peer.frame(0, 3 * len(VOICED) // 2, PCM[3 * len(VOICED) :])
                peer.say({
                    "type": "turn_end", "turn_id": TURN, "first_sample": 0,
                    "end_sample": len(PCM) // 2, "sha256": DIGEST,
                })
                for _ in range(100):
                    if accept_entered.is_set():
                        break
                    await asyncio.sleep(0.01)
                assert accept_entered.is_set()
                allow_first_failure.set()
                await asyncio.wait_for(retry_connect_entered.wait(), 0.5)
                allow_accept.set()
                assert (await peer.next("audio_turn_ack", TURN))["status"] == "accepted"
                worker_recall = asyncio.create_task(
                    worker.recall_transcript(PCM, turn_id=TURN, route_stamp="stamp-pool", wait_s=1.8)
                )
                await asyncio.sleep(0.05)
                assert not worker_recall.done(), "worker observed a miss before the retry attempt registered"
                allow_retry_connect.set()
                assert await asyncio.wait_for(worker_recall, 1.0) == TRANSCRIPT
                assert b"".join(second_socket.chunks) == PCM
            finally:
                allow_first_failure.set()
                allow_accept.set()
                allow_retry_connect.set()
                if worker_recall is not None and not worker_recall.done():
                    worker_recall.cancel()
                    await asyncio.gather(worker_recall, return_exceptions=True)
                peer.incoming.put_nowait(None)
                await serving
                await detach.close(timeout=1.0)

    asyncio.run(scenario())


def test_fence_fallback_transcript_tolerates_minimal_client_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    def minimal_client() -> object:
        return object()

    monkeypatch.setattr(ipc, "inference_client", minimal_client)
    asyncio.run(ipc.fence_fallback_transcript(TURN, account_id=DEFAULT_ACCOUNT_ID, session_id="s", sha256=DIGEST))
