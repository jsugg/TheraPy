"""Voice stream v2 ingest over a real WebSocket: what is stored is exactly what was sent.

docs/voice-stream-v2.md is the contract. Each test drives the server's
/api/voice/stream route through uvicorn with a real client and checks the stored
row, the provenance record and the live stream a consumer reads.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from tests.utils.type_contracts import HttpTestClient
from tests.utils.voice_stream_client import (
    CAPTURE,
    Client,
    RunningServer,
    frames,
    serve,
    sha256,
    speech,
)
from therapy.memory import MemoryStore
from therapy.memory.store import VoiceIntakeCapacityError
from therapy.server import app as app_module
from therapy.voice import stream_ingest
from therapy.voice.stream_wire import (
    EMPTY_SHA256,
    MAX_OPEN_TURNS_PER_SESSION,
    MAX_OPEN_TURNS_PER_SOCKET,
    CaptureChange,
    Message,
    PcmFrame,
    SpanMark,
    StreamEvent,
    TurnEnded,
)

pytestmark = pytest.mark.integration


@dataclass
class Ingest:
    server: RunningServer
    store: MemoryStore
    hub: stream_ingest.IngestHub
    woken: list[str]
    data_dir: Path


@pytest.fixture
def ingest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Ingest]:
    store = MemoryStore(tmp_path)
    woken: list[str] = []
    hub = stream_ingest.IngestHub(
        stream_ingest.StoreAcceptor(
            lambda: store, woken.append, lambda: app_module._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]
        ),
    )
    monkeypatch.setattr(app_module, "voice_stream_hub", hub)
    monkeypatch.setattr(app_module, "_store", lambda: store)
    monkeypatch.setattr(app_module, "_voice_gateway", None)
    with serve(app_module.app) as server:
        yield Ingest(server, store, hub, woken, tmp_path)


@dataclass
class Consumer:
    """Reads every stream the hub opens, on the server's loop, stamping arrivals."""

    events: dict[str, list[tuple[float, StreamEvent]]] = field(default_factory=lambda: {})
    finals: dict[str, tuple[int, int] | None] = field(default_factory=lambda: {})
    done: threading.Event = field(default_factory=threading.Event)

    def attach(self, hub: stream_ingest.IngestHub, loop: asyncio.AbstractEventLoop) -> None:
        loop.call_soon_threadsafe(hub.subscribe, self._on_stream)

    def _on_stream(self, stream: stream_ingest.LiveTurnStream) -> None:
        asyncio.get_running_loop().create_task(self._read(stream))

    async def _read(self, stream: stream_ingest.LiveTurnStream) -> None:
        log = self.events.setdefault(stream.turn_id, [])
        async for event in stream.events():
            log.append((time.monotonic(), event))
        self.finals[stream.turn_id] = await stream.final_span()
        self.done.set()


def run(coro: object) -> None:
    asyncio.run(coro)  # type: ignore[arg-type]


def _intake_count(store: MemoryStore, session_id: str) -> int:
    return len(store.session_voice_intakes(session_id))


def test_stored_bytes_equal_sent_bytes(ingest: Ingest) -> None:
    session = uuid4().hex
    silence = bytes(2 * 4000)
    pcm = speech(16000) + silence + speech(8800, seed=7)
    consumer = Consumer()
    consumer.attach(ingest.hub, ingest.server.loop)

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        assert (await client.begin("t-bytes", session))["acked_samples"] == 0
        for first, chunk in frames(pcm):
            await client.frame(0, first, chunk)
        await client.send(
            {"type": "turn_mark", "turn_id": "t-bytes", "kind": "reply_playing",
             "first_sample": 100, "end_sample": 9000}
        )
        ack = await client.end("t-bytes", 0, len(pcm) // 2, sha256(pcm))
        assert ack == {
            "type": "audio_turn_ack", "turn_id": "t-bytes", "status": "accepted",
            "session_id": session, "acceptance": "durable_audio",
        }
        await client.ws.close()

    run(scenario())
    intake = ingest.store.voice_intake("t-bytes")
    assert intake is not None
    assert intake.pcm == pcm
    assert intake.sha256 == sha256(pcm)
    assert intake.sample_count == len(pcm) // 2
    assert intake.sample_rate == 16000
    assert ingest.woken == [session]

    record = json.loads(ingest.store.voice_stream_provenance("t-bytes") or "null")
    assert record["captures"] == [{"first_sample": 0, "cause": None, "capture": CAPTURE}]
    assert record["marks"] == [{"kind": "reply_playing", "first_sample": 100, "end_sample": 9000}]
    assert record["samples"] == len(pcm) // 2

    assert consumer.done.wait(5)
    streamed = b"".join(e.pcm for _, e in consumer.events["t-bytes"] if isinstance(e, PcmFrame))
    assert streamed == pcm
    assert consumer.finals["t-bytes"] == (0, len(pcm) // 2)


def test_the_route_offers_meta_and_knows_a_page_without_sign_in_as_local(ingest: Ingest) -> None:
    session = uuid4().hex
    pcm = speech(1600 * 2)

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        assert client.seen[0]["capabilities"] == ["voice_stream_v2", "voice_stream_v2_meta"]
        refused = await client.begin("t-not-local", session, account_id="default")
        assert refused["refused"] == "account_mismatch"
        ack = await client.end("t-not-local", 0, 0, EMPTY_SHA256)
        assert (ack["status"], ack["reason"]) == ("rejected", "account_mismatch")
        assert "refused" not in await client.begin(
            "t-local", session, account_id="local", capture_mode="hands_free",
            owner_generation=ingest.store.transcript_generation(), existing=False,
        )
        for start, chunk in frames(pcm):
            await client.frame(0, start, chunk)
        assert (await client.end("t-local", 0, len(pcm) // 2, sha256(pcm)))["status"] == "accepted"
        await client.ws.close()

    run(scenario())
    assert ingest.store.voice_intake("t-not-local") is None
    intake = ingest.store.voice_intake("t-local")
    assert intake is not None
    assert intake.pcm == pcm
    assert intake.hands_free is True


def test_a_killed_socket_resumes_from_acked_samples_and_stores_once(ingest: Ingest) -> None:
    session = uuid4().hex
    pcm = speech(16000 * 6 + 700)
    chunks = frames(pcm)

    async def scenario() -> None:
        first = await Client.open(ingest.server.url)
        await first.begin("t-resume", session, slot=3)
        for start, chunk in chunks[:31]:
            await first.frame(3, start, chunk)
        await first.expect("turn_progress", "t-resume", timeout=3.0)
        first.kill()

        second = await Client.open(ingest.server.url)
        await second.send({"type": "turn_resume", "turn_id": "t-resume", "session_id": session, "slot": 9})
        progress = await second.expect("turn_progress", "t-resume")
        acked = progress["acked_samples"]
        assert isinstance(acked, int)
        assert 0 < acked <= 31 * 1600
        assert acked % 1600 == 0
        for start, chunk in chunks:
            if start >= acked:
                await second.frame(9, start, chunk)
        ack = await second.end("t-resume", 0, len(pcm) // 2, sha256(pcm))
        assert ack["status"] == "accepted"
        assert ack["acceptance"] == "durable_audio"

        third = await Client.open(ingest.server.url)
        await third.send({"type": "turn_resume", "turn_id": "t-resume", "session_id": session, "slot": 0})
        again = await third.expect("audio_turn_ack", "t-resume")
        assert again["acceptance"] == "durable_audio"
        await second.ws.close()
        await third.ws.close()

    run(scenario())
    intake = ingest.store.voice_intake("t-resume")
    assert intake is not None
    assert intake.pcm == pcm
    assert intake.sha256 == sha256(pcm)
    assert _intake_count(ingest.store, session) == 1


def test_progress_arrives_at_least_once_a_second_while_a_turn_is_open(ingest: Ingest) -> None:
    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-idle", uuid4().hex)
        start = time.monotonic()
        await client.drain(3.2)
        stamps = [start] + [
            at for at, m in zip(client.arrivals, client.seen, strict=True)
            if m.get("type") == "turn_progress" and at > start
        ] + [time.monotonic()]
        gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
        assert max(gaps) <= 1.0, gaps
        await client.ws.close()

    run(scenario())


def test_a_gap_is_refused_and_never_stored(ingest: Ingest) -> None:
    session = uuid4().hex
    pcm = speech(1600 * 4)
    chunks = frames(pcm)

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-gap", session)
        await client.frame(0, *chunks[0])
        await client.frame(0, *chunks[2])
        refused = await client.expect("turn_progress", "t-gap", refused="gap")
        assert refused["acked_samples"] == 1600
        for start, chunk in chunks[1:]:
            await client.frame(0, start, chunk)
        await client.frame(0, *chunks[1])
        ack = await client.end("t-gap", 0, len(pcm) // 2, sha256(pcm))
        assert ack["status"] == "accepted"
        await client.ws.close()

    run(scenario())
    intake = ingest.store.voice_intake("t-gap")
    assert intake is not None
    assert intake.pcm == pcm


def test_a_wrong_digest_stores_nothing(ingest: Ingest) -> None:
    session = uuid4().hex
    pcm = speech(1600 * 3)
    tampered = bytearray(pcm)
    tampered[100] ^= 1

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-hash", session)
        for start, chunk in frames(bytes(tampered)):
            await client.frame(0, start, chunk)
        ack = await client.end("t-hash", 0, len(pcm) // 2, sha256(pcm))
        assert ack["status"] == "retryable"
        assert ack["reason"] == "digest_mismatch"
        await client.ws.close()

    run(scenario())
    assert ingest.store.voice_intake("t-hash") is None


def test_a_consumer_gets_ordered_gap_free_frames_within_400_ms(ingest: Ingest) -> None:
    session = uuid4().hex
    pcm = speech(1600 * 30)
    chunks = frames(pcm)
    consumer = Consumer()
    consumer.attach(ingest.hub, ingest.server.loop)
    sent: dict[int, float] = {}

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-live", session)
        for start, chunk in chunks:
            sent[start] = time.monotonic()
            await client.frame(0, start, chunk)
            await asyncio.sleep(0.1)
        await client.end("t-live", 0, len(pcm) // 2, sha256(pcm))
        await client.ws.close()

    run(scenario())
    assert consumer.done.wait(5)
    log = consumer.events["t-live"]
    assert isinstance(log[0][1], CaptureChange)
    assert isinstance(log[-1][1], TurnEnded)
    received = [(at, e) for at, e in log if isinstance(e, PcmFrame)]
    assert [e.first_sample for _, e in received] == [start for start, _ in chunks]
    assert b"".join(e.pcm for _, e in received) == pcm
    delays = [at - sent[e.first_sample] for at, e in received]
    assert max(delays) < 0.4, delays
    assert consumer.finals["t-live"] == (0, len(pcm) // 2)


def test_a_cancelled_span_is_not_retained(ingest: Ingest) -> None:
    session = uuid4().hex
    kept_head = speech(1600 * 5, seed=3)
    cancelled = bytes([0x5A, 0x7E]) * (1600 * 3)
    kept_tail = speech(1600 * 4, seed=11)
    sent = kept_head + cancelled + kept_tail
    stored = kept_head + kept_tail
    early = Consumer()
    early.attach(ingest.hub, ingest.server.loop)
    late: list[StreamEvent] = []
    late_done = threading.Event()

    async def read_late() -> None:
        stream = ingest.hub.stream(session, "t-cancel")
        assert stream is not None
        async for event in stream.events():
            late.append(event)
        late_done.set()

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-cancel", session)
        for start, chunk in frames(kept_head + cancelled):
            await client.frame(0, start, chunk)
        await client.send(
            {"type": "turn_mark", "turn_id": "t-cancel", "kind": "cancelled",
             "first_sample": 8000, "end_sample": 12800}
        )
        await client.drain(0.3)
        asyncio.run_coroutine_threadsafe(read_late(), ingest.server.loop)
        for start, chunk in frames(kept_tail, 12800):
            await client.frame(0, start, chunk)
        ack = await client.end("t-cancel", 0, len(sent) // 2, sha256(stored))
        assert ack["status"] == "accepted"
        await client.ws.close()

    run(scenario())
    intake = ingest.store.voice_intake("t-cancel")
    assert intake is not None
    assert intake.pcm == stored
    assert cancelled[:64] not in stored
    record = json.loads(ingest.store.voice_stream_provenance("t-cancel") or "null")
    assert {"kind": "cancelled", "first_sample": 8000, "end_sample": 12800} in record["marks"]
    assert record["sha256"] == sha256(stored)

    assert late_done.wait(5)
    late_pcm = b"".join(e.pcm for e in late if isinstance(e, PcmFrame))
    assert late_pcm == stored
    assert SpanMark("cancelled", 8000, 12800) in late
    late_frames = [e for e in late if isinstance(e, PcmFrame | SpanMark) and getattr(e, "kind", "") != "trimmed"]
    cursor = 0
    for event in late_frames:
        if isinstance(event, PcmFrame):
            assert event.first_sample == cursor
            cursor += len(event.pcm) // 2
        elif event.kind == "cancelled":
            assert event.first_sample == cursor
            cursor = event.end_sample

    assert early.done.wait(5)
    assert SpanMark("cancelled", 8000, 12800) in [e for _, e in early.events["t-cancel"]]


def test_an_empty_end_is_answered_rejected_empty(ingest: Ingest) -> None:
    session = uuid4().hex

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-empty", session)
        ack = await client.end("t-empty", 0, 0, EMPTY_SHA256)
        assert ack == {"type": "audio_turn_ack", "turn_id": "t-empty", "status": "rejected", "reason": "empty"}
        await client.begin("t-only-cancelled", session, slot=1)
        await client.frame(1, 0, speech(1600))
        await client.send(
            {"type": "turn_mark", "turn_id": "t-only-cancelled", "kind": "cancelled",
             "first_sample": 0, "end_sample": 1600}
        )
        ack = await client.end("t-only-cancelled", 0, 1600, EMPTY_SHA256)
        assert ack["status"] == "rejected"
        assert ack["reason"] == "empty"
        ack = await client.end("t-never-begun", 5, 5, EMPTY_SHA256)
        assert ack["status"] == "rejected"
        assert ack["reason"] == "empty"
        await client.ws.close()

    run(scenario())
    assert _intake_count(ingest.store, session) == 0


def test_a_post_of_the_same_turn_stores_once_and_other_bytes_conflict(ingest: Ingest) -> None:
    from fastapi.testclient import TestClient

    session = uuid4().hex
    pcm = speech(1600 * 3)

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-post", session)
        for start, chunk in frames(pcm):
            await client.frame(0, start, chunk)
        assert (await client.end("t-post", 0, len(pcm) // 2, sha256(pcm)))["status"] == "accepted"
        other = speech(1600 * 3, seed=99)
        await client.begin("t-post", session, slot=1)
        for start, chunk in frames(other):
            await client.frame(1, start, chunk)
        ack = await client.end("t-post", 0, len(other) // 2, sha256(other))
        assert (ack["status"], ack["reason"]) == ("rejected", "conflict")
        await client.ws.close()

    run(scenario())
    http = cast(HttpTestClient, TestClient(app_module.app))
    url = f"/api/sessions/{session}/voice-turns/t-post"
    assert http.post(url, content=pcm).status_code == 202
    assert http.post(url, content=speech(1600, seed=5)).status_code == 409
    intake = ingest.store.voice_intake("t-post")
    assert intake is not None
    assert intake.pcm == pcm
    assert _intake_count(ingest.store, session) == 1
    record = json.loads(ingest.store.voice_stream_provenance("t-post") or "null")
    assert record["sha256"] == sha256(pcm)


def test_an_unbound_turn_is_abandoned_with_an_end_event(ingest: Ingest) -> None:
    ingest.hub.abandon_after = 2.0
    consumer = Consumer()
    consumer.attach(ingest.hub, ingest.server.loop)
    session = uuid4().hex

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-gone", session)
        await client.frame(0, 0, speech(1600))
        await client.drain(0.2)
        client.kill()

    run(scenario())
    assert consumer.done.wait(6)
    last = consumer.events["t-gone"][-1][1]
    assert isinstance(last, TurnEnded)
    assert last.status == "abandoned"
    assert consumer.finals["t-gone"] is None
    assert ingest.hub.stream(session, "t-gone") is None


def test_the_route_refuses_handshakes_when_the_transport_is_off(
    ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(stream_ingest.ENABLED_ENV, "0")
    assert stream_ingest.advertised() == []

    async def scenario() -> None:
        with pytest.raises(InvalidStatus):
            await Client.open(ingest.server.url)

    run(scenario())


def test_open_turns_are_capped_per_socket(ingest: Ingest) -> None:
    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        for slot in range(MAX_OPEN_TURNS_PER_SOCKET):
            progress = await client.begin(f"t-cap-{slot}", uuid4().hex, slot=slot)
            assert "refused" not in progress
        progress = await client.begin("t-cap-over", uuid4().hex, slot=200)
        assert progress["refused"] == "busy"
        await client.ws.close()

    run(scenario())


def test_the_same_turn_id_in_two_sessions_is_two_spools(ingest: Ingest) -> None:
    first_session, second_session = uuid4().hex, uuid4().hex
    first, second = speech(1600 * 3, seed=31), speech(1600 * 3, seed=32)
    seen: list[tuple[str, str]] = []

    def note(stream: stream_ingest.LiveTurnStream) -> None:
        seen.append((stream.session_id, stream.turn_id))

    ingest.server.loop.call_soon_threadsafe(ingest.hub.subscribe, note)

    async def scenario() -> None:
        a = await Client.open(ingest.server.url)
        b = await Client.open(ingest.server.url)
        assert "refused" not in await a.begin("t-shared", first_session)
        assert "refused" not in await b.begin("t-shared", second_session)
        for (start, x), (_, y) in zip(frames(first), frames(second), strict=True):
            await a.frame(0, start, x)
            await b.frame(0, start, y)
        await b.send({"type": "turn_resume", "turn_id": "t-shared", "session_id": first_session, "slot": 1})
        with pytest.raises(ConnectionClosed) as closed:
            await b.expect("closed", timeout=2.0)
        assert closed.value.rcvd is not None
        assert closed.value.rcvd.code == 4400
        first_stream = ingest.hub.stream(first_session, "t-shared")
        assert first_stream is not None
        assert first_stream is not ingest.hub.stream(second_session, "t-shared")
        ack = await a.end("t-shared", 0, len(first) // 2, sha256(first))
        assert ack["status"] == "accepted"
        await a.ws.close()

    run(scenario())
    intake = ingest.store.voice_intake("t-shared")
    assert intake is not None
    assert intake.pcm == first
    assert intake.session_id == first_session
    assert sorted(seen) == sorted([(first_session, "t-shared"), (second_session, "t-shared")])


def test_a_post_of_an_open_turn_discards_its_spool(ingest: Ingest) -> None:
    from fastapi.testclient import TestClient

    session = uuid4().hex
    pcm = speech(1600 * 3)
    consumer = Consumer()
    consumer.attach(ingest.hub, ingest.server.loop)

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-posted", session)
        for start, chunk in frames(pcm):
            await client.frame(0, start, chunk)
        await client.drain(0.2)
        http = cast(HttpTestClient, TestClient(app_module.app))
        response = await asyncio.to_thread(
            http.post, f"/api/sessions/{session}/voice-turns/t-posted", content=pcm
        )
        assert response.status_code == 202
        assert consumer.done.wait(5)
        await client.frame(0, len(pcm) // 2, speech(1600, seed=4))
        await client.send({"type": "turn_mark", "turn_id": "t-posted", "kind": "gap",
                           "first_sample": len(pcm) // 2, "end_sample": len(pcm) // 2 + 10})
        await client.send({"type": "turn_end", "turn_id": "t-posted", "first_sample": 0,
                           "end_sample": len(pcm) // 2, "sha256": sha256(pcm)})
        await client.drain(1.0)
        after = [m for m in client.seen if m.get("turn_id") == "t-posted" and (m.get("type") != "turn_progress" or "refused" in m)]
        assert after == []
        assert (session, "t-posted") not in ingest.hub.table.spools
        assert client.ws.close_code is None
        second = await Client.open(ingest.server.url)
        await second.send({"type": "turn_resume", "turn_id": "t-posted", "session_id": session, "slot": 0})
        assert (await second.expect("audio_turn_ack", "t-posted"))["acceptance"] == "durable_audio"
        await client.ws.close()
        await second.ws.close()

    run(scenario())
    last = consumer.events["t-posted"][-1][1]
    assert last == TurnEnded("abandoned", "posted", None, None, 0, None)
    assert ingest.hub.stream(session, "t-posted") is None
    assert _intake_count(ingest.store, session) == 1


def test_spooled_bytes_and_turns_per_session_are_capped(ingest: Ingest) -> None:
    capture_bytes = len(json.dumps(CAPTURE, separators=(",", ":"), ensure_ascii=False).encode())
    ingest.hub.table = stream_ingest.ingest_table(max_bytes=2 * (3 * 3200 + capture_bytes) + 3000)
    session = uuid4().hex
    pcm = speech(1600 * 4)

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-big", session)
        for start, chunk in frames(pcm):
            await client.frame(0, start, chunk)
        refused = await client.expect("turn_progress", "t-big", refused="capacity")
        assert refused["acked_samples"] == 1600 * 3
        ack = await client.end("t-big", 0, len(pcm) // 2, sha256(pcm))
        assert (ack["status"], ack["reason"]) == ("rejected", "capacity")

        other = uuid4().hex
        sockets = [await Client.open(ingest.server.url) for _ in range(3)]
        for n in range(MAX_OPEN_TURNS_PER_SESSION):
            holder = sockets[n // MAX_OPEN_TURNS_PER_SOCKET]
            progress = await holder.begin(f"t-s{n}", other, slot=n % MAX_OPEN_TURNS_PER_SOCKET)
            assert "refused" not in progress
        progress = await sockets[2].begin("t-s-over", other, slot=0)
        assert progress["refused"] == "busy"
        for each in (client, *sockets):
            await each.ws.close()

    run(scenario())
    assert ingest.store.voice_intake("t-big") is None


def test_a_consumer_subscribing_mid_turn_gets_the_turn_from_sample_zero(ingest: Ingest) -> None:
    session = uuid4().hex
    pcm = speech(1600 * 6)
    chunks = frames(pcm)
    consumer = Consumer()

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-mid", session)
        for start, chunk in chunks[:3]:
            await client.frame(0, start, chunk)
        await client.drain(0.2)
        consumer.attach(ingest.hub, ingest.server.loop)
        await client.drain(0.1)
        for start, chunk in chunks[3:]:
            await client.frame(0, start, chunk)
        await client.end("t-mid", 0, len(pcm) // 2, sha256(pcm))
        await client.ws.close()

    run(scenario())
    assert consumer.done.wait(5)
    assert b"".join(e.pcm for _, e in consumer.events["t-mid"] if isinstance(e, PcmFrame)) == pcm
    assert consumer.finals["t-mid"] == (0, len(pcm) // 2)


def test_a_cancel_lost_in_a_drop_is_applied_when_resent_after_resume(ingest: Ingest) -> None:
    session = uuid4().hex
    head, cancelled, tail = speech(1600 * 2, seed=41), bytes([0x33, 0x44]) * 1600, speech(1600 * 2, seed=42)
    chunks = frames(head + cancelled)

    async def scenario() -> None:
        first = await Client.open(ingest.server.url)
        await first.begin("t-lost-cancel", session)
        for start, chunk in chunks:
            await first.frame(0, start, chunk)
        await first.expect("turn_progress", "t-lost-cancel", acked_samples=4800, timeout=3.0)
        first.kill()

        second = await Client.open(ingest.server.url)
        await second.send({"type": "turn_resume", "turn_id": "t-lost-cancel", "session_id": session, "slot": 2})
        assert (await second.expect("turn_progress", "t-lost-cancel"))["acked_samples"] == 4800
        await second.send(
            {"type": "turn_mark", "turn_id": "t-lost-cancel", "kind": "cancelled",
             "first_sample": 3200, "end_sample": 4800}
        )
        for start, chunk in frames(tail, 4800):
            await second.frame(2, start, chunk)
        ack = await second.end("t-lost-cancel", 0, 8000, sha256(head + tail))
        assert ack["status"] == "accepted", ack
        await second.ws.close()

    run(scenario())
    intake = ingest.store.voice_intake("t-lost-cancel")
    assert intake is not None
    assert intake.pcm == head + tail


async def _send_turn(client: Client, turn_id: str, session: str, pcm: bytes, slot: int = 0) -> Message:
    await client.begin(turn_id, session, slot=slot)
    for start, chunk in frames(pcm):
        await client.frame(slot, start, chunk)
    return await client.end(turn_id, 0, len(pcm) // 2, sha256(pcm))


def test_each_accepted_turn_wakes_its_owner_once_and_nothing_else_does(ingest: Ingest) -> None:
    session = uuid4().hex

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        assert (await _send_turn(client, "t-w1", session, speech(1600, seed=1)))["status"] == "accepted"
        assert (await _send_turn(client, "t-w2", session, speech(1600, seed=2)))["status"] == "accepted"
        assert (await _send_turn(client, "t-w1", session, speech(1600, seed=3)))["reason"] == "conflict"
        await client.begin("t-w3", session)
        assert (await client.end("t-w3", 0, 0, EMPTY_SHA256))["reason"] == "empty"
        await client.ws.close()

    run(scenario())
    assert ingest.woken == [session, session]


def test_a_destructive_freeze_answers_retryable_and_stores_nothing(ingest: Ingest) -> None:
    session = uuid4().hex
    token = app_module._destructive_freeze.acquire()  # pyright: ignore[reportPrivateUsage]
    assert token is not None
    try:

        async def scenario() -> None:
            client = await Client.open(ingest.server.url)
            ack = await _send_turn(client, "t-frozen", session, speech(1600))
            assert (ack["status"], ack["reason"]) == ("retryable", "warming")
            await client.ws.close()

        run(scenario())
    finally:
        app_module._destructive_freeze.release(token)  # pyright: ignore[reportPrivateUsage]
    assert ingest.store.voice_intake("t-frozen") is None
    assert ingest.woken == []


def test_a_deleted_conversation_is_rejected_for_good(ingest: Ingest) -> None:
    session = uuid4().hex
    ingest.store.ensure_session(session)
    assert ingest.store.delete_session(session)

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        ack = await _send_turn(client, "t-deleted", session, speech(1600))
        assert (ack["status"], ack["reason"]) == ("rejected", "conversation_deleted")
        await client.ws.close()

    run(scenario())
    assert ingest.store.voice_intake("t-deleted") is None
    assert ingest.woken == []


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (VoiceIntakeCapacityError("full"), "storage_full"),
        (sqlite3.OperationalError("disk I/O error"), "storage_unavailable"),
        (OSError("no space"), "storage_unavailable"),
    ],
)
def test_full_or_failing_storage_is_retryable(
    ingest: Ingest, monkeypatch: pytest.MonkeyPatch, failure: Exception, reason: str
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise failure

    monkeypatch.setattr(ingest.store, "accept_voice_intake", fail)

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        ack = await _send_turn(client, "t-fail", uuid4().hex, speech(1600))
        assert (ack["status"], ack["reason"]) == ("retryable", reason)
        await client.ws.close()

    run(scenario())
    assert ingest.woken == []


def test_a_turn_id_stored_under_another_session_is_a_conflict(ingest: Ingest) -> None:
    from fastapi.testclient import TestClient

    first, second = uuid4().hex, uuid4().hex
    pcm = speech(1600 * 2)
    http = cast(HttpTestClient, TestClient(app_module.app))
    assert http.post(f"/api/sessions/{first}/voice-turns/t-elsewhere", content=pcm).status_code == 202

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        ack = await _send_turn(client, "t-elsewhere", second, pcm)
        assert (ack["status"], ack["reason"]) == ("rejected", "conflict")
        await client.ws.close()

    run(scenario())
    intake = ingest.store.voice_intake("t-elsewhere")
    assert intake is not None
    assert intake.session_id == first
    assert ingest.store.voice_stream_provenance("t-elsewhere") is None
    assert ingest.woken == []


def test_a_post_discards_an_unbound_spool_and_a_resume_gets_the_stored_ack(ingest: Ingest) -> None:
    import httpx

    assert ingest.hub.abandon_after == stream_ingest.ABANDON_AFTER_S
    session = uuid4().hex
    pcm = speech(1600 * 3)
    consumer = Consumer()
    consumer.attach(ingest.hub, ingest.server.loop)

    async def wait_for_unbind() -> None:
        async with asyncio.timeout(5):
            while ingest.hub.table.bound((session, "t-unbound-post")) is not None:
                await asyncio.sleep(0.01)
        assert ingest.hub.stream(session, "t-unbound-post") is not None

    async def scenario() -> None:
        first = await Client.open(ingest.server.url)
        await first.begin("t-unbound-post", session)
        for start, chunk in frames(pcm):
            await first.frame(0, start, chunk)
        await first.expect("turn_progress", "t-unbound-post", acked_samples=len(pcm) // 2)
        first.kill()
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(wait_for_unbind(), ingest.server.loop))
        # Handle the fallback POST on the same loop that owns the WebSocket spool.
        origin = ingest.server.url.replace("ws://", "http://").removesuffix("/api/voice/stream")
        async with httpx.AsyncClient(base_url=origin) as http:
            response = await http.post(f"/api/sessions/{session}/voice-turns/t-unbound-post", content=pcm)
        assert response.status_code == 202
        assert consumer.done.wait(5)
        second = await Client.open(ingest.server.url)
        await second.send({"type": "turn_resume", "turn_id": "t-unbound-post", "session_id": session, "slot": 0})
        ack = await second.expect("audio_turn_ack", "t-unbound-post")
        assert ack["acceptance"] == "durable_audio"
        await second.ws.close()

    run(scenario())
    assert consumer.events["t-unbound-post"][-1][1] == TurnEnded("abandoned", "posted", None, None, 0, None)
    assert ingest.hub.stream(session, "t-unbound-post") is None
    assert _intake_count(ingest.store, session) == 1
    intake = ingest.store.voice_intake("t-unbound-post")
    assert intake is not None
    assert intake.pcm == pcm


def test_spooled_bytes_count_the_live_stream_copy(ingest: Ingest) -> None:
    session = uuid4().hex
    pcm = speech(1600 * 3)

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-count", session)
        for start, chunk in frames(pcm):
            await client.frame(0, start, chunk)
        await client.drain(0.2)
        spooled = ingest.hub.table.spooled_bytes
        capture_bytes = len(json.dumps(CAPTURE, separators=(",", ":"), ensure_ascii=False).encode())
        assert spooled == 2 * (len(pcm) + capture_bytes)
        await client.end("t-count", 0, len(pcm) // 2, sha256(pcm))
        await client.drain(0.2)
        assert ingest.hub.table.spooled_bytes == 0
        await client.ws.close()

    run(scenario())


def test_a_socket_that_never_says_hello_is_closed(ingest: Ingest) -> None:
    ingest.hub.hello_timeout = 0.5

    async def scenario() -> None:
        ws = await connect(ingest.server.url)
        with pytest.raises(ConnectionClosed) as closed:
            await asyncio.wait_for(ws.recv(), 5)
        assert closed.value.rcvd is not None
        assert closed.value.rcvd.code == 4400

    run(scenario())


def test_a_bound_turn_gone_silent_is_refused_idle(ingest: Ingest) -> None:
    ingest.hub.idle_after = 1.0
    session = uuid4().hex
    consumer = Consumer()
    consumer.attach(ingest.hub, ingest.server.loop)
    streams: list[stream_ingest.LiveTurnStream] = []

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.begin("t-idle-turn", session)
        await client.frame(0, 0, speech(1600))
        await client.drain(0.2)
        stream = ingest.hub.stream(session, "t-idle-turn")
        assert stream is not None
        streams.append(stream)
        await client.expect("turn_progress", "t-idle-turn", refused="idle", timeout=4.0)
        assert ingest.hub.table.spooled_bytes == 0
        ack = await client.end("t-idle-turn", 0, 1600, sha256(speech(1600)))
        assert (ack["status"], ack["reason"]) == ("rejected", "idle")
        await client.ws.close()

    run(scenario())
    assert consumer.done.wait(5)
    assert consumer.events["t-idle-turn"][-1][1] == TurnEnded("abandoned", "idle", None, None, 0, None)

    async def read_later() -> list[StreamEvent]:
        return [event async for event in streams[0].events()]

    later = asyncio.run_coroutine_threadsafe(read_later(), ingest.server.loop).result(5)
    assert later[-1] == TurnEnded("abandoned", "idle", None, None, 0, None)
    assert not [e for e in later if isinstance(e, PcmFrame)]
    assert ingest.store.voice_intake("t-idle-turn") is None


def test_sockets_per_sign_in_are_capped(ingest: Ingest) -> None:
    ingest.hub.max_sockets_per_sign_in = 2

    async def scenario() -> None:
        first = await Client.open(ingest.server.url)
        second = await Client.open(ingest.server.url)
        with pytest.raises(InvalidStatus):
            await Client.open(ingest.server.url)
        await first.ws.close()
        await asyncio.sleep(0.2)
        third = await Client.open(ingest.server.url)
        await second.ws.close()
        await third.ws.close()

    run(scenario())


def test_an_oversized_message_closes_the_socket_before_ingest_reads_it(ingest: Ingest) -> None:
    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        await client.ws.send(bytes(stream_ingest.WS_MAX_SIZE + 1))
        with pytest.raises(ConnectionClosed) as closed:
            await client.expect("never", timeout=5.0)
        assert closed.value.rcvd is not None
        assert closed.value.rcvd.code == 1009

    run(scenario())


def test_a_slow_store_does_not_hold_up_another_turns_frames(
    ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = ingest.store.accept_voice_intake

    def slow(*args: object, **kwargs: object) -> object:
        time.sleep(1.5)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ingest.store, "accept_voice_intake", slow)
    session = uuid4().hex
    consumer = Consumer()
    consumer.attach(ingest.hub, ingest.server.loop)
    sent: dict[int, float] = {}

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        first = speech(1600)
        await client.begin("t-slow", session, slot=0)
        await client.frame(0, 0, first)
        await client.begin("t-fast", session, slot=1)
        await client.send({"type": "turn_end", "turn_id": "t-slow", "first_sample": 0,
                           "end_sample": 1600, "sha256": sha256(first)})
        fast = speech(1600 * 5, seed=9)
        for start, chunk in frames(fast):
            sent[start] = time.monotonic()
            await client.frame(1, start, chunk)
            await asyncio.sleep(0.1)
        assert (await client.expect("audio_turn_ack", "t-slow", timeout=5.0))["status"] == "accepted"
        assert (await client.end("t-fast", 0, len(fast) // 2, sha256(fast)))["status"] == "accepted"
        await client.ws.close()

    run(scenario())
    received = [(at, e) for at, e in consumer.events["t-fast"] if isinstance(e, PcmFrame)]
    assert len(received) == 5
    assert max(at - sent[e.first_sample] for at, e in received) < 0.4


def test_a_long_turn_is_hashed_and_stored_exactly(ingest: Ingest) -> None:
    session = uuid4().hex
    pcm = speech(16000 * 40)
    assert len(pcm) > stream_ingest.HASH_ON_LOOP_BYTES

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        ack = await _send_turn(client, "t-long", session, pcm)
        assert ack["status"] == "accepted"
        await client.ws.close()

    run(scenario())
    intake = ingest.store.voice_intake("t-long")
    assert intake is not None
    assert intake.pcm == pcm


def test_a_turn_end_that_fails_still_ends_the_stream_and_answers(
    ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> Message:
        del args
        raise RuntimeError("provenance could not be built")

    monkeypatch.setattr(stream_ingest, "_provenance", broken)
    session = uuid4().hex
    consumer = Consumer()
    consumer.attach(ingest.hub, ingest.server.loop)

    async def scenario() -> None:
        client = await Client.open(ingest.server.url)
        ack = await _send_turn(client, "t-broken", session, speech(1600))
        assert (ack["status"], ack["reason"]) == ("retryable", "storage_unavailable")
        await client.ws.close()

    run(scenario())
    assert consumer.done.wait(5)
    assert consumer.events["t-broken"][-1][1] == TurnEnded("retryable", "storage_unavailable", None, None, 0, None)
    assert ingest.hub.stream(session, "t-broken") is None


def test_stream_claim_between_durable_acceptance_and_end_uses_no_offline_pass(
    ingest: Ingest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any

    from tests.utils.fake_ser import StreamingModel
    from therapy.perception.ser_adapter import EmotionReadings
    from therapy.perception.ser_client import SidecarAnalyser
    from therapy.perception.ser_streaming import StreamingService
    from therapy.perception.ser_wire import SerClient, TurnKey
    from therapy.voice import live_ser
    from therapy.voice.fence import DEFAULT_ACCOUNT_ID

    path = tmp_path / "ser.sock"
    monkeypatch.setenv("THERAPY_SER_ENABLED", "1")
    monkeypatch.setenv("THERAPY_SER_SOCKET", str(path))
    model = StreamingModel()
    model.release.set()
    accepted, claimed = threading.Event(), threading.Event()
    accept = ingest.hub.acceptor.accept
    request = SerClient.request
    offline_calls = 0

    async def hold_end(session: str, turn: str, pcm: bytes, record: Message) -> Message:
        ack = await accept(session, turn, pcm, record)
        accepted.set()
        assert await asyncio.to_thread(claimed.wait, 5)
        return ack

    async def observe(self: SerClient, op: str, key: TurnKey | None = None, **fields: Any) -> dict[str, Any]:
        nonlocal offline_calls
        reply = await request(self, op, key, **fields)
        if op == "claim" and reply["state"] == "pending":
            claimed.set()
        if op == "fallback":
            offline_calls += 1
        return reply

    monkeypatch.setattr(ingest.hub.acceptor, "accept", hold_end)
    monkeypatch.setattr(SerClient, "request", observe)

    async def scenario() -> None:
        async with StreamingService(model).listen(path):
            async def attach() -> Callable[[], Awaitable[None]] | None:
                return live_ser.attach(ingest.hub, lambda _: ingest.store.transcript_generation())

            detach = await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(attach(), ingest.server.loop))
            assert detach is not None
            client = await Client.open(ingest.server.url)
            readings = EmotionReadings(
                SidecarAnalyser({"THERAPY_SER_SOCKET": str(path)}),
                lambda anchor, raw: ingest.store.add_emotion_reading(anchor, raw, max_threads=2),
            )
            try:
                session, turn = uuid4().hex, "shared-turn"
                pcm = speech(6000)
                await client.begin(turn, session)
                for first, chunk in frames(pcm):
                    await client.frame(0, first, chunk)
                ending = asyncio.create_task(client.end(turn, 0, len(pcm)//2, sha256(pcm)))
                assert await asyncio.to_thread(accepted.wait, 3)
                intake, = ingest.store.claim_pending_voice_intakes(session, claimant="worker", capture_generation=True)
                recording = intake.emotion_recording()
                assert recording is not None
                assert recording.audio_from(pcm, 16_000) == pcm
                readings.start(recording, pcm, account_id=DEFAULT_ACCOUNT_ID, language="en")
                written = ingest.store.add_turn_once(
                    session, "user", "voice", "en", "Verified words", client_turn_id=turn,
                    voice_intake_claim=recording.claim, audio=pcm, emotion_recording=recording,
                )
                readings.at_boundary(recording, written.emotion_anchor)
                assert (await ending)["status"] == "accepted"
                assert await asyncio.to_thread(readings.wait_idle, 5)
                assert [r["status"] for r in ingest.store.emotion_readings(written.turn_id)] == ["ok"]
                assert len(model.sessions) == 1
                assert model.sessions[0].language == "en"
                assert offline_calls == 0
            finally:
                claimed.set()
                await client.ws.close()
                await asyncio.to_thread(readings.close)
                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_detach(detach), ingest.server.loop))

    asyncio.run(scenario())


async def _detach(close_streams: Callable[[], Awaitable[None]]) -> None:
    await close_streams()
