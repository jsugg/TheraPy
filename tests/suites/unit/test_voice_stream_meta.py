"""voice_stream_v2_meta: what a `turn_begin` may say about its turn, and what the server holds it to.

A scripted socket drives the real ingest hub and, where a turn is stored, the real
`StoreAcceptor` over a real store, so each check reads the stored row or the frames
the peer was sent.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from uuid import uuid4

from tests.utils.voice_stream_client import CAPTURE, frames, sha256, speech
from therapy.memory import MemoryStore
from therapy.voice import stream_ingest
from therapy.voice.stream_wire import (
    BinaryFrame,
    JsonValue,
    Message,
    encode_binary,
    encode_text,
)


class _Peer:
    def __init__(self) -> None:
        self.incoming: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        self.sent: list[Message] = []
        self.closed: int | None = None
        self._cursor = 0
        self._arrived = asyncio.Event()

    async def receive(self) -> str | bytes | None:
        return await self.incoming.get()

    async def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))
        self._arrived.set()

    async def close(self, code: int) -> None:
        self.closed = code
        self.incoming.put_nowait(None)
        self._arrived.set()

    def say(self, message: Message) -> None:
        self.incoming.put_nowait(encode_text(message))

    def frame(self, slot: int, first_sample: int, pcm: bytes) -> None:
        self.incoming.put_nowait(encode_binary(BinaryFrame(slot, first_sample, pcm)))

    async def next(self, kind: str, turn_id: str | None = None) -> Message:
        async with asyncio.timeout(5):
            while True:
                for index in range(self._cursor, len(self.sent)):
                    message = self.sent[index]
                    if message["type"] == kind and turn_id in (None, message.get("turn_id")):
                        self._cursor = index + 1
                        return message
                assert self.closed is None, f"closed {self.closed} before {kind} {turn_id}: {self.sent}"
                self._arrived.clear()
                await self._arrived.wait()

    async def begin(
        self, turn_id: str, session_id: str, slot: int = 0, /, **meta: JsonValue
    ) -> Message:
        self.say({
            "type": "turn_begin", "turn_id": turn_id, "session_id": session_id, "slot": slot,
            "rate": 16000, "live": True, "capture": CAPTURE, **meta,
        })
        return await self.next("turn_progress", turn_id)

    async def end(self, turn_id: str, pcm: bytes) -> Message:
        self.say({
            "type": "turn_end", "turn_id": turn_id, "first_sample": 0,
            "end_sample": len(pcm) // 2, "sha256": sha256(pcm),
        })
        return await self.next("audio_turn_ack", turn_id)

    async def turn(self, turn_id: str, session_id: str, pcm: bytes, **meta: JsonValue) -> Message:
        progress = await self.begin(turn_id, session_id, **meta)
        assert "refused" not in progress, progress
        for first, chunk in frames(pcm):
            self.frame(0, first, chunk)
        return await self.end(turn_id, pcm)


def _drive(
    hub: stream_ingest.IngestHub,
    scenario: Callable[[_Peer], Awaitable[None]],
    *,
    account_id: str = stream_ingest.DEFAULT_ACCOUNT_ID,
    caller_account: str = stream_ingest.LOCAL_CALLER,
) -> _Peer:
    async def run() -> _Peer:
        peer = _Peer()
        serving = asyncio.ensure_future(
            hub.serve(peer, account_id=account_id, caller_account=caller_account)
        )
        peer.say({"type": "hello", "version": 1, "capabilities": ["voice_stream_v2", "voice_stream_v2_meta"]})
        await peer.next("hello")
        try:
            await scenario(peer)
        finally:
            if peer.closed is None:
                await peer.close(1000)
            await serving
        return peer

    return asyncio.run(run())


def _stored(tmp_path: Path) -> tuple[MemoryStore, list[str], stream_ingest.IngestHub]:
    store = MemoryStore(tmp_path)
    woken: list[str] = []
    return store, woken, stream_ingest.IngestHub(stream_ingest.StoreAcceptor(lambda: store, woken.append))


class _Accepts:
    async def accept(self, session_id: str, turn_id: str, pcm: bytes, record: Message) -> Message:
        return stream_ingest.durable_ack(turn_id, session_id)

    async def stored(self, turn_id: str) -> stream_ingest.StoredTurn | None:
        return None


def test_the_server_hello_names_the_meta_capability() -> None:
    peer = _drive(stream_ingest.IngestHub(_Accepts()), lambda _: asyncio.sleep(0))
    assert peer.sent[0] == {
        "type": "hello", "version": 1, "capabilities": ["voice_stream_v2", "voice_stream_v2_meta"],
    }


def test_a_hands_free_turn_is_stored_hands_free_and_keeps_that_with_its_provenance(tmp_path: Path) -> None:
    store, _, hub = _stored(tmp_path)
    session = uuid4().hex
    spoken, typed = speech(1600 * 2, seed=5), speech(1600 * 2, seed=6)

    async def scenario(peer: _Peer) -> None:
        assert (await peer.turn("t-hf", session, spoken, capture_mode="hands_free"))["status"] == "accepted"
        assert (await peer.turn("t-ptt", session, typed, capture_mode="manual"))["status"] == "accepted"

    _drive(hub, scenario)
    hands_free = store.voice_intake("t-hf")
    assert hands_free is not None
    assert hands_free.pcm == spoken
    assert hands_free.hands_free is True
    record = json.loads(store.voice_stream_provenance("t-hf") or "null")
    assert record["capture_mode"] == "hands_free"
    assert record["version"] == 1
    assert record["captures"] == [{"first_sample": 0, "cause": None, "capture": CAPTURE}]
    assert record["sha256"] == sha256(spoken)
    manual = store.voice_intake("t-ptt")
    assert manual is not None
    assert manual.hands_free is False
    assert json.loads(store.voice_stream_provenance("t-ptt") or "null")["capture_mode"] == "manual"


def test_existing_on_a_conversation_not_stored_yet_is_refused_and_stores_no_session(tmp_path: Path) -> None:
    store, woken, hub = _stored(tmp_path)
    fresh, known = uuid4().hex, uuid4().hex
    store.ensure_session(known)
    pcm = speech(1600 * 2)
    acks: list[Message] = []

    async def scenario(peer: _Peer) -> None:
        acks.append(await peer.turn("t-first", fresh, pcm, existing=True))
        acks.append(await peer.turn("t-later", known, pcm, existing=True))
        acks.append(await peer.turn("t-first-plain", uuid4().hex, pcm, existing=False))

    _drive(hub, scenario)
    assert acks[0] == {
        "type": "audio_turn_ack", "turn_id": "t-first", "status": "rejected", "reason": "session_not_stored",
    }
    assert not store.has_session(fresh)
    assert store.voice_intake("t-first") is None
    assert acks[1]["status"] == "accepted"
    assert acks[2]["status"] == "accepted"
    assert woken == [known, acks[2]["session_id"]]


def test_an_owner_generation_from_an_earlier_archive_is_stale(tmp_path: Path) -> None:
    store, woken, hub = _stored(tmp_path)
    session = uuid4().hex
    pcm = speech(1600 * 2)
    acks: list[Message] = []

    async def scenario(peer: _Peer) -> None:
        acks.append(await peer.turn("t-old", session, pcm, owner_generation="an-earlier-archive"))
        acks.append(await peer.turn("t-now", session, pcm, owner_generation=store.transcript_generation()))

    _drive(hub, scenario)
    assert acks[0] == {"type": "audio_turn_ack", "turn_id": "t-old", "status": "rejected", "reason": "stale"}
    assert store.voice_intake("t-old") is None
    assert acks[1]["status"] == "accepted"
    assert woken == [session]


def test_a_begin_naming_another_account_is_refused_and_stores_nothing(tmp_path: Path) -> None:
    store, woken, hub = _stored(tmp_path)
    opened_streams: list[str] = []
    hub.subscribe(lambda stream: opened_streams.append(stream.turn_id))
    session = uuid4().hex
    pcm = speech(1600 * 2)
    acks: list[Message] = []
    refused: list[Message] = []

    async def scenario(peer: _Peer) -> None:
        refused.append(await peer.begin("t-theirs", session, 1, account_id="acct_someone_else"))
        assert hub.resident_turns == frozenset()
        assert opened_streams == []
        peer.frame(1, 0, pcm[:3200])
        acks.append(await peer.end("t-theirs", pcm))
        assert "refused" not in await peer.begin("t-mine", session, account_id="acct_owner")
        # A begin for an open turn acts as a resume, and is held to the same account.
        refused.append(await peer.begin("t-mine", session, account_id="acct_someone_else"))
        for first, chunk in frames(pcm):
            peer.frame(0, first, chunk)
        acks.append(await peer.end("t-mine", pcm))

    # The owner's turns are kept under the gateway's default account; the page names the owner.
    peer = _drive(hub, scenario, caller_account="acct_owner", account_id="default")
    assert refused == [
        {"type": "turn_progress", "turn_id": turn_id, "acked_samples": 0, "refused": "account_mismatch"}
        for turn_id in ("t-theirs", "t-mine")
    ]
    assert acks[0] == {
        "type": "audio_turn_ack", "turn_id": "t-theirs", "status": "rejected", "reason": "account_mismatch",
    }
    assert opened_streams == ["t-mine"]
    assert store.voice_intake("t-theirs") is None
    assert acks[1]["status"] == "accepted"
    assert woken == [session]
    assert peer.closed == 1000


def test_without_a_sign_in_the_caller_is_local(tmp_path: Path) -> None:
    _, _, hub = _stored(tmp_path)
    progress: list[Message] = []

    async def scenario(peer: _Peer) -> None:
        progress.append(await peer.begin("t-local", uuid4().hex, 0, account_id="local"))
        progress.append(await peer.begin("t-default", uuid4().hex, 1, account_id="default"))

    _drive(hub, scenario)
    assert "refused" not in progress[0]
    assert progress[1]["refused"] == "account_mismatch"


def test_a_begin_refused_warming_by_a_write_freeze_binds_nothing(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    held = [True]
    acceptor = stream_ingest.StoreAcceptor(
        lambda: store, lambda _: None, writer=lambda: contextlib.nullcontext(not held[0]),
    )
    hub = stream_ingest.IngestHub(acceptor, admit_onset=acceptor.admit_onset)
    opened: list[str] = []
    hub.subscribe(lambda stream: opened.append(stream.turn_id))
    session = uuid4().hex
    onset: dict[str, JsonValue] = {"client_session_epoch_id": "epoch-1", "onset_mono_ms": 12.5}
    pcm = speech(1600)
    seen: list[Message] = []

    async def scenario(peer: _Peer) -> None:
        seen.append(await peer.begin("t-frozen", session, **onset))
        assert hub.resident_turns == frozenset()
        assert hub.table.spools == {}
        assert hub.table.spooled_bytes == 0
        # A frame already on its way for the refused begin is dropped, not a protocol error.
        peer.frame(0, 0, pcm)
        seen.append(await peer.begin("t-next", session))
        seen.append(await peer.end("t-next", b""))
        held[0] = False
        seen.append(await peer.begin("t-frozen", session, **onset))
        peer.frame(0, 0, pcm)
        seen.append(await peer.end("t-frozen", pcm))

    peer = _drive(hub, scenario)
    assert seen[0] == {"type": "turn_progress", "turn_id": "t-frozen", "acked_samples": 0, "refused": "warming"}
    assert seen[1] == {"type": "turn_progress", "turn_id": "t-next", "acked_samples": 0}
    assert seen[2] == {"type": "audio_turn_ack", "turn_id": "t-next", "status": "rejected", "reason": "empty"}
    assert seen[3] == {"type": "turn_progress", "turn_id": "t-frozen", "acked_samples": 0}
    assert seen[4]["status"] == "accepted"
    assert opened == ["t-next", "t-frozen"]
    assert peer.closed == 1000
    stored = store.voice_intake("t-frozen")
    assert stored is not None
    assert stored.pcm == pcm


def test_deleted_conversation_with_existing_true_returns_conversation_deleted(
    tmp_path: Path,
) -> None:
    store, woken, hub = _stored(tmp_path)
    deleted_sid = uuid4().hex
    store.ensure_session(deleted_sid)
    store.delete_session(deleted_sid)
    pcm = speech(1600 * 2)
    acks: list[Message] = []

    async def scenario(peer: _Peer) -> None:
        acks.append(await peer.turn("t-del", deleted_sid, pcm, existing=True))

    _drive(hub, scenario)
    assert acks == [
        {"type": "audio_turn_ack", "turn_id": "t-del", "status": "rejected", "reason": "conversation_deleted"}
    ]
    assert store.voice_intake("t-del") is None
    assert woken == []


def test_restart_drain_warming_drops_late_frames_without_closing_active_socket(
    tmp_path: Path,
) -> None:
    store, woken, hub = _stored(tmp_path)
    session = uuid4().hex
    pcm = speech(1600 * 2)
    seen: list[Message] = []

    async def scenario(peer: _Peer) -> None:
        seen.append(await peer.begin("t-active", session, 0))
        hub.fence_new_turns(False)
        seen.append(await peer.begin("t-fenced", session, 1))
        # Late binary frame for the fenced turn must drop cleanly without 4400.
        peer.frame(1, 0, pcm[:3200])
        for first, chunk in frames(pcm):
            peer.frame(0, first, chunk)
        seen.append(await peer.end("t-active", pcm))

    peer = _drive(hub, scenario)
    assert peer.closed == 1000
    assert seen[0] == {"type": "turn_progress", "turn_id": "t-active", "acked_samples": 0}
    assert seen[1] == {
        "type": "turn_progress", "turn_id": "t-fenced", "acked_samples": 0, "refused": "warming",
    }
    assert seen[2]["status"] == "accepted"
    assert store.voice_intake("t-active") is not None
    assert store.voice_intake("t-fenced") is None
    assert woken == [session]


def test_reconnect_during_admission_waits_for_first_begin_and_keeps_its_metadata(
    tmp_path: Path,
) -> None:
    import threading

    store, _, _ = _stored(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    fail_first = [False]
    calls = 0

    def slow_admit(session_id: str, turn_id: str, epoch: str, onset: float) -> str | None:
        nonlocal calls
        del session_id, turn_id, epoch, onset
        calls += 1
        if calls == 1:
            entered.set()
            assert release.wait(5.0)
            if fail_first[0]:
                raise BlockingIOError("write freeze")
        return store.transcript_generation()

    acceptor = stream_ingest.StoreAcceptor(lambda: store, lambda _: None)
    hub = stream_ingest.IngestHub(acceptor, admit_onset=slow_admit)
    opened_streams: list[str] = []
    hub.subscribe(lambda stream: opened_streams.append(stream.turn_id))
    session = uuid4().hex
    pcm = speech(1600 * 2)
    onset: dict[str, JsonValue] = {"client_session_epoch_id": "ep-1", "onset_mono_ms": 10.0}

    async def run_case(turn_id: str, should_fail_first: bool) -> tuple[Message, Message, Message]:
        nonlocal calls
        calls = 0
        entered.clear()
        release.clear()
        fail_first[0] = should_fail_first
        p1, p2 = _Peer(), _Peer()
        t1 = asyncio.create_task(hub.serve(p1))
        t2 = asyncio.create_task(hub.serve(p2))
        hello: Message = {"type": "hello", "version": 1, "capabilities": ["voice_stream_v2", "voice_stream_v2_meta"]}
        p1.say(hello)
        p2.say(hello)
        await p1.next("hello")
        await p2.next("hello")
        try:
            p1.say({
                "type": "turn_begin", "turn_id": turn_id, "session_id": session, "slot": 0,
                "rate": 16000, "live": True, "capture": CAPTURE, "capture_mode": "hands_free", **onset,
            })
            assert await asyncio.to_thread(entered.wait, 5.0)
            # Reconnect arrives mid-admission with a different capture_mode.
            p2.say({
                "type": "turn_begin", "turn_id": turn_id, "session_id": session, "slot": 0,
                "rate": 16000, "live": True, "capture": CAPTURE, "capture_mode": "manual", **onset,
            })
            await asyncio.sleep(0.05)
            release.set()
            prog1 = await p1.next("turn_progress", turn_id)
            prog2 = await p2.next("turn_progress", turn_id)
            for first, chunk in frames(pcm):
                p2.frame(0, first, chunk)
            ack = await p2.end(turn_id, pcm)
            return prog1, prog2, ack
        finally:
            release.set()
            if p1.closed is None:
                await p1.close(1000)
            if p2.closed is None:
                await p2.close(1000)
            await asyncio.gather(t1, t2)

    async def scenario() -> None:
        # Subcase A: first begin succeeds -> reconnect rebinds and preserves hands_free metadata.
        p1_ok, p2_ok, ack_ok = await run_case("t-race-ok", False)
        assert "refused" not in p1_ok
        assert "refused" not in p2_ok
        assert ack_ok["status"] == "accepted"
        assert opened_streams == ["t-race-ok"]
        intake_ok = store.voice_intake("t-race-ok")
        assert intake_ok is not None
        assert intake_ok.hands_free is True

        # Subcase B: first begin hits warming -> reconnect cleanly runs its own admission (manual).
        opened_streams.clear()
        p1_warm, p2_warm, ack_warm = await run_case("t-race-warm", True)
        assert p1_warm.get("refused") == "warming"
        assert "refused" not in p2_warm
        assert ack_warm["status"] == "accepted"
        assert opened_streams == ["t-race-warm"]
        intake_warm = store.voice_intake("t-race-warm")
        assert intake_warm is not None
        assert intake_warm.hands_free is False

        # Subcase C: reconnect socket closes while awaiting admission -> must NOT steal binding from p1.
        nonlocal calls
        calls = 0
        entered.clear()
        release.clear()
        fail_first[0] = False
        opened_streams.clear()
        p1, p2 = _Peer(), _Peer()
        t1 = asyncio.create_task(hub.serve(p1))
        t2 = asyncio.create_task(hub.serve(p2))
        hello: Message = {"type": "hello", "version": 1, "capabilities": ["voice_stream_v2", "voice_stream_v2_meta"]}
        p1.say(hello)
        p2.say(hello)
        await p1.next("hello")
        await p2.next("hello")
        try:
            p1.say({
                "type": "turn_begin", "turn_id": "t-closed-waiter", "session_id": session, "slot": 0,
                "rate": 16000, "live": True, "capture": CAPTURE, **onset,
            })
            assert await asyncio.to_thread(entered.wait, 5.0)
            p2.say({
                "type": "turn_begin", "turn_id": "t-closed-waiter", "session_id": session, "slot": 0,
                "rate": 16000, "live": True, "capture": CAPTURE, **onset,
            })
            await asyncio.sleep(0.05)
            # Drain closes idle reconnect socket p2 while it is parked in wait_admission().
            await hub.close_idle_connections(code=1001)
            release.set()
            prog1 = await p1.next("turn_progress", "t-closed-waiter")
            assert "refused" not in prog1
            for first, chunk in frames(pcm):
                p1.frame(0, first, chunk)
            ack1 = await p1.end("t-closed-waiter", pcm)
            assert ack1["status"] == "accepted"
            assert store.voice_intake("t-closed-waiter") is not None
        finally:
            release.set()
            if p1.closed is None:
                await p1.close(1000)
            if p2.closed is None:
                await p2.close(1000)
            await asyncio.gather(t1, t2)

    asyncio.run(scenario())
