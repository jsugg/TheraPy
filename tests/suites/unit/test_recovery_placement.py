"""Current durable work, not an earlier session retirement, authorizes placement."""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import pytest

from tests.utils.hosted_session import NoFinalizer
from tests.utils.voice_answer_pair import recognize_answer_pair
from therapy.inference.protocol import Frame
from therapy.memory import store as memory
from therapy.memory.lease import LeaseClock
from therapy.memory.store import MemoryStore, RecoveryPlacement, place_fenced_voice_work
from therapy.voice import lifecycle_seams
from therapy.voice.promotion import PromotionAuthority
from therapy.voice.push import PushLedger
from therapy.voice.recovery_policy import RecoveryProgress, voice_commit_wait_s
from therapy.voice.workers.client import Intent, WorkerControl
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Incarnation,
    PcId,
    SessionId,
    SlotAddress,
    SlotId,
    WorkerIndex,
)
from therapy.voice.workers.dispatcher import WorkerDispatcher
from therapy.voice.workers.host import WorkerHost
from therapy.voice.workers.protocol import ControlEnvelope, encode_frame
from therapy.voice.workers.recovery import (
    SWEEP_EVERY_S,
    RecoveryJob,
    SessionRecoveries,
    _Recovery,  # pyright: ignore[reportPrivateUsage]
)
from therapy.voice.workers.service import WorkerService

if TYPE_CHECKING:
    from therapy.integrations.pipecat.runtime import PipecatVoiceGateway

_ACCOUNT = AccountId("default")
_PCM = b"\x10\x27"
_LIVE = SlotAddress(_ACCOUNT, WorkerIndex(1), Incarnation("owner"), SlotId(1))
_RETURNING = SlotAddress(_ACCOUNT, WorkerIndex(1), Incarnation("returning-owner"), SlotId(2))
_SPARE = SlotAddress(_ACCOUNT, WorkerIndex(2), Incarnation("spare"), SlotId(3))
# Two store operations and one full sweep opportunity bound each test witness.
_WITNESS_S = 2 * memory.CONNECT_TIMEOUT_S + SWEEP_EVERY_S


class _Workers:
    def __init__(self) -> None:
        self.owner = _LIVE
        self.available = True
        self.decisions: list[str] = []
        self.assigned: list[tuple[str, ...]] = []
        self.changed = asyncio.Event()

    def live_conversation(self, account: AccountId, session: SessionId) -> SlotAddress:
        del account, session
        return self.owner

    def wake(self, to: SlotAddress) -> bool:
        assert to == self.owner
        self.decisions.append("live")
        self.changed.set()
        return True

    def start_recovery(
        self, account: AccountId, session: SessionId, *, fenced_epochs: tuple[str, ...] | None = None,
    ) -> RecoveryJob | None:
        del account, session
        assert fenced_epochs, "placement beside the live owner did not scope the fenced work"
        self.decisions.append("spare" if self.available else "no-capacity")
        if self.available:
            self.assigned.append(fenced_epochs)
        self.changed.set()
        return RecoveryJob(_SPARE, PcId("recovery-spare")) if self.available else None


@pytest.mark.parametrize(
    "order",
    [
        "duplicate", "before-read", "capacity-substitution", "capacity-current",
        "owner-change", "owner-read", "generation-change", "membership-change",
    ],
)
def test_placement_follows_current_work_not_a_session_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: str,
) -> None:
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    store = MemoryStore(tmp_path)
    session = SessionId(uuid4().hex)
    store.accept_voice_intake(session, "U", _PCM, 16_000)
    first = store.claim_voice_intake("U", claimant="owner")
    assert first is not None
    now += memory.VOICE_INTAKE_CLAIM_LEASE_S
    assert store.release_expired_voice_intake_claims() == 1

    def replace_with_ordinary() -> None:
        live_claim = store.claim_voice_intake("U", claimant="owner")
        assert live_claim is not None
        assert live_claim.claim_token is not None
        assert store.finish_voice_intake("U", "unheard", claim_token=live_claim.claim_token)
        store.accept_voice_intake(session, "V", _PCM, 16_000)

    def refence() -> None:
        nonlocal now
        claim = store.claim_voice_intake("U", claimant="different-generation")
        assert claim is not None
        assert claim.claim_token != first.claim_token
        now += memory.VOICE_INTAKE_CLAIM_LEASE_S
        assert store.release_expired_voice_intake_claims() == 1

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        workers = _Workers()
        entered: asyncio.Queue[frozenset[str]] = asyncio.Queue()
        release = threading.Event()
        release_replacement = threading.Event()
        select_now = threading.Event()
        first_entered = asyncio.Event()
        reported: list[Exception] = []
        calls = 0

        def read(requested: str) -> RecoveryPlacement:
            nonlocal calls
            assert requested == session
            calls += 1
            index = calls
            if index == 1 and order == "before-read":
                loop.call_soon_threadsafe(first_entered.set)
                assert select_now.wait(_WITNESS_S), "the before-read cut never released"
            work = store.voice_recovery_placement(requested)
            loop.call_soon_threadsafe(entered.put_nowait, work.turns)
            if index == 1:
                assert release.wait(_WITNESS_S), "the observed read was never released"
            elif order in {"owner-change", "owner-read", "generation-change", "membership-change"}:
                assert release_replacement.wait(_WITNESS_S), "the replacement read did not release"
            return work

        authority = SessionRecoveries(
            release_claims=store.release_voice_intake_claims_with_ids,
            owes_work=read,
            workers=workers,
            changed=lambda: None,
            report=lambda _operation, error: reported.append(error),
        )

        def observe() -> None:
            sessions = store.sessions_owing_voice_work(datetime.now(UTC), None, 1)
            assert sessions == [session]
            observed = store.voice_recovery_placements(sessions)
            authority.observed(_ACCOUNT, session, observed[session])

        workers.available = not order.startswith("capacity-")
        try:
            async with asyncio.timeout(_WITNESS_S):
                observe()
                # Join exactly the first real read, not a second that can hide its invalidation.
                [first_read] = authority._tasks  # pyright: ignore[reportPrivateUsage]
                if order == "before-read":
                    await first_entered.wait()
                    replace_with_ordinary()
                    select_now.set()
                assert await entered.get() == ({"V"} if order == "before-read" else {"U"})
                if order == "duplicate":
                    for _ in range(3):
                        observe()
                if order in {"owner-change", "owner-read"}:
                    workers.owner = _RETURNING
                    if order == "owner-change":
                        authority.committed(_ACCOUNT, session)
                if order == "generation-change":
                    refence()
                    observe()
                if order == "membership-change":
                    replace_with_ordinary()
                    observe()
                release.set()
                await first_read
                if order == "duplicate":
                    assert workers.decisions == ["spare"], "identical retired observations invalidated placement"
                elif order == "before-read":
                    assert workers.decisions == ["live"], "historical retirement sent ordinary V headless before read"
                elif order.startswith("capacity-"):
                    assert workers.decisions == ["no-capacity"], "no initial assignment attempt reached capacity"
                    if order == "capacity-substitution":
                        replace_with_ordinary()
                    workers.available = True
                    workers.changed.clear()
                    authority.serve()
                    await workers.changed.wait()
                    expected = "live" if order == "capacity-substitution" else "spare"
                    assert workers.decisions == ["no-capacity", expected], "capacity reused a stale retirement decision"
                else:
                    assert workers.decisions == [], "a genuine owner or generation change kept a stale decision"
                    latest = {"V"} if order == "membership-change" else {"U"}
                    assert await entered.get() == latest, "no fresh read of the replacement generation"
                    release_replacement.set()
                    await workers.changed.wait()
                    assert workers.decisions == ["live" if order == "membership-change" else "spare"]
                if workers.assigned:
                    assert workers.assigned == [store.voice_recovery_placement(session).retired_epochs]
                assert not reported
        finally:
            select_now.set()
            release.set()
            release_replacement.set()
            tasks = tuple(authority._tasks)  # pyright: ignore[reportPrivateUsage]
            authority.close()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(exercise())


def test_assigned_fence_cannot_claim_ordinarily_admitted_work_after_durable_state_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    store = MemoryStore(tmp_path)
    session = store.create_session()
    store.accept_voice_intake(session, "U", _PCM, 16_000)
    first = store.claim_voice_intake("U", claimant="stalled")
    assert first is not None
    now += memory.VOICE_INTAKE_CLAIM_LEASE_S
    assert store.release_expired_voice_intake_claims() == 1
    fenced = store.voice_recovery_placement(session)
    assert fenced.turns == {"U"}
    assert len(fenced.retired_epochs) == 1
    store.accept_voice_intake(session, "V", _PCM, 16_000)
    with place_fenced_voice_work(session, fenced.retired_epochs):
        [selected] = store.claim_pending_voice_intakes(session, claimant="recovery-spare")
        assert selected.client_turn_id == "U"
        assert selected.claim_token is not None
        assert store.finish_voice_intake("U", "unheard", claim_token=selected.claim_token)
        assert store.claim_pending_voice_intakes(session, claimant="recovery-spare") == [], (
            "the scoped headless job took the unrelated newly eligible recording"
        )
        assert store.session_owes_voice_work(session) == frozenset(), "unrelated work prevented the scoped job from draining"
    [live] = store.claim_pending_voice_intakes(session, claimant="healthy-live")
    assert (live.client_turn_id, live.pcm, live.attempts) == ("V", _PCM, 1)


def test_a_real_worker_command_cannot_reopen_a_different_retirement_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setattr(lifecycle_seams, "SEAMS", lifecycle_seams.LifecycleSeams())
    store = MemoryStore(tmp_path)
    session = store.create_session()
    store.accept_voice_intake(session, "U", _PCM, 16_000)

    def expire(claimant: str) -> tuple[str, ...]:
        nonlocal now
        assert store.claim_voice_intake("U", claimant=claimant) is not None
        now += memory.VOICE_INTAKE_CLAIM_LEASE_S
        assert store.release_expired_voice_intake_claims() == 1
        epochs = store.voice_recovery_placement(session).retired_epochs
        assert len(epochs) == 1
        return epochs

    old = expire("former")
    received: list[str] = []
    selected: list[str] = []
    boot = uuid4().hex
    service = WorkerService(tmp_path / "unopened.sock", index=1, worker_count=1, boot_id=boot)
    envelope = ControlEnvelope(boot, 1, service.executor.envelope.incarnation)
    job = "recovery-foreign-epoch"

    async def inert_runner(claimant: str, addressed: str, account: str) -> None:
        assert (claimant, addressed, account) == (job, session, _ACCOUNT)
        received.append(claimant)
        selected.extend(
            intake.client_turn_id for intake in store.claim_pending_voice_intakes(addressed, claimant=claimant)
        )

    async def gateway(_authority: PromotionAuthority) -> PipecatVoiceGateway:
        return cast("PipecatVoiceGateway", SimpleNamespace(recover=inert_runner))

    async def exercise() -> None:
        host = WorkerHost(service.executor, gateway=gateway)
        host.install()
        header = envelope.stamped(
            "recover", account_id=_ACCOUNT,
            body={"slot": "1", "expect_v": 0, "session_id": session, "claimant": job, "fenced_epochs": list(old)},
            request_id="scope-witness", deadline_ms=round(1000 * SWEEP_EVERY_S), trace=None,
        )
        encode_frame(header, worker_count=1)
        command = host._recover(header)  # pyright: ignore[reportPrivateUsage]
        assert command.reply is not None
        assert command.reply.type == "accepted"
        assert command.body is not None
        assert expire("later-owner") != old
        await command.body()

    asyncio.run(exercise())
    assert received == [job], "worker never forwarded its actual accepted command to the inert runner"
    assert not selected, "an old wire fence authorized a different retirement epoch"
    [owned] = store.claim_pending_voice_intakes(session, claimant="current-live")
    assert (owned.client_turn_id, owned.pcm) == ("U", _PCM)


def test_the_fenced_canonical_answer_takes_its_whole_claimable_membership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    store = MemoryStore(tmp_path)
    session = store.create_session()

    store.accept_voice_intake(session, "U", _PCM, 16_000)
    intake = store.claim_voice_intake("U", claimant="U")
    assert intake is not None
    assert intake.claim_token is not None
    user, claims = recognize_answer_pair(
        store, session, "U", intake.claim_token, "J", _PCM,
        claimant="J", second_lease=2 * memory.VOICE_INTAKE_CLAIM_LEASE_S,
    )
    answer = store.commit_voice_reply(session, ["U", "J"], claims, "voice", "en", "canonical")
    assert answer.verdict == "won"
    joined = store.commit_answer(session, user, "voice", "en", "discard")
    assert joined.verdict == "lost"

    now += memory.VOICE_INTAKE_CLAIM_LEASE_S
    assert store.release_expired_voice_intake_claims() == 1
    assert store.release_voice_intake_claims_with_ids("J") == ("J",)
    work = store.voice_recovery_placement(session)
    assert work.turns == {"U", "J"}
    assert len(work.retired_epochs) == 1
    with place_fenced_voice_work(session, work.retired_epochs):
        assert store.session_owes_voice_work(session) == {"U", "J"}
        [claimed] = store.claim_pending_voice_replies(session, claimant="recovery-spare")
        assert (claimed.assistant_turn_id, claimed.client_turn_ids) == (answer.turn_id, ("U", "J"))


@pytest.mark.parametrize("stale", [False, True], ids=["earlier-boot", "live-lease"])
def test_startup_sweep_assigns_a_real_dispatcher_slot_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: bool,
) -> None:
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    store = MemoryStore(tmp_path)
    session = store.create_session()
    old_boot = store.next_boot_epoch()
    store.accept_voice_intake(session, "retained", _PCM, 16_000)
    claim = store.claim_voice_intake("retained", claimant="former")
    assert claim is not None
    former_token = claim.claim_token
    assert former_token is not None
    words = store.add_turn_once(
        session, "user", "voice", "en", "recorded", client_turn_id="retained",
        voice_intake_claim=former_token,
    )
    answer = store.commit_answer(
        session, words.turn_id, "voice", "en", "original", claims={"retained": former_token},
    )
    due = now + SWEEP_EVERY_S
    if stale:
        ack = store.record_voice_recovery_progress([
            RecoveryProgress("retained", former_token, "voice", 1, now, due),
        ])
        assert len(ack) == 1
    else:
        assert store.release_voice_intake_claims("former") == 1

    async def exercise() -> None:
        nonlocal now
        loop = asyncio.get_running_loop()
        scanned: asyncio.Queue[list[str]] = asyncio.Queue()
        assigned: asyncio.Queue[Intent] = asyncio.Queue()
        reads: list[str] = []
        placement_finished = asyncio.Event()
        place = SessionRecoveries._read  # pyright: ignore[reportPrivateUsage]

        def owing(since: datetime, after: str | None, limit: int) -> list[str]:
            page = store.sessions_owing_voice_work(since, after, limit)
            loop.call_soon_threadsafe(scanned.put_nowait, page)
            return page

        def owes(session_id: str) -> RecoveryPlacement:
            reads.append(session_id)
            return store.voice_recovery_placement(session_id)

        async def observed_placement(authority: SessionRecoveries, debt: _Recovery) -> None:
            await place(authority, debt)
            if debt.session == session:
                placement_finished.set()

        async def connected(_control: WorkerControl) -> None:
            pass

        def submitted(_control: WorkerControl, intent: Intent) -> asyncio.Future[Frame]:
            if intent.type == "recover":
                assigned.put_nowait(intent)
            reply: asyncio.Future[Frame] = loop.create_future()
            reply.set_result(Frame({"type": "accepted"}, b""))
            return reply

        monkeypatch.setattr(WorkerControl, "connect", connected)
        monkeypatch.setattr(WorkerControl, "submit", submitted)
        monkeypatch.setattr(SessionRecoveries, "_read", observed_placement)
        new_boot = store.next_boot_epoch()
        assert new_boot > old_boot
        main = WorkerDispatcher(
            worker_count=1, leases=LeaseClock(new_boot), ledger=PushLedger(lambda _: 0),
            resume_grace_s=0.0, release_claims=store.release_voice_intake_claims_with_ids,
            owes_work=owes, owing_sessions=owing, observe_work=store.voice_recovery_placements,
            close_attempts=lambda _: 0, finalizer=NoFinalizer(),
        )
        try:
            main.worker_warm(1, uuid4().hex, tmp_path / "unused.sock", uuid4().hex, said_warm=True)
            async with asyncio.timeout(_WITNESS_S):
                assert await scanned.get() == ([] if stale else [session])
                if stale:
                    assert assigned.empty()
                    assert store.live_voice_intake_claims([former_token]) == {former_token}
                    now = due + voice_commit_wait_s(memory.CONNECT_TIMEOUT_S)
                    assert await scanned.get() == [session]
            async with asyncio.timeout(_WITNESS_S):
                await placement_finished.wait()
            assert not assigned.empty(), "startup main never assigned the old reply"
            request = assigned.get_nowait()
            assert request.body["session_id"] == session
            assert session in reads, "startup bypassed the actual work read"
            claimant = request.body["claimant"]
            slot = request.body["slot"]
            assert isinstance(claimant, str)
            assert isinstance(slot, str)
            reserved = main._state.slot(SlotId(int(slot)))  # pyright: ignore[reportPrivateUsage]
            assert reserved is not None
            assert (reserved.pc_id, reserved.session, reserved.worker) == (claimant, session, 1)
            assert store.voice_reply_publications(session) == []

            # The inert worker boundary only acts on an observed, reserved assignment.
            [owned] = store.claim_pending_voice_replies(session, claimant=claimant)
            assert owned.assistant_turn_id == answer.turn_id
            assert store.claim_pending_voice_replies(session, claimant="returning-page") == []
            intake = store.voice_intake("retained")
            assert intake is not None
            assert intake.pcm == _PCM
            assert not store.finish_voice_intake("retained", "failed", claim_token=former_token)
            assert store.set_turn_audio(session, answer.turn_id, _PCM, voice_intake_claim=owned.claim_token)
            assert [item.assistant_turn_id for item in store.voice_reply_publications(session)] == [answer.turn_id]
            assert assigned.empty()
        finally:
            await main.close()

    asyncio.run(exercise())
