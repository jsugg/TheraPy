"""A finalizer whose lease is revoked writes no artifact (C2 LD20).

A start that commits to a session revokes the lease every finalizer of it read
when it began. Cancelling that finalizer does not stop it: a write already in
its executor thread keeps going, and one past its ownership check has nothing in
memory left to ask. So each artifact is fenced in the store on its own: the
distilled graph, the claims graduation proposes or defers, the title, the recap,
the closing summary, and the deletion of an empty session.

Here B commits in the instant after A's finalizer passes its ownership check,
and A's task is left to run on: the worst case the fence answers for, in which
every write A still makes has to land nowhere.
"""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import closing
from pathlib import Path
from typing import Literal

import pytest

from tests.utils.type_contracts import MetricCall
from therapy.acceptance import ScriptedLLM
from therapy.knowledge import distill as knowledge_distill
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore, finalizer
from therapy.memory.finalizer import (
    DistillationGenerator,
    SessionTurns,
    cancel_session_finalizer,
    finalize_owned_session,
    register_session_finalizer,
)
from therapy.memory.lease import LeaseClock
from therapy.observability.context import current_trace_context
from therapy.voice import floor, live

#: Far beyond one finalization with no model behind it.
_WITHIN_S = 10.0

#: Said by the owner, and what the scripted extraction makes graph nodes of.
_SAID = "Another late meeting and my energy is gone."
_SUMMARY = "A tiring week of late meetings."
_RECAP = "You named what late meetings cost you."
_TITLE = "Late meetings"

type _Judger = Callable[
    [Literal["node", "edge"], Mapping[str, object]], Awaitable[bool]
]


def _a_session_with_something_to_distill(store: MemoryStore, model: UserModel) -> str:
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", _SAID)
    assert model.add_observation(_SAID, session_id=session_id) is not None
    return session_id


def _artifacts(
    store: MemoryStore, model: UserModel, session_id: str
) -> dict[str, object]:
    session = store.session(session_id)
    assert session is not None
    return {
        "title": session["title"],
        "recap": session["recap"],
        "summary": session["summary"],
        "ended_at": session["ended_at"],
        "nodes": [node["statement"] for node in model.nodes()],
        "pending_observations": len(model.pending_observations(session_id)),
    }


def _distillation_states(data_dir: Path, session_id: str) -> list[str]:
    with closing(sqlite3.connect(data_dir / "therapy-v2.db")) as connection:
        rows = connection.execute(
            "SELECT state FROM distillation_runs WHERE session_id = ?", (session_id,)
        ).fetchall()
    return [str(row[0]) for row in rows]


def _session_outcomes(metric_calls: list[MetricCall]) -> list[str | None]:
    return [
        attrs.get("outcome")
        for name, _value, attrs in metric_calls
        if name == "therapy_session_finalizations_total"
        and attrs.get("artifact") == "session"
    ]


def _claims_ready_to_graduate(model: UserModel) -> None:
    """One node and one edge past the evidence floor, both awaiting judgment."""
    source = model.add_user_statement("thread", "Busy workdays.")
    target = model.add_user_statement("pattern", "Skips lunch.")
    assert source is not None
    assert target is not None
    for seen_in in ("earlier-a", "earlier-a", "earlier-b"):
        model.upsert_node("pattern", "Checks email early.", session_id=seen_in)
        model.upsert_edge(
            source,
            target,
            "triggers",
            statement="Busy workdays trigger skipped lunch.",
            session_id=seen_in,
        )


def _graph(model: UserModel) -> dict[str, object]:
    return {
        "nodes": [(node["id"], node["status"]) for node in model.nodes()],
        "edges": [(edge["id"], edge["status"]) for edge in model.edges()],
        "events": len(model.lifecycle_events()),
    }


def _scripted_models(
    monkeypatch: pytest.MonkeyPatch, *, judge: _Judger | None = None
) -> None:
    """The production path's generators, answering with no model behind them."""
    scripted = ScriptedLLM()
    real_artifacts = finalizer.generate_session_artifacts
    real_distill = knowledge_distill.distill_session

    async def summarize(_turns: SessionTurns) -> str:
        return _SUMMARY

    async def recap(_turns: SessionTurns) -> str | None:
        return _RECAP

    async def title(_turns: SessionTurns) -> str | None:
        return _TITLE

    async def artifacts(
        turns: SessionTurns,
        model: UserModel,
        session_id: str,
        *,
        distill: DistillationGenerator,
    ) -> object:
        return await real_artifacts(
            turns,
            model,
            session_id,
            summarize=summarize,
            distill=distill,
            recap=recap,
            title=title,
        )

    async def distill_scripted(
        model: UserModel,
        turns: SessionTurns,
        session_id: str,
        *,
        lease_g: int | None = None,
    ) -> knowledge_distill.DistillResult:
        return await real_distill(
            model,
            turns,
            session_id,
            extractor=scripted.extract,
            judger=judge or scripted.judge,
            lease_g=lease_g,
        )

    monkeypatch.setattr(finalizer, "generate_session_artifacts", artifacts)
    monkeypatch.setattr(knowledge_distill, "distill_session", distill_scripted)


#: The owners `_revoke` installs: `live` outlives a test.
_takers: list[tuple[str, object]] = []


@pytest.fixture(autouse=True)
def no_taker_left_holding_a_session() -> Iterator[None]:
    yield
    while _takers:
        live.release(*_takers.pop())


def _revoke(store: MemoryStore, session_id: str) -> None:
    """B's commit: the session takes a new lease, and B keeps the session."""
    assert store.commit_session_lease(
        session_id, LeaseClock(store.next_boot_epoch()).mint()
    )
    _takers.append((session_id, live.claim(session_id)))


def _revoked_past_the_ownership_check(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, session_id: str
) -> None:
    """B commits as the check returns: A is past it, holding the lease it read."""
    real_owns = live.owns

    def owns_then_revoked(checked_id: str, token: object) -> bool:
        owned = real_owns(checked_id, token)
        _revoke(store, session_id)
        return owned

    monkeypatch.setattr(live, "owns", owns_then_revoked)


def _finalize(
    store: MemoryStore, model: UserModel, session_id: str, *, test_mode: bool
) -> None:
    async def scenario() -> None:
        owner = live.claim(session_id)
        parent = current_trace_context()
        try:
            await asyncio.wait_for(
                finalize_owned_session(
                    session_id,
                    store=store,
                    user_model=model,
                    owner=owner,
                    test_mode=test_mode,
                    parent_trace_id=parent.trace_id,
                    parent_span_id=parent.span_id,
                ),
                _WITHIN_S,
            )
        finally:
            live.release(session_id, owner)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "test_mode", [False, True], ids=["production_path", "test_mode_path"]
)
def test_a_finalizer_revoked_past_its_ownership_check_writes_no_artifact(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    metric_calls: list[MetricCall],
    test_mode: bool,
) -> None:
    """Nothing A made lands, and the distillation stays B's to finish.

    The production path carries on to every write after a refused distillation,
    so it meets the graph, title, recap and closing fences in turn; the test-mode
    path stops at the first. A run is left running, not failed: a failed one is
    a write too, and it would be made under a lease that is no longer A's.
    """
    store, model = MemoryStore(), UserModel()
    session_id = _a_session_with_something_to_distill(store, model)
    if not test_mode:
        _scripted_models(monkeypatch)
    before = _artifacts(store, model, session_id)
    _revoked_past_the_ownership_check(monkeypatch, store, session_id)

    _finalize(store, model, session_id, test_mode=test_mode)

    after = _artifacts(store, model, session_id)
    states = _distillation_states(data_dir, session_id)
    outcomes = _session_outcomes(metric_calls)
    print(f"[revoked] after={after} states={states} outcomes={outcomes}")
    assert after == before
    assert states == ["running"]
    assert outcomes == ["lease_revoked"]


def test_a_finalizer_revoked_past_its_ownership_check_leaves_an_empty_session(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """An empty session is deleted by its finalizer, but not from under B."""
    del data_dir  # the fixture's isolation is its effect
    store, model = MemoryStore(), UserModel()
    session_id = store.create_session()
    _revoked_past_the_ownership_check(monkeypatch, store, session_id)

    _finalize(store, model, session_id, test_mode=True)

    exists = store.has_session(session_id)
    print(f"[revoked empty] exists={exists}")
    assert exists is True


@pytest.mark.parametrize(
    ("revoked_judging", "verdict"),
    [
        pytest.param("node", True, id="propose"),
        pytest.param("edge", True, id="propose_edge"),
        pytest.param("node", False, id="defer_proposal"),
    ],
)
def test_a_finalizer_revoked_mid_judgment_graduates_nothing(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    metric_calls: list[MetricCall],
    revoked_judging: Literal["node", "edge"],
    verdict: bool,
) -> None:
    """A's distillation landed; B commits while A waits on a judgment of a claim.

    The judgment comes back to a lease that is gone: neither its proposal nor its
    deferral is written, and nothing after it is, though A's task runs on. A claim
    judged before the revocation stays as A left it, since A still held the lease.
    """
    del data_dir  # the fixture's isolation is its effect
    store, model = MemoryStore(), UserModel()
    session_id = _a_session_with_something_to_distill(store, model)
    _claims_ready_to_graduate(model)
    at_revocation: list[dict[str, object]] = []

    async def judge_then_revoked(
        kind: Literal["node", "edge"], _claim: Mapping[str, object]
    ) -> bool:
        if kind == revoked_judging:
            _revoke(store, session_id)
            at_revocation.append(_graph(model))
        return verdict

    _scripted_models(monkeypatch, judge=judge_then_revoked)
    before = _artifacts(store, model, session_id)

    _finalize(store, model, session_id, test_mode=False)

    after = _artifacts(store, model, session_id)
    graph = _graph(model)
    outcomes = _session_outcomes(metric_calls)
    print(f"[mid-judgment] at_revocation={at_revocation} graph={graph} {outcomes}")
    assert [graph] == at_revocation
    assert {key: after[key] for key in ("title", "recap", "summary", "ended_at")} == {
        key: before[key] for key in ("title", "recap", "summary", "ended_at")
    }
    assert outcomes == ["lease_revoked"]


def test_a_finalizer_cancelled_mid_judgment_takes_its_judgment_with_it(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """B's commit cancels A while A waits on a judgment: the work below A ends too.

    Generation runs in a child task so the owner can interrupt it, and a parent
    cancelled over `asyncio.wait` leaves such a child running. It must be gone
    by the time A's task is, not left to come back and write.
    """
    del data_dir  # the fixture's isolation is its effect
    store, model = MemoryStore(), UserModel()
    session_id = _a_session_with_something_to_distill(store, model)
    _claims_ready_to_graduate(model)
    judgment_ended: list[str] = []

    async def scenario() -> list[str]:
        judging = asyncio.Event()

        async def judge_forever(
            _kind: Literal["node", "edge"], _claim: Mapping[str, object]
        ) -> bool:
            judging.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                judgment_ended.append("cancelled")
                raise
            return True

        _scripted_models(monkeypatch, judge=judge_forever)
        owner = live.claim(session_id)
        parent = current_trace_context()
        finalizing = register_session_finalizer(
            session_id,
            owner,
            finalize_owned_session(
                session_id,
                store=store,
                user_model=model,
                owner=owner,
                test_mode=False,
                parent_trace_id=parent.trace_id,
                parent_span_id=parent.span_id,
            ),
        )
        await asyncio.wait_for(judging.wait(), _WITHIN_S)
        assert cancel_session_finalizer(session_id)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(finalizing, _WITHIN_S)
        # Read as A's task ends: the child gets no further loop turn to finish in.
        return list(judgment_ended)

    ended_with_the_parent = asyncio.run(scenario())

    print(f"[cancelled] ended_with_the_parent={ended_with_the_parent}")
    assert ended_with_the_parent == ["cancelled"]


def test_an_older_commit_landing_late_takes_nothing_from_a_newer_one(
    data_dir: Path,
) -> None:
    """B's commit is overtaken by C's, and C's finalizer has closed the session.

    Run in the other order, B would hand the session a lease C's finalizer never
    held and reopen what it closed: open, with nobody left to close it.
    """
    del data_dir  # the fixture's isolation is its effect
    store = MemoryStore()
    session_id = store.create_session()
    leases = LeaseClock(store.next_boot_epoch())
    b, c = leases.mint(), leases.mint()
    assert store.commit_session_lease(session_id, c)
    assert store.end_session(session_id, _SUMMARY, lease_g=c)

    took_it = store.commit_session_lease(session_id, b)

    session = store.session(session_id)
    assert session is not None
    lease = store.session_lease(session_id)
    print(f"[overtaken] took_it={took_it} lease={lease} summary={session['summary']}")
    assert (took_it, lease, session["summary"]) == (False, c, _SUMMARY)
    assert session["ended_at"] is not None


def _stopping_never(
    started: asyncio.Event, acknowledged: asyncio.Event
) -> Callable[[SessionTurns], Awaitable[str]]:
    """Generation that outlives its cancellation, as on a stalled journal write."""

    async def summarize(_turns: SessionTurns) -> str:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await acknowledged.wait()
        return _SUMMARY

    return summarize


def _stalled_events(stream: io.StringIO) -> list[tuple[object, object]]:
    return [
        (record.get("outcome"), record.get("severity"))
        for record in (json.loads(line) for line in stream.getvalue().splitlines())
        if record.get("event.name") == "finalizer.work_outlived_cancellation"
    ]


def test_a_cancelled_finalizer_does_not_wait_on_work_that_will_not_stop(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO
) -> None:
    """Shutdown awaits a cancelled finalizer, so it must end, and end cancelled.

    Its writes are fenced, so waiting on its work is tidiness and not correctness:
    not worth a shutdown stuck behind a journal acknowledgement that never comes.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setattr(finalizer, "_WORK_DRAIN_S", 0.05, raising=False)

    async def scenario() -> tuple[bool, bool]:
        started, acknowledged = asyncio.Event(), asyncio.Event()
        finalizing = asyncio.create_task(
            finalizer.generate_session_artifacts(
                [],
                UserModel(),
                "cancelled-session",
                summarize=_stopping_never(started, acknowledged),
            )
        )
        await asyncio.wait_for(started.wait(), _WITHIN_S)
        finalizing.cancel()
        done, _ = await asyncio.wait({finalizing}, timeout=_WITHIN_S / 2)
        acknowledged.set()
        await asyncio.sleep(0)
        return bool(done), finalizing.cancelled()

    ended, cancelled = asyncio.run(scenario())

    stalled = _stalled_events(broad_log)
    print(f"[drain] ended={ended} cancelled={cancelled} stalled={stalled}")
    assert (ended, cancelled) == (True, True)
    assert stalled == [("timeout", "ERROR")]


def test_giving_way_to_the_owner_does_not_wait_on_work_that_will_not_stop(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO
) -> None:
    """The owner starts waiting mid-generation; that work is given up and redone.

    Stuck past its cancellation, it holds up only the housekeeping it belongs to:
    the next attempt starts regardless, once the owner is done.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setattr(finalizer, "_WORK_DRAIN_S", 0.05, raising=False)
    owner_waiting = [False]
    monkeypatch.setattr(floor, "owner_is_waiting", lambda: owner_waiting[0])
    attempts: list[int] = []

    async def scenario() -> str | None:
        started, acknowledged = asyncio.Event(), asyncio.Event()
        stuck = _stopping_never(started, acknowledged)

        async def summarize(turns: SessionTurns) -> str:
            attempts.append(len(attempts) + 1)
            return await stuck(turns) if len(attempts) == 1 else _SUMMARY

        async def no_text(_turns: SessionTurns) -> str | None:
            return None

        async def no_distillation(
            _model: UserModel, _turns: SessionTurns, _session_id: str
        ) -> knowledge_distill.DistillResult:
            return knowledge_distill.DistillResult(run_id="not-run")

        generating = asyncio.create_task(
            finalizer.generate_session_artifacts(
                [],
                UserModel(),
                "deferred-session",
                summarize=summarize,
                distill=no_distillation,
                recap=no_text,
                title=no_text,
            )
        )
        await asyncio.wait_for(started.wait(), _WITHIN_S)
        owner_waiting[0] = True
        # Several polls, and more than the drain: the work has been given up.
        await asyncio.sleep(0.5)
        owner_waiting[0] = False
        done, _ = await asyncio.wait({generating}, timeout=_WITHIN_S / 2)
        acknowledged.set()
        await asyncio.sleep(0)
        return generating.result().summary if done else None

    summary = asyncio.run(scenario())

    stalled = _stalled_events(broad_log)
    print(f"[deferred] summary={summary} attempts={attempts} stalled={stalled}")
    assert (summary, attempts) == (_SUMMARY, [1, 2])
    assert stalled == [("timeout", "ERROR")]


def test_a_finalizer_still_holding_its_lease_writes_every_artifact(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """The same finalization, unrevoked: everything refused above is really written."""
    store, model = MemoryStore(), UserModel()
    session_id = _a_session_with_something_to_distill(store, model)
    _scripted_models(monkeypatch)

    _finalize(store, model, session_id, test_mode=False)

    after = _artifacts(store, model, session_id)
    states = _distillation_states(data_dir, session_id)
    print(f"[held] after={after} states={states}")
    assert (after["title"], after["recap"], after["summary"]) == (
        _TITLE,
        _RECAP,
        _SUMMARY,
    )
    assert after["ended_at"] is not None
    assert after["nodes"], "the scripted distillation wrote no graph node"
    assert after["pending_observations"] == 0
    assert states == ["succeeded"]
