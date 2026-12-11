"""Guided schedules for the opt-in restore and reservation paths."""
import json
import pickle
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol, cast
from uuid import UUID, uuid5

import pytest

from tests.suites.unit import test_data_operations_explorer as explorer
from tests.suites.unit.data_operations_explorer import (
    Action,
    Connection,
    Edge,
    Outcome,
    Snapshot,
    Trace,
)
from tests.suites.unit.test_data_operations_explorer import ReservationRequest
from tests.suites.unit.test_data_operations_explorer import engine as engine
from therapy import data_operations as product
from therapy.voice.workers.boot_record import DataDirOwnership


class _Ticket(Protocol):
    key: str
    intent: dict[str, object]
    archive_state: str
    attempt: str | None
    committed: bool
    outcome: str | None


class _Shadow(Protocol):
    installation: str | None
    active: str | None
    phase: str
    epoch: int
    wall: float
    monotonic: float
    tickets: dict[str, _Ticket]
    reservations: dict[str, ReservationRequest]
    owner_events: list[tuple[str, str, int]]
    certificate: dict[str, object] | None


class _Explorer(Protocol):
    clean: Snapshot
    model: _Shadow
    root: Path
    store: product.DataOperations
    owner: DataDirOwnership | None
    ARCHIVE_BYTES: bytes
    occurrences: dict[tuple[tuple[str, str], str], object]
    observed: dict[str, object]

    def progress(self, snapshot: Snapshot, actions: Iterable[Action]) -> Snapshot: ...
    def step(self, snapshot: Snapshot, action: Action, *, cached: bool = True, trace: Trace | None = None) -> Edge: ...
    def restore(self, snapshot: Snapshot) -> None: ...
    def alphabet(self) -> tuple[Action, ...]: ...
    def actual(self, table: str) -> list[dict[str, object]]: ...
    def check(self, snapshot: Snapshot, edge: Edge | None = None) -> tuple[tuple[str, str], ...]: ...
    def I3_public_liveness(self, snapshot: Snapshot) -> Mapping[str, object]: ...
    def recovery_search(self, initial: Snapshot, *, cached: bool = True) -> Mapping[str, object]: ...
    def call(self, callback: Callable[[], object]) -> Outcome: ...
    def control(self) -> product.Control: ...
    def snapshot(self, path: tuple[Action, ...] = ()) -> Snapshot: ...
    def save(self, path: Path, roots: dict[str, Snapshot], frontier: list[Snapshot]) -> None: ...
    def load(self, path: Path, expected_names: tuple[str, ...]) -> tuple[dict[str, Snapshot], list[Snapshot]]: ...
    def roots(self) -> dict[str, Snapshot]: ...
    def capabilities(self) -> dict[str, bool]: ...


class _ExplorerModule(Protocol):
    canonical: Callable[[object], str]


class _AbortReceiving(Protocol):
    _abort_receiving: Callable[[product.DataOperations, Connection, product.Control, int, int], product.Control]


canonical = cast(_ExplorerModule, explorer).canonical


def opened(engine: _Explorer) -> Snapshot:
    return engine.progress(engine.clean, [Action("transition", "OPEN")])


def checked_step(engine: _Explorer, source: Snapshot, action: Action, *, exception: str | None = None) -> Edge:
    edge = engine.step(source, action, cached=False)
    assert edge.outcome.exception == exception, (action, edge.outcome)
    assert not edge.findings, edge.findings
    engine.restore(edge.successor)
    return edge


def test_nonce_saved_request_retry_mismatch_and_two_clients(engine: _Explorer) -> None:
    open_root = opened(engine)
    first = checked_step(engine, open_root, Action("issue_nonce", "export|all"))
    assert Action("issue_nonce", "export|all") in engine.alphabet()
    request = engine.model.reservations["A"]
    expected = str(uuid5(UUID(cast(str, engine.model.installation)), "reservation-v1:" + request.nonce))
    receipt = pickle.loads(cast(bytes, first.outcome.value))
    assert receipt.id == expected
    retry = checked_step(engine, first.successor, Action("issue_nonce", "retry"))
    assert retry.outcome == first.outcome
    assert retry.successor.files == first.successor.files
    for mode in ("changed_kind", "changed_intent"):
        refused = checked_step(engine, retry.successor, Action("issue_nonce", mode), exception="IntentConflict")
        assert refused.successor.files == retry.successor.files
        assert refused.successor.model == retry.successor.model
    other = checked_step(engine, retry.successor, Action("issue_nonce", "export|all", "B"))
    assert pickle.loads(cast(bytes, other.outcome.value)).id != expected
    assert len(engine.actual("data_operation_ids")) == len(engine.actual("data_issued_intents")) == 2


def test_nonce_restart_old_epoch_and_new_retry_failures(engine: _Explorer) -> None:
    first = checked_step(engine, opened(engine), Action("issue_nonce", "export|all"))
    frozen = checked_step(engine, first.successor, Action("freeze_nonce", "export|all", "B"))
    restarted = checked_step(engine, frozen.successor, Action("reboot", "normal"))
    retry = checked_step(engine, restarted.successor, Action("issue_nonce", "retry"))
    assert retry.outcome == first.outcome
    restored = engine.progress(retry.successor, [
        Action("transition", "OPEN"), Action("issue", "restore|all", "B"),
        Action("begin", requester="B"), Action("begin_checking"), Action("transition", "DRAINING"),
        Action("transition", "APPLYING"), Action("transaction", "success"),
        Action("recovery", "full"), Action("finish", "complete"),
    ])
    old = checked_step(engine, restored, Action("issue_nonce", "retry"))
    assert old.outcome == first.outcome
    assert restored.files == old.successor.files
    refused = checked_step(engine, old.successor, Action("issue_nonce", "retry", "B"), exception="IntentConflict")
    assert refused.successor.files == old.successor.files
    checked_step(engine, old.successor, Action("begin"), exception="IntentConflict")
    assert len(engine.actual("data_operation_ids")) == 2


def test_nonce_oracle_catches_a_different_successful_reply(engine: _Explorer, monkeypatch: pytest.MonkeyPatch) -> None:
    original = product.DataOperations.issue_reservation
    def wrong_key(store: product.DataOperations, **kwargs: Any) -> product.Receipt:
        receipt = original(store, **kwargs)
        return replace(receipt, id=str(UUID(int=1234567)))
    monkeypatch.setattr(product.DataOperations, "issue_reservation", wrong_key)
    edge = engine.step(opened(engine), Action("issue_nonce", "export|all"), cached=False)
    assert edge.outcome.exception is None
    assert ("R_NONCE", "reservation reply differs from the frozen request and receipt") in edge.findings


def receiving(engine: _Explorer) -> Snapshot:
    return engine.progress(opened(engine), [Action("issue", "restore|all"), Action("begin")])


def test_archive_staging_is_not_durable_acceptance(engine: _Explorer) -> None:
    start = receiving(engine)
    staged = checked_step(engine, start, Action("accept_restore", "stage_only"), exception="RuntimeError")
    ticket = engine.model.tickets[cast(str, engine.model.active)]
    assert ticket.archive_state == "staged"
    assert engine.model.phase == "RECEIVING"
    assert any(name.endswith(".part") for name, _ in staged.successor.files)
    rebooted = checked_step(engine, staged.successor, Action("crash_receiving"))
    assert engine.model.phase == "OPEN"
    assert engine.model.tickets[ticket.key].archive_state == "none"
    assert not any(name.startswith(".restore-") for name, _ in rebooted.successor.files)


def test_accepted_archive_attempt_is_derived_and_recovery_reopens(engine: _Explorer) -> None:
    accepted = checked_step(engine, receiving(engine), Action("accept_restore"))
    assert engine.model.phase == "CHECKING"
    assert engine.model.tickets[cast(str, engine.model.active)].archive_state == "accepted"
    assert Action("accept_restore") in engine.alphabet()
    assert Action("recover_owner") in engine.alphabet()
    first = pickle.loads(cast(bytes, accepted.outcome.value))
    expected = uuid5(UUID(first.installation_id), "accepted-restore-v1:" + canonical((
        first.installation_id, first.operation_id, first.active_epoch, first.main_boot_id, first.revision, "CHECKING",
    )))
    assert first.attempt_id == str(expected)
    restarted = checked_step(engine, accepted.successor, Action("reboot", "normal"))
    assert engine.model.tickets[first.operation_id].attempt != first.attempt_id
    resumed = checked_step(engine, restarted.successor, Action("recover_owner"))
    assert engine.model.phase == "DRAINING"
    done = checked_step(engine, resumed.successor, Action("recover_owner"))
    assert engine.model.phase == "OPEN"
    assert engine.model.epoch == 1
    assert engine.model.tickets[first.operation_id].committed
    assert engine.model.tickets[first.operation_id].outcome == "complete"
    assert engine.model.owner_events == [(first.operation_id, "saved archive", 1)]
    findings = engine.check(done.successor, done)
    assert not [finding for finding in findings if finding[0] in {"R_ARCHIVE", "R_ACCEPTED_ATTEMPT", "I1", "I7"}]


def test_archive_oracle_catches_wrong_attempt_return(engine: _Explorer, monkeypatch: pytest.MonkeyPatch) -> None:
    original = product.DataOperations.accept_restore
    def wrong_attempt(store: product.DataOperations, *args: Any, **kwargs: Any) -> product.Control:
        state = original(store, *args, **kwargs)
        return replace(state, attempt_id=str(UUID(int=1234567)))
    monkeypatch.setattr(product.DataOperations, "accept_restore", wrong_attempt)
    edge = engine.step(receiving(engine), Action("accept_restore"), cached=False)
    assert edge.outcome.exception is None
    assert ("R_ACCEPTED_ATTEMPT", "accepted restore returned an unexpected attempt") in edge.findings


@pytest.mark.parametrize("kind", ["restore", "export"])
@pytest.mark.parametrize("mode", ["all", "single"])
@pytest.mark.parametrize("requester", ["A", "B"])
def test_all_registered_receiving_deaths_release_directly(engine: _Explorer, kind: str, mode: str, requester: str) -> None:
    path = (Action("transition", "OPEN"), Action("issue", f"{kind}|{mode}", requester),
            Action("begin", requester=requester), Action("crash_receiving"))
    before = engine.progress(engine.clean, path[:-1])
    ticket = engine.model.tickets[cast(str, engine.model.active)]
    clock = engine.model.wall, engine.model.monotonic
    owner_before = list(engine.model.owner_events)
    died = checked_step(engine, before, path[-1])
    assert engine.model.phase == "OPEN"
    assert (engine.model.wall, engine.model.monotonic) == clock
    assert engine.model.owner_events == owner_before
    assert not [item for item in engine.check(died.successor, died) if item[0] in {"I1", "I6", "I7", "R_RECEIVING_EXIT"}]
    assert engine.model.epoch == ticket.intent["epoch"]
    assert engine.model.tickets[ticket.key].outcome == "not_applied"
    assert not any("phase='CHECKING'" in sql or "phase='DRAINING'" in sql for sql in died.trace)
    new_key = checked_step(engine, died.successor, Action("issue", "export|all", "B"))
    checked_step(engine, new_key.successor, Action("begin", requester="B"))


def test_source_less_legacy_resolving_is_the_retained_witness(engine: _Explorer) -> None:
    source = engine.progress(receiving(engine), [
        Action("begin_checking"), Action("transition", "DRAINING"), Action("transition", "RESOLVING"),
    ])
    assert engine.model.tickets[cast(str, engine.model.active)].archive_state == "none"
    refused = checked_step(engine, source, Action("recover_owner"), exception="SourceUnavailable")
    assert refused.successor.files == source.files
    assert engine.I3_public_liveness(refused.successor)["verdict"] == "closed_recovery_policy"
    assert any(json.loads(context) == {
        "phase": "RESOLVING", "committed": False, "source": "legacy_source_less",
    } for finding, context in engine.occurrences if finding[0] == "I3")


def test_accepted_restore_with_archive_resumes_from_resolving_after_busy_lease(engine: _Explorer) -> None:
    accepted = checked_step(engine, receiving(engine), Action("accept_restore"))
    draining = checked_step(engine, accepted.successor, Action("recover_owner"))
    held = engine.progress(draining.successor, [Action("hold", "yes"), Action("clock", "advance")])
    resolving = checked_step(engine, held, Action("recover_owner"))
    assert engine.model.phase == "RESOLVING"
    assert not engine.model.owner_events
    assert engine.recovery_search(resolving.successor, cached=False)["verdict"] == "reachable"


def test_residual_accepted_archive_loss_plus_uuid4_attempt_is_indistinguishable(engine: _Explorer) -> None:
    accepted = checked_step(engine, receiving(engine), Action("accept_restore"))
    draining = checked_step(engine, accepted.successor, Action("recover_owner"))
    key = cast(str, engine.model.active)
    missing = checked_step(engine, draining.successor, Action("archive_fault", "missing"))
    refused = checked_step(engine, missing.successor, Action("recover_owner"), exception="SourceUnavailable")
    assert refused.successor.files == missing.successor.files
    still_accepted = checked_step(engine, missing.successor, Action("transition", "APPLYING"), exception="StateConflict")
    assert still_accepted.successor.files == missing.successor.files
    checked_step(engine, draining.successor, Action("archive_fault", "uuid4"))
    assert engine.call(engine.store.read).exception == "ControlDamaged"

    both = checked_step(engine, missing.successor, Action("archive_fault", "uuid4"))
    reboot = engine.step(both.successor, Action("reboot", "normal"), cached=False)
    assert reboot.outcome.exception is None
    attempt_fault = ("R_ACCEPTED_ATTEMPT", "accepted restore returned an unexpected attempt")
    assert attempt_fault in reboot.findings
    held = engine.progress(reboot.successor, [Action("hold", "yes")])
    unapplied = checked_step(engine, held, Action("recover_owner"), exception="SourceUnavailable")
    applying = engine.step(unapplied.successor, Action("transition", "APPLYING"), cached=False)
    assert applying.outcome.exception is None
    assert attempt_fault in applying.findings
    committed = engine.step(applying.successor, Action("transaction", "success"), cached=False)
    assert committed.outcome.exception is None
    assert ("R_ARCHIVE", "accepted restore committed outside elected recovery") in committed.findings
    engine.restore(committed.successor)
    assert engine.store.lookup(key).committed_epoch == 1
    assert engine.model.owner_events == [(key, "changed", 1)]


@pytest.mark.parametrize("side", ["before", "after"])
def test_accepted_archive_survives_only_the_committed_process_cut(engine: _Explorer, side: str) -> None:
    import multiprocessing
    import signal

    from tests.suites.unit import data_operations_explorer as helpers
    from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

    receiving_root = receiving(engine)
    action = Action("accept_restore")
    planned = checked_step(engine, receiving_root, action)
    key = cast(str, engine.model.active)
    cut = [ordinal for ordinal, kind, _ in planned.boundaries if kind == "commit"][-1]
    engine.restore(receiving_root)
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=cast(Callable[..., None], cast(Any, helpers).crash_worker), args=(engine.root, receiving_root, action, cut, side, child))
    cast(DataDirOwnership, engine.owner).release()
    try:
        worker.start()
        child.close()
        assert parent.poll(15), (cut, side)
        assert parent.recv()[:3] == ("boundary", cut, side)
        worker.kill()
        worker.join(5)
        assert worker.exitcode == -signal.SIGKILL
    finally:
        if worker.pid is not None and worker.is_alive():
            worker.kill()
            worker.join(5)
        parent.close()
        engine.owner = DataDirOwnership.take(ownership_lock(engine.root / "voice-workers.json"))
        assert engine.owner is not None

    # The rename preceded either cut. Only COMMIT makes it an accepted restore.
    assert (engine.root / f".restore-{key}.json").read_bytes() == engine.ARCHIVE_BYTES
    assert engine.control().phase == ("RECEIVING" if side == "before" else "CHECKING")
    prediction = receiving_root if side == "before" else planned.successor
    engine.model = pickle.loads(prediction.model)
    observed = engine.snapshot(prediction.path)
    rebooted = checked_step(engine, observed, Action("reboot", "normal"))
    if side == "before":
        assert engine.model.phase == "OPEN"
        assert engine.model.tickets[key].outcome == "not_applied"
        assert not any(name.startswith(".restore-") for name, _ in rebooted.successor.files)
    else:
        assert engine.model.phase == "CHECKING"
        assert engine.model.tickets[key].archive_state == "accepted"
        assert engine.recovery_search(rebooted.successor, cached=False)["verdict"] == "reachable"


def test_receiving_death_oracle_catches_a_stage_clock_read(engine: _Explorer, monkeypatch: pytest.MonkeyPatch) -> None:
    original = cast(_AbortReceiving, product.DataOperations)._abort_receiving  # pyright: ignore[reportPrivateUsage]
    def with_clock(store: product.DataOperations, *args: *tuple[Connection, product.Control, int, int]) -> product.Control:
        store.clock()
        return original(store, *args)
    monkeypatch.setattr(product.DataOperations, "_abort_receiving", with_clock)
    edge = engine.step(receiving(engine), Action("crash_receiving"), cached=False)
    assert edge.outcome.exception is None
    assert ("R_RECEIVING_EXIT", "direct receiving abort sampled the stage clock") in edge.findings


def test_checkpoint_compares_the_integrated_recovery_domain(engine: _Explorer, tmp_path: Path) -> None:
    checkpoint = tmp_path / "received.chk"
    roots = {"open": opened(engine)}
    engine.save(checkpoint, roots, [])
    assert engine.load(checkpoint, tuple(roots)) == (roots, [])


def test_integrated_checkpoint_loads_with_a_different_python_hash_seed(engine: _Explorer, tmp_path: Path) -> None:
    import multiprocessing
    import os
    import sys

    path = tmp_path / "cross-process.chk"
    engine.save(path, {"open": opened(engine)}, [])
    snippet = """from pathlib import Path
import sys
from tests.suites.unit.test_data_operations_explorer import Explorer
engine = Explorer(Path(sys.argv[1]))
try:
    roots, frontier = engine.load(Path(sys.argv[2]), ("open",))
    engine.restore(roots["open"])
    assert engine.control().phase == "OPEN" and not frontier
finally:
    engine.close()
"""
    context = multiprocessing.get_context("spawn")
    for seed in ("5", "31"):
        args = [sys.executable, "-c", snippet, str(tmp_path / seed), str(path)]
        worker = context.Process(target=os.execve, args=(sys.executable, args, dict(os.environ, PYTHONHASHSEED=seed)))
        try:
            worker.start()
            worker.join(30)
            assert worker.exitcode == 0, (seed, worker.exitcode)
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join(5)


def test_checkpoint_rejects_reordering_the_resident_recovery_table(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.suites.unit.data_operations_explorer import ControllerCode

    original = product._RECOVERY_APPLY_CALLERS  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(product, "_RECOVERY_APPLY_CALLERS", dict(reversed(tuple(original.items()))))
    with pytest.raises(ValueError, match="Incompatible resident controller and compiled source"):
        ControllerCode(product).verified()


@pytest.mark.parametrize("case", ["mismatch", "filter", "two_generators", "computed_container", "call"])
def test_checkpoint_rejects_nonliteral_recovery_domains(engine: _Explorer, case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from tests.suites.unit.data_operations_explorer import ControllerCode

    seen: list[tuple[object, ...]] = []
    def checkpoint_probe(*args: object) -> tuple[str, ...]:
        seen.append(args)
        return ("restore",)

    original = Path(product.__file__).read_text()
    generator = '(kind, "RESOLVING", "APPLYING"): "recover_owner" for kind in _KINDS'
    variants = {
        "mismatch": generator.replace('"recover_owner"', '"wrong_owner"'),
        "filter": generator + " if True",
        "two_generators": generator + " for unused in _KINDS",
        "computed_container": generator.replace("_KINDS", "checkpoint_probe()"),
        "call": generator.replace('"recover_owner"', "checkpoint_probe(kind)"),
    }
    assert original.count(generator) == 1
    source = tmp_path / "data_operations.py"
    source.write_text(original.replace(generator, variants[case]))
    monkeypatch.setattr(product, "__file__", str(source))
    monkeypatch.setattr(product, "checkpoint_probe", checkpoint_probe, raising=False)
    reason = "Incompatible resident controller and compiled source" if case == "mismatch" else "Unclassifiable controller static domain"
    with pytest.raises(ValueError, match=reason):
        ControllerCode(product).verified()
    assert seen == []


def test_recover_owner_records_observed_certificate_on_committed_completion(engine: _Explorer) -> None:
    committed = engine.roots()["committed"]
    recovered = checked_step(engine, committed, Action("recover_owner"))
    assert engine.model.phase == "OPEN"
    assert engine.model.certificate is not None
    assert not [finding for finding in engine.check(recovered.successor, recovered) if finding[0] == "I2"]
    absent = engine.progress(committed, [Action("verifier", "store:absent")])
    unattested = checked_step(engine, absent, Action("recover_owner"), exception="StateConflict")
    assert engine.model.certificate is None
    assert not [finding for finding in engine.check(unattested.successor, unattested) if finding[0] == "I2"]


@pytest.mark.parametrize(("cut_index", "ready"), [
    pytest.param(-2, False, id="before-evidence-commit"),
    pytest.param(-1, True, id="before-finish-commit"),
])
def test_recover_owner_certificate_follows_evidence_commit(engine: _Explorer, cut_index: int, ready: bool) -> None:
    committed = engine.roots()["committed"]
    action = Action("recover_owner")
    planned = checked_step(engine, committed, action)
    cut = [ordinal for ordinal, kind, _ in planned.boundaries if kind == "commit"][cut_index]

    failed = engine.step(committed, action, cached=False, trace=Trace(cut=cut, side="before"))
    assert failed.outcome.exception == "StatementFault"
    expected_certificate = dict(cast(Mapping[str, object], engine.observed["store"]), workers=engine.observed["workers"]) if ready else None
    assert not [finding for finding in engine.check(failed.successor, failed) if finding[0] == "I2"]
    assert engine.control().phase == engine.model.phase == "RELOADING"
    assert engine.capabilities() == {"text": ready, "voice": ready}
    assert engine.model.certificate == expected_certificate
