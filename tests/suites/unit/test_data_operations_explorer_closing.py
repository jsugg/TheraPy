from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from tests.suites.unit import test_data_operations_explorer as X
from tests.suites.unit import test_data_operations_explorer_review as review
from tests.suites.unit.data_operations_explorer import Action as A
from tests.suites.unit.data_operations_explorer import Edge, Snapshot


@pytest.fixture
def world(tmp_path: Path) -> Iterator[X.Explorer]:
    engine = X.Explorer(tmp_path / "world")
    try:
        yield engine
    finally:
        engine.close()


def test_r68c_A1_repair_and_removal_leave_the_negative_control_usable(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    review.repair_missing_incarnation(monkeypatch)
    monkeypatch.setattr(review, "repair_missing_incarnation", lambda patch: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(X, "KNOWN_FINDINGS", tuple(entry for entry in X.KNOWN_FINDINGS if entry["id"] != "accepted-incarnation"))
    review.test_stock_gate_rejects_repair_with_a_stale_known_entry(world, monkeypatch)


@pytest.mark.parametrize(("repaired", "removed", "failure"), [
    (True, True, None),
    (False, True, "Unclassified invariant violations"),
    (True, False, "Listed finding no longer occurs"),
])
def test_r68c_A1_reviewers_repair_has_all_three_gate_directions(world: Any, monkeypatch: pytest.MonkeyPatch, repaired: bool, removed: bool, failure: str | None) -> None:
    entry = review.fixture_registry(world, monkeypatch, defective=not repaired)
    world.replay_entry(entry)
    if removed:
        monkeypatch.setattr(X, "KNOWN_FINDINGS", ())
    if failure is None:
        world.assert_registry()
    else:
        with pytest.raises(AssertionError, match=failure):
            world.assert_registry()


def install_registry_stimulus(world: Any, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    if case == "collision":
        original = world.bundle
        def submitted(variant: str) -> Any:
            bundle = original(variant)
            if variant == "owed" and world.model.active and world.model.tickets[world.model.active].kind == "restore":
                bundle["accepted_work"]["input-a"]["state"] = "review-only-invalid-disposition"
            return bundle
        monkeypatch.setattr(world, "bundle", submitted)
    else:
        original = world.actual
        def observed(table: str) -> Any:
            rows = original(table)
            ticket = world.model.tickets.get(world.model.active)
            if table == "data_control" and ticket and ticket.committed and ticket.bundle:
                if any("source_incarnation" not in item for item in ticket.bundle["accepted_work"].values()):
                    return [dict(row, evidence_generation="independent simulated mismatch") for row in rows]
            return rows
        monkeypatch.setattr(world, "actual", observed)


@pytest.mark.parametrize("case", ["collision", "other_invariant"])
def test_r68c_B3_different_minimal_cause_cannot_match_an_entry(world: Any, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    entry = next(entry for entry in X.KNOWN_FINDINGS if entry["id"] == "accepted-incarnation")
    path = [A(**action) for action in entry["sequence"]]
    finding = tuple(entry["finding"])
    if case == "collision":
        path[-1] = A("transaction", "owed")
    else:
        finding = ("I2", "durable readiness generation differs from the observed revocation")
    assert finding not in world.replay(path)[1]
    install_registry_stimulus(world, monkeypatch, case)
    assert finding in world.replay(path)[1]
    assert all(finding not in world.replay(path[:index]+path[index+1:])[1] for index in range(len(path)))
    world.occurrences.clear()
    world.replay(path)
    with pytest.raises(AssertionError, match="Unclassified invariant violations"):
        world.assert_registry()


def test_r68c_B2_a_repaired_secondary_must_expire_its_permission(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    item = next(entry for entry in X.KNOWN_FINDINGS if entry["id"] == "new-data_operations-cleanup_attempts")
    source = world.seed("CHECKING", kind="delete")
    target = ["data_operations", world.model.active, "cleanup_attempts", "{"]
    cell = next(row for row in world.I8_field_damage(source, only=target) if row.get("value") == "{")
    assert cell["violation"]
    assert cell["context"] in item["contexts"]
    assert cell["context"] != item["context"]
    world.occurrences.clear()
    original = X.product.DataOperations._validate_detail  # pyright: ignore[reportPrivateUsage]
    def checked(store: Any, control: Any, detail: Any, receipt: Any) -> None:
        original(store, control, detail, receipt)
        if detail["cleanup_attempts"] == "{":
            raise ValueError("invalid counter")
    monkeypatch.setattr(X.product.DataOperations, "_validate_detail", checked)
    fresh = next(row for row in world.I8_field_damage(source, only=target) if row.get("value") == "{")
    assert not fresh.get("violation")
    assert fresh["integrity"] == "ControlDamaged"
    with pytest.raises(AssertionError, match="Listed secondary no longer occurs"):
        world.assert_registry()


@pytest.mark.parametrize("root_name", ["clean", "checking", "applying", "committed", "certified_open", "two_generations", "canonical_checking", "two_requesters"])
def test_shadow_string_sharing_does_not_change_replayed_edges(world: Any, root_name: str) -> None:
    import pickle
    source = world.roots()[root_name]
    for action in world.alphabet():
        ordinary = world.step(source, action, cached=False)
        restored = world.step(pickle.loads(pickle.dumps(source)), pickle.loads(pickle.dumps(action)), cached=False)
        assert restored == ordinary, (root_name, action)



def observed_receiving_death(world: Any, source: Snapshot) -> tuple[Edge, dict[str, Any]]:
    from dataclasses import replace

    from tests.suites.unit.data_operations_explorer import kill_receiving_holder
    from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock
    world.restore(source)
    world.owner.release()
    try:
        report = kill_receiving_holder(world.root, world.model.active)
    finally:
        world.owner = DataDirOwnership.take(ownership_lock(world.root / "voice-workers.json"))
        assert world.owner is not None
    world.model.observed_receiving_death = True
    before = world.snapshot(source.path)
    restarted = world.step(before, A("reboot", "normal"), cached=False)
    assert restarted.outcome.exception is None
    recorded = replace(restarted.successor, path=source.path+(A("crash_receiving"),))
    return replace(restarted, successor=recorded), report


@pytest.mark.parametrize("kind", ["restore", "export"])
@pytest.mark.parametrize("mode", ["all", "single"])
@pytest.mark.parametrize("actor", ["A", "B"])
def test_receiving_death_requires_a_direct_exit(world: Any, kind: str, mode: str, actor: str) -> None:
    source = world.progress(world.clean, [A("transition", "OPEN"), A("issue", kind+"|"+mode, actor), A("begin", requester=actor)])
    edge, report = observed_receiving_death(world, source)
    assert report["exitcode"] == -9
    assert world.model.wall == 100.0
    assert world.model.monotonic == 100.0
    findings = world.check(edge.successor, edge)
    fault = ("R_RECEIVING_EXIT", "observed RECEIVING death has no direct elected exit")
    assert world.store.read().phase == "OPEN", "Dead upload still owns admission"
    assert fault not in findings
    accepted = world.progress(edge.successor, [A("issue", "export|all", "B"), A("begin", requester="B")])
    world.restore(accepted)
    assert world.control().phase == "RECEIVING"


def disable_receiving_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise X.product.StateConflict("This fixture has no direct receiving abort")
    monkeypatch.setattr(X.product.DataOperations, "_abort_receiving", lambda store, writer, state, *fds: state)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(X.product.DataOperations, "abort_receiving", refuse)


@pytest.mark.parametrize(("repaired", "removed", "failure"), [
    (True, True, None),
    (False, True, "Unclassified invariant violations"),
    (True, False, "Listed finding no longer occurs"),
])
def test_receiving_exit_registry_directions(world: Any, monkeypatch: pytest.MonkeyPatch, repaired: bool, removed: bool, failure: str | None) -> None:
    from dataclasses import asdict

    path = (A("transition", "OPEN"), A("issue", "export|all"), A("begin"), A("crash_receiving"))
    sequence = [asdict(action) for action in path]
    entry: dict[str, Any] = dict(id="fixture-receiving-exit", classification="N", review="unreviewed",
        finding=["R_RECEIVING_EXIT", "observed RECEIVING death has no direct elected exit"],
        sequence=sequence, equivalence={"witnesses": [sequence]},
        context=dict(phase="RECEIVING", committed=False, observed_receiving_death=True))
    admission = next(item for item in X.KNOWN_FINDINGS if item["id"] == "admission")
    monkeypatch.setattr(X, "KNOWN_FINDINGS", (admission,) if removed else (admission, entry))
    if not repaired:
        disable_receiving_abort(monkeypatch)
    world.replay_entry(entry)
    if failure is None:
        assert not world.occurrences.keys() & {(tuple(entry["finding"]), X.canonical(entry["context"]))}
        world.assert_registry(validate_entries=False)
    else:
        with pytest.raises(AssertionError, match=failure):
            world.assert_registry()


def test_receiving_exit_does_not_credit_the_checking_workaround(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    disable_receiving_abort(monkeypatch)
    source = world.progress(world.clean, [A("transition", "OPEN"), A("issue", "export|all"), A("begin")])
    edge, report = observed_receiving_death(world, source)
    assert report["exitcode"] == -9
    fault = ("R_RECEIVING_EXIT", "observed RECEIVING death has no direct elected exit")
    assert fault in world.check(edge.successor, edge)
    workaround = world.recovery_search(edge.successor, cached=False)
    assert workaround["verdict"] == "reachable"
    assert A("begin_checking") in workaround["path"]
    monkeypatch.setattr(world, "direct_receiving_exit", lambda snapshot: world.recovery_search(snapshot, cached=False))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    assert fault not in world.check(edge.successor, edge)


def checking_contradiction(world: Any, monkeypatch: pytest.MonkeyPatch, *, absent_worker: bool = False) -> tuple[Any, A]:
    entry = next(item for item in X.KNOWN_FINDINGS if item["id"] == "checking-ack-stage")
    actions = [A(**item) for item in entry["sequence"]]
    parent, _ = world.replay(actions[:-1])
    if absent_worker:
        parent = world.progress(parent, [A("verifier", "worker:absent")])
    original = X.product.DataOperations._validate_detail  # pyright: ignore[reportPrivateUsage]
    def checked(store: Any, control: Any, detail: Any, receipt: Any) -> None:
        original(store, control, detail, receipt)
        if detail["phase"] == "CHECKING" and detail["backup_receipt_json"] is not None:
            raise ValueError("review contradictory state")
    monkeypatch.setattr(X.product.DataOperations, "_validate_detail", checked)
    return parent, actions[-1]


def test_r68c_C1_default_issue_escape_is_not_all_refused(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    parent, damage = checking_contradiction(world, monkeypatch)
    world.restore(parent)
    assert world.call(world.store.issue_id).exception is None
    original = X.product.DataOperations.issue_id
    def issue(store: Any, **kwargs: Any) -> Any:
        return "review-success-without-write" if not kwargs else original(store, **kwargs)
    monkeypatch.setattr(X.product.DataOperations, "issue_id", issue)
    publics = {name for name, _ in inspect.getmembers(X.product.DataOperations, inspect.isfunction) if not name.startswith("_")}
    audit: dict[A, list[str]]
    stack: list[A]
    audit, stack = {}, []
    for name in sorted(publics):
        method = getattr(X.product.DataOperations, name)
        def tracked(store: Any, *args: Any, _method: Callable[..., Any] = method, _name: str = name, **kwargs: Any) -> Any:
            if stack:
                audit[stack[-1]].append(_name)
            return _method(store, *args, **kwargs)
        monkeypatch.setattr(X.product.DataOperations, name, tracked)
    invoke = world.refusal_request
    def tracked_request(action: A, *args: Any) -> Any:
        assert action not in audit
        audit[action] = []
        stack.append(action)
        try:
            return invoke(action, *args)
        finally:
            stack.pop()
    monkeypatch.setattr(world, "refusal_request", tracked_request)
    edge = world.step(parent, damage, cached=False)
    world.check(edge.successor, edge)
    report = world.refusal_reports[-1]
    assert not report["all_refused"], "The supported default issue call escaped the refusal inventory"
    assert {calls[0] for calls in audit.values() if calls} == publics - {"inspect_status"}
    assert all(audit.values())
    assert set(audit) == {action for action in world.alphabet()
        if action.name not in {"clock", "verifier", "offline", "hold", "replace_target", "inspect_status", "freeze_nonce"}} | {
            A("issue_default", form) for form in ("", "null_kind", "null_intent", "null_both",
                "intent:all", "intent:single", "unbound:all", "unbound:single")
        } | {A("issue_default", prefix+kind) for kind in X.KINDS for prefix in ("kind:", "kind_null:")}
    assert audit[A("issue_default")][0] == "issue_id"
    assert any(probe["action"]["name"] == "issue_default" and not probe["safe"] for probe in report["probes"])
    nonces = [action for action in world.alphabet() if action.name == "freeze_nonce"]
    assert nonces
    for action in nonces:
        world.restore(parent)
        audit[action] = []
        stack.append(action)
        try:
            outcome = world.call(lambda action=action: world.invoke(action))
        finally:
            stack.pop()
        assert audit[action] == [], f"{action} called the product: {audit[action]}"
        assert outcome.exception is None
    with pytest.raises(AssertionError, match="R_STAGE"):
        world.assert_registry(validate_entries=False)


def test_r68c_C1_recovery_keeps_the_ordinary_zero_proof_payload(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    parent, damage = checking_contradiction(world, monkeypatch, absent_worker=True)
    payload: list[dict[str, Any]] = []
    original = X.product.DataOperations.record_recovery
    def capture(store: Any, expected: Any, **kwargs: Any) -> Any:
        payload.append(dict(worker_proofs=kwargs["worker_proofs"], external_work=kwargs["external_work"]))
        return original(store, expected, **kwargs)
    monkeypatch.setattr(X.product.DataOperations, "record_recovery", capture)
    world.step(parent, A("recovery", "full"), cached=False)
    normal = payload[0]
    assert normal["worker_proofs"] == ()
    damaged = world.step(parent, damage, cached=False)
    proof_counts: list[int] = []
    def observation(store: Any, expected: Any, **kwargs: Any) -> Any:
        proof_counts.append(len(kwargs["worker_proofs"]))
        if not kwargs["worker_proofs"]:
            return expected
        return original(store, expected, **kwargs)
    monkeypatch.setattr(X.product.DataOperations, "record_recovery", observation)
    world.check(damaged.successor, damaged)
    report = world.refusal_reports[-1]
    world.restore(damaged.successor)
    frozen = world.model.fault_control
    assert world.call(lambda: world.store.record_recovery(frozen, ownership=world.owner, **normal)).exception is None
    assert not report["all_refused"], "The ordinary zero-proof recovery request escaped the refusal inventory"
    assert len(proof_counts) == 25
    assert set(proof_counts) == {0}
    with pytest.raises(AssertionError, match="R_STAGE"):
        world.assert_registry(validate_entries=False)


@pytest.mark.parametrize("absent", [False, True])
def test_recovery_refusal_probe_preserves_healthy_request_bytes(world: Any, monkeypatch: pytest.MonkeyPatch, absent: bool) -> None:
    source = world.seed("RELOADING", kind="export", variant="pending")
    if absent:
        source = world.progress(source, [A("verifier", "worker:absent")])
    world.restore(source)
    expected = world.control()
    payloads: list[str] = []
    original = X.product.DataOperations.record_recovery
    def capture(store: Any, control: Any, **kwargs: Any) -> Any:
        payloads.append(X.canonical(dict(worker_proofs=kwargs["worker_proofs"], external_work=kwargs["external_work"])))
        return original(store, control, **kwargs)
    monkeypatch.setattr(X.product.DataOperations, "record_recovery", capture)
    edge = world.step(source, A("recovery", "full"), cached=False)
    assert edge.outcome.exception is None
    world.restore(source)
    world.model.proof_generation += 1
    callback_entered: list[object] = []
    outcome = world.call(lambda: world.refusal_request(A("recovery", "full"), world.store, expected, callback_entered))
    assert outcome.exception is None
    assert payloads[0] == payloads[1]
    assert not callback_entered


@pytest.mark.parametrize("case", ["typed_damage_healthy", "copied_reason_healthy"])
def test_r68c_C2_a_healthy_issue_cannot_borrow_a_refusal_reason(world: Any, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    def synthetic(store: Any, **kwargs: Any) -> None:
        if case == "typed_damage_healthy":
            raise X.product.ControlDamaged("injected before control validation")
        raise X.product.IntentConflict("Unsupported intent policy version")
    monkeypatch.setattr(X.product.DataOperations, "issue_id", synthetic)
    edge = world.step(world.clean, A("issue", "export|all"), cached=False)
    world.check(edge.successor, edge)
    assert ("R_ISSUE_REFUSAL", "unattributed refusal") in edge.findings
    with pytest.raises(AssertionError, match="Unclassified invariant violations"):
        world.assert_registry(validate_entries=False)


def test_r68c_C2_stock_gate_rejects_the_typed_issue_stimulus(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    original = X.product.DataOperations.issue_id
    def issue(store: Any, **kwargs: Any) -> Any:
        if kwargs.get("kind") == "maintenance":
            raise X.product.ControlDamaged("independent refusal before validation")
        return original(store, **kwargs)
    monkeypatch.setattr(X.product.DataOperations, "issue_id", issue)
    with pytest.raises(AssertionError, match="Unclassified invariant violations.*R_ISSUE_REFUSAL"):
        X.test_declared_root_exhausts_depth_one_with_all_invariants(world, "clean")


def test_r68c_C2_refusal_preserves_shadow_types_as_well_as_values(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import pickle
    def refuse(store: Any, **kwargs: Any) -> None:
        assert type(world.model.proof_generation) is int
        assert world.model.proof_generation == 0
        world.model.proof_generation = False
        raise X.product.ControlDamaged("typed refusal")
    monkeypatch.setattr(X.product.DataOperations, "issue_id", refuse)
    edge = world.step(world.clean, A("issue", "export|all"), cached=False)
    assert world.clean.model != edge.successor.model
    assert type(pickle.loads(edge.successor.model).proof_generation) is bool
    assert ("R_ISSUE_REFUSAL", "refused issue changed guarded state") in edge.findings


@pytest.mark.parametrize("counter", ["float", "two"])
def test_refusal_entropy_exception_allows_only_one_integer_allocation(world: Any, monkeypatch: pytest.MonkeyPatch, counter: str) -> None:
    def refuse(store: Any, **kwargs: Any) -> None:
        world.model.next_uuid = float(world.model.next_uuid+1) if counter == "float" else world.model.next_uuid+2
        raise X.product.ControlDamaged("typed refusal")
    monkeypatch.setattr(X.product.DataOperations, "issue_id", refuse)
    edge = world.step(world.clean, A("issue", "export|all"), cached=False)
    assert ("R_ISSUE_REFUSAL", "refused issue changed guarded state") in edge.findings


def test_typed_shadow_comparison_ignores_aliases_and_keeps_container_types() -> None:
    import pickle
    shared = {"proof": ["long independently allocated value", 0]}
    value = {"one": shared, "two": shared}
    separate = {"one": pickle.loads(pickle.dumps(shared)), "two": pickle.loads(pickle.dumps(shared))}
    assert X.typed_value(value) == X.typed_value(separate)
    assert X.typed_value([0]) != X.typed_value([False])
    assert X.typed_value([0]) != X.typed_value((0,))


@pytest.mark.parametrize(("field", "value"), [
    ("phase", "BOOT"), ("id", "00000000-0000-0000-0000-0000000003e7"), ("kind", "restore"),
    ("previous_epoch", 9), ("target_epoch", 9), ("commit_epoch", 9),
    ("attempt_id", "00000000-0000-0000-0000-000000000399"),
])
def test_r68c_D1_public_detail_is_checked_against_the_shadow(world: Any, monkeypatch: pytest.MonkeyPatch, field: str, value: object) -> None:
    import pickle
    source = world.seed("CHECKING", kind="delete")
    review.replace_method(monkeypatch, "read_operation", "return dict(row)", f"return dict(row, {field}={value!r})")
    edge = world.step(source, A("read_operation"), cached=False)
    assert edge.outcome.exception is None
    assert pickle.loads(edge.outcome.value)[field] == value
    findings = world.check(edge.successor, edge)
    assert ("I7", "public detail differs from the independently observed lifecycle") in findings


def test_r68c_D1_boot_detail_substitution_reds_the_stock_gate(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    review.replace_method(monkeypatch, "read_operation", "return dict(row)", 'return dict(row, phase="BOOT")')
    with pytest.raises(AssertionError, match="Unclassified invariant violations.*I7"):
        X.test_declared_root_exhausts_depth_one_with_all_invariants(world, "checking")


@pytest.mark.parametrize("gate", ["structure", "registry"])
def test_r68c_B4_an_extra_declaration_is_never_an_exemption(world: Any, monkeypatch: pytest.MonkeyPatch, gate: str) -> None:
    extra = dict(table="data_control", field="format_version", reason="review-only fourth row", approval="synthetic", protection="synthetic")
    monkeypatch.setitem(X.REGISTRY, "D", X.REGISTRY["D"]+[extra])
    check = review.test_registry_has_only_the_three_declared_entry_kinds if gate == "structure" else lambda: world.assert_registry(validate_entries=False)
    with pytest.raises(AssertionError, match="Declared out-of-scope fields"):
        check()


def test_r68c_D5_audit_timestamp_mutation_reds_the_stock_gate(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    review.replace_method(monkeypatch, "_load",
        'marker = reader.execute("SELECT version FROM schema_migrations WHERE component=\'data_control\'").fetchone()',
        'marker = reader.execute("SELECT version FROM schema_migrations WHERE component=\'data_control\' AND length(applied_at) >= 4").fetchone()')
    with pytest.raises(AssertionError, match="audit timestamp"):
        X.test_declared_root_exhausts_depth_one_with_all_invariants(world, "clean")


@pytest.mark.parametrize("mutated", [False, True])
def test_audit_protection_restores_the_outer_world_even_on_failure(world: Any, monkeypatch: pytest.MonkeyPatch, mutated: bool) -> None:
    source = world.roots()["two_generations"]
    world.restore(source)
    before = world.snapshot()
    if mutated:
        review.replace_method(monkeypatch, "_load",
            'marker = reader.execute("SELECT version FROM schema_migrations WHERE component=\'data_control\'").fetchone()',
            'marker = reader.execute("SELECT version FROM schema_migrations WHERE component=\'data_control\' AND length(applied_at) >= 4").fetchone()')
        with pytest.raises(AssertionError, match="audit timestamp"):
            world.assert_audit_unused()
    else:
        world.assert_audit_unused()
    assert world.snapshot() == before


@pytest.mark.parametrize("column", ["outage_elapsed_floor", "outage_started_at"])
def test_r68c_B4_source_guard_sees_the_reviewers_join(column: str) -> None:
    source = 'def f(row): return row["_".join('+repr(column.split("_"))+')]'
    assert X.outage_read_sites(source), "The reviewer's computed column name escaped the source guard"


@pytest.mark.parametrize("column", ["outage_elapsed_floor", "outage_started_at"])
@pytest.mark.parametrize("form", ["key", "index", "sql"])
def test_computed_outage_reads_are_observed_without_changing_the_return(world: Any, monkeypatch: pytest.MonkeyPatch, column: str, form: str) -> None:
    import pickle
    import sqlite3
    from contextlib import closing
    values = {"outage_elapsed_floor": 17.25, "outage_started_at": 29.5}
    world.restore(world.clean)
    with closing(sqlite3.connect(world.store.db_path)) as writer:
        writer.execute("UPDATE data_control SET outage_elapsed_floor=?,outage_started_at=?", tuple(values.values()))
        writer.commit()
    source = world.snapshot()
    baseline = world.call(world.store.read)
    assert baseline.exception is None
    namespace: dict[str, Any] = {}
    exec('def f(row): return row["_".join('+repr(column.split("_"))+')]', namespace)
    getter = namespace["f"]
    observed: list[Any] = []
    original = X.product.DataOperations._load  # pyright: ignore[reportPrivateUsage]
    def load(store: Any, reader: Any, *args: Any, **kwargs: Any) -> Any:
        state = original(store, reader, *args, **kwargs)
        computed = "_".join(column.split("_"))
        if form == "sql":
            value = reader.execute("SELECT "+computed+" AS observed FROM data_control").fetchone()[0]
        else:
            row = reader.execute("SELECT * FROM data_control").fetchone()
            value = getter(row) if form == "key" else row[list(row.keys()).index(computed)]
        observed.append(value)
        return state
    monkeypatch.setattr(X.product.DataOperations, "_load", load)
    edge = world.step(source, A("read"), cached=False)
    assert edge.outcome == baseline
    assert set(observed) == {values[column]}
    finding = ("D_UNUSED", "declared unused outage fields were read")
    assert finding in world.check(edge.successor, edge)
    warm = world.step(source, A("read"), cached=True)
    cached = world.step(source, A("read"), cached=True)
    assert warm == cached == edge
    assert finding in world.check(cached.successor, cached)
    assert pickle.loads(cached.outcome.value) == pickle.loads(baseline.value)
    with pytest.raises(AssertionError, match="Unclassified invariant violations.*D_UNUSED"):
        world.assert_registry(validate_entries=False)


@pytest.mark.parametrize("failure", ["io", "missing_code", "wrong_code"])
def test_r68c_B4_storage_failure_is_not_a_constraint_refusal(world: Any, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    import sqlite3
    connect = sqlite3.connect
    error = sqlite3.OperationalError("review-only storage I/O failure") if failure == "io" else sqlite3.IntegrityError("review-only invented constraint")
    if failure == "wrong_code":
        error.sqlite_errorcode = sqlite3.SQLITE_CONSTRAINT_CHECK
    class Fails(sqlite3.Connection):
        def execute(self, statement: str, *args: Any) -> sqlite3.Cursor:
            if statement.startswith('UPDATE "data_control" SET "format_version"='):
                raise error
            return super().execute(statement, *args)
    def open_connection(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        return connect(*args, **dict(kwargs, factory=Fails))
    monkeypatch.setattr(sqlite3, "connect", open_connection)
    message = "Storage failure during field damage: data_control.format_version.*review-only storage I/O failure" if failure == "io" else "Unexpected SQLite constraint refusal"
    with pytest.raises(AssertionError, match=message):
        world.I8_field_damage(world.clean, only=["data_control", 1, "format_version", 9])


@pytest.mark.parametrize(("column", "value", "code"), [
    ("format_version", None, 1299), ("overdue", 9, 275), ("id", "{", 20), ("id", 9, 275),
])
def test_field_damage_accepts_only_the_actual_cells_constraint(world: Any, column: str, value: object, code: int) -> None:
    matrix = world.I8_field_damage(world.clean, only=["data_control", 1, column, value])
    cell = next(item for item in matrix if item["field"] == column)
    assert cell["storage_refused"] == "IntegrityError"
    assert cell["storage_code"] == code
    assert cell["storage_name"]


def test_field_damage_identifies_the_terminal_rows_active_index_constraint(world: Any) -> None:
    import pickle
    source = world.roots()["two_generations"]
    model = pickle.loads(source.model)
    key = next(key for key, ticket in model.tickets.items() if ticket.phase == "COMPLETED")
    matrix = world.I8_field_damage(source, only=["data_operations", key, "phase", 9])
    cell = next(item for item in matrix if item["table"] == "data_operations" and item["field"] == "phase")
    assert cell["storage_refused"] == "IntegrityError"
    assert cell["storage_code"] == 2067
    assert cell["storage_name"] == "SQLITE_CONSTRAINT_UNIQUE"


CHECKPOINT_CHILD = r'''
import json,pickle,sys
from hashlib import sha256
from pathlib import Path
scratch,mode,directory=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
directory.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(scratch/'src'),str(scratch)]
from therapy import data_operations as product
path=Path(product.__file__)
assert path.is_relative_to(scratch)
raw=path.read_bytes()
if mode in {'save','load'}:
    old,new=b'return dict(row)',b'return dict(row, phase="BOOT")'
elif mode=='unknown_default':
    old,new=b'clock: Callable[[], float] = time.time',b'clock: Callable[[], float] = object()'
elif mode=='unknown_decorator':
    old,new=b'@contextmanager\n    def _view(',b'@opaque\n    def _view('
elif mode=='static_domain':
    old,new=b'CONTROL_FORMAT_VERSION = 3',b'CONTROL_FORMAT_VERSION = 9'
elif mode=='side_effect':
    old=b'CONTROL_FORMAT_VERSION = 3'
    new=('CONTROL_FORMAT_VERSION = (__import__("pathlib").Path('+repr(str(directory/'sentinel'))+').write_text("executed"),3)[1]').encode()
else:old=new=None
if old is not None:
    assert raw.count(old)==1
    path.write_bytes(raw.replace(old,new))
if mode=='c_callable':product.DataOperations.read_operation=len
engine=None
result=dict(refused=False,reason=None,resident_phase=None,loaded=False)
try:
    from tests.suites.unit import test_data_operations_explorer as module
    assert Path(module.__file__).is_relative_to(scratch)
    engine=module.Explorer(directory/('cold' if mode=='cold' else 'world'))
    checkpoint=directory/'checkpoint'
    if mode=='cold':
        roots,_=engine.load(checkpoint,('checking',))
        engine.restore(roots['checking'])
        result['resident_phase']=engine.store.read_operation(engine.model.active)['phase']
    else:
        source=engine.seed('CHECKING',kind='delete')
        result['resident_phase']=engine.store.read().phase if mode=='c_callable' else engine.store.read_operation(engine.model.active)['phase']
    if mode=='load':
        roots={'checking':source}
        payload=dict(version=engine.VERSION,**module.IMPORTED_IMPLEMENTATION,roots=roots,manifest={name:item.key() for name,item in roots.items()},alphabet=engine.alphabet(),frontier=[('checking',source,0)],cache=engine.cache,findings=engine.findings)
        if hasattr(module,'IMPORTED_PRODUCT_RUNTIME'):payload['product_runtime']=module.IMPORTED_PRODUCT_RUNTIME
        checkpoint.write_bytes(pickle.dumps(payload,protocol=5))
    elif mode!='cold':
        engine.save(checkpoint,{'checking':source},[('checking',source,0)])
    engine.load(checkpoint,('checking',))
    result['loaded']=True
    result['pinned_disk_sha']=pickle.loads(checkpoint.read_bytes())['product']
    result['actual_disk_sha']=sha256(path.read_bytes()).hexdigest()
except ValueError as error:
    result.update(refused=True,reason=str(error))
finally:
    if engine is not None:engine.close()
(directory/'result.json').write_text(json.dumps(result))
print(json.dumps(result))
'''


def copied_checkpoint_package(tmp_path: Path) -> tuple[Path, Path]:
    import shutil
    from pathlib import Path
    repository = Path(X.__file__).parents[3]
    scratch = tmp_path / "package"
    shutil.copytree(repository / "src/therapy", scratch / "src/therapy", ignore=shutil.ignore_patterns("__pycache__"))
    for relative in ("tests/suites/unit/test_data_operations_explorer.py", "tests/suites/unit/data_operations_explorer.py", "tests/utils/control_contract_vectors.py", "tests/utils/data_operations_findings.json"):
        target = scratch / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository / relative, target)
    return repository, scratch


@pytest.mark.parametrize(("mode", "reason"), [
    ("save", "resident controller"), ("load", "resident controller"),
    ("unknown_default", "controller default"), ("unknown_decorator", "controller decorator"),
    ("c_callable", "controller callable"), ("static_domain", "resident controller"),
    ("side_effect", "controller static domain"),
])
def test_r68c_A8_preimport_resident_code_cannot_borrow_the_disk_hash(tmp_path: Path, mode: str, reason: str) -> None:
    from pathlib import Path
    _repository, scratch = copied_checkpoint_package(tmp_path)
    original = Path(X.product.__file__).read_bytes()
    result = run_checkpoint_child(scratch, mode, tmp_path / "case")
    assert Path(X.product.__file__).read_bytes() == original
    assert not (tmp_path / "case/sentinel").exists(), "Controller source initializer was executed"
    if mode != "c_callable":
        assert result["resident_phase"] == "CHECKING"
    print(X.canonical(dict(preimport_case=mode, **result)), flush=True)
    assert result["refused"], "Resident controller borrowed a file hash from a different implementation"
    assert reason in result["reason"]



def run_checkpoint_child(scratch: Path, mode: str, directory: Path) -> Any:
    import json
    import multiprocessing
    import os
    import sys
    worker = multiprocessing.get_context("spawn").Process(target=os.execv,
        args=(sys.executable, [sys.executable, "-B", "-c", CHECKPOINT_CHILD, str(scratch), mode, str(directory)]))
    try:
        worker.start()
        worker.join(45)
        assert worker.exitcode == 0, "Copied-package checkpoint child did not complete"
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(5)
    return json.loads((directory / "result.json").read_text())


def test_unchanged_runtime_checkpoint_loads_in_a_fresh_child(tmp_path: Path) -> None:
    _repository, scratch = copied_checkpoint_package(tmp_path)
    directory = tmp_path / "case"
    saved = run_checkpoint_child(scratch, "healthy", directory)
    assert not saved["refused"], saved
    assert saved["loaded"]
    assert saved["resident_phase"] == "CHECKING"
    cold = run_checkpoint_child(scratch, "cold", directory)
    assert not cold["refused"], cold
    assert cold["loaded"]
    assert cold["resident_phase"] == saved["resident_phase"]


@pytest.mark.parametrize("variant", ["body", "builtin", "decorator", "default", "slot_cache", "module", "slot_binding"])
def test_checkpoint_refuses_resident_runtime_changes_after_import(world: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str) -> None:
    import functools
    path = tmp_path / "valid-checkpoint"
    world.save(path, {"clean": world.clean}, [("clean", world.clean, 0)])
    if variant == "body":
        review.replace_method(monkeypatch, "read_operation", "return dict(row)", 'return dict(row, phase="BOOT")')
    elif variant == "builtin":
        monkeypatch.setattr(X.product.DataOperations, "read_operation", len)
    elif variant == "decorator":
        original = X.product.DataOperations.read_operation
        @functools.wraps(original)
        def opaque(*args: Any, **kwargs: Any) -> Any:
            return original(*args, **kwargs)
        monkeypatch.setattr(X.product.DataOperations, "read_operation", opaque)
    elif variant == "default":
        initialize = X.product.DataOperations.__init__
        monkeypatch.setattr(initialize, "__kwdefaults__", dict(cast("dict[str, Any]", initialize.__kwdefaults__), clock=object()))
    elif variant == "slot_cache":
        monkeypatch.setattr(X.product.Control, "__slotnames__", ["invented"], raising=False)
    elif variant == "module":
        monkeypatch.setattr(X.product.Control, "__module__", "unresolvable_controller_module")
    else:
        monkeypatch.setattr(X.product._OwnerCursor, "rowcount", X.product._OwnerCursor.description)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError, match="controller"):
        world.save(tmp_path / "must-not-exist", {"clean": world.clean}, [("clean", world.clean, 0)])
    with pytest.raises(ValueError, match="controller"):
        world.load(path, ("clean",))


def test_constraint_refusal_uses_the_restored_two_requester_shadow(world: Any) -> None:
    import pickle

    source = world.roots()["two_requesters"]
    world.restore(source)
    restored = world.snapshot()
    assert source.model != restored.model
    assert X.typed_value(pickle.loads(source.model)) == X.typed_value(pickle.loads(restored.model))
    assert X.mutable_aliases(pickle.loads(source.model)) == X.mutable_aliases(pickle.loads(restored.model))
    matrix = world.I8_field_damage(source, only=["schema_migrations", "data_control", "version", None])
    cell = next(item for item in matrix if item["table"] == "schema_migrations" and item["field"] == "version")
    assert cell["storage_code"] == 1299


@pytest.mark.parametrize("change", ["value", "type", "mutable_alias"])
def test_constraint_probe_first_proves_the_restored_shadow(world: Any, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    if change == "mutable_alias":
        world.model.client_keys = world.model.tickets
    source = world.snapshot()
    restore = world.restore
    def changed(snapshot: Snapshot) -> None:
        restore(snapshot)
        if change == "value":
            world.model.proof_generation += 1
        elif change == "type":
            world.model.proof_generation = False
        else:
            world.model.client_keys = dict(world.model.client_keys)
    monkeypatch.setattr(world, "restore", changed)
    with pytest.raises(AssertionError, match="Restore changed the shadow"):
        world.I8_field_damage(source, only=["schema_migrations", "data_control", "version", None])


@pytest.mark.parametrize("change", ["type", "uuid", "client"])
def test_constraint_refusal_cannot_change_the_restored_shadow(world: Any, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    import sqlite3
    from dataclasses import replace

    connect = sqlite3.connect
    class Changes(sqlite3.Connection):
        def execute(self, statement: str, *args: Any) -> sqlite3.Cursor:
            try:
                return super().execute(statement, *args)
            except sqlite3.IntegrityError:
                if statement.startswith('UPDATE "schema_migrations" SET "version"='):
                    if change == "type":
                        world.model.proof_generation = False
                    elif change == "uuid":
                        world.model.next_uuid += 1
                    else:
                        world.model.clients["A"] = replace(world.model.clients["A"], revision=999)
                raise
    def open_connection(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        return connect(*args, **dict(kwargs, factory=Changes))
    monkeypatch.setattr(sqlite3, "connect", open_connection)
    with pytest.raises(AssertionError, match="Constraint refusal changed the shadow"):
        world.I8_field_damage(world.clean, only=["schema_migrations", "data_control", "version", None])


def test_r68d_s6_constraint_baseline_follows_connection_setup(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import pickle
    import sqlite3
    connect = sqlite3.connect
    events: list[tuple[str, object]] = []
    class Instrumented(sqlite3.Connection):
        def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
            if sql == 'PRAGMA foreign_keys=OFF':
                result = super().execute(sql, *args)
                world.model.proof_generation += 1
                events.append(('after setup', world.model.proof_generation))
                return result
            try:
                return super().execute(sql, *args)
            except sqlite3.IntegrityError:
                if sql.startswith('UPDATE "schema_migrations" SET "version"='):
                    before = pickle.dumps(world.model, protocol=5)
                    world.model.proof_generation -= 1
                    events.append(('refused update changed bytes', before != pickle.dumps(world.model, protocol=5)))
                raise
    def open_db(*a: Any, **kw: Any) -> sqlite3.Connection:
        return connect(*a, **dict(kw, factory=Instrumented))
    monkeypatch.setattr(sqlite3, 'connect', open_db)
    with pytest.raises(AssertionError, match='Constraint refusal changed the shadow'):
        world.I8_field_damage(world.clean, only=['schema_migrations','data_control','version',None])
    assert events == [('after setup',1), ('refused update changed bytes', True)]
    print('S6 refused statement changed the immediately preceding shadow:', events)


@pytest.mark.parametrize("caller", ["review", "closing"])
def test_r68d_refusal_count_does_not_trust_the_dispatch_helper(world: Any, monkeypatch: pytest.MonkeyPatch, caller: str) -> None:
    actions = world.refusal_actions()
    omitted = A("lookup", requester="B", reference="unknown")
    assert omitted in actions
    monkeypatch.setattr(world, "refusal_actions", lambda: tuple(action for action in actions if action != omitted))
    control = (review.test_repaired_checking_validation_removes_the_registered_phase_finding
        if caller == "review" else test_r68c_C1_default_issue_escape_is_not_all_refused)
    with pytest.raises(AssertionError):
        control(world, monkeypatch)


def test_r68d_s4_long_audit_timestamp_cannot_control_readability(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    old = 'marker = reader.execute("SELECT version FROM schema_migrations WHERE component=\'data_control\'").fetchone()'
    review.replace_method(monkeypatch, "_load", old,
        old.replace("component='data_control'", "component='data_control' AND length(applied_at) <= 24"))
    with pytest.raises(AssertionError, match="Declared audit timestamp changed admission readability"):
        world.assert_registry(validate_entries=False)


@pytest.mark.parametrize("form", ["kind", "kind_null", "null_kind", "null_intent", "null_both", "intent_all", "intent_single", "unbound_all", "unbound_single"])
def test_r68d_s7_partial_default_issue_escape_is_observed(world: Any, monkeypatch: pytest.MonkeyPatch, form: str) -> None:
    parent, action = checking_contradiction(world, monkeypatch)
    world.restore(parent)
    calls: dict[str, dict[str, Any]] = {
        "kind": {"kind": "export"}, "kind_null": {"kind": "export", "intent": None},
        "null_kind": {"kind": None}, "null_intent": {"intent": None}, "null_both": {"kind": None, "intent": None},
        "intent_all": {"intent": world.prepare_intent("export", "all")},
        "intent_single": {"intent": world.prepare_intent("export", "single")},
        "unbound_all": {"kind": None, "intent": world.prepare_intent("export", "all")},
        "unbound_single": {"kind": None, "intent": world.prepare_intent("export", "single")},
    }
    kwargs = calls[form]
    assert world.call(lambda: world.store.issue_id(**kwargs)).exception is None
    original = X.product.DataOperations.issue_id
    def issue(store: Any, **submitted: Any) -> Any:
        return "sibling-default-success" if submitted == kwargs else original(store, **submitted)
    monkeypatch.setattr(X.product.DataOperations, "issue_id", issue)
    edge = world.step(parent, action, cached=False)
    world.check(edge.successor, edge)
    report = world.refusal_reports[-1]
    world.restore(edge.successor)
    assert world.store.issue_id(**kwargs) == "sibling-default-success"
    assert not report["all_refused"], form


@pytest.mark.parametrize("kind", ["restore", "export"])
@pytest.mark.parametrize("variant", ["success", "owed", "lost_ack"])
def test_commit_attempt_follows_the_independently_traced_commit(world: Any, kind: str, variant: str) -> None:
    import pickle
    import re

    source = world.seed("APPLYING", kind=kind)
    prior = world.model.tickets[world.model.active].attempt
    edge = world.step(source, A("transaction", variant), cached=False)
    updates = [sql for sql in edge.trace if sql.startswith("UPDATE data_operations SET ")
        and "commit_epoch=" in sql and "attempt_id=" in sql]
    assert len(updates) == 1
    observed = cast("re.Match[str]", re.search(r"attempt_id='([^']+)'", updates[0]))[1]
    ticket = pickle.loads(edge.successor.model).tickets[world.model.active]
    assert observed != prior
    assert ticket.attempt == observed
    if variant != "lost_ack":
        assert edge.outcome.exception is None
        assert pickle.loads(edge.outcome.value).attempt_id == observed
    else:
        assert edge.outcome.exception == "StatementFault"
    detail = world.step(edge.successor, A("read_operation"), cached=False)
    assert pickle.loads(detail.outcome.value)["attempt_id"] == observed
    assert not any(invariant == "I7" for invariant, _ in world.check(detail.successor, detail))


@pytest.mark.parametrize("kind", ["restore", "export"])
def test_rolled_back_commit_does_not_credit_a_proposed_attempt(world: Any, kind: str) -> None:
    from tests.suites.unit.data_operations_explorer import Trace

    source = world.seed("APPLYING", kind=kind)
    prior = world.model.tickets[world.model.active].attempt
    successful = world.step(source, A("transaction", "success"), cached=False)
    ordinal = next(index for index, boundary, _ in successful.boundaries if boundary == "commit")
    failed = world.step(source, A("transaction", "success"), cached=False, trace=Trace(cut=ordinal, side="before"))
    assert failed.outcome.exception == "StatementFault"
    assert any("attempt_id=" in sql and "commit_epoch=" in sql for sql in failed.trace)
    assert not getattr(world.trace, "committed_attempts", ())
    assert world.model.tickets[world.model.active].attempt == prior
    assert not world.model.tickets[world.model.active].committed


@pytest.mark.parametrize("kind", ["restore", "export"])
def test_commit_return_attempt_is_checked_against_the_committed_trace(world: Any, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    source = world.seed("APPLYING", kind=kind)
    review.replace_method(monkeypatch, "transaction", "return self._run_owner_action(connection, state, action)",
        'return replace(self._run_owner_action(connection, state, action), attempt_id="00000000-0000-0000-0000-000000000399")')
    edge = world.step(source, A("transaction", "success"), cached=False)
    assert edge.outcome.exception is None
    assert ("I7", "transaction returned a different attempt than its committed write") in edge.findings
