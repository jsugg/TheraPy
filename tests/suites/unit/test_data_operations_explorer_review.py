from __future__ import annotations

import importlib.util
import inspect
import json
import multiprocessing
import pickle
import shutil
import sqlite3
import sys
import textwrap
from collections.abc import Callable, Iterator
from contextlib import closing
from importlib.abc import Loader
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any, cast

import pytest

from tests.suites.unit import test_data_operations_explorer as explorer
from tests.suites.unit.data_operations_explorer import Action, crash_worker
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock


@pytest.fixture
def world(tmp_path: Path) -> Iterator[explorer.Explorer]:
    engine = explorer.Explorer(tmp_path / "world")
    try:
        yield engine
    finally:
        engine.close()


def replace_method(monkeypatch: pytest.MonkeyPatch, name: str, old: str, new: str) -> None:
    source = textwrap.dedent(inspect.getsource(getattr(explorer.product.DataOperations, name)))
    assert source.count(old) == 1
    namespace: dict[str, Any] = {}
    exec(compile("from __future__ import annotations\n"+source.replace(old, new), "<R68b-control>", "exec"), explorer.product.__dict__, namespace)
    monkeypatch.setattr(explorer.product.DataOperations, name, namespace[name])


def repair_missing_incarnation(monkeypatch: pytest.MonkeyPatch) -> None:
    original = explorer.product.DataOperations.transaction
    def transaction(store: Any, expected: Any, action: Callable[[Any], Any]) -> Any:
        def checked(writer: Any) -> Any:
            bundle = action(writer)
            if type(bundle) is explorer.product.OperationBundle and any(
                not item.get("source_incarnation") for item in bundle.accepted_work.values()
            ):
                raise ValueError("Missing source")
            return bundle
        return original(store, expected, checked)
    monkeypatch.setattr(explorer.product.DataOperations, "transaction", transaction)


def test_stock_gate_rejects_new_owner_violation(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    original: Any = explorer.product.OwnerWriter.__exit__
    monkeypatch.setattr(explorer.product.OwnerWriter, "__exit__", lambda writer, kind, value, trace:  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
        original(writer, True if kind is None else kind, value, trace))
    with pytest.raises(AssertionError, match="I1"):
        explorer.test_declared_root_exhausts_depth_one_with_all_invariants(world, "applying")


def fixture_registry(world: Any, monkeypatch: pytest.MonkeyPatch, *, defective: bool) -> Any:
    entry = json.loads((Path(__file__).parents[2] / "utils/control_registry_fixture.json").read_text())
    monkeypatch.setattr(explorer, "KNOWN_FINDINGS", (entry,))
    submitted = {"fixture-input": {"state": "owed"}}
    def commit(work: dict[str, dict[str, str]]) -> Any:
        if not defective and any(not item.get("source_incarnation") for item in work.values()):
            raise ValueError("Missing source")
        return json.loads(json.dumps(work))
    def replay(item: dict[str, Any]) -> Any:
        result = world.call(lambda: commit(submitted))
        if result.exception is None:
            committed = pickle.loads(result.value)
            if any(not value.get("source_incarnation") for value in committed.values()):
                world.record_occurrence(tuple(item["finding"]), world.clean, item["context"])
        return world.clean
    monkeypatch.setattr(world, "replay_entry", replay)
    return entry


def test_stock_gate_rejects_repair_with_a_stale_known_entry(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture_registry(world, monkeypatch, defective=False)
    with pytest.raises(AssertionError, match="Listed finding no longer occurs"):
        world.assert_registry()


def test_stock_gate_rejects_removing_entry_without_repair(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = fixture_registry(world, monkeypatch, defective=True)
    world.replay_entry(entry)
    monkeypatch.setattr(explorer, "KNOWN_FINDINGS", ())
    with pytest.raises(AssertionError, match="Unclassified invariant violations"):
        world.assert_registry()


def test_stock_gate_accepts_repair_and_removal_together(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    repair_missing_incarnation(monkeypatch)
    monkeypatch.setattr(explorer, "KNOWN_FINDINGS", tuple(entry for entry in explorer.KNOWN_FINDINGS
        if entry["finding"] != ["I4", "committed accepted work has an invalid identity or disposition"]))
    explorer.test_declared_root_exhausts_depth_one_with_all_invariants(world, "applying")


@pytest.mark.parametrize(("root", "method", "old", "new", "invariant"), [
    ("committed", "_evidence", 'return {"text": False, "voice": False}',
        'return {"text": state.phase == "RELOADING", "voice": False}', "I2"),
    ("committed", "_record_recovery", 'if detail is None or detail["commit_epoch"] is None',
        'if state.kind == "export" or detail is None or detail["commit_epoch"] is None', "I3"),
    ("applying", "_run_owner_action", '_bounded(_plain(bundle.accepted_work))',
        '_bounded(dict(list(_plain(bundle.accepted_work).items())[:1]))', "I4"),
    ("checking", "_record_backup_receipt", 'if now >= detail["deadline"]:', 'if now > detail["deadline"]:', "I5"),
])
def test_stock_gate_rejects_the_reviewers_fresh_mutations(world: Any, monkeypatch: pytest.MonkeyPatch, root: str, method: str, old: str, new: str, invariant: str) -> None:
    roots = world.roots()
    monkeypatch.setattr(world, "roots", lambda: roots)
    replace_method(monkeypatch, method, old, new)
    with pytest.raises(AssertionError, match=invariant):
        explorer.test_declared_root_exhausts_depth_one_with_all_invariants(world, root)


def test_generation_reuse_is_detected_from_the_revocation_observation(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    source = world.seed("RELOADING", kind="export")
    replace_method(monkeypatch, "_revoke_evidence", "SET evidence_generation=? WHERE id=1",
        "SET evidence_generation=evidence_generation WHERE id=1 AND ? IS NOT NULL")
    edge = world.step(source, Action("recovery", "full"), cached=False)
    assert edge.outcome.exception is None
    assert ("I2", "durable readiness generation differs from the observed revocation") in world.check(edge.successor, edge)


@pytest.mark.parametrize("stale", [False, True])
def test_full_authenticated_receipt_is_checked_at_the_grant_and_after_refusal(world: Any, monkeypatch: pytest.MonkeyPatch, stale: bool) -> None:
    source = world.seed("CHECKING", kind="delete")
    if stale:
        source = world.progress(source, [Action("ack", "timely")])
        original = explorer.product.DataOperations.transition
        def alter_after_refusal(store: Any, expected: Any, *, phase: str) -> Any:
            try:
                return original(store, expected, phase=phase)
            except explorer.product.StateConflict:
                with closing(sqlite3.connect(store.db_path)) as writer:
                    writer.execute("UPDATE data_operations SET backup_receipt_json=json_set(backup_receipt_json,'$.signature','incorrect') WHERE phase='DRAINING'")
                    writer.commit()
                raise
        monkeypatch.setattr(explorer.product.DataOperations, "transition", alter_after_refusal)
        action = Action("transition", "APPLYING", reference="wrong_revision")
    else:
        replace_method(monkeypatch, "_record_backup_receipt", "encoded = _bounded(receipt)",
            'encoded = _bounded(dict(receipt, signature="incorrect"))')
        action = Action("ack", "timely")
    edge = world.step(source, action, cached=False)
    assert edge.outcome.exception == ("StateConflict" if stale else None)
    assert ("R_P1", "stored receipt differs from the full authenticated delivery") in world.check(edge.successor, edge)


def test_targeted_commit_cannot_grant_authority_over_a_replacement(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    source = world.seed("finished", kind="export")
    source = world.progress(source, [Action("issue", "delete|single"), Action("begin"), Action("ack", "timely"),
        Action("transition", "APPLYING"), Action("replace_target")])
    replace_method(monkeypatch, "_validate_intent", 'if found is None or found[0] != binding["incarnation"]:', 'if found is None:')
    edge = world.step(source, Action("transaction", "success"), cached=False)
    assert edge.outcome.exception is None
    assert ("I1", "targeted commit granted against a replacement incarnation") in world.check(edge.successor, edge)


@pytest.mark.parametrize("side", ["before", "after"])
def test_crash_observer_rejects_the_opposite_side_of_commit(world: Any, side: str) -> None:
    source = world.seed("APPLYING", kind="restore")
    world.restore(source)
    ticket = world.model.tickets[world.model.active]
    ticket.submission = world.bundle("catch_fault")
    ticket.expected_owner = world.model.owner_events+[(ticket.key, "changed", world.model.epoch+1)]
    source = world.snapshot(source.path)
    action = Action("transaction", "catch_fault")
    committed = world.step(source, action, cached=False)
    ordinal, kind, _ = committed.boundaries[-1]
    assert kind == "commit"
    world.restore(source if side == "after" else committed.successor)
    world.owner.release()
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=crash_worker, args=(world.root, source, action, ordinal, side, child, True))
    try:
        process.start()
        child.close()
        assert parent.poll(30)
        message = parent.recv()
        process.join(10)
        assert process.exitcode == 0, message
        assert message[0] == "reopened", message
        assert any(invariant == "I1" for invariant, _ in message[3]), message[3]
    finally:
        if process.is_alive():
            process.kill()
            process.join(5)
        parent.close()
        world.owner = DataDirOwnership.take(ownership_lock(world.root / "voice-workers.json"))
        assert world.owner is not None


def test_i6_observes_begin_instead_of_inventing_lookup_availability(world: Any) -> None:
    source = world.roots()["two_generations"]
    findings = world.check(source)
    assert not any("still reported available" in message for _, message in findings)
    model = pickle.loads(source.model)
    key = list(model.tickets)[1]
    observed = world.key_observations[key]
    assert observed["lookup"]["consumed"] is False
    assert observed["lookup"]["issued_epoch"] == 0
    assert "available" not in observed["lookup"]
    assert observed["begin"].exception == "IntentConflict"


def test_i8_uses_targeted_history_probes_for_an_inactive_receipt(world: Any) -> None:
    source = world.seed("finished", kind="export")
    matrix = world.I8_field_damage(source)
    row = next(item for item in matrix if item["table"] == "data_operation_ids" and
        item["field"] == "committed_epoch" and item.get("value") == 9)
    assert not row.get("violation"), row
    assert row["read"] == row["write"] == "ControlDamaged"
    assert row["scope"] == "history"


@pytest.mark.parametrize("relative", ["tests/suites/unit/data_operations_explorer.py", "tests/utils/control_contract_vectors.py"])
def test_save_refuses_changed_helper_after_the_engine_was_imported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str) -> None:
    tree = tmp_path / "tree"
    repository = Path(explorer.__file__).parents[3]
    for item in ("tests/suites/unit/test_data_operations_explorer.py", "tests/suites/unit/data_operations_explorer.py", "tests/utils/control_contract_vectors.py", "tests/utils/data_operations_findings.json"):
        target = tree / item
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository / item, target)
    module_name = "r68b_save_control"
    spec = importlib.util.spec_from_file_location(module_name, tree / "tests/suites/unit/test_data_operations_explorer.py")
    module = importlib.util.module_from_spec(cast(ModuleSpec, spec))
    monkeypatch.setitem(sys.modules, module_name, module)
    cast(Loader, cast(ModuleSpec, spec).loader).exec_module(module)
    engine = module.Explorer(tmp_path / "world")
    try:
        helper = tree / relative
        helper.write_bytes(helper.read_bytes()+b"\n# review fault after import\n")
        destination = tmp_path / "must-not-be-written"
        with pytest.raises(ValueError, match="implementation"):
            engine.save(destination, {"clean": engine.clean}, [("clean", engine.clean, 0)])
        assert not destination.exists()
    finally:
        engine.close()


@pytest.mark.parametrize("column", ["outage_started_at", "outage_elapsed_floor"])
@pytest.mark.parametrize("form", ["key", "sql_upper", "sql_joined"])
def test_outage_guard_rejects_a_new_product_read(monkeypatch: pytest.MonkeyPatch, column: str, form: str) -> None:
    target = Path(explorer.product.__file__)
    original = Path.read_text
    def changed(path: Path, *args: Any, **kwargs: Any) -> str:
        source = original(path, *args, **kwargs)
        expressions = dict(key=f"result = row[{column!r}]", sql_upper=f"reader.execute('SELECT {column.upper()} FROM data_control')",
            sql_joined=f"reader.execute('SELECT outage_' + {column[len('outage_'):]+' FROM data_control'!r})")
        return source+'\n'+expressions[form]+'\n' if path == target else source
    monkeypatch.setattr(Path, "read_text", changed)
    with pytest.raises(AssertionError, match="outage fields"):
        explorer.assert_outage_unused()


def test_outage_guard_accepts_the_current_product() -> None:
    explorer.assert_outage_unused()


@pytest.mark.parametrize("entry", explorer.KNOWN_FINDINGS, ids=lambda item: item["id"])
def test_every_registered_defect_has_a_reproducible_minimal_witness(world: Any, entry: dict[str, Any]) -> None:
    expected = (tuple(entry["finding"]), explorer.canonical(entry["context"]))
    def occurs(sequence: list[dict[str, str]]) -> bool:
        world.occurrences = cast("dict[Any, Any]", {})
        world.replay_entry(dict(entry, sequence=sequence))
        return expected in world.occurrences
    sequence = entry["sequence"]
    assert occurs(sequence), entry
    assert all(not occurs(sequence[:index]+sequence[index+1:]) for index in range(len(sequence))), entry


def test_registry_has_only_the_three_declared_entry_kinds() -> None:
    assert set(explorer.REGISTRY) == {"K", "N", "D"}
    explorer.assert_declared_fields()
    for entry in explorer.REGISTRY["K"]:
        assert entry["review"].startswith(("R65c.", "R68b."))
    for entry in explorer.REGISTRY["N"]:
        assert entry["review"] == "unreviewed"
        assert entry["context"] in entry["contexts"]
        if "field" in entry:
            assert all(context["table"]+'.'+context["field"] == entry["field"] for context in entry["contexts"])
        else:
            assert entry["id"] == "receiving-direct-exit"
            assert entry["finding"][0] == "R_RECEIVING_EXIT"
    for entry in explorer.REGISTRY["D"]:
        assert entry["reason"]
        assert entry["protection"]
        assert entry["approval"]


def test_repaired_checking_validation_removes_the_registered_phase_finding(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = next(item for item in explorer.KNOWN_FINDINGS if item["id"] == "checking-ack-stage")
    source, _ = world.replay(tuple(Action(**item) for item in entry["sequence"][:-1]))
    replace_method(monkeypatch, "_validate_detail", 'phase, kind = detail["phase"], detail["kind"]',
        'phase, kind = detail["phase"], detail["kind"]\n    if phase == "CHECKING" and detail["backup_receipt_json"] is not None: raise ValueError("ACK ended checking")')
    edge = world.step(source, Action(**entry["sequence"][-1]), cached=False)
    world.check(edge.successor, edge)
    report = world.refusal_reports[-1]
    assert report["all_refused"], report
    assert report["operations"] == 8 + 2*len(explorer.KINDS) + len([action for action in world.alphabet()
        if action.name not in {"clock", "verifier", "offline", "hold", "replace_target", "inspect_status", "freeze_nonce"}])
    assert ["R_STAGE", "stored acknowledgement did not end CHECKING atomically"] in [list(finding) for finding in report["raw_predicate"]]
    for probe in report["probes"]:
        assert probe["exception"] in explorer.REFUSALS | {"ValueError", "TypeError"}
        assert probe["files_before"] == probe["files_after"]
        assert probe["physical_before"] == probe["physical_after"]
        assert probe["model_before"] == probe["model_after"]
        assert not probe["callback_entered"]
    assert (tuple(entry["finding"]), explorer.canonical(entry["context"])) not in world.occurrences
    print(json.dumps(dict(refusal_repair_control=report)), flush=True)


@pytest.mark.parametrize("loophole", ["write", "startup"])
def test_partial_refusal_repairs_are_still_red(world: Any, monkeypatch: pytest.MonkeyPatch, loophole: str) -> None:
    entry = next(item for item in explorer.KNOWN_FINDINGS if item["id"] == "checking-ack-stage")
    source, _ = world.replay(tuple(Action(**item) for item in entry["sequence"][:-1]))
    replace_method(monkeypatch, "_validate_detail", 'phase, kind = detail["phase"], detail["kind"]',
        'phase, kind = detail["phase"], detail["kind"]\n    if phase == "CHECKING" and detail["backup_receipt_json"] is not None: raise ValueError("ACK ended checking")')
    if loophole == "write":
        monkeypatch.setattr(explorer.product.DataOperations, "issue_id", lambda store, **kwargs: str(explorer.UUID(int=999)))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    else:
        original = explorer.product.DataOperations.initialize
        def startup_changes_state(store: Any, ownership: Any, *, boot_id: str) -> Any:
            try:
                return original(store, ownership, boot_id=boot_id)
            except explorer.product.ControlDamaged:
                with closing(sqlite3.connect(store.db_path)) as writer:
                    writer.execute("UPDATE data_control SET revision=revision+1 WHERE id=1")
                    writer.commit()
                raise
        monkeypatch.setattr(explorer.product.DataOperations, "initialize", startup_changes_state)
    edge = world.step(source, Action(**entry["sequence"][-1]), cached=False)
    world.check(edge.successor, edge)
    report = world.refusal_reports[-1]
    assert not report["all_refused"]
    unsafe = [probe for probe in report["probes"] if not probe["safe"]]
    if loophole == "write":
        assert any(probe["action"]["name"] == "issue" and probe["exception"] is None for probe in unsafe)
    else:
        assert any(probe["action"]["name"] == "initialize" and probe["files_before"] != probe["files_after"] for probe in unsafe)
    with pytest.raises(AssertionError, match="R_STAGE"):
        world.assert_registry(validate_entries=False)
    print(json.dumps(dict(partial_refusal=loophole, report=report)), flush=True)


def test_unrepaired_checking_witness_remains_a_known_counterexample(world: Any) -> None:
    entry = next(item for item in explorer.KNOWN_FINDINGS if item["id"] == "checking-ack-stage")
    world.replay_entry(entry)
    report = world.refusal_reports[-1]
    assert not report["all_refused"]
    assert (tuple(entry["finding"]), explorer.canonical(entry["context"])) in world.occurrences
    assert entry["classification"] == "K"
    with pytest.raises(AssertionError):
        assert report["all_refused"]


@pytest.mark.parametrize(("regress", "pair", "exception", "mode_finding"), [
    (True, "erase_all|all", "ControlDamaged", False),
    (False, "erase_all|all", None, False),
    (False, "conversation_delete|keep_knowledge", "IntentConflict", True),
])
def test_issue_mode_attribution_follows_the_executed_cause(world: Any, regress: bool, pair: str, exception: str | None, mode_finding: bool) -> None:
    source = world.seed("CHECKING", kind="delete")
    if regress:
        source = world.progress(source, [Action("clock", "back")])
    edge = world.step(source, Action("issue", pair), cached=False)
    assert edge.outcome.exception == exception
    assert any(invariant == "R_KIND_MODE" for invariant, _ in edge.findings) == mode_finding
    if mode_finding:
        assert edge.outcome.message == "Intent mode is not valid for this policy"
    if exception:
        assert edge.successor.files == source.files
        before, after = vars(cast(object, pickle.loads(source.model))), vars(cast(object, pickle.loads(edge.successor.model)))
        assert after.pop("next_uuid") == before.pop("next_uuid")+1
        assert before == after


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("policy", "unsupported-v1", "Unsupported intent policy version"),
    ("installation", str(explorer.UUID(int=999)), "Intent does not name this installation and displayed epoch"),
])
def test_issue_policy_and_identity_refusals_are_not_mode_refusals(world: Any, monkeypatch: pytest.MonkeyPatch, field: str, value: str, reason: str) -> None:
    prepare = world.prepare_intent
    monkeypatch.setattr(world, "prepare_intent", lambda kind, mode: dict(prepare(kind, mode), **{field: value}))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    edge = world.step(world.clean, Action("issue", "conversation_delete|keep_knowledge"), cached=False)
    assert edge.outcome.exception == "IntentConflict"
    assert edge.outcome.message == reason
    assert not any(invariant in {"R_KIND_MODE", "R_ISSUE_REFUSAL"} for invariant, _ in edge.findings)


def test_issue_changed_mode_reason_is_an_unattributed_refusal(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    replace_method(monkeypatch, "_intent", 'IntentConflict("Intent mode is not valid for this policy")',
        'IntentConflict("changed mode refusal wording")')
    edge = world.step(world.clean, Action("issue", "conversation_delete|keep_knowledge"), cached=False)
    assert edge.outcome.exception == "IntentConflict"
    assert ("R_ISSUE_REFUSAL", "unattributed refusal") in edge.findings
    assert not any(invariant == "R_KIND_MODE" for invariant, _ in edge.findings)
    world.check(edge.successor, edge)
    with pytest.raises(AssertionError, match="unattributed refusal"):
        world.assert_registry(validate_entries=False)


@pytest.mark.parametrize(("field", "value"), [("phase", "OPEN"), ("proof_generation", 99)])
def test_refused_issue_cannot_change_another_shadow_field(world: Any, monkeypatch: pytest.MonkeyPatch, field: str, value: object) -> None:
    original = explorer.product.DataOperations.issue_id
    def changed(store: Any, **kwargs: Any) -> Any:
        try:
            return original(store, **kwargs)
        except explorer.product.IntentConflict:
            setattr(world.model, field, value)
            raise
    monkeypatch.setattr(explorer.product.DataOperations, "issue_id", changed)
    edge = world.step(world.clean, Action("issue", "conversation_delete|keep_knowledge"), cached=False)
    assert edge.outcome.exception == "IntentConflict"
    assert ("R_ISSUE_REFUSAL", "refused issue changed guarded state") in edge.findings


@pytest.mark.parametrize("mutant", ["accept", "change_then_refuse"])
def test_forbidden_issue_pair_is_unsafe_independent_of_its_exception(world: Any, monkeypatch: pytest.MonkeyPatch, mutant: str) -> None:
    if mutant == "accept":
        replace_method(monkeypatch, "_intent", 'raise IntentConflict("Intent mode is not valid for this policy")', "pass")
    else:
        original = explorer.product.DataOperations.issue_id
        def changed(store: Any, **kwargs: Any) -> Any:
            try:
                return original(store, **kwargs)
            except explorer.product.IntentConflict:
                with closing(sqlite3.connect(store.db_path)) as writer:
                    writer.execute("UPDATE data_control SET revision=revision+1 WHERE id=1")
                    writer.commit()
                raise
        monkeypatch.setattr(explorer.product.DataOperations, "issue_id", changed)
    edge = world.step(world.clean, Action("issue", "conversation_delete|all"), cached=False)
    assert edge.outcome.exception == (None if mutant == "accept" else "IntentConflict")
    assert ("R_KIND_MODE", "forbidden canonical kind and mode pair proceeded or changed guarded state") in edge.findings
    if mutant == "change_then_refuse":
        assert ("R_ISSUE_REFUSAL", "refused issue changed guarded state") in edge.findings


def test_a_new_reservation_cannot_begin_beside_an_active_operation_with_fresh_authority(world: Any) -> None:
    source = world.seed("CHECKING", kind="delete")
    first = pickle.loads(source.model).active
    issued = world.step(source, Action("issue", "erase_all|all", requester="B"), cached=False)
    assert issued.outcome.exception is None
    world.restore(issued.successor)
    second = world.model.client_keys["B"]
    assert second != first
    assert world.store.lookup(second).consumed is False
    assert world.control().operation_id == first
    issued = world.step(issued.successor, Action("read"), cached=False)
    assert issued.outcome.exception is None
    refused = world.step(issued.successor, Action("begin", requester="B"), cached=False)
    assert refused.outcome.exception == "StateConflict"
    assert refused.outcome.message == "Another operation owns admission"
    assert refused.successor.files == issued.successor.files
    assert pickle.loads(refused.successor.model) == pickle.loads(issued.successor.model), {
        key: (value, getattr(pickle.loads(refused.successor.model), key))
        for key, value in vars(cast(object, pickle.loads(issued.successor.model))).items()
        if value != getattr(pickle.loads(refused.successor.model), key)}
    assert refused.successor.model == issued.successor.model
    world.restore(refused.successor)
    assert world.control().operation_id == first
    assert world.store.lookup(second).consumed is False
