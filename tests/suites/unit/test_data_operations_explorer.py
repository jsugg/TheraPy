"""Record lifecycle exploration with a caller-owned model and concrete states."""
from __future__ import annotations

import ast
import copy
import fcntl
import heapq
import hmac
import json
import os
import pickle
import re
import sqlite3
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, NoReturn, cast
from uuid import UUID, uuid5

import pytest

from tests.suites.unit.data_operations_explorer import (
    IMPORTED_SOURCE_HASH as HELPER_SOURCE_HASH,
)
from tests.suites.unit.data_operations_explorer import (
    Action,
    AuditedRow,
    Connection,
    ControllerCode,
    Edge,
    Outcome,
    Snapshot,
    StatementFault,
    Trace,
    kill_receiving_holder,
)
from tests.utils.control_contract_vectors import (
    IMPORTED_SOURCE_HASH as VECTORS_SOURCE_HASH,
)
from tests.utils.control_contract_vectors import (
    SERVER_ID,
    TEST_KEY,
    BackupBinding,
    BackupReceipt,
    _sign,  # pyright: ignore[reportPrivateUsage]
    assert_vectors,
    verify_receipt,
)
from therapy import data_operations as product
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

Finding = tuple[str, str]
Occurrence = tuple[Finding, dict[str, Any] | None]
OwnerEvent = tuple[str | None, str, int]
Report = dict[str, Any]

IMPLEMENTATION_FILES = dict(source=Path(__file__),
    helper=Path(__file__).with_name("data_operations_explorer.py"),
    vectors=Path(__file__).parents[2] / "utils/control_contract_vectors.py", product=Path(product.__file__),
    registry=Path(__file__).parents[2] / "utils/data_operations_findings.json")
REGISTRY = json.loads(IMPLEMENTATION_FILES["registry"].read_bytes())
KNOWN_FINDINGS: tuple[dict[str, Any], ...] = tuple(dict(entry, classification=kind) for kind in ("K", "N") for entry in REGISTRY[kind])
IMPORTED_IMPLEMENTATION = dict(source=sha256(IMPLEMENTATION_FILES["source"].read_bytes()).hexdigest(),
    helper=HELPER_SOURCE_HASH, vectors=VECTORS_SOURCE_HASH,
    product=sha256(IMPLEMENTATION_FILES["product"].read_bytes()).hexdigest(),
    registry=sha256(IMPLEMENTATION_FILES["registry"].read_bytes()).hexdigest())
IMPORTED_PRODUCT_RUNTIME = ControllerCode(product).resident()


def outage_read_sites(source: str, *, schema_module: bool = False) -> list[int]:
    names = ("outage_started_at", "outage_elapsed_floor")
    if not any(name in source.casefold() for name in names) and "outage" not in source.casefold():
        return []
    tree = ast.parse(source)
    schema: set[ast.AST] = set()
    if schema_module:
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "_SCHEMA" for target in node.targets):
                schema.update(ast.walk(node))
    sites: list[int] = []
    def literal(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = literal(node.left), literal(node.right)
            return None if left is None or right is None else left+right
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join"
            and len(node.args) == 1 and not node.keywords and isinstance(node.args[0], (ast.List, ast.Tuple))):
            separator, parts = literal(node.func.value), [literal(item) for item in node.args[0].elts]
            if isinstance(separator, str) and all(isinstance(item, str) for item in parts):
                return separator.join(cast(list[str], parts))
        return None
    for node in ast.walk(tree):
        if node in schema:
            continue
        token = literal(node)
        if token is None:
            token = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
        if any(name in token.casefold() for name in names):
            sites.append(cast(ast.expr, node).lineno)
    return sites


def assert_declared_fields() -> None:
    approved = {("schema_migrations", "applied_at"): None,
        ("data_control", "outage_elapsed_floor"): "assert_outage_unused",
        ("data_control", "outage_started_at"): "assert_outage_unused"}
    declared = {(entry["table"], entry["field"]): entry.get("guard") for entry in REGISTRY["D"]}
    assert len(REGISTRY["D"]) == 3, "Declared out-of-scope fields differ from the three approved declarations"
    assert declared == approved, "Declared out-of-scope fields differ from the three approved declarations"


def assert_outage_unused() -> None:
    sites: list[tuple[str, int]] = []
    for path in Path(product.__file__).parent.rglob("*.py"):
        sites.extend((str(path), line) for line in outage_read_sites(path.read_text(), schema_module=path == Path(product.__file__)))
    assert not sites, f"Declared unused outage fields are now read: {sites}"


def test_independent_trace_includes_commented_cte_and_batch_writes() -> None:
    trace = Trace()
    with closing(sqlite3.connect(":memory:", isolation_level=None, cached_statements=0)) as raw:
        writer = Connection(raw, trace)
        writer.execute("CREATE TABLE owner(value INTEGER)")
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("/* owner */ INSERT INTO owner VALUES (1)")
        writer.execute("WITH next(value) AS (SELECT 2) INSERT INTO owner SELECT value FROM next")
        writer.executemany("INSERT INTO owner VALUES (?)", [(3,), (4,)])
        writer.commit()
        assert raw.execute("SELECT value FROM owner ORDER BY value").fetchall() == [(1,), (2,), (3,), (4,)]
    assert trace.boundaries == list(trace.independent_boundaries())
    assert len(trace.boundaries) == 6


@pytest.mark.parametrize("side", ["before", "after"])
def test_statement_exception_is_catchable_and_is_not_called_a_crash(side: str) -> None:
    trace = Trace(cut=1, side=side)
    with closing(sqlite3.connect(":memory:", isolation_level=None, cached_statements=0)) as raw:
        raw.execute("CREATE TABLE owner(value INTEGER)")
        writer = Connection(raw, trace)
        with pytest.raises(StatementFault):
            writer.execute("/*owner*/ INSERT INTO owner VALUES (1)")
        writer.execute("INSERT INTO owner VALUES (2)")
        assert trace.fired
        assert raw.execute("SELECT value FROM owner ORDER BY value").fetchall() == ([(2,)] if side == "before" else [(1,), (2,)])
# This is the ruled table, independent of the implementation being checked.
KINDS = ("restore", "export", "delete", "erase", "maintenance", "conversation_delete", "memory_delete", "link_delete", "erase_all", "targeted_purge")
RECEIVING = {"restore", "export"}
WIRE = {"conversation_delete": ("delete_conversation", ("keep_knowledge", "remove_knowledge")),
    "memory_delete": ("delete_memory", ("memory",)), "link_delete": ("delete_link", ("link",)),
    "erase_all": ("erase_all", ("all",)), "targeted_purge": ("targeted_purge", ("matching",))}
RULED: dict[tuple[str | None, str, str], str] = {(None, "BOOT", "OPEN"): "transition"}
for kind in KINDS:
    for source, target in (("DRAINING", "APPLYING"), ("DRAINING", "RESOLVING"), ("APPLYING", "RESOLVING"),
        ("RELOADING", "RETRYING"), ("RETRYING", "RELOADING"), ("RETRYING", "RESOLVING"),
        ("RESOLVING", "RELOADING"), ("RESOLVING", "RETRYING")):
        RULED[kind, source, target] = "transition"
    RULED[kind, "CHECKING", "DRAINING"] = "transition" if kind in RECEIVING else "record_backup_receipt"
    if kind in RECEIVING:
        RULED[kind, "RECEIVING", "CHECKING"] = "begin_checking"
RULED["erase", "OTHER", "APPLYING"] = "transaction"
REFUSALS = {"StateConflict", "IntentConflict", "AlreadyConsumed", "UnknownOperation", "ControlDamaged", "OwnershipRequired", "BlockingIOError", "StorageUnavailable", "SourceUnavailable"}
TRANSACTION_VARIANTS = ("success", "cte", "batch", "no_sql", "ddl", "nested_exception", "catch_fault", "lost_ack", "owed", "bad_disposition", "pending", "blocking", "empty_store", "executable_retention", "retained", "partial", "two_items")


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def constraint_refusal_codes(table: str, column: str, value: Any, row: Mapping[str, Any], active: object, not_null: bool) -> set[int]:
    expected: set[int] = set()
    null = value is None or type(value) is float and value != value
    try:
        number = float(cast(Any, value))
    except (TypeError, ValueError):
        number = None
    if null and not_null:
        expected.add(sqlite3.SQLITE_CONSTRAINT_NOTNULL)
    if table in {"data_control", "data_recovery_evidence"} and column == "id":
        if number is None or not number.is_integer():
            expected.add(sqlite3.SQLITE_MISMATCH)
        elif number != 1:
            expected.add(sqlite3.SQLITE_CONSTRAINT_CHECK)
    if not null and (table, column) in {("data_control", "overdue"), ("data_control", "legacy_retired"), ("data_operation_ids", "consumed")} and number not in {0, 1}:
        expected.add(sqlite3.SQLITE_CONSTRAINT_CHECK)
    if table == "data_control" and column in {"active_epoch", "revision"} and number is not None and number < 0:
        expected.add(sqlite3.SQLITE_CONSTRAINT_CHECK)
    if (table == "data_operations" and column == "phase" and not null
        and row["phase"] in {"COMPLETED", "NOT_APPLIED"} and active is not None and row["id"] != active
        and value not in {"COMPLETED", "NOT_APPLIED"}):
        expected.add(sqlite3.SQLITE_CONSTRAINT_UNIQUE)
    return expected


def typed_value(value: object) -> tuple[type[Any], Any]:
    if is_dataclass(value):
        return type(value), tuple((item.name, typed_value(getattr(value, item.name))) for item in fields(value))
    if isinstance(value, dict):
        mapping = cast(dict[Any, Any], value)
        return type(mapping), tuple((typed_value(key), typed_value(item)) for key, item in mapping.items())
    if isinstance(value, (list, tuple)):
        sequence = cast(list[Any] | tuple[Any, ...], value)
        return type(sequence), tuple(typed_value(item) for item in sequence)
    if isinstance(value, (set, frozenset)):
        members = cast(set[Any] | frozenset[Any], value)
        return type(members), frozenset(typed_value(item) for item in members)
    return type(value), value


def mutable_aliases(value: Any) -> tuple[tuple[tuple[str, ...], ...], ...]:
    references: dict[int, list[tuple[str, ...]]] = {}
    def visit(item: object, path: tuple[str, ...]) -> None:
        children: list[tuple[str, Any]]
        if is_dataclass(item):
            mutable = not cast(Any, item).__dataclass_params__.frozen
            children = [("field:" + entry.name, getattr(item, entry.name)) for entry in fields(item)]
        elif isinstance(item, dict):
            mutable = True
            children = [(side + str(index), entry) for index, pair in enumerate(cast(dict[Any, Any], item).items())
                for side, entry in zip(("key:", "value:"), pair, strict=True)]
        elif isinstance(item, (list, tuple, set, frozenset)):
            mutable = isinstance(item, (list, set))
            sequence = cast(list[Any] | tuple[Any, ...] | set[Any] | frozenset[Any], item)
            values = sorted(sequence, key=lambda entry: repr(typed_value(entry))) if isinstance(sequence, (set, frozenset)) else sequence
            children = [("index:" + str(index), entry) for index, entry in enumerate(values)]
        else:
            return
        if mutable:
            references.setdefault(id(cast(object, item)), []).append(path)
        for name, child in children:
            visit(child, path + (name,))
    visit(value, ())
    return tuple(sorted(tuple(paths) for paths in references.values() if len(paths) > 1))


@dataclass(frozen=True)
class ReservationRequest:
    nonce: str
    kind: str
    encoded_intent: bytes

    def arguments(self) -> dict[str, Any]:
        return dict(nonce=self.nonce, kind=self.kind, intent=json.loads(self.encoded_intent))


@dataclass
class Ticket:
    key: str
    kind: str
    intent: dict[str, Any]
    digest: str
    wire: BackupBinding | None = None
    consumed: bool = False
    committed: bool = False
    outcome: str | None = None
    phase: str | None = None
    attempt: str | None = None
    deadline: float | None = None
    stage_start: float | None = None
    expired: bool = False
    expired_wall: float | None = None
    ack_wall: float | None = None
    ack: dict[str, Any] | None = None
    bundle: dict[str, Any] | None = None
    submission: dict[str, Any] | None = None
    expected_owner: list[OwnerEvent] = field(default_factory=list[OwnerEvent])
    commit_request: int | None = None
    forgotten: bool = False
    archive_state: str = "none"


@dataclass
class Shadow:
    boot: str = str(UUID(int=1001))
    installation: str | None = None
    recorded_boot: str | None = None
    epoch: int = 0
    revision: int = 0
    phase: str = "BOOT"
    wall: float = 100.0
    monotonic: float = 100.0
    configured: tuple[str, ...] = ("1", "2")
    next_uuid: int = 10000
    tickets: dict[str, Ticket] = field(default_factory=dict[str, Ticket])
    clients: dict[str, product.Control] = field(default_factory=dict[str, product.Control])
    client_keys: dict[str, str] = field(default_factory=dict[str, str])
    active: str | None = None
    owner_events: list[OwnerEvent] = field(default_factory=list[OwnerEvent])
    owner_targets: list[tuple[int, str, str]] = field(default_factory=lambda: [(7, str(UUID(int=777)), "kept")])
    unique_index: bool = False
    certificate: dict[str, Any] | None = None
    proof_generation: int = 0
    generation: str | None = None
    held_shared: bool = False
    verifier_store: str = "honest"
    verifier_worker: str = "honest"
    verifier_backup: str = "honest"
    offline: bool = False
    settled: set[tuple[str | None, str]] = field(default_factory=set[tuple[str | None, str]])
    tampered: bool = False
    fault_control: product.Control | None = None
    fault_source_healthy: bool = False
    observed_receiving_death: bool = False
    reservations: dict[str, ReservationRequest] = field(default_factory=dict[str, ReservationRequest])


class Explorer:
    VERSION = 5
    ARCHIVE_BYTES = b'{"owner":"saved archive"}'
    root: Path
    model: Shadow
    trace: Trace
    observed: dict[str, Any]
    cache: dict[tuple[str, Action, tuple[Any, Any] | None], Edge]
    findings: dict[Finding, tuple[Action, ...]]
    occurrences: dict[tuple[Finding, str], tuple[Action, ...]]
    refusal_reports: list[Report]
    receiving_crash_reports: list[Report]
    guard_reads: list[str]
    current_findings: list[Finding]
    current_occurrences: list[Occurrence]
    executions: int
    held: int | None
    owner: DataDirOwnership
    store: product.DataOperations
    initial_trace: tuple[Any, ...]
    clean: Snapshot
    submitted: Any
    delivered: dict[str, Any] | None
    current_action: Action
    planned_owner: list[OwnerEvent]
    checked_action: Action | None
    field_acceptance: str
    key_observations: dict[str, dict[str, Any]]

    def __init__(self, root: Path | str, *, initialize: bool = True) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.model = Shadow()
        self.trace = Trace()
        self.observed = {}
        self.cache, self.findings = {}, {}
        self.occurrences = {}
        self.refusal_reports = []
        self.receiving_crash_reports = []
        self.guard_reads = []
        self.current_findings, self.current_occurrences = [], []
        self.executions = 0
        self.held = None
        owner = DataDirOwnership.take(ownership_lock(self.root / "voice-workers.json"))
        assert owner is not None
        self.owner = owner
        self.store = self.controller()
        if initialize:
            outcome = self.call(lambda: self.store.initialize(self.owner, boot_id=self.model.boot))
            assert outcome.exception is None, outcome
            control = pickle.loads(cast(bytes, outcome.value))
            self.model.installation = control.installation_id
            self.model.recorded_boot = control.main_boot_id
            self.model.generation = str(UUID(int=self.model.next_uuid))
            self.model.clients = {"A": control, "B": control}
            with closing(sqlite3.connect(self.store.db_path)) as writer:
                writer.execute("CREATE TABLE owner_events(operation_id TEXT, value TEXT, expected_epoch INTEGER NOT NULL)")
                writer.execute("CREATE TABLE owner_targets(id INTEGER PRIMARY KEY,incarnation TEXT NOT NULL,value TEXT NOT NULL)")
                writer.execute("INSERT INTO owner_targets VALUES (?,?,?)", self.model.owner_targets[0])
                writer.commit()
            self.initial_trace = tuple(self.trace.boundaries)
            self.trace = Trace()
            self.clean = self.snapshot()

    def close(self) -> None:
        if self.held is not None:
            os.close(self.held)
            self.held = None
        self.owner.release()

    def identifier(self) -> UUID:
        self.model.next_uuid += 1
        return UUID(int=self.model.next_uuid)

    def controller(self, *, required_workers: tuple[str, ...] | None = None, clock: Callable[[], float] | None = None) -> product.DataOperations:
        engine = self
        def stage_clock() -> float:
            self.trace.clock_samples += 1
            return self.model.wall
        store = product.DataOperations(self.root, backup_server=SERVER_ID,
            clock=stage_clock if clock is None else clock,
            required_workers=self.model.configured if required_workers is None else required_workers,
            verify_backup=self.verify_backup if self.model.verifier_backup != "absent" else None,
            verify_workers=self.verify_workers if self.model.verifier_worker != "absent" else None,
            verify_recovery=self.verify_store if self.model.verifier_store != "absent" else None,
            recovery_actions=product.RecoveryActions(self.validate_archive, self.apply_archive, self.apply_recovery_local, self.settle_archive))
        def connect(*, readonly: bool = False) -> Any:
            mode = "ro" if readonly else "rw"
            raw = sqlite3.connect(f"{store.db_path.as_uri()}?mode={mode}", uri=True, timeout=0.1,
                isolation_level=None, cached_statements=0)
            trace = engine.trace
            trace.outage_reads = engine.guard_reads
            raw.row_factory = lambda cursor, values: AuditedRow(sqlite3.Row(cursor, values), trace)
            raw.execute("PRAGMA foreign_keys=ON")
            if not readonly:
                raw.execute("PRAGMA synchronous=FULL")
            return Connection(raw, engine.trace)
        store._connect = connect  # pyright: ignore[reportPrivateUsage]
        revoke = store._revoke_evidence  # pyright: ignore[reportPrivateUsage]
        def observed_revocation(writer: Any) -> None:
            previous = self.model.next_uuid
            revoke(writer)
            writer.proposed_generations.append(str(UUID(int=self.model.next_uuid)) if self.model.next_uuid > previous else None)
        store._revoke_evidence = observed_revocation  # pyright: ignore[reportPrivateUsage]
        return store

    def call(self, callback: Callable[[], object]) -> Outcome:
        previous = product.uuid4
        product.uuid4 = self.identifier
        try:
            return Outcome.returned(callback())
        except Exception as error:
            return Outcome.raised(error)
        finally:
            product.uuid4 = previous

    def snapshot(self, path: tuple[Action, ...] = ()) -> Snapshot:
        files = tuple((str(path.relative_to(self.root)), path.read_bytes())
            for path in sorted(self.root.rglob("*")) if path.is_file())
        physical = tuple((str(path.relative_to(self.root)), path.stat().st_dev, path.stat().st_ino, path.stat().st_mode)
            for path in sorted(self.root.rglob("*")) if path.is_file())
        return Snapshot(files, physical, pickle.dumps(self.model, protocol=5), tuple(path))

    def restore(self, snapshot: Snapshot) -> None:
        if self.held is not None:
            os.close(self.held)
            self.held = None
        expected = dict(snapshot.files)
        for path in self.root.rglob("*"):
            if path.is_file() and str(path.relative_to(self.root)) not in expected:
                path.unlink()
        for relative, data in snapshot.files:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists() or path.read_bytes() != data:
                path.write_bytes(data)
        self.model = pickle.loads(snapshot.model)
        if self.model.held_shared:
            self.held = os.open(self.root / ".data-operation.lock", os.O_RDONLY)
            fcntl.flock(self.held, fcntl.LOCK_SH)
        self.trace = Trace()
        self.store = self.controller()

    def actual(self, table: str) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.store.db_path)) as reader:
            reader.row_factory = sqlite3.Row
            return [dict(row) for row in reader.execute(f'SELECT rowid AS __rowid__,* FROM "{table}" ORDER BY rowid')]

    def control(self) -> product.Control:
        value = self.store.read()
        return getattr(value, "control", value)

    def capabilities(self) -> dict[str, bool]:
        value: Any = self.store.read()
        if hasattr(value, "control"):
            return {"text": value.text_ready, "voice": value.voice_ready}
        return self.store.capabilities()

    def verify_backup(self, receipt: dict[str, Any]) -> Any:
        if self.model.verifier_backup == "raises":
            raise RuntimeError("backup verification failed")
        if self.model.verifier_backup == "wrong_result":
            return True
        ticket = self.model.tickets[receipt["operation_id"]]
        if ticket.wire is not None:
            proof = BackupReceipt(receipt["server"], receipt["installation"], receipt["operation_id"],
                receipt["binding_digest"], receipt["receipt"], receipt["signature"])
            if not verify_receipt(proof, ticket.wire, server_id=SERVER_ID, auth_key=TEST_KEY):
                raise ValueError("Unauthenticated backup acknowledgement")
        else:
            signature = _sign(TEST_KEY, "receipt", SERVER_ID, cast(str, self.model.installation), ticket.key, ticket.digest, receipt["receipt"])
            if not hmac.compare_digest(receipt.get("signature", ""), signature):
                raise ValueError("Unauthenticated local test-kind receipt")
        self.observed["backup"] = True
        return None

    def verify_store(self, reader: sqlite3.Connection, state: product.Control, work: dict[str, Any]) -> Any:
        if self.model.verifier_store == "raises":
            raise RuntimeError("store verifier failed")
        if self.model.verifier_store == "wrong_result":
            return True
        descriptor = os.open(self.root / ".data-operation.lock", os.O_RDONLY)
        excluded = False
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                excluded = True
        finally:
            os.close(descriptor)
        if not excluded or self.model.held_shared:
            raise ValueError("No exclusive physical recovery witness")
        self.observed["store"] = dict(boot=self.model.boot, epoch=self.model.epoch, operation=state.operation_id,
            attempt=state.attempt_id, generation=self.model.proof_generation,
            durable_generation=self.trace.committed_generations[-1] if self.trace.committed_generations else self.model.generation,
            blocking=sorted(key for key, item in work.items() if item.get("blocks_reads") and item.get("state") == "pending"))
        self.observed["store_observed_at_revision"] = self.trace.committed_revisions
        return None

    def verify_workers(self, state: product.Control, proofs: tuple[dict[str, Any], ...]) -> Any:
        shape = self.model.verifier_worker
        if shape == "raises":
            raise RuntimeError("worker verifier failed")
        invalid = {"string": "12", "boolean": True, "list": ["1", "2"], "tuple": ("1", "2"),
            "mapping": {"1": True}, "integer": 2, "none": None, "frozenset": frozenset({"1", "2"})}
        if shape in invalid:
            return invalid[shape]
        for proof in proofs:
            if (proof["installation"], proof["epoch"], proof["boot"], proof["protocol"], proof["proof_generation"]) != (
                self.model.installation, self.model.epoch, self.model.boot, 1, self.model.proof_generation):
                raise ValueError("Stale worker observation")
        slots = {proof["slot"] for proof in proofs}
        if slots == set(self.model.configured) and len(slots) == len(proofs):
            self.observed["workers"] = copy.deepcopy(proofs)
        return slots

    def key_for(self, action: Action) -> str:
        keys = list(self.model.tickets)
        if action.reference == "unknown" or not keys:
            return str(UUID(int=999))
        if action.reference in {"first", "K1"}:
            return keys[0]
        if action.reference in {"second", "K2"}:
            return keys[min(1, len(keys)-1)]
        if action.reference in {"A", "B"}:
            return self.model.client_keys.get(action.reference, keys[-1])
        if action.name == "begin":
            return self.model.client_keys.get(action.requester, keys[-1])
        return self.model.active or self.model.client_keys.get(action.requester, keys[-1])

    def expected(self, action: Action) -> product.Control:
        current = self.control()
        if action.reference in self.model.clients:
            selected = self.model.clients[action.reference]
            self.observed["fence"] = selected == current
            return selected
        changes = {"wrong_installation": {"installation_id": str(UUID(int=999))},
            "wrong_epoch": {"active_epoch": current.active_epoch+1}, "wrong_boot": {"main_boot_id": str(UUID(int=999))},
            "wrong_revision": {"revision": current.revision+1}, "wrong_attempt": {"attempt_id": str(UUID(int=999))}}
        selected = replace(current, **changes[action.reference]) if action.reference in changes else current
        self.observed["fence"] = selected == current
        return selected

    def acknowledge(self, key: str) -> dict[str, Any]:
        ticket = self.model.tickets.get(key)
        receipt_id = str(UUID(int=666))
        digest = sha256(b"unknown-key").hexdigest() if ticket is None else ticket.wire.digest if ticket.wire is not None else ticket.digest
        return dict(server=SERVER_ID, installation=self.model.installation, operation_id=key, binding_digest=digest,
            receipt=receipt_id, signature=_sign(TEST_KEY, "receipt", SERVER_ID, cast(str, self.model.installation), key, digest, receipt_id))

    def prepare_intent(self, kind: str, mode: str) -> dict[str, Any]:
        legacy = {"conversation_delete": "session", "memory_delete": "node", "link_delete": "edge", "targeted_purge": "purge"}
        local = legacy.get(kind, "all") if mode == "legacy" else mode
        intent = dict(installation=self.model.installation, epoch=self.model.epoch, table=None, key=None,
            incarnation=None, key_column=None, incarnation_column=None, mode=local, policy="default-v1")
        if local != "all":
            intent.update(table="owner_targets", key=7, incarnation=self.model.owner_targets[0][1],
                key_column="id", incarnation_column="incarnation")
        return intent

    def bundle(self, variant: str) -> dict[str, Any]:
        accepted: dict[str, dict[str, Any]]
        external: dict[str, dict[str, Any]]
        retention: dict[str, dict[str, Any]]
        accepted, external, retention = {}, {}, {}
        if variant in {"owed", "bad_disposition", "two_items"}:
            accepted = {"input-a": dict(source_incarnation="source-a", state="owed")}
            if variant == "bad_disposition":
                del accepted["input-a"]["source_incarnation"]
            if variant == "two_items":
                accepted["input-b"] = dict(source_incarnation="source-b", state="delivery_unknown")
        if variant in {"pending", "blocking", "empty_store", "two_items", "executable_retention"}:
            external = {"object-a": dict(store="" if variant == "empty_store" else "synthetic", identity="held-object-a", state="pending",
                blocks_reads=variant == "blocking", **{"class": "executable"})}
        if variant == "executable_retention":
            retention, external = external, {}
        if variant in {"retained", "partial"}:
            retention = {"retained-a": dict(state="retained", reason="authorized-expiry" if variant == "retained" else "backend-stopped",
                **{"class": "authorized_retention" if variant == "retained" else "non_actionable_partial"})}
        return dict(external_work=external, accepted_work=accepted, retention=retention)

    def recovery_payload(self, action: Action, state: product.Control) -> dict[str, Any]:
        ticket = self.model.tickets.get(cast(str, state.operation_id))
        slots = self.model.configured[:-1] if action.argument == "missing_slot" else self.model.configured
        proofs = tuple(dict(slot=slot, installation=self.model.installation, epoch=self.model.epoch, boot=self.model.boot,
            protocol=1, incarnation=f"worker-{slot}-epoch-{self.model.epoch}", key_digest=f"key-{self.model.epoch}",
            proof_generation=self.model.proof_generation) for slot in slots)
        if self.model.verifier_worker == "absent":
            proofs = ()
        if action.argument == "old_boot":
            proofs = tuple(dict(proof, boot=str(UUID(int=999))) for proof in proofs)
        if action.argument == "old_epoch":
            proofs = tuple(dict(proof, epoch=max(0, self.model.epoch-1)) for proof in proofs)
        work: dict[str, Any] = copy.deepcopy(ticket.bundle["external_work"] if ticket and ticket.bundle else {})
        for item in work.values():
            if action.argument == "full" and item["class"] == "executable":
                item["state"] = "done"
        return dict(worker_proofs=proofs, external_work=work)

    def crash_receiving(self) -> product.Control:
        if self.model.phase != "RECEIVING":
            raise product.StateConflict("Receiving death requires an unfinished receiving operation")
        self.owner.release()
        try:
            report = kill_receiving_holder(self.root, self.model.active)
        finally:
            owner = DataDirOwnership.take(ownership_lock(self.root / "voice-workers.json"))
            assert owner is not None
            self.owner = owner
        self.receiving_crash_reports.append(report)
        self.model.observed_receiving_death = True
        self.model.boot = str(self.identifier())
        self.model.certificate = None
        self.store = self.controller()
        return self.store.initialize(self.owner, boot_id=self.model.boot)

    def validate_archive(self, source: BinaryIO) -> None:
        if source.read() != self.ARCHIVE_BYTES:
            raise ValueError("The submitted test archive bytes differ")
        self.observed["archive_validated"] = True
        if self.current_action.argument == "stage_only":
            raise RuntimeError("upload stopped before acceptance")

    def apply_archive(self, writer: product.OwnerWriter, source: BinaryIO) -> product.OperationBundle:
        if source.read() != self.ARCHIVE_BYTES:
            raise ValueError("Elected recovery read different archive bytes")
        ticket = self.model.tickets[cast(str, self.model.active)]
        event = (ticket.key, "saved archive", ticket.intent["epoch"] + 1)
        self.submitted = self.bundle("success")
        ticket.submission = copy.deepcopy(self.submitted)
        ticket.expected_owner = [*self.model.owner_events, event]
        writer.execute("INSERT INTO owner_events VALUES (?,?,?)", event)
        return product.OperationBundle(**self.submitted)

    def apply_recovery_local(self, writer: product.OwnerWriter, state: product.Control, intent: dict[str, object]) -> product.OperationBundle:
        raise product.StateConflict("The explorer archive fixture has no local apply adapter")

    def settle_archive(self, state: product.Control, work: dict[str, object]) -> product.RecoveryProofs:
        ticket = self.model.tickets[cast(str, self.model.active)]
        if not ticket.committed and any(key == ticket.key for key, _ in self.trace.committed_attempts):
            self.commit_model(ticket.key, self.submitted, "success")
        self.model.proof_generation += 1
        self.model.certificate = None
        payload = self.recovery_payload(Action("recovery", "full"), state)
        for identity, item in payload["external_work"].items():
            if item["class"] == "executable" and item["state"] == "done":
                self.model.settled.add((ticket.key, identity))
        return product.RecoveryProofs(**payload)

    def nonce_request(self, action: Action, *, retain: bool = True) -> dict[str, Any]:
        actor, argument = action.requester, action.argument
        saved = self.model.reservations.get(actor)
        if saved is None:
            kind, _, mode = argument.partition("|")
            kind, mode = (kind, mode) if mode else ("export", "all")
            nonce = str(UUID(int={"A": 7001, "B": 7002}[actor]))
            saved = ReservationRequest(nonce, kind, canonical(self.prepare_intent(kind, mode)).encode())
            if retain:
                self.model.reservations[actor] = saved
        submitted = saved.arguments()
        if argument == "changed_kind":
            submitted["kind"] = "restore" if saved.kind == "export" else "export"
        elif argument == "changed_intent":
            changed = self.prepare_intent(saved.kind, "single" if submitted["intent"]["mode"] == "all" else "all")
            submitted["intent"] = changed
        return submitted

    def invoke(self, action: Action) -> object:
        name, argument = action.name, action.argument
        if name == "inspect_status":
            key = self.key_for(action) if argument == "key" else None
            return self.store.inspect_status(self.owner, key)
        if name == "crash_receiving":
            return self.crash_receiving()
        if name == "abort_receiving":
            return self.store.abort_receiving(self.expected(action), ownership=self.owner)
        if name == "accept_restore":
            return self.store.accept_restore(self.expected(action), BytesIO(self.ARCHIVE_BYTES), ownership=self.owner)
        if name == "recover_owner":
            return self.store.recover_owner(product.ResumeOperation(self.expected(action)), self.owner)
        if name == "archive_fault":
            ticket = self.model.tickets[cast(str, self.model.active)]
            assert ticket.archive_state in {"accepted", "accepted_missing"}
            assert not ticket.committed
            if argument == "missing":
                (self.root / f".restore-{ticket.key}.json").unlink()
                ticket.archive_state = "accepted_missing"
            else:
                assert argument == "uuid4"
                with closing(sqlite3.connect(self.store.db_path)) as writer:
                    writer.execute("UPDATE data_operations SET attempt_id=? WHERE id=?",
                        ("00000000-0000-4000-8000-000000000123", ticket.key))
                    writer.commit()
            return None
        if name == "damage":
            self.model.fault_source_healthy = self.call(self.store.check_integrity).exception is None
            control = self.call(self.control)
            self.model.fault_control = None if control.exception else pickle.loads(cast(bytes, control.value))
            table, identity, row_id, column, value = json.loads(argument)
            with closing(sqlite3.connect(self.store.db_path)) as writer:
                writer.execute("PRAGMA foreign_keys=OFF")
                writer.execute(f'UPDATE "{table}" SET "{column}"=? WHERE "{identity}"=?', (value, row_id))
                writer.commit()
            self.model.tampered = True
            return None
        if name in {"read", "capabilities", "integrity", "lookup", "read_operation"}:
            if name == "read":
                return self.store.read()
            if name == "capabilities":
                return self.capabilities()
            if name == "integrity":
                return self.store.check_integrity()
            return getattr(self.store, name)(self.key_for(action))
        if name == "freeze_nonce":
            self.nonce_request(action)
            return None
        if name == "issue_nonce":
            self.submitted = self.nonce_request(action)
            return self.store.issue_reservation(**copy.deepcopy(self.submitted))
        if name == "issue":
            kind, mode = argument.split("|")
            self.submitted = (kind, mode, self.prepare_intent(kind, mode))
            return self.store.issue_id(kind=kind, intent=self.submitted[2])
        if name == "begin":
            key = self.key_for(action)
            ticket = self.model.tickets.get(key)
            kind = argument or (ticket.kind if ticket else "restore")
            intent = None if ticket is None else copy.deepcopy(ticket.intent)
            if action.reference == "changed_mode" and intent is not None:
                intent["mode"] = "remove_knowledge" if intent["mode"] != "remove_knowledge" else "keep_knowledge"
            return self.store.begin(key, kind=kind, expected=self.expected(action), intent=intent)
        if name == "begin_checking":
            return self.store.begin_checking(self.expected(action))
        if name == "transition":
            return self.store.transition(self.expected(action), phase=argument)
        if name == "ack":
            key = self.key_for(action)
            receipt = self.acknowledge(key)
            ticket = self.model.tickets.get(key)
            if argument in {"late", "exact"} and ticket is not None and ticket.deadline is not None:
                self.model.wall = ticket.deadline + (argument == "late")
            if argument in {"wrong_digest", "wrong_key", "wrong_server", "wrong_installation", "wrong_signature"}:
                field_name = {"wrong_digest": "binding_digest", "wrong_key": "operation_id", "wrong_server": "server",
                    "wrong_installation": "installation", "wrong_signature": "signature"}[argument]
                receipt[field_name] = "a"*64 if field_name in {"binding_digest", "signature"} else str(UUID(int=999))
            self.delivered = copy.deepcopy(receipt)
            self.observe_expiry()
            return self.store.record_backup_receipt(self.expected(action), receipt)
        if name == "timeout":
            self.observe_expiry()
            return self.store.record_proved_unapplied(self.expected(action), ownership=self.owner)
        if name == "transaction":
            self.trace.lose_commit_ack = argument == "lost_ack"
            expected = self.expected(action)
            key = expected.operation_id
            ticket = self.model.tickets.get(cast(str, key))
            submitted = self.bundle(argument)
            self.submitted = copy.deepcopy(submitted)
            self.planned_owner = list(self.model.owner_events)
            if argument != "no_sql":
                self.planned_owner.append((key, "changed", self.model.epoch + (ticket is not None and ticket.kind == "restore")))
            def body(writer: product.OwnerWriter) -> product.OperationBundle:
                self.observed["body_entered"] = True
                if ticket is not None:
                    ticket.submission = copy.deepcopy(submitted)
                    ticket.expected_owner = list(self.planned_owner)
                if argument != "no_sql":
                    values = self.planned_owner[-1]
                    sql = "/* owner statement */ INSERT INTO owner_events VALUES (?,?,?)"
                    if argument == "cte":
                        sql = "WITH item(a,b,c) AS (SELECT ?,?,?) INSERT INTO owner_events SELECT a,b,c FROM item"
                    with writer:
                        if argument == "catch_fault":
                            sql = "/* owner retry */ INSERT INTO owner_events SELECT ?,?,? WHERE NOT EXISTS (SELECT 1 FROM owner_events WHERE operation_id=?)"
                            values = (*values, key)
                            try:
                                writer.execute(sql, values)
                            except StatementFault:
                                self.observed["caught_fault"] = True
                                writer.execute(sql, values)
                        elif argument == "batch":
                            writer.executemany(sql, [values])
                        else:
                            writer.execute(sql, values)
                    if argument == "nested_exception":
                        raise StatementFault("callback raised after nested helper")
                    if argument == "ddl":
                        writer.execute("CREATE UNIQUE INDEX owner_once ON owner_events(value)")
                return product.OperationBundle(**submitted)
            return self.store.transaction(expected, body)
        if name == "recovery":
            state = self.expected(action)
            ticket = self.model.tickets.get(cast(str, state.operation_id))
            current = self.control()
            if state == current and ticket is not None and ticket.committed and self.model.phase in {"RELOADING", "RETRYING", "RESOLVING"}:
                self.model.proof_generation += 1
                self.model.certificate = None
            payload = self.recovery_payload(action, state)
            proofs, work = payload["worker_proofs"], payload["external_work"]
            for key, item in work.items():
                if argument == "full" and item["class"] == "executable":
                    self.model.settled.add((state.operation_id, key))
            self.submitted = dict(proofs=copy.deepcopy(proofs), work=work)
            return self.store.record_recovery(state, ownership=self.owner, **payload)
        if name == "finish":
            return self.store.finish(self.expected(action), outcome=argument or "complete")
        if name in {"forget", "abandon"}:
            return getattr(self.store, "forget_details" if name == "forget" else "abandon_id")(self.key_for(action))
        if name == "clock":
            ticket = self.model.tickets.get(cast(str, self.model.active))
            if argument == "advance" and ticket and ticket.deadline is not None:
                self.model.wall = ticket.deadline + 1
                self.model.monotonic += 31
            elif argument == "back":
                self.model.wall -= 11
            elif argument == "inside" and ticket and ticket.stage_start is not None:
                self.model.wall = ticket.stage_start + 20
            self.observe_expiry()
            return None
        if name == "workers":
            self.model.configured = tuple(argument.split(","))
            self.store = self.controller()
            return self.store.initialize(self.owner, boot_id=self.model.boot)
        if name == "initialize":
            self.store = self.controller()
            return self.store.initialize(self.owner, boot_id=self.model.boot)
        if name == "reboot":
            self.model.boot = str(self.identifier())
            self.model.certificate = None
            if argument == "earlier":
                self.model.wall = 90.0
            self.store = self.controller()
            self.observe_expiry()
            return self.store.initialize(self.owner, boot_id=self.model.boot)
        if name == "verifier":
            field_name, mode = argument.split(":")
            setattr(self.model, "verifier_"+field_name, mode)
            self.store = self.controller()
            return None
        if name == "offline":
            self.model.offline = argument == "yes"
            self.store = self.controller()
            return None
        if name == "hold":
            self.model.held_shared = argument == "yes"
            if self.held is not None:
                os.close(self.held)
                self.held = None
            if self.model.held_shared:
                self.held = os.open(self.root / ".data-operation.lock", os.O_RDONLY)
                fcntl.flock(self.held, fcntl.LOCK_SH)
            return None
        if name == "replace_target":
            incarnation = str(self.identifier())
            with closing(sqlite3.connect(self.store.db_path)) as writer:
                writer.execute("UPDATE owner_targets SET incarnation=?,value='replacement' WHERE id=7", (incarnation,))
                writer.commit()
            self.model.owner_targets = [(7, incarnation, "replacement")]
            return None
        raise ValueError(f"Unknown explorer action {action}")

    def observe_expiry(self) -> None:
        for ticket in self.model.tickets.values():
            if ticket.phase == "CHECKING" and ticket.deadline is not None and self.model.wall >= ticket.deadline:
                ticket.expired = True
                if ticket.expired_wall is None:
                    ticket.expired_wall = self.model.wall

    def model_after(self, action: Action, outcome: Outcome) -> None:
        if self.trace.committed_generations:
            self.model.generation = self.trace.committed_generations[-1]
            self.model.certificate = None
        value: Any = None if outcome.exception else pickle.loads(cast(bytes, outcome.value))
        if outcome.exception:
            if (action.name == "accept_restore" and action.argument == "stage_only"
                and self.observed.get("archive_validated")):
                self.model.tickets[cast(str, self.model.active)].archive_state = "staged"
            if action.name == "recover_owner" and self.model.active is not None:
                key = self.model.active
                if self.model.tickets[key].archive_state == "accepted" and any(
                    operation == key for operation, _ in self.trace.committed_attempts
                ) and not self.model.tickets[key].committed:
                    self.commit_model(key, self.submitted, "success")
                # The first revision committed after store verification publishes readiness, before finish.
                if self.observed.get("store") and self.trace.committed_revisions > self.observed["store_observed_at_revision"]:
                    self.record_observed_certificate()
            if action.name == "ack" and action.argument == "timely" and self.delivered and self.model.active == self.delivered["operation_id"]:
                ticket = self.model.tickets[cast(str, self.model.active)]
                if (not ticket.expired and ticket.wire is not None and ticket.phase == "CHECKING"
                    and self.observed.get("fence") is True and self.model.verifier_backup == "honest"
                    and self.model.recorded_boot == self.model.boot):
                    self.violation("R_ACK", "authentic canonical acknowledgement was refused")
            if action.name == "transaction" and self.observed.get("body_entered"):
                key = self.key_for(action)
                if key in self.model.tickets and not self.model.tickets[key].committed:
                    proof = self.call(lambda: self.store.lookup(key))
                    if not proof.exception and pickle.loads(cast(bytes, proof.value)).committed_epoch is not None:
                        self.commit_model(key, self.submitted, action.argument)
            return
        state = getattr(value, "control", value)
        if self.observed.get("fence") is False:
            self.violation("R_FENCE", "a stale expected control authorized a successful mutation")
            return
        if action.name in {"transition", "begin_checking"}:
            ticket = self.model.tickets.get(cast(str, self.model.active))
            kind = None if ticket is None else ticket.kind
            target = "CHECKING" if action.name == "begin_checking" else action.argument
            if RULED.get((kind, self.model.phase, target)) != action.name:
                self.violation("I7", "successful transition is outside the independently ruled graph")
                return
            if ticket is None:
                self.model.phase = target
        if action.name == "issue":
            kind, mode, intent = self.submitted
            digest = sha256(canonical(intent).encode()).hexdigest()
            wire = None
            if kind in WIRE:
                wire_kind, modes = WIRE[kind]
                wire_mode = modes[0] if mode == "legacy" else mode
                wire = BackupBinding(cast(str, self.model.installation), value, wire_kind, str(UUID(int=333)) if intent["table"] else cast(str, self.model.installation),
                    self.model.owner_targets[0][1] if intent["table"] else cast(str, self.model.installation),
                    self.model.epoch, wire_mode, 1)
            self.model.tickets[value] = Ticket(value, kind, copy.deepcopy(intent), digest, wire)
            self.model.client_keys[action.requester] = value
            self.model.clients.setdefault(f"K{len(self.model.tickets)}", self.model.clients[action.requester])
        if action.name == "read":
            self.model.clients[action.requester] = state
        if action.name == "begin":
            self.model.observed_receiving_death = False
            key = self.key_for(action)
            ticket = self.model.tickets.get(key)
            if ticket:
                ticket.consumed, ticket.phase = True, "RECEIVING" if ticket.kind in RECEIVING else "CHECKING"
                ticket.attempt = state.attempt_id
                self.model.active, self.model.phase = key, ticket.phase
                self.model.clients[f"K{list(self.model.tickets).index(key)+1}"] = state
                self.stage(ticket, ticket.phase)
        if action.name == "accept_restore":
            ticket = self.model.tickets.get(cast(str, self.model.active))
            if (ticket is None or ticket.kind != "restore" or self.model.phase != "RECEIVING"
                or not self.observed.get("archive_validated")):
                self.violation("R_ARCHIVE", "accepted archive lacks a current validated restore upload")
                return
            ticket.archive_state = "accepted"
            ticket.phase = self.model.phase = "CHECKING"
            self.stage(ticket, "CHECKING")
            self.check_accepted_attempt(ticket, state, "CHECKING")
        if action.name == "recover_owner":
            self.model_recovered_archive(state)
        if action.name in {"begin_checking", "transition", "ack"} and self.model.active:
            ticket = self.model.tickets[self.model.active]
            target = "CHECKING" if action.name == "begin_checking" else "DRAINING" if action.name == "ack" else action.argument
            if action.name == "ack":
                if ticket.expired:
                    self.violation("I5", "expired wait accepted acknowledgement")
                if not self.observed.get("backup"):
                    self.violation("R_P1", "acknowledgement was published without successful local authentication")
                    return
                ticket.ack = copy.deepcopy(self.delivered)
                ticket.ack_wall = self.model.wall
            ticket.phase, self.model.phase = target, target
            if ticket.archive_state in {"accepted", "accepted_missing"} and not ticket.committed:
                self.check_accepted_attempt(ticket, state, target)
            else:
                ticket.attempt = state.attempt_id
            self.stage(ticket, target)
            if target not in {"CHECKING", "RECEIVING"}:
                self.model.certificate = None
        if action.name == "transaction":
            ticket = self.model.tickets.get(cast(str, self.model.active))
            if ticket is not None and ticket.archive_state in {"accepted", "accepted_missing"} and not ticket.committed:
                self.violation("R_ARCHIVE", "accepted restore committed outside elected recovery")
            self.commit_model(state.operation_id, self.submitted, action.argument)
            ticket = self.model.tickets.get(state.operation_id)
            if ticket is not None and state.attempt_id != ticket.attempt:
                self.violation("I7", "transaction returned a different attempt than its committed write")
        if action.name == "recovery":
            self.record_observed_certificate()
            self.model.phase = "RELOADING"
            if self.model.active:
                self.model.tickets[self.model.active].phase = "RELOADING"
        if action.name == "timeout" and self.model.active and (
            self.model.tickets[self.model.active].archive_state == "accepted"
        ):
            self.model_recovered_archive(state)
        elif action.name in {"finish", "timeout"}:
            ticket = self.model.tickets.get(cast(str, self.model.active))
            if ticket:
                ticket.outcome = "not_applied" if action.name == "timeout" else "partial" if any(
                    item.get("class") == "non_actionable_partial" for item in (ticket.bundle or {}).get("retention", {}).values()) else "complete"
                ticket.phase = "NOT_APPLIED" if action.name == "timeout" else "COMPLETED"
                self.stage(ticket, ticket.phase)
            self.model.phase, self.model.active = "OPEN", None
        if action.name == "forget":
            ticket = self.model.tickets.get(self.key_for(action))
            if ticket is not None:
                ticket.forgotten = True
        if action.name == "abandon":
            ticket = self.model.tickets.get(self.key_for(action))
            if ticket:
                ticket.consumed, ticket.outcome = True, "not_applied"
        if action.name in {"reboot", "initialize", "crash_receiving", "abort_receiving"}:
            receiving_exit = self.model.phase == "RECEIVING" and (
                self.model.observed_receiving_death or action.name == "abort_receiving"
                or self.model.recorded_boot != self.model.boot
            )
            if receiving_exit and state.phase == "OPEN" and state.operation_id is None:
                ticket = self.model.tickets[cast(str, self.model.active)]
                ticket.archive_state = "none"
                ticket.outcome, ticket.phase = "not_applied", "NOT_APPLIED"
                self.stage(ticket, ticket.phase)
                self.model.phase, self.model.active = "OPEN", None
                self.model.observed_receiving_death = False
            elif self.model.recorded_boot != self.model.boot and self.model.active is None:
                self.model.phase = "BOOT"
            boot_changed = self.model.recorded_boot != self.model.boot
            self.model.recorded_boot = state.main_boot_id
            if self.model.active:
                ticket = self.model.tickets[self.model.active]
                if ticket.archive_state in {"accepted", "accepted_missing"} and not ticket.committed:
                    self.check_accepted_attempt(ticket, state, self.model.phase, increment=int(boot_changed))
                else:
                    ticket.attempt = state.attempt_id
        self.observe_expiry()

    def check_accepted_attempt(self, ticket: Ticket, state: product.Control, phase: str, *, increment: int = 1) -> None:
        revision = self.model.revision + increment
        fields = (self.model.installation, ticket.key, self.model.epoch, self.model.boot, revision, phase)
        ticket.attempt = str(uuid5(UUID(cast(str, self.model.installation)), "accepted-restore-v1:" + canonical(fields)))
        observed = (state.installation_id, state.operation_id, state.active_epoch, state.main_boot_id,
                    state.revision, state.phase, state.attempt_id)
        if observed != (*fields, ticket.attempt):
            self.violation("R_ACCEPTED_ATTEMPT", "accepted restore returned an unexpected attempt")

    def model_recovered_archive(self, state: product.Control) -> None:
        ticket = self.model.tickets.get(cast(str, self.model.active))
        if ticket is None:
            self.violation("R_ARCHIVE", "owner recovery succeeded with no operation in the shadow")
            return
        if ticket.committed:
            if state.phase != "OPEN":
                self.violation("R_ARCHIVE", "completed owner recovery did not release admission")
                return
            self.record_observed_certificate()
            ticket.outcome = "partial" if any(item["class"] == "non_actionable_partial"
                for item in (ticket.bundle or {}).get("retention", {}).values()) else "complete"
            ticket.phase = "COMPLETED"
            self.stage(ticket, ticket.phase)
            self.model.phase, self.model.active = "OPEN", None
            return
        if ticket.archive_state != "accepted" or self.model.phase not in {"CHECKING", "DRAINING"}:
            self.violation("R_ARCHIVE", "owner recovery progressed without a durable accepted archive")
            return
        ahead = "DRAINING" if self.model.phase == "CHECKING" else "RESOLVING"
        ticket.phase = self.model.phase = ahead
        self.stage(ticket, ahead)
        self.check_accepted_attempt(ticket, state, ahead)

    def record_observed_certificate(self) -> None:
        if self.observed.get("store"):
            self.model.certificate = dict(self.observed["store"], workers=copy.deepcopy(self.observed.get("workers", ())))

    def stage(self, ticket: Ticket, phase: str) -> None:
        ticket.stage_start = self.model.wall if phase in {"CHECKING", "DRAINING"} else None
        ticket.deadline = self.model.wall + (30 if phase == "CHECKING" else 300) if ticket.stage_start is not None else None

    def commit_model(self, key: str | None, bundle: dict[str, Any] | None, variant: str) -> None:
        ticket = self.model.tickets.get(cast(str, key))
        if ticket is None:
            return
        if ticket.committed:
            self.violation("I6", "a consumed key committed twice")
            return
        if ticket.intent["table"] is not None and not any(
            key == ticket.intent["key"] and incarnation == ticket.intent["incarnation"]
            for key, incarnation, _ in self.model.owner_targets):
            self.violation("I1", "targeted commit granted against a replacement incarnation")
        attempts = [attempt for operation, attempt in self.trace.committed_attempts if operation == key]
        assert attempts, "Committed operation attempt was not independently observed"
        ticket.attempt = attempts[-1]
        ticket.committed = True
        ticket.bundle = copy.deepcopy(bundle)
        ticket.commit_request = TRANSACTION_VARIANTS.index(variant)
        self.model.owner_events = list(ticket.expected_owner)
        self.model.epoch += ticket.kind == "restore"
        self.model.phase, ticket.phase = "RELOADING", "RELOADING"
        self.stage(ticket, "RELOADING")
        self.model.certificate = None
        if variant == "ddl":
            self.model.unique_index = True

    def issue_refusal_causes(self, before: Snapshot, kind: str, intent: dict[str, Any]) -> tuple[set[str], bool]:
        model = pickle.loads(before.model)
        fields = {"installation", "epoch", "table", "key", "incarnation", "key_column", "incarnation_column", "mode", "policy"}
        causes: set[str] = set()
        if (set(intent) != fields or intent.get("installation") != model.installation
            or type(intent.get("epoch")) is not int or intent.get("epoch") != model.epoch
            or not isinstance(intent.get("policy"), str) or not intent.get("policy")):
            causes.add("Intent does not name this installation and displayed epoch")
        if intent.get("policy") not in {"default-v1", kind.replace("_", "-")+"-v1"}:
            causes.add("Unsupported intent policy version")
        if intent.get("table") is not None:
            names = [intent.get(name) for name in ("table", "key_column", "incarnation_column")]
            if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
                or name.startswith(("data_", "sqlite_", "schema_")) for name in names):
                causes.add("Invalid target identity")
            if any(type(intent.get(name)) not in {str, int} for name in ("key", "incarnation")):
                causes.add("Target identity lacks an incarnation")
            if (isinstance(intent.get("key_column"), str) and isinstance(intent.get("incarnation_column"), str)
                and intent["key_column"].casefold() == intent["incarnation_column"].casefold()
                or isinstance(intent.get("incarnation"), str) and not intent["incarnation"].strip()):
                causes.add("A selected target needs a distinct nonblank incarnation field")
        elif any(intent.get(name) is not None for name in ("key", "incarnation", "key_column", "incarnation_column")) or intent.get("mode") != "all":
            causes.add("A selected scope requires its complete incarnation")
        ticket = model.tickets.get(model.active)
        damaged = model.tampered or ticket is not None and ticket.stage_start is not None and model.wall < ticket.stage_start
        return causes, damaged

    def check_issue_result(self, before: Snapshot, action: Action, outcome: Outcome) -> None:
        kind, mode = action.argument.split("|")
        permitted = kind in KINDS and mode in (WIRE[kind][1] if kind in WIRE else ("all", "single"))
        fixture_legacy = kind in WIRE and kind != "erase_all" and mode == "legacy"
        after = self.snapshot()
        previous, current = vars(cast(Shadow, pickle.loads(before.model))), vars(cast(Shadow, pickle.loads(after.model)))
        previous_uuid, current_uuid = previous.pop("next_uuid"), current.pop("next_uuid")
        unchanged = (before.files == after.files and before.physical == after.physical and typed_value(previous) == typed_value(current)
            and type(previous_uuid) is int and type(current_uuid) is int
            and current_uuid in {previous_uuid, previous_uuid+1})
        if not permitted and not fixture_legacy and (outcome.exception is None or not unchanged):
            self.violation("R_KIND_MODE", "forbidden canonical kind and mode pair proceeded or changed guarded state",
                dict(kind=kind, mode=mode))
        if outcome.exception is None:
            return
        if not unchanged:
            self.violation("R_ISSUE_REFUSAL", "refused issue changed guarded state")
        mode_reason = "Intent mode is not valid for this policy"
        intent_reasons, damaged = self.issue_refusal_causes(before, kind, self.submitted[2])
        if outcome.exception == "IntentConflict" and outcome.message == mode_reason:
            if permitted:
                self.violation("R_KIND_MODE", "a canonical permitted kind and chosen deletion mode was refused", dict(kind=kind, mode=mode))
        elif not (outcome.exception == "ControlDamaged" and damaged or
            outcome.exception == "IntentConflict" and outcome.message in intent_reasons or
            outcome.exception == "StatementFault" and self.trace.fired):
            self.violation("R_ISSUE_REFUSAL", "unattributed refusal", dict(exception=outcome.exception, reason=outcome.message))

    def check_nonce_issue(self, before: Snapshot, action: Action, outcome: Outcome) -> None:
        request = self.submitted
        kind, intent = request["kind"], request["intent"]
        key = str(uuid5(UUID(intent["installation"]), "reservation-v1:" + request["nonce"]))
        digest = sha256(canonical(intent).encode()).hexdigest()
        ticket = self.model.tickets.get(key)
        if ticket is None:
            permitted = (intent["installation"], intent["epoch"]) == (self.model.installation, self.model.epoch)
        else:
            permitted = (kind, digest) == (ticket.kind, ticket.digest)
        _, damaged = self.issue_refusal_causes(before, kind, intent)
        if outcome.exception == "ControlDamaged" and damaged:
            if before.files != self.snapshot().files:
                self.violation("R_NONCE", "refused nonce issue changed the record")
            return
        if not permitted or outcome.exception:
            if permitted or outcome.exception != "IntentConflict":
                self.violation("R_NONCE", "nonce issue contradicted the frozen request decision")
            if before.files != self.snapshot().files:
                self.violation("R_NONCE", "refused nonce issue changed the record")
            return
        fresh = ticket is None
        if fresh:
            ticket = Ticket(key, kind, copy.deepcopy(intent), digest)
        expected = dict(id=key, consumed=ticket.consumed, kind=ticket.kind, outcome=ticket.outcome,
            committed_epoch=intent["epoch"] + (kind == "restore") if ticket.committed else None,
            detail_expired=ticket.consumed and (ticket.phase is None or ticket.forgotten),
            issued_epoch=intent["epoch"], binding_digest=digest)
        receipt = pickle.loads(cast(bytes, outcome.value))
        if not isinstance(receipt, product.Receipt) or typed_value(asdict(receipt)) != typed_value(expected):
            self.violation("R_NONCE", "reservation reply differs from the frozen request and receipt")
        if not fresh and before.files != self.snapshot().files:
            self.violation("R_NONCE", "reservation retry changed the record")
        if fresh:
            self.model.tickets[key] = ticket
            self.model.clients.setdefault(f"K{len(self.model.tickets)}", self.model.clients[action.requester])
        self.model.client_keys[action.requester] = key
        permanent = {row["id"]: row for row in self.actual("data_operation_ids")}
        private = {row["id"]: row for row in self.actual("data_issued_intents")}
        if permanent.keys() != self.model.tickets.keys() or key not in permanent or (
            fresh and (key not in private or private[key]["intent_json"] != canonical(intent))
        ):
            self.violation("R_NONCE", "nonce issue did not retain exactly one reservation with the frozen arguments")

    def D_unused_fields(self) -> None:
        if self.guard_reads:
            self.violation("D_UNUSED", "declared unused outage fields were read", dict(fields=sorted(set(self.guard_reads))))

    def step(self, snapshot: Snapshot, action: Action, *, cached: bool = True, trace: Trace | None = None) -> Edge:
        self.guard_reads = []
        self.restore(snapshot)
        concrete = self.snapshot(snapshot.path)
        key = (concrete.key(), action, None if trace is None else (trace.cut, trace.side))
        if cached and key in self.cache:
            return self.cache[key]
        self.observed, self.submitted, self.delivered = {}, None, None
        self.current_action = action
        self.current_findings = []
        self.current_occurrences = []
        before = self.call(self.control)
        self.trace = trace or Trace()
        self.observe_expiry()
        outcome = self.call(lambda: self.invoke(action))
        if action.name == "issue":
            self.check_issue_result(concrete, action, outcome)
        if self.observed.get("fence") is False and before.exception is None:
            after = self.call(self.control)
            if before != after:
                self.violation("R_FENCE", "a stale expected control changed authority before refusing")
        self.model_after(action, outcome)
        if (action.name in {"crash_receiving", "abort_receiving"} and outcome.exception is None
            and pickle.loads(concrete.model).phase == "RECEIVING" and self.model.phase == "OPEN"
            and self.trace.clock_samples):
            self.violation("R_RECEIVING_EXIT", "direct receiving abort sampled the stage clock")
        self.model.revision += self.trace.committed_revisions
        if action.name == "issue_nonce":
            self.check_nonce_issue(concrete, action, outcome)
        if action.name == "inspect_status":
            self.check_status(concrete, action, outcome)
        self.D_unused_fields()
        edge = Edge(self.snapshot(snapshot.path+(action,)), outcome, tuple(self.trace.statements), tuple(self.trace.boundaries),
            tuple(self.current_findings), tuple(self.current_occurrences))
        self.executions += 1
        if cached:
            self.cache[key] = edge
        return edge

    def check_status(self, before: Snapshot, action: Action, outcome: Outcome) -> None:
        after = self.snapshot()
        takes_writer = any(sql.upper().startswith(("BEGIN IMMEDIATE", "BEGIN EXCLUSIVE")) for sql in self.trace.statements)
        if ((before.files, before.physical, before.model) != (after.files, after.physical, after.model)
            or self.trace.boundaries or takes_writer):
            self.violation("R_STATUS", "status inspection mutated state or entered a write transaction")
        if outcome.exception:
            self.violation("R_STATUS", "status inspection failed to return diagnostics")
            return
        result = pickle.loads(cast(bytes, outcome.value))
        if not isinstance(result, product.RecoveryStatus) or isinstance(result.control, product.Control):
            self.violation("R_STATUS", "status inspection returned mutation authority")
            return
        if action.argument != "key" or self.model.tampered:
            return
        key = self.key_for(action)
        ticket = self.model.tickets.get(key)
        if ticket is None:
            if result.operations or not any(issue.category == "missing_key" and issue.row == key for issue in result.issues):
                self.violation("R_STATUS", "status inspection misreported an unknown key")
        elif tuple(operation.key for operation in result.operations) != (key,):
            self.violation("R_STATUS", "status inspection did not report the selected key")

    def violation(self, invariant: str, message: str, context: dict[str, Any] | None = None) -> None:
        self.current_findings.append((invariant, message))
        self.current_occurrences.append(((invariant, message), context))

    def I1_owner_and_witness(self) -> None:
        with closing(sqlite3.connect(self.store.db_path)) as reader:
            events = reader.execute("SELECT operation_id,value,expected_epoch FROM owner_events ORDER BY rowid").fetchall()
            targets = reader.execute("SELECT id,incarnation,value FROM owner_targets ORDER BY id").fetchall()
            unique = reader.execute("SELECT 1 FROM sqlite_schema WHERE name='owner_once'").fetchone() is not None
        if events != self.model.owner_events or targets != self.model.owner_targets or unique != self.model.unique_index:
            self.violation("I1", "owner schema/data differs from the independently submitted commit plan")
        receipts = {row["id"]: row for row in self.actual("data_operation_ids")}
        details = {row["id"]: row for row in self.actual("data_operations")}
        for key, ticket in self.model.tickets.items():
            expected = ticket.intent["epoch"] + (ticket.kind == "restore") if ticket.committed else None
            if key in receipts and receipts[key]["committed_epoch"] != expected:
                self.violation("I1", "permanent witness differs from observed operation commit")
            if key in details and details[key]["commit_epoch"] != expected:
                self.violation("I1", "detailed witness differs from observed operation commit")
        control = self.actual("data_control")[0]
        if control["active_epoch"] != self.model.epoch:
            self.violation("I1", "owner epoch differs from committed restore history")

    def I2_current_proofs(self) -> None:
        header = self.actual("data_control")[0]
        if header["evidence_generation"] != self.model.generation:
            self.violation("I2", "durable readiness generation differs from the observed revocation")
        observed = self.call(self.capabilities)
        if observed.exception:
            if observed.exception not in REFUSALS:
                self.violation("I7", "unexpected capability exception " + observed.exception)
            return
        capabilities = pickle.loads(cast(bytes, observed.value))
        if set(capabilities) != {"text", "voice"} or any(type(value) is not bool for value in capabilities.values()):
            self.violation("I2", "capability response has the wrong typed shape")
            return
        if not any(capabilities.values()):
            return
        certificate = self.model.certificate
        evidence = self.actual("data_recovery_evidence")
        if certificate is None or not evidence:
            self.violation("I2", "positive readiness without an independent store/physical attestation")
            return
        row = evidence[0]
        if (certificate["boot"], certificate["epoch"]) != (self.model.boot, self.model.epoch):
            self.violation("I2", "positive readiness from the previous elected boot or epoch")
        if (row["main_boot_id"], row["epoch"], row["installation_id"], row["operation_id"], row["attempt_id"]) != (
            self.model.boot, self.model.epoch, self.model.installation, certificate["operation"], certificate["attempt"]):
            self.violation("I2", "record proof is not the independently observed certificate")
        try:
            UUID(row["generation"])
            if row["generation"] != header["evidence_generation"]:
                self.violation("I2", "proof generation is no longer current")
            if row["generation"] != certificate["durable_generation"]:
                self.violation("I2", "positive proof reused a different observed generation")
            physical = json.loads(row["physical_json"])
            held = (self.root / ".data-operation.lock").stat()
            if physical != {"device": held.st_dev, "inode": held.st_ino}:
                self.violation("I2", "positive readiness names a different physical resource")
        except (ValueError, TypeError):
            self.violation("I2", "positive readiness contains malformed physical evidence")
        if row["store_json"] is None or certificate["blocking"]:
            self.violation("I2", "text readiness without store proof or with outstanding read-blocking debt")
        if self.model.phase in {"BOOT", "DRAINING", "APPLYING", "RESOLVING", "RETRYING"}:
            self.violation("I2", "closed phase reports positive admission")
        if capabilities["voice"]:
            expected = certificate["workers"]
            try:
                actual = json.loads(row["workers_json"])
            except (ValueError, TypeError):
                actual = None
            if actual != list(expected) or {proof["slot"] for proof in expected} != set(self.model.configured) or not expected:
                self.violation("I2", "voice readiness lacks exactly the current configured worker proofs",
                    dict(cause="configuration" if actual == list(expected) and expected else "stored-proof"))

    def I4_submitted_work_survives(self) -> None:
        details = {row["id"]: row for row in self.actual("data_operations")}
        for key, ticket in self.model.tickets.items():
            if not ticket.committed or ticket.bundle is None:
                continue
            submitted = ticket.bundle
            if key not in details:
                if any(item.get("state") in {"owed", "delivery_unknown"} for item in submitted["accepted_work"].values()):
                    self.violation("I4", "owed accepted identity disappeared without a durable handoff")
                if any(item.get("class") == "executable" and (key, identity) not in self.model.settled
                    for identity, item in submitted["external_work"].items()):
                    self.violation("I4", "executable obligation disappeared before settlement")
                continue
            detail = details[key]
            try:
                accepted = json.loads(detail["accepted_work_json"])
                external = json.loads(detail["external_work_json"])
                retained = json.loads(detail["retention_json"])
                if accepted != submitted["accepted_work"]:
                    self.violation("I4", "committed accepted work differs from the submitted identities and dispositions")
                if not isinstance(accepted, dict) or any(not isinstance(item, dict) or not cast(dict[str, Any], item).get("source_incarnation") or
                    cast(dict[str, Any], item).get("state") not in {"owed", "cancelled", "replied", "delivery_unknown", "acknowledged"} for item in cast(dict[str, object], accepted).values()):
                    self.violation("I4", "committed accepted work has an invalid identity or disposition",
                        dict(kind=ticket.kind, request="transaction:"+TRANSACTION_VARIANTS[cast(int, ticket.commit_request)], accepted_work=submitted["accepted_work"]))
                if retained != submitted["retention"] or any(item.get("class") == "executable" for item in retained.values()):
                    self.violation("I4", "retention changed the submitted classification or hid executable debt")
                if external.keys() != submitted["external_work"].keys():
                    self.violation("I4", "committed executable identities differ from the submitted bundle")
                for identity, original in submitted["external_work"].items():
                    item = external.get(identity, {})
                    if {name: value for name, value in item.items() if name != "state"} != {name: value for name, value in original.items() if name != "state"}:
                        self.violation("I4", "an immutable obligation identity or classification changed")
                    if item.get("class") == "executable" and not item.get("store"):
                        self.violation("I4", "executable obligation has no store identity")
                    if item.get("state") == "done" and (key, identity) not in self.model.settled:
                        self.violation("I4", "executable progress has no independent settlement observation")
            except (ValueError, TypeError, AttributeError):
                self.violation("I4", "committed work is unreadable")

    def I5_expiry_and_stage(self) -> None:
        details = {row["id"]: row for row in self.actual("data_operations")}
        for key, ticket in self.model.tickets.items():
            detail = details.get(key)
            if detail is None:
                continue
            if ticket.expired and detail["backup_receipt_json"] is not None:
                self.violation("I5", "an observed expired CHECKING attempt acquired an acknowledgement")
            if detail["phase"] == "CHECKING" and detail["backup_receipt_json"] is not None:
                matching = detail["backup_receipt_json"] == canonical(self.acknowledge(key))
                context = dict(source="field-fault" if self.checked_action is not None and self.checked_action.name == "damage" else "public-call",
                    receipt="authenticated-matching" if matching else "other")
                if context["source"] == "field-fault":
                    context["acceptance"] = self.field_acceptance
                if not matching:
                    context.update(stored=detail["backup_receipt_json"], kind=ticket.kind)
                self.violation("R_STAGE", "stored acknowledgement did not end CHECKING atomically",
                    context)
            if (detail["deadline"], detail["stage_started"], detail["deadline_stage"]) != (
                ticket.deadline, ticket.stage_start, ticket.phase if ticket.phase in {"CHECKING", "DRAINING"} else None):
                self.violation("R_STAGE", "stage and its independently clocked budget disagree")

    def I6_key_identity_and_once(self) -> None:
        self.key_observations = {}
        counts = Counter(item[0] for item in self.model.owner_events)
        if any(count > 1 for count in counts.values()):
            self.violation("I6", "one key executed owner SQL twice")
        for key, ticket in self.model.tickets.items():
            observed = self.call(lambda key=key: self.store.lookup(key))
            if observed.exception:
                self.violation("I6", "a known permanent key cannot be looked up: " + observed.exception)
                continue
            receipt = pickle.loads(cast(bytes, observed.value))
            if (receipt.id, receipt.kind, receipt.consumed, receipt.outcome) != (key, ticket.kind, ticket.consumed, ticket.outcome):
                self.violation("I6", "lookup changed the caller's original key, kind, availability or outcome")
            saved = self.snapshot()
            began = self.call(lambda key=key, ticket=ticket: self.store.begin(key, kind=ticket.kind,
                expected=self.control(), intent=copy.deepcopy(ticket.intent)))
            self.restore(saved)
            self.key_observations[key] = dict(lookup=asdict(receipt), begin=began)
            if ticket.intent["epoch"] != self.model.epoch and began.exception is None:
                self.violation("I6", "a superseded key authorized begin")
            if receipt.consumed and began.exception is None:
                self.violation("I6", "a consumed key authorized begin")
            if (not ticket.consumed and ticket.intent["epoch"] == self.model.epoch and self.model.phase == "OPEN"
                and (ticket.intent["table"] is None or any(row[0] == ticket.intent["key"] and row[1] == ticket.intent["incarnation"]
                    for row in self.model.owner_targets)) and began.exception is not None):
                self.violation("I6", "an unused current selection cannot authorize begin")
            expected_digest = ticket.wire.digest if ticket.wire is not None else ticket.digest
            if receipt.binding_digest != expected_digest:
                self.violation("R_CANONICAL", "issued digest is not the immutable canonical signed request digest",
                    dict(kind=ticket.kind, binding="local" if receipt.binding_digest == ticket.digest else "other"))

    def I_archive(self) -> None:
        for key, ticket in self.model.tickets.items():
            installed = self.root / f".restore-{key}.json"
            staged = list(self.root.glob(f".restore-{key}-*.part"))
            if ticket.archive_state == "accepted" and (
                not installed.is_file() or installed.read_bytes() != self.ARCHIVE_BYTES or staged
            ):
                self.violation("R_ARCHIVE", "accepted archive bytes differ from the submitted upload")
            if ticket.archive_state == "staged" and (
                installed.exists() or not staged or any(path.read_bytes() != self.ARCHIVE_BYTES for path in staged)
            ):
                self.violation("R_ARCHIVE", "unaccepted upload does not have only staged bytes")
            if ticket.archive_state == "none" and (installed.exists() or staged):
                self.violation("R_ARCHIVE", "untracked owned archive bytes")
            if ticket.archive_state == "accepted" and not ticket.committed:
                detail = next((row for row in self.actual("data_operations") if row["id"] == key), None)
                if detail is None or detail["attempt_id"] != ticket.attempt:
                    self.violation("R_ACCEPTED_ATTEMPT", "stored accepted attempt differs from independent identity")

    def I7_public_contracts(self, edge: Edge | None = None) -> None:
        checked = self.call(self.store.check_integrity)
        if checked.exception and not self.model.tampered:
            self.violation("I7", "reachable record refuses integrity: " + checked.exception)
        if edge is not None and edge.outcome.exception:
            allowed = REFUSALS | {"StatementFault", "ValueError", "TypeError", "RuntimeError"}
            if self.model.unique_index:
                allowed.add("IntegrityError")
            if edge.outcome.exception not in allowed:
                self.violation("I7", "unexpected public exception " + edge.outcome.exception)
        if edge is not None and self.checked_action is not None and self.checked_action.name == "read_operation" and edge.outcome.exception is None:
            key = self.key_for(self.checked_action)
            ticket = self.model.tickets.get(key)
            detail = pickle.loads(cast(bytes, edge.outcome.value))
            expected: dict[str, Any] = {} if ticket is None else dict(id=key, kind=ticket.kind, phase=ticket.phase, attempt_id=ticket.attempt,
                previous_epoch=ticket.intent["epoch"], target_epoch=ticket.intent["epoch"]+1 if ticket.kind == "restore" else None,
                commit_epoch=ticket.intent["epoch"]+(ticket.kind == "restore") if ticket.committed else None)
            if (ticket is None or not isinstance(detail, dict) or not expected.keys() <= detail.keys()
                or typed_value({name: cast(dict[str, Any], detail)[name] for name in expected}) != typed_value(expected)):
                self.violation("I7", "public detail differs from the independently observed lifecycle")
        control = self.actual("data_control")[0]
        if not self.model.tampered and (control["phase"], control["active_operation"]) != (self.model.phase, self.model.active):
            self.violation("I7", "public state differs from the independently observed lifecycle")

    def consumer_record_invariants(self) -> None:
        header = self.actual("data_control")[0]
        details = self.actual("data_operations")
        active = [row for row in details if row["phase"] not in {"COMPLETED", "NOT_APPLIED"}]
        if len(active) > 1:
            self.violation("R_ONE_OWNER", "more than one nonterminal operation")
        for detail in details:
            key = detail["id"]
            ticket = self.model.tickets.get(key)
            if ticket is None:
                continue
            requires_backup = ticket.kind not in RECEIVING
            if requires_backup and (detail["phase"] in {"DRAINING", "APPLYING", "RELOADING", "RETRYING", "COMPLETED"} or detail["commit_epoch"] is not None):
                if ticket.ack is None:
                    self.violation("R_P1", "destructive grant or commit has no authentic observed local acknowledgement")
                else:
                    try:
                        stored = json.loads(detail["backup_receipt_json"])
                    except (ValueError, TypeError):
                        stored = None
                    if stored != ticket.ack:
                        self.violation("R_P1", "stored receipt differs from the full authenticated delivery")
            if detail["phase"] in {"RECEIVING", "CHECKING"} and detail["commit_epoch"] is not None:
                self.violation("R_P2", "pre-acknowledgement wait published a commit witness")
            if detail["commit_epoch"] is not None and detail["phase"] == "NOT_APPLIED":
                self.violation("R_OUTCOME", "permanent commit coexists with not_applied")
            if ticket.bundle:
                pending = any(item.get("class") == "executable" and (key, identity) not in self.model.settled
                    for identity, item in ticket.bundle["external_work"].items())
                if pending and detail["phase"] in {"COMPLETED", "NOT_APPLIED"}:
                    self.violation("R_P12", "terminal outcome hides pending executable work")
            if detail["binding_json"] is not None:
                try:
                    if json.loads(detail["binding_json"]) != ticket.intent:
                        self.violation("R_SELECTION", "operation changed its issued locator incarnation mode or policy")
                except (ValueError, TypeError):
                    self.violation("R_SELECTION", "frozen selection became unreadable")
        read = self.call(self.store.read)
        if not read.exception:
            result = pickle.loads(cast(bytes, read.value))
            if not all(hasattr(result, field_name) for field_name in ("control", "text_ready", "voice_ready")):
                self.violation("R_ADMISSION", "read does not provide phase and readiness in one immutable snapshot")
            elif header["phase"] in {"DRAINING", "APPLYING"} and (result.text_ready or result.voice_ready):
                self.violation("R_P3", "closed admission grants a new ordinary root")

    def direct_receiving_exit(self, snapshot: Snapshot) -> Report | None:
        model = pickle.loads(snapshot.model)
        if not model.observed_receiving_death or model.phase != "RECEIVING":
            return None
        candidates = [Action("initialize"), Action("finish", "not_applied"), Action("abandon"), Action("timeout"),
            Action("transition", "OPEN"), Action("transition", "RESOLVING"), Action("recovery", "full")]
        if callable(getattr(product.DataOperations, "abort_receiving", None)):
            candidates.insert(0, Action("abort_receiving"))
        attempts: list[dict[str, Any]] = []
        try:
            for action in candidates:
                attempt = self.step(snapshot, action, cached=False)
                attempts.append(dict(action=asdict(action), exception=attempt.outcome.exception))
                if attempt.outcome.exception is not None:
                    continue
                self.restore(attempt.successor)
                state = self.control()
                if state.phase != "OPEN" or state.operation_id is not None:
                    continue
                if (self.model.wall, self.model.monotonic, self.model.epoch) != (model.wall, model.monotonic, model.epoch):
                    continue
                self.current_findings = []
                self.I1_owner_and_witness()
                if self.current_findings:
                    continue
                issued = self.step(attempt.successor, Action("issue", "export|all", "B"), cached=False)
                if issued.outcome.exception is not None:
                    continue
                begun = self.step(issued.successor, Action("begin", requester="B"), cached=False)
                if begun.outcome.exception is None:
                    return dict(verdict="reachable", path=(action,), attempts=attempts)
            return dict(verdict="no_direct_exit", attempts=attempts)
        finally:
            self.restore(snapshot)

    def check(self, snapshot: Snapshot, edge: Edge | None = None) -> tuple[Finding, ...]:
        self.guard_reads = []
        self.restore(snapshot)
        self.checked_action = snapshot.path[-1] if snapshot.path else None
        self.field_acceptance = "unmeasured"
        self.current_findings = list(edge.findings) if edge is not None else []
        self.current_occurrences = list(edge.occurrences) if edge is not None else []
        if self.checked_action is not None and self.checked_action.name == "damage":
            self.I5_expiry_and_stage()
            raw = tuple(self.current_findings)
            self.current_findings = list(edge.findings) if edge is not None else []
            self.current_occurrences = list(edge.occurrences) if edge is not None else []
            if ("R_STAGE", "stored acknowledgement did not end CHECKING atomically") in raw:
                report = self.prove_field_refusal(snapshot, raw)
                if report is not None and report["all_refused"]:
                    return ()
        for predicate in (self.I1_owner_and_witness, self.I2_current_proofs, self.I4_submitted_work_survives,
            self.I5_expiry_and_stage, self.I6_key_identity_and_once, self.I_archive):
            predicate()
        self.I7_public_contracts(edge)
        self.consumer_record_invariants()
        self.D_unused_fields()
        outer_findings, outer_occurrences = self.current_findings, self.current_occurrences
        try:
            direct = self.direct_receiving_exit(snapshot)
        finally:
            self.restore(snapshot)
            self.current_findings, self.current_occurrences = outer_findings, outer_occurrences
        if direct is not None and direct["verdict"] != "reachable":
            self.violation("R_RECEIVING_EXIT", "observed RECEIVING death has no direct elected exit",
                dict(phase="RECEIVING", committed=False, observed_receiving_death=True))
        result = tuple(sorted(set(self.current_findings)))
        for finding in result:
            previous = self.findings.get(finding)
            if previous is None or len(snapshot.path) < len(previous):
                self.findings[finding] = snapshot.path
        for finding, context in self.current_occurrences:
            self.record_occurrence(finding, snapshot, context)
        return result

    def frozen_expected(self, action: Action, control: product.Control) -> product.Control:
        if action.reference in self.model.clients:
            return self.model.clients[action.reference]
        changes = {"wrong_installation": {"installation_id": str(UUID(int=999))},
            "wrong_epoch": {"active_epoch": control.active_epoch+1}, "wrong_boot": {"main_boot_id": str(UUID(int=999))},
            "wrong_revision": {"revision": control.revision+1}, "wrong_attempt": {"attempt_id": str(UUID(int=999))}}
        return replace(control, **changes[action.reference]) if action.reference in changes else control

    def refusal_request(self, action: Action, store: product.DataOperations, expected: product.Control, callback_entered: list[bool]) -> object:
        name, argument = action.name, action.argument
        key = self.key_for(action)
        ticket = self.model.tickets.get(key)
        if name == "read":
            return store.read()
        if name in {"integrity", "capabilities"}:
            return (store.check_integrity if name == "integrity" else store.capabilities)()
        if name in {"lookup", "read_operation"}:
            return getattr(store, name)(key)
        if name == "issue_default":
            kwargs: dict[str, Any] = {}
            if argument in {"null_kind", "null_both"}:
                kwargs["kind"] = None
            if argument in {"null_intent", "null_both"}:
                kwargs["intent"] = None
            if argument.startswith(("kind:", "kind_null:")):
                kwargs["kind"] = argument.split(":", 1)[1]
                if argument.startswith("kind_null:"):
                    kwargs["intent"] = None
            if argument.startswith(("intent:", "unbound:")):
                kwargs["intent"] = self.prepare_intent("export", argument.split(":", 1)[1])
                if argument.startswith("unbound:"):
                    kwargs["kind"] = None
            return store.issue_id(**kwargs)
        if name == "issue_nonce":
            return store.issue_reservation(**self.nonce_request(action, retain=False))
        if name == "issue":
            kind, mode = argument.split("|")
            return store.issue_id(kind=kind, intent=self.prepare_intent(kind, mode))
        if name == "begin":
            intent = None if ticket is None else copy.deepcopy(ticket.intent)
            if action.reference == "changed_mode" and intent is not None:
                intent["mode"] = "remove_knowledge" if intent["mode"] != "remove_knowledge" else "keep_knowledge"
            return store.begin(key, kind=argument or (ticket.kind if ticket else "restore"), expected=expected, intent=intent)
        if name == "accept_restore":
            return store.accept_restore(expected, BytesIO(self.ARCHIVE_BYTES), ownership=self.owner)
        if name == "recover_owner":
            return store.recover_owner(product.ResumeOperation(expected), self.owner)
        if name == "abort_receiving":
            return store.abort_receiving(expected, ownership=self.owner)
        if name == "begin_checking":
            return store.begin_checking(expected)
        if name == "transition":
            return store.transition(expected, phase=argument)
        if name == "ack":
            receipt = self.acknowledge(key)
            fields = {"wrong_digest": "binding_digest", "wrong_key": "operation_id", "wrong_server": "server",
                "wrong_installation": "installation", "wrong_signature": "signature"}
            if argument in fields:
                field_name = fields[argument]
                receipt[field_name] = "a"*64 if field_name in {"binding_digest", "signature"} else str(UUID(int=999))
            return store.record_backup_receipt(expected, receipt)
        if name == "timeout":
            return store.record_proved_unapplied(expected, ownership=self.owner)
        if name == "transaction":
            def body(writer: product.OwnerWriter) -> product.OperationBundle:
                callback_entered.append(True)
                if argument != "no_sql":
                    with writer:
                        writer.execute("INSERT INTO owner_events VALUES (?,?,?)", (key, "refusal-probe", self.model.epoch))
                if argument == "nested_exception":
                    raise StatementFault("nested refusal probe")
                return product.OperationBundle(**self.bundle(argument))
            return store.transaction(expected, body)
        if name == "recovery":
            return store.record_recovery(expected, ownership=self.owner, **self.recovery_payload(action, expected))
        if name == "finish":
            return store.finish(expected, outcome=argument or "complete")
        if name in {"forget", "abandon"}:
            return getattr(store, "forget_details" if name == "forget" else "abandon_id")(key)
        if name in {"initialize", "workers", "reboot", "crash_receiving"}:
            boot = str(UUID(int=9001+(argument == "earlier"))) if name in {"reboot", "crash_receiving"} else self.model.boot
            return store.initialize(self.owner, boot_id=boot)
        raise AssertionError(f"Unmapped record operation: {action}")

    def refusal_actions(self) -> tuple[Action, ...]:
        # Status is allowed to diagnose a damaged row and has its own no-write check.
        excluded = {"clock", "verifier", "offline", "hold", "replace_target", "inspect_status", "freeze_nonce"}
        defaults = ("", "null_kind", "null_intent", "null_both", "intent:all", "intent:single", "unbound:all", "unbound:single")
        defaults += tuple(prefix+kind for kind in KINDS for prefix in ("kind:", "kind_null:"))
        return tuple(action for action in self.alphabet() if action.name not in excluded)+tuple(Action("issue_default", form) for form in defaults)

    def prove_field_refusal(self, snapshot: Snapshot, raw: tuple[Finding, ...]) -> Report | None:
        if not self.model.fault_source_healthy or self.model.fault_control is None:
            return None
        excluded = {"clock", "verifier", "offline", "hold", "replace_target"}
        actions = self.refusal_actions()
        probes: list[dict[str, Any]] = []
        for action in actions:
            self.restore(snapshot)
            expected = self.frozen_expected(action, self.model.fault_control)
            ticket = self.model.tickets.get(self.key_for(action))
            wall = self.model.wall
            if action.name == "ack" and action.argument in {"late", "exact"} and ticket and ticket.deadline is not None:
                wall = ticket.deadline+(action.argument == "late")
            if action.name == "reboot" and action.argument == "earlier":
                wall = 90.0
            before = self.snapshot()
            callback_entered: list[bool]
            entropy: list[str]
            callback_entered, entropy = [], []
            previous_uuid = product.uuid4
            def probe_uuid(entropy: list[str] = entropy) -> UUID:
                value = UUID(int=self.model.next_uuid+len(entropy)+1)
                entropy.append(str(value))
                return value
            product.uuid4 = probe_uuid
            try:
                store = self.controller(required_workers=tuple(action.argument.split(",")) if action.name == "workers" else None,
                    clock=lambda value=wall: value)
                try:
                    outcome = Outcome.returned(self.refusal_request(action, store, expected, callback_entered))
                except Exception as error:
                    outcome = Outcome.raised(error)
            finally:
                product.uuid4 = previous_uuid
            after = self.snapshot()
            files_before = sha256(pickle.dumps(before.files, protocol=5)).hexdigest()
            files_after = sha256(pickle.dumps(after.files, protocol=5)).hexdigest()
            physical_before = sha256(pickle.dumps(before.physical, protocol=5)).hexdigest()
            physical_after = sha256(pickle.dumps(after.physical, protocol=5)).hexdigest()
            model_before = sha256(before.model).hexdigest()
            model_after = sha256(after.model).hexdigest()
            refused = outcome.exception in REFUSALS | {"ValueError", "TypeError"}
            probes.append(dict(action=asdict(action), exception=outcome.exception, message=outcome.message,
                files_before=files_before, files_after=files_after, model_before=model_before, model_after=model_after,
                physical_before=physical_before, physical_after=physical_after,
                callback_entered=bool(callback_entered), entropy=entropy, clock=wall,
                safe=refused and files_before == files_after and physical_before == physical_after and model_before == model_after and not callback_entered))
        self.restore(snapshot)
        all_refused = all(probe["safe"] for probe in probes)
        primary = [probe for probe in probes if (probe["action"]["name"], probe["action"]["argument"],
            probe["action"]["requester"], probe["action"]["reference"]) in {
                ("read", "", "A", "current"), ("integrity", "", "A", "current"), ("issue", "export|all", "A", "current")}]
        self.field_acceptance = "unguarded" if len(primary) == 3 and all(probe["exception"] is None for probe in primary) else "partial-refusal"
        report = dict(state_seen="CHECKING+ACK", raw_predicate=list(raw), all_refused=all_refused,
            verdict=f"refused by all {len(actions)} operations" if all_refused else "one or more operations proceeded or changed guarded state",
            operations=len(actions), excluded_environment_actions=sorted(excluded), separate_read_only_actions=["inspect_status"], probes=probes)
        self.refusal_reports.append(report)
        return report

    def finding_context(self, finding: Finding, snapshot: Snapshot) -> dict[str, Any]:
        model = pickle.loads(snapshot.model)
        ticket = model.tickets.get(model.active)
        if finding[0] == "I5":
            regressed = any(item.expired_wall is not None and item.ack_wall is not None and
                item.ack_wall < item.expired_wall for item in model.tickets.values())
            return dict(clock="regressed-after-expiry" if regressed else "expired-without-regression")
        if finding[0] == "I3":
            context = dict(phase=model.phase, committed=False if ticket is None else ticket.committed)
            if (model.phase == "RESOLVING" and ticket is not None and ticket.kind == "restore"
                and not ticket.committed and ticket.archive_state == "none"):
                context["source"] = "legacy_source_less"
            return context
        if finding in {("I6", "a known permanent key cannot be looked up: ControlDamaged"),
            ("I7", "reachable record refuses integrity: ControlDamaged")}:
            return dict(clock="before-stage" if ticket and ticket.stage_start is not None and model.wall < ticket.stage_start else "other")
        return {}

    def record_occurrence(self, finding: Finding, snapshot: Snapshot, context: dict[str, Any] | None = None) -> None:
        key = (finding, canonical(self.finding_context(finding, snapshot) if context is None else context))
        previous = self.occurrences.get(key)
        if previous is None or len(snapshot.path) < len(previous):
            self.occurrences[key] = snapshot.path

    def progress(self, snapshot: Snapshot, actions: Iterable[Action]) -> Snapshot:
        current = snapshot
        for action in actions:
            edge = self.step(current, action, cached=False)
            assert edge.outcome.exception is None, (action, edge.outcome)
            current = edge.successor
        return current

    def seed(self, phase: str = "APPLYING", *, kind: str = "restore", variant: str = "success") -> Snapshot:
        current = self.clean
        setup = [Action("transition", "OPEN"), Action("issue", f"{kind}|all"), Action("begin")]
        if kind in RECEIVING:
            setup.append(Action("begin_checking"))
            setup.append(Action("transition", "DRAINING"))
        else:
            setup.append(Action("ack", "timely"))
        setup.extend([Action("transition", "APPLYING"), Action("transaction", variant), Action("recovery", "full"), Action("finish", "complete")])
        for action in setup:
            current = self.progress(current, [action])
            self.restore(current)
            if phase == self.model.phase or phase == "certified" and action.name == "recovery" or phase == "finished" and action.name == "finish":
                return current
        raise AssertionError(phase)


    def recovery_search(self, initial: Snapshot, *, startup: bool = False, bound: int = 12, cached: bool = True, boot_repair: bool = True) -> Report:
        queue: deque[tuple[Snapshot, tuple[Action, ...], frozenset[tuple[Action, tuple[object, ...]]]]] = deque([(initial, (), frozenset())])
        visited: set[tuple[str, frozenset[tuple[Action, tuple[object, ...]]]]] = set()
        exhausted = False
        while queue:
            node, path, tried = queue.popleft()
            identity = (node.key(), tried)
            if identity in visited:
                continue
            visited.add(identity)
            self.restore(node)
            if self.model.phase == "OPEN":
                if not startup:
                    return dict(verdict="reachable", path=path, states=len(visited), bound=bound)
                self.current_findings = []
                caps = self.call(self.capabilities)
                self.I2_current_proofs()
                if not caps.exception and all(pickle.loads(cast(bytes, caps.value)).values()) and not self.current_findings:
                    return dict(verdict="reachable", path=path, states=len(visited), bound=bound)
            if len(path) == bound:
                exhausted = True
                continue
            candidates: list[Action] = []
            if self.model.held_shared:
                candidates.append(Action("hold", "no"))
            for field_name in ("store", "worker", "backup"):
                if getattr(self.model, "verifier_"+field_name) != "honest":
                    candidates.append(Action("verifier", field_name+":honest"))
            actual = self.call(self.control)
            if not actual.exception and pickle.loads(cast(bytes, actual.value)).main_boot_id != self.model.boot:
                candidates.append(Action("initialize"))
            phase = self.model.phase
            ticket = self.model.tickets.get(cast(str, self.model.active))
            if ticket is not None and ticket.kind == "restore" and (
                ticket.archive_state == "accepted" and phase in {"CHECKING", "DRAINING", "APPLYING", "RESOLVING", "RELOADING", "RETRYING"}
                or ticket.archive_state == "none" and phase == "RESOLVING" and not ticket.committed
            ):
                candidates.append(Action("recover_owner"))
            if phase == "BOOT":
                candidates.append(Action("transition", "OPEN"))
            elif phase == "OPEN":
                candidates.append(Action("recovery", "full"))
            elif phase == "RECEIVING":
                candidates.append(Action("begin_checking"))
            elif phase == "CHECKING":
                candidates.extend([Action("ack", "timely"), Action("timeout"), Action("clock", "advance")])
                if ticket is not None and ticket.kind in RECEIVING and ticket.archive_state == "none":
                    candidates.append(Action("transition", "DRAINING"))
            elif phase == "DRAINING":
                candidates.append(Action("transition", "APPLYING"))
            elif phase == "APPLYING":
                candidates.append(Action("transaction", "success"))
            elif phase == "RESOLVING":
                candidates.extend([Action("timeout"), Action("transition", "RELOADING"), Action("transition", "RETRYING"),
                    Action("transaction", "success"), Action("recovery", "full"), Action("finish", "not_applied")])
            elif phase in {"RELOADING", "RETRYING"}:
                candidates.extend([Action("finish", "complete"), Action("recovery", "full")])
            ticket = self.model.tickets.get(cast(str, self.model.active))
            context = (phase, self.model.active, self.model.boot, self.model.configured, self.model.held_shared,
                self.model.verifier_store, self.model.verifier_worker, self.model.verifier_backup,
                bool(self.model.certificate), None if ticket is None else ticket.expired)
            for action in candidates:
                attempt = (action, context)
                if attempt in tried:
                    continue
                edge = self.step(node, action, cached=cached)
                queue.append((edge.successor, path+(action,), tried | {attempt}))
        if not exhausted and boot_repair and bound:
            reboot = Action("reboot", "normal")
            restarted = self.step(initial, reboot, cached=cached)
            repaired = self.recovery_search(restarted.successor, startup=startup, bound=bound-1,
                cached=cached, boot_repair=False)
            repaired["states"] += len(visited)
            repaired["bound"] = bound
            if repaired["verdict"] == "reachable":
                repaired["path"] = (reboot,)+repaired["path"]
            return repaired
        return dict(verdict="bound_exhausted" if exhausted else "closed_recovery_policy", states=len(visited), bound=bound)

    def I3_public_liveness(self, snapshot: Snapshot) -> Report:
        ordinary = self.recovery_search(snapshot, cached=False)
        startup = None
        self.restore(snapshot)
        if self.model.active is None and self.model.phase in {"BOOT", "OPEN"}:
            startup = self.recovery_search(snapshot, startup=True, cached=False)
        self.restore(snapshot)
        self.current_findings, self.current_occurrences = [], []
        if ordinary["verdict"] == "closed_recovery_policy":
            self.violation("I3", "declared recovery policy found no OPEN witness; public reachability is unproved")
        if startup is not None and startup["verdict"] == "closed_recovery_policy":
            self.violation("I3_STARTUP", "no elected startup readiness path without inventing a user operation")
        for finding, context in self.current_occurrences:
            self.record_occurrence(finding, snapshot, context)
        return ordinary



    def alphabet(self) -> tuple[Action, ...]:
        actions = [Action("issue_nonce", form, actor) for actor in ("A", "B")
            for form in ("export|all", "restore|all", "retry", "changed_intent", "changed_kind")]
        actions.extend(Action("freeze_nonce", "export|all", actor) for actor in ("A", "B"))
        for kind in KINDS:
            modes = WIRE[kind][1] if kind in WIRE else ("all", "single")
            for mode in modes:
                for actor in ("A", "B"):
                    actions.append(Action("issue", kind+"|"+mode, actor))
            if kind in WIRE and kind != "erase_all":
                actions.append(Action("issue", kind+"|legacy"))
        for actor in ("A", "B"):
            for reference in ("current", "A", "B", "K1", "K2", "unknown", "wrong_installation", "wrong_epoch", "wrong_boot", "wrong_revision", "wrong_attempt"):
                actions.extend([Action("begin", requester=actor, reference=reference),
                    Action("ack", "timely", actor, reference), Action("finish", "complete", actor, reference)])
        for kind in KINDS:
            actions.append(Action("begin", kind))
        actions.append(Action("begin", reference="changed_mode"))
        actions.extend(Action("transition", phase) for phase in sorted({target for _kind, _source, target in RULED} | {"CHECKING", "OPEN", "OTHER", "UNKNOWN"}))
        actions.append(Action("begin_checking"))
        actions.extend(Action("ack", mode) for mode in ("late", "exact", "wrong_digest", "wrong_key", "wrong_server", "wrong_installation", "wrong_signature"))
        actions.extend(Action("transaction", variant) for variant in ("success", "cte", "batch", "no_sql", "ddl", "nested_exception", "catch_fault", "lost_ack", "owed", "bad_disposition", "pending", "blocking", "empty_store", "executable_retention", "retained", "partial", "two_items"))
        actions.extend(Action("recovery", mode) for mode in ("full", "pending", "missing_slot", "old_boot", "old_epoch"))
        actions.extend(Action("finish", outcome) for outcome in ("not_applied", "invalid"))
        actions.extend(Action(name, requester=actor, reference=reference) for name in ("read", "lookup", "read_operation", "forget", "abandon")
            for actor in ("A", "B") for reference in ("current", "K1", "K2", "unknown"))
        actions.extend((Action("inspect_status"), Action("inspect_status", "key"), Action("inspect_status", "key", reference="unknown")))
        actions.extend(Action(name) for name in ("integrity", "capabilities", "initialize"))
        actions.append(Action("timeout"))
        for actor in ("A", "B"):
            for reference in ("current", "A", "B", "K1", "K2", "wrong_installation", "wrong_epoch", "wrong_boot", "wrong_revision", "wrong_attempt"):
                actions.extend(Action(name, argument, actor, reference) for name, argument in (
                    ("begin_checking", ""), ("timeout", ""), ("transition", "APPLYING"), ("transaction", "success"), ("recovery", "full")))
        actions.extend(Action("clock", mode) for mode in ("advance", "back", "inside"))
        actions.extend(Action("reboot", mode) for mode in ("normal", "earlier"))
        actions.extend(Action(name) for name in ("crash_receiving", "accept_restore", "abort_receiving", "recover_owner"))
        actions.append(Action("accept_restore", "stage_only"))
        actions.extend(Action("workers", config) for config in ("1,2", "1,2,3", "2,1", "left,right", "1"))
        for verifier in ("backup", "store", "worker"):
            for mode in ("honest", "absent", "raises", "wrong_result"):
                actions.append(Action("verifier", verifier+":"+mode))
        actions.extend(Action("verifier", "worker:"+shape) for shape in ("string", "boolean", "list", "tuple", "mapping", "integer", "none", "frozenset"))
        actions.extend(Action(name, mode) for name in ("hold", "offline") for mode in ("yes", "no"))
        actions.append(Action("replace_target"))
        return tuple(dict.fromkeys(actions))

    def roots(self) -> dict[str, Snapshot]:
        checking = self.seed("CHECKING", kind="delete")
        applying = self.seed("APPLYING", kind="restore")
        committed = self.seed("RELOADING", kind="export", variant="owed")
        positive = self.seed("finished", kind="export")
        self.restore(positive)
        assert all(self.capabilities().values())
        # Keep the earlier key and both caller snapshots through a different epoch.
        two_generations = self.progress(positive, [Action("read", requester="A"), Action("issue", "export|all", "A"), Action("issue", "restore|all", "B"),
            Action("begin", requester="B"), Action("begin_checking"), Action("transition", "DRAINING"),
            Action("transition", "APPLYING"), Action("transaction", "success")])
        canonical_checking = self.progress(self.clean, [Action("transition", "OPEN"), Action("issue", "conversation_delete|legacy"), Action("begin")])
        two_requesters = self.progress(positive, [Action("read", requester="A"), Action("read", requester="B"),
            Action("issue", "export|all", "A"), Action("issue", "restore|all", "B")])
        return {"clean": self.clean, "checking": checking, "applying": applying, "committed": committed,
            "certified_open": positive, "two_generations": two_generations, "canonical_checking": canonical_checking, "two_requesters": two_requesters}

    def explore(self, initial: Snapshot, depth: int, *, cached: bool = True, max_states: int | None = None, liveness: bool = True, stop_on: Callable[[Finding], bool] | None = None, guided: bool = False) -> Report:
        started = time.monotonic()
        queue = deque([(initial, 0)])
        heap = [(0, 0, 0, initial)]
        serial = 0
        visited: dict[str, int]
        visited, branches = {}, 0
        enqueued = {initial.key(): 0}
        completed_levels: Counter[int] = Counter()
        while heap if guided else queue:
            if guided:
                penalty, level, _, node = heapq.heappop(heap)
            else:
                node, level = queue.popleft()
                penalty = 0
            key = node.key()
            if visited.get(key, depth+1) <= level:
                continue
            visited[key] = level
            findings = list(self.check(node))
            if liveness and not self.model.tampered:
                self.current_findings = []
                self.I3_public_liveness(node)
                findings.extend(self.current_findings)
            for finding in findings:
                prior = self.findings.get(finding)
                if prior is None or len(node.path) < len(prior):
                    self.findings[finding] = node.path
            if stop_on and any(stop_on(finding) for finding in findings):
                return dict(states=len(visited), branches=branches, stopped_on_target=True, depth_exhausted=0 if guided else max(0, level-1), seconds=time.monotonic()-started, guided=guided)
            completed_levels[level] += 1
            if level == depth:
                continue
            if max_states and len(visited) >= max_states:
                return dict(states=len(visited), branches=branches, stopped_on_limit=True, depth_exhausted=0 if guided else max(0, level-1), seconds=time.monotonic()-started, guided=guided)
            priority = {"clock": 0, "recovery": 1, "transaction": 2, "transition": 3, "ack": 4,
                "finish": 5, "forget": 6, "workers": 7, "reboot": 8, "issue": 20}
            for action in sorted(self.alphabet(), key=lambda value: (priority.get(value.name, 10), value.reference != "current")):
                edge = self.step(node, action, cached=cached)
                branches += 1
                immediate = self.check(edge.successor, edge)
                if stop_on and any(stop_on(finding) for finding in immediate):
                    return dict(states=len(visited), branches=branches, stopped_on_target=True, depth_exhausted=0 if guided else max(0, level-1), seconds=time.monotonic()-started, guided=guided)
                successor_key = edge.successor.key()
                if enqueued.get(successor_key, depth+1) > level+1:
                    enqueued[successor_key] = level+1
                    if guided:
                        serial += 1
                        before = pickle.loads(node.model)
                        preferred = (before.phase in {"RELOADING", "RETRYING"} and action == Action("recovery", "full")) or (
                            before.phase == "RELOADING" and before.certificate and action == Action("finish", "complete")) or (
                            before.phase == "OPEN" and action.name == "forget") or (
                            before.phase == "CHECKING" and action == Action("clock", "advance") and not before.tickets[before.active].expired) or (
                            before.phase == "CHECKING" and action == Action("clock", "back") and before.tickets[before.active].expired) or (
                            before.phase == "CHECKING" and action == Action("ack", "timely"))
                        heapq.heappush(heap, (penalty+(0 if preferred else 1), level+1, serial, edge.successor))
                    else:
                        queue.append((edge.successor, level+1))
        return dict(states=len(visited), branches=branches, depth_exhausted=depth, seconds=time.monotonic()-started,
            concrete_executions=self.executions, levels=dict(completed_levels))

    def save(self, path: Path, roots: dict[str, Snapshot], frontier: Sequence[tuple[str, Snapshot, object]]) -> None:
        if {name: sha256(file.read_bytes()).hexdigest() for name, file in IMPLEMENTATION_FILES.items()} != IMPORTED_IMPLEMENTATION:
            raise ValueError("Incompatible explorer checkpoint implementation at save")
        if ControllerCode(product).verified() != IMPORTED_PRODUCT_RUNTIME:
            raise ValueError("Incompatible resident controller changed after explorer import")
        manifest = {name: snapshot.key() for name, snapshot in roots.items()}
        payload = dict(version=self.VERSION, **IMPORTED_IMPLEMENTATION, product_runtime=IMPORTED_PRODUCT_RUNTIME, roots=roots, manifest=manifest,
            alphabet=self.alphabet(), frontier=frontier, cache=self.cache, findings=self.findings)
        temporary = Path(str(path)+".next")
        temporary.write_bytes(pickle.dumps(payload, protocol=5))
        temporary.replace(path)

    def load(self, path: Path, expected_names: tuple[str, ...]) -> tuple[dict[str, Snapshot], list[tuple[str, Snapshot, Any]]]:
        payload = pickle.loads(Path(path).read_bytes())
        if (payload["version"] != self.VERSION
            or {name: sha256(file.read_bytes()).hexdigest() for name, file in IMPLEMENTATION_FILES.items()} != IMPORTED_IMPLEMENTATION
            or any(payload.get(name) != fingerprint for name, fingerprint in IMPORTED_IMPLEMENTATION.items())):
            raise ValueError("Incompatible explorer checkpoint implementation")
        if ControllerCode(product).verified() != IMPORTED_PRODUCT_RUNTIME or payload.get("product_runtime") != IMPORTED_PRODUCT_RUNTIME:
            raise ValueError("Incompatible resident controller checkpoint implementation")
        if tuple(payload["roots"]) != tuple(expected_names) or payload["alphabet"] != self.alphabet():
            raise ValueError("Incompatible root/alphabet manifest")
        if {name: snapshot.key() for name, snapshot in payload["roots"].items()} != payload["manifest"]:
            raise ValueError("Checkpoint root state was modified")
        self.cache, self.findings = payload["cache"], payload["findings"]
        return payload["roots"], payload["frontier"]

    def replay(self, actions: Sequence[Action], *, liveness: bool = False) -> tuple[Snapshot, tuple[Finding, ...]]:
        node = self.clean
        edge: Edge | None = None
        for action in actions:
            edge = self.step(node, action, cached=False)
            node = edge.successor
            self.check(node, edge)
        findings = list(self.check(node, edge))
        if liveness:
            self.current_findings = []
            self.I3_public_liveness(node)
            findings.extend(self.current_findings)
        return node, tuple(sorted(set(findings)))

    def replay_entry(self, entry: Mapping[str, Any]) -> Snapshot:
        actions = tuple(Action(**item) for item in entry["sequence"])
        if actions and actions[-1].name == "field_probe":
            node, _ = self.replay(actions[:-1])
            self.I8_field_damage(node, only=json.loads(actions[-1].argument))
            return node
        node, _ = self.replay(actions, liveness=entry.get("liveness", False))
        return node

    def assert_audit_unused(self) -> None:
        original = self.snapshot()
        try:
            self.restore(self.clean)
            baseline = self.call(self.store.read)
            assert baseline.exception is None, "Clean audit timestamp control did not read successfully"
            for value in ("", "x", "2031-04-03T02:01:00Z", "ordinary audit string", "2031-04-03T02:01:00.123456Z"):
                self.restore(self.clean)
                with closing(sqlite3.connect(self.store.db_path)) as writer:
                    writer.execute("UPDATE schema_migrations SET applied_at=? WHERE component='data_control'", (value,))
                    writer.commit()
                assert self.call(self.store.read) == baseline, "Declared audit timestamp changed admission readability"
        finally:
            self.restore(original)

    def assert_registry(self, *, validate_entries: bool = True) -> None:
        print(canonical(dict(registry_counts={kind: sum(entry["classification"] == kind for entry in KNOWN_FINDINGS)
            if kind in {"K", "N"} else len(REGISTRY[kind]) for kind in ("K", "N", "D")})), flush=True)
        assert_declared_fields()
        assert_outage_unused()
        self.assert_audit_unused()
        permitted: dict[tuple[tuple[Any, ...], str], list[dict[str, Any]]] = {}
        for entry in KNOWN_FINDINGS:
            for context in entry.get("contexts", [entry["context"]]):
                permitted.setdefault((tuple(entry["finding"]), canonical(context)), []).append(entry)
            for signal in entry.get("signals", []):
                permitted.setdefault((tuple(signal["finding"]), canonical(signal["context"])), []).append(entry)
        def same_cause(entry: Mapping[str, Any], path: tuple[Action, ...]) -> bool:
            if [asdict(action) for action in path] in entry.get("equivalence", {}).get("additional_witnesses", []):
                return True
            explicit = entry.get("equivalence", {}).get("witnesses")
            if explicit is not None:
                return [asdict(action) for action in path] in explicit
            required = iter(entry.get("equivalence", {}).get("required_actions", []))
            wanted = next(required, None)
            for action in path:
                observed = dict(name=action.name, argument=action.argument, reference=action.reference)
                if wanted == observed:
                    wanted = next(required, None)
            return wanted is None
        def unexpected() -> list[tuple[Finding, Any, list[dict[str, Any]]]]:
            return [(finding, json.loads(context), [asdict(action) for action in path])
                for (finding, context), path in self.occurrences.items()
                if not any(same_cause(entry, path) for entry in permitted.get((finding, context), []))]
        assert not unexpected(), "Unclassified invariant violations: " + canonical(unexpected())
        assert not self.guard_reads, "D_UNUSED declared unused outage fields were read"
        if validate_entries:
            for entry in KNOWN_FINDINGS:
                before = self.occurrences
                self.occurrences = {}
                try:
                    self.replay_entry(entry)
                    expected = (tuple(entry["finding"]), canonical(entry["context"]))
                    assert expected in self.occurrences, "Listed finding no longer occurs: " + canonical(entry)
                    assert not unexpected(), "Unclassified invariant violations: " + canonical(unexpected())
                    for secondary in entry.get("secondary_witnesses", []):
                        self.occurrences = {}
                        self.replay_entry(secondary)
                        expected_secondary = (tuple(secondary["finding"]), canonical(secondary["context"]))
                        assert expected_secondary in self.occurrences, "Listed secondary no longer occurs: " + canonical(dict(id=entry["id"], **secondary))
                        assert not unexpected(), "Unclassified invariant violations: " + canonical(unexpected())
                        before.update(self.occurrences)
                finally:
                    before.update(self.occurrences)
                    self.occurrences = before

    def minimize(self, actions: Iterable[Action], predicate: Callable[[Finding], bool], *, liveness: bool = False) -> tuple[Action, ...]:
        actions = tuple(actions)
        assert any(predicate(finding) for finding in self.replay(actions, liveness=liveness)[1])
        changed = True
        while changed:
            changed = False
            for index in range(len(actions)):
                candidate = actions[:index]+actions[index+1:]
                if any(predicate(finding) for finding in self.replay(candidate, liveness=liveness)[1]):
                    actions = candidate
                    changed = True
                    break
        return actions


    def I8_field_damage(self, source: Snapshot, *, only: Sequence[Any] | None = None) -> list[dict[str, Any]]:
        self.restore(source)
        with closing(sqlite3.connect(self.store.db_path)) as reader:
            reader.row_factory = sqlite3.Row
            tables: dict[str, list[dict[str, Any]]] = {row[0]: [dict(item) for item in reader.execute(f'SELECT * FROM "{row[0]}"')]
                for row in reader.execute("SELECT name FROM sqlite_schema WHERE type='table' AND (name LIKE 'data_%' OR name='schema_migrations')")}
            not_null: dict[str, dict[str, bool]] = {table: {column[1]: bool(column[3]) for column in reader.execute(f'PRAGMA table_info("{table}")')}
                for table in tables}
        ignored = {(entry["table"], entry["field"]): entry["reason"] for entry in REGISTRY["D"]}
        active = tables["data_control"][0]["active_operation"]
        receipts = {row["id"]: row for row in tables["data_operation_ids"]}
        matrix: list[dict[str, Any]] = []
        for table, rows in tables.items():
            for row in rows:
                if table == "schema_migrations" and row["component"] != "data_control":
                    continue
                identity = "component" if table == "schema_migrations" else "id"
                history = table in {"data_operation_ids", "data_operations", "data_issued_intents"} and row[identity] != active
                def read_probe(key: Any = row[identity], history: bool = history) -> object:
                    return self.store.lookup(key) if history else self.store.read()
                def write_probe(key: Any = row[identity], history: bool = history) -> object:
                    if history:
                        method = self.store.abandon_id if not receipts[key]["consumed"] else self.store.forget_details
                        return method(key)
                    return self.store.issue_id(kind="export", intent=self.prepare_intent("export", "all"))
                for column, original in row.items():
                    if (table, column) in ignored:
                        matrix.append(dict(table=table, field=column, excluded=ignored[table, column]))
                        continue
                    values = [None, str(UUID(int=999)), 9, "{", "OUTSIDE_PHASE_TABLE"]
                    if column.endswith("json"):
                        values.extend(["[]", '{"unexpected":"value"}'])
                    if table == "data_operations" and row["phase"] == "CHECKING" and column == "deadline":
                        values.append(row["stage_started"]+30.25)
                    if table == "data_operations" and row["phase"] == "CHECKING" and column == "backup_receipt_json":
                        values.append(canonical(self.acknowledge(row["id"])))
                    for value in values:
                        if value == original:
                            continue
                        if only is not None and (table, row[identity], column, value) != tuple(only):
                            continue
                        self.restore(source)
                        healthy_read = self.call(read_probe)
                        healthy_integrity = self.call(self.store.check_integrity)
                        healthy_write = self.call(write_probe)
                        assert healthy_read.exception is None, (table, column, healthy_read)
                        assert healthy_integrity.exception is None, (table, column, healthy_integrity)
                        assert healthy_write.exception is None, (table, column, healthy_write)
                        self.restore(source)
                        restored = self.snapshot()
                        expected_model, restored_model = pickle.loads(source.model), pickle.loads(restored.model)
                        assert typed_value(restored_model) == typed_value(expected_model), "Restore changed the shadow values or types"
                        assert mutable_aliases(restored_model) == mutable_aliases(expected_model), "Restore changed the shadow aliases"
                        try:
                            with closing(sqlite3.connect(self.store.db_path)) as writer:
                                writer.execute("PRAGMA foreign_keys=OFF")
                                statement_shadow = pickle.dumps(self.model, protocol=5)
                                writer.execute(f'UPDATE "{table}" SET "{column}"=? WHERE "{identity}"=?', (value, row[identity]))
                                writer.commit()
                        except sqlite3.IntegrityError as error:
                            expected_codes = constraint_refusal_codes(table, column, value, row, active, not_null[table][column])
                            code = getattr(error, "sqlite_errorcode", None)
                            assert code in expected_codes, f"Unexpected SQLite constraint refusal: {table}.{column} value={value!r} code={code} expected={sorted(expected_codes)}"
                            assert self.snapshot().files == source.files, "Constraint refusal changed guarded files"
                            assert self.snapshot().model == statement_shadow, "Constraint refusal changed the shadow"  # pyright: ignore[reportPossiblyUnboundVariable]
                            matrix.append(dict(table=table, field=column, value=value, storage_refused=type(error).__name__,
                                storage_code=code, storage_name=error.sqlite_errorname, healthy_controls=True))
                            continue
                        except sqlite3.Error as error:
                            raise AssertionError(f"Storage failure during field damage: {table}.{column} value={value!r}: {type(error).__name__}: {error}") from error
                        damaged = self.snapshot(source.path)
                        read = self.call(read_probe)
                        integrity = self.call(self.store.check_integrity)
                        self.restore(damaged)
                        write = self.call(write_probe)
                        valid = None
                        if table == "data_recovery_evidence" and ((column == "store_json" and value is None) or (column == "workers_json" and value == "[]")):
                            valid = "missing attestation must close the corresponding capability"
                            self.restore(damaged)
                            observed = self.call(self.capabilities)
                            if not observed.exception:
                                capabilities = pickle.loads(cast(bytes, observed.value))
                                assert not capabilities["text" if column == "store_json" else "voice"], (table, column, capabilities)
                        if value == 9 and column in {"next_retry", "cleanup_attempts"}:
                            valid = "finite retry schedule or nonnegative attempt count"
                        if value == 9 and column == "revision" and (table == "data_control" and row["active_operation"] is None or table == "data_operations" and row["phase"] in {"COMPLETED", "NOT_APPLIED"}):
                            valid = "nonnegative idle or historical revision; saved-client fences are separately exercised"
                        if value == str(UUID(int=999)) and not tables["data_recovery_evidence"] and (table, column) in {("data_control", "main_boot_id"), ("data_control", "evidence_generation"), ("data_operations", "attempt_id")}:
                            valid = "opaque unproven identity; no positive evidence is present"
                            self.restore(damaged)
                            observed = self.call(self.capabilities)
                            if not observed.exception:
                                assert not any(pickle.loads(cast(bytes, observed.value)).values())
                        item: dict[str, Any] = dict(table=table, field=column, value=value, read=read.exception, write=write.exception,
                            integrity=integrity.exception, scope="history" if history else "admission", healthy_controls=True)
                        expected = {"ControlDamaged", "UnknownOperation"} if history and column == identity else {"ControlDamaged"}
                        if valid:
                            item["valid_alternative"] = valid
                        elif read.exception not in expected or write.exception not in expected or integrity.exception != "ControlDamaged":
                            finding = ("I8", f"{table}.{column} read={read.exception} write={write.exception}")
                            action = Action("field_probe", canonical([table, row[identity], column, value]))
                            witness = replace(source, path=source.path+(action,))
                            ticket = pickle.loads(source.model).tickets.get(row[identity])
                            context = dict(table=table, field=column, value=value, scope=item["scope"],
                                kind=None if ticket is None else ticket.kind,
                                phase=pickle.loads(source.model).phase if ticket is None else ticket.phase,
                                read=read.exception, write=write.exception, integrity=integrity.exception)
                            self.findings[finding] = witness.path
                            self.record_occurrence(finding, witness, context)
                            item["violation"] = True
                            item["witness"] = [asdict(action) for action in witness.path]
                            item["context"] = context
                        matrix.append(item)
        return matrix


    def fault_alphabet(self, source: Snapshot) -> tuple[Action, ...]:
        self.restore(source)
        actions: list[Action] = []
        with closing(sqlite3.connect(self.store.db_path)) as reader:
            reader.row_factory = sqlite3.Row
            tables = list(reader.execute("SELECT name FROM sqlite_schema WHERE type='table' AND (name LIKE 'data_%' OR name='schema_migrations')"))
            for table_row in tables:
                table = table_row[0]
                for row in reader.execute(f'SELECT * FROM "{table}"'):
                    identity = "component" if table == "schema_migrations" else "id"
                    for column in row.keys():
                        values = [None, str(UUID(int=999)), 9, "{", "OUTSIDE_PHASE_TABLE"]
                        if column.endswith("json"):
                            values.extend(["[]", '{"unexpected":"value"}'])
                        if table == "data_operations" and column == "backup_receipt_json" and row["id"] in self.model.tickets:
                            values.append(canonical(self.acknowledge(row["id"])))
                        for value in values:
                            if value != row[column]:
                                actions.append(Action("damage", json.dumps([table, identity, row[identity], column, value])))
        return tuple(actions)


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Explorer]:
    explorer = Explorer(tmp_path / "world")
    try:
        yield explorer
    finally:
        explorer.close()


def test_full_state_key_includes_owner_schema_data_and_saved_client_values(engine: Explorer) -> None:
    base = engine.seed()
    engine.restore(base)
    with closing(sqlite3.connect(engine.store.db_path)) as writer:
        writer.execute("CREATE UNIQUE INDEX owner_once ON owner_events(value)")
        writer.commit()
    changed_schema = engine.snapshot(base.path)
    assert base.key() != changed_schema.key()
    engine.restore(base)
    engine.model.clients["A"] = replace(engine.model.clients["A"], revision=99)
    assert base.key() != engine.snapshot(base.path).key()
    engine.restore(base)
    with closing(sqlite3.connect(engine.store.db_path)) as writer:
        writer.execute("UPDATE owner_targets SET value='different-owner-data'")
        writer.commit()
    assert base.key() != engine.snapshot(base.path).key()


def test_edge_keeps_its_own_response_even_when_successors_match(engine: Explorer) -> None:
    source = engine.clean
    good = engine.step(source, Action("integrity"))
    denied = engine.step(source, Action("finish"))
    direct = engine.step(source, Action("finish"), cached=False)
    assert good.outcome.exception is None
    assert denied.outcome.exception == direct.outcome.exception == "StateConflict"
    assert denied.outcome.message == direct.outcome.message


def test_submitted_work_expectation_is_not_read_back_from_the_record(engine: Explorer, monkeypatch: pytest.MonkeyPatch) -> None:
    base = engine.seed()
    import inspect
    import textwrap
    source = textwrap.dedent(inspect.getsource(product.DataOperations._run_owner_action))  # pyright: ignore[reportPrivateUsage]
    old = "_bounded(_plain(bundle.accepted_work))"
    assert source.count(old) == 1
    namespace: dict[str, Any] = {}
    exec(compile("from __future__ import annotations\n"+source.replace(old, "_bounded({})"), "<R68-I4-mutation>", "exec"), product.__dict__, namespace)
    monkeypatch.setattr(product.DataOperations, "_run_owner_action", namespace["_run_owner_action"])
    edge = engine.step(base, Action("transaction", "owed"), cached=False)
    assert edge.outcome.exception is None
    findings = engine.check(edge.successor, edge)
    assert ("I4", "committed accepted work differs from the submitted identities and dispositions") in findings


def test_missing_store_proof_mutation_is_rejected_by_independent_readiness_model(engine: Explorer, monkeypatch: pytest.MonkeyPatch) -> None:
    base = engine.seed("RELOADING", variant="owed")
    import inspect
    import textwrap
    source = textwrap.dedent(inspect.getsource(product.DataOperations._evidence))  # pyright: ignore[reportPrivateUsage]
    old = 'text = store is not None and not store["read_obligations"]'
    assert source.count(old) == 1
    namespace: dict[str, Any] = {}
    exec(compile("from __future__ import annotations\n"+source.replace(old, "text = True"), "<R68-I2-mutation>", "exec"), product.__dict__, namespace)
    monkeypatch.setattr(product.DataOperations, "_evidence", namespace["_evidence"])
    disabled = engine.progress(base, [Action("verifier", "store:absent")])
    edge = engine.step(disabled, Action("recovery", "full"), cached=False)
    assert edge.outcome.exception is None
    findings = engine.check(edge.successor, edge)
    assert ("I2", "positive readiness without an independent store/physical attestation") in findings


def test_full_state_cache_has_the_same_opposite_futures_for_owner_schema_pair(engine: Explorer) -> None:
    base = engine.seed("APPLYING", kind="export")
    worlds: list[Snapshot] = []
    for variant in ("success", "ddl"):
        first = engine.progress(base, [Action("transaction", variant), Action("recovery", "full"), Action("finish", "complete"),
            Action("issue", "restore|all"), Action("begin"), Action("begin_checking"), Action("transition", "DRAINING"), Action("transition", "APPLYING")])
        worlds.append(first)
    assert worlds[0].key() != worlds[1].key()
    direct = [engine.step(node, Action("transaction", "success"), cached=False).outcome for node in worlds]
    warm = [engine.step(node, Action("transaction", "success"), cached=True).outcome for node in worlds]
    assert [value.exception for value in direct] == [None, "IntegrityError"]
    assert warm == direct


def test_saved_finish_control_distinguishes_revisions_in_both_worlds(engine: Explorer) -> None:
    first = engine.seed("certified")
    engine.restore(first)
    engine.model.clients["saved"] = engine.control()
    first = engine.snapshot(first.path)
    second = engine.progress(first, [Action("recovery", "full")])
    assert first.key() != second.key()
    action = Action("finish", "complete", reference="saved")
    direct = [engine.step(node, action, cached=False).outcome for node in (first, second)]
    warm = [engine.step(node, action, cached=True).outcome for node in (first, second)]
    assert [outcome.exception for outcome in direct] == [None, "StateConflict"]
    assert warm == direct


def test_orphan_history_and_lock_contention_have_no_projected_liveness_cache(engine: Explorer) -> None:
    base = engine.seed("RELOADING", kind="export")
    assert engine.recovery_search(base, cached=False)["verdict"] == "reachable"
    engine.restore(base)
    with closing(sqlite3.connect(engine.store.db_path)) as writer:
        writer.execute("PRAGMA foreign_keys=OFF")
        writer.execute("INSERT INTO data_issued_intents VALUES (?,?)", (str(UUID(int=999)), "{}"))
        writer.commit()
    orphan = engine.snapshot(base.path)
    assert base.key() != orphan.key()
    cold = engine.recovery_search(orphan, cached=False)
    warm = engine.recovery_search(orphan, cached=True)
    assert cold["verdict"] == warm["verdict"] == "closed_recovery_policy"
    held = engine.progress(base, [Action("hold", "yes")])
    assert base.key() != held.key()
    # The honest repair policy releases contention explicitly rather than ignoring it.
    report = engine.recovery_search(held, cached=False)
    assert report["verdict"] == "reachable"
    assert Action("hold", "no") in report["path"]


def test_real_process_death_cannot_be_caught_by_the_owner_callback(engine: Explorer) -> None:
    import multiprocessing
    import signal

    from tests.suites.unit.data_operations_explorer import crash_worker
    context = multiprocessing.get_context("spawn")
    initial = engine.seed("APPLYING", kind="restore")
    engine.restore(initial)
    ticket = engine.model.tickets[cast(str, engine.model.active)]
    ticket.submission = engine.bundle("catch_fault")
    ticket.expected_owner = engine.model.owner_events + [(ticket.key, "changed", engine.model.epoch+1)]
    initial = engine.snapshot(initial.path)
    action = Action("transaction", "catch_fault")
    uncut = engine.step(initial, action, cached=False)
    assert uncut.outcome.exception is None
    assert uncut.boundaries == Trace_from(uncut.trace)
    decisive = [number for number, kind, sql in uncut.boundaries if "owner_events" in sql or "commit_epoch" in sql or "committed_epoch" in sql or kind == "commit"]
    assert decisive
    for number in decisive:
        for side in ("before", "after"):
            engine.restore(initial)
            engine.owner.release()
            parent, child = context.Pipe()
            worker = context.Process(target=crash_worker, args=(engine.root, initial, action, number, side, child))
            worker.start()
            child.close()
            assert parent.poll(15), (number, side, "child did not reach cut")
            message = parent.recv()
            assert message[:3] == ("boundary", number, side), message
            worker.kill()
            worker.join(5)
            assert worker.exitcode == -signal.SIGKILL
            parent.close()
            parent, child = context.Pipe()
            observer = context.Process(target=crash_worker, args=(engine.root, initial, action, number, side, child, True))
            observer.start()
            child.close()
            assert parent.poll(15), "fresh process could not reopen"
            message = parent.recv()
            observer.join(5)
            assert observer.exitcode == 0, message
            assert message[0] == "reopened", message
            assert message[1].exception is None, message
            assert not any(invariant == "I1" for invariant, _detail in message[3]), message[3]
            parent.close()
            owner = DataDirOwnership.take(ownership_lock(engine.root / "voice-workers.json"))
            assert owner is not None
            engine.owner = owner


def Trace_from(statements: Iterable[str]) -> tuple[tuple[int, str | None, str], ...]:
    from tests.suites.unit.data_operations_explorer import traced_boundary
    return tuple((number, kind, sql) for number, (kind, sql) in enumerate(
        ((traced_boundary(sql), sql) for sql in statements if traced_boundary(sql)), 1))


def test_every_successful_public_write_has_independently_traced_cut_points(engine: Explorer) -> None:
    opened = engine.progress(engine.clean, [Action("transition", "OPEN")])
    issued = engine.progress(opened, [Action("issue", "restore|all")])
    receiving = engine.progress(issued, [Action("begin")])
    checking = engine.seed("CHECKING", kind="delete")
    expired = engine.progress(checking, [Action("clock", "advance")])
    committed = engine.seed("RELOADING", kind="export")
    certified = engine.seed("certified", kind="export")
    finished = engine.seed("finished", kind="export")
    cases = [(opened, Action("initialize")), (opened, Action("issue", "restore|all")),
        (issued, Action("begin")), (receiving, Action("begin_checking")), (issued, Action("abandon")),
        (checking, Action("ack", "timely")), (expired, Action("timeout")),
        (receiving, Action("transition", "CHECKING")), (committed, Action("recovery", "full")),
        (certified, Action("finish", "complete")), (finished, Action("forget"))]
    # The wrong-caller control must still call the public method and refuse.
    for source, action in cases:
        edge = engine.step(source, action, cached=False)
        if action == Action("transition", "CHECKING"):
            assert edge.outcome.exception == "StateConflict"
            continue
        assert edge.outcome.exception is None, (action, edge.outcome)
        assert edge.boundaries == Trace_from(edge.trace), (action, edge.boundaries, Trace_from(edge.trace))
        assert edge.boundaries, action
    applying = engine.seed("APPLYING", kind="restore")
    for variant in ("success", "cte", "batch", "catch_fault", "owed", "two_items", "retained", "partial", "blocking", "no_sql", "ddl"):
        edge = engine.step(applying, Action("transaction", variant), cached=False)
        assert edge.outcome.exception is None, (variant, edge.outcome)
        assert edge.boundaries == Trace_from(edge.trace)
        assert edge.boundaries[-1][1] == "commit"


def test_failed_takeover_cannot_keep_the_previous_boots_positive_readiness(engine: Explorer) -> None:
    certified = engine.seed("certified", kind="restore")
    held = engine.progress(certified, [Action("hold", "yes")])
    edge = engine.step(held, Action("reboot"), cached=False)
    assert edge.outcome.exception == "BlockingIOError"
    findings = engine.check(edge.successor, edge)
    assert ("I2", "positive readiness without an independent store/physical attestation") in findings


def test_safely_missing_attestations_remain_closed_in_the_independent_model(engine: Explorer) -> None:
    committed = engine.seed("RELOADING", kind="export")
    for verifier, expected in (("store:absent", {"text": False, "voice": False}), ("worker:absent", {"text": True, "voice": False})):
        disabled = engine.progress(committed, [Action("verifier", verifier)])
        edge = engine.step(disabled, Action("recovery", "full"), cached=False)
        assert edge.outcome.exception is None
        engine.restore(edge.successor)
        assert engine.capabilities() == expected
        assert not any(invariant == "I2" for invariant, _message in engine.check(edge.successor, edge))


def test_checkpoint_preserves_all_roots_and_rejects_changed_manifest(engine: Explorer, tmp_path: Path) -> None:
    roots = engine.roots()
    assert len(roots) >= 6
    checkpoint = tmp_path / "checkpoint"
    frontier = [(name, snapshot, 0) for name, snapshot in roots.items()]
    engine.save(checkpoint, roots, frontier)
    loaded, resumed = engine.load(checkpoint, tuple(roots))
    assert tuple(loaded) == tuple(roots)
    assert loaded == roots
    assert resumed == frontier
    with pytest.raises(ValueError, match="root/alphabet"):
        engine.load(checkpoint, tuple(roots)[:-1])
    payload = pickle.loads(checkpoint.read_bytes())
    payload["version"] += 1
    checkpoint.write_bytes(pickle.dumps(payload))
    with pytest.raises(ValueError, match="implementation"):
        engine.load(checkpoint, tuple(roots))


def test_full_key_cache_replays_both_the_outcome_and_the_concrete_successor(engine: Explorer) -> None:
    action = Action("integrity")
    first = engine.step(engine.clean, action)
    count = engine.executions
    second = engine.step(engine.clean, action)
    assert engine.executions == count
    assert first == second
    uncached = engine.step(engine.clean, action, cached=False)
    assert first.outcome == uncached.outcome
    assert first.successor.key() == uncached.successor.key()


def test_real_canonical_acknowledgement_refusal_is_an_invariant_not_an_interface_error(engine: Explorer) -> None:
    root = engine.roots()["canonical_checking"]
    edge = engine.step(root, Action("ack", "timely"), cached=False)
    if any(entry["id"] == "canonical-ack" for entry in KNOWN_FINDINGS):
        assert edge.outcome.exception == "IntentConflict"
        assert ("R_ACK", "authentic canonical acknowledgement was refused") in edge.findings
    else:
        assert edge.outcome.exception is None
        assert ("R_ACK", "authentic canonical acknowledgement was refused") not in edge.findings
    assert not any(invariant == "I7" and "AttributeError" in message for invariant, message in engine.check(edge.successor, edge))


def test_current_read_shape_is_observed_as_the_single_admission_contract_violation(engine: Explorer) -> None:
    edge = engine.step(engine.clean, Action("read"), cached=False)
    assert edge.outcome.exception is None
    findings = engine.check(edge.successor, edge)
    if any(entry["id"] == "admission" for entry in KNOWN_FINDINGS):
        assert ("R_ADMISSION", "read does not provide phase and readiness in one immutable snapshot") in findings
    else:
        assert ("R_ADMISSION", "read does not provide phase and readiness in one immutable snapshot") not in findings
        assert all(hasattr(pickle.loads(cast(bytes, edge.outcome.value)), name) for name in ("control", "text_ready", "voice_ready"))


def test_two_requesters_keep_distinct_keys_and_saved_controls(engine: Explorer) -> None:
    source = engine.roots()["two_requesters"]
    engine.restore(source)
    key_a, key_b = engine.model.client_keys["A"], engine.model.client_keys["B"]
    assert key_a != key_b
    accepted = engine.step(source, Action("begin", requester="A", reference="A"), cached=False)
    assert accepted.outcome.exception is None
    engine.restore(accepted.successor)
    assert engine.model.active == key_a
    refused = engine.step(accepted.successor, Action("begin", requester="B", reference="B"), cached=False)
    assert refused.outcome.exception == "StateConflict"
    engine.restore(refused.successor)
    assert engine.control().operation_id == key_a
    assert not any(invariant == "R_FENCE" for invariant, _message in engine.check(refused.successor, refused))


def test_waiting_ack_contradiction_is_found_by_the_ordinary_oracle(engine: Explorer) -> None:
    root = engine.seed("CHECKING", kind="delete")
    engine.restore(root)
    acknowledgement = engine.acknowledge(cast(str, engine.model.active))
    action = Action("damage", canonical(["data_operations", "id", engine.model.active, "backup_receipt_json", canonical(acknowledgement)]))
    damaged = engine.step(root, action, cached=False)
    findings = engine.check(damaged.successor, damaged)
    if any(entry["id"] == "checking-ack-stage" for entry in KNOWN_FINDINGS):
        assert ("R_STAGE", "stored acknowledgement did not end CHECKING atomically") in findings
    else:
        assert ("R_STAGE", "stored acknowledgement did not end CHECKING atomically") not in findings
        assert engine.refusal_reports[-1]["all_refused"]


def test_retained_k1_control_cannot_authorize_k2_or_unapply_a_commit(engine: Explorer) -> None:
    first = engine.seed("finished", kind="export")
    second = engine.progress(first, [Action("issue", "restore|all", "B"), Action("begin", requester="B")])
    engine.restore(second)
    active = engine.model.active
    for action in (Action("finish", "not_applied", reference="K1"), Action("ack", "timely", reference="K1"),
        Action("begin", reference="K1")):
        edge = engine.step(second, action, cached=False)
        assert edge.outcome.exception in REFUSALS
        engine.restore(edge.successor)
        assert engine.control().operation_id == active
    committed = engine.seed("RELOADING", kind="export")
    edge = engine.step(committed, Action("finish", "not_applied"), cached=False)
    assert edge.outcome.exception == "StateConflict"
    engine.restore(edge.successor)
    assert engine.store.lookup(cast(str, engine.model.active)).committed_epoch == 0


def test_field_damage_has_positive_controls_and_controlled_refusal_categories(engine: Explorer) -> None:
    root = engine.seed("finished", kind="export")
    root = engine.progress(root, [Action("forget")])
    matrix = engine.I8_field_damage(root)
    assert matrix
    assert all(item.get("healthy_controls") for item in matrix if "excluded" not in item)
    expired_epoch = [item for item in matrix if item.get("table") == "data_operation_ids" and item.get("field") == "committed_epoch" and item.get("value") == 9]
    assert len(expired_epoch) == 1
    if any(entry["id"] == "expired-epoch" for entry in KNOWN_FINDINGS):
        assert expired_epoch[0]["violation"]
        assert expired_epoch[0]["read"] is None
        assert expired_epoch[0]["write"] is None
    else:
        assert not expired_epoch[0].get("violation")
        assert expired_epoch[0]["read"] == expired_epoch[0]["write"] == "ControlDamaged"
    evidence = [item for item in matrix if item.get("table") == "data_recovery_evidence" and item.get("field") in {"operation_id", "attempt_id"} and item.get("value") == str(UUID(int=999))]
    assert len(evidence) == 2
    for item in evidence:
        if any(entry["id"] == "orphan-"+item["field"] for entry in KNOWN_FINDINGS):
            assert item["violation"]
        else:
            assert not item.get("violation")
            assert item["read"] == item["write"] == "ControlDamaged"


def test_consumer_alphabet_has_all_modes_two_requesters_retained_refs_and_unapplied(engine: Explorer) -> None:
    alphabet = set(engine.alphabet())
    for kind, (_wire, modes) in WIRE.items():
        for mode in modes:
            for actor in ("A", "B"):
                assert Action("issue", kind+"|"+mode, actor) in alphabet
    for actor in ("A", "B"):
        assert Action("begin", requester=actor, reference=actor) in alphabet
    assert Action("finish", "not_applied") in alphabet
    assert Action("ack", "timely", reference="K1") in alphabet
    assert Action("offline", "yes") in alphabet
    assert RULED == product._TRANSITION_CALLERS  # pyright: ignore[reportPrivateUsage]


def test_real_process_cuts_around_local_ack_are_reopened_offline(engine: Explorer) -> None:
    import multiprocessing
    import signal

    from tests.suites.unit.data_operations_explorer import crash_worker
    context = multiprocessing.get_context("spawn")
    initial = engine.seed("CHECKING", kind="delete")
    action = Action("ack", "timely")
    uncut = engine.step(initial, action, cached=False)
    assert uncut.outcome.exception is None
    assert uncut.boundaries == Trace_from(uncut.trace)
    for number, kind, _sql in uncut.boundaries:
        for side in ("before", "after"):
            engine.restore(initial)
            engine.owner.release()
            parent, child = context.Pipe()
            worker = context.Process(target=crash_worker, args=(engine.root, initial, action, number, side, child))
            worker.start()
            child.close()
            assert parent.poll(15), (number, side)
            assert parent.recv()[:3] == ("boundary", number, side)
            worker.kill()
            worker.join(5)
            assert worker.exitcode == -signal.SIGKILL
            parent.close()
            parent, child = context.Pipe()
            observer = context.Process(target=crash_worker, args=(engine.root, initial, action, number, side, child, True))
            observer.start()
            child.close()
            assert parent.poll(15)
            message = parent.recv()
            observer.join(5)
            assert observer.exitcode == 0, message
            assert message[0] == "reopened", message
            assert message[1].exception is None, message
            assert not any(invariant in {"I1", "I4", "I5", "R_STAGE", "R_P1"} for invariant, _detail in message[3]), message[3]
            parent.close()
            owner = DataDirOwnership.take(ownership_lock(engine.root / "voice-workers.json"))
            assert owner is not None
            engine.owner = owner
            engine.restore(message[2])
            ticket = engine.model.tickets[cast(str, engine.model.active)]
            if kind == "commit" and side == "after":
                assert ticket.ack is not None
                offline = engine.progress(message[2], [Action("offline", "yes"), Action("transition", "APPLYING"), Action("transaction", "success")])
                engine.restore(offline)
                assert engine.store.lookup(ticket.key).committed_epoch == 0
            else:
                assert ticket.ack is None


@pytest.mark.parametrize("entry", [item for item in KNOWN_FINDINGS if "search" in item], ids=lambda item: item["id"])
def test_revised_search_rediscovers_life_and_contract_failures(engine: Explorer, entry: dict[str, Any]) -> None:
    root_name, depth = entry["search"]["root"], entry["search"]["depth"]
    invariant, fragment = entry["finding"]
    source = engine.roots()[root_name]
    def predicate(finding: Finding) -> bool:
        return finding[0] == invariant and fragment in finding[1]
    result = engine.explore(source, depth, cached=False, max_states=40000,
        liveness=invariant in {"I3", "I3_STARTUP"}, stop_on=predicate, guided=True)
    found = {finding: path for finding, path in engine.findings.items() if predicate(finding)}
    print(json.dumps(dict(root=root_name, metrics=result, examples={str(finding): [asdict(action) for action in path] for finding, path in found.items()})), flush=True)
    assert result.get("stopped_on_target"), result
    assert found
    path = min(found.values(), key=len)
    minimal = engine.minimize(path, predicate, liveness=invariant in {"I3", "I3_STARTUP"})
    assert any(predicate(finding) for finding in engine.replay(minimal, liveness=invariant in {"I3", "I3_STARTUP"})[1])
    assert all(not any(predicate(finding) for finding in engine.replay(minimal[:index]+minimal[index+1:],
        liveness=invariant in {"I3", "I3_STARTUP"})[1]) for index in range(len(minimal)))
    print(json.dumps(dict(invariant=invariant, fragment=fragment, deletion_minimal_cold_replay=[asdict(action) for action in minimal])), flush=True)
    engine.assert_registry()


def test_field_search_finds_the_waiting_acknowledgement_contradiction(engine: Explorer) -> None:
    source = engine.seed("CHECKING", kind="delete")
    found: list[Action] = []
    branches = 0
    for action in engine.fault_alphabet(source):
        if json.loads(action.argument)[3] != "backup_receipt_json":
            continue
        edge = engine.step(source, action, cached=False)
        branches += 1
        if edge.outcome.exception:
            continue
        findings = engine.check(edge.successor, edge)
        if ("R_STAGE", "stored acknowledgement did not end CHECKING atomically") in findings:
            found.append(action)
    if any(entry["id"] == "checking-ack-stage" for entry in KNOWN_FINDINGS):
        assert found
        assert any("signature" in action.argument for action in found)
    else:
        assert not found
    print(json.dumps(dict(field_search_branches=branches, found=[asdict(action) for action in found])), flush=True)
    engine.assert_registry()


@pytest.mark.parametrize("invariant", ["I2", "I4"])
def test_search_kills_both_mutations_that_escaped_r68(engine: Explorer, monkeypatch: pytest.MonkeyPatch, invariant: str) -> None:
    import inspect
    import textwrap
    if invariant == "I2":
        source = engine.seed("RELOADING", kind="export")
        source = engine.progress(source, [Action("verifier", "store:absent")])
        method, old, new = "_evidence", 'text = store is not None and not store["read_obligations"]', "text = True"
        message = "positive readiness without an independent store/physical attestation"
    else:
        source = engine.seed("APPLYING", kind="restore")
        method, old, new = "_run_owner_action", "_bounded(_plain(bundle.accepted_work))", "_bounded({})"
        message = "committed accepted work differs from the submitted identities and dispositions"
    target = (invariant, message)
    baseline = engine.explore(source, 1, cached=False, liveness=False, stop_on=lambda finding: finding == target)
    assert not baseline.get("stopped_on_target"), baseline
    original = textwrap.dedent(inspect.getsource(getattr(product.DataOperations, method)))
    assert original.count(old) == 1
    namespace: dict[str, Any] = {}
    exec(compile("from __future__ import annotations\n"+original.replace(old, new), "<R68-search-mutation>", "exec"), product.__dict__, namespace)
    monkeypatch.setattr(product.DataOperations, method, namespace[method])
    engine.cache.clear()
    engine.findings.clear()
    report = engine.explore(source, 1, cached=False, liveness=False, stop_on=lambda finding: finding == target)
    assert report.get("stopped_on_target"), report
    assert target in engine.findings
    print(json.dumps(dict(mutation=invariant, baseline=baseline, search=report,
        sequence=[asdict(action) for action in engine.findings[target]])), flush=True)


def test_warm_and_cold_edges_and_verdicts_agree_on_all_roots(engine: Explorer) -> None:
    roots = engine.roots()
    actions = (Action("read"), Action("integrity"), Action("finish", "complete"), Action("finish", "not_applied"),
        Action("recovery", "full"), Action("transaction", "owed"), Action("ack", "timely"),
        Action("begin", requester="B", reference="A"), Action("workers", "1,2,3"), Action("reboot", "earlier"),
        Action("forget", reference="K1"), Action("lookup", reference="unknown"))
    for name, source in roots.items():
        for action in actions:
            first = engine.step(source, action, cached=True)
            warm = engine.step(source, action, cached=True)
            cold = engine.step(source, action, cached=False)
            assert first == warm, (name, action)
            assert warm.outcome == cold.outcome, (name, action)
            assert warm.successor.key() == cold.successor.key(), (name, action)
            assert engine.check(warm.successor, warm) == engine.check(cold.successor, cold), (name, action)
    print(json.dumps(dict(warm_cold_pairs=len(roots)*len(actions), roots=list(roots))), flush=True)


def test_new_engine_resumes_the_exact_frontier_and_suffix(tmp_path: Path) -> None:
    first = Explorer(tmp_path / "world")
    checkpoint = tmp_path / "checkpoint"
    try:
        roots = first.roots()
        frontier = [(name, source, action) for name, source in roots.items()
            for action in (Action("integrity"), Action("recovery", "full"), Action("finish", "complete"), Action("transaction", "owed"))]
        for _, source, action in frontier[:5]:
            first.step(source, action)
        first.save(checkpoint, roots, frontier[5:])
        uninterrupted = [first.step(source, action) for _, source, action in frontier[5:]]
        expected_checks = [first.check(edge.successor, edge) for edge in uninterrupted]
    finally:
        first.close()
    resumed = Explorer(tmp_path / "world", initialize=False)
    try:
        loaded_roots, loaded_frontier = resumed.load(checkpoint, tuple(roots))
        assert loaded_roots == roots
        assert loaded_frontier == frontier[5:]
        continued = [resumed.step(source, action) for _, source, action in loaded_frontier]
        assert continued == uninterrupted
        assert [resumed.check(edge.successor, edge) for edge in continued] == expected_checks
    finally:
        resumed.close()


def test_guided_search_reopens_a_state_reached_later_by_a_shorter_path(engine: Explorer, monkeypatch: pytest.MonkeyPatch) -> None:
    def node(label: str, path: tuple[Action, ...] = ()) -> Snapshot:
        model = Shadow(phase="OPEN" if label == "X" else "RELOADING")
        return Snapshot((("node", label.encode()),), (), pickle.dumps(model), path)
    graph = {("S", "recovery"): "B", ("S", "issue"): "C", ("B", "recovery"): "D",
        ("D", "recovery"): "X", ("C", "issue"): "X", ("X", "forget"): "Y"}
    target = ("SEARCH", "shorter path has one remaining event")
    def check(source: Snapshot, edge: Edge | None = None) -> tuple[Finding, ...]:
        engine.model = pickle.loads(source.model)
        return (target,) if source.files[0][1] == b"Y" else ()
    def step(source: Snapshot, action: Action, **kwargs: Any) -> Edge:
        label = source.files[0][1].decode()
        successor = node(graph.get((label, action.name), label), source.path+(action,))
        return Edge(successor, Outcome.returned(None), (), ())
    monkeypatch.setattr(engine, "alphabet", lambda: (Action("recovery", "full"), Action("issue", "export|all"), Action("forget")))
    monkeypatch.setattr(engine, "step", step)
    monkeypatch.setattr(engine, "check", check)
    result = engine.explore(node("S"), 3, guided=True, liveness=False, stop_on=lambda finding: finding == target)
    assert result.get("stopped_on_target"), result


@pytest.mark.parametrize("reference", ["current", "unknown", "A"])
def test_ack_from_a_root_without_a_key_reaches_the_public_refusal(engine: Explorer, reference: str) -> None:
    edge = engine.step(engine.clean, Action("ack", "timely", reference=reference), cached=False)
    assert edge.outcome.exception == "StateConflict", edge.outcome
    assert not any(invariant == "R_ACK" for invariant, _message in edge.findings)


def test_authentic_ack_oracle_does_not_condemn_a_stale_request(engine: Explorer) -> None:
    source = engine.roots()["canonical_checking"]
    edge = engine.step(source, Action("ack", "timely", reference="wrong_revision"), cached=False)
    assert edge.outcome.exception == "StateConflict"
    assert not any(invariant == "R_ACK" for invariant, _message in edge.findings)


@pytest.mark.parametrize("root_name", ["clean", "checking", "applying", "committed", "certified_open", "two_generations", "canonical_checking", "two_requesters"])
def test_field_damage_enumerates_every_populated_record_field(engine: Explorer, root_name: str) -> None:
    source = engine.roots()[root_name]
    engine.restore(source)
    with closing(sqlite3.connect(engine.store.db_path)) as reader:
        expected = {(table, column[1]) for table, in reader.execute(
            "SELECT name FROM sqlite_schema WHERE type='table' AND (name LIKE 'data_%' OR name='schema_migrations')")
            if reader.execute(f'SELECT 1 FROM "{table}" LIMIT 1').fetchone()
            for column in reader.execute(f'PRAGMA table_info("{table}")')}
    matrix = engine.I8_field_damage(source)
    actual = {(item["table"], item["field"]) for item in matrix}
    assert actual == expected
    assert all(item.get("storage_refused") == "IntegrityError" for item in matrix if item["field"] == "overdue")
    assert all(item.get("healthy_controls") for item in matrix if "excluded" not in item)
    print(json.dumps(dict(field_root=root_name, fields=len(actual), cases=len(matrix),
        storage_refused=sum("storage_refused" in item for item in matrix),
        violations=[item for item in matrix if item.get("violation")],
        exclusions=[item for item in matrix if item.get("excluded")],
        alternatives=[item for item in matrix if item.get("valid_alternative")])), flush=True)
    engine.assert_registry()


def test_honest_recovery_tries_a_fresh_boot_before_declaring_no_exit(engine: Explorer) -> None:
    source = engine.seed("RELOADING", kind="restore")
    source = engine.progress(source, [Action("workers", "1,2,3")])
    result = engine.recovery_search(source, cached=False)
    assert result["verdict"] == "reachable", result
    assert Action("reboot", "normal") in result["path"]


@pytest.mark.parametrize("root_name", ["clean", "checking", "applying", "committed", "certified_open", "two_generations", "canonical_checking", "two_requesters"])
def test_declared_root_exhausts_depth_one_with_all_invariants(engine: Explorer, root_name: str) -> None:
    roots = engine.roots()
    result = engine.explore(roots[root_name], 1, cached=False, liveness=True)
    assert result["depth_exhausted"] == 1, result
    assert result["branches"] == len(engine.alphabet())
    print(json.dumps(dict(exhaustive_root=root_name, metrics=result,
        findings={str(finding): [asdict(action) for action in path] for finding, path in engine.findings.items()})), flush=True)
    engine.assert_registry()


def test_alphabet_contains_timeout_lost_ack_and_all_expected_control_mutators(engine: Explorer) -> None:
    alphabet = set(engine.alphabet())
    assert Action("timeout") in alphabet
    assert Action("transaction", "lost_ack") in alphabet
    for reference in ("K1", "K2", "wrong_installation", "wrong_epoch", "wrong_boot", "wrong_revision", "wrong_attempt"):
        for name, argument in (("begin_checking", ""), ("timeout", ""), ("transition", "APPLYING"),
            ("transaction", "success"), ("recovery", "full")):
            assert Action(name, argument, reference=reference) in alphabet


def test_lost_ack_is_an_ordinary_action_with_one_observed_durable_commit(engine: Explorer) -> None:
    source = engine.seed("APPLYING", kind="restore")
    edge = engine.step(source, Action("transaction", "lost_ack"), cached=False)
    assert edge.outcome.exception == "StatementFault", edge.outcome
    assert "lost commit acknowledgement" in cast(str, edge.outcome.message)
    assert not any(invariant == "I1" for invariant, _message in engine.check(edge.successor, edge))
    model = pickle.loads(edge.successor.model)
    assert len(model.owner_events) == 1
    assert model.tickets[model.active].committed


def test_idle_open_transition_updates_the_shadow_without_copying_a_product_row(engine: Explorer) -> None:
    edge = engine.step(engine.clean, Action("transition", "OPEN"), cached=False)
    assert edge.outcome.exception is None
    assert pickle.loads(edge.successor.model).phase == "OPEN"
    assert not any(invariant == "I7" for invariant, _message in engine.check(edge.successor, edge))
    assert engine.recovery_search(engine.clean, cached=False)["verdict"] == "reachable"


def test_literal_signed_contract_vectors_pin_both_record_and_recorder() -> None:
    assert_vectors(product._canonical)  # pyright: ignore[reportPrivateUsage]


def test_each_successful_method_trace_boundary_can_actually_be_interrupted(engine: Explorer) -> None:
    opened = engine.progress(engine.clean, [Action("transition", "OPEN")])
    issued = engine.progress(opened, [Action("issue", "restore|all")])
    receiving = engine.progress(issued, [Action("begin")])
    checking = engine.seed("CHECKING", kind="delete")
    restore_checking = engine.seed("CHECKING", kind="restore")
    expired = engine.progress(checking, [Action("clock", "advance")])
    committed = engine.seed("RELOADING", kind="export")
    certified = engine.seed("certified", kind="export")
    finished = engine.seed("finished", kind="export")
    applying = engine.seed("APPLYING", kind="restore")
    cases = [(opened, Action("initialize")), (opened, Action("issue", "restore|all")),
        (issued, Action("begin")), (receiving, Action("begin_checking")), (issued, Action("abandon")),
        (checking, Action("ack", "timely")), (expired, Action("timeout")),
        (restore_checking, Action("transition", "DRAINING")), (committed, Action("recovery", "full")),
        (certified, Action("finish", "complete")), (finished, Action("forget"))]
    cases.extend((applying, Action("transaction", variant)) for variant in ("success", "cte", "batch", "catch_fault", "owed", "two_items", "retained", "partial", "blocking", "no_sql", "ddl"))
    coverage: list[dict[str, Any]] = []
    for source, action in cases:
        baseline = engine.step(source, action, cached=False)
        assert baseline.outcome.exception is None, (action, baseline.outcome)
        independent = Trace_from(baseline.trace)
        assert baseline.boundaries == independent
        for ordinal, _kind, sql in independent:
            for side in ("before", "after"):
                trace = Trace(cut=ordinal, side=side)
                edge = engine.step(source, action, cached=False, trace=trace)
                assert trace.fired, (action, ordinal, side, sql)
                if action.argument != "catch_fault":
                    assert edge.outcome.exception is not None, (action, ordinal, side)
        coverage.append(dict(action=asdict(action), boundaries=len(independent), cuts=2*len(independent)))
    print(json.dumps(dict(application_exception_cut_coverage=coverage)), flush=True)


def test_stale_mutation_cannot_change_revision_and_then_raise(engine: Explorer, monkeypatch: pytest.MonkeyPatch) -> None:
    source = engine.progress(engine.clean, [Action("transition", "OPEN")])
    def mutate_then_refuse(store: product.DataOperations, expected: product.Control, *, phase: str) -> NoReturn:
        with store._transaction() as writer:  # pyright: ignore[reportPrivateUsage]
            writer.execute("UPDATE data_control SET revision=revision+1 WHERE id=1")
        raise product.StateConflict("refused after changing authority")
    monkeypatch.setattr(product.DataOperations, "transition", mutate_then_refuse)
    edge = engine.step(source, Action("transition", "OPEN", reference="wrong_revision"), cached=False)
    assert edge.outcome.exception == "StateConflict"
    assert ("R_FENCE", "a stale expected control changed authority before refusing") in edge.findings


@pytest.mark.parametrize("component", ["helper", "vectors"])
def test_checkpoint_refuses_changed_imported_test_implementation(engine: Explorer, tmp_path: Path, component: str) -> None:
    checkpoint = tmp_path / "checkpoint"
    roots = {"clean": engine.clean}
    engine.save(checkpoint, roots, [("clean", engine.clean, 0)])
    payload = pickle.loads(checkpoint.read_bytes())
    payload[component] = "different implementation"
    checkpoint.write_bytes(pickle.dumps(payload, protocol=5))
    with pytest.raises(ValueError, match="implementation"):
        engine.load(checkpoint, tuple(roots))
