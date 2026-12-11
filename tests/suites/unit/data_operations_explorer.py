"""Full-state replay values and SQLite/process failpoints for record tests."""
from __future__ import annotations

import ast
import contextlib
import dataclasses
import inspect
import json
import os
import pickle
import re
import signal
import sqlite3
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator
    from multiprocessing.connection import Connection as PipeConnection

IMPORTED_SOURCE_HASH = sha256(Path(__file__).read_bytes()).hexdigest()


OUTAGE_FIELDS = frozenset({"outage_elapsed_floor", "outage_started_at"})


class AuditedRow:
    def __init__(self, row: sqlite3.Row, trace: Trace) -> None:
        self.row, self.trace = row, trace
        self.names = row.keys()

    def __getitem__(self, key: int | str | slice[Any, Any, Any]) -> Any:
        selected = key if isinstance(key, str) else self.names[key]
        for name in [selected] if isinstance(selected, str) else selected:
            if name.casefold() in OUTAGE_FIELDS:
                self.trace.outage_reads.append(name.casefold())
        return self.row[key]

    def __len__(self) -> int:
        return len(self.row)

    def __iter__(self) -> Iterator[Any]:
        return (self[index] for index in range(len(self)))

    def keys(self) -> list[str]:
        return self.names

    def __eq__(self, other: object) -> bool:
        tuple(self)
        if isinstance(other, AuditedRow):
            tuple(other)
            other = other.row
        return self.row == other

    def __hash__(self) -> int:
        tuple(self)
        return hash(self.row)


class StatementFault(RuntimeError):
    pass


@dataclass(frozen=True)
class Action:
    name: str
    argument: str = ""
    requester: str = "A"
    reference: str = "current"


@dataclass(frozen=True)
class Outcome:
    value: bytes | None = None
    exception: str | None = None
    message: str | None = None

    @classmethod
    def returned(cls, value: object) -> Outcome:
        return cls(pickle.dumps(value, protocol=5))

    @classmethod
    def raised(cls, error: BaseException) -> Outcome:
        return cls(exception=type(error).__name__, message=str(error))


@dataclass(frozen=True)
class Snapshot:
    files: tuple[tuple[str, bytes], ...]
    physical: tuple[Any, ...]
    model: bytes
    path: tuple[Action, ...] = ()

    def key(self) -> str:
        return sha256(pickle.dumps((self.files, self.physical, self.model), protocol=5)).hexdigest()


@dataclass(frozen=True)
class Edge:
    successor: Snapshot
    outcome: Outcome
    trace: tuple[str, ...]
    boundaries: tuple[tuple[int, str, str], ...]
    findings: tuple[tuple[str, str], ...] = ()
    occurrences: tuple[Any, ...] = ()


def traced_boundary(sql: str) -> str | None:
    text = re.sub(r"/\*.*?\*/|--[^\n]*", " ", sql, flags=re.S)
    text = re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"", " literal ", text)
    if re.match(r"\s*(COMMIT|END)\b", text, re.I):
        return "commit"
    return "write" if re.search(r"\b(INSERT|UPDATE|DELETE|REPLACE|CREATE|DROP|ALTER)\b", text, re.I) else None


class Trace:
    lose_commit_ack: bool

    def __init__(self, *, cut: int = 0, side: str = "before", crash_pipe: PipeConnection[Any, Any] | None = None) -> None:
        self.statements: list[str] = []
        self.boundaries: list[tuple[int, str, str]] = []
        self.cut, self.side, self.crash_pipe = cut, side, crash_pipe
        self.fired = False
        self.committed_generations: list[str | None] = []
        self.committed_attempts: list[tuple[str, str]] = []
        self.committed_revisions = 0
        self.clock_samples = 0
        self.outage_reads: list[str] = []

    def at(self, ordinal: int, side: str, sql: str) -> bool:
        if ordinal != self.cut or side != self.side or self.fired:
            return False
        self.fired = True
        if self.crash_pipe is not None:
            self.crash_pipe.send(("boundary", ordinal, side, sql))
            os.kill(os.getpid(), signal.SIGSTOP)
            raise AssertionError("The stopped child must be killed, never resumed")
        return True

    def independent_boundaries(self) -> tuple[tuple[int, str | None, str], ...]:
        return tuple((index, kind, sql) for index, (kind, sql) in enumerate(
            ((traced_boundary(sql), sql) for sql in self.statements if traced_boundary(sql)), 1))


class Connection:
    WRITE_CODES = {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
        sqlite3.SQLITE_CREATE_TABLE, sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_CREATE_TRIGGER,
        sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_DROP_TRIGGER, sqlite3.SQLITE_ALTER_TABLE}

    def __init__(self, raw: sqlite3.Connection, trace: Trace) -> None:
        self.raw, self.trace = raw, trace
        self.authorizer: Callable[[int, str | None, str | None, str | None, str | None], int] | None = None
        self.kind: str | None = None
        self.pending: tuple[int, str] | None = None
        self.denied = False
        self.proposed_generations: list[str | None] = []
        self.proposed_attempts: list[tuple[str, str]] = []
        self.proposed_revisions = 0
        raw.set_authorizer(self._authorize)
        raw.set_trace_callback(self._trace)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.raw, name)

    def set_authorizer(self, callback: Callable[[int, str | None, str | None, str | None, str | None], int] | None) -> None:
        self.authorizer = callback

    def set_trace_callback(self, callback: object) -> None:
        raise ValueError("The test trace cannot be replaced")

    def _authorize(self, code: int, first: str | None, second: str | None, database: str | None, source: str | None) -> int:
        if code == sqlite3.SQLITE_READ and second in OUTAGE_FIELDS:
            expression = re.sub(r"/\*.*?\*/|--[^\n]*|'(?:[^']|'')*'", " ", self.sql, flags=re.S)
            if re.search(r"\b"+re.escape(second)+r"\b", expression, re.I):
                self.trace.outage_reads.append(second)
        if self.authorizer is not None:
            result = self.authorizer(code, first, second, database, source)
            if result != sqlite3.SQLITE_OK:
                return result
        if code in self.WRITE_CODES:
            self.kind = "write"
        if code == sqlite3.SQLITE_TRANSACTION and first == "COMMIT":
            self.kind = "commit"
        if self.kind and not self.denied:
            ordinal = len(self.trace.boundaries) + 1
            if self.trace.at(ordinal, "before", self.sql):
                self.denied = True
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def _flush(self) -> None:
        if self.pending is not None:
            ordinal, sql = self.pending
            self.pending = None
            if self.trace.at(ordinal, "after", sql):
                self.denied = True
                self.raw.interrupt()

    def _trace(self, sql: str) -> None:
        self._flush()
        self.trace.statements.append(sql)
        if re.match(r"UPDATE\s+data_control\s+SET\b", sql, re.I) and re.search(r"\brevision\s*=\s*revision\s*\+\s*1\b", sql, re.I):
            self.proposed_revisions += 1
        if re.match(r"UPDATE\s+data_operations\s+SET\b", sql, re.I) and re.search(r"\bcommit_epoch\s*=", sql):
            attempt = re.search(r"\battempt_id\s*=\s*'([^']+)'", sql)
            operation = re.search(r"\bWHERE\s+id\s*=\s*'([^']+)'\s*$", sql, re.I)
            if attempt and operation:
                self.proposed_attempts.append((operation[1], attempt[1]))
        if self.kind:
            ordinal = len(self.trace.boundaries) + 1
            self.trace.boundaries.append((ordinal, self.kind, sql))
            self.pending = (ordinal, sql)
            if self.trace.at(ordinal, "before", sql):
                self.denied = True
                self.raw.interrupt()

    def _run(self, method: Callable[..., Any], *arguments: Any) -> Any:
        self.kind, self.denied = None, False
        self.sql = arguments[0] if arguments and isinstance(arguments[0], str) else "COMMIT"
        try:
            result = method(*arguments)
            if getattr(method, "__name__", None) == "commit":
                self.trace.committed_generations.extend(self.proposed_generations)
                self.proposed_generations.clear()
                self.trace.committed_attempts.extend(self.proposed_attempts)
                self.proposed_attempts.clear()
                self.trace.committed_revisions += self.proposed_revisions
                self.proposed_revisions = 0
            self._flush()
        except sqlite3.Error as error:
            if self.denied:
                raise StatementFault("injected application statement failure") from error
            raise
        finally:
            self.kind = None
        if self.denied:
            raise StatementFault("injected application statement failure")
        return result

    def execute(self, sql: str, parameters: Any = ()) -> sqlite3.Cursor:
        return self._run(self.raw.execute, sql, parameters)

    def executemany(self, sql: str, parameters: Any) -> sqlite3.Cursor:
        return self._run(self.raw.executemany, sql, parameters)

    def commit(self) -> None:
        result = self._run(self.raw.commit)
        if getattr(self.trace, "lose_commit_ack", False):
            self.trace.lose_commit_ack = False
            raise StatementFault("lost commit acknowledgement")
        return result


def crash_worker(root: Path, snapshot: Snapshot, action: Action, cut: int, side: str, pipe: PipeConnection[Any, Any], observe: bool = False) -> None:
    from tests.suites.unit.test_data_operations_explorer import Explorer
    engine: Any = Explorer(root, initialize=False)
    try:
        if not observe:
            engine.step(snapshot, action, cached=False, trace=Trace(cut=cut, side=side, crash_pipe=pipe))
            pipe.send(("unexpected_completion",))
            return
        with tempfile.TemporaryDirectory(prefix="commit-side-", dir=Path(root).parent) as directory:
            probe: Any = Explorer(directory, initialize=False)
            try:
                planned = probe.step(snapshot, action, cached=False)
                assert planned.outcome.exception is None, planned.outcome
                boundary = next(item for item in planned.boundaries if item[0] == cut)
            finally:
                probe.close()
        committed = boundary[1] == "commit" and side == "after"
        engine.model = pickle.loads(planned.successor.model if committed else snapshot.model)
        engine.store = engine.controller()
        engine.current_findings = []
        engine.model.next_uuid = max(engine.model.next_uuid, 1000000+cut*10+(side == "after")*5)
        engine.model.boot = str(__import__("uuid").UUID(int=900000+cut*2+(side == "after")))
        engine.model.certificate = None
        engine.store = engine.controller()
        initialized = engine.call(lambda: engine.store.initialize(engine.owner, boot_id=engine.model.boot))
        engine.model_after(Action("initialize"), initialized)
        engine.model.revision += engine.trace.committed_revisions
        observed = engine.snapshot(snapshot.path)
        pipe.send(("reopened", initialized, observed, engine.check(observed)))
    except BaseException as error:
        pipe.send(("worker_error", type(error).__name__, str(error)))
        raise
    finally:
        engine.close()
        pipe.close()



def receiving_holder(root: Path, operation_id: str | None, pipe: PipeConnection[Any, Any]) -> None:
    from therapy.data_operations import DataOperations
    from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock
    owner = DataDirOwnership.take(ownership_lock(Path(root) / "voice-workers.json"))
    assert owner is not None
    try:
        state = DataOperations(Path(root)).read()
        assert state.phase == "RECEIVING"
        assert state.operation_id == operation_id
        pipe.send(("held", state.phase, state.operation_id))
        signal.pause()
    finally:
        owner.release()


def kill_receiving_holder(root: Path, operation_id: str | None) -> dict[str, Any]:
    import multiprocessing
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(False)
    worker = context.Process(target=receiving_holder, args=(root, operation_id, child))
    try:
        worker.start()
        child.close()
        assert parent.poll(30), "Receiving holder did not report its durable state"
        message = parent.recv()
        assert message == ("held", "RECEIVING", operation_id), message
        worker.kill()
        worker.join(10)
        assert worker.exitcode == -signal.SIGKILL
        return dict(pid=worker.pid, exitcode=worker.exitcode, operation_id=operation_id, phase=message[1])
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(5)
        parent.close()


class ControllerCode:
    def __init__(self, module: types.ModuleType) -> None:
        self.module = module
        try:
            source = Path(cast(str, module.__file__)).read_text()
            self.tree = ast.parse(source)
            compiled = compile(source, str(module.__file__), "exec", dont_inherit=True)
        except (SyntaxError, UnicodeError, OSError) as error:
            raise ValueError("Unclassifiable controller source") from error
        self.codes: dict[str, types.CodeType] = {}
        def collect(code: types.CodeType) -> None:
            self.codes[code.co_qualname] = code
            for value in code.co_consts:
                if isinstance(value, types.CodeType):
                    collect(value)
        collect(compiled)
        self.names: list[str] = []
        self.set_derived_tables: set[str] = set()
        self.built_classes: list[type] = []
        for node in self.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                self.names.append(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                self.names.extend(target.id for target in targets if isinstance(target, ast.Name) and target.id.isupper())
                if isinstance(node.value, ast.DictComp) and len(node.value.generators) == 1:
                    source = node.value.generators[0].iter
                    if isinstance(source, ast.Name) and type(vars(module).get(source.id)) is set:
                        self.set_derived_tables.update(target.id for target in targets if isinstance(target, ast.Name))
        self.wrapper_codes = [self.code(contextlib.contextmanager(cast("Callable[[], Generator[None]]", lambda: None)).__code__),
            self.code(cast("Callable[[Callable[[object], None]], Callable[[object], None]]", cast(Any, dataclasses)._recursive_repr)(lambda value: None).__code__)]

    def value(self, value: Any, label: str) -> list[Any]:
        if isinstance(value, types.CodeType):
            return self.code(value)
        if value is dataclasses.MISSING:
            return ["missing"]
        if value is Ellipsis:
            return ["ellipsis"]
        if type(value) in {str, int, bool, type(None)}:
            return [type(value).__name__, value]
        if type(value) is float:
            return ["float", value.hex()]
        if type(value) is bytes:
            return ["bytes", value.hex()]
        if type(value) in {tuple, list}:
            return [type(value).__name__, [self.value(item, label) for item in value]]
        if type(value) in {set, frozenset}:
            return [type(value).__name__, sorted((self.value(item, label) for item in value), key=lambda item: json.dumps(item, sort_keys=True))]
        if type(value) is dict:
            return ["dict", [[self.value(key, label), self.value(item, label)] for key, item in cast("dict[Any, Any]", value).items()]]
        if label.startswith("controller default") and inspect.isbuiltin(value) and value is time.time:
            return ["native-clock-default", "time.time", sys.implementation.cache_tag]
        raise ValueError(f"Unclassifiable {label}: {type(value).__name__}")

    def code(self, code: types.CodeType) -> list[Any]:
        names = ("co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_nlocals", "co_stacksize", "co_flags",
            "co_code", "co_consts", "co_names", "co_varnames", "co_freevars", "co_cellvars", "co_exceptiontable")
        return ["code", [[name, self.value(getattr(code, name), "controller code constant")] for name in names]]

    def function(self, function: object, label: str, owner: type | None = None, seen: set[int] | None = None) -> list[Any]:
        if not inspect.isfunction(function):
            raise ValueError(f"Unclassifiable controller callable {label}: {type(function).__name__}")
        seen = set() if seen is None else seen
        if id(function) in seen:
            raise ValueError(f"Unclassifiable controller decorator cycle: {label}")
        seen = seen | {id(function)}
        wrapped = getattr(function, "__wrapped__", None)
        code = self.code(function.__code__)
        if wrapped is not None and code not in self.wrapper_codes:
            raise ValueError(f"Unclassifiable controller decorator: {label}")
        closure: list[list[Any]] = []
        for name, cell in zip(function.__code__.co_freevars, function.__closure__ or (), strict=True):
            value = cell.cell_contents
            if wrapped is not None and value is wrapped and name in {"func", "user_function"}:
                token = ["wrapped"]
            elif owner is not None and value is owner:
                token = ["owner-class"]
            elif name == "__dataclass_builtins_object__" and value is object:
                token = ["dataclass-object"]
            elif name == "FrozenInstanceError" and value is dataclasses.FrozenInstanceError:
                token = ["frozen-error"]
            elif wrapped is not None and name == "repr_running" and type(value) is set and not value:
                token = ["empty-repr-state"]
            else:
                raise ValueError(f"Unclassifiable controller closure {label}.{name}")
            closure.append([name, token])
        return ["function", function.__module__, function.__qualname__, code, self.value(function.__defaults__, "controller default "+label),
            self.value(function.__kwdefaults__, "controller default "+label), self.value(function.__annotations__, "controller annotations "+label),
            closure, None if wrapped is None else self.function(wrapped, label, owner, seen)]

    def class_value(self, cls: object, label: str) -> list[Any]:
        if not isinstance(cls, type):
            raise ValueError(f"Unclassifiable controller class: {label}")
        attributes: list[list[Any]] = []
        for name, value in sorted(vars(cls).items()):
            if name == "__doc__":
                if value is not None and type(value) is not str:
                    raise ValueError(f"Unclassifiable controller class documentation: {label}")
                continue
            if name in {"__module__", "__qualname__", "__firstlineno__", "__static_attributes__"} or name == "__annotations__" and type(cast(object, value)) is dict and not value:
                continue
            if name == "__slotnames__":
                slots = [self.mangle(slot, base.__name__) for base in cls.__mro__
                    for slot in ([vars(base)["__slots__"]] if isinstance(vars(base).get("__slots__"), str) else vars(base).get("__slots__", ()))
                    if slot not in {"__dict__", "__weakref__"}]
                if type(value) is not list or value != slots:
                    raise ValueError(f"Unclassifiable controller slot cache: {label}")
                continue
            if name in {"__dict__", "__weakref__"} and isinstance(value, types.GetSetDescriptorType):
                if value.__objclass__ is not cls or value.__name__ != name:
                    raise ValueError(f"Unclassifiable controller descriptor binding: {label}.{name}")
                continue
            if isinstance(value, types.MemberDescriptorType):
                if value.__objclass__ is not cls or value.__name__ != name or "__slots__" not in vars(cls):
                    raise ValueError(f"Unclassifiable controller slot binding: {label}.{name}")
                continue
            if name == "__dataclass_params__":
                token = ["dataclass-params", [getattr(value, key) for key in ("init", "repr", "eq", "order", "unsafe_hash", "frozen")]]
            elif name == "__dataclass_fields__":
                token = ["fields", [[key, self.value(item.type, "controller field annotation"), self.value(item.default, "controller default "+label+"."+key),
                    self.value(item.default_factory, "controller default "+label+"."+key), item.init, item.repr, item.hash, item.compare, item.kw_only,
                    self.value(dict(item.metadata), "controller field metadata")] for key, item in value.items()]]
            elif isinstance(value, (staticmethod, classmethod)):
                token = [type(cast(Any, value)).__name__, self.function(cast(Any, value).__func__, label+"."+name, cls)]
            elif inspect.isfunction(value) or callable(value):
                token = self.function(value, label+"."+name, cls)
            elif isinstance(value, property):
                raise ValueError(f"Unclassifiable controller decorator: {label}.{name}")
            else:
                token = self.value(value, "controller class attribute "+label+"."+name)
            attributes.append([name, token])
        return ["class", cls.__module__, cls.__qualname__, [[base.__module__, base.__qualname__] for base in cls.__bases__], attributes]

    def payload(self, namespace: dict[str, Any]) -> list[Any]:
        result: list[list[Any]] = []
        for name in self.names:
            if name not in namespace:
                raise ValueError(f"Unclassifiable resident controller name: {name}")
            value = namespace[name]
            if isinstance(value, type):
                token = self.class_value(value, name)
            elif name in {node.name for node in self.tree.body if isinstance(node, ast.FunctionDef)}:
                token = self.function(value, name)
            else:
                token = self.value(value, "controller static domain "+name)
            result.append([name, token])
        return [sys.implementation.cache_tag, list(sys.version_info[:3]), sqlite3.sqlite_version, result]

    def fingerprint(self, namespace: dict[str, Any]) -> str:
        payload = self.payload(namespace)
        for name, token in payload[-1]:
            if name in self.set_derived_tables and token[0] == "dict":
                # The local comparison checks iteration order. Hash seeding varies across processes.
                cast("list[list[Any]]", token[1]).sort(key=lambda pair: json.dumps(pair[0], ensure_ascii=True, separators=(",", ":")))
        return sha256(json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()

    def difference(self, actual: list[Any] | str | int | None, expected: Any, path: str = "controller") -> str:
        if type(actual) is not type(expected):
            return path+": different value types"
        if isinstance(actual, list):
            if len(actual) != len(expected):
                return path+f": lengths {len(actual)} and {len(expected)}"
            for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
                if left != right:
                    return self.difference(left, right, path+f"[{index}]")
        return path+f": {str(actual)[:100]!r} and {str(expected)[:100]!r}"

    def literal(self, node: ast.expr, environment: dict[str, Any], label: str) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id in environment:
            return environment[node.id]
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            items = [self.literal(item, environment, label) for item in node.elts]
            for item in items:
                self.value(item, label)
            return tuple(items) if isinstance(node, ast.Tuple) else set(items) if isinstance(node, ast.Set) else items
        if isinstance(node, ast.DictComp):
            return self.literal_table(node, environment, label)
        if isinstance(node, ast.Dict):
            pairs = [(self.literal(cast(ast.expr, key), environment, label), self.literal(value, environment, label)) for key, value in zip(node.keys, node.values, strict=True)]
            for key, value in pairs:
                self.value(key, label)
                self.value(value, label)
            return dict(pairs)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = self.literal(node.operand, environment, label)
            if type(value) in {int, float}:
                return -value
        if isinstance(node, ast.Attribute):
            value = self.literal(node.value, environment, label)
            if type(value) is types.ModuleType and node.attr in vars(value):
                return vars(value)[node.attr]
        if isinstance(node, ast.IfExp):
            return self.literal(node.body if self.literal(node.test, environment, label) else node.orelse, environment, label)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.In):
            return self.literal(node.left, environment, label) in self.literal(node.comparators[0], environment, label)
        if isinstance(node, ast.Call) and not node.keywords:
            if isinstance(node.func, ast.Name) and node.func.id in {"frozenset", "sorted"} and len(node.args) == 1:
                value = self.literal(node.args[0], environment, label)
                self.value(value, label)
                return frozenset(value) if node.func.id == "frozenset" else sorted(value)
            if isinstance(node.func, ast.Attribute):
                value = self.literal(node.func.value, environment, label)
                if node.func.attr == "split" and type(value) is str and not node.args:
                    return value.split()
                if node.func.attr == "update" and type(value) is dict and len(node.args) == 1:
                    other = self.literal(node.args[0], environment, label)
                    if type(other) is dict:
                        cast("dict[Any, Any]", value).update(cast("dict[Any, Any]", other))
                        return None
        raise ValueError(f"Unclassifiable {label}: {ast.dump(node, include_attributes=False)}")

    def literal_table(self, node: ast.DictComp, environment: dict[str, Any], label: str) -> dict[Any, Any]:
        refusal = f"Unclassifiable {label}: {ast.dump(node, include_attributes=False)}"
        if len(node.generators) != 1 or any(isinstance(part, ast.Call) for part in ast.walk(node)):
            raise ValueError(refusal)
        generator = node.generators[0]
        if generator.is_async or generator.ifs or not isinstance(generator.target, ast.Name):
            raise ValueError(refusal)
        if not isinstance(generator.iter, ast.Name) or generator.iter.id not in environment:
            raise ValueError(refusal)
        domain_name = generator.iter.id
        declarations = [item.value for item in self.tree.body if isinstance(item, ast.Assign)
            and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name) and item.targets[0].id == domain_name]
        if len(declarations) != 1 or not isinstance(declarations[0], (ast.Set, ast.List, ast.Tuple)):
            raise ValueError(refusal)
        domain: Any = self.literal(declarations[0], {}, label)
        domain_token = self.value(domain, label)
        if self.value(environment[domain_name], label) != domain_token:
            raise ValueError(refusal)
        if type(domain) is set:
            resident_domain = vars(self.module).get(domain_name)
            if self.value(resident_domain, label) != domain_token:
                raise ValueError("Incompatible resident controller and compiled source at "+domain_name)
            domain = resident_domain
        table: dict[Any, Any] = {}
        for item in domain:
            scope = {**environment, generator.target.id: item}
            key = self.literal(node.key, scope, label)
            value = self.literal(node.value, scope, label)
            self.value(key, label)
            self.value(value, label)
            table[key] = value
        return table

    @staticmethod
    def mangle(name: str, owner: str) -> str:
        return "_"+owner.lstrip("_")+name if name.startswith("__") and not name.endswith("__") else name

    def source_function(self, node: ast.FunctionDef, environment: dict[str, Any], prefix: str = "", owner: type | None = None) -> Any:
        label = prefix+node.name
        code = self.codes[label]
        defaults = tuple(self.literal(item, environment, "controller default "+label) for item in node.args.defaults) or None
        closure = None
        if code.co_freevars:
            if code.co_freevars != ("__class__",) or owner is None:
                raise ValueError(f"Unclassifiable controller closure: {label}")
            closure = (types.CellType(owner),)
        function: Any = types.FunctionType(code, self.module.__dict__, node.name, defaults, closure)
        function.__kwdefaults__ = {self.mangle(arg.arg, owner.__name__) if owner else arg.arg: self.literal(value, environment, "controller default "+label)
            for arg, value in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True) if value is not None} or None
        arguments = [*node.args.posonlyargs, *node.args.args, *([node.args.vararg] if node.args.vararg else []),
            *node.args.kwonlyargs, *([node.args.kwarg] if node.args.kwarg else [])]
        function.__annotations__ = {self.mangle(arg.arg, owner.__name__) if owner else arg.arg: ast.unparse(arg.annotation) for arg in arguments if arg.annotation}
        if node.returns:
            function.__annotations__["return"] = ast.unparse(node.returns)
        for decorator in reversed(node.decorator_list):
            if isinstance(decorator, ast.Name) and decorator.id == "contextmanager":
                function = contextlib.contextmanager(function)
            elif isinstance(decorator, ast.Name) and decorator.id == "staticmethod":
                function = staticmethod(function)
            else:
                raise ValueError(f"Unclassifiable controller decorator {label}: {ast.unparse(decorator)}")
        return function

    def source_class(self, node: ast.ClassDef, environment: dict[str, Any]) -> type:
        if node.keywords:
            raise ValueError(f"Unclassifiable controller class keywords: {node.name}")
        bases: tuple[Any, ...] = tuple(self.literal(base, environment, "controller base") if not isinstance(base, ast.Name) or base.id in environment else
            {"RuntimeError": RuntimeError, "object": object}.get(base.id) for base in node.bases) or (object,)
        if any(not any(base is allowed for allowed in (RuntimeError, object, *self.built_classes)) for base in bases):
            raise ValueError(f"Unclassifiable controller base: {node.name}")
        namespace: dict[str, Any] = {"__module__": self.module.__name__}
        functions: list[ast.FunctionDef] = []
        for item in node.body:
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                name = self.mangle(item.target.id, node.name)
                namespace.setdefault("__annotations__", {})[name] = ast.unparse(item.annotation)
                if item.value is not None:
                    value = self.literal(item.value, environment, "controller default "+node.name+"."+name)
                    self.value(value, "controller literal class default")
                    namespace[name] = value
            elif isinstance(item, ast.FunctionDef):
                if item.name in {"__init_subclass__", "__class_getitem__"}:
                    raise ValueError(f"Unclassifiable controller class hook: {node.name}.{item.name}")
                functions.append(item)
                namespace[self.mangle(item.name, node.name)] = lambda *args, **kwargs: None  # pyright: ignore[reportUnknownLambdaType]
            elif isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name) and item.targets[0].id == "__slots__":
                slots = self.literal(item.value, environment, "controller slots")
                if type(slots) not in {tuple, list, str} or not all(type(name) is str for name in ([slots] if type(slots) is str else slots)):
                    raise ValueError(f"Unclassifiable controller slots: {node.name}")
                namespace["__slots__"] = slots
            elif not isinstance(item, ast.Pass) and not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str)):
                raise ValueError(f"Unclassifiable controller class initializer: {node.name}")
        cls = type(node.name, bases, namespace)
        for decorator in reversed(node.decorator_list):
            if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name) and decorator.func.id == "dataclass" and not decorator.args:
                options: dict[Any, Any] = {item.arg: self.literal(item.value, environment, "controller dataclass option") for item in decorator.keywords}
                if any(type(value) is not bool for value in options.values()):
                    raise ValueError(f"Unclassifiable controller decorator options: {node.name}")
                cls = dataclasses.dataclass(cls, **options)
            elif isinstance(decorator, ast.Name) and decorator.id == "dataclass":
                cls = dataclasses.dataclass(cls)
            else:
                raise ValueError(f"Unclassifiable controller decorator {node.name}: {ast.unparse(decorator)}")
        for function in functions:
            setattr(cls, self.mangle(function.name, node.name), self.source_function(function, environment, node.name+".", cls))
        self.built_classes.append(cls)
        return cls

    def statements(self, nodes: list[ast.stmt], environment: dict[str, Any]) -> None:
        for node in nodes:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                    continue
                for alias in node.names:
                    module = sys.modules.get(cast(str, node.module) if isinstance(node, ast.ImportFrom) else alias.name)
                    if type(module) is not types.ModuleType:
                        raise ValueError(f"Unclassifiable controller import: {alias.name}")
                    value = vars(module).get(alias.name) if isinstance(node, ast.ImportFrom) else module
                    name = alias.asname or alias.name
                    if value is None or self.module.__dict__.get(name) is not value:
                        raise ValueError(f"Unclassifiable controller import binding: {name}")
                    environment[name] = value
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                value = self.literal(node.value, environment, "controller static domain")
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    environment[target.id] = value
                elif isinstance(target, ast.Subscript):
                    self.literal(target.value, environment, "controller static domain")[self.literal(target.slice, environment, "controller static domain")] = value
                else:
                    raise ValueError("Unclassifiable controller assignment")
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                environment[node.target.id] = self.literal(node.value, environment, "controller static domain")
            elif isinstance(node, ast.For) and isinstance(node.target, ast.Name) and not node.orelse:
                for value in self.literal(node.iter, environment, "controller static domain"):
                    environment[node.target.id] = value
                    self.statements(node.body, environment)
            elif isinstance(node, ast.If):
                self.statements(node.body if self.literal(node.test, environment, "controller static domain") else node.orelse, environment)
            elif isinstance(node, ast.FunctionDef):
                environment[node.name] = self.source_function(node, environment)
            elif isinstance(node, ast.ClassDef):
                environment[node.name] = self.source_class(node, environment)
            elif isinstance(node, ast.Expr):
                self.literal(node.value, environment, "controller static domain")
            else:
                raise ValueError(f"Unclassifiable controller initializer: {type(node).__name__}")

    def resident(self) -> str:
        try:
            return self.fingerprint(self.module.__dict__)
        except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
            raise ValueError(f"Unclassifiable resident controller: {type(error).__name__}") from error

    def verified(self) -> str:
        expected: dict[str, Any] = {}
        try:
            self.statements(self.tree.body, expected)
            actual_payload, expected_payload = self.payload(self.module.__dict__), self.payload(expected)
        except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
            raise ValueError(f"Unclassifiable controller comparison: {type(error).__name__}") from error
        if actual_payload != expected_payload:
            raise ValueError("Incompatible resident controller and compiled source at "+self.difference(actual_payload, expected_payload))
        return self.resident()
