"""Witness, from inside a process, which pipeline source it actually executes.

One-off diagnostic instrumentation for the queued-clock G-14 negative control.
The controller copies this file into its packet as `witness/sitecustomize.py`
and names that directory in the owned server's `PYTHONPATH`, so every Python
process the server starts loads it through the interpreter's normal `site`
step. Nothing is installed unless `THERAPY_E2E_IMPORT_WITNESS_DIR` is set.

It imports nothing itself: a Python audit hook sees the pipeline module's own
`exec` when the process reaches its ordinary import, and records the executing
code object's filename, that file's hash, and whether the code equals a fresh
compile of those bytes. The next audit event after the import returns (or the
interpreter's exit) records the finished module. Each record carries the pid,
its start time, the kernel boot id and the argv.

Stdlib only: it runs before anything else in the process exists.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import CodeType
from typing import cast

WITNESS_DIR_ENV = "THERAPY_E2E_IMPORT_WITNESS_DIR"
MARKER_ENV = "THERAPY_E2E_SERVER_ID"
TARGET_MODULE = "therapy.integrations.pipecat.pipeline"
TARGET_SUFFIX = "/therapy/integrations/pipecat/pipeline.py"
LOGGING_MODULE = "therapy.observability.logging"

_CODE_FIELDS = (
    "co_name",
    "co_qualname",
    "co_filename",
    "co_firstlineno",
    "co_argcount",
    "co_posonlyargcount",
    "co_kwonlyargcount",
    "co_flags",
    "co_stacksize",
    "co_code",
    "co_names",
    "co_varnames",
    "co_freevars",
    "co_cellvars",
    "co_linetable",
    "co_exceptiontable",
)


def _constant_digest(value: object) -> str:
    if isinstance(value, CodeType):
        return code_digest(value)
    if isinstance(value, tuple):
        parts = [_constant_digest(item) for item in cast("tuple[object, ...]", value)]
        return "tuple(" + ",".join(parts) + ")"
    if isinstance(value, frozenset):
        parts = sorted(
            _constant_digest(item) for item in cast("frozenset[object]", value)
        )
        return "frozenset(" + ",".join(parts) + ")"
    return type(value).__name__ + ":" + repr(value)


def code_digest(code: CodeType) -> str:
    """A digest of what a code object runs, nested code included.

    Structural rather than `marshal`: marshal's output depends on reference
    counts, so two compiles of the same bytes need not serialize alike.
    """
    digest = hashlib.sha256()
    for field in _CODE_FIELDS:
        digest.update(f"{field}={getattr(code, field)!r};".encode())
    for constant in code.co_consts:
        digest.update(_constant_digest(constant).encode())
        digest.update(b";")
    return digest.hexdigest()


def process_identity(proc: Path = Path("/proc")) -> dict[str, object]:
    """This process as `/proc` names it now; None where the platform has no answer."""
    start_ticks: int | None = None
    boot_id: str | None = None
    try:
        stat = (proc / "self" / "stat").read_text(encoding="ascii")
        # Field 22 overall; the command name may itself contain spaces or ')'.
        start_ticks = int(stat.rpartition(")")[2].split()[19])
        boot_id = (
            (proc / "sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        )
    except (OSError, ValueError, IndexError):
        pass
    return {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "start_ticks": start_ticks,
        "boot_id": boot_id,
        "marker": os.environ.get(MARKER_ENV),
        "argv": list(getattr(sys, "orig_argv", sys.argv)),
    }


class ImportWitness:
    """Records the target module's execution in this process, once."""

    def __init__(self, directory: Path, proc: Path = Path("/proc")) -> None:
        self._directory = directory
        self._proc = proc
        self._lock = threading.Lock()
        self._busy = threading.local()
        self._path: Path | None = None
        self._owner: int | None = None
        self._executing = False
        self._imported = False
        self._failed = False

    def _write(self, event: str, **fields: object) -> None:
        with self._lock:
            pid = os.getpid()
            if self._path is None or self._owner != pid:
                self._owner = pid
                self._path = self._directory / f"{pid}-{time.time_ns()}.jsonl"
            record = {
                "event": event,
                "time_ns": time.time_ns(),
                **process_identity(self._proc),
                **fields,
            }
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def boot(self) -> None:
        self._write(
            "boot",
            sys_path=list(sys.path),
            pythonpath=os.environ.get("PYTHONPATH"),
            dont_write_bytecode=bool(sys.dont_write_bytecode),
            already_loaded=TARGET_MODULE in sys.modules,
        )

    def forked(self) -> None:
        # A forked child runs its parent's module and proves nothing of its own.
        self._lock = threading.Lock()
        self._path = None
        self._write("fork", parent_had_imported=self._imported)

    def _record_exec(self, code: CodeType) -> None:
        source = Path(code.co_filename).read_bytes()
        compiled = compile(source, code.co_filename, "exec", dont_inherit=True)
        self._write(
            "exec",
            filename=code.co_filename,
            source_sha256=hashlib.sha256(source).hexdigest(),
            code_sha256=code_digest(code),
            compiled_sha256=code_digest(compiled),
        )
        self._executing = True

    def _record_finished(self) -> None:
        module = sys.modules.get(TARGET_MODULE)
        spec = getattr(module, "__spec__", None)
        if module is None or getattr(spec, "_initializing", False):
            return
        self._executing = False
        self._imported = True
        # Read only if the process already loaded it: its own per-process id,
        # the one every record it logs carries.
        logging_module = sys.modules.get(LOGGING_MODULE)
        self._write(
            "imported",
            module_file=getattr(module, "__file__", None),
            service_instance_id=getattr(logging_module, "SERVICE_INSTANCE_ID", None),
        )

    def audit(self, event: str, args: tuple[object, ...]) -> None:
        """The audit hook. Never raises: the server's work is not this hook's to stop."""
        # Past the import this returns at once for everything but another `exec`.
        if self._failed or (event != "exec" and not self._executing):
            return
        if getattr(self._busy, "now", False):
            return
        self._busy.now = True
        try:
            code = args[0] if event == "exec" and args else None
            if (
                isinstance(code, CodeType)
                and code.co_name == "<module>"
                and code.co_filename.replace(os.sep, "/").endswith(TARGET_SUFFIX)
            ):
                # A second execution is recorded too; the verifier refuses it.
                self._record_exec(code)
            elif self._executing:
                self._record_finished()
        except Exception as error:  # noqa: BLE001 - reported, and refused by the verifier
            self._failed = True
            try:
                self._write("error", error=type(error).__name__, detail=str(error))
            except Exception:  # noqa: BLE001 - nothing left to report it to
                pass
        finally:
            self._busy.now = False


def install(directory: Path) -> ImportWitness:
    """Start witnessing this process into `directory`."""
    witness = ImportWitness(directory)
    witness.boot()
    sys.addaudithook(witness.audit)
    # A process that raises no further audit event still reports its import.
    atexit.register(witness.audit, "exit", ())
    os.register_at_fork(after_in_child=witness.forked)
    return witness


def install_from_environment() -> ImportWitness | None:
    """Install when the test-only switch names a directory; otherwise do nothing."""
    directory = os.environ.get(WITNESS_DIR_ENV)
    if not directory:
        return None
    try:
        return install(Path(directory))
    except Exception:  # noqa: BLE001 - a missing boot record is itself refused
        return None


if __name__ == "sitecustomize":
    install_from_environment()
