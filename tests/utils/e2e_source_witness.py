"""Record where a process imports `therapy` from.

`tests/utils/e2e_source.py` copies this file into a server's data dir as
`sitecustomize.py`, first on `PYTHONPATH`, so every interpreter an isolated e2e
server starts loads it. The record is written when the import is answered, by
the finder that answers it, into the directory `THERAPY_E2E_SOURCE_IMPORTS`
names. Stdlib only.

A process that announces a startup attempt (`therapy.server` sets
`THERAPY_E2E_STARTUP_ATTEMPT`, its children inherit it) is a server main
process: it also records that attempt under `incarnations/`, which is how the
loaded arm tells each main incarnation from its workers without guessing.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from types import ModuleType

IMPORTS_ENV = "THERAPY_E2E_SOURCE_IMPORTS"
PACKAGE = "therapy"
ATTEMPT_ENV = "THERAPY_E2E_STARTUP_ATTEMPT"
INCARNATIONS = "incarnations"


def _own_sha256() -> str | None:
    try:
        with open(__file__, "rb") as source:
            return hashlib.sha256(source.read()).hexdigest()
    except OSError:
        return None


#: The bytes of this copy, as the process that loaded it reads them.
_SHA256 = _own_sha256()


def _starttime() -> int | None:
    """This process's kernel start time, which tells it from a later owner of its pid."""
    try:
        with open("/proc/self/stat", encoding="utf-8") as stat:
            return int(stat.read().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _argv() -> list[str]:
    try:
        with open("/proc/self/cmdline", "rb") as cmdline:
            raw = cmdline.read()
    except OSError:
        return []
    return [item.decode("utf-8", errors="replace") for item in raw.split(b"\0") if item]


def _cpus() -> str | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("Cpus_allowed_list:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _record(directory: str, origin: str | None) -> None:
    _write(directory, {"origin": origin, "argv": _argv()})


def _write(directory: str, fields: dict[str, object]) -> None:
    starttime = _starttime()
    # Named by both, so a later process given this pid adds a record and replaces none.
    name = f"{os.getpid()}-{starttime}"
    record = {
        "pid": os.getpid(),
        "starttime": starttime,
        **fields,
        "witness_sha256": _SHA256,
    }
    try:
        os.makedirs(directory, exist_ok=True)
        staging = os.path.join(directory, f".{name}.staging")
        with open(staging, "w", encoding="utf-8") as file:
            json.dump(record, file)
        os.replace(staging, os.path.join(directory, f"{name}.json"))
    except OSError:
        # No record is what the harness reads as a process it cannot vouch for.
        return


class _Witness:
    """Answer the first import of the package as the finders after this one would."""

    def __init__(self, directory: str) -> None:
        self._directory = directory

    def find_spec(
        self,
        name: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if name != PACKAGE:
            return None
        sys.meta_path.remove(self)
        spec: ModuleSpec | None = None
        for finder in list(sys.meta_path):
            find = getattr(finder, "find_spec", None)
            spec = None if find is None else find(name, path, target)
            if spec is not None:
                break
        _record(self._directory, None if spec is None else spec.origin)
        return spec


class _Announcement:
    """Record the startup attempt this process announces, once."""

    def __init__(self, directory: str) -> None:
        self._directory = os.path.join(directory, INCARNATIONS)
        self._done = False

    def __call__(self, event: str, arguments: tuple[object, ...]) -> None:
        if self._done or event != "os.putenv":
            return
        key, value = arguments[0], arguments[1]
        if isinstance(key, bytes):
            key = key.decode("utf-8", errors="replace")
        if key != ATTEMPT_ENV:
            return
        self._done = True
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        _write(self._directory, {"attempt": value, "argv": _argv(), "cpus": _cpus()})


def install() -> None:
    directory = os.environ.get(IMPORTS_ENV)
    if directory:
        sys.meta_path.insert(0, _Witness(directory))
        if ATTEMPT_ENV not in os.environ:
            sys.addaudithook(_Announcement(directory))


install()
