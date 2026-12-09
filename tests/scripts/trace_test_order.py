"""Opt-in test-order diagnostics, never a test admissibility rule.

Load with ``-p tests.scripts.trace_test_order --test-order-trace=DIR``.
Each process appends JSONL to its own worker/PID file and flushes every event.
The session_start UTC anchor pairs with that event's monotonic_ns timestamp.
Controller streams can contain xdist's forwarded reports; worker streams show
execution in each worker. Trace I/O failures disable that stream without changing
pytest outcomes. An abrupt process death can leave a stream without session_finish.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic_ns
from typing import TextIO

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.getgroup("test-order diagnostics").addoption(
        "--test-order-trace",
        metavar="DIR",
        default=None,
        help="Append per-process test-order JSONL diagnostics to DIR.",
    )


def pytest_configure(config: pytest.Config) -> None:
    directory = config.getoption("test_order_trace")
    if directory is None:
        return
    trace = _Trace(Path(directory), config)
    config.add_cleanup(trace.close)
    config.pluginmanager.register(trace, "test-order-trace-writer")


class _Trace:
    def __init__(self, directory: Path, config: pytest.Config) -> None:
        self.pid = os.getpid()
        worker_input = getattr(config, "workerinput", None)
        self.role = "worker" if worker_input is not None else "controller"
        self.worker_id = (
            str(worker_input["workerid"]) if worker_input is not None else "controller"
        )
        filename_id = "".join(
            character if character.isalnum() or character in "_-" else "_"
            for character in self.worker_id
        )
        self.stream: TextIO | None = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            self.stream = (
                directory / f"test-order-{filename_id}-{self.pid}.jsonl"
            ).open("a", encoding="utf-8")
        except OSError as error:
            self._unavailable(error)

    def _emit(self, event: str, **fields: object) -> None:
        if self.stream is None:
            return
        record = {
            "event": event,
            "monotonic_ns": monotonic_ns(),
            "pid": self.pid,
            "worker_id": self.worker_id,
            "role": self.role,
            **fields,
        }
        try:
            self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            self.stream.flush()
        except OSError as error:
            self._unavailable(error)

    def _unavailable(self, error: OSError) -> None:
        self.close()
        try:
            print(
                f"TEST_ORDER_TRACE_UNAVAILABLE worker={self.worker_id} "
                f"pid={self.pid} error={type(error).__name__}",
                file=sys.stderr,
                flush=True,
            )
        except OSError:
            pass

    def close(self) -> None:
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionstart(self) -> None:
        self._emit("session_start", utc_anchor=datetime.now(UTC).isoformat())

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        try:
            self._emit("session_finish", exitstatus=int(session.exitstatus))
        finally:
            self.close()

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        self._emit("test_start", nodeid=nodeid)

    def pytest_runtest_logfinish(self, nodeid: str) -> None:
        self._emit("test_finish", nodeid=nodeid)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        self._emit(
            "test_report",
            nodeid=report.nodeid,
            phase=report.when,
            outcome=report.outcome,
        )
