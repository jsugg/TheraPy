"""A test-mode e2e server reaches its tests only once its workers are warm (C2 S6).

From S6 test mode runs the conversation worker pool too. Nothing the e2e lane
waited on covered it: `checks["models"]` reads "disabled" in test mode, and the
voice gateway is up seconds before the workers are. A lane let in early shares
the server's cores with every worker's warm-up (harness B1, test-mode half).
"""

from __future__ import annotations

import json
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import redirect_stderr
from pathlib import Path
from typing import TextIO
from unittest.mock import patch

import pytest

from tests.utils import isolated_server
from therapy.server import report_e2e_warm_budgets


class _Server:
    """Only the process lifecycle `_serve_isolated` drives."""

    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        return 0

    def kill(self) -> None:
        return None


def _spawn(
    args: Sequence[str],
    *,
    cwd: object,
    stdout: TextIO,
    stderr: object,
    env: Mapping[str, str] | None = None,
) -> _Server:
    named = {
        value.partition("=")[0]: value.partition("=")[2]
        for index, flag in enumerate(args[:-1])
        if flag == "-e" and "=" in (value := args[index + 1])
    }
    assert "THERAPY_E2E_PROGRESS_PATH" in named
    named["THERAPY_E2E_PROGRESS_PATH"] = str(
        Path(stdout.name).parent
        / Path(named["THERAPY_DATA_DIR"]).name
        / "startup.progress"
    )
    named["THERAPY_E2E_STARTUP_ATTEMPT"] = "1"
    with patch.dict("os.environ", named, clear=True), redirect_stderr(stdout):
        report_e2e_warm_budgets()
    return _Server()


class _Readiness:
    """`/ready` as a test-mode server answers it while its workers warm."""

    def __init__(self, workers: Sequence[str]) -> None:
        self._workers = tuple(workers)
        self.read: list[str] = []

    def __call__(
        self, url: str, path: str, timeout: float, *, body: bool
    ) -> isolated_server._ProbeReply:
        del timeout
        assert url == "http://127.0.0.1:8100"
        assert path == "/ready"
        assert body
        state = self._workers[min(len(self.read), len(self._workers) - 1)]
        self.read.append(state)
        checks = {"voice": "ready", "models": "disabled", "workers": state}
        return isolated_server._ProbeReply(
            200,
            json.dumps({"status": "ready", "checks": checks}).encode(),
            f"server-data 1 {time.monotonic()} 123",
        )


def _install_fakes(monkeypatch: pytest.MonkeyPatch, readiness: _Readiness) -> None:
    def in_container(path: Path) -> str:
        return f"/container/{path.name}"

    def ready(base_url: str, process: _Server, **kwargs: object) -> None:
        del base_url, process, kwargs

    def stop(marker: str, server_log: TextIO | None = None) -> bool:
        del marker, server_log
        return True

    def no_wait(seconds: float) -> None:
        del seconds

    monkeypatch.setattr(isolated_server, "_free_port", lambda: 8_100)
    monkeypatch.setattr(isolated_server, "_in_container", in_container)
    monkeypatch.setattr(isolated_server, "_server_cpu_prefix", lambda: list[str]())
    monkeypatch.setattr(isolated_server.subprocess, "Popen", _spawn)

    def check_image(marker: str) -> None:
        return None

    monkeypatch.setattr(isolated_server, "_check_image_environment", check_image)
    monkeypatch.setattr(isolated_server, "_await_health", ready)
    monkeypatch.setattr(isolated_server, "_await_voice_gateway", ready)
    monkeypatch.setattr(isolated_server, "_stop_container_server", stop)
    monkeypatch.setattr(isolated_server, "_probe_http", readiness)
    monkeypatch.setattr(isolated_server.time, "sleep", no_wait)
    for name in (
        "THERAPY_DUMP_HELD_TURNS",
        "THERAPY_E2E_RESOURCE_ARM",
        "THERAPY_E2E_SERVER_CPUS",
        "THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_a_test_mode_server_is_served_only_once_its_workers_are_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`e2e_server`'s shape: test mode, waiting for the voice gateway.

    RED at 9a246e1: the server was handed out on the voice gateway alone, and
    `/ready` was never asked about the workers. Mutation: drop the workers
    wait from `_serve_isolated` -> RED (`[]`).
    """
    readiness = _Readiness(["starting", "starting", "ready"])
    _install_fakes(monkeypatch, readiness)
    data_dir = tmp_path / "server-data"
    data_dir.mkdir()

    server = isolated_server._serve_isolated(
        data_dir, wait_for_voice_gateway=True, log_path=tmp_path / "server.log"
    )
    next(server)
    assert isinstance(server, Generator)
    server.close()

    print(f"[workers] /ready read before the server was handed out: {readiness.read}")
    assert readiness.read == ["starting", "starting", "ready"], (
        "the test-mode server was handed out before its workers were warm"
    )
