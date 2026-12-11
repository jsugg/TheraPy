"""Host-only contracts for an explicit no-dump real-pipeline E2E server."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TextIO, cast

import pytest

from tests.utils import isolated_server

_SERVE = isolated_server._serve_isolated
_HOST_DUMP = "/PRIVATE_HOST_DUMP"


class _FakeProcess:
    """Only the subprocess lifecycle used by ``_serve_isolated``."""

    def __init__(self, lifecycle: list[str]) -> None:
        self._lifecycle = lifecycle

    def poll(self) -> int | None:
        self._lifecycle.append("poll")
        return None

    def terminate(self) -> None:
        self._lifecycle.append("terminate")

    def wait(self, timeout: float | None = None) -> int:
        assert timeout == 10
        self._lifecycle.append("wait")
        return 0

    def kill(self) -> None:
        self._lifecycle.append("kill")


class _PopenFactory:
    def __init__(self, lifecycle: list[str]) -> None:
        self.lifecycle = lifecycle
        self.argv: list[str] | None = None
        self.cwd: object | None = None
        self.stdout: TextIO | None = None
        self.stderr: object | None = None
        self.env: Mapping[str, str] | None = None
        self.process = _FakeProcess(lifecycle)

    def __call__(
        self,
        args: Sequence[str],
        *,
        cwd: object,
        stdout: TextIO,
        stderr: object,
        env: Mapping[str, str] | None = None,
    ) -> _FakeProcess:
        assert self.argv is None, "the fixture must spawn exactly one server"
        self.argv = list(args)
        self.cwd = cwd
        self.stdout = stdout
        self.stderr = stderr
        self.env = env
        self.lifecycle.append("popen")
        return self.process


def _install_host_fakes(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_PopenFactory, list[str]]:
    """Replace only existing host process/readiness boundaries."""
    lifecycle: list[str] = []
    popen = _PopenFactory(lifecycle)
    monkeypatch.setattr(isolated_server, "_free_port", lambda: 8_100)

    def in_container(path: Path) -> str:
        return f"/container/{path.name}"

    monkeypatch.setattr(isolated_server, "_in_container", in_container)
    monkeypatch.setattr(isolated_server, "_server_cpu_prefix", lambda: list[str]())
    monkeypatch.setattr(isolated_server.subprocess, "Popen", popen)

    def check_image(marker: str) -> None:
        return None

    monkeypatch.setattr(isolated_server, "_check_image_environment", check_image)

    def readiness(name: str) -> Callable[[str, _FakeProcess], None]:
        def observe(base_url: str, process: _FakeProcess, **kwargs: object) -> None:
            assert base_url == "http://127.0.0.1:8100"
            assert process is popen.process
            lifecycle.append(name)

        return observe

    monkeypatch.setattr(isolated_server, "_await_health", readiness("health"))
    monkeypatch.setattr(isolated_server, "_await_voice_gateway", readiness("voice"))
    monkeypatch.setattr(isolated_server, "_await_warm_models", readiness("models"))

    def stop(marker: str, server_log: TextIO | None = None) -> bool:
        assert marker == "server-data"
        assert server_log is popen.stdout
        lifecycle.append("stop")
        return True

    monkeypatch.setattr(isolated_server, "_stop_container_server", stop)
    monkeypatch.setenv("THERAPY_DUMP_HELD_TURNS", _HOST_DUMP)
    for name in (
        "THERAPY_E2E_RESOURCE_ARM",
        "THERAPY_E2E_SERVER_CPUS",
        "THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS",
    ):
        monkeypatch.delenv(name, raising=False)
    return popen, lifecycle


def _environment(argv: list[str]) -> list[str]:
    return [argv[index + 1] for index, value in enumerate(argv) if value == "-e"]


def _exercise(server: Iterator[str], lifecycle: list[str]) -> str:
    assert isinstance(server, Generator)
    base_url = next(cast("Iterator[str]", server))
    server.close()
    assert lifecycle == [
        "popen",
        "health",
        "voice",
        "models",
        "poll",
        "stop",
        "terminate",
        "wait",
    ]
    return base_url


def test_explicit_no_dump_overrides_host_and_inherited_container_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real docker argv carries one explicit empty no-dump override."""
    popen, lifecycle = _install_host_fakes(monkeypatch)
    data_dir = tmp_path / "server-data"
    data_dir.mkdir()
    server = _SERVE(
        data_dir,
        test_mode=False,
        wait_for_voice_gateway=True,
        wait_for_warm_models=True,
        log_path=tmp_path / "server.log",
        disable_held_turn_dump=True,
    )
    assert _exercise(server, lifecycle) == "http://127.0.0.1:8100"
    assert popen.argv is not None
    environment = _environment(popen.argv)
    dump_values = [
        value for value in environment if value.startswith("THERAPY_DUMP_HELD_TURNS=")
    ]

    assert dump_values == ["THERAPY_DUMP_HELD_TURNS="]
    assert _HOST_DUMP not in " ".join(popen.argv)
    assert not any(value.startswith("THERAPY_TEST_MODE=") for value in environment)
    assert any(
        value.startswith("THERAPY_EMBEDDINGS_CACHE_DIR=") for value in environment
    )
    assert popen.argv[-7:] == [
        "therapy",
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "therapy.server",
    ]
    assert popen.stderr == subprocess.STDOUT


def test_default_behavior_retains_the_host_dump_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing callers still map a configured host dump directory."""
    popen, lifecycle = _install_host_fakes(monkeypatch)
    data_dir = tmp_path / "server-data"
    data_dir.mkdir()
    server = _SERVE(
        data_dir,
        test_mode=False,
        wait_for_voice_gateway=True,
        wait_for_warm_models=True,
        log_path=tmp_path / "server.log",
    )
    assert _exercise(server, lifecycle) == "http://127.0.0.1:8100"
    assert popen.argv is not None
    dump_values = [
        value
        for value in _environment(popen.argv)
        if value.startswith("THERAPY_DUMP_HELD_TURNS=")
    ]

    assert dump_values == ["THERAPY_DUMP_HELD_TURNS=/container/PRIVATE_HOST_DUMP"]


def test_no_dump_conflicts_with_an_explicit_dump_directory_before_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Conflicting ownership fails before a docker process can be created."""
    popen, lifecycle = _install_host_fakes(monkeypatch)
    data_dir = tmp_path / "server-data"
    data_dir.mkdir()
    explicit_dump = tmp_path / "explicit-dump"
    server = _SERVE(
        data_dir,
        test_mode=False,
        log_path=tmp_path / "server.log",
        held_turn_dump_dir=explicit_dump,
        disable_held_turn_dump=True,
    )

    with pytest.raises(
        ValueError, match="disable_held_turn_dump conflicts with held_turn_dump_dir"
    ):
        next(server)
    assert popen.argv is None
    assert lifecycle == []
