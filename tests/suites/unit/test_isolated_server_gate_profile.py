"""An isolated e2e server never runs on the gate profile `:8000` holds (spec C2 §8 H2)."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
import os
import subprocess
import sys
from collections import deque
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import closing, redirect_stderr
from pathlib import Path
from typing import TextIO
from unittest.mock import patch

import httpx
import pytest
import uvicorn

import tests.scripts.run_e2e_shards as runner
from tests.utils import isolated_server
from therapy.observability import logging as app_logging
from therapy.observability import telemetry
from therapy.server import (
    E2E_WITNESS_HEADER,
    e2e_http_witness,
    report_e2e_boot_phase,
    report_e2e_warm_budgets,
    report_e2e_warm_phase,
)
from therapy.server import __main__ as launcher


class _Server:
    """Only the process lifecycle `_serve_isolated` drives."""

    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        return None


class _Boot(_Server):
    """Advance host time and deliver a synthetic server transcript on each poll."""

    def __init__(
        self,
        phases: Sequence[tuple[float, str]],
        *,
        healthy_at: float,
        end: float,
        exit_at: float | None = None,
        readiness: Sequence[tuple[float, Mapping[str, object]]] = (),
        events: Sequence[tuple[float, Mapping[str, object]]] = (),
        settings: Mapping[str, str] | None = None,
        slots: Sequence[tuple[float, tuple[int, ...]]] = (),
    ) -> None:
        self._phases = deque(phases)
        self._events = deque(events)
        self._slots = deque(slots)
        self.container_env = dict(settings or {})
        self.launch_env: dict[str, str] = {}
        self.healthy_at = healthy_at
        self.end = end
        self.exit_at = exit_at
        self.now = 0.0
        self.probes: list[float] = []
        self.ready_probes: list[float] = []
        self.log: TextIO | None = None
        self._readiness = readiness
        self.delayed_poll: tuple[float, float] | None = None
        self.bulk_log = ""
        self.ready_delay = 0.0
        self.responder: str | None = None
        self.ready_pid: int | None = None
        self.listening_at: float | None = None
        self.stamps: dict[str, float] = {}

    @property
    def returncode(self) -> int | None:
        return self.poll()

    def poll(self) -> int | None:
        return 7 if self.exit_at is not None and self.now >= self.exit_at else None

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        if self.delayed_poll is not None and self.now >= self.delayed_poll[0]:
            seconds = self.delayed_poll[1] - self.now
            self.delayed_poll = None
        self.now += seconds
        assert self.now <= self.end, "the startup wait exceeded its observation window"
        assert self.log is not None
        while self._phases and self._phases[0][0] <= self.now:
            at, phase = self._phases.popleft()
            if phase.startswith("attempt "):
                self.launch_env["THERAPY_E2E_STARTUP_ATTEMPT"] = phase.removeprefix(
                    "attempt "
                )
                phase = "bootstrap"
            with (
                patch.dict(os.environ, self.launch_env, clear=True),
                redirect_stderr(self.log),
                patch(
                    "therapy.server.monotonic", return_value=self.stamps.get(phase, at)
                ),
            ):
                if phase == "warm budgets":
                    report_e2e_warm_budgets()
                elif phase.startswith("warm phase "):
                    report_e2e_warm_phase(phase.removeprefix("warm phase "))
                else:
                    report_e2e_boot_phase(phase)
        while self._slots and self._slots[0][0] <= self.now:
            _, pids = self._slots.popleft()
            Path(self.log.name).with_name("voice-workers.json").write_text(
                json.dumps(
                    {
                        "boot_id": "pool",
                        "workers": [
                            {"index": index, "pid": pid, "starttime": pid}
                            for index, pid in enumerate(pids, start=1)
                        ],
                    }
                ),
                encoding="utf-8",
            )
        while self._events and self._events[0][0] <= self.now:
            _, event = self._events.popleft()
            self.log.write(f"{json.dumps(dict(event))}\n")
        self.log.flush()

    def probe(
        self, url: str, path: str, timeout: float, *, body: bool
    ) -> isolated_server._ProbeReply:
        assert url == "http://127.0.0.1:8100"
        if path == "/ready":
            assert body
            assert 0 < timeout <= 5
            self.ready_probes.append(self.now)
            self.now += min(self.ready_delay, timeout)
            checks = next(
                checks for at, checks in reversed(self._readiness) if at <= self.now
            )
            return isolated_server._ProbeReply(
                200,
                json.dumps({"checks": dict(checks)}).encode(),
                self.witness(self.responder, pid=self.ready_pid),
            )
        assert path == "/health"
        assert not body
        assert 0 < timeout <= 3
        self.probes.append(self.now)
        if self.now < self.healthy_at:
            if self.listening_at is not None and self.now >= self.listening_at:
                return isolated_server._ProbeReply(503, b"", self.witness())
            raise ConnectionRefusedError("not listening")
        return isolated_server._ProbeReply(200, b"", self.witness())

    def witness(
        self, responder: str | None = None, *, pid: int | None = None
    ) -> str | None:
        with (
            patch.dict(os.environ, self.launch_env, clear=True),
            patch("therapy.server.monotonic", return_value=self.now),
            patch("therapy.server.os.getpid", return_value=123 if pid is None else pid),
        ):
            if responder is not None:
                os.environ["THERAPY_E2E_STARTUP_ATTEMPT"] = responder
            return e2e_http_witness()


def _host_hashes(root: Path) -> str:
    return "".join(
        f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n"
        for name in ("pyproject.toml", "uv.lock")
    )


class _Spawn:
    """Records the one `docker compose exec` a launch makes, and the env it runs in."""

    def __init__(self, boot: _Boot | None, check_exit: int | None) -> None:
        self.argv: list[str] = []
        self.env: Mapping[str, str] | None = None
        self._boot = boot
        self._check_exit = check_exit
        self.calls: list[str] = []

    def check(
        self,
        args: Sequence[str],
        *,
        cwd: Path | None = None,
        capture_output: bool,
        text: bool,
        check: bool,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if args[0] == sys.executable:
            return subprocess.CompletedProcess(
                args, 0, _host_hashes(Path(args[-1])), ""
            )
        assert cwd is not None
        self.calls.append("check")
        assert list(args[:-1]) == [
            "docker",
            "compose",
            "exec",
            "-T",
            "-e",
            "THERAPY_E2E_SERVER_ID=server-data-image-check",
            "therapy",
            "timeout",
            "--signal=KILL",
            "120",
            "sh",
            "-ec",
        ]
        assert "uv sync --locked --check --offline --no-python-downloads" in args[-1]
        assert "cat /usr/local/share/therapy-image-manifests.sha256" in args[-1]
        assert "sha256sum pyproject.toml uv.lock" in args[-1]
        if self._check_exit is None:
            assert timeout == 120, (
                "image check must have the inherited no-progress budget"
            )
            raise subprocess.TimeoutExpired(args, timeout)
        hashes = _host_hashes(cwd)
        return subprocess.CompletedProcess(
            args,
            self._check_exit,
            hashes * 2,
            "missing wheel" if self._check_exit else "",
        )

    def __call__(
        self,
        args: Sequence[str],
        *,
        cwd: object,
        stdout: TextIO,
        stderr: object,
        env: Mapping[str, str] | None = None,
    ) -> _Server:
        assert not self.argv, "a launch spawns exactly one server"
        self.calls.append("spawn")
        self.argv = list(args)
        self.env = env
        if self._boot is not None:
            self._boot.log = stdout
            stdout.write(self._boot.bulk_log)
            self._boot.launch_env = _effective_env(
                self._boot.container_env, args, env or {}
            )
            if "THERAPY_E2E_PROGRESS_PATH" in self._boot.launch_env:
                self._boot.launch_env["THERAPY_E2E_PROGRESS_PATH"] = str(
                    Path(stdout.name).with_name("startup.progress")
                )
            self._boot.launch_env["THERAPY_E2E_STARTUP_ATTEMPT"] = "1"
            self._boot.sleep(0)
            return self._boot
        return _Server()


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    boot: _Boot | None = None,
    check_exit: int | None = 0,
) -> _Spawn:
    spawn = _Spawn(boot, check_exit)
    monkeypatch.setattr(isolated_server, "_free_port", lambda: 8_100)

    def in_container(path: Path) -> str:
        return f"/container/{path.name}"

    def ready(base_url: str, process: _Server, **kwargs: object) -> None:
        return None

    def stop(marker: str, server_log: TextIO | None = None) -> bool:
        if marker.endswith("-image-check"):
            spawn.calls.append(f"cleanup {marker}")
        return True

    monkeypatch.setattr(isolated_server, "_in_container", in_container)
    monkeypatch.setattr(isolated_server, "_server_cpu_prefix", lambda: list[str]())
    monkeypatch.setattr(isolated_server.subprocess, "Popen", spawn)
    monkeypatch.setattr(isolated_server.subprocess, "run", spawn.check)
    if boot is None:
        monkeypatch.setattr(isolated_server, "_await_health", ready)
    else:
        monkeypatch.setattr(isolated_server, "time", boot)
        monkeypatch.setattr(isolated_server, "_probe_http", boot.probe)
        monkeypatch.setattr(isolated_server, "_docker_daemon_is_up", lambda: True)
    monkeypatch.setattr(isolated_server, "_stop_container_server", stop)
    for name in (
        "THERAPY_DUMP_HELD_TURNS",
        "THERAPY_E2E_RESOURCE_ARM",
        "THERAPY_E2E_SERVER_CPUS",
        "THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS",
    ):
        monkeypatch.delenv(name, raising=False)
    return spawn


def _effective_env(
    container: Mapping[str, str], argv: Sequence[str], host: Mapping[str, str]
) -> dict[str, str]:
    """What the exec'd process starts with, by `docker compose exec`'s rules.

    It starts from the container's env; `-e K=V` sets K, and a bare `-e K` takes
    K from the env compose runs in, unsetting it when that has none (both
    measured against compose v5.5). Compose also reads the project `.env`, the
    shipped profile's own source, which this does not model.
    """
    effective = dict(container)
    position = argv.index("-T") + 1
    while argv[position] == "-e":
        key, separator, value = argv[position + 1].partition("=")
        if separator:
            effective[key] = value
        elif key in host:
            effective[key] = host[key]
        else:
            effective.pop(key, None)
        position += 2
    assert argv[position] == "therapy"
    return effective


def _named_values(argv: Sequence[str]) -> dict[str, str]:
    """The values a launch sets itself, by name."""
    return dict(
        argv[index + 1].split("=", 1)
        for index, flag in enumerate(argv)
        if flag == "-e" and "=" in argv[index + 1]
    )


@pytest.mark.parametrize("test_mode", [False, True])
def test_an_isolated_server_inherits_no_gate_profile_value_it_does_not_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, test_mode: bool
) -> None:
    """RED at HEAD: `exec` inherited the container's gate profile, so production
    servers ran with `THERAPY_STALL_DUMP=0` (AC-15's dump carriers red) and
    `THERAPY_TEST_MODE=1`. Mutation: drop the bare `-e` unsets -> RED.
    """
    spawn = _install_fakes(monkeypatch)
    # A bare key is resolved from compose's own env, so the host's must not leak.
    monkeypatch.setenv("THERAPY_STALL_DUMP", "0")
    data_dir = tmp_path / "server-data"
    data_dir.mkdir()
    server: Iterator[str] = iter(
        isolated_server._serve_isolated(
            data_dir,
            test_mode=test_mode,
            log_path=tmp_path / "server.log",
            extra_env={"THERAPY_VOICE_WORKERS": "2"},
        )
    )
    next(server)
    assert isinstance(server, Generator)
    server.close()

    container = {"THERAPY_LLM": "ollama", **runner.GATE_RUNTIME_ENV}
    host = spawn.env if spawn.env is not None else os.environ
    effective = _effective_env(container, spawn.argv, host)
    named = _named_values(spawn.argv)
    profile = runner.GATE_RUNTIME_ENV.keys()

    assert {key: effective[key] for key in profile if key in effective} == {
        key: named[key] for key in profile if key in named
    }
    assert "THERAPY_STALL_DUMP" not in effective
    assert ("THERAPY_TEST_MODE" in effective) is test_mode
    assert effective["THERAPY_VOICE_WORKERS"] == "2"
    assert effective["THERAPY_LLM"] == "ollama", "the rest is still inherited"
    assert spawn.argv[-6:] == [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "therapy.server",
    ]
    assert spawn.calls == ["check", "spawn"]


def _server_data(tmp_path: Path) -> Path:
    data_dir = tmp_path / "server-data"
    data_dir.mkdir()
    return data_dir


def test_a_stale_image_is_reported_before_the_bare_server_is_spawned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn = _install_fakes(monkeypatch, check_exit=1)
    with (
        closing(isolated_server._serve_isolated(_server_data(tmp_path))) as server,
        pytest.raises(RuntimeError, match="stale.*missing wheel"),
    ):
        next(server)
    assert spawn.calls == ["check"]


def test_a_stalled_image_check_never_spawns_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn = _install_fakes(monkeypatch, check_exit=None)
    with (
        closing(isolated_server._serve_isolated(_server_data(tmp_path))) as server,
        pytest.raises(
            RuntimeError, match="no progress in phase image verification for 120 s"
        ),
    ):
        next(server)
    assert spawn.calls == ["check", "cleanup server-data-image-check"]


def test_supervised_launch_uses_the_shipped_command_without_a_bare_image_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn = _install_fakes(monkeypatch)
    with closing(
        isolated_server._serve_isolated(_server_data(tmp_path), supervised=True)
    ) as server:
        next(server)
    assert spawn.argv[-5:] == ["uv", "run", "--frozen", "python", "scripts/watchdog.py"]
    assert spawn.calls == ["spawn"]


def test_boot_progress_allows_health_after_the_old_exec_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot = _Boot(
        [
            (1, "bootstrap"),
            (100, "app imports"),
            (115, "lifespan"),
            (120.5, "HTTP listening"),
        ],
        healthy_at=121,
        end=121,
    )
    _install_fakes(monkeypatch, boot=boot)
    with closing(isolated_server._serve_isolated(_server_data(tmp_path))) as server:
        assert next(server) == "http://127.0.0.1:8100"
    assert boot.probes[0] == 0
    assert boot.probes[-2:] == [120.5, 121]


def test_replayed_phases_do_not_renew_the_startup_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot = _Boot(
        [
            (1, "bootstrap"),
            (10, "app imports"),
            (50, "app imports"),
            (129, "bootstrap"),
        ],
        healthy_at=131,
        end=130,
    )
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(isolated_server._serve_isolated(_server_data(tmp_path))) as server,
        pytest.raises(RuntimeError, match="no progress in phase app imports for 120 s"),
    ):
        next(server)
    assert boot.now == 130
    assert boot.probes
    assert max(boot.probes) < boot.now


def test_health_handoff_has_only_the_probe_budget_even_with_replayed_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot = _Boot(
        [
            (1, "bootstrap"),
            (1.5, "app imports"),
            (2, "lifespan"),
            (3, "HTTP listening"),
            (5, "HTTP listening"),
        ],
        healthy_at=7,
        end=7,
    )
    boot.listening_at = 3
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(isolated_server._serve_isolated(_server_data(tmp_path))) as server,
        pytest.raises(RuntimeError, match=r"HTTP handoff.*HTTP 503"),
    ):
        next(server)
    assert boot.now == 6.5


def test_an_early_exec_exit_reports_the_last_phase_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot = _Boot([(1, "bootstrap")], healthy_at=121, end=2, exit_at=2)
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(isolated_server._serve_isolated(_server_data(tmp_path))) as server,
        pytest.raises(RuntimeError, match=r"exited early \(code 7\).*phase bootstrap"),
    ):
        next(server)
    assert boot.now == 2
    assert boot.probes
    assert max(boot.probes) < boot.now


def _warm_boot(
    phases: Sequence[tuple[float, str]],
    ready: Sequence[tuple[float, Mapping[str, object]]],
    *,
    end: float,
    stt: float = 180,
    workers: float = 240,
    count: int = 1,
    events: Sequence[tuple[float, Mapping[str, object]]] = (),
    slots: Sequence[tuple[float, tuple[int, ...]]] = (),
) -> _Boot:
    return _Boot(
        [
            (1, "attempt 1"),
            (1, "bootstrap"),
            (2, "app imports"),
            (3, "lifespan"),
            (3, "warm budgets"),
            (4, "HTTP listening"),
            *phases,
        ],
        healthy_at=4,
        readiness=ready,
        end=end,
        events=events,
        slots=slots,
        settings={
            "THERAPY_INFERENCE_WARM_TIMEOUT_S": str(stt),
            "THERAPY_WORKER_WARM_TIMEOUT_S": str(workers),
            "THERAPY_VOICE_WORKERS": str(count),
        },
    )


def test_readiness_keeps_waiting_after_300_seconds_of_real_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    starting = {
        "models": "warming",
        "workers": "starting",
        "voice": "starting",
        "inference": "starting",
    }
    inference_ready = {**starting, "voice": "ready", "inference": "ready"}
    boot = _warm_boot(
        [
            (10, "warm phase reply I/O"),
            (120, "warm phase STT prewarm"),
            (215, "warm phase memory prewarm"),
            (230, "warm phase heap freeze"),
            (240, "warm phase local models settled"),
        ],
        [
            (0, starting),
            (9, {**starting, "voice": "ready"}),
            (215, inference_ready),
            (321, {**inference_ready, "models": "ready", "workers": "ready"}),
        ],
        end=321,
        events=[
            (
                310,
                {
                    "event.name": "inference.session.load",
                    "operation": "startup",
                    "outcome": "success",
                    "artifact": "smart-turn-v3.2-cpu.onnx",
                },
            ),
        ],
    )
    _install_fakes(monkeypatch, boot=boot)
    with closing(
        isolated_server._serve_isolated(
            _server_data(tmp_path), test_mode=False, wait_for_warm_models=True
        )
    ) as server:
        assert next(server) == "http://127.0.0.1:8100"
    assert boot.probes[0] == 0
    assert boot.probes[-1] == 4
    assert boot.ready_probes[-1] == 321


def test_readiness_expires_a_frozen_stt_phase_despite_child_heartbeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warming = {
        "models": "warming",
        "workers": "starting",
        "voice": "ready",
        "inference": "starting",
    }
    heartbeat: dict[str, object] = {
        "event.name": "inference.hello",
        "operation": "liveness",
        "outcome": "answered",
    }
    boot = _warm_boot(
        [
            (5, "warm phase reply I/O"),
            (8, "warm phase STT prewarm"),
            (15, "warm phase STT prewarm"),
        ],
        [(0, warming)],
        end=25.5,
        stt=12,
        events=[(t, heartbeat) for t in range(9, 25)],
    )
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(
            isolated_server._serve_isolated(
                _server_data(tmp_path), test_mode=False, wait_for_warm_models=True
            )
        ) as server,
        pytest.raises(RuntimeError, match="no progress in phase STT prewarm"),
    ):
        next(server)
    assert boot.now == 25.5


def test_worker_artifacts_from_any_attempt_cannot_renew_an_owned_slot_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warming = {
        "models": "warming",
        "workers": "starting",
        "voice": "ready",
        "inference": "ready",
    }
    work: dict[str, object] = {
        "event.name": "inference.session.load",
        "operation": "startup",
        "outcome": "success",
        "artifact": "silero_vad.onnx",
    }
    boot = _warm_boot(
        [(4.5, "warm phase worker pool pool"), (6, "warm phase local models settled")],
        [(0, warming)],
        workers=12,
        end=22,
        slots=[(4.5, (123,))],
        events=[
            (13, work),
            (
                20,
                {
                    **work,
                    "service.instance.id": "replacement",
                    "artifact": "new-path.onnx",
                },
            ),
        ],
    )
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(
            isolated_server._serve_isolated(
                _server_data(tmp_path), test_mode=False, wait_for_warm_models=True
            )
        ) as server,
        pytest.raises(
            RuntimeError,
            match=r"no progress in phase worker slot 1",
        ),
    ):
        next(server)
    assert boot.now == 22


def test_bind_time_is_not_charged_to_the_http_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot = _Boot(
        [
            (1, "bootstrap"),
            (2, "app imports"),
            (3, "lifespan"),
            (4, "listener bind"),
            (8, "HTTP listening"),
        ],
        healthy_at=8,
        end=8,
    )
    _install_fakes(monkeypatch, boot=boot)
    with closing(isolated_server._serve_isolated(_server_data(tmp_path))) as server:
        assert next(server) == "http://127.0.0.1:8100"
    assert boot.probes[-1] == 8


def test_a_malformed_workers_field_cannot_be_accepted_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot = _warm_boot(
        [],
        [
            (0, {"models": "ready", "workers": False}),
            (6, {"models": "ready", "workers": "ready"}),
        ],
        end=6,
    )
    _install_fakes(monkeypatch, boot=boot)
    with closing(
        isolated_server._serve_isolated(
            _server_data(tmp_path), test_mode=False, wait_for_warm_models=True
        )
    ) as server:
        next(server)
    assert boot.ready_probes[-1] == 6


def test_a_supervised_replacement_does_not_inherit_the_first_warm_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot = _warm_boot(
        [(5, "attempt 2")],
        [
            (0, {"models": "warming", "workers": "ready"}),
            (6, {"models": "ready", "workers": "ready"}),
        ],
        end=6,
    )
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(
            isolated_server._serve_isolated(
                _server_data(tmp_path),
                test_mode=False,
                supervised=True,
                wait_for_warm_models=True,
            )
        ) as server,
        pytest.raises(RuntimeError, match="server startup attempt 1 was replaced by 2"),
    ):
        next(server)


def test_worker_clock_does_not_charge_cleanup_before_first_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warming = {
        "models": "warming",
        "voice": "ready",
        "inference": "ready",
        "workers": "starting",
    }
    boot = _warm_boot(
        [(5, "warm phase local models settled"), (23, "warm phase worker pool pool")],
        [(0, warming), (32, {**warming, "models": "ready", "workers": "ready"})],
        workers=12,
        end=32,
        slots=[(23, (123,))],
    )
    _install_fakes(monkeypatch, boot=boot)
    with closing(
        isolated_server._serve_isolated(
            _server_data(tmp_path), test_mode=False, wait_for_warm_models=True
        )
    ) as server:
        next(server)
    assert boot.ready_probes[-1] == 32


def test_worker_slots_keep_separate_deadlines_after_staggered_spawns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warming = {
        "models": "warming",
        "voice": "ready",
        "inference": "ready",
        "workers": "starting",
    }
    boot = _warm_boot(
        [
            (5, "warm phase worker pool pool"),
            (10, "warm phase slot ready 1 123"),
            (15, "warm phase local models settled"),
        ],
        [(0, warming), (32, {**warming, "models": "ready", "workers": "ready"})],
        workers=12,
        count=2,
        end=32,
        slots=[(5, (123,)), (20, (123, 456))],
    )
    _install_fakes(monkeypatch, boot=boot)
    with closing(
        isolated_server._serve_isolated(
            _server_data(tmp_path),
            test_mode=False,
            wait_for_warm_models=True,
        )
    ) as server:
        next(server)
    assert boot.ready_probes[-1] == 32


def test_reply_request_cannot_spend_its_socket_budget_on_prompt_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warming = {
        "models": "warming",
        "voice": "ready",
        "inference": "ready",
        "workers": "ready",
    }
    boot = _warm_boot(
        [
            (5, "warm phase reply setup"),
            (15, "warm phase reply I/O"),
            (193, "warm phase STT prewarm"),
        ],
        [(0, warming), (194, {**warming, "models": "ready"})],
        end=194,
    )
    _install_fakes(monkeypatch, boot=boot)
    with closing(
        isolated_server._serve_isolated(
            _server_data(tmp_path), test_mode=False, wait_for_warm_models=True
        )
    ) as server:
        next(server)
    assert boot.ready_probes[-1] == 194


@pytest.mark.parametrize("side", ["baked", "mounted"])
def test_uv_success_cannot_hide_a_stale_baked_or_mounted_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
) -> None:
    spawn = _install_fakes(monkeypatch)

    def stale(
        args: list[str], *, cwd: Path | None = None, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if args[0] == sys.executable:
            return subprocess.CompletedProcess(
                args, 0, _host_hashes(Path(args[-1])), ""
            )
        assert cwd is not None
        correct = _host_hashes(cwd)
        different = correct.replace(correct[:4], "zzzz", 1)
        pair = different + correct if side == "baked" else correct + different
        return subprocess.CompletedProcess(args, 0, pair, "")

    monkeypatch.setattr(isolated_server.subprocess, "run", stale)
    with (
        closing(isolated_server._serve_isolated(_server_data(tmp_path))) as server,
        pytest.raises(RuntimeError, match="stale"),
    ):
        next(server)
    assert spawn.calls == []


def test_marked_launches_still_delegate_to_uvicorn_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def ignore(*args: object, **kwargs: object) -> None:
        return None

    def disable(*args: object, **kwargs: object) -> bool:
        return False

    calls: list[tuple[str, dict[str, object]]] = []

    def run(app: str, **kwargs: object) -> None:
        calls.append((app, kwargs))

    def bypass(server: uvicorn.Server) -> None:
        server.started = True

    monkeypatch.setenv("THERAPY_E2E_SERVER_ID", "launch-witness")
    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    monkeypatch.setattr(app_logging, "configure_stdout_json_logging", ignore)
    monkeypatch.setattr(app_logging, "emit_event", ignore)
    monkeypatch.setattr(telemetry, "initialize", disable)
    monkeypatch.setattr(telemetry, "shutdown", ignore)
    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setattr(uvicorn.Server, "run", bypass)
    assert launcher.main() == 0
    assert calls == [
        (
            "therapy.server.app:app",
            {
                "host": os.environ.get("THERAPY_HOST", "0.0.0.0"),
                "port": int(os.environ.get("THERAPY_PORT", "8000")),
                "proxy_headers": False,
                "access_log": False,
                "ws_max_size": 64 * 1024,
                "log_config": None,
            },
        )
    ]


def test_startup_witness_is_an_http_header_not_part_of_the_readiness_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as server_app

    assert not inspect.signature(server_app.ready).parameters
    report: dict[str, object] = {"checks": {"models": "ready", "workers": "ready"}}

    def ready() -> dict[str, object]:
        return report

    monkeypatch.setattr(server_app, "ready", ready)
    monkeypatch.setenv("THERAPY_E2E_SERVER_ID", "fixture")
    monkeypatch.setenv("THERAPY_E2E_STARTUP_ATTEMPT", "attempt")

    async def sample() -> tuple[httpx.Response, httpx.Response, httpx.Response]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server_app.app), base_url="http://fixture"
        ) as client:
            health = await client.get("/health")
            readiness = await client.get("/ready")
            monkeypatch.delenv("THERAPY_E2E_SERVER_ID")
            return health, readiness, await client.get("/ready")

    health, readiness, unmarked = asyncio.run(sample())
    assert health.headers[E2E_WITNESS_HEADER].startswith("fixture attempt ")
    assert readiness.headers[E2E_WITNESS_HEADER].startswith("fixture attempt ")
    assert readiness.json() == report
    assert unmarked.json() == report
    assert E2E_WITNESS_HEADER not in unmarked.headers


def test_readiness_heartbeats_do_not_buy_inference_another_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heartbeat: dict[str, object] = {
        "event.name": "inference.hello",
        "operation": "liveness",
        "outcome": "answered",
    }
    boot = _warm_boot(
        [(5, "warm phase local models settled")],
        [(0, {"models": "warming", "workers": "starting", "inference": "starting"})],
        end=309.5,
        events=[(t, heartbeat) for t in range(10, 310, 10)],
    )
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(
            isolated_server._serve_isolated(
                _server_data(tmp_path),
                test_mode=False,
                wait_for_warm_models=True,
            )
        ) as server,
        pytest.raises(RuntimeError, match="no progress in phase inference warm-up"),
    ):
        next(server)
    assert boot.now == 309.5


def test_main_model_load_is_not_progress_for_a_stuck_inference_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boot = _warm_boot(
        [(5, "warm phase local models settled")],
        [(0, {"models": "warming", "workers": "starting", "inference": "starting"})],
        end=309.5,
        events=[
            (
                100,
                {
                    "event.name": "inference.session.load",
                    "operation": "startup",
                    "outcome": "success",
                    "artifact": "main-memory.onnx",
                    "service.instance.id": app_logging.SERVICE_INSTANCE_ID,
                },
            )
        ],
    )
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(
            isolated_server._serve_isolated(
                _server_data(tmp_path),
                test_mode=False,
                wait_for_warm_models=True,
            )
        ) as server,
        pytest.raises(RuntimeError, match="no progress in phase inference warm-up"),
    ):
        next(server)
    assert boot.now == 309.5


def test_distinct_inference_progress_cannot_move_the_total_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Five unowned local phases plus reply and STT, each with one observation window.
    cap = 4 + 5 * (300 + 5.5) + 2 * (180 + 5.5)
    boot = _warm_boot(
        [
            (5, "warm phase local models settled"),
            *[
                (t, f"warm phase inference model 123 model-{t}")
                for t in range(100, int(cap), 200)
            ],
        ],
        [(0, {"models": "warming", "workers": "starting", "inference": "starting"})],
        end=cap,
    )
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(
            isolated_server._serve_isolated(
                _server_data(tmp_path),
                test_mode=False,
                wait_for_warm_models=True,
            )
        ) as server,
        pytest.raises(RuntimeError, match="total warm-up budget exhausted"),
    ):
        next(server)
    assert boot.now == cap


def test_test_mode_accepts_workers_after_the_old_120_second_cutoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warming = {"models": "disabled", "workers": "starting", "voice": "ready"}
    boot = _warm_boot(
        [(5, "warm phase worker pool pool")],
        [(0, warming), (154, {**warming, "workers": "ready"})],
        end=154,
        slots=[(5, (123,))],
    )
    _install_fakes(monkeypatch, boot=boot)
    with closing(
        isolated_server._serve_isolated(
            _server_data(tmp_path),
            wait_for_voice_gateway=True,
        )
    ) as server:
        next(server)
    assert boot.ready_probes[-1] == 154


def test_startup_log_consumes_bounded_batches_and_keeps_a_split_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(isolated_server, "_LOG_BLOCK", 16)
    source = io.BytesIO(b"not a milestone\nsplit-line\n" + b"x" * 40 + b"\nnext\n")
    log = isolated_server._StartupLog(source)
    assert list(log.read()) == ["not a milestone"]
    assert source.tell() == 16
    assert list(log.read()) == ["split-line"]
    assert list(log.read()) == []
    assert list(log.read()) == []
    assert list(log.read()) == ["next"]


class _Trickle:
    def __init__(self, chunks: Sequence[bytes]) -> None:
        self.chunks = deque(chunks)
        self.now = 0.0
        self.timeout = 0.0

    def __enter__(self) -> _Trickle:
        return self

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def connect(*args: object) -> _Trickle:
            return self

        monkeypatch.setattr(isolated_server, "time", self)
        monkeypatch.setattr(isolated_server.socket, "socket", connect)

    def __exit__(self, *_errors: object) -> None:
        return None

    def monotonic(self) -> float:
        return self.now

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout

    def connect(self, address: tuple[str, int]) -> None:
        assert address == ("127.0.0.1", 8100)

    def sendall(self, data: bytes) -> None:
        assert data.startswith(b"GET /")

    def makefile(self, mode: str) -> io.BytesIO:
        return io.BytesIO()

    def recv_into(self, buffer: memoryview, size: int) -> int:
        delay = 0.75
        self.now += min(delay, self.timeout)
        if delay >= self.timeout:
            raise TimeoutError("trickle exceeded the remaining deadline")
        chunk = self.chunks.popleft()
        if len(chunk) > size:
            self.chunks.appendleft(chunk[size:])
            chunk = chunk[:size]
        buffer[: len(chunk)] = chunk
        return len(chunk)


@pytest.mark.parametrize(
    ("path", "chunks"),
    [
        (
            "/health",
            [b"HTTP/1.1 200 OK\r\n", b"A: b\r\n", b"B: c\r\n", b"D: e\r\n", b"\r\n"],
        ),
        (
            "/ready",
            [
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n",
                b"1\r\n{\r\n",
                b"1\r\n}\r\n",
                b"0\r\n",
                b"\r\n",
            ],
        ),
    ],
)
def test_http_probe_deadline_covers_slow_headers_and_chunked_body(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    chunks: list[bytes],
) -> None:
    wire = _Trickle(chunks)
    wire.install(monkeypatch)
    with pytest.raises(TimeoutError):
        isolated_server._probe_http(
            "http://127.0.0.1:8100", path, 3, body=path == "/ready"
        )
    assert wire.now == 3


def test_http_probe_rejects_an_overlarge_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = _Trickle([b"HTTP/1.1 200 OK\r\nContent-Length: 200\r\n\r\n", b"x" * 200])
    wire.install(monkeypatch)
    monkeypatch.setattr(isolated_server, "_PROBE_WIRE_BYTES", 128)
    with pytest.raises(ValueError, match="wire size limit"):
        isolated_server._probe_http("http://127.0.0.1:8100", "/ready", 3, body=True)


def test_the_runner_and_the_launcher_read_one_gate_profile() -> None:
    from tests.scripts import e2e_gate_profile

    assert runner.GATE_RUNTIME_ENV is e2e_gate_profile.GATE_RUNTIME_ENV
    assert isolated_server.GATE_RUNTIME_ENV is e2e_gate_profile.GATE_RUNTIME_ENV


def test_bulk_logging_cannot_delay_the_first_healthy_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boot = _Boot([(0, "attempt 1"), (0, "bootstrap")], healthy_at=0, end=120)
    boot.bulk_log = "unrelated output\n" * 150_000
    _install_fakes(monkeypatch, boot=boot)
    with closing(isolated_server._serve_isolated(_server_data(tmp_path))) as server:
        next(server)
    assert boot.probes[0] == 0


def test_slot_readiness_observed_after_its_deadline_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waiting = {"models": "warming", "workers": "starting", "inference": "ready"}
    boot = _warm_boot(
        [(5, "warm phase worker pool pool"), (30, "warm phase slot ready 1 123")],
        [(0, waiting), (30, {"models": "ready", "workers": "ready"})],
        workers=1,
        end=30,
        slots=[(5, (123,))],
    )
    boot.delayed_poll = (5, 30)
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(
            isolated_server._serve_isolated(
                _server_data(tmp_path),
                test_mode=False,
                wait_for_warm_models=True,
            )
        ) as server,
        pytest.raises(RuntimeError, match="worker slot 1"),
    ):
        next(server)


def test_slot_that_finished_on_time_can_be_observed_after_a_host_stall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waiting = {"models": "warming", "workers": "starting", "inference": "ready"}
    phase = "warm phase slot ready 1 123"
    boot = _warm_boot(
        [(5, "warm phase worker pool pool"), (30, phase)],
        [(0, waiting), (30, {"models": "ready", "workers": "ready"})],
        workers=1,
        end=30,
        slots=[(5, (123,))],
    )
    boot.stamps[phase] = 7
    boot.delayed_poll = (5, 30)
    _install_fakes(monkeypatch, boot=boot)
    with closing(
        isolated_server._serve_isolated(
            _server_data(tmp_path),
            test_mode=False,
            wait_for_warm_models=True,
            extra_env={"THERAPY_VOICE_WORKERS": "1"},
        )
    ) as server:
        next(server)
    assert boot.ready_probes[-1] == 30


@pytest.mark.parametrize(
    ("attempt", "pid", "message"),
    [
        ("2", None, "startup attempt 1 was replaced by 2"),
        (None, 456, "startup process 123 was replaced by 456"),
    ],
)
def test_ready_reply_from_a_replacement_cannot_beat_its_delayed_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attempt: str | None,
    pid: int | None,
    message: str,
) -> None:
    boot = _warm_boot(
        [],
        [(0, {"models": "ready", "workers": "ready"})],
        end=4,
    )
    boot.responder = attempt
    boot.ready_pid = pid
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(
            isolated_server._serve_isolated(
                _server_data(tmp_path),
                test_mode=False,
                supervised=True,
                wait_for_warm_models=True,
            )
        ) as server,
        pytest.raises(RuntimeError, match=message),
    ):
        next(server)


def test_backlogged_inference_record_cannot_renew_the_progress_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = (
        4,
        {
            "event.name": "inference.session.load",
            "operation": "startup",
            "outcome": "success",
            "artifact": "already-loaded.onnx",
            "service.instance.id": "first-inference",
        },
    )
    noise = [(4, {"noise": "x" * 4096}) for _ in range(110)]
    boot = _warm_boot(
        [
            (3.5, "warm phase local models settled"),
            (270, "warm phase inference model 123 already-loaded"),
        ],
        [(0, {"models": "warming", "workers": "starting", "inference": "starting"})],
        end=309.5,
        events=[*noise, old],
    )
    boot.stamps["warm phase inference model 123 already-loaded"] = 4
    boot.ready_delay = 4.5
    _install_fakes(monkeypatch, boot=boot)
    with (
        closing(
            isolated_server._serve_isolated(
                _server_data(tmp_path),
                test_mode=False,
                wait_for_warm_models=True,
            )
        ) as server,
        pytest.raises(RuntimeError, match="no progress in phase inference warm-up"),
    ):
        next(server)
    assert boot.now == 309.5


def test_host_manifest_read_has_a_process_deadline_before_remote_exec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn = _install_fakes(monkeypatch)

    def stall(
        args: Sequence[str], *, timeout: float, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert args[0] == sys.executable, (
            "remote verifier reached before bounded host hashing"
        )
        assert timeout == 120
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(isolated_server.subprocess, "run", stall)
    with (
        closing(isolated_server._serve_isolated(_server_data(tmp_path))) as server,
        pytest.raises(RuntimeError, match="host manifest"),
    ):
        next(server)
    assert spawn.calls == []


def test_host_manifest_rejects_fifo_without_a_writer(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pyproject.toml")
    (tmp_path / "uv.lock").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not a regular manifest: pyproject.toml"):
        isolated_server._manifest_hashes(tmp_path)
