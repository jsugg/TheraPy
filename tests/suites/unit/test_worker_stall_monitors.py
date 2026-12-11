"""The supervisor watches one loop per configured conversation worker, and no more."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

import scripts.watchdog as watchdog_module
from therapy.observability.loop_heartbeat import (
    INFERENCE_LOOP,
    SERVER_LOOP,
    worker_loop_role,
)
from therapy.observability.stall_dump import StallDumpMonitors, StallDumpSettings
from therapy.voice.workers.settings import VOICE_WORKERS_ENV


@pytest.mark.parametrize("configured", [1, 3])
def test_each_configured_worker_gets_a_monitor_on_the_shared_limits(
    configured: int, tmp_path: Path
) -> None:
    monitors = StallDumpMonitors.for_each_loop(
        StallDumpSettings(heartbeat_dir=tmp_path),
        emit=lambda _event: None,
        first_beat_s=5.0,
        worker_count=configured,
    ).monitors

    server, *others = monitors
    print(f"[monitors] roles={[monitor.role for monitor in monitors]}")
    assert [monitor.role for monitor in monitors] == [
        SERVER_LOOP,
        INFERENCE_LOOP,
        *(f"worker-{index}" for index in range(1, configured + 1)),
    ]
    for other in others:
        assert other._pausing is server._pausing  # pyright: ignore[reportPrivateUsage]
        assert other._native_budget is server._native_budget  # pyright: ignore[reportPrivateUsage]
        assert other.heartbeat_path.name == f"{server.heartbeat_path.name}-{other.role}"


def _record_watchdogs(
    monkeypatch: pytest.MonkeyPatch,
) -> list[StallDumpMonitors | None]:
    """Stand in for the watchdog `main` builds, so nothing is started for real."""
    built: list[StallDumpMonitors | None] = []

    class _Recorded:
        def __init__(self, **kwargs: object) -> None:
            built.append(cast("StallDumpMonitors | None", kwargs["stall_dumps"]))

        def run_forever(self) -> int:
            return 0

    monkeypatch.setattr(watchdog_module, "Watchdog", _Recorded)
    return built


def test_the_watchdog_watches_the_workers_the_server_is_configured_to_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A one-worker server must never be reported as missing `worker-2`'s beat."""
    built = _record_watchdogs(monkeypatch)
    monkeypatch.delenv("THERAPY_STALL_DUMP", raising=False)
    monkeypatch.setenv("THERAPY_LOOP_HEARTBEAT_DIR", str(tmp_path))
    roles: dict[str, list[str]] = {}
    for configured in ("1", "3"):
        monkeypatch.setenv(VOICE_WORKERS_ENV, configured)
        assert watchdog_module.main() == 0
        monitors = built[-1]
        assert monitors is not None
        roles[configured] = [monitor.role for monitor in monitors.monitors]

    print(f"[watchdog] roles={roles}")
    assert roles == {
        "1": [SERVER_LOOP, INFERENCE_LOOP, worker_loop_role(1)],
        "3": [SERVER_LOOP, INFERENCE_LOOP, *map(worker_loop_role, (1, 2, 3))],
    }


def test_a_worker_count_the_watchdog_cannot_honour_degrades_it_to_the_server_and_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server degrades on the same setting; PID 1 refusing would start nothing."""
    built = _record_watchdogs(monkeypatch)
    logged: list[tuple[str, object, object]] = []

    def log(event_name: str, **fields: object) -> None:
        logged.append((event_name, fields.get("severity"), fields.get("error_type")))

    monkeypatch.setattr(watchdog_module, "_log", log)
    monkeypatch.delenv("THERAPY_STALL_DUMP", raising=False)
    monkeypatch.setenv(VOICE_WORKERS_ENV, "0")

    started = watchdog_module.main()
    roles = [
        [monitor.role for monitor in monitors.monitors]
        for monitors in built
        if monitors
    ]

    print(f"[watchdog] started={started} roles={roles} logged={logged}")
    assert started == 0
    assert roles == [[SERVER_LOOP, INFERENCE_LOOP]]
    assert logged == [("watchdog.configuration.invalid", "ERROR", "ValueError")]


@pytest.mark.parametrize("index", [0, 65, True])
def test_a_worker_role_exists_only_for_a_slot_in_range(index: int) -> None:
    with pytest.raises(ValueError, match="worker index"):
        worker_loop_role(index)
