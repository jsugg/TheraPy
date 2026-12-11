"""Regressions from the enabled-mode review."""

from pathlib import Path
from typing import cast

import pytest

from tests.utils.fake_ser import FakeAnalyser
from therapy.perception.ser_adapter import EmotionReadings


@pytest.mark.parametrize("late", [False, True])
def test_model_error_stores_no_record_on_either_result_path(late: bool) -> None:
    stored: list[dict[str, object]] = []
    analyser = FakeAnalyser(["slow:model_error" if late else "model_error"])
    readings = EmotionReadings(analyser, lambda anchor, record: stored.append(record))
    try:
        readings.start("c", bytes(32000))
        assert analyser.entered.wait(5)
        if late:
            assert readings.at_boundary("c", 1).status == "not_ready"
            analyser.release()
        else:
            assert readings.wait_idle(5)
            assert readings.at_boundary("c", 1).status == "model_error"
        assert readings.wait_idle(5)
        assert readings.counts()["analysed.model_error"] == 1
        assert stored == []
    finally:
        readings.close()


def test_write_backlog_is_bounded_while_store_is_held() -> None:
    import threading

    gate = threading.Event()
    entered = threading.Event()

    def store(_anchor: object, _record: dict[str, object]) -> int:
        entered.set()
        gate.wait(5)
        return 1

    readings = EmotionReadings(FakeAnalyser(), store, max_waiting=2)
    try:
        for n in range(20):
            readings.start(str(n), bytes(32000))
            # Bind only after analysis, so the single writer is the held component.
            import time

            end = time.monotonic() + 2
            while (
                readings.counts().get("analysed.ok", 0) <= n and time.monotonic() < end
            ):
                time.sleep(0.001)
            readings.at_boundary(str(n), n)
        assert entered.wait(2)
        assert readings.counts().get("dropped.store_busy", 0) >= 17
    finally:
        gate.set()
        readings.close()


def test_fence_refused_insert_is_not_counted_as_stored() -> None:
    readings = EmotionReadings(FakeAnalyser(), lambda anchor, record: None)
    try:
        readings.start("c", bytes(32000))
        assert readings.wait_idle(5)
        readings.at_boundary("c", 1)
        assert readings.wait_idle(5)
        assert readings.counts().get("stored", 0) == 0
    finally:
        readings.close()


def test_a_cyclic_cache_path_is_unavailable(tmp_path: Path) -> None:
    import sys

    from therapy.perception.ser_adapter import (
        SubprocessAnalyser,
        analyser_from_environment,
    )

    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    analyser = analyser_from_environment(
        {"THERAPY_SER_PYTHON": sys.executable, "THERAPY_SER_CACHE_DIR": str(loop)}
    )
    assert not isinstance(analyser, SubprocessAnalyser)


def test_backoff_survives_thousands_of_failures() -> None:
    import sys

    from therapy.perception.ser_adapter import SubprocessAnalyser

    analyser = SubprocessAnalyser(sys.executable)
    analyser._failures = 2000  # pyright: ignore[reportPrivateUsage]
    assert analyser._wait_before_start() == 900  # pyright: ignore[reportPrivateUsage]
    analyser.close()


def test_first_analysis_returns_starting_without_waiting_for_load(tmp_path: Path) -> None:
    import time

    from tests.suites.unit.test_ser_adapter import (
        _child,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.perception.ser_adapter import AnalyserStarting

    analyser = _child(tmp_path, [], load="sleep:2")
    try:
        began = time.monotonic()
        with pytest.raises(AnalyserStarting):
            analyser.analyze(bytes(32000), 16000)
        assert time.monotonic() - began < 0.2
    finally:
        analyser.close()


def test_close_interrupts_an_active_exchange(tmp_path: Path) -> None:
    import threading
    import time

    from tests.suites.unit.test_ser_adapter import (
        _child,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.perception.ser_adapter import AnalyserUnavailable

    analyser = _child(tmp_path, ["sleep:10"], timeout_floor_s=15)
    analyser.warm_up()

    def call():
        try:
            analyser.analyze(bytes(32000), 16000)
        except AnalyserUnavailable:
            pass

    thread = threading.Thread(target=call)
    try:
        thread.start()
        end = time.monotonic() + 3
        while not (tmp_path / "seen.jsonl").exists() and time.monotonic() < end:
            time.sleep(0.005)
        assert (tmp_path / "seen.jsonl").exists()
        began = time.monotonic()
        analyser.close()
        assert time.monotonic() - began < 0.5
        thread.join(1)
        assert not thread.is_alive()
    finally:
        analyser.close()
        thread.join(20)


def test_a_failed_kill_keeps_the_old_child_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import subprocess
    import sys

    from therapy.perception.ser_adapter import SubprocessAnalyser

    class HeldChild:
        pid = 999999999
        stdin = stdout = None

        def wait(self, timeout: float = 0.0) -> int:
            raise subprocess.TimeoutExpired("synthetic", timeout)

        def poll(self) -> int | None:
            return None

    analyser = SubprocessAnalyser(sys.executable)
    child = cast(subprocess.Popen[bytes], HeldChild())
    analyser._child = child  # pyright: ignore[reportPrivateUsage]
    def ignore_kill(_pid: int, _signal: int) -> None:
        pass

    monkeypatch.setattr(os, "killpg", ignore_kill)
    analyser._kill()  # pyright: ignore[reportPrivateUsage]
    assert analyser._child is child  # pyright: ignore[reportPrivateUsage]
    assert analyser._start_child() is None  # pyright: ignore[reportPrivateUsage]
    assert analyser._child is child  # pyright: ignore[reportPrivateUsage]
    analyser._child = None  # pyright: ignore[reportPrivateUsage]
    analyser.close()


@pytest.mark.parametrize("held", [False, True])
def test_worker_shutdown_closes_the_process_coordinators(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, held: bool,
) -> None:
    import asyncio
    import threading
    import time

    from therapy.integrations.pipecat import pipeline
    from therapy.voice.workers.service import WorkerService

    monkeypatch.setenv("THERAPY_SER_ENABLED", "1")
    closed: list[bool] = []
    release = threading.Event()

    class Coordinator:
        def close(self) -> None:
            closed.append(True)
            if held:
                release.wait(5)

    class Server:
        def close(self) -> None:
            pass

        async def wait_closed(self) -> None:
            pass

    async def server(*_args: object, **_kwargs: object) -> Server:
        return Server()

    async def nothing(*_args: object, **_kwargs: object) -> None:
        pass

    monkeypatch.setattr(asyncio, "start_unix_server", server)
    monkeypatch.setattr(WorkerService, "_warm_process", nothing)
    monkeypatch.setattr(WorkerService, "_watch_this_loop", nothing)
    monkeypatch.setattr(WorkerService, "_refill_certificates", nothing)
    monkeypatch.setattr(pipeline, "_emotion_readings", {"synthetic": Coordinator()})

    async def scenario() -> None:
        service = WorkerService(tmp_path / "synthetic.sock", index=1, worker_count=1)
        service._main_lost.set()  # pyright: ignore[reportPrivateUsage]
        await service.run()

    began = time.monotonic()
    try:
        asyncio.run(scenario())
        elapsed = time.monotonic() - began
    finally:
        release.set()
    assert elapsed < 2.5
    assert closed == [True]
    assert pipeline._emotion_readings == {}  # pyright: ignore[reportPrivateUsage]


def test_startup_burst_keeps_starting_outcome_when_waiting_queue_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.suites.unit.test_ser_adapter import Stalled

    analyser = Stalled()
    monkeypatch.setattr(analyser, "ready", False, raising=False)
    readings = EmotionReadings(analyser, lambda _anchor, _record: 1, max_waiting=1)
    try:
        readings.start("first", bytes(32000))
        assert analyser.started.wait(5)
        readings.start("second", bytes(32000))
        readings.start("third", bytes(32000))
        assert readings.at_boundary("second", 2).status == "starting"
        assert readings.at_boundary("third", 3).status == "starting"
    finally:
        readings.close()


def test_an_error_envelope_does_not_reset_recovery_backoff(tmp_path: Path) -> None:
    from tests.suites.unit.test_ser_adapter import (
        _child,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.perception.ser_adapter import AnalyserUnavailable

    analyser = _child(tmp_path, ["usage", "ok"])
    try:
        analyser.warm_up()
        analyser._failures = 3  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(AnalyserUnavailable):
            analyser.analyze(bytes(32000), 16000)
        assert analyser._failures == 3  # pyright: ignore[reportPrivateUsage]
        analyser.analyze(bytes(32000), 16000)
        assert analyser._failures == 0  # pyright: ignore[reportPrivateUsage]
    finally:
        analyser.close()
