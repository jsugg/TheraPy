"""Inference must not be able to take every thread the process has.

`run_in_thread` takes a `WorkloadClass` and has always recorded it as a metric
dimension — queue wait, active count, completions, all broken down by class. It
reads like a partitioning mechanism and is not one: every class ends at the same
`asyncio.to_thread` call, which uses the loop's single default executor. Measured
in the container: 16 CPUs, one shared `ThreadPoolExecutor` with `max_workers=20`,
and two concurrent calls tagged REALTIME and BATCH observing the same executor
object. Nothing anywhere calls `set_default_executor`.

So a burst of REALTIME decodes can occupy every worker in the process, and the
next piece of work to ask for a thread waits behind all of them however
unrelated and however urgent it is. That is the shape of the 2026-07-28 field
session: signaling, connection setup and housekeeping queued behind speech
recognition, with somebody watching a "connecting…" ring the whole time.

These tests are about the mechanism, not about any one caller: they saturate one
class and then ask whether a different class can still get a thread.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import run_in_thread

#: Comfortably more than the default executor's 20 workers on this container, so
#: a shared pool is definitely exhausted rather than merely busy. The number only
#: has to exceed whatever one pool holds; it is not a tuning claim.
SATURATING_TASKS = 24

#: How long a piece of unrelated work may wait for a thread while the realtime
#: class is saturated. Generous — the point is the difference between "waits its
#: turn behind two dozen decodes" and "runs", not a performance figure.
UNRELATED_WORK_DEADLINE_S = 5.0


async def _saturate_then_run_something_else(
    saturated: WorkloadClass, other: WorkloadClass
) -> str:
    """Fill `saturated` with blocked work, then try to run one task on `other`."""
    release = threading.Event()
    occupied = threading.Semaphore(0)

    def hold_a_thread() -> None:
        occupied.release()
        # Blocks until the test lets go. A real decode holds its thread the same
        # way, and is equally beyond the reach of cancellation while it does.
        release.wait(timeout=30)

    def unrelated_work() -> str:
        return "ran"

    holders = [
        asyncio.create_task(run_in_thread(saturated, hold_a_thread))
        for _ in range(SATURATING_TASKS)
    ]
    try:
        # Wait until the pool is genuinely full rather than assuming scheduling:
        # every thread the class is allowed has reported in and is now blocked.
        await asyncio.to_thread(
            lambda: all(
                occupied.acquire(timeout=10) for _ in range(min(SATURATING_TASKS, 20))
            )
        )
        return await asyncio.wait_for(
            run_in_thread(other, unrelated_work), UNRELATED_WORK_DEADLINE_S
        )
    finally:
        release.set()
        await asyncio.gather(*holders, return_exceptions=True)


def test_saturating_the_realtime_class_does_not_starve_everything_else() -> None:
    """The defect: two dozen decodes in flight and nothing else can get a thread.

    Whether the maintenance task here is important is beside the point — the
    connection setup, session finalization and telemetry export paths all reach
    for a thread the same way, and on a shared pool they all wait behind speech.
    """
    result = asyncio.run(
        _saturate_then_run_something_else(
            WorkloadClass.REALTIME, WorkloadClass.MAINTENANCE
        )
    )

    assert result == "ran", (
        "a piece of unrelated work could not get a thread while the realtime "
        "class was saturated, which is how connecting to a conversation ends up "
        "queued behind recognising speech"
    )


def test_the_realtime_class_cannot_grow_without_bound() -> None:
    """A bound is what makes the guarantee above hold under any load.

    Without a ceiling on the class, "saturated" is just "as many threads as the
    machine will give it", and the next class along is starved at some larger
    number instead of this one. The ceiling also keeps CPU-bound decode threads
    from oversubscribing the cores the event loop itself needs — aiortc runs ICE
    and the SCTP association as coroutines on that loop.
    """
    from therapy.observability.telemetry import executor_for

    realtime = executor_for(WorkloadClass.REALTIME)
    maintenance = executor_for(WorkloadClass.MAINTENANCE)

    assert realtime is not maintenance, (
        "realtime and maintenance work share one executor, so saturating either "
        "one starves the other"
    )
    limit = getattr(realtime, "_max_workers", None)
    assert isinstance(limit, int), (
        f"the realtime class has no declared ceiling (max_workers={limit!r}), so a "
        f"burst of decodes can take every thread in the process"
    )
    assert 0 < limit < SATURATING_TASKS, (
        f"the realtime class allows {limit} threads, which a burst of decodes can "
        f"still saturate to the exclusion of everything else"
    )


def test_loading_a_model_for_a_new_connection_runs_on_a_partitioned_pool() -> None:
    """Model construction uses its serialized low-priority worker."""
    from therapy.observability.telemetry import run_model_load_in_thread

    async def scenario() -> str:
        return await run_model_load_in_thread(lambda: threading.current_thread().name)

    thread_name = asyncio.run(scenario())

    assert thread_name.startswith("therapy-model-load"), (
        f"model loading for a new connection ran on {thread_name!r} — a thread "
        f"outside the workload partition, so it is neither bounded nor visible "
        f"to the executor metrics"
    )


@pytest.mark.parametrize(
    "workload_class",
    [
        WorkloadClass.REALTIME,
        WorkloadClass.BACKGROUND,
        WorkloadClass.BATCH,
        WorkloadClass.MAINTENANCE,
        WorkloadClass.UNKNOWN,
    ],
)
def test_every_declared_class_has_somewhere_of_its_own_to_run(
    workload_class: WorkloadClass,
) -> None:
    """A class that is only a metric label is a partition that does not exist.

    This is the assertion that would have caught the original defect: the enum
    was complete, the dimensions were recorded, the dashboards were plausible,
    and all five values resolved to the same twenty threads.
    """
    from therapy.observability.telemetry import executor_for

    executor = executor_for(workload_class)

    assert executor is not None, f"{workload_class.value} has no executor of its own"
    assert getattr(executor, "_max_workers", None), (
        f"{workload_class.value} resolves to an executor with no declared ceiling"
    )


def test_usable_cpus_disabled_returns_raw_cpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the env gate the pools keep sizing off the VM's CPU count."""
    from therapy.observability import telemetry

    monkeypatch.setattr(telemetry, "_ENABLE_CGROUP_SIZING", False)
    monkeypatch.setattr(telemetry.os, "cpu_count", lambda: 16)
    assert telemetry._usable_cpus() == 16  # pyright: ignore[reportPrivateUsage]


def test_usable_cpus_honors_cgroup_v2_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    """A container quota smaller than the VM count is what the pools should use."""
    from therapy.observability import telemetry

    monkeypatch.setattr(telemetry, "_ENABLE_CGROUP_SIZING", True)
    monkeypatch.setattr(telemetry.os, "cpu_count", lambda: 16)

    def _read_text(self: object) -> str:
        path = str(self)
        if path.endswith("cpu.max"):
            return "400000 100000"  # 4 cores granted of 16 reported
        raise FileNotFoundError(path)

    monkeypatch.setattr(telemetry.Path, "read_text", _read_text)
    assert telemetry._usable_cpus() == 4  # pyright: ignore[reportPrivateUsage]


def test_usable_cpus_falls_back_to_cgroup_v1(monkeypatch: pytest.MonkeyPatch) -> None:
    """cgroup v1 exposes quota/period as separate files; v2 read must then miss."""
    from therapy.observability import telemetry

    monkeypatch.setattr(telemetry, "_ENABLE_CGROUP_SIZING", True)
    monkeypatch.setattr(telemetry.os, "cpu_count", lambda: 16)

    def _read_text(self: object) -> str:
        path = str(self)
        if path.endswith("cpu.max"):
            raise FileNotFoundError(path)
        if path.endswith("cpu.cfs_quota_us"):
            return "200000"
        if path.endswith("cpu.cfs_period_us"):
            return "100000"
        raise FileNotFoundError(path)

    monkeypatch.setattr(telemetry.Path, "read_text", _read_text)
    assert telemetry._usable_cpus() == 2  # pyright: ignore[reportPrivateUsage]


def test_usable_cpus_unbounded_quota_trusts_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`cpu.max` of `max` (no quota) means trust the raw count."""
    from therapy.observability import telemetry

    monkeypatch.setattr(telemetry, "_ENABLE_CGROUP_SIZING", True)
    monkeypatch.setattr(telemetry.os, "cpu_count", lambda: 16)

    def _read_text(self: object) -> str:
        path = str(self)
        if path.endswith("cpu.max"):
            return "max 100000"
        raise FileNotFoundError(path)

    monkeypatch.setattr(telemetry.Path, "read_text", _read_text)
    assert telemetry._usable_cpus() == 16  # pyright: ignore[reportPrivateUsage]


def test_usable_cpus_never_returns_less_than_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zero/negative quota must not size a pool to nothing."""
    from therapy.observability import telemetry

    monkeypatch.setattr(telemetry, "_ENABLE_CGROUP_SIZING", True)
    monkeypatch.setattr(telemetry.os, "cpu_count", lambda: 16)

    def _read_text(self: object) -> str:
        path = str(self)
        if path.endswith("cpu.max"):
            return "0 100000"
        raise FileNotFoundError(path)

    monkeypatch.setattr(telemetry.Path, "read_text", _read_text)
    assert telemetry._usable_cpus() == 16  # pyright: ignore[reportPrivateUsage]
