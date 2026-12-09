"""Bounded, disposable first-voice-binding diagnostics; never a timing verdict.

The process-global production GC hook cannot be disposed without changing its
installation flag. This observer owns a separate callback and removes only that
callback. Proc stat parsing reuses marker_processes, without its missing-process
filter. Native results, style arrays and exception objects are never retained.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import os
import resource
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

from tests.utils.marker_processes import (
    _stat_fields,  # pyright: ignore[reportPrivateUsage]
)


def source_identity(filename: str) -> dict[str, str]:
    path = Path(filename).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def method_source_identity(target: type[Any], name: str) -> dict[str, Any]:
    """A class's public module can differ from its method's defining source."""
    method: Any = inspect.getattr_static(target, name)
    return {
        "facade": source_identity(inspect.getfile(target)),
        "method": {
            "qualname": method.__qualname__,
            "code_filename": method.__code__.co_filename,
            "code_source": source_identity(method.__code__.co_filename),
            "source": source_identity(
                inspect.getsourcefile(method) or method.__code__.co_filename
            ),
        },
    }


_COUNTERS = (
    "snapshot_wall_ns",
    "snapshot_thread_cpu_ns",
    "rusage_user_s",
    "rusage_system_s",
    "rusage_minor_faults",
    "rusage_major_faults",
    "rusage_voluntary_switches",
    "rusage_involuntary_switches",
    "task_cpu_ticks",
    "task_runtime_ns",
    "task_runqueue_ns",
    "task_slices",
)


def snapshot_resources(
    *, proc: Path = Path("/proc"), pid: int | None = None, tid: int | None = None
) -> dict[str, Any]:
    """Corroborating cumulative counters with explicit missingness and units."""
    pid = os.getpid() if pid is None else pid
    tid = threading.get_native_id() if tid is None else tid
    unavailable: dict[str, str] = {}
    sample: dict[str, Any] = {name: None for name in _COUNTERS}
    sample.update(pid=pid, tid=tid, unavailable=unavailable)
    sample.update(
        snapshot_wall_ns=time.perf_counter_ns(),
        snapshot_thread_cpu_ns=time.thread_time_ns(),
    )
    sample["units"] = {
        **{name: "seconds" if name.endswith("_s") else "count" for name in _COUNTERS},
        "task_cpu_ticks": "kernel ticks",
        "task_runtime_ns": "nanoseconds",
        "task_runqueue_ns": "nanoseconds",
        "snapshot_wall_ns": "nanoseconds",
        "snapshot_thread_cpu_ns": "nanoseconds",
    }
    sample["resolution"] = {
        "rusage": "platform getrusage precision; not independently calibrated",
        "schedstat": "nanosecond reporting units; kernel accounting resolution unverified",
        "snapshot_wall_s": time.get_clock_info("perf_counter").resolution,
        "snapshot_thread_cpu_s": time.get_clock_info("thread_time").resolution,
    }
    try:
        ticks = os.sysconf("SC_CLK_TCK")
        if ticks <= 0:
            raise ValueError("SC_CLK_TCK is not positive")
        sample["clock_ticks_per_second"] = ticks
        sample["resolution"]["task_cpu_ticks_seconds"] = 1 / ticks
    except (OSError, ValueError):
        sample["clock_ticks_per_second"] = None
        unavailable["clock_ticks_per_second"] = "SC_CLK_TCK unavailable"
    try:
        usage = resource.getrusage(resource.RUSAGE_THREAD)
        for name, value in {
            "rusage_user_s": usage.ru_utime,
            "rusage_system_s": usage.ru_stime,
            "rusage_minor_faults": usage.ru_minflt,
            "rusage_major_faults": usage.ru_majflt,
            "rusage_voluntary_switches": usage.ru_nvcsw,
            "rusage_involuntary_switches": usage.ru_nivcsw,
        }.items():
            sample[name] = value
    except (AttributeError, OSError, ValueError) as error:
        unavailable["rusage_thread"] = type(error).__name__
    entry = proc / str(pid) / "task" / str(tid)
    try:
        fields = _stat_fields(entry)
        user, system = int(fields[11]), int(fields[12])
        if user < 0 or system < 0:
            raise ValueError("negative task ticks")
        sample["task_cpu_ticks"] = user + system
    except (OSError, ValueError, IndexError) as error:
        unavailable["task_cpu_ticks"] = type(error).__name__
    try:
        values = [int(value) for value in (entry / "schedstat").read_text().split()]
        if len(values) != 3 or any(value < 0 for value in values):
            raise ValueError("malformed schedstat")
        sample.update(
            task_runtime_ns=values[0], task_runqueue_ns=values[1], task_slices=values[2]
        )
    except (OSError, ValueError) as error:
        unavailable["schedstat"] = type(error).__name__
    sample["read_finished_wall_ns"] = time.perf_counter_ns()
    return sample


def resource_delta(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, int | float | None]:
    """Retain negative counter movement; unavailable never means zero."""
    return {
        name: after[name] - before[name]
        if isinstance(before.get(name), (int, float))
        and isinstance(after.get(name), (int, float))
        and not isinstance(before.get(name), bool)
        and not isinstance(after.get(name), bool)
        else None
        for name in _COUNTERS
    }


class BindingObserver:
    """Forward Kokoro descriptors once; retain bounded scalar observations only."""

    def __init__(
        self,
        target: type[Any],
        *,
        limit: int = 128,
        resources: Callable[[], dict[str, Any]] = snapshot_resources,
    ) -> None:
        if limit < 1:
            raise ValueError("record bound must be positive")
        self.target, self.limit, self.resources = target, limit, resources
        self.records: list[dict[str, Any]] = []
        self.gc_events: list[dict[str, int]] = []
        self.overflow = 0
        self.gc_overflow = 0
        self.counts: Counter[str] = Counter()
        self.total_calls = 0
        self._gc_started: dict[int, tuple[int, int]] = {}
        self._originals: dict[str, tuple[bool, Any]] = {}
        self._active = False
        # Retain this exact bound-method identity for disposal and unit controls.
        self.gc_callback = self._on_gc

    def _on_gc(self, phase: str, info: dict[str, int]) -> None:
        tid = threading.get_native_id()
        at = time.perf_counter_ns()
        if phase == "start":
            self._gc_started[tid] = (at, info.get("generation", -1))
        elif phase == "stop":
            begun = self._gc_started.pop(tid, None)
            if begun is not None:
                if len(self.gc_events) < self.limit:
                    self.gc_events.append(
                        {
                            "tid": tid,
                            "start_ns": begun[0],
                            "end_ns": at,
                            "generation": begun[1],
                        }
                    )
                else:
                    self.gc_overflow += 1

    def _snapshot(self) -> dict[str, Any]:
        try:
            return self.resources()
        except Exception as error:
            return {"unavailable": {"snapshot": type(error).__name__}}

    def measure(
        self, operation: str, call: Callable[[], Any], *, voice: str | None = None
    ) -> Any:
        """Return the original object or raise the original exception, once."""
        self.counts[operation] += 1
        self.total_calls += 1
        sequence = self.total_calls
        ordinal = self.counts[operation]
        tid = threading.get_native_id()
        before = self._snapshot()
        started, cpu_started = time.perf_counter_ns(), time.thread_time_ns()
        exception_type: str | None = None
        try:
            return call()
        except BaseException as error:
            exception_type = type(error).__name__
            raise
        finally:
            ended, cpu_ended = time.perf_counter_ns(), time.thread_time_ns()
            after = self._snapshot()
            record = {
                "operation": operation,
                "sequence": sequence,
                "ordinal": ordinal,
                "voice": voice,
                "tid": tid,
                "start_ns": started,
                "end_ns": ended,
                "wall_ns": ended - started,
                "thread_cpu_ns": cpu_ended - cpu_started,
                "outcome": "success" if exception_type is None else "error",
                "exception_type": exception_type,
                "resource_before": before,
                "resource_after": after,
                "resource_delta": resource_delta(before, after),
            }
            if len(self.records) < self.limit:
                self.records.append(record)
            else:
                self.overflow += 1

    def __enter__(self) -> BindingObserver:
        if self._active:
            raise RuntimeError("observer already active")
        descriptor = inspect.getattr_static(self.target, "from_session")
        style = inspect.getattr_static(self.target, "get_voice_style")
        if not isinstance(descriptor, classmethod) or not callable(style):
            raise TypeError(
                "expected classmethod from_session and instance get_voice_style"
            )
        native_from_session: Callable[..., Any] = cast(Any, descriptor).__func__
        for name in ("from_session", "get_voice_style"):
            self._originals[name] = (
                name in vars(self.target),
                inspect.getattr_static(self.target, name),
            )

        def from_session(cls: type[Any], *args: Any, **kwargs: Any) -> Any:
            return self.measure(
                "from_session", lambda: native_from_session(cls, *args, **kwargs)
            )

        def get_voice_style(instance: Any, *args: Any, **kwargs: Any) -> Any:
            voice = args[0] if args else kwargs.get("name")
            return self.measure(
                "get_voice_style",
                lambda: style(instance, *args, **kwargs),
                voice=voice if isinstance(voice, str) else None,
            )

        self._active = True
        try:
            self.target.from_session = classmethod(from_session)
            self.target.get_voice_style = get_voice_style
            gc.callbacks.append(self.gc_callback)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_error: object) -> None:
        for name, (owned, original) in self._originals.items():
            if owned:
                setattr(self.target, name, original)
            else:
                delattr(self.target, name)
        for index in range(len(gc.callbacks) - 1, -1, -1):
            if gc.callbacks[index] is self.gc_callback:
                del gc.callbacks[index]
        self._originals.clear()
        self._active = False

    def report(self) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        for record in self.records:
            overlapping = [
                event
                for event in self.gc_events
                if event["tid"] == record["tid"]
                and event["start_ns"] < record["end_ns"]
                and event["end_ns"] > record["start_ns"]
            ]
            overlap = sum(
                min(event["end_ns"], record["end_ns"])
                - max(event["start_ns"], record["start_ns"])
                for event in overlapping
            )
            records.append(
                {**record, "gc_overlap_ns": overlap, "gc_events": len(overlapping)}
            )
        return {
            "records": records,
            "overflow": self.overflow,
            "gc_records": list(self.gc_events),
            "gc_overflow": self.gc_overflow,
            "gc_unclosed": len(self._gc_started),
            "operation_counts": dict(self.counts),
            "total_calls": self.total_calls,
            "clock_units": "wall/thread CPU nanoseconds; GC overlap wall nanoseconds on same native thread",
            "limits": [
                "Nested subphase durations are not added to whole binding durations.",
                "Whole binding includes nested observer resource-read overhead; subphase timing excludes its own resource reads, which may themselves trigger GC.",
                "Wrappers/resource reads allocate and perturb timing; counters are corroborative, not independent hardware proof.",
                "Zero GC overlap is qualified by GC overflow/unclosed counters.",
            ],
        }
