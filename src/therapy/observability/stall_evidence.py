"""Read-only witnesses about stalls. These never supply a liveness verdict."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, cast

STALL_EVIDENCE_PATH_ENV = "THERAPY_STALL_EVIDENCE_PATH"
STALL_EVIDENCE_FILE = "guest-stall-evidence.json"

type Pair = tuple[int, int]
type Label = Literal[
    "unknown",
    "inference_heartbeat_gap",
    "guest_heartbeat_unavailable",
    "relay_gap_guest_advancing",
    "confirmed_host_vm_stall",
]


@dataclass(frozen=True, slots=True)
class LoopPulse:
    identity: Pair  # pid and kernel starttime, not just pid
    beat_ns: int
    scheduler: Pair | None  # on-CPU and runnable wait, in kernel ns


@dataclass(frozen=True, slots=True)
class GuestPulse:
    identity: Pair  # watchdog pid and kernel starttime
    sequence: int
    observed_ns: int
    loops: dict[str, LoopPulse]
    steal: dict[int, int | None] | None  # per-vCPU USER_HZ ticks
    throttle: Pair | None  # cgroup count and microseconds


@dataclass(frozen=True, slots=True)
class HostReading:
    observed_ns: int  # host monotonic; never subtract a guest timestamp from this
    guest: GuestPulse | None


@dataclass(frozen=True, slots=True)
class HostSchedulingWindow:
    """Independent scheduler or hypervisor witness, in host monotonic time."""

    begin_ns: int
    end_ns: int


@dataclass(frozen=True, slots=True)
class StallEvidence:
    label: Label = "unknown"
    guest_heartbeat_unavailable_ms: float | None = None
    guest_watchdog_gap_ms: float | None = None
    inference_heartbeat_age_ms: float | None = None
    steal_ticks: dict[int, int | None] | None = None
    loop_scheduler_deltas_ns: dict[str, Pair | None] = field(
        default_factory=lambda: {}
    )
    throttle_delta: Pair | None = None

    @property
    def inference_scheduler_delta(self) -> Pair | None:
        """The inference loop's counters, without mixing scheduler scopes."""
        return self.loop_scheduler_deltas_ns.get("inference")


def _pair_delta(before: Pair | None, after: Pair | None) -> Pair | None:
    if before is None or after is None or any(
        b < a for a, b in zip(before, after, strict=True)
    ):
        return None
    return after[0] - before[0], after[1] - before[1]


def _steal_delta(
    before: dict[int, int | None] | None, after: dict[int, int | None] | None
) -> dict[int, int | None] | None:
    if before is None or after is None:
        return None
    return {
        cpu: value - old
        if (value := after.get(cpu)) is not None and (old := before.get(cpu)) is not None and value >= old
        else None
        for cpu in before.keys() | after.keys()
    }


def classify_stall(
    before: HostReading,
    after: HostReading,
    *,
    expected_ns: int,
    witness: HostSchedulingWindow | None = None,
) -> StallEvidence:
    """Describe a sampled gap without attributing a missing relay to VM scheduling."""
    host_gap = after.observed_ns - before.observed_ns
    first, last = before.guest, after.guest
    if first is None or last is None or host_gap <= 0:
        return StallEvidence()
    if first.identity == last.identity and first.sequence == last.sequence:
        if host_gap <= expected_ns:
            return StallEvidence()
        confirmed = witness is not None and (
            witness.begin_ns <= before.observed_ns < after.observed_ns <= witness.end_ns
        )
        return StallEvidence(
            "confirmed_host_vm_stall" if confirmed else "guest_heartbeat_unavailable",
            guest_heartbeat_unavailable_ms=host_gap / 1e6,
        )
    if first.identity != last.identity or last.sequence <= first.sequence:
        return StallEvidence()
    guest_gap = last.observed_ns - first.observed_ns
    if guest_gap <= 0:
        return StallEvidence()

    original, current = first.loops.get("inference"), last.loops.get("inference")
    age: int | None = None
    schedulers = {
        name: _pair_delta(old.scheduler, new.scheduler)
        if (old := first.loops.get(name)) is not None
        and (new := last.loops.get(name)) is not None
        and old.identity == new.identity
        else None
        for name in first.loops.keys() | last.loops.keys()
    }
    label: Label = "unknown"
    if original is not None and current is not None and original.identity == current.identity:
        if original.beat_ns <= current.beat_ns <= last.observed_ns:
            age = last.observed_ns - current.beat_ns
            if current.beat_ns == original.beat_ns and age > expected_ns:
                label = "inference_heartbeat_gap"
            elif (
                current.beat_ns > original.beat_ns
                and host_gap > expected_ns
                and age <= expected_ns
                and guest_gap <= expected_ns * (last.sequence - first.sequence)
            ):
                label = "relay_gap_guest_advancing"
    return StallEvidence(
        label,
        guest_watchdog_gap_ms=guest_gap / 1e6,
        inference_heartbeat_age_ms=None if age is None else age / 1e6,
        steal_ticks=_steal_delta(first.steal, last.steal),
        loop_scheduler_deltas_ns=schedulers,
        throttle_delta=_pair_delta(first.throttle, last.throttle),
    )


def _natural(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _text_natural(value: str) -> int | None:
    try:
        return _natural(int(value))
    except ValueError:
        return None


def parse_steal(stat: str) -> dict[int, int | None] | None:
    """Keep each real /proc/stat cpuN counter in ticks, including known zero."""
    values: dict[int, int | None] = {}
    for line in stat.splitlines():
        fields = line.split()
        if not fields or not fields[0].startswith("cpu"):
            continue
        key = fields[0].removeprefix("cpu")
        if not key.isascii() or not key.isdecimal() or (cpu := _text_natural(key)) is None:
            continue
        # /proc/stat defines steal after softirq, the eighth counter.
        values[cpu] = _text_natural(fields[8]) if len(fields) > 8 and cpu not in values else None
    return values or None


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return None


def read_steal() -> dict[int, int | None] | None:
    stat = _read(Path("/proc/stat"))
    return None if stat is None else parse_steal(stat)


def read_loop_scheduler(pid: int) -> Pair | None:
    """The supervised process starts its loop on its main OS thread."""
    stat = _read(Path(f"/proc/{pid}/schedstat"))
    fields = stat.split() if stat is not None else []
    # Linux schedstat starts with CPU time and runnable wait, both in ns.
    if len(fields) < 2:
        return None
    on_cpu, wait = _text_natural(fields[0]), _text_natural(fields[1])
    if on_cpu is None or wait is None or (on_cpu, wait) == (0, 0):
        return None
    return on_cpu, wait


def read_throttle() -> Pair | None:
    stat = _read(Path("/sys/fs/cgroup/cpu.stat"))
    if stat is None:
        return None
    fields: dict[str, str] = {}
    for line in stat.splitlines():
        key, separator, value = line.partition(" ")
        if separator:
            fields[key] = value.strip()
    count = _text_natural(fields.get("nr_throttled", ""))
    usec = _text_natural(fields.get("throttled_usec", ""))
    return None if count is None or usec is None else (count, usec)


class GuestRelayWriteFailure(OSError):
    """A failed relay write whose temporary file also failed to be removed."""

    def __init__(self, write_error: Exception, cleanup_error: OSError) -> None:
        super().__init__("guest relay write and temporary-file cleanup failed")
        self.write_error = write_error
        self.cleanup_error = cleanup_error


def write_guest_pulse(path: Path, pulse: GuestPulse) -> None:
    """Replace the relay value atomically; readers never see partially written JSON."""
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="ascii", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(asdict(pulse), handle, separators=(",", ":"))
        os.replace(temporary, path)
    except Exception as write_error:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_error:
                raise GuestRelayWriteFailure(write_error, cleanup_error) from write_error
        raise


def _keyed(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _pair(value: object) -> Pair | None:
    if isinstance(value, list) and len(fields := cast(list[object], value)) == 2:
        first, last = fields
        a, b = _natural(first), _natural(last)
        if a is not None and b is not None:
            return (a, b)
    return None


def read_guest_pulse(path: Path) -> GuestPulse | None:
    """Validate the relay shape. Absence, truncation and bad identity stay unknown."""
    text = _read(path)
    if text is None:
        return None
    try:
        row = _keyed(json.loads(text))
    except (ValueError, RecursionError):
        return None
    identity = _pair(row.get("identity"))
    sequence, observed = _natural(row.get("sequence")), _natural(row.get("observed_ns"))
    if identity is None or sequence is None or observed is None:
        return None
    loops: dict[str, LoopPulse] = {}
    for name, pulse in _keyed(row.get("loops")).items():
        beat = _keyed(pulse)
        loop_id, beat_ns = _pair(beat.get("identity")), _natural(beat.get("beat_ns"))
        if loop_id is not None and beat_ns is not None:
            loops[name] = LoopPulse(loop_id, beat_ns, _pair(beat.get("scheduler")))
    steal = {
        cpu: _natural(ticks)
        for key, ticks in _keyed(row.get("steal")).items()
        if (cpu := _text_natural(key)) is not None
    }
    return GuestPulse(identity, sequence, observed, loops, steal or None, _pair(row.get("throttle")))
