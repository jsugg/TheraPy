"""Independent host observations beside the R2 verdict, never inside its gate."""

from __future__ import annotations

import math
import os
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from tests.utils import container_files
from therapy.observability.stall_evidence import (
    GuestPulse,
    HostReading,
    classify_stall,
    read_guest_pulse,
)

type Record = dict[str, object]
UNRESPONSIVE = "inference.unresponsive"
# A relay the host may not read is checked in the container this often per guest poll.
_FOLLOW_CHECKS_PER_POLL = 10


@dataclass(frozen=True, slots=True)
class R2Findings:
    misses: list[Record]
    evidence: list[Record]

    @property
    def clear(self) -> bool:
        """One liveness record is enough to fail, even if the child recovered."""
        return not self.misses


def r2_findings(records: Sequence[Record], *, evidence: list[Record]) -> R2Findings:
    """Append evidence without excluding or reinterpreting a liveness event."""
    return R2Findings([r for r in records if r.get("event.name") == UNRESPONSIVE], evidence)


class HostStallObserver:
    """Read the guest's relay using a host clock and bounded history."""

    def __init__(self, path: Path, *, guest_poll_s: float, history_s: float) -> None:
        self._path = path
        self._poll_s = guest_poll_s
        # Independent phases can put a guest update one poll plus a host poll away.
        self._expected_ns = int((guest_poll_s + self._poll_s) * 1e9)
        kept = math.ceil(history_s / self._poll_s) + 1  # include the baseline
        self._readings: deque[HostReading] = deque(maxlen=kept)
        # Each distinct guest pulse once, at the host time it was first seen.
        self._delivered: deque[HostReading] = deque(maxlen=kept)
        self._follower: container_files.Follower | None = None
        # The host's copy of what the follower last delivered, for the relay's own reader.
        self._copy = path.with_name(f"{path.name}.host")
        self._followed: GuestPulse | None = None
        # The first pulse seen may have been written before anyone was looking.
        self._first: HostReading | None = None
        # Each turn of the collector, and why it stopped if it did.
        self._ticks: deque[int] = deque(maxlen=kept)
        self._failure: str | None = None
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._collect, name="r2-host-observer", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stopping.set()
        self._thread.join(timeout=self._poll_s)
        if self._follower is not None:
            self._follower.close()

    def _collect(self) -> None:
        try:
            while not self._stopping.is_set():
                arrivals = self._arrivals()
                reading = (
                    arrivals[-1]
                    if arrivals
                    else HostReading(time.monotonic_ns(), self._latest())
                )
                with self._changed:
                    self._ticks.append(time.monotonic_ns())
                    self._readings.append(reading)
                    for arrival in arrivals or [reading]:
                        self._deliver(arrival)
                    self._changed.notify_all()
                self._stopping.wait(self._poll_s)
        except Exception as exc:  # noqa: BLE001 - a dead collector is reported, never silent
            with self._changed:
                self._failure = f"the collector stopped: {type(exc).__name__}: {exc}"
                self._changed.notify_all()

    def wait_until(self, predicate: Callable[[], bool], timeout: float) -> bool:
        """Wait for a collector update to satisfy `predicate`, within `timeout`."""
        with self._changed:
            return self._changed.wait_for(predicate, timeout)

    def reading_count(self) -> int:
        """Number of collector samples read so far."""
        with self._lock:
            return len(self._readings)

    def _latest(self) -> GuestPulse | None:
        """The pulse the host can see now: unknown once nothing can deliver one."""
        if self._follower is not None:
            return None if self._follower.ended else self._followed
        guest = read_guest_pulse(self._path)
        if guest is None and container_files.closed_to_host(self._path):
            self._follower = container_files.Follower(
                self._path, self._poll_s / _FOLLOW_CHECKS_PER_POLL, self._poll_s
            )
        return guest

    def _arrivals(self) -> list[HostReading]:
        """Pulses the follower delivered since the last poll, at their arrival times."""
        if self._follower is None:
            return []
        arrivals: list[HostReading] = []
        for arrived_ns, content in self._follower.arrived():
            descriptor = os.open(self._copy, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "wb") as copy:
                copy.write(content)
            self._followed = read_guest_pulse(self._copy)
            arrivals.append(HostReading(arrived_ns, self._followed))
        return arrivals

    def _deliver(self, reading: HostReading) -> None:
        latest, last = reading.guest, self._delivered[-1].guest if self._delivered else None
        if latest is not None and (
            last is None or (latest.identity, latest.sequence) != (last.identity, last.sequence)
        ):
            if self._first is None:
                self._first = reading
            self._delivered.append(reading)

    def coverage(self, since_ns: int, until_ns: int, *, allowed_gap_s: float) -> Record:
        """Whether the observer watched the guest across a whole window.

        Covered means a pulse the guest wrote under observation arrived within
        `allowed_gap_s` of the window's start, of its end, and of the pulse
        before it. The first pulse ever seen does not count: it may be older
        than the window. `failures` are the instrument's own, and each one
        means its silence says nothing about the guest.
        """
        allowed_ns = int(allowed_gap_s * 1e9)
        with self._lock:
            fresh = [
                reading.observed_ns
                for reading in self._delivered
                if reading is not self._first and since_ns <= reading.observed_ns <= until_ns
            ]
            ticks = [at for at in self._ticks if since_ns <= at <= until_ns]
        follower = self._follower
        failures: list[str] = [] if self._failure is None else [self._failure]
        if _largest_gap(since_ns, ticks, until_ns) > allowed_ns:
            failures.append("the collector did not turn for longer than the allowed gap")
        if follower is not None:
            failures.extend(
                f"the follower could not read the relay: {error}"
                for error in sorted({name for at, name in follower.errors if at <= until_ns})
            )
            if follower.lost:
                failures.append("the follower ended while the relay was being watched")
            heard = [at for at in follower.heard if since_ns <= at <= until_ns]
            if _largest_gap(since_ns, heard, until_ns) > allowed_ns:
                failures.append("the follower said nothing for longer than the allowed gap")
        largest = _largest_gap(since_ns, fresh, until_ns)
        return {
            "instrument": "host file" if follower is None else "container follower",
            "failures": failures,
            "fresh_pulses": len(fresh),
            "largest_gap_ms": largest / 1e6,
            "allowed_gap_ms": allowed_ns / 1e6,
            "covered": not failures and largest <= allowed_ns,
        }

    def relay(self, since_ns: int) -> Record:
        """What reached the host from `since_ns` on: no pulse means it saw nothing at all.

        Intervals are between consecutive pulses, guest and host each on its own clock.
        """
        with self._lock:
            delivered = [r for r in self._delivered if r.observed_ns >= since_ns]
        pairs = [
            (after.observed_ns - before.observed_ns, b.observed_ns - a.observed_ns)
            for before, after in zip(delivered, delivered[1:], strict=False)
            if (a := _pulse(before)).identity == (b := _pulse(after)).identity
            and b.sequence == a.sequence + 1
        ]
        report: Record = {"pulses": len(delivered), "consecutive": len(pairs)}
        if pairs:
            for name, gaps in (
                ("guest_interval_ms", [guest for _, guest in pairs]),
                ("host_interval_ms", [host for host, _ in pairs]),
                ("host_minus_guest_ms", [host - guest for host, guest in pairs]),
            ):
                report[name] = {
                    "min": min(gaps) / 1e6,
                    "median": statistics.median(gaps) / 1e6,
                    "max": max(gaps) / 1e6,
                }
        return report

    def evidence(self, window: Sequence[Record]) -> list[Record]:
        """Only pair samples anchored to the guest's own liveness probe clock."""
        with self._lock:
            readings = tuple(self._readings)
        return probe_evidence(window, readings, expected_ns=self._expected_ns)


def _largest_gap(since_ns: int, stamps: Sequence[int], until_ns: int) -> int:
    edges = [since_ns, *stamps, until_ns]
    return max(after - before for before, after in zip(edges, edges[1:], strict=False))


def _pulse(reading: HostReading) -> GuestPulse:
    assert reading.guest is not None
    return reading.guest


def probe_evidence(
    records: Sequence[Record], readings: Sequence[HostReading], *, expected_ns: int
) -> list[Record]:
    """Relate distinct guest pulses and observed relay gaps to each R2 probe."""
    out: list[Record] = []
    for record in records:
        if record.get("event.name") != UNRESPONSIVE:
            continue
        end, elapsed, pid = (record.get(key) for key in ("probe_end_ns", "probe_ms", "pid"))
        if (
            type(end) is not int or not isinstance(elapsed, (int, float))
            or isinstance(elapsed, bool)
            or not math.isfinite(elapsed) or elapsed < 0 or type(pid) is not int
        ):
            out.append({"label": "unknown", "pid": pid})
            continue
        begin = end - int(elapsed * 1e6)
        previous: HostReading | None = None
        host_cutoff: int | None = None
        evidence: list[Record] = []
        for current in readings:
            latest = current.guest
            if latest is None:
                previous = None
                continue
            loop = latest.loops.get("inference")
            if (
                begin - expected_ns <= latest.observed_ns <= end
                and loop is not None and loop.identity[0] == pid
            ):
                projected = current.observed_ns + (end - latest.observed_ns) + expected_ns
                # Publication or a read gap cannot reopen an already anchored probe.
                host_cutoff = projected if host_cutoff is None else min(host_cutoff, projected)
            if previous is not None and previous.guest is not None:
                guest = previous.guest
                loop = guest.loops.get("inference")
                unchanged = latest.identity == guest.identity and latest.sequence == guest.sequence
                # At most one paired sampling allowance at either end.
                if (
                    begin - expected_ns <= guest.observed_ns <= end
                    and host_cutoff is not None and current.observed_ns <= host_cutoff
                    and latest.observed_ns <= end + expected_ns
                    and loop is not None and loop.identity[0] == pid
                ):
                    item = classify_stall(previous, current, expected_ns=expected_ns)
                    if item.label != "unknown" or latest.sequence != guest.sequence:
                        evidence.append(asdict(item))
                if unchanged:
                    continue
            previous = current
        # One sample per label, preferring the latest a probe was still able to find.
        if evidence:
            grouped = {str(row["label"]): row for row in evidence}
            out.extend({**row, "pid": pid} for row in grouped.values())
        else:
            out.append({"label": "unknown", "pid": pid})
    return out
