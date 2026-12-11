"""Map a producer clock into bounded host monotonic time."""

import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ClockOffset:
    low_ns: int
    high_ns: int

    def across(self, later: "ClockOffset") -> "ClockOffset":
        """Cover both calibrations, rejecting a clock shift between samples."""
        if max(self.low_ns, later.low_ns) > min(self.high_ns, later.high_ns):
            raise ValueError(f"clock calibrations disagree: {self}, {later}")
        return ClockOffset(
            min(self.low_ns, later.low_ns), max(self.high_ns, later.high_ns)
        )

    def host_interval(self, stamp_ns: int, precision_ns: int = 0) -> tuple[int, int]:
        return stamp_ns + self.low_ns, stamp_ns + precision_ns + self.high_ns


def sample_offset(read_ns: Callable[[], int], *, precision_ns: int = 0) -> ClockOffset:
    """Bracket a remote read by the local monotonic times around its round trip."""
    before = time.monotonic_ns()
    remote = read_ns()
    after = time.monotonic_ns()
    return ClockOffset(before - remote - precision_ns, after - remote)


def container_monotonic_ns() -> int:
    """Sample the Docker VM clock used by the isolated server and its workers."""
    reading = subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "therapy",
            "python",
            "-c",
            "import time; print(time.monotonic_ns())",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return int(reading.stdout.strip())
