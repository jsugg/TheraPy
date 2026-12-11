"""Decide which worker transport changes happened during browser connection."""

from collections.abc import Iterable

from tests.utils.evidence_clock import ClockOffset
from tests.utils.server_events import JsonRecord


def worker_transport_teardowns(
    events: Iterable[JsonRecord],
    worker_clock: ClockOffset,
    answer: tuple[int, int],
    connected: tuple[int, int],
) -> tuple[list[JsonRecord], list[JsonRecord]]:
    """Return teardowns inside the window and those the clock cannot place."""
    during: list[JsonRecord] = []
    ambiguous: list[JsonRecord] = []
    for event in events:
        if event.get("operation") != "binding_changed" and event.get("outcome") not in (
            "closed",
            "failed",
        ):
            continue
        stamp = event.get("monotonic_ns")
        if type(stamp) is not int or stamp <= 0:
            ambiguous.append(event)
            continue
        low, high = worker_clock.host_interval(stamp)
        if high < answer[0] or low > connected[1]:
            continue
        if answer[1] <= low <= high <= connected[0]:
            during.append(event)
        else:
            ambiguous.append(event)
    return during, ambiguous
