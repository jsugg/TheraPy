"""Match an external dump to the native hold that produced its stack."""

from typing import Any, cast

from therapy.voice.workers.stall_fault import HOLD_FRAME


def qualifies_worker_dump(
    dump: dict[str, Any], *, role: str, pid: int, start_ns: int, end_ns: int
) -> bool:
    if (
        dump.get("event.name") != "event_loop.stall_dump"
        or dump.get("role") != role
        or dump.get("pid") != pid
        or dump.get("outcome") != "success"
    ):
        return False
    attempts = cast("list[dict[str, Any]]", dump.get("attempts") or [])
    index = dump.get("frames_attempt")
    if type(index) is not int or not 0 <= index < len(attempts):
        return False
    attempt = attempts[index]
    if attempt.get("outcome") != "success":
        return False
    launched = _timestamp(attempt.get("launched_monotonic_ns"))
    completed = _timestamp(attempt.get("completed_monotonic_ns"))
    requested = _timestamp(dump.get("requested_monotonic_ns"))
    stalled = _timestamp(dump.get("stall_started_monotonic_ns"))
    threads = cast("list[dict[str, Any]]", dump.get("threads") or [])
    return (
        0 < stalled <= start_ns <= launched < end_ns
        and 0 < requested <= launched <= completed <= end_ns + 10_000_000_000
        and launched - stalled >= 1_000_000_000
        and any(
            str(frame).startswith(f"{HOLD_FRAME} (")
            for thread in threads
            if thread.get("last_gil_holder") is True
            for frame in thread.get("frames", [])
        )
    )


def _timestamp(value: object) -> int:
    return value if type(value) is int else 0
