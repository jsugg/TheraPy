"""Follow a host-owned server log for an out-of-process inference sampler.

Run on the host that owns server.log, with stdout piped to the sampler's stdin.
Each complete selected record carries its original byte boundary and host
receipt time. These times are observations, not the event's production time.
The command neither launches a test nor interprets its result.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final, cast

_EVENTS: Final = frozenset(
    {
        "inference.dispatch",
        "inference.request",
        "inference.wedged",
        "inference.replaced",
        "inference.synthesis_stall",
    }
)
_READ_BYTES: Final = 64 * 1024
_MAX_PENDING_BYTES: Final = 1024 * 1024


def _emit(record: dict[str, Any]) -> None:
    print(json.dumps(record, separators=(",", ":")), flush=True)


def relay(
    path: Path,
    stop: Path,
    seconds: float,
    emit: Callable[[dict[str, Any]], None] = _emit,
) -> int:
    """Read this one source until stopped; refuse observed source replacement."""
    deadline = time.monotonic() + seconds
    pending = b""
    committed = 0
    ignored = 0
    malformed = 0
    try:
        with path.open("rb", buffering=0) as source:
            identity = os.fstat(source.fileno())
            emit(
                {
                    "kind": "source_opened",
                    "source": str(path),
                    "device": identity.st_dev,
                    "inode": identity.st_ino,
                    "host_received_monotonic_ns": time.monotonic_ns(),
                }
            )
            while not stop.exists() and time.monotonic() < deadline:
                current = path.stat()
                if (current.st_dev, current.st_ino) != (
                    identity.st_dev,
                    identity.st_ino,
                ) or current.st_size < source.tell():
                    emit(
                        {
                            "kind": "source_error",
                            "error_type": "SourceChanged",
                            "source_end_byte": committed,
                        }
                    )
                    return 2
                read_started = time.monotonic_ns()
                data = source.read(_READ_BYTES)
                received = time.monotonic_ns()
                if not data:
                    time.sleep(min(0.02, max(0, deadline - time.monotonic())))
                    continue
                pending += data
                complete = pending.split(b"\n")
                pending = complete.pop()
                for raw in complete:
                    committed += len(raw) + 1
                    try:
                        record = json.loads(raw)
                    except (ValueError, UnicodeError):
                        malformed += 1
                        continue
                    if not isinstance(record, dict):
                        ignored += 1
                        continue
                    record = cast(dict[str, Any], record)
                    if record.get("event.name") not in _EVENTS:
                        ignored += 1
                        continue
                    emit(
                        {
                            "kind": "event",
                            "record": record,
                            "source_end_byte": committed,
                            "host_read_started_monotonic_ns": read_started,
                            "host_received_monotonic_ns": received,
                        }
                    )
                if len(pending) > _MAX_PENDING_BYTES:
                    emit(
                        {
                            "kind": "source_error",
                            "error_type": "RecordTooLarge",
                            "source_end_byte": committed,
                        }
                    )
                    return 2
                emit(
                    {
                        "kind": "source_progress",
                        "source_end_byte": committed,
                        "read_end_byte": source.tell(),
                        "pending_bytes": len(pending),
                        "ignored_records": ignored,
                        "malformed_records": malformed,
                        "host_received_monotonic_ns": received,
                    }
                )
            emit(
                {
                    "kind": "source_closed",
                    "source_end_byte": committed,
                    "pending_bytes": len(pending),
                    "reason": "stop" if stop.exists() else "deadline",
                    "host_received_monotonic_ns": time.monotonic_ns(),
                }
            )
    except OSError as error:
        emit(
            {
                "kind": "source_error",
                "error_type": type(error).__name__,
                "source_end_byte": committed,
            }
        )
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Stream selected records as JSON lines, without a fallback log source."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    parser.add_argument("--follow-seconds", type=float, default=480.0)
    args = parser.parse_args(argv)
    if not math.isfinite(args.follow_seconds) or args.follow_seconds <= 0:
        parser.error("--follow-seconds must be finite and positive")
    try:
        return relay(args.log.resolve(), args.stop_file.resolve(), args.follow_seconds)
    except BrokenPipeError:
        # A sampler that stopped receiving owns its own observation outcome.
        return 2


if __name__ == "__main__":
    sys.exit(main())
