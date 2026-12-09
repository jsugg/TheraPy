"""Read-only size and compaction check for LGTM's /data/pyroscope subtree."""

from __future__ import annotations

import argparse
import os
import stat
import time
from pathlib import Path


def check(
    root: Path, *, max_bytes: int = 4 * 1024**3, now: float | None = None
) -> list[str]:
    now = time.time() if now is None else now
    if not root.is_dir():
        return [f"missing Pyroscope directory: {root}"]
    size = 0
    segments: list[float] = []
    blocks: list[float] = []

    def walk_error(error: OSError) -> None:
        raise error

    try:
        for directory, _dirs, files in os.walk(root, onerror=walk_error):
            size += Path(directory).stat().st_blocks * 512
            parts = Path(directory).relative_to(root).parts
            for name in files:
                try:
                    info = (Path(directory) / name).lstat()
                except FileNotFoundError:
                    continue  # Compaction can remove a file during the scan.
                if not stat.S_ISREG(info.st_mode):
                    continue
                size += info.st_blocks * 512
                if "segments" in parts:
                    segments.append(info.st_mtime)
                elif "blocks" in parts:
                    blocks.append(info.st_mtime)
    except OSError as error:
        return [f"cannot inspect Pyroscope: {error}"]
    failures: list[str] = []
    if size >= max_bytes:
        failures.append(f"size {size} bytes >= budget {max_bytes}")
    # Two hours allows several v2 compaction and cleanup cycles.
    latest_block = max(blocks, default=float("-inf"))
    outstanding = [stamp for stamp in segments if stamp > latest_block]
    if outstanding and now - min(outstanding) >= 7200:
        failures.append("compaction has not kept up with segments for >= 2h")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="host path to /data/pyroscope")
    parser.add_argument("--max-bytes", type=int, default=4 * 1024**3)
    args = parser.parse_args()
    if args.max_bytes <= 0:
        parser.error("--max-bytes must be positive")
    failures = check(args.root, max_bytes=args.max_bytes)
    print("; ".join(failures) if failures else "Pyroscope size/compaction check passed")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
