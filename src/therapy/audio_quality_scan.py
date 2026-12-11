"""Scan an audio archive with `python -m therapy.audio_quality_scan DIRECTORY`."""

from __future__ import annotations

import argparse
import json
import wave
from datetime import UTC, datetime
from pathlib import Path

from therapy.audio_quality import analyze_wav


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "files", type=Path, nargs="*", help="optional paths relative to the directory"
    )
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not directory.is_dir():
        parser.error("directory must be an audio archive directory")
    paths = args.files or sorted(
        path.relative_to(directory) for path in directory.rglob("*.wav")
    )
    recordings = affected = errors = silence = splices = grid_steps = flat_pauses = 0
    duration_ms = 0.0
    first_affected: str | None = None
    for relative in paths:
        path = directory / relative
        if not path.resolve().is_relative_to(directory):
            parser.error("files must be inside the audio archive directory")
        try:
            modified_at = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
            result = analyze_wav(path)
        except (EOFError, OSError, ValueError, wave.Error) as error:
            print(
                json.dumps({"file": relative.as_posix(), "error": type(error).__name__})
            )
            errors += 1
            continue
        print(
            json.dumps(
                {
                    "file": relative.as_posix(),
                    "modified_at": modified_at,
                    **result.summary(),
                }
            )
        )
        recordings += 1
        silence += result.silence_count
        splices += result.splice_count
        duration_ms += result.duration_ms
        grid_steps += result.grid_step_count
        flat_pauses += result.flat_pause_count
        if result.silence_count or result.grid_step_count:
            affected += 1
            if first_affected is None or modified_at < first_affected:
                first_affected = modified_at
    print(
        json.dumps(
            {
                "recordings": recordings,
                "affected_recordings": affected,
                "first_affected_modified_at": first_affected,
                "errors": errors,
                "duration_ms": duration_ms,
                "silence_count": silence,
                "splice_count": splices,
                "grid_step_count": grid_steps,
                "flat_pause_count": flat_pauses,
            }
        )
    )
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
