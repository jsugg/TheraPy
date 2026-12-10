"""Rewrite user voice archives stored before L9 so each holds exactly what was captured.

Before L9 every archive of a held replay began with 400 ms of warm-up zeros plus
recogniser pre-roll (about 1 s more for a recovered intake). This tool decides per
message from evidence, and never strips audio it cannot prove was inserted:

- The intake row survives (with or without its PCM): the archive must end with
  bytes whose sha256 is the intake's, and what precedes them must be zeros, or a
  replayed tail of the same capture followed by zeros. The archive becomes those
  bytes. With the PCM still retained, an archive that lacks the capture's start
  is restored to the whole capture.
- No intake row: only a held replay (client turn id) from the warm-up era whose
  leading run of exact zeros is exactly the 400 ms warm-up is stripped.

Emotion readings are bound to the intake's sha256 (`EmotionRecording`). A message
with readings is rewritten only when the new bytes are the intake's and every
reading's `audio.duration_s` is the capture's; otherwise it is left and reported.

    python -m therapy.memory.archive_backfill --data-dir /data [--report FILE]
    python -m therapy.memory.archive_backfill --data-dir /data --apply --backup DIR
    python -m therapy.memory.archive_backfill --data-dir /data --restore DIR

Dry run is the default. The report never contains transcript text.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sqlite3
import sys
import uuid
import wave
from array import array
from collections.abc import Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from io import BufferedReader
from pathlib import Path
from typing import Final, cast

from therapy.database import DATABASE_NAME, owner_generation

# The store's own peak and duration readers, so the rewrite matches what it would have written.
from therapy.memory.store import (
    EMOTION_READINGS,
    _pcm_wav_duration,  # pyright: ignore[reportPrivateUsage]
    _peaks_from_pcm,  # pyright: ignore[reportPrivateUsage]
)

WARM_UP_RATE: Final = 16_000
WARM_UP_SAMPLES: Final = 400 * WARM_UP_RATE // 1_000
#: 7205fbfd8 added the warm-up; no archive written before this can hold it.
WARM_UP_SINCE: Final = "2026-08-25"
MANIFEST: Final = "manifest.json"
APPLIED: Final = "applied.jsonl"
_IN_FLIGHT: Final = ("pending_transcription", "transcribing")


@dataclass
class Decision:
    turn_id: int
    session_id: str
    ts: str
    audio_path: str
    action: str  # rewrite | unchanged | skip
    reason: str
    evidence: str = ""
    before_ms: int | None = None
    after_ms: int | None = None
    stripped_bytes: int = 0
    readings: int = 0
    new_pcm: bytes | None = field(default=None, repr=False)
    sample_rate: int = 0

    def row(self) -> dict[str, object]:
        data = asdict(self)
        data.pop("new_pcm")
        return data


def _leading_zero_samples(pcm: bytes) -> int:
    return (len(pcm) - len(pcm.lstrip(b"\0"))) // 2


def _without_trailing_zero_samples(pcm: bytes) -> bytes:
    zero_samples = (len(pcm) - len(pcm.rstrip(b"\0"))) // 2
    return pcm[: len(pcm) - 2 * zero_samples]


def _duration_ms(samples: int, rate: int) -> int:
    return samples * 1000 // rate


def _read_pcm_wav(payload: bytes) -> tuple[bytes, int] | None:
    try:
        with wave.open(io.BytesIO(payload), "rb") as source:
            if (
                source.getnchannels() != 1
                or source.getsampwidth() != 2
                or source.getcomptype() != "NONE"
            ):
                return None
            return source.readframes(source.getnframes()), source.getframerate()
    except (wave.Error, EOFError):
        return None


def wav_bytes(pcm: bytes, rate: int) -> bytes:
    """The archive exactly as `memory.store._prepare_wav` writes it."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(pcm)
    return buffer.getvalue()


def _label_ms(payload: bytes) -> int | None:
    return _pcm_wav_duration(cast(BufferedReader, io.BytesIO(payload)), len(payload))


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _readings_disagree(
    records: Sequence[str], sample_count: int, rate: int
) -> str | None:
    for raw in records:
        try:
            record: object = json.loads(raw)
        except ValueError:
            return "an emotion reading is not readable JSON"
        audio = (
            cast(dict[str, object], record).get("audio")
            if isinstance(record, dict)
            else None
        )
        if not isinstance(audio, dict):
            audio = {}
        duration = cast(dict[str, object], audio).get("duration_s")
        reading_rate = cast(dict[str, object], audio).get("input_sample_rate_hz")
        if not isinstance(duration, (int, float)) or reading_rate != rate:
            return "an emotion reading has no audio duration and rate to check against the capture"
        if abs(duration * rate - sample_count) > 1:
            return (
                f"an emotion reading describes {duration:.3f} s, not the captured "
                f"{sample_count / rate:.3f} s"
            )
    return None


def _from_intake(
    decision: Decision, archive: bytes, rate: int, intake: sqlite3.Row
) -> None:
    if intake["state"] in _IN_FLIGHT:
        decision.action, decision.reason = "skip", f"intake is still {intake['state']}"
        return
    if rate != intake["sample_rate"]:
        decision.action, decision.reason = (
            "skip",
            "archive rate differs from the intake's",
        )
        return
    size = 2 * cast(int, intake["sample_count"])
    digest = cast(str, intake["sha256"])
    retained = cast(bytes | None, intake["pcm"]) or None
    if retained is not None and (len(retained) != size or _sha256(retained) != digest):
        decision.action, decision.reason = (
            "skip",
            "retained intake PCM does not match its own sha256",
        )
        return
    source = (
        "retained intake PCM"
        if retained is not None
        else "intake sha256 (PCM released)"
    )
    if len(archive) < size:
        if (
            retained is not None
            and retained.endswith(archive)
            and len(archive) % 2 == 0
        ):
            decision.action, decision.reason = (
                "rewrite",
                "archive lacked the start of the capture",
            )
            decision.evidence, decision.new_pcm = source, retained
        else:
            decision.action = "skip"
            decision.reason = "archive is shorter than the capture and is not its tail"
        return
    captured = archive[len(archive) - size :]
    if _sha256(captured) != digest:
        decision.action, decision.reason = (
            "skip",
            "archive does not end with the captured recording",
        )
        return
    before = archive[: len(archive) - size]
    if not before:
        decision.action, decision.reason = (
            "unchanged",
            "archive is already the captured recording",
        )
        decision.evidence = source
        return
    if not before.strip(b"\0"):
        decision.reason = "inserted zeros before the captured recording"
    else:
        replayed = _without_trailing_zero_samples(before)
        if len(replayed) % 2 or not _without_trailing_zero_samples(captured).endswith(
            replayed
        ):
            samples = array("h", before[: len(before) - len(before) % 2])
            if sys.byteorder == "big":
                samples.byteswap()
            peak = max(abs(sample) for sample in samples)
            decision.action = "skip"
            decision.reason = (
                "non-zero audio before the captured recording that is not a replay of it"
                f" (peak {peak})"
            )
            return
        decision.reason = (
            "replayed tail and zeros before the captured recording (recovered intake)"
        )
    decision.action, decision.evidence, decision.new_pcm = "rewrite", source, captured


def _without_intake(
    decision: Decision, archive: bytes, rate: int, client_turn_id: str | None
) -> None:
    zeros = _leading_zero_samples(archive)
    if zeros == 0:
        decision.action, decision.reason = "unchanged", "no intake; starts with audio"
        return
    decision.action = "skip"
    if rate != WARM_UP_RATE:
        decision.reason = "no intake; leading zeros at a rate the warm-up never used"
    elif decision.ts < WARM_UP_SINCE:
        decision.reason = "no intake; leading zeros predate the warm-up"
    elif client_turn_id is None:
        decision.reason = "no intake and no client turn id: not a held replay"
    elif zeros != WARM_UP_SAMPLES:
        decision.reason = f"no intake; {_duration_ms(zeros, rate)} ms of leading zeros is not the 400 ms warm-up"
    elif decision.readings:
        decision.reason = "no intake to bind the emotion readings to new audio"
    else:
        decision.action = "rewrite"
        decision.reason = "warm-up pattern: exactly 400 ms of zeros, then audio"
        decision.evidence = "leading zero run"
        decision.new_pcm = archive[2 * WARM_UP_SAMPLES :]


def _resolve(data_dir: Path, relative: str) -> Path | None:
    path = (data_dir / relative).resolve()
    return path if path.is_relative_to((data_dir / "audio").resolve()) else None


def scan(connection: sqlite3.Connection, data_dir: Path) -> list[Decision]:
    """Decide every stored user voice message; writes nothing."""
    has_readings = (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (EMOTION_READINGS,),
        ).fetchone()
        is not None
    )
    shared = {
        row[0]
        for row in connection.execute(
            "SELECT audio_path FROM turns WHERE audio_path IS NOT NULL GROUP BY audio_path HAVING COUNT(*) > 1"
        )
    }
    decisions: list[Decision] = []
    rows = connection.execute(
        "SELECT id, session_id, ts, client_turn_id, audio_path FROM turns"
        " WHERE role = 'user' AND modality = 'voice' AND audio_path IS NOT NULL ORDER BY id"
    ).fetchall()
    for row in rows:
        decision = Decision(
            row["id"], row["session_id"], row["ts"], row["audio_path"], "skip", ""
        )
        records = (
            [
                cast(str, reading[0])
                for reading in connection.execute(
                    f"SELECT record FROM {EMOTION_READINGS} WHERE turn_id = ? ORDER BY id",  # noqa: S608 - fixed table name
                    (row["id"],),
                )
            ]
            if has_readings
            else []
        )
        decision.readings = len(records)
        decisions.append(decision)
        path = _resolve(data_dir, row["audio_path"])
        if row["audio_path"] in shared:
            decision.reason = "archive file is shared by several turns"
            continue
        try:
            payload = path.read_bytes() if path is not None else None
        except OSError:
            payload = None
        if payload is None:
            decision.reason = "archive file is missing or outside the audio directory"
            continue
        decision.before_ms = _label_ms(payload)
        parsed = _read_pcm_wav(payload)
        if parsed is None:
            decision.reason = "archive is not 16-bit mono PCM WAV"
            continue
        archive, rate = parsed
        decision.sample_rate = rate
        intake = (
            connection.execute(
                "SELECT session_id, pcm, sample_rate, sample_count, sha256, state FROM voice_intake"
                " WHERE client_turn_id = ?",
                (row["client_turn_id"],),
            ).fetchone()
            if row["client_turn_id"] is not None
            else None
        )
        if intake is not None and intake["session_id"] != row["session_id"]:
            decision.reason = (
                "intake with this client turn id belongs to another session"
            )
            continue
        if intake is not None:
            _from_intake(decision, archive, rate, intake)
            if decision.action == "rewrite" and records:
                problem = _readings_disagree(
                    records, cast(int, intake["sample_count"]), rate
                )
                if problem is not None:
                    decision.action, decision.reason, decision.new_pcm = (
                        "skip",
                        problem,
                        None,
                    )
                else:
                    decision.evidence += (
                        "; readings bound to the intake sha256, durations match"
                    )
        else:
            _without_intake(decision, archive, rate, row["client_turn_id"])
        if decision.action == "rewrite" and decision.new_pcm is not None:
            decision.stripped_bytes = len(archive) - len(decision.new_pcm)
            decision.after_ms = _label_ms(wav_bytes(decision.new_pcm, rate))
        else:
            decision.new_pcm = None
            decision.after_ms = decision.before_ms
    return decisions


def report(
    decisions: Sequence[Decision], mode: str, data_dir: Path
) -> dict[str, object]:
    totals = {action: 0 for action in ("rewrite", "unchanged", "skip")}
    for decision in decisions:
        totals[decision.action] += 1
    return {
        "mode": mode,
        "data_dir": str(data_dir),
        "generated_at": datetime.now(UTC).isoformat(),
        "totals": totals,
        "stripped_bytes": sum(
            d.stripped_bytes for d in decisions if d.action == "rewrite"
        ),
        "messages": [decision.row() for decision in decisions],
    }


@contextmanager
def _connect(data_dir: Path) -> Generator[sqlite3.Connection]:
    database = data_dir / DATABASE_NAME
    if not database.is_file():
        raise SystemExit(f"no database at {database}")
    with closing(
        sqlite3.connect(database, timeout=30, isolation_level=None)
    ) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA synchronous = FULL")
        yield connection


def _refuse_during_data_operation(connection: sqlite3.Connection) -> None:
    if (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'data_control'"
        ).fetchone()
        is None
    ):
        return
    row = connection.execute(
        "SELECT active_operation FROM data_control WHERE id = 1"
    ).fetchone()
    if row is not None and row[0] is not None:
        raise SystemExit(
            "a data operation (export, restore or erase) is in progress; try again later"
        )


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_durably(path: Path, payload: bytes, *, exclusive: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as target:
            target.write(payload)
            target.flush()
            os.fsync(target.fileno())
        if exclusive:
            os.link(temporary, path)
            temporary.unlink()
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    _fsync_directory(path.parent)


def _append_line(path: Path, entry: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry) + "\n")
        log.flush()
        os.fsync(log.fileno())


def apply(data_dir: Path, backup: Path) -> dict[str, object]:
    """Back up every file and row a rewrite changes, then rewrite. Re-running is a no-op."""
    if backup.exists() and any(backup.iterdir()):
        raise SystemExit(f"backup directory {backup} is not empty")
    with _connect(data_dir) as connection:
        _refuse_during_data_operation(connection)
        decisions = scan(connection, data_dir)
        generation = owner_generation(connection)
        planned: list[tuple[Decision, dict[str, object], bytes]] = []
        for decision in decisions:
            if decision.action != "rewrite" or decision.new_pcm is None:
                continue
            old = (data_dir / decision.audio_path).read_bytes()
            peaks = connection.execute(
                "SELECT peaks FROM turns WHERE id = ?", (decision.turn_id,)
            ).fetchone()[0]
            new = wav_bytes(decision.new_pcm, decision.sample_rate)
            new_path = (
                Path("audio")
                / decision.session_id
                / f"{decision.turn_id}.{uuid.uuid4().hex}.wav"
            ).as_posix()
            entry: dict[str, object] = {
                "turn_id": decision.turn_id,
                "session_id": decision.session_id,
                "old_audio_path": decision.audio_path,
                "old_peaks": peaks,
                "old_sha256": _sha256(old),
                "backup_file": f"files/{decision.audio_path}",
                "new_audio_path": new_path,
                "new_peaks": _peaks_from_pcm(decision.new_pcm),
                "new_sha256": _sha256(new),
                "reason": decision.reason,
            }
            _write_durably(backup / cast(str, entry["backup_file"]), old)
            if (
                _sha256((backup / cast(str, entry["backup_file"])).read_bytes())
                != entry["old_sha256"]
            ):
                raise SystemExit(
                    f"backup of turn {decision.turn_id} does not read back"
                )
            planned.append((decision, entry, new))
        backup.mkdir(parents=True, exist_ok=True)
        _write_durably(
            backup / MANIFEST,
            json.dumps(
                {
                    "version": 1,
                    "created_at": datetime.now(UTC).isoformat(),
                    "data_dir": str(data_dir),
                    "owner_generation": generation,
                    "entries": [entry for _, entry, _ in planned],
                },
                indent=1,
            ).encode(),
        )
        for decision, entry, new in planned:
            target = data_dir / cast(str, entry["new_audio_path"])
            _write_durably(target, new)
            connection.execute("BEGIN IMMEDIATE")
            try:
                changed = connection.execute(
                    "UPDATE turns SET audio_path = ?, peaks = ?"
                    " WHERE id = ? AND session_id = ? AND audio_path = ?",
                    (
                        entry["new_audio_path"],
                        entry["new_peaks"],
                        decision.turn_id,
                        decision.session_id,
                        decision.audio_path,
                    ),
                ).rowcount
                if changed == 1 and owner_generation(connection) == generation:
                    connection.execute("COMMIT")
                else:
                    connection.execute("ROLLBACK")
                    changed = 0
            except BaseException:
                connection.execute("ROLLBACK")
                target.unlink(missing_ok=True)
                raise
            if changed != 1:
                target.unlink(missing_ok=True)
                decision.action, decision.reason = (
                    "skip",
                    "turn changed while the backfill ran",
                )
                decision.after_ms, decision.stripped_bytes = decision.before_ms, 0
                continue
            (data_dir / decision.audio_path).unlink(missing_ok=True)
            _append_line(backup / APPLIED, {"turn_id": decision.turn_id})
    return report(decisions, "apply", data_dir)


def restore(data_dir: Path, backup: Path) -> dict[str, object]:
    """Put back the exact original files and rows an apply changed."""
    manifest = json.loads((backup / MANIFEST).read_text())
    outcomes: list[dict[str, object]] = []
    with _connect(data_dir) as connection:
        _refuse_during_data_operation(connection)
        if owner_generation(connection) != manifest["owner_generation"]:
            raise SystemExit(
                "the owner's data was restored since this apply; refusing to restore over it"
            )
        for entry in manifest["entries"]:
            turn_id = cast(int, entry["turn_id"])
            old_path, new_path = (
                cast(str, entry["old_audio_path"]),
                cast(str, entry["new_audio_path"]),
            )
            original = (backup / cast(str, entry["backup_file"])).read_bytes()
            if _sha256(original) != entry["old_sha256"]:
                outcomes.append(
                    {
                        "turn_id": turn_id,
                        "outcome": "skip",
                        "reason": "backup file is damaged",
                    }
                )
                continue
            row = connection.execute(
                "SELECT audio_path FROM turns WHERE id = ? AND session_id = ?",
                (turn_id, entry["session_id"]),
            ).fetchone()
            if row is None or row[0] not in (old_path, new_path):
                outcomes.append(
                    {
                        "turn_id": turn_id,
                        "outcome": "skip",
                        "reason": "turn is gone or changed since",
                    }
                )
                continue
            old_file = data_dir / old_path
            if (
                not old_file.is_file()
                or _sha256(old_file.read_bytes()) != entry["old_sha256"]
            ):
                _write_durably(old_file, original, exclusive=False)
            if row[0] == new_path:
                connection.execute("BEGIN IMMEDIATE")
                changed = connection.execute(
                    "UPDATE turns SET audio_path = ?, peaks = ? WHERE id = ? AND audio_path = ?",
                    (old_path, entry["old_peaks"], turn_id, new_path),
                ).rowcount
                connection.execute("COMMIT" if changed == 1 else "ROLLBACK")
                outcome = "restored" if changed == 1 else "skip"
            else:
                outcome = "already restored"
            if outcome != "skip":
                still_used = connection.execute(
                    "SELECT 1 FROM turns WHERE audio_path = ?", (new_path,)
                ).fetchone()
                if still_used is None:
                    (data_dir / new_path).unlink(missing_ok=True)
            outcomes.append({"turn_id": turn_id, "outcome": outcome})
    return {"mode": "restore", "backup": str(backup), "messages": outcomes}


def _summary(result: dict[str, object]) -> str:
    if result["mode"] == "restore":
        messages = cast(list[dict[str, object]], result["messages"])
        counts: dict[str, int] = {}
        for message in messages:
            counts[cast(str, message["outcome"])] = (
                counts.get(cast(str, message["outcome"]), 0) + 1
            )
        return f"restore: {counts}"
    lines = [
        f"{result['mode']}: {result['totals']}, stripped {result['stripped_bytes']} bytes"
    ]
    for message in cast(list[dict[str, object]], result["messages"]):
        if message["action"] != "unchanged":
            lines.append(
                f"  turn {message['turn_id']} {message['action']}: {message['before_ms']} -> "
                f"{message['after_ms']} ms, {message['stripped_bytes']} bytes; {message['reason']}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="the default")
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--restore", type=Path, metavar="DIR")
    parser.add_argument(
        "--backup", type=Path, metavar="DIR", help="required with --apply"
    )
    parser.add_argument(
        "--report", type=Path, metavar="FILE", help="write the JSON report here"
    )
    args = parser.parse_args(argv)
    data_dir = args.data_dir.resolve()
    if args.apply:
        if args.backup is None:
            parser.error("--apply needs --backup DIR")
        result = apply(data_dir, args.backup.resolve())
    elif args.restore is not None:
        result = restore(data_dir, args.restore.resolve())
    else:
        with _connect(data_dir) as connection:
            result = report(scan(connection, data_dir), "dry-run", data_dir)
    if args.report is not None:
        _write_durably(
            args.report, json.dumps(result, indent=1).encode(), exclusive=False
        )
    print(_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
