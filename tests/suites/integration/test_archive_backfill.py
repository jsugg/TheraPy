"""The archive backfill turns pre-L9 user voice archives into exactly what was captured.

The store is built through MemoryStore's own write paths, with archives shaped
as live-sync wrote them before L9 (tests/.../test_archived_voice_is_the_captured_audio.py
and evidence/L9/red-final-on-live-sync.log): 400 ms of warm-up zeros before the
capture, and 1 s of zeros for a recovered intake. Intake PCM is released the way
completion releases it (pcm = X'').
"""

from __future__ import annotations

import base64
import json
import sqlite3
import wave
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

from tests.utils.fake_ser import ser_record
from therapy.data import DataSovereignty
from therapy.memory import MemoryStore
from therapy.memory.archive_backfill import WARM_UP_SAMPLES, main
from therapy.memory.store import _peaks_from_pcm  # pyright: ignore[reportPrivateUsage]
from therapy.perception.ser_adapter import SWITCH

RATE = 16_000
SPEECH = Path(__file__).parents[2] / "data" / "audio" / "one_sentence_16k.wav"
WARM_UP = b"\0" * (2 * WARM_UP_SAMPLES)


@pytest.fixture(autouse=True)
def enable_ser_archives(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SWITCH, "1")


def _speech() -> bytes:
    with wave.open(str(SPEECH), "rb") as source:
        assert (
            source.getnchannels(),
            source.getsampwidth(),
            source.getframerate(),
        ) == (1, 2, RATE)
        pcm = source.readframes(source.getnframes())
    assert pcm[:2] != b"\0\0"
    return pcm


def _label(milliseconds: int) -> str:
    """ui/voice-wave.js formatDuration: Math.round(seconds) as m:ss."""
    seconds = int(milliseconds / 1000 + 0.5)
    return f"{seconds // 60}:{seconds % 60:02d}"


@dataclass
class Message:
    session: str
    turn: int
    captured: bytes
    archived: bytes


@dataclass
class Store:
    root: Path
    store: MemoryStore
    messages: dict[str, Message]

    def frames(self, name: str) -> bytes:
        path = self.store.turn_audio_path(
            self.messages[name].session, self.messages[name].turn
        )
        assert path is not None
        with wave.open(str(path), "rb") as source:
            assert (
                source.getnchannels(),
                source.getsampwidth(),
                source.getframerate(),
            ) == (1, 2, RATE)
            return source.readframes(source.getnframes())

    def files(self) -> dict[str, bytes]:
        return {
            path.relative_to(self.root).as_posix(): path.read_bytes()
            for path in sorted((self.root / "audio").rglob("*"))
            if path.is_file()
        }

    def rows(self) -> list[tuple[object, ...]]:
        with closing(sqlite3.connect(self.root / "therapy-v2.db")) as connection:
            return connection.execute(
                "SELECT id, audio_path, peaks FROM turns ORDER BY id"
            ).fetchall()

    def sql(self, statement: str, *parameters: object) -> None:
        with (
            closing(sqlite3.connect(self.root / "therapy-v2.db")) as connection,
            connection,
        ):
            connection.execute(statement, parameters)


def _claimed(
    store: MemoryStore,
    session: str,
    cid: str,
    captured: bytes,
    archived: bytes,
    *,
    reading: float | None,
) -> int:
    store.accept_voice_intake(session, cid, captured, RATE, capture_generation=True)
    (intake,) = store.claim_pending_voice_intakes(
        session, claimant="test", capture_generation=True
    )
    recording = intake.emotion_recording()
    assert recording is not None
    assert intake.claim_token is not None
    write = store.add_turn_once(
        session,
        "user",
        "voice",
        "en",
        "I wanted to tell you about my week.",
        audio=archived,
        client_turn_id=cid,
        voice_intake_claim=intake.claim_token,
        emotion_recording=recording,
    )
    if reading is not None:
        bound = (
            write.emotion_anchor if write.emotion_anchor is not None else write.turn_id
        )
        assert store.add_emotion_reading(
            bound, ser_record(duration_s=reading), max_threads=1
        )
    return write.turn_id


@pytest.fixture
def old_store(tmp_path: Path) -> Store:
    root = tmp_path / "data"
    store = DataSovereignty(root).store
    speech = _speech()
    own_silence = b"\0" * 1600 + speech
    other_speech = bytes(reversed(speech[:16_000]))
    seconds = len(speech) / 2 / RATE
    messages: dict[str, Message] = {}

    def claimed(
        name: str,
        captured: bytes,
        archived: bytes,
        *,
        release: bool,
        reading: float | None = None,
    ) -> None:
        session = store.create_session()
        turn = _claimed(store, session, name, captured, archived, reading=reading)
        if release:
            Store(root, store, {}).sql(
                "UPDATE voice_intake SET state = 'completed', pcm = X'' WHERE client_turn_id = ?",
                name,
            )
        messages[name] = Message(session, turn, captured, archived)

    def unclaimed(
        name: str,
        captured: bytes,
        archived: bytes,
        *,
        client_turn_id: bool = True,
        ts: str | None = None,
    ) -> None:
        session = store.create_session()
        turn = store.add_turn_once(
            session,
            "user",
            "voice",
            "en",
            "Words from an older build.",
            audio=archived,
            client_turn_id=name if client_turn_id else None,
        ).turn_id
        if ts is not None:
            Store(root, store, {}).sql("UPDATE turns SET ts = ? WHERE id = ?", ts, turn)
        messages[name] = Message(session, turn, captured, archived)

    claimed("warm-retained", speech, WARM_UP + speech, release=False, reading=seconds)
    claimed(
        "warm-released",
        own_silence,
        WARM_UP + own_silence,
        release=True,
        reading=len(own_silence) / 2 / RATE,
    )
    trailing_zero_samples = (len(speech) - len(speech.rstrip(b"\0"))) // 2
    replayed_tail = speech[: len(speech) - 2 * trailing_zero_samples][-4000:]
    assert replayed_tail.count(0) < len(replayed_tail) // 2
    claimed("recovered", speech, replayed_tail + b"\0" * 32_000 + speech, release=True)
    claimed("live-mic-words", speech, other_speech + speech, release=True)
    claimed(
        "reading-of-old-audio",
        speech,
        WARM_UP + speech,
        release=True,
        reading=seconds + 0.4,
    )
    claimed("already-exact", speech, speech, release=True, reading=seconds)
    unclaimed("legacy-warm-up", speech, WARM_UP + speech)
    unclaimed("legacy-real-start", speech, speech)
    unclaimed("legacy-ambiguous-zeros", own_silence, WARM_UP + own_silence)
    unclaimed(
        "legacy-before-warm-up",
        speech,
        WARM_UP + speech,
        ts="2026-08-01T10:00:00+00:00",
    )
    unclaimed("live-mic-zeros", speech, WARM_UP + speech, client_turn_id=False)
    old = Store(root, store, messages)
    for name, message in messages.items():
        assert old.frames(name) == message.archived
    return old


REWRITTEN = ("warm-retained", "warm-released", "recovered", "legacy-warm-up")
UNTOUCHED = (
    "live-mic-words",
    "reading-of-old-audio",
    "already-exact",
    "legacy-real-start",
    "legacy-ambiguous-zeros",
    "legacy-before-warm-up",
    "live-mic-zeros",
)


def _run(old: Store, *args: str) -> dict[str, object]:
    report = (
        old.root.parent / f"report-{len(list(old.root.parent.glob('report-*')))}.json"
    )
    assert main(["--data-dir", str(old.root), *args, "--report", str(report)]) == 0
    return json.loads(report.read_text())


def _by_turn(report: dict[str, object]) -> dict[int, dict[str, object]]:
    return {message["turn_id"]: message for message in report["messages"]}  # type: ignore[index, union-attr]


def _apply(old: Store, backup: str = "backup") -> dict[str, object]:
    return _run(old, "--apply", "--backup", str(old.root.parent / backup))


def test_apply_makes_each_archive_exactly_the_captured_audio(old_store: Store) -> None:
    _apply(old_store)
    for name in REWRITTEN:
        message = old_store.messages[name]
        frames = old_store.frames(name)
        assert frames == message.captured, (
            f"{name}: archived {len(frames)} bytes, captured {len(message.captured)}; "
            f"leading zeros {len(frames) - len(frames.lstrip(b'\0'))} vs "
            f"{len(message.captured) - len(message.captured.lstrip(b'\0'))}"
        )


def test_durations_labels_peaks_and_export_follow_the_new_archive(
    old_store: Store,
) -> None:
    store = old_store.store
    before = {
        name: store.turn_audio_duration_ms(m.session, m.turn)
        for name, m in old_store.messages.items()
    }
    _apply(old_store)
    for name in REWRITTEN:
        message = old_store.messages[name]
        captured_ms = len(message.captured) // 2 * 1000 // RATE
        (row,) = [
            t
            for t in store.session_transcript(message.session)
            if t["id"] == message.turn
        ]
        assert row["audio_duration_ms"] == captured_ms, f"{name}: was {before[name]} ms"
        assert (
            store.turn_audio_duration_ms(message.session, message.turn) == captured_ms
        )
        assert _label(captured_ms) != _label(before[name] or 0), (
            "fixture must show the label moving"
        )
        assert _label(row["audio_duration_ms"]) == _label(captured_ms)  # type: ignore[arg-type]
        assert row["peaks"] == _peaks_from_pcm(message.captured)
    snapshot = DataSovereignty(old_store.root).export_snapshot()
    files = cast(list[dict[str, str]], snapshot["files"])
    exported = {
        item["path"]: base64.b64decode(item["content_base64"]) for item in files
    }
    for name in REWRITTEN:
        path = store.turn_audio_path(
            old_store.messages[name].session, old_store.messages[name].turn
        )
        assert path is not None
        assert (
            exported[path.relative_to(old_store.root).as_posix()] == path.read_bytes()
        )
    assert {p for p in exported if p.startswith("audio/")} == set(old_store.files())


def test_emotion_readings_are_kept_with_matching_audio_or_the_message_is_reported(
    old_store: Store,
) -> None:
    store = old_store.store
    readings = {
        name: store.emotion_readings(m.turn) for name, m in old_store.messages.items()
    }
    report = _by_turn(_apply(old_store))
    for name in ("warm-retained", "warm-released"):
        message = old_store.messages[name]
        (reading,) = store.emotion_readings(message.turn)
        assert reading == readings[name][0]
        audio = cast(dict[str, dict[str, float]], reading["record"])["audio"]
        assert audio["duration_s"] * RATE == len(old_store.frames(name)) // 2
    stale = old_store.messages["reading-of-old-audio"]
    assert old_store.frames("reading-of-old-audio") == stale.archived
    assert store.emotion_readings(stale.turn) == readings["reading-of-old-audio"]
    entry = report[stale.turn]
    assert entry["action"] == "skip"
    assert "emotion reading" in str(entry["reason"])


def test_a_second_run_changes_nothing(old_store: Store) -> None:
    _apply(old_store)
    files, rows = old_store.files(), old_store.rows()
    again = _apply(old_store, "backup-2")
    assert again["totals"]["rewrite"] == 0  # type: ignore[index]
    assert (old_store.files(), old_store.rows()) == (files, rows)
    assert (
        json.loads((old_store.root.parent / "backup-2" / "manifest.json").read_text())[
            "entries"
        ]
        == []
    )


def test_restore_brings_back_the_exact_original_files_and_rows(
    old_store: Store,
) -> None:
    files, rows = old_store.files(), old_store.rows()
    _apply(old_store)
    assert old_store.files() != files
    _run(old_store, "--restore", str(old_store.root.parent / "backup"))
    assert old_store.rows() == rows
    assert old_store.files() == files
    restored = _run(old_store, "--restore", str(old_store.root.parent / "backup"))
    assert {m["outcome"] for m in restored["messages"]} == {"already restored"}  # type: ignore[union-attr, index]
    assert (old_store.files(), old_store.rows()) == (files, rows)


def test_real_audio_and_unprovable_zeros_are_untouched_and_reported(
    old_store: Store,
) -> None:
    def archive(name: str) -> tuple[Path | None, bytes]:
        message = old_store.messages[name]
        path = old_store.store.turn_audio_path(message.session, message.turn)
        return path, path.read_bytes() if path is not None else b""

    before = {name: archive(name) for name in UNTOUCHED}
    report = _by_turn(_apply(old_store))
    for name in UNTOUCHED:
        message = old_store.messages[name]
        assert archive(name) == before[name], f"{name} was rewritten"
        entry = report[message.turn]
        assert entry["action"] in ("skip", "unchanged"), name
        assert entry["reason"], name
        assert entry["after_ms"] == entry["before_ms"]
        assert entry["stripped_bytes"] == 0
    assert report[old_store.messages["legacy-real-start"].turn]["action"] == "unchanged"
    assert report[old_store.messages["live-mic-words"].turn]["action"] == "skip"


def test_dry_run_writes_nothing_and_reports_each_message(old_store: Store) -> None:
    files, rows = old_store.files(), old_store.rows()
    report = _run(old_store)
    assert (old_store.files(), old_store.rows()) == (files, rows)
    assert report["mode"] == "dry-run"
    by_turn = _by_turn(report)
    assert set(by_turn) == {m.turn for m in old_store.messages.values()}
    for name in REWRITTEN:
        message = old_store.messages[name]
        entry = by_turn[message.turn]
        assert entry["action"] == "rewrite"
        assert entry["stripped_bytes"] == len(message.archived) - len(message.captured)
        assert entry["after_ms"] == len(message.captured) // 2 * 1000 // RATE
        assert entry["before_ms"] == len(message.archived) // 2 * 1000 // RATE
    assert "about my week" not in json.dumps(report)
