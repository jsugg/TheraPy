import asyncio
import base64
import json
import sqlite3
import threading
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest

from therapy.memory import MemoryStore
from therapy.memory.store import (
    AnswerMembershipConflict,
    StoredClientTurn,
    resume_window_secs,
)
from therapy.memory.summarizer import LLMSummarizer, render_transcript
from therapy.voice.protocol import SESSION_STATE_LIMIT


def test_client_turn_delivery_is_durable_and_lookup_is_null_safe(
    tmp_path: Path,
) -> None:
    """Client turn ids are stored with their turn and found after cache loss."""
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id,
        "user",
        "voice",
        "en",
        "Delivered once.",
        client_turn_id="client-turn-1",
    )
    store.add_turn(session_id, "assistant", "text", "en", "No client id.")
    replayed_turn_id = store.add_turn(
        session_id,
        "user",
        "voice",
        "en",
        "A replay must not replace the original.",
        audio=b"\x01\x00",
        client_turn_id="client-turn-1",
    )

    with sqlite3.connect(tmp_path / "therapy-v2.db") as connection:
        persisted = connection.execute(
            "SELECT client_turn_id, text, audio_path FROM turns WHERE id = ?",
            (turn_id,),
        ).fetchone()
        turn_count = connection.execute("SELECT COUNT(*) FROM turns").fetchone()

    assert isinstance(turn_id, int)
    assert replayed_turn_id == turn_id
    assert persisted == ("client-turn-1", "Delivered once.", None)
    assert turn_count == (2,)
    assert store.client_turn_delivered("client-turn-1")
    assert not store.client_turn_delivered("absent-turn")
    assert not store.client_turn_delivered(None)
    assert store.stored_client_turn("client-turn-1") == StoredClientTurn(
        session_id=session_id,
        text="Delivered once.",
        language="en",
    )
    assert store.stored_client_turn("absent-turn") is None


def test_concurrent_client_turn_writes_insert_once_without_rewriting_side_effects(
    tmp_path: Path,
) -> None:
    stores = (MemoryStore(tmp_path), MemoryStore(tmp_path))
    session_id = stores[0].create_session()
    barrier = threading.Barrier(len(stores))
    attempts = (
        (stores[0], "First contender.", b"\x01\x00" * 4),
        (stores[1], "Second contender.", b"\x02\x00" * 4),
    )

    def persist(
        store: MemoryStore, text: str, audio: bytes
    ) -> tuple[str, bytes, bool, int]:
        barrier.wait()
        result = store.add_turn_once(
            session_id,
            "user",
            "voice",
            "en",
            text,
            audio=audio,
            client_turn_id="shared-client-turn",
        )
        return text, audio, result.inserted, result.turn_id

    with ThreadPoolExecutor(max_workers=len(stores)) as executor:
        futures = [executor.submit(persist, *attempt) for attempt in attempts]
        results = [future.result() for future in futures]

    inserted = [result for result in results if result[2]]
    assert len(inserted) == 1
    assert len({result[3] for result in results}) == 1
    turns = stores[0].session_turns(session_id)
    assert len(turns) == 1
    assert turns[0]["text"] == inserted[0][0]
    assert stores[0].sessions()[0]["title"] == inserted[0][0]
    wav_path = tmp_path / str(turns[0]["audio_path"])
    with wave.open(str(wav_path), "rb") as wav_file:
        assert wav_file.readframes(4) == inserted[0][1]


def test_null_client_turn_ids_continue_to_insert_independent_turns(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()

    first = store.add_turn_once(session_id, "user", "voice", "en", "First.")
    second = store.add_turn_once(session_id, "user", "voice", "en", "Second.")

    assert first.inserted
    assert second.inserted
    assert first.turn_id != second.turn_id
    assert len(store.session_turns(session_id)) == 2


def test_session_lifecycle(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    first_session = store.create_session()
    user_turn_id = store.add_turn(
        first_session,
        "user",
        "voice",
        "es",
        "Hoy fue difícil.",
    )
    assistant_turn_id = store.add_turn(
        first_session,
        "assistant",
        "text",
        "en",
        "That sounds heavy.",
    )
    store.end_session(first_session, "The user said the day was difficult.")
    second_session = store.create_session()

    sessions = store.sessions()
    assert [session["id"] for session in sessions] == [second_session, first_session]
    assert sessions[1]["summary"] == "The user said the day was difficult."
    assert sessions[1]["ended_at"] is not None

    turns = store.session_turns(first_session)
    assert [turn["id"] for turn in turns] == [user_turn_id, assistant_turn_id]
    assert turns[0]["role"] == "user"
    assert turns[0]["modality"] == "voice"
    assert turns[0]["language"] == "es"
    assert turns[1]["role"] == "assistant"
    assert turns[1]["text"] == "That sounds heavy."


def test_ensure_session_is_idempotent_and_validates_canonical_id(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = "0123456789abcdef0123456789abcdef"

    assert store.ensure_session(session_id) is True
    assert store.ensure_session(session_id) is False
    assert [session["id"] for session in store.sessions()] == [session_id]

    with pytest.raises(ValueError, match="canonical UUID hex"):
        store.ensure_session("01234567-89ab-cdef-0123-456789abcdef")


def test_a_session_keeps_the_persona_it_started_with(tmp_path: Path) -> None:
    """A persona is bound when the conversation opens and never rewritten.

    The persona is the conversation's identity, not a live setting. Every turn
    re-enters the same session by ensuring its id, and a client that has since
    moved the picker must not carry a different character back into a
    conversation that already has one. The session that opened as Alder is
    answered as Alder to its last turn.
    """
    store = MemoryStore(tmp_path)
    session_id = store.create_session(persona="alder")

    # A later turn re-ensures the same id with the picker now on Luna. INSERT
    # OR IGNORE is what makes re-entry a no-op; the first persona stands.
    store.ensure_session(session_id, persona="luna")

    assert store.session_persona(session_id) == "alder"
    row = next(session for session in store.sessions() if session["id"] == session_id)
    assert row["persona"] == "alder"


def test_a_session_without_a_persona_reads_as_the_default(tmp_path: Path) -> None:
    """No persona is Luna, and the retired portrait name still resolves.

    A session from before personas existed carries none at all, and a stored
    `rowan` predates the rename to `alder` — both have to read as a real
    persona, because the prompt and the voice are built from whatever this
    returns and neither can be handed a null or a dead id.
    """
    store = MemoryStore(tmp_path)
    plain = store.create_session()
    aliased = store.create_session(persona="rowan")

    assert store.session_persona(plain) == "luna"
    assert store.session_persona(aliased) == "alder"


def test_resume_candidate_excludes_finalized_session(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "Hello.")
    store.end_session(session_id)

    assert store.resume_candidate(900.0) is None


def test_resume_candidate_returns_none_when_stale(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "Hello.")
    store.end_session(session_id)

    assert (
        store.resume_candidate(900.0, now=datetime.now(UTC) + timedelta(hours=2))
        is None
    )


def test_resume_candidate_uses_last_turn_for_unfinalized_session(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    stale_started_at = (datetime.now(UTC) - timedelta(hours=2)).isoformat(
        timespec="microseconds"
    )
    with sqlite3.connect(tmp_path / "therapy-v2.db") as connection:
        with connection:
            connection.execute(
                "UPDATE sessions SET started_at = ? WHERE id = ?",
                (stale_started_at, session_id),
            )
    store.add_turn(session_id, "user", "text", "en", "Still here.")
    last_turn = store.session_turns(session_id)[-1]
    now = datetime.fromisoformat(str(last_turn["ts"])) + timedelta(minutes=5)

    assert store.resume_candidate(900.0, now=now) == session_id


def test_resume_candidate_empty_store_returns_none(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)

    assert store.resume_candidate(900.0) is None


def test_resume_candidate_zero_window_returns_none_for_fresh_session(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    store.create_session()

    assert store.resume_candidate(0.0) is None


def test_resume_candidate_ignores_empty_session(tmp_path: Path) -> None:
    # A connectivity probe (netcheck), or a connect that dropped before the
    # user said anything, creates a session with no turns. It is not a
    # conversation to resume — offering it put a "Resume conversation" button
    # in front of the user with nothing behind it (field test 2026-07-11).
    store = MemoryStore(tmp_path)
    store.create_session()  # no turns

    assert store.resume_candidate(900.0) is None


def test_resume_candidate_skips_empty_session_for_the_real_one(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    real = store.create_session()
    store.add_turn(real, "user", "text", "en", "Hello.")
    store.create_session()  # a newer empty probe must not hide the real one

    assert store.resume_candidate(900.0) == real


def test_resume_candidate_returns_a_newer_session_holding_only_an_accepted_recording(
    tmp_path: Path,
) -> None:
    # "New" leaves the conversation it left unfinalized for a while. A reload
    # right after the first recording in the new one is accepted, but before
    # its words land, must resume the new one — or arrival opens the old
    # conversation and the message just sent is nowhere on screen.
    store = MemoryStore(tmp_path)
    older = store.create_session()
    store.add_turn(older, "user", "text", "en", "Hello.")
    newer = uuid.uuid4().hex
    store.accept_voice_intake(newer, "accepted-voice-turn", b"\x01\x00" * 8, 16_000)

    assert store.resume_candidate(900.0) == newer


@pytest.mark.parametrize(
    ("terminal_state", "legacy_pcm_loss", "resumes_newer"),
    [
        pytest.param("unheard", False, False, id="unheard"),
        pytest.param("failed", True, False, id="legacy-failed-without-pcm"),
        pytest.param("failed", False, True, id="retryable-failed-with-pcm"),
    ],
)
def test_resume_candidate_distinguishes_retryable_recordings_from_empty_shells(
    terminal_state: Literal["unheard", "failed"],
    legacy_pcm_loss: bool,
    resumes_newer: bool,
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    real = store.create_session()
    store.add_turn(real, "user", "text", "en", "Hello.")
    shell = uuid.uuid4().hex
    store.accept_voice_intake(shell, "lost-voice-turn", b"\x01\x00" * 8, 16_000)
    [claim] = store.claim_pending_voice_intakes(shell, claimant="test")
    assert store.finish_voice_intake(
        claim.client_turn_id, terminal_state, claim_token=claim.claim_token or ""
    )
    if legacy_pcm_loss:
        # Older terminal writes erased PCM; those rows cannot be retried.
        with sqlite3.connect(tmp_path / "therapy-v2.db") as connection:
            connection.execute(
                "UPDATE voice_intake SET pcm = X'' WHERE client_turn_id = ?",
                (claim.client_turn_id,),
            )

    assert store.resume_candidate(900.0) == (shell if resumes_newer else real)


def test_resume_candidate_dates_an_intake_only_session_by_its_recording(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    store.accept_voice_intake(
        session_id, "accepted-voice-turn", b"\x01\x00" * 8, 16_000
    )
    [intake] = store.session_voice_intakes(session_id)
    accepted = datetime.fromisoformat(str(intake["accepted_at"]))

    assert (
        store.resume_candidate(900.0, now=accepted + timedelta(minutes=5)) == session_id
    )
    assert store.resume_candidate(900.0, now=accepted + timedelta(hours=2)) is None


def test_implicit_resume_membership_follows_inserts_moves_and_removals(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    fallback, donor, recipient = [store.create_session() for _ in range(3)]
    now = datetime.now(UTC).isoformat()
    stale = (datetime.fromisoformat(now) - timedelta(seconds=2 * resume_window_secs())).isoformat()
    window = resume_window_secs()
    store.add_turn(fallback, "user", "text", "en", "Keep this conversation")
    with closing(sqlite3.connect(store.db_path)) as writer:
        with writer:
            writer.execute("UPDATE sessions SET started_at = ? WHERE id = ?", (stale, fallback))
            writer.execute("UPDATE sessions SET started_at = ? WHERE id IN (?, ?)", (now, donor, recipient))
        assert store.resume_candidate(window) == fallback, "inserting the fallback turn did not confer eligibility"
        turn = store.add_turn(donor, "assistant", "text", "en", "Even an assistant turn is history")
        assert store.resume_candidate(window) == donor, "inserting a turn did not confer eligibility"
        with writer:
            writer.execute("UPDATE turns SET session_id = ? WHERE id = ?", (recipient, turn))
        assert store.resume_candidate(window) == recipient, "moving a turn did not add the recipient"
        with writer:
            writer.execute("DELETE FROM turns WHERE id = ?", (turn,))
        assert store.resume_candidate(window) == fallback, "moving or deleting the only turn left stale eligibility"

        store.accept_voice_intake(donor, "movable-recording", b"\x01\x00", 16_000)
        assert store.resume_candidate(window) == donor, "inserting a viable intake did not confer eligibility"
        with writer:
            writer.execute("UPDATE voice_intake SET session_id = ? WHERE client_turn_id = 'movable-recording'", (recipient,))
        assert store.resume_candidate(window) == recipient, "moving a viable intake did not add the recipient"
        with writer:
            writer.execute("DELETE FROM voice_intake WHERE client_turn_id = 'movable-recording'")
        assert store.resume_candidate(window) == fallback, "moving or deleting the only viable intake left stale eligibility"

    assert store.delete_session(fallback)
    assert store.resume_candidate(window) is None, "deleting an eligible session left a candidate"


def test_implicit_resume_membership_uses_pcm_and_state_with_wal_rollback(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    older, newer = store.create_session(), store.create_session()
    store.add_turn(older, "user", "text", "en", "Keep this conversation")
    store.accept_voice_intake(newer, "eligibility-recording", b"\x01\x00", 16_000)
    window = resume_window_secs()
    [claim] = store.claim_pending_voice_intakes(newer, claimant="test")
    assert claim.claim_token is not None
    assert store.finish_voice_intake(claim.client_turn_id, "failed", claim_token=claim.claim_token)
    assert store.resume_candidate(window) == newer, "a failed recording with retained PCM lost eligibility"

    with closing(sqlite3.connect(store.db_path)) as writer:
        with store.read_snapshot():
            assert store.resume_candidate(window) == newer
            with writer:
                writer.execute("UPDATE voice_intake SET pcm = X'' WHERE client_turn_id = 'eligibility-recording'")
            assert store.resume_candidate(window) == newer, "a concurrent PCM commit leaked into a pinned WAL view"
        assert store.resume_candidate(window) == older, "erasing failed PCM did not remove eligibility"
        writer.execute("UPDATE voice_intake SET pcm = X'0100' WHERE client_turn_id = 'eligibility-recording'")
        assert store.resume_candidate(window) == older, "an uncommitted projection became visible"
        writer.rollback()
        assert store.resume_candidate(window) == older, "rolling back restored PCM left stale eligibility"
        with writer:
            writer.execute("UPDATE voice_intake SET pcm = X'0100' WHERE client_turn_id = 'eligibility-recording'")
        assert store.resume_candidate(window) == newer, "restoring failed PCM did not confer eligibility"
        with writer:
            writer.execute("UPDATE voice_intake SET state = 'unheard' WHERE client_turn_id = 'eligibility-recording'")
        assert store.resume_candidate(window) == older, "an unheard row retained eligibility because it had PCM"
        with writer:
            writer.execute("UPDATE voice_intake SET state = 'completed', pcm = NULL WHERE client_turn_id = 'eligibility-recording'")
        assert store.resume_candidate(window) == newer, "viable completed history was mistaken for an empty failure"


def test_implicit_resume_order_precedes_activity_window_even_at_a_started_at_tie(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    older, newer = store.create_session(), store.create_session()
    old_turn = store.add_turn(older, "user", "text", "en", "Fresh activity")
    new_turn = store.add_turn(newer, "user", "text", "en", "Stale activity")
    now = datetime.now(UTC)
    window = resume_window_secs()
    with closing(sqlite3.connect(store.db_path)) as writer, writer:
        writer.execute("UPDATE sessions SET started_at = ?", (now.isoformat(),))
        writer.execute("UPDATE turns SET ts = ? WHERE id = ?", (now.isoformat(), old_turn))
        stale = now - timedelta(seconds=2 * window)
        writer.execute("UPDATE turns SET ts = ? WHERE id = ?", (stale.isoformat(), new_turn))
    assert store.resume_candidate(window, now) is None, "activity was applied before the rowid tie winner"
    assert store.resume_candidate(2 * window, now) == newer
    assert store.end_session(newer)
    assert store.resume_candidate(window, now) == older
    store.reopen_session(newer)
    assert store.resume_candidate(window, now) is None, "reopening lost the existing eligible membership"


def test_implicit_resume_standalone_candidate_and_activity_share_one_wal_view(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    store.accept_voice_intake(session, "wal-recording", b"\x01\x00", 16_000)
    changed = False
    with closing(sqlite3.connect(store.db_path)) as writer, store._connect() as reader:  # pyright: ignore[reportPrivateUsage]
        def after_candidate(sql: str) -> None:
            nonlocal changed
            if " ".join(sql.lower().split()).startswith("select ts from turns"):
                with writer:
                    writer.execute("UPDATE voice_intake SET state = 'unheard', pcm = NULL WHERE client_turn_id = 'wal-recording'")
                changed = True

        reader.set_trace_callback(after_candidate)
        try:
            result = store.resume_candidate(resume_window_secs())
        finally:
            reader.set_trace_callback(None)
        assert changed
        assert result == session, "standalone resume mixed candidate membership with a later activity view"
        assert store.resume_candidate(resume_window_secs()) is None


def test_implicit_resume_migrates_legacy_rows_atomically_and_skips_warm_backfill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    install = MemoryStore._install_implicit_resume_indexes  # pyright: ignore[reportPrivateUsage]

    def legacy_indexes(connection: sqlite3.Connection) -> None:
        connection.execute("CREATE INDEX sessions_implicit_resume_idx ON sessions(started_at) WHERE ended_at IS NULL")

    with monkeypatch.context() as before:
        before.setattr(MemoryStore, "_install_implicit_resume_indexes", staticmethod(legacy_indexes))
        old = MemoryStore(tmp_path)
    # A full landing's worth of full landings separates history work from catalog work.
    history = SESSION_STATE_LIMIT**2
    now = datetime.now(UTC)
    fallback, retained, discarded, empty, finalized = [old.create_session() for _ in range(5)]
    old.add_turn(fallback, "user", "text", "en", "Earlier text")
    old.add_turn(finalized, "user", "text", "en", "Already finished")
    assert old.end_session(finalized)
    for session, turn in ((retained, "legacy-retained"), (discarded, "legacy-emptied")):
        old.accept_voice_intake(session, turn, b"\x01\x00", 16_000)
        [claim] = old.claim_pending_voice_intakes(session, claimant="old-version")
        assert claim.claim_token is not None
        assert old.finish_voice_intake(turn, "failed", claim_token=claim.claim_token)
    with closing(sqlite3.connect(old.db_path)) as writer, writer:
        writer.execute("UPDATE voice_intake SET pcm = X'' WHERE client_turn_id = 'legacy-emptied'")
        writer.executemany(
            "INSERT INTO sessions(id, started_at) VALUES (?, ?)",
            [(uuid.uuid4().hex, (now + timedelta.resolution).isoformat()) for _ in range(history)],
        )

    def deny_last_ddl(
        operation: int, name: str | None, _subject: str | None, _database: str | None, _owner: str | None,
    ) -> int:
        if operation == sqlite3.SQLITE_CREATE_INDEX and name == "sessions_eligible_resume_idx":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    with old._connect() as legacy:  # pyright: ignore[reportPrivateUsage]
        legacy.set_authorizer(deny_last_ddl)
        try:
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                install(legacy)
        finally:
            legacy.set_authorizer(None)
        assert "resume_eligible" not in {row[1] for row in legacy.execute("PRAGMA table_info(sessions)")}, (
            "the failed migration committed its projection column"
        )
        assert legacy.execute("SELECT name FROM sqlite_master WHERE name LIKE '%resume_membership%'").fetchall() == []
        assert legacy.execute("SELECT name FROM sqlite_master WHERE name = 'sessions_implicit_resume_idx'").fetchone()

    migrated = MemoryStore(tmp_path)
    with migrated._connect() as connection:  # pyright: ignore[reportPrivateUsage]
        actual = dict(connection.execute(
            "SELECT id, resume_eligible FROM sessions WHERE id IN (?, ?, ?, ?, ?)",
            (fallback, retained, discarded, empty, finalized),
        ))
    assert actual == {fallback: 1, retained: 1, discarded: 0, empty: 0, finalized: 1}, "legacy backfill guessed eligibility"
    assert migrated.resume_candidate(resume_window_secs(), now) == retained

    steps = 0
    warm_sql: list[str] = []

    def count() -> int:
        nonlocal steps
        steps += 1
        return 0

    def observe(connection: sqlite3.Connection) -> None:
        connection.set_trace_callback(warm_sql.append)
        connection.set_progress_handler(count, 1)
        try:
            install(connection)
        finally:
            connection.set_progress_handler(None, 0)
            connection.set_trace_callback(None)

    monkeypatch.setattr(MemoryStore, "_install_implicit_resume_indexes", staticmethod(observe))
    warm = MemoryStore(tmp_path)
    assert warm.resume_candidate(resume_window_secs(), now) == retained
    assert 0 < steps < history, f"warm eligibility initialization walked history: {steps} VM instructions"
    assert len(warm_sql) == 1, "warm startup reran eligibility migration"
    assert "FROM sqlite_master" in warm_sql[0]
    print(f"warm eligibility startup: {steps} VM instructions for {history} extra sessions")
    with closing(sqlite3.connect(old.db_path)) as writer, warm._connect() as reader:  # pyright: ignore[reportPrivateUsage]
        writer.execute("BEGIN IMMEDIATE")
        reader.execute("PRAGMA busy_timeout=0")
        install(reader)


def test_reopen_session_clears_finalization_and_summary_history(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    store.end_session(session_id, "The user checked in.")
    assert store.recent_summaries()[0]["summary"] == "The user checked in."

    store.reopen_session(session_id)

    session = store.sessions()[0]
    assert session["ended_at"] is None
    assert session["summary"] is None
    assert store.recent_summaries() == []


def test_audio_archival(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    audio = b"\x00\x00\x01\x00\xff\xff"
    turn_id = store.add_turn(
        session_id,
        "user",
        "voice",
        "en",
        "Audio turn",
        audio=audio,
        sample_rate=8000,
    )

    turn = store.session_turns(session_id)[0]
    relative = Path(str(turn["audio_path"]))
    assert relative.parent == Path("audio") / session_id
    assert relative.name.startswith(f"{turn_id}.")
    assert relative.suffix == ".wav"
    peaks = turn["peaks"]
    assert isinstance(peaks, str)
    assert len(base64.b64decode(peaks, validate=True)) == 40
    wav_path = tmp_path / str(turn["audio_path"])
    assert wav_path.is_file()

    with wave.open(str(wav_path), "rb") as wav_file:
        assert wav_file.getframerate() == 8000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.readframes(3) == audio


def test_audio_peaks_scale_with_amplitude(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    quiet_audio = (1000).to_bytes(2, "little", signed=True) * 40
    loud_audio = (30000).to_bytes(2, "little", signed=True) * 40
    store.add_turn(session_id, "user", "voice", "en", "Quiet", audio=quiet_audio)
    store.add_turn(session_id, "user", "voice", "en", "Loud", audio=loud_audio)

    quiet_peaks, loud_peaks = [
        turn["peaks"] for turn in store.session_turns(session_id)
    ]
    assert isinstance(quiet_peaks, str)
    assert isinstance(loud_peaks, str)
    assert (
        base64.b64decode(loud_peaks, validate=True)[0]
        > base64.b64decode(quiet_peaks, validate=True)[0]
    )


def test_turn_without_audio_has_no_peaks(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "No audio")

    assert store.session_turns(session_id)[0]["peaks"] is None


def test_audio_peaks_handle_fewer_samples_than_buckets(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    store.add_turn(
        session_id,
        "user",
        "voice",
        "en",
        "Short audio",
        audio=(-32768).to_bytes(2, "little", signed=True) + b"\xff",
    )

    peaks = store.session_turns(session_id)[0]["peaks"]
    assert isinstance(peaks, str)
    decoded = base64.b64decode(peaks, validate=True)
    assert len(decoded) == 40
    assert decoded[-1] == 255


def test_set_turn_audio_gives_a_spoken_reply_its_voice(tmp_path: Path) -> None:
    """Owner report: assistant messages arrive text-only while the user's own
    turns show a voice player. The reply text is persisted upstream of TTS, so
    its turn starts with no audio; `set_turn_audio` attaches the synthesized
    speech after the fact, so the reply reads back as voice+text.

    Reproduce-first: assert the text-only state the owner saw, then that
    attaching audio flips it to voice+text (audio_path, 40-byte peaks, a real
    WAV whose frames are exactly the PCM handed in).
    """
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "voice", "en", "How are you?")
    turn_id = store.add_turn(
        session_id, "assistant", "voice", "en", "I'm glad you asked."
    )

    reply = store.session_turns(session_id)[1]
    assert reply["role"] == "assistant"
    assert reply["audio_path"] is None, (
        "the reply starts text-only — the bug under test"
    )
    assert reply["peaks"] is None

    audio = b"\x00\x00\x01\x00\xff\xff"
    store.set_turn_audio(session_id, turn_id, audio, sample_rate=24000)

    reply = store.session_turns(session_id)[1]
    relative = Path(str(reply["audio_path"]))
    assert relative.parent == Path("audio") / session_id
    assert relative.name.startswith(f"{turn_id}.")
    assert relative.suffix == ".wav"
    peaks = reply["peaks"]
    assert isinstance(peaks, str)
    assert len(base64.b64decode(peaks, validate=True)) == 40
    wav_path = tmp_path / str(reply["audio_path"])
    assert wav_path.is_file()
    with wave.open(str(wav_path), "rb") as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.readframes(3) == audio


def test_set_turn_audio_leaves_a_user_turn_untouched(tmp_path: Path) -> None:
    """The other polarity: the archiver only ever attaches the *bot's* speech.
    Aimed at a user turn it is a no-op, so a stray frame can never overwrite
    what the user actually said."""
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    user_turn_id = store.add_turn(session_id, "user", "text", "en", "Just typing.")

    store.set_turn_audio(session_id, user_turn_id, b"\x00\x01\x02\x03")

    turn = store.session_turns(session_id)[0]
    assert turn["audio_path"] is None
    assert turn["peaks"] is None


def test_set_turn_audio_ignores_an_empty_or_unknown_turn(tmp_path: Path) -> None:
    """A reply with TTS suppressed produces no audio, and a torn-down turn may
    never have been recorded. Both arrive here as empty audio or a missing id
    and must leave the transcript exactly as it was, without raising."""
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    turn_id = store.add_turn(session_id, "assistant", "voice", "en", "Silent reply.")

    store.set_turn_audio(
        session_id, turn_id, b""
    )  # voice suppressed: nothing to attach
    store.set_turn_audio(session_id, 9999, b"\x00\x01")  # a turn that never landed

    reply = store.session_turns(session_id)[0]
    assert reply["audio_path"] is None
    assert reply["peaks"] is None


def test_set_turn_audio_rejects_a_nonpositive_sample_rate(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    turn_id = store.add_turn(session_id, "assistant", "voice", "en", "Hello.")

    with pytest.raises(ValueError, match="sample_rate"):
        store.set_turn_audio(session_id, turn_id, b"\x00\x01", sample_rate=0)


def test_legacy_turns_table_gains_peaks_column(tmp_path: Path) -> None:
    legacy = tmp_path / "therapy.db"
    with sqlite3.connect(legacy) as connection:
        connection.executescript(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                summary TEXT,
                title TEXT,
                recap TEXT
            );
            CREATE TABLE turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                ts TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user','assistant')),
                modality TEXT NOT NULL CHECK(modality IN ('voice','text')),
                language TEXT NOT NULL,
                text TEXT NOT NULL,
                audio_path TEXT
            );
            INSERT INTO sessions (id, started_at)
            VALUES ('old', '2026-07-09T10:00:00+00:00');
            INSERT INTO turns (session_id, ts, role, modality, language, text)
            VALUES ('old', '2026-07-09T10:01:00+00:00', 'user', 'text', 'en', 'Hi');
            """
        )

    store = MemoryStore(tmp_path)

    with sqlite3.connect(tmp_path / "therapy-v2.db") as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(turns)")}
    assert "peaks" in columns
    assert store.session_turns("old")[0]["peaks"] is None


def test_legacy_duplicate_client_turn_ids_are_preserved_and_disambiguated(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    legacy = tmp_path / "therapy-v2.db"
    with sqlite3.connect(legacy) as connection:
        connection.execute("DROP INDEX turns_client_turn_id_idx")
        connection.execute(
            "CREATE INDEX turns_client_turn_id_idx ON turns(client_turn_id) "
            "WHERE client_turn_id IS NOT NULL"
        )
        connection.executemany(
            """
            INSERT INTO turns (
                session_id, ts, role, modality, language, text, client_turn_id
            )
            VALUES (?, ?, 'user', 'voice', 'en', ?, ?)
            """,
            (
                (session_id, "2026-08-09T10:00:00+00:00", "Earliest.", "duplicate"),
                (session_id, "2026-08-09T10:01:00+00:00", "Later.", "duplicate"),
                (session_id, "2026-08-09T10:02:00+00:00", "Distinct.", "distinct"),
                (session_id, "2026-08-09T10:03:00+00:00", "No id.", None),
            ),
        )

    migrated = MemoryStore(tmp_path)

    with sqlite3.connect(legacy) as connection:
        rows = connection.execute(
            "SELECT id, client_turn_id FROM turns ORDER BY id"
        ).fetchall()
        index = next(
            row
            for row in connection.execute("PRAGMA index_list(turns)")
            if row[1] == "turns_client_turn_id_idx"
        )
    assert rows == [(1, "duplicate"), (2, None), (3, "distinct"), (4, None)]
    assert index[2] == 1  # unique
    assert index[4] == 1  # partial
    result = migrated.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "Replay must not replace history.",
        client_turn_id="duplicate",
    )
    assert result.turn_id == 1
    assert not result.inserted
    assert len(migrated.session_turns(session_id)) == 4


_PRE_PRESENTATION_ORDER_SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    summary TEXT,
    title TEXT,
    recap TEXT,
    persona TEXT NOT NULL DEFAULT 'luna',
    pinned INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    ts TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user','assistant')),
    modality TEXT NOT NULL CHECK(modality IN ('voice','text')),
    language TEXT NOT NULL,
    text TEXT NOT NULL,
    audio_path TEXT,
    peaks TEXT,
    client_turn_id TEXT,
    voice_reply_id TEXT
);
CREATE TABLE voice_intake (
    client_turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    session_ordinal INTEGER NOT NULL,
    pcm BLOB,
    sample_rate INTEGER NOT NULL CHECK(sample_rate > 0),
    sample_count INTEGER NOT NULL CHECK(sample_count > 0),
    sha256 TEXT NOT NULL,
    state TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    synthesis_attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    outcome TEXT,
    claim_token TEXT,
    claim_expires_at REAL,
    assistant_turn_id INTEGER REFERENCES turns(id),
    revision INTEGER NOT NULL DEFAULT 1,
    UNIQUE(session_id, session_ordinal)
);
"""


def _legacy_turn(
    connection: sqlite3.Connection,
    session_id: str,
    role: str,
    text: str,
    *,
    ts: str,
    client_turn_id: str | None = None,
) -> int:
    cursor = connection.execute(
        """
        INSERT INTO turns (
            session_id, ts, role, modality, language, text, client_turn_id
        )
        VALUES (?, ?, ?, 'voice', 'en', ?, ?)
        """,
        (session_id, ts, role, text, client_turn_id),
    )
    assert cursor.lastrowid is not None
    return cursor.lastrowid


def _legacy_intake(
    connection: sqlite3.Connection,
    session_id: str,
    client_turn_id: str,
    ordinal: int,
    state: str,
) -> None:
    connection.execute(
        """
        INSERT INTO voice_intake (
            client_turn_id, session_id, session_ordinal, pcm, sample_rate,
            sample_count, sha256, state, created_at, updated_at
        )
        VALUES (?, ?, ?, X'0100', 16000, 1, 'digest', ?, ?, ?)
        """,
        (
            client_turn_id,
            session_id,
            ordinal,
            state,
            "2026-08-09T10:00:00+00:00",
            "2026-08-09T10:00:00+00:00",
        ),
    )


def _positions(data_dir: Path) -> tuple[dict[int, int], dict[str, int]]:
    with sqlite3.connect(data_dir / "therapy-v2.db") as connection:
        turns = connection.execute("SELECT id, presentation_seq FROM turns").fetchall()
        intakes = connection.execute(
            "SELECT client_turn_id, presentation_seq FROM voice_intake"
        ).fetchall()
    return dict(turns), dict(intakes)


def test_legacy_history_gains_presentation_positions_in_its_stored_order(
    tmp_path: Path,
) -> None:
    """Upgrading keeps every old conversation exactly as it already read.

    Observation window: the raw positions after the first open of a database
    written before presentation order existed, after a second open (the
    backfill runs on every start), and after one new turn. Timestamps run
    backwards on purpose: legacy order is insertion order, never `ts`.
    """
    mine, other = uuid.uuid4().hex, uuid.uuid4().hex
    with sqlite3.connect(tmp_path / "therapy-v2.db") as connection:
        connection.executescript(_PRE_PRESENTATION_ORDER_SCHEMA)
        for session_id in (mine, other):
            connection.execute(
                "INSERT INTO sessions (id, started_at) VALUES (?, ?)",
                (session_id, "2026-08-09T10:00:00+00:00"),
            )
        first = _legacy_turn(
            connection,
            mine,
            "user",
            "One.",
            ts="2026-08-09T10:09:00+00:00",
            client_turn_id="spoken-1",
        )
        elsewhere = _legacy_turn(
            connection, other, "user", "Elsewhere.", ts="2026-08-09T10:08:00+00:00"
        )
        reply = _legacy_turn(
            connection, mine, "assistant", "Two.", ts="2026-08-09T10:07:00+00:00"
        )
        second = _legacy_turn(
            connection,
            mine,
            "user",
            "Three.",
            ts="2026-08-09T10:06:00+00:00",
            client_turn_id="spoken-2",
        )
        answered = _legacy_turn(
            connection, other, "assistant", "Answered.", ts="2026-08-09T10:05:00+00:00"
        )
        _legacy_intake(connection, mine, "spoken-1", 1, "completed")
        _legacy_intake(connection, mine, "spoken-2", 2, "completed")
        # Inserted out of ordinal order: unmatched intakes follow `session_ordinal`.
        _legacy_intake(connection, mine, "pending-late", 4, "pending_transcription")
        _legacy_intake(connection, mine, "pending-early", 3, "pending_transcription")

    MemoryStore(tmp_path)
    upgraded = _positions(tmp_path)
    store = MemoryStore(tmp_path)
    reopened = _positions(tmp_path)
    added = store.add_turn(mine, "user", "text", "en", "Four.")

    assert upgraded == (
        {first: 1, reply: 2, second: 3, elsewhere: 1, answered: 2},
        {"spoken-1": 1, "spoken-2": 3, "pending-early": 4, "pending-late": 5},
    )
    assert reopened == upgraded, "a restart moved history that was already placed"
    assert _positions(tmp_path)[0][added] == 6
    assert [turn["text"] for turn in store.session_transcript(mine)] == [
        "One.",
        "Two.",
        "Three.",
        "Four.",
    ]


def test_recent_summaries_chronological_with_limit(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    for summary in ("older", "middle", "newer"):
        session_id = store.create_session()
        store.end_session(session_id, summary)
    unsummarized_session = store.create_session()
    store.end_session(unsummarized_session)

    summaries = store.recent_summaries(limit=2)
    assert [summary["summary"] for summary in summaries] == ["middle", "newer"]
    assert all(
        set(summary) == {"started_at", "ended_at", "summary"} for summary in summaries
    )


def test_flat_fact_surface_is_retired_after_graph_migration(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)

    with pytest.raises(RuntimeError, match="flat facts are retired"):
        store.upsert_fact("The user prefers morning walks.")
    with pytest.raises(RuntimeError, match="flat facts are retired"):
        store.facts()


def test_export_all_json_round_trips(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "I called Ana.")
    store.end_session(session_id, "The user said they called Ana.")

    snapshot = store.export_all()
    loaded = json.loads(json.dumps(snapshot))

    assert set(loaded) == {"exported_at", "sessions"}
    assert loaded["sessions"][0]["id"] == session_id
    assert loaded["sessions"][0]["turns"][0]["text"] == "I called Ana."


def test_delete_all_clears_tables_and_audio_but_store_still_works(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    store.add_turn(
        session_id,
        "user",
        "voice",
        "en",
        "Audio turn",
        audio=b"\x00\x00",
    )
    store.end_session(session_id, "Summary")
    assert (tmp_path / "audio").is_dir()

    store.delete_all()

    assert store.sessions() == []
    assert store.session_turns(session_id) == []
    assert not (tmp_path / "audio").exists()
    new_session_id = store.create_session()
    assert store.sessions()[0]["id"] == new_session_id


def test_transcript_rendering_and_empty_summary_short_circuit() -> None:
    turns: list[dict[str, object]] = [
        {
            "role": "user",
            "modality": "voice",
            "language": "es",
            "text": "Me sentí mejor hoy.",
        },
        {
            "role": "assistant",
            "modality": "text",
            "language": "en",
            "text": "What helped?",
        },
    ]

    assert render_transcript(turns) == (
        "user (es, voice): Me sentí mejor hoy.\nassistant (en): What helped?"
    )
    assert asyncio.run(LLMSummarizer(provider="anthropic").summarize([])) == ""


def test_parse_facts_filters_noise() -> None:
    from therapy.memory.distill import parse_facts

    raw = "- Has a dog named Bruno.\n\n* Works as a nurse.\nNONE\n" + "x" * 250
    assert parse_facts(raw) == ["Has a dog named Bruno.", "Works as a nurse."]
    assert parse_facts("NONE") == []


def test_delete_session_removes_rows_and_audio_only_for_that_session(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    doomed = store.create_session()
    doomed_turn = store.add_turn(
        doomed, "user", "voice", "es", "Bórrame.", audio=b"\x00\x00" * 160
    )
    kept = store.create_session()
    store.add_turn(kept, "user", "text", "en", "Keep me.")

    doomed_audio = tmp_path / "audio" / doomed
    assert doomed_audio.exists()
    assert store.has_session(doomed)

    assert store.delete_session(doomed) is True
    assert not store.has_session(doomed)
    assert store.session_turns(doomed) == []
    assert not doomed_audio.exists()
    assert doomed_turn not in [turn["id"] for turn in store.session_turns(kept)]
    assert store.has_session(kept)
    assert len(store.session_turns(kept)) == 1

    assert store.delete_session("nope") is False


def test_titles_set_ensure_and_legacy_migration(tmp_path: Path) -> None:
    import sqlite3

    # A database created before titles existed must gain the column.
    legacy = tmp_path / "therapy.db"
    with sqlite3.connect(legacy) as connection:
        connection.executescript(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                summary TEXT
            );
            INSERT INTO sessions (id, started_at) VALUES ('old', '2026-07-09T10:00:00+00:00');
            """
        )

    store = MemoryStore(tmp_path)
    assert store.sessions()[0]["title"] is None  # migrated, not crashed

    # A generated title may *replace* a generated title — that is the whole
    # point of the upgrade path, which turns the provisional opening line into
    # a real summary once the conversation has substance.
    store.set_auto_title("old", "Generated title")
    assert store.sessions()[0]["title"] == "Generated title"
    store.set_auto_title("old", "Second generation")
    assert store.sessions()[0]["title"] == "Second generation"

    # A rename latches. From here nothing generated may touch the row again,
    # including a later upgrade — renaming a conversation has to stick, or the
    # rename control is a lie.
    assert store.set_title("old", "My own name") is True
    assert store.sessions()[0]["title_source"] == "user"
    store.set_auto_title("old", "Third generation")
    assert store.sessions()[0]["title"] == "My own name"
    assert store.set_title("nope", "x") is False


def test_a_pre_persona_database_reads_old_sessions_as_the_default(
    tmp_path: Path,
) -> None:
    """Every conversation from before personas existed reads as one character.

    Those rows have no persona column at all. Opening the store has to add it
    and backfill them, because `session_persona` feeds the prompt and the voice
    and cannot be handed a missing column or a null — a whole history that
    suddenly answers as nobody is the failure this guards.
    """
    legacy = tmp_path / "therapy.db"
    with sqlite3.connect(legacy) as connection:
        connection.executescript(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                summary TEXT
            );
            INSERT INTO sessions (id, started_at)
            VALUES ('old', '2026-07-09T10:00:00+00:00');
            """
        )

    store = MemoryStore(tmp_path)

    assert store.session_persona("old") == "luna"  # migrated, not crashed
    assert store.sessions()[0]["persona"] == "luna"


def test_clean_title_and_dominant_turn_language() -> None:
    from therapy.memory.summarizer import clean_title, dominant_turn_language

    assert (
        clean_title('"Ansiedad por el trabajo."\nExtra line')
        == "Ansiedad por el trabajo"
    )
    assert clean_title("   ") is None
    assert clean_title("x" * 200) == "x" * 48
    assert clean_title("Stress at work: a deeper reflection") == "Stress at work"

    turns = [
        {"role": "user", "language": "es", "text": "Hola"},
        {"role": "assistant", "language": "en", "text": "Hi"},
        {"role": "user", "language": "es", "text": "Sigo"},
        {"role": "user", "language": "en", "text": "ok"},
    ]
    assert dominant_turn_language(turns) == "es"
    assert dominant_turn_language([]) == "en"


def test_a_client_turn_id_belongs_to_the_owners_own_turn(tmp_path: Path) -> None:
    """Only a user turn may carry a client turn id.

    Two readers of this column disagree by construction unless the namespace is
    the owner's alone: the conflict path here resolves a losing insert by client
    turn id with no role filter, while `stored_client_turn` — the replay repair
    the voice pipeline calls when it loses that race — filters on `role = 'user'`.
    Let any other role hold an id and the loser resolves to a row the repair then
    reports as missing, and the pipeline treats a stored utterance as lost, which
    is the one outcome zero message loss forbids.
    """
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    shared_id = "turn-claimed-by-the-owner"

    stored = store.add_turn_once(
        session_id, "user", "voice", "en", "I said this.", client_turn_id=shared_id
    )
    assert stored.inserted

    with pytest.raises(ValueError, match="reserved for user turns"):
        store.add_turn_once(
            session_id,
            "assistant",
            "voice",
            "en",
            "And I answered it.",
            client_turn_id=shared_id,
        )
    with pytest.raises(ValueError, match="reserved for user turns"):
        store.add_turn(
            session_id,
            "assistant",
            "voice",
            "en",
            "Under a fresh id, still not mine to hold.",
            client_turn_id="turn-never-spoken",
        )

    repaired = store.stored_client_turn(shared_id)
    assert repaired is not None, "the owner's own turn stopped resolving"
    assert repaired.text == "I said this."
    assert store.add_turn(session_id, "assistant", "voice", "en", "No id needed.")


def test_losing_shared_reply_does_not_settle_its_new_member(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    historical = store.add_turn(session, "user", "text", "en", "What is the number?")
    winner = store.commit_answer(session, historical, "text", "en", "42.")
    fresh = store.add_turn(session, "user", "voice", "en", "When is sunset?")

    losing = store.commit_answer(
        session, historical, "text", "en", "Sunset is at six.", covered_turn_ids=(fresh,)
    )

    assert losing.verdict == "lost"
    assert losing.turn_id == winner.turn_id
    assert store.owed_reconnect_reply(session) == fresh, (
        "a losing shared reply settled a question absent from the winning reply"
    )
    assert [row["text"] for row in store.session_turns(session)] == [
        "What is the number?", "42.", "When is sunset?",
    ]


def test_shared_reply_does_not_commit_when_a_secondary_member_is_settled(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    historical = store.add_turn(session, "user", "text", "en", "What is the number?")
    fresh = store.add_turn(session, "user", "voice", "en", "When is sunset?")
    store.commit_answer(session, fresh, "text", "en", "Sunset is at six.")

    before = store.session_turns(session)
    try:
        store.commit_answer(
            session, historical, "text", "en", "42. Sunset is at six.", covered_turn_ids=(fresh,)
        )
    except AnswerMembershipConflict:
        pass

    assert store.session_turns(session) == before, "a conflicted shared reply partially committed"
    assert store.owed_reconnect_reply(session) == historical


def test_resolve_cannot_replace_a_compatibility_settlement(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    history = store.add_turn(session, "user", "text", "en", "Historical question.")
    store.add_turn(session, "assistant", "text", "en", "Historical response.")
    tail = store.add_turn(session, "user", "text", "en", "Still owed.")
    with sqlite3.connect(store.db_path) as connection:
        connection.execute("ALTER TABLE turns DROP COLUMN reconnect_history_settled")
    store = MemoryStore(tmp_path)
    assert store.owed_reconnect_reply(session) == tail

    try:
        store.commit_answer(session, history, "text", "en", "Duplicate response.")
    except AnswerMembershipConflict:
        pass

    assert [row["text"] for row in store.session_turns(session) if row["role"] == "assistant"] == [
        "Historical response.",
    ], "a canonical answer replaced an explicit compatibility settlement"
    answer = store.commit_answer(session, tail, "text", "en", "The owed response.")
    assert answer.inserted
    assert store.owed_reconnect_reply(session) is None


def test_reconnect_attempt_expiry_preserves_budget_and_fences_the_old_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.memory import store as store_module
    from therapy.voice.recovery_policy import VOICE_RECOVERY_ATTEMPTS

    store = MemoryStore(tmp_path)
    session = store.create_session()
    head = store.add_turn(session, "user", "text", "en", "My first question.")
    tail = store.add_turn(session, "user", "text", "en", "My second question.")
    now = datetime.now(UTC).timestamp()
    monkeypatch.setattr(store_module.time, "time", lambda: now)
    assert store.admit_reconnect_answer(session, head, "first", hold_seconds=1)
    assert not MemoryStore(tmp_path).admit_reconnect_answer(session, head, "duplicate", hold_seconds=1)

    for index in range(1, VOICE_RECOVERY_ATTEMPTS):
        now += 2
        store = MemoryStore(tmp_path)
        assert store.admit_reconnect_answer(session, head, str(index), hold_seconds=1)
        assert store.release_reconnect_answer(session, head, "first", language="en") is None
        with pytest.raises(AnswerMembershipConflict, match="attempt no longer owns"):
            store.commit_answer(session, head, "text", "en", "Stale", reconnect_token="first")

    now += 2
    assert not store.admit_reconnect_answer(session, head, "excess", hold_seconds=1)
    store.retire_exhausted_reconnect_answer(session)
    store.retire_exhausted_reconnect_answer(session)
    assert store.owed_reconnect_reply(session) == tail
    assert [row["text"] for row in store.session_turns(session) if row["role"] == "assistant"] == [
        "Your question couldn't be processed.",
    ]


def test_reconnect_refunds_do_not_extend_the_first_outage_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.memory import store as store_module

    store = MemoryStore(tmp_path)
    session = store.create_session()
    head = store.add_turn(session, "user", "text", "en", "Retain this question.")
    now = datetime.now(UTC).timestamp()
    monkeypatch.setattr(store_module.time, "time", lambda: now)

    def reserve(token: str) -> None:
        assert store.admit_reconnect_answer(
            session, head, token, hold_seconds=30, refund_window_seconds=10,
        )

    def release(token: str) -> None:
        assert store.release_reconnect_answer(
            session, head, token, language="en", never_dispatched=True,
        ) is None

    reserve("first")
    now += 9
    release("first")
    reserve("second")
    now += 2
    release("second")
    with sqlite3.connect(store.db_path) as connection:
        [count] = connection.execute(
            "SELECT reconnect_attempt_count FROM turns WHERE id = ?", (head,),
        ).fetchone()
    assert count == 1, "the replacement reopened the original nondispatch refund window"


def test_unattributed_group_charge_is_atomic_and_reserves_singleton_budget(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    first = store.add_turn(session, "user", "text", "en", "First question.")
    second = store.add_turn(session, "user", "voice", "en", "Second question.")
    members = (first, second)

    assert store.shared_reply_has_retry_capacity(session, members)
    assert store.charge_unattributed_shared_failure(session, members)
    assert store.charge_unattributed_shared_failure(session, members)
    assert not store.shared_reply_has_retry_capacity(session, members)
    assert not store.charge_unattributed_shared_failure(session, members)

    third = store.add_turn(session, "user", "text", "en", "Still untouched.")
    assert not store.charge_unattributed_shared_failure(session, (third, second))
    with sqlite3.connect(store.db_path) as connection:
        charges = connection.execute(
            "SELECT id, reconnect_attempt_count FROM turns WHERE session_id = ? ORDER BY id",
            (session,),
        ).fetchall()
    assert charges == [(first, 2), (second, 2), (third, 0)]
    assert store.admit_reconnect_answer(session, second, "singleton", hold_seconds=30)


def test_display_expiry_keeps_the_answer_replayable_after_publisher_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.memory import store as memory_store
    from therapy.memory.store import track_display_delivery
    from therapy.voice.recovery_policy import VOICE_REPLY_OUTER_BOUND_S

    now = datetime.now(UTC).timestamp()
    monkeypatch.setattr(memory_store, "_display_wall_time", lambda: now)
    store = MemoryStore(tmp_path)
    session = store.create_session()
    head = store.add_turn(session, "user", "text", "en", "First question.")
    with track_display_delivery():
        first = store.commit_answer(session, head, "text", "en", "First answer.").turn_id
    assert store.reserve_answer_display(session, first, "lost") == "reserved"
    now += 1
    tail = store.add_turn(session, "user", "text", "en", "Second question.")
    with track_display_delivery():
        second = store.commit_answer(session, tail, "text", "en", "Second answer.").turn_id

    reopened = MemoryStore(tmp_path)
    assert reopened.reserve_answer_display(session, second, "live") == "wait"
    now += VOICE_REPLY_OUTER_BOUND_S - 0.5
    state = reopened.reserve_answer_display(session, second, "live")
    assert state == "reserved", "the expired publisher still blocked the next answer"
    assert not reopened.acknowledge_answer_display(session, first, "lost")
    assert reopened.reserve_answer_display(session, first, "replayed") == "deferred"
    assert reopened.acknowledge_answer_display(session, second, "live")
    assert reopened.reserve_answer_display(session, second, "duplicate") == "delivered"
    assert [row["id"] for row in reopened.session_transcript(session) if row["role"] == "assistant"] == [
        first, second,
    ]
