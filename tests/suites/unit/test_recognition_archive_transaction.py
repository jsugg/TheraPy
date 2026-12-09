"""Real recognized PCM, archive publication and SQLite rollback ownership."""

from __future__ import annotations

import os
import sqlite3
import stat
import wave
from pathlib import Path

import pytest

from therapy import write_fence
from therapy.data import DataSovereignty
from therapy.memory.store import MemoryStore, StaleVoiceIntakeClaimError

_PCM = b"\x10\x27\xf0\xd8"
_OTHER_PCM = b"\xff\x07\x00\xf8"
_TURN = "recognized-recording"


@pytest.mark.parametrize(
    "cut", ["directory-sync", "sqlite-commit", "temp-cleanup", "published-cleanup", "prepare-cleanup"],
)
def test_claimed_recognition_archive_compensates_a_caught_failure(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, cut: str,
) -> None:
    service = DataSovereignty(data_dir)
    store = service.store
    session = store.create_session()
    old_turn = store.add_turn(session, "user", "voice", "en", "Earlier words", audio=_OTHER_PCM)
    old_path = store.turn_audio_path(session, old_turn)
    assert old_path is not None
    old_bytes = old_path.read_bytes()
    store.accept_voice_intake(session, _TURN, _PCM, 16_000)
    claim = store.claim_voice_intake(_TURN, claimant="recognizer")
    assert claim is not None
    token = claim.claim_token
    assert token is not None
    before = service.export_snapshot()

    primary = (sqlite3.OperationalError("recognized transaction failed to commit")
               if cut == "sqlite-commit" else OSError("recognized archive sync failed"))
    secondary = PermissionError("owned WAV cleanup denied")
    renamed: list[Path] = []
    uncleared: list[Path] = []
    fsync, replace, unlink, commit = os.fsync, os.replace, Path.unlink, write_fence.FencedConnection.commit

    def capture_replace(source: Path, destination: Path) -> None:
        replace(source, destination)
        if destination.parent == old_path.parent:
            with wave.open(str(destination), "rb") as audio:
                assert audio.readframes(audio.getnframes()) == _PCM
            renamed.append(destination)

    def fail_sync(fd: int) -> None:
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        if cut == "prepare-cleanup" and not directory:
            assert list(old_path.parent.glob(".*.tmp")), "no partially prepared WAV to remove"
            raise primary
        if cut != "sqlite-commit" and directory and renamed:
            raise primary
        fsync(fd)

    def fail_commit(connection: write_fence.FencedConnection) -> None:
        if cut == "sqlite-commit" and renamed and connection.in_transaction:
            candidate = connection.execute(
                "SELECT audio_path FROM turns WHERE client_turn_id = ?", (_TURN,),
            ).fetchone()
            assert candidate is not None
            relative = candidate[0]
            assert isinstance(relative, str)
            assert data_dir / relative == renamed[0]
            raise primary
        commit(connection)

    def fail_unlink(path: Path, *, missing_ok: bool = False) -> None:
        if path.parent == old_path.parent and (
            (cut in {"temp-cleanup", "prepare-cleanup"} and path.suffix == ".tmp")
            or (cut == "published-cleanup" and path in renamed)
        ):
            uncleared.append(path)
            raise secondary
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as injected:
        injected.setattr(os, "replace", capture_replace)
        injected.setattr(os, "fsync", fail_sync)
        injected.setattr(write_fence.FencedConnection, "commit", fail_commit)
        injected.setattr(Path, "unlink", fail_unlink)
        with pytest.raises((OSError, sqlite3.OperationalError)) as caught:
            store.add_turn_once(
                session, "user", "voice", "en", "Current words", audio=_PCM,
                client_turn_id=_TURN, voice_intake_claim=token,
            )
        assert caught.value is primary, "WAV cleanup masked the original recognition failure"
        if cut.endswith("-cleanup"):
            notes: list[str] = getattr(caught.value, "__notes__", [])
            assert any(str(secondary) in note for note in notes), "the secondary WAV cleanup failure was lost"
    if cut == "prepare-cleanup":
        assert not renamed
    else:
        [published] = renamed
        assert published != old_path
    rolled_back = store.voice_intake(_TURN)
    assert rolled_back is not None
    assert (rolled_back.state, rolled_back.pcm, rolled_back.claim_token) == ("transcribing", _PCM, token)
    assert store.stored_client_turn(_TURN) is None
    assert old_path.read_bytes() == old_bytes
    for path in uncleared:
        # Only the independently injected OS cleanup denial may leave an artifact.
        path.unlink(missing_ok=True)
    assert list(old_path.parent.iterdir()) == [old_path], "caught recognition failure left an orphan WAV"
    after = service.export_snapshot()
    assert after["tables"] == before["tables"]
    assert after["files"] == before["files"], "owner export included the rolled-back recognition"

    recovered = store.add_turn_once(
        session, "user", "voice", "en", "Current words", audio=_PCM,
        client_turn_id=_TURN, voice_intake_claim=token,
    )
    assert recovered.inserted
    committed_path = store.turn_audio_path(session, recovered.turn_id)
    assert committed_path is not None
    assert committed_path not in renamed, "a new generation reused the failed path for the same SQLite turn id"
    with wave.open(str(committed_path), "rb") as audio:
        assert audio.readframes(audio.getnframes()) == _PCM
    with pytest.raises(StaleVoiceIntakeClaimError):
        store.add_turn_once(
            session, "user", "voice", "en", "Replay", audio=_OTHER_PCM,
            client_turn_id=_TURN, voice_intake_claim=token,
        )
    assert set(old_path.parent.iterdir()) == {old_path, committed_path}
    assert len(store.session_turns(session)) == 2


def test_rollback_cleanup_cannot_remove_a_second_writers_reused_rowid_wav(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = MemoryStore(data_dir), MemoryStore(data_dir)
    session = first.create_session()
    first.accept_voice_intake(session, _TURN, _PCM, 16_000)
    claimed = first.claim_voice_intake(_TURN, claimant="recognizer")
    assert claimed is not None
    token = claimed.claim_token
    assert token is not None
    archive_dir = data_dir / "audio" / session
    failed: list[Path] = []
    recovered: list[tuple[int, Path]] = []
    replace, fsync, unlink = os.replace, os.fsync, Path.unlink
    primary = OSError("first publication's directory sync failed")
    fail_next_sync = True

    def track(destination_from: Path, destination: Path) -> None:
        replace(destination_from, destination)
        if destination.parent == archive_dir and fail_next_sync:
            failed.append(destination)

    def fail_once(fd: int) -> None:
        nonlocal fail_next_sync
        if failed and fail_next_sync and stat.S_ISDIR(os.fstat(fd).st_mode):
            fail_next_sync = False
            raise primary
        fsync(fd)

    def interleave_cleanup(path: Path, *, missing_ok: bool = False) -> None:
        if path in failed and not recovered:
            assert second.stored_client_turn(_TURN) is None, "SQLite did not roll back before cleanup"
            written = second.add_turn_once(
                session, "user", "voice", "en", "Second writer", audio=_OTHER_PCM,
                client_turn_id=_TURN, voice_intake_claim=token,
            )
            current = second.turn_audio_path(session, written.turn_id)
            assert current is not None
            recovered.append((written.turn_id, current))
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as injected:
        injected.setattr(os, "replace", track)
        injected.setattr(os, "fsync", fail_once)
        injected.setattr(Path, "unlink", interleave_cleanup)
        with pytest.raises(OSError, match="first publication's directory sync failed") as caught:
            first.add_turn_once(
                session, "user", "voice", "en", "First writer", audio=_PCM,
                client_turn_id=_TURN, voice_intake_claim=token,
            )
    assert caught.value is primary
    [old] = failed
    [(turn_id, current)] = recovered
    assert int(old.name.partition(".")[0]) == turn_id, "SQLite did not reuse the rolled-back rowid"
    assert first.turn_audio_path(session, turn_id) == current, "failed cleanup removed the second writer's WAV"
    assert not old.exists()
    with wave.open(str(current), "rb") as audio:
        assert audio.readframes(audio.getnframes()) == _OTHER_PCM
