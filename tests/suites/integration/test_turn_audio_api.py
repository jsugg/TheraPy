"""A spoken assistant reply must read back as voice+text over the API.

Owner report: assistant messages appear text-only while the user's own turns
carry a voice player. The reply text is persisted upstream of TTS, so its turn
starts with no audio; the pipeline's archiver later attaches the synthesized
speech. This pins the API contract that makes the fix visible to the client:
the turn's ``has_audio`` flips true with peaks, and its ``/audio`` endpoint
serves the WAV — the same shape a user's voice turn already exposes.

Reproduce-first, real backend (a MemoryStore behind the running app): the reply
reads back ``has_audio=False`` first, then true once its audio is archived, and
only then does the audio endpoint serve bytes. Both polarities in one test.
"""

from __future__ import annotations

import os
import sqlite3
import struct
import wave
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import cast
from unittest.mock import call, patch
from uuid import uuid4

import httpx
import pytest

from tests.utils.type_contracts import HttpTestClient
from therapy import database
from therapy.control_format import check_compatibility
from therapy.data import DataSovereignty
from therapy.data_operations import CONTROL_FORMAT_VERSION, DataOperations
from therapy.memory import MemoryStore
from therapy.memory import store as store_module
from therapy.voice.protocol import session_state_message
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock


def test_a_spoken_reply_reads_back_as_voice_over_the_api(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "voice", "en", "How are you?")
    turn_id = store.add_turn(session_id, "assistant", "voice", "en", "Glad you asked.")

    before = client.get(f"/api/sessions/{session_id}").json()["turns"]
    reply = next(turn for turn in before if turn["id"] == turn_id)
    assert reply["role"] == "assistant"
    assert reply["has_audio"] is False, (
        "the reply starts text-only — the bug under test"
    )
    assert reply["peaks"] is None
    # With no audio archived, the endpoint has nothing to serve.
    assert (
        client.get(f"/api/sessions/{session_id}/turns/{turn_id}/audio").status_code
        == 404
    )

    store.set_turn_audio(
        session_id, turn_id, b"\x00\x00\x01\x00\xff\xff", sample_rate=24000
    )

    after = client.get(f"/api/sessions/{session_id}").json()["turns"]
    reply = next(turn for turn in after if turn["id"] == turn_id)
    assert reply["has_audio"] is True
    assert isinstance(reply["peaks"], str)
    assert reply["peaks"]

    served = client.get(f"/api/sessions/{session_id}/turns/{turn_id}/audio")
    assert served.status_code == 200
    assert served.content[:4] == b"RIFF"  # a real WAV, not an empty body


@pytest.mark.parametrize(("role", "rate", "frames"), [
    ("user", 16000, 80480),
    ("assistant", 24000, 808800),
])
def test_duration_matches_archived_frames(
    data_dir: Path, client: HttpTestClient, role: str, rate: int, frames: int
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    audio = b"\x01\x02" * frames
    if role == "user":
        turn_id = store.add_turn(
            session_id, role, "voice", "en", "Words", audio=audio, sample_rate=rate
        )
    else:
        turn_id = store.add_turn(session_id, role, "voice", "en", "Words")
        assert store.set_turn_audio(session_id, turn_id, audio, rate)

    url = f"/api/sessions/{session_id}/turns/{turn_id}/audio"
    served = client.get(url)
    assert served.status_code == 200
    with wave.open(BytesIO(served.content), "rb") as wav:
        assert (wav.getnframes(), wav.getframerate()) == (frames, rate)
        duration = wav.getnframes() * 1000 // wav.getframerate()
    turn = client.get(f"/api/sessions/{session_id}").json()["turns"][0]
    assert turn["audio_duration_ms"] == duration
    with sqlite3.connect(store.db_path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(turns)")}
        assert "audio_duration_ms" not in columns
    replay = session_state_message(session_id, True, store.session_transcript(session_id))
    assert replay["turns"][0].get("audio_duration_ms") == duration


def test_duration_of_an_archive_from_before_duration_was_stored(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(session_id, "user", "voice", "en", "An older recording")
    relative = Path("audio") / session_id / f"{turn_id}.wav"
    target = data_dir / relative
    target.parent.mkdir(parents=True)
    with wave.open(str(target), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\x02" * 42_000)
    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            "UPDATE turns SET audio_path = ? WHERE id = ?", (str(relative), turn_id)
        )

    turn = client.get(f"/api/sessions/{session_id}").json()["turns"][0]
    assert turn["audio_duration_ms"] == 5250
    replay = session_state_message(session_id, True, store.session_transcript(session_id))
    assert replay["turns"][0].get("audio_duration_ms") == 5250


def test_audio_endpoint_serves_wav_byte_ranges(data_dir: Path, client: HttpTestClient) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", "Words", audio=bytes(range(64)), sample_rate=16000
    )
    url = f"/api/sessions/{session_id}/turns/{turn_id}/audio"
    archive = store.turn_audio_path(session_id, turn_id)
    assert archive is not None
    wav = archive.read_bytes()

    partial = client.get(url, headers={"Range": "bytes=40-51"})
    assert partial.status_code == 206
    assert partial.content == wav[40:52]
    assert partial.headers["content-type"] == "audio/wav"
    assert partial.headers["content-length"] == "12"
    assert partial.headers["accept-ranges"] == "bytes"
    assert partial.headers["content-range"] == f"bytes 40-51/{len(wav)}"

    outside = client.get(url, headers={"Range": f"bytes={len(wav)}-"})
    assert outside.status_code == 416
    assert outside.headers["content-range"] == f"bytes */{len(wav)}"


def test_audio_endpoint_serves_full_and_seek_byte_ranges_for_long_wav(
    data_dir: Path, client: HttpTestClient
) -> None:
    """Seeking near the end of an archived WAV depends on 206 byte ranges end-to-end.

    Checks the full FastAPI app + middleware stack on a realistic 10-second archive:
    full GET advertises Accept-Ranges without compression, browser probe (`bytes=0-1`),
    open-ended (`bytes=0-`), 95%-seek range, and suffix (`bytes=-256`) all return 206
    with exact byte slices and headers.
    """
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    sample_rate = 16000
    seconds = 10
    # Distinct non-repeating 16-bit PCM frames so any wrong byte offset fails loudly.
    pcm = b"".join(struct.pack("<H", index % 65536) for index in range(sample_rate * seconds))
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", "Long voice note", audio=pcm, sample_rate=sample_rate
    )
    url = f"/api/sessions/{session_id}/turns/{turn_id}/audio"
    archive = store.turn_audio_path(session_id, turn_id)
    assert archive is not None
    wav = archive.read_bytes()
    total = len(wav)
    assert total > 320_000

    full = client.get(url)
    assert full.status_code == 200
    assert full.headers["content-type"] == "audio/wav"
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["content-length"] == str(total)
    assert "content-encoding" not in full.headers
    assert full.content == wav

    probe = client.get(url, headers={"Range": "bytes=0-1"})
    assert probe.status_code == 206
    assert probe.headers["accept-ranges"] == "bytes"
    assert probe.headers["content-range"] == f"bytes 0-1/{total}"
    assert probe.headers["content-length"] == "2"
    assert probe.content == wav[:2]

    open_ended = client.get(url, headers={"Range": "bytes=0-"})
    assert open_ended.status_code == 206
    assert open_ended.headers["accept-ranges"] == "bytes"
    assert open_ended.headers["content-range"] == f"bytes 0-{total - 1}/{total}"
    assert open_ended.headers["content-length"] == str(total)
    assert open_ended.content == wav

    seek_start = int(total * 0.95)
    seek_end = total - 1
    near_end = client.get(url, headers={"Range": f"bytes={seek_start}-{seek_end}"})
    assert near_end.status_code == 206
    assert near_end.headers["accept-ranges"] == "bytes"
    assert near_end.headers["content-range"] == f"bytes {seek_start}-{seek_end}/{total}"
    assert near_end.headers["content-length"] == str(seek_end - seek_start + 1)
    assert near_end.content == wav[seek_start : seek_end + 1]

    tail = client.get(url, headers={"Range": "bytes=-256"})
    assert tail.status_code == 206
    assert tail.headers["accept-ranges"] == "bytes"
    assert tail.headers["content-range"] == f"bytes {total - 256}-{total - 1}/{total}"
    assert tail.headers["content-length"] == "256"
    assert tail.content == wav[-256:]


def test_owner_data_enrollment_preserves_archived_duration(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from therapy.server import app as app_module

    service = DataSovereignty(data_dir)
    session_id = service.store.create_session()
    service.store.add_turn(
        session_id, "user", "voice", "en", "Words", audio=b"\x01\x02" * 8000
    )
    service.store.invalidate_connections()
    service.model.invalidate_connections()
    owner = DataDirOwnership.take(ownership_lock(data_dir / "voice-workers.json"))
    assert owner is not None
    try:
        state = DataOperations(data_dir).initialize(owner, boot_id=str(uuid4()))
    finally:
        owner.release()
    assert state.phase == "BOOT"
    with sqlite3.connect(service.db_path) as connection:
        [archive] = connection.execute(
            "SELECT audio_path FROM turns WHERE session_id = ?", (session_id,)
        ).fetchone()
    with wave.open(str(data_dir / archive), "rb") as wav:
        assert wav.getnframes() * 1000 // wav.getframerate() == 500

    # Exercise published format-3 data through the session endpoint.
    def read_control_format(root: Path | None = None) -> int:
        return check_compatibility(root, supported=CONTROL_FORMAT_VERSION)

    monkeypatch.setattr(store_module, "check_compatibility", read_control_format)
    monkeypatch.setattr(database, "check_compatibility", read_control_format)
    # A lifespan would take ownership of the fixture root.
    client = cast(httpx.Client, TestClient(app_module.app))
    try:
        response = client.get(f"/api/sessions/{session_id}")
    finally:
        client.close()
    assert response.status_code == 200
    assert response.json()["turns"][0]["audio_duration_ms"] == 500


def test_duration_is_cached_until_the_archive_changes(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", "Words", audio=b"\x01\x02" * 8000
    )
    archive = store.turn_audio_path(session_id, turn_id)
    assert archive is not None
    url = f"/api/sessions/{session_id}"

    with patch.object(Path, "open", autospec=True, side_effect=Path.open) as open_path:
        assert client.get(url).json()["turns"][0]["audio_duration_ms"] == 500
        assert client.get(url).json()["turns"][0]["audio_duration_ms"] == 500
        assert open_path.call_args_list.count(call(archive, "rb")) == 1

    original = archive.stat()
    with wave.open(str(archive), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\x02" * 8000)
    changed_mtime_ns = original.st_mtime_ns + 1_000_000_000
    os.utime(archive, ns=(original.st_atime_ns, changed_mtime_ns))
    assert archive.stat().st_size == original.st_size
    assert client.get(url).json()["turns"][0]["audio_duration_ms"] == 1000

    with wave.open(str(archive), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\x02" * 16000)
    os.utime(archive, ns=(original.st_atime_ns, changed_mtime_ns))
    assert archive.stat().st_mtime_ns == changed_mtime_ns
    assert client.get(url).json()["turns"][0]["audio_duration_ms"] == 2000


def test_live_duration_releases_a_lookup_only_connection(data_dir: Path) -> None:
    class TrackedStore(MemoryStore):
        @property
        def connection(self) -> sqlite3.Connection | None:
            return getattr(self._thread_local, "conn", None)

    store = TrackedStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", "Words", audio=b"\x01\x02" * 8000
    )

    def lookup_on_worker() -> None:
        assert store.turn_audio_duration_ms(session_id, turn_id) == 500
        assert store.connection is None
        with store.read_snapshot():
            connection = store.connection
            assert store.turn_audio_duration_ms(session_id, turn_id) == 500
            assert store.connection is connection

    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(lookup_on_worker).result(timeout=10)


def test_history_resolves_a_shared_archive_directory_once(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    for _ in range(8):
        store.add_turn(
            session_id, "user", "voice", "en", "Words", audio=b"\x01\x02" * 8000
        )
    url = f"/api/sessions/{session_id}"
    client.get(url).raise_for_status()
    directory = data_dir / "audio" / session_id

    with patch.object(Path, "resolve", autospec=True, side_effect=Path.resolve) as resolve_path:
        turns = client.get(url).json()["turns"]

    assert [turn["audio_duration_ms"] for turn in turns] == [500] * 8
    assert sum(
        call_args.args[0] == directory or call_args.args[0].parent == directory
        for call_args in resolve_path.call_args_list
    ) == 1


@pytest.mark.parametrize("inside_audio_root", [True, False])
def test_history_checks_archive_symlink_targets(
    data_dir: Path, client: HttpTestClient, inside_audio_root: bool
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", "Words", audio=b"\x01\x02" * 8000
    )
    archive = store.turn_audio_path(session_id, turn_id)
    assert archive is not None
    url = f"/api/sessions/{session_id}"
    assert client.get(url).json()["turns"][0]["audio_duration_ms"] == 500

    target = (data_dir / "audio" if inside_audio_root else data_dir) / "moved.wav"
    archive.rename(target)
    archive.symlink_to(target)

    expected = 500 if inside_audio_root else None
    assert client.get(url).json()["turns"][0].get("audio_duration_ms") == expected


def test_history_checks_archive_path_again_before_a_cold_read(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", "Words", audio=b"\x01\x02" * 8000
    )
    archive = store.turn_audio_path(session_id, turn_id)
    assert archive is not None

    outside_directory = data_dir / "outside"
    outside_directory.mkdir()
    with wave.open(str(outside_directory / archive.name), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\x02" * 32000)

    stat_path = os.stat
    replaced = False

    def stat_after_directory_move(
        path: str | bytes | int | os.PathLike[str] | os.PathLike[bytes],
        *, dir_fd: int | None = None, follow_symlinks: bool = True,
    ) -> os.stat_result:
        nonlocal replaced
        if not replaced and not follow_symlinks and path == str(archive):
            replaced = True
            archive.parent.rename(data_dir / "previous")
            archive.parent.symlink_to(outside_directory, target_is_directory=True)
        return stat_path(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "stat", stat_after_directory_move)
        turn = client.get(f"/api/sessions/{session_id}").json()["turns"][0]
    assert replaced
    assert turn.get("audio_duration_ms") is None


@pytest.mark.parametrize(
    ("riff_size", "data_size", "physical_bytes"),
    [
        pytest.param(36 + 1920000, 1920000, 160000, id="five-of-sixty-seconds"),
        pytest.param(36 + 1920000, 1920000, 0, id="header-without-pcm"),
        pytest.param(36 + 160000, 1920000, 160000, id="data-outside-riff"),
        pytest.param(36 + 160002, 160001, 160002, id="partial-frame"),
    ],
)
def test_archive_duration_is_unknown_for_inconsistent_wav_extents(
    data_dir: Path, client: HttpTestClient, riff_size: int, data_size: int, physical_bytes: int
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", "Words", audio=b"\x01\x02",
    )
    archive = store.turn_audio_path(session_id, turn_id)
    assert archive is not None
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", riff_size, b"WAVE", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16,
        b"data", data_size,
    )
    archive.write_bytes(header + b"\x01" * physical_bytes)

    turn = client.get(f"/api/sessions/{session_id}").json()["turns"][0]
    assert turn.get("audio_duration_ms") is None
    assert store.turn_audio_duration_ms(session_id, turn_id) is None


def _write_pcm_archive(path: Path, rate: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\x02" * 8000)


@pytest.mark.parametrize("replace_inode", [True, False], ids=["atomic-replace", "in-place"])
def test_archive_duration_changes_when_size_and_mtime_are_preserved(
    data_dir: Path, client: HttpTestClient, replace_inode: bool
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", "Words", audio=b"\x01\x02" * 8000,
    )
    archive = store.turn_audio_path(session_id, turn_id)
    assert archive is not None
    url = f"/api/sessions/{session_id}"
    assert client.get(url).json()["turns"][0]["audio_duration_ms"] == 500
    assert store.turn_audio_duration_ms(session_id, turn_id) == 500
    previous = archive.stat()

    output = archive.with_suffix(".next") if replace_inode else archive
    _write_pcm_archive(output, 8000)
    os.utime(output, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    if replace_inode:
        output.replace(archive)

    current = archive.stat()
    assert current.st_mtime_ns == previous.st_mtime_ns
    assert current.st_size == previous.st_size
    assert (current.st_ino != previous.st_ino) is replace_inode
    assert client.get(url).json()["turns"][0]["audio_duration_ms"] == 1000
    assert store.turn_audio_duration_ms(session_id, turn_id) == 1000


def test_cold_duration_read_rejects_a_replacement_between_stat_and_open(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", "Words", audio=b"\x01\x02" * 8000,
    )
    archive = store.turn_audio_path(session_id, turn_id)
    assert archive is not None
    replacement = archive.with_suffix(".next")
    _write_pcm_archive(replacement, 8000)
    stat_path = os.stat
    swapped = False

    def swap_after_stat(
        path: str | bytes | int | os.PathLike[str] | os.PathLike[bytes],
        *, dir_fd: int | None = None, follow_symlinks: bool = True,
    ) -> os.stat_result:
        nonlocal swapped
        metadata = stat_path(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        if not swapped and not follow_symlinks and path == str(archive):
            swapped = True
            replacement.replace(archive)
        return metadata

    url = f"/api/sessions/{session_id}"
    with monkeypatch.context() as scoped:
        scoped.setattr(os, "stat", swap_after_stat)
        turn = client.get(url).json()["turns"][0]

    assert swapped
    assert turn.get("audio_duration_ms") is None
    assert client.get(url).json()["turns"][0]["audio_duration_ms"] == 1000


@pytest.mark.parametrize("junk_size", [8192, 8193])
def test_archive_duration_reads_past_large_wav_metadata(
    data_dir: Path, client: HttpTestClient, junk_size: int
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", "Words", audio=b"\x01\x02" * 8000,
    )
    archive = store.turn_audio_path(session_id, turn_id)
    assert archive is not None
    wav_bytes = archive.read_bytes()
    junk = b"JUNK" + struct.pack("<I", junk_size) + b"x" * junk_size + b"\0" * (junk_size & 1)
    body = wav_bytes[8:12] + junk + wav_bytes[12:]
    archive.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)

    with wave.open(str(archive), "rb") as wav:
        assert (wav.getnframes(), wav.getframerate()) == (8000, 16000)
    turn = client.get(f"/api/sessions/{session_id}").json()["turns"][0]
    assert turn["audio_duration_ms"] == 500
    assert store.turn_audio_duration_ms(session_id, turn_id) == 500
