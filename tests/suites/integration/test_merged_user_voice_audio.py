"""One reply answering several voice messages plays them back as one recording.

Three archived user recordings (1.0 s at 440 Hz, 1.2 s at 660 Hz, 0.8 s at 880 Hz)
are answered by one reply through the store's own write (`commit_answer` with
`covered_turn_ids`), as Phase 1 floor-hold coalescing stores them. The merged
recording is the three archives end to end: every sample in place, nothing
inserted, dropped or repeated, so its length is exactly the sum of theirs.
"""

from __future__ import annotations

import sqlite3
import wave
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Final, cast

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.utils.accounts_mode import accounts_required
from tests.utils.type_contracts import HttpTestClient
from therapy.accounts.catalog import catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.memory import MemoryStore
from therapy.server import app as app_mod
from therapy.voice.protocol import session_state_message

pytestmark = pytest.mark.integration

RATE: Final = 16_000
PIECES: Final = ((440, 1.0, "Part one."), (660, 1.2, "Part two."), (880, 0.8, "Part three."))
ISSUER: Final = "https://issuer.test"


def _tone(frequency: int, seconds: float, rate: int = RATE) -> np.ndarray:
    times = np.arange(round(seconds * rate)) / rate
    return (np.sin(2 * np.pi * frequency * times) * 12_000).astype("<i2")


def _dominant_hz(samples: np.ndarray, rate: int = RATE) -> float:
    spectrum = np.abs(np.fft.rfft(samples.astype(np.float64)))
    return float(np.fft.rfftfreq(len(samples), 1 / rate)[int(np.argmax(spectrum))])


def _seed(store: MemoryStore) -> tuple[str, list[int], int, list[np.ndarray]]:
    session_id = store.create_session()
    tones = [_tone(frequency, seconds) for frequency, seconds, _ in PIECES]
    turns = [
        store.add_turn(
            session_id, "user", "voice", "en", text,
            audio=tone.tobytes(), client_turn_id=f"{session_id}-piece-{index}",
        )
        for index, ((_, _, text), tone) in enumerate(zip(PIECES, tones, strict=True))
    ]
    stored = store.commit_answer(
        session_id, turns[-1], "text", "en", "One answer to all three.",
        covered_turn_ids=turns[:-1],
    )
    return session_id, turns, stored.turn_id, tones


def _merged_url(session_id: str, ids: list[int] | list[str]) -> str:
    return f"/api/sessions/{session_id}/turns/merged-audio?ids={','.join(map(str, ids))}"


def _frames(body: bytes) -> tuple[np.ndarray, int, int, int]:
    with wave.open(BytesIO(body), "rb") as wav:
        frames = wav.readframes(wav.getnframes())
        return (
            np.frombuffer(frames, dtype="<i2"),
            wav.getframerate(),
            wav.getnchannels(),
            wav.getsampwidth(),
        )


def test_the_merged_recording_is_every_piece_end_to_end(
    data_dir: Path, client: HttpTestClient
) -> None:
    """Reddening values: a separator or padding (more samples than the pieces), a
    dropped or repeated block (a sample out of place), pieces out of order (the
    wrong tone in a segment), a header whose sizes do not match its data."""
    store = MemoryStore(data_dir)
    session_id, turns, _, tones = _seed(store)

    served = client.get(_merged_url(session_id, turns))

    assert served.status_code == 200, served.text
    assert served.headers["content-type"] == "audio/wav"
    assert served.headers["cache-control"] == "private, max-age=3600"
    body = served.content
    assert body[:4] == b"RIFF"
    assert body[8:12] == b"WAVE"
    assert int.from_bytes(body[4:8], "little") == len(body) - 8
    samples, rate, channels, width = _frames(body)
    assert (rate, channels, width) == (RATE, 1, 2)
    expected = np.concatenate(tones)
    assert len(samples) == 48_000 == len(expected)
    assert len(samples) * 1000 // rate == 3000
    assert np.array_equal(samples, expected), "a sample is not where its piece put it"
    offset = 0
    for (frequency, _, _), tone in zip(PIECES, tones, strict=True):
        segment = samples[offset : offset + len(tone)]
        assert abs(_dominant_hz(segment) - frequency) <= 2, (frequency, offset)
        offset += len(tone)


def test_the_merged_recording_answers_byte_ranges(
    data_dir: Path, client: HttpTestClient
) -> None:
    """Safari plays only media it can fetch by range. Reddening values: a 200 to a
    range, the wrong bytes, a missing Content-Range."""
    store = MemoryStore(data_dir)
    session_id, turns, _, _ = _seed(store)
    url = _merged_url(session_id, turns)
    whole = client.get(url).content

    partial = client.get(url, headers={"Range": "bytes=0-1"})
    assert partial.status_code == 206
    assert partial.content == whole[:2]
    assert partial.headers["content-range"] == f"bytes 0-1/{len(whole)}"
    assert partial.headers["accept-ranges"] == "bytes"
    tail = client.get(url, headers={"Range": "bytes=-100"})
    assert tail.status_code == 206
    assert tail.content == whole[-100:]
    beyond = client.get(url, headers={"Range": f"bytes={len(whole)}-"})
    assert beyond.status_code == 416
    assert beyond.headers["content-range"] == f"bytes */{len(whole)}"


def test_a_piece_at_another_rate_is_converted_not_sped_up(
    data_dir: Path, client: HttpTestClient
) -> None:
    """A piece archived at 24 kHz joins a 16 kHz recording at 16 kHz: its length and
    its pitch survive. Reddening values: its frames copied as they are (1.5x longer,
    pitch 2/3), or the request refused."""
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    first = store.add_turn(
        session_id, "user", "voice", "en", "Here", audio=_tone(440, 1.0).tobytes()
    )
    second = store.add_turn(
        session_id, "user", "voice", "en", "There",
        audio=_tone(660, 1.0, 24_000).tobytes(), sample_rate=24_000,
    )

    served = client.get(_merged_url(session_id, [first, second]))

    assert served.status_code == 200, served.text
    samples, rate, _, _ = _frames(served.content)
    assert rate == RATE
    assert len(samples) == 2 * RATE
    assert abs(_dominant_hz(samples[:RATE]) - 440) <= 2
    assert abs(_dominant_hz(samples[RATE + 800 : 2 * RATE - 800]) - 660) <= 2


def test_merging_takes_only_this_sessions_user_recordings(
    data_dir: Path, client: HttpTestClient
) -> None:
    """Reddening values: any of these served (a 200), or a malformed list read as far
    as it parses."""
    store = MemoryStore(data_dir)
    session_id, turns, reply, _ = _seed(store)
    other_session, other_turns, _, _ = _seed(store)
    silent = store.add_turn(session_id, "user", "voice", "en", "No archive")

    for ids, status in (
        ([turns[0], other_turns[1]], 404),  # another conversation's recording
        ([turns[0], reply], 404),  # a reply, not a user recording
        ([turns[0], 9_999_999], 404),  # no such turn
        ([turns[0], silent], 404),  # a user turn without an archive
        ([turns[0]] * 2, 400),  # one piece twice
        ([*turns, *other_turns, *turns, *other_turns][:11], 400),  # more than ten
        (["a", "b"], 400),
        ([], 400),
        ([str(turns[0]), ""], 400),
        (["-1"], 400),
        ([str(2**63)], 400),
    ):
        response = client.get(_merged_url(session_id, ids))
        assert response.status_code == status, (ids, response.status_code, response.text)
    assert client.get(_merged_url(other_session, turns)).status_code == 404
    assert client.get(_merged_url("no-such-session", turns)).status_code == 404
    assert client.get("/api/sessions/x/turns/merged-audio").status_code in (400, 422)


@pytest.fixture
def member_and_owner(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[HttpTestClient, HttpTestClient, HttpTestClient]]:
    def browser(token: str | None) -> HttpTestClient:
        made = TestClient(app_mod.app, base_url="https://testserver")
        made.portal = cast(TestClient, client).portal
        typed = cast(HttpTestClient, made)
        if token is not None:
            typed.headers["cookie"] = f"{SESSION_COOKIE}={token}"
        return typed

    with accounts_required(monkeypatch):
        catalog = catalog_for(data_dir)
        owner_invite, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
        owner = catalog.sign_in_with_provider(ISSUER, "owner", None, invitation=owner_invite)
        member_invite, _ = catalog.create_invitation(ttl_seconds=3600)
        member = catalog.sign_in_with_provider(ISSUER, "member", None, invitation=member_invite)
        yield (
            browser(catalog.issue_session(owner, method="test")),
            browser(catalog.issue_session(member, method="test")),
            browser(None),
        )


def test_another_account_cannot_hear_the_merged_recording(
    data_dir: Path, member_and_owner: tuple[HttpTestClient, HttpTestClient, HttpTestClient]
) -> None:
    """Reddening values: the member or a signed-out browser served the owner's audio."""
    owner, member, anonymous = member_and_owner
    session_id, turns, _, _ = _seed(MemoryStore(data_dir))
    url = _merged_url(session_id, turns)

    assert owner.get(url).status_code == 200
    assert member.get(url).status_code == 404
    assert anonymous.get(url).status_code == 401


def test_the_transcript_names_the_reply_covering_each_piece(
    data_dir: Path, client: HttpTestClient
) -> None:
    """Every piece the one reply answers names it, the newest one too (the store links
    that one through the reply's `answers_turn_id`, not through `covered_by_reply`).
    A reply answering a single message names nothing: it merges nothing. The rows
    themselves are not changed by being read or merged.
    Reddening values: the newest piece without the reply's id (a merged bubble one
    piece short), a single answered turn carrying one, a stored row rewritten."""
    store = MemoryStore(data_dir)
    session_id, turns, reply, _ = _seed(store)
    single = store.add_turn(session_id, "user", "voice", "en", "Alone", audio=_tone(440, 0.5).tobytes())
    store.commit_answer(session_id, single, "text", "en", "Answered alone.")
    typed = store.add_turn(session_id, "user", "text", "en", "Typed")

    def rows() -> list[tuple[object, ...]]:
        with sqlite3.connect(store.db_path) as connection:
            return connection.execute(
                "SELECT id, role, text, audio_path, covered_by_reply, answers_turn_id"
                " FROM turns WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()

    before = rows()
    detail = client.get(f"/api/sessions/{session_id}").json()
    client.get(_merged_url(session_id, turns))
    by_id = {turn["id"]: turn for turn in detail["turns"]}

    assert [by_id[turn].get("covered_by_reply") for turn in turns] == [reply] * 3
    assert "covered_by_reply" not in by_id[reply]
    assert "covered_by_reply" not in by_id[single]
    assert "covered_by_reply" not in by_id[typed]
    frame = session_state_message(session_id, True, store.session_transcript(session_id))
    assert [turn.get("covered_by_reply") for turn in frame["turns"][:3]] == [reply] * 3
    assert rows() == before
    for turn in turns:
        single_audio = client.get(f"/api/sessions/{session_id}/turns/{turn}/audio")
        assert single_audio.status_code == 200
