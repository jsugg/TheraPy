import sqlite3
import threading
import uuid
from contextlib import closing
from pathlib import Path
from typing import Literal

import pytest

import therapy.memory.store as store_module
from tests.utils.hosted_session import hosted_session
from tests.utils.presentation_order import (
    SENT_ORDER,
    seed_reply_between_two_utterances,
)
from tests.utils.type_contracts import HttpTestClient
from therapy.memory import MemoryStore
from therapy.server.app import SessionResolution, resolve_session
from therapy.voice import live


def test_sessions_returns_seeded_session_with_turn_count(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "I felt calm.")
    store.add_turn(session_id, "assistant", "text", "en", "What helped?")
    store.end_session(session_id, "The user felt calm.")

    response = client.get("/api/sessions")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["sessions"]) == 1
    session = payload["sessions"][0]
    assert session["id"] == session_id
    assert session["ended_at"] is not None
    assert session["summary"] == "The user felt calm."
    assert session["turn_count"] == 2


def test_sessions_counts_a_viable_voice_intake_without_turns(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = uuid.uuid4().hex
    store.accept_voice_intake(
        session_id, "accepted-voice-turn", b"\x01\x00" * 8, 16_000
    )

    [session] = client.get("/api/sessions").json()["sessions"]

    assert session["id"] == session_id
    assert session["voice_intake_count"] == 1
    assert session["turn_count"] == 0


@pytest.mark.parametrize("terminal_state", ["unheard", "failed"])
def test_sessions_excludes_nonviable_voice_intakes(
    terminal_state: Literal["unheard", "failed"],
    data_dir: Path,
    client: HttpTestClient,
) -> None:
    store = MemoryStore(data_dir)
    session_id = uuid.uuid4().hex
    store.accept_voice_intake(
        session_id, f"{terminal_state}-voice-turn", b"\x01\x00" * 8, 16_000
    )
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="test")
    assert store.finish_voice_intake(
        claim.client_turn_id,
        terminal_state,
        claim_token=claim.claim_token or "",
    )
    if terminal_state == "failed":
        # Earlier builds cleared failed PCM. That row still has nothing to retry.
        with closing(sqlite3.connect(data_dir / "therapy-v2.db")) as database, database:
            database.execute(
                "UPDATE voice_intake SET pcm = X'' WHERE client_turn_id = ?",
                (claim.client_turn_id,),
            )

    [session] = client.get("/api/sessions").json()["sessions"]

    assert session["id"] == session_id
    assert session["voice_intake_count"] == 0


def test_a_failed_recording_with_retained_pcm_remains_listed_for_retry(
    data_dir: Path, client: HttpTestClient,
) -> None:
    store = MemoryStore(data_dir)
    session_id = uuid.uuid4().hex
    store.accept_voice_intake(session_id, "needs-retry", b"\x01\x00" * 8, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="test")
    assert store.finish_voice_intake(
        claim.client_turn_id, "failed", claim_token=claim.claim_token or ""
    )

    [session] = client.get("/api/sessions").json()["sessions"]
    assert session["id"] == session_id
    assert session["voice_intake_count"] == 1
    assert session["turn_count"] == 0
    detail = client.get(f"/api/sessions/{session_id}").json()
    [intake] = detail["voice_intakes"]
    assert intake["status"] == "failed"
    assert intake["retryable"] is True
    assert "pcm" not in intake


def test_sessions_reports_zero_voice_intakes_for_an_ordinary_transcript(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "An ordinary turn.")

    [session] = client.get("/api/sessions").json()["sessions"]

    assert session["id"] == session_id
    assert session["voice_intake_count"] == 0


@pytest.mark.parametrize(
    ("created_at", "expected_age_ms"),
    [
        ("2026-11-03T12:00:00.000000+00:00", 10_000),
        ("2026-11-03T12:00:15.000000+00:00", 0),
    ],
    ids=["ten-seconds-old", "future-created-at"],
)
def test_session_detail_projects_voice_intake_age_from_the_server_clock(
    created_at: str,
    expected_age_ms: int,
    data_dir: Path,
    client: HttpTestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(data_dir)
    session_id = uuid.uuid4().hex
    monkeypatch.setattr(store_module, "_utc_now", lambda: created_at)
    store.accept_voice_intake(session_id, "aged-voice-turn", b"\x01\x00" * 8, 16_000)
    monkeypatch.setattr(
        store_module,
        "_utc_now",
        lambda: "2026-11-03T12:00:10.000000+00:00",
    )

    [intake] = client.get(f"/api/sessions/{session_id}").json()["voice_intakes"]

    assert intake["age_ms"] == expected_age_ms


def test_session_detail_returns_turns_in_order(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_timestamps = (
        "2026-08-11T03:18:27.933912+00:00",
        "2026-08-11T03:18:27.933871+00:00",
    )
    timestamps = iter(turn_timestamps)
    monkeypatch.setattr(store_module, "_utc_now", lambda: next(timestamps))
    first_turn_id = store.add_turn(
        session_id,
        "user",
        "voice",
        "es",
        "Me sentí bien.",
    )
    second_turn_id = store.add_turn(
        session_id,
        "assistant",
        "text",
        "en",
        "What felt different?",
    )

    response = client.get(f"/api/sessions/{session_id}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["session"]["id"] == session_id
    assert [turn["ts"] for turn in payload["turns"]] == list(turn_timestamps)
    assert [turn["id"] for turn in payload["turns"]] == [
        first_turn_id,
        second_turn_id,
    ]
    assert [turn["text"] for turn in payload["turns"]] == [
        "Me sentí bien.",
        "What felt different?",
    ]


def test_session_detail_shows_utterances_in_the_order_they_were_sent(
    data_dir: Path, client: HttpTestClient
) -> None:
    """AC-3: a reopened conversation reads in send order, not archive order.

    Observation window: one session-detail read after both exchanges commit,
    where the first reply was archived before the second utterance's words.
    """
    store = MemoryStore(data_dir)
    session_id = uuid.uuid4().hex
    seed_reply_between_two_utterances(store, session_id)

    response = client.get(f"/api/sessions/{session_id}")

    assert response.status_code == 200
    turns = response.json()["turns"]
    assert [turn["text"] for turn in turns] == list(SENT_ORDER)
    assert [turn["role"] for turn in turns] == [
        "user",
        "user",
        "assistant",
        "assistant",
    ]
    assert [turn["presentation_seq"] for turn in turns] == [1, 2, 3, 4]


def test_session_detail_returns_404_for_unknown_id(client: HttpTestClient) -> None:
    response = client.get("/api/sessions/unknown")

    assert response.status_code == 404
    assert response.json() == {"detail": "Session not found"}


def test_session_detail_exposes_client_turn_identity_for_status_reconciliation(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "Canonical words.",
        client_turn_id="client-turn-status",
    )

    [turn] = client.get(f"/api/sessions/{session_id}").json()["turns"]

    assert turn["client_turn_id"] == "client-turn-status"


def test_session_detail_flags_audio_without_leaking_path(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "voice", "es", "Hola.", audio=b"\x01\x00" * 1600)
    store.add_turn(session_id, "assistant", "text", "es", "¿Cómo estás?")

    payload = client.get(f"/api/sessions/{session_id}").json()

    voice_turn, text_turn = payload["turns"]
    assert voice_turn["has_audio"] is True
    assert text_turn["has_audio"] is False
    assert "peaks" in voice_turn
    assert voice_turn["peaks"] is not None
    assert text_turn["peaks"] is None
    # The host filesystem path is internal — it must not reach the client.
    assert "audio_path" not in voice_turn


def test_turn_audio_endpoint_serves_wav_or_404(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    voice_turn = store.add_turn(
        session_id, "user", "voice", "es", "Hola.", audio=b"\x01\x00" * 1600
    )
    text_turn = store.add_turn(session_id, "assistant", "text", "es", "Hola.")
    other = store.create_session()

    ok = client.get(f"/api/sessions/{session_id}/turns/{voice_turn}/audio")
    assert ok.status_code == 200
    assert ok.headers["content-type"] == "audio/wav"
    assert ok.content[:4] == b"RIFF"  # a real WAV came back
    # No archived audio for a text turn; unknown turn ids 404 too.
    assert (
        client.get(f"/api/sessions/{session_id}/turns/{text_turn}/audio").status_code
        == 404
    )
    assert (
        client.get(f"/api/sessions/{session_id}/turns/999999/audio").status_code == 404
    )
    # A real turn id requested under the wrong session must not resolve.
    assert (
        client.get(f"/api/sessions/{other}/turns/{voice_turn}/audio").status_code == 404
    )


def test_a_session_can_be_pinned_and_unpinned(
    data_dir: Path, client: HttpTestClient
) -> None:
    """A pin: a session carries pinned state and it can be set.

    The list already groups pinned conversations; before the fix the server never
    said a session was pinned and offered no way to pin one. A fresh session reads
    unpinned; pinning it latches to the list; unpinning clears it.
    """
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "Keep this one.")

    listed = client.get("/api/sessions").json()["sessions"][0]
    assert listed["pinned"] is False, "a fresh session should not read as pinned"

    pinned = client.post(f"/api/sessions/{session_id}/pin", json={"pinned": True})
    assert pinned.status_code == 200
    assert pinned.json() == {"id": session_id, "pinned": True}
    after = client.get("/api/sessions").json()["sessions"][0]
    assert after["pinned"] is True, "the pin did not reach the list"

    unpinned = client.post(f"/api/sessions/{session_id}/pin", json={"pinned": False})
    assert unpinned.status_code == 200
    assert unpinned.json() == {"id": session_id, "pinned": False}
    cleared = client.get("/api/sessions").json()["sessions"][0]
    assert cleared["pinned"] is False, "the unpin did not reach the list"


def test_pinning_an_unknown_session_is_404(client: HttpTestClient) -> None:
    """A pin: pinning a session that does not exist must not silently succeed."""
    response = client.post("/api/sessions/unknown/pin", json={"pinned": True})
    assert response.status_code == 404
    assert response.json() == {"detail": "Session not found"}


def test_delete_session_endpoint_removes_one_session(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    doomed = store.create_session()
    store.add_turn(doomed, "user", "text", "en", "Erase this.")
    kept = store.create_session()

    response = client.delete(f"/api/sessions/{doomed}")
    assert response.status_code == 200
    result = response.json()
    assert result["deleted"] == doomed
    assert result["mode"] == "keep_knowledge"
    assert result["learned_knowledge_survives"] is True
    remaining = client.get("/api/sessions").json()["sessions"]

    assert [session["id"] for session in remaining] == [kept]
    assert client.delete("/api/sessions/nope").status_code == 404


def test_delete_session_refuses_while_pipeline_is_live(
    data_dir: Path, client: HttpTestClient
) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    with hosted_session(session_id):
        assert client.delete(f"/api/sessions/{session_id}").status_code == 409
    assert store.has_session(session_id)


def test_resumable_excludes_finalized_sessions(
    data_dir: Path, client: HttpTestClient
) -> None:
    assert client.get("/api/resumable").json() == {"session_id": None}

    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "es", "Hola.")

    assert client.get("/api/resumable").json() == {"session_id": session_id}

    store.end_session(session_id, "Greeted.")
    assert client.get("/api/resumable").json() == {"session_id": None}


def test_resolve_session_reports_what_the_connection_joins(tmp_path: Path) -> None:
    # Default launch resumes only an active session; explicit history selection
    # may still open a finalized transcript.
    store = MemoryStore(tmp_path)
    resumable = store.create_session(persona="luna")
    store.add_turn(resumable, "user", "text", "es", "Hola.")

    assert resolve_session(
        store, new_session=False, explicit=None
    ) == SessionResolution(
        resumable,
        True,
        persona="luna",
    )
    assert resolve_session(store, new_session=True, explicit=None) == SessionResolution(
        None, False
    )

    store.end_session(resumable, "Greeted.")
    assert resolve_session(
        store, new_session=False, explicit=None
    ) == SessionResolution(None, False)
    assert resolve_session(
        store, new_session=False, explicit=resumable
    ) == SessionResolution(
        resumable,
        True,
        persona="luna",
    )
    assert resolve_session(
        store, new_session=False, explicit="nope"
    ) == SessionResolution(None, False)


def test_resolve_session_fresh_when_nothing_resumable(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    assert resolve_session(
        store, new_session=False, explicit=None
    ) == SessionResolution(None, False)


def test_resolve_session_rejects_a_finalizer_only_live_owner(tmp_path: Path) -> None:
    """A finalizer lease cannot authorize recreation of an absent session."""
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    owner = live.claim(session_id, persona="alder")
    try:
        snapshot = live.snapshot(session_id)
        assert snapshot is not None
        assert snapshot.materialization_capability is None
        assert resolve_session(
            store, new_session=False, explicit=session_id
        ) == SessionResolution(None, False)
    finally:
        live.release(session_id, owner)


def test_resolve_session_prefers_a_concurrent_durable_transition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The durable recheck outranks a stale ephemeral capability snapshot."""
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    owner = live.claim(session_id, persona="alder", allow_materialization=True)
    real_has_session = store.has_session
    checks = 0

    def transition_to_durable(candidate: str) -> bool:
        nonlocal checks
        if candidate != session_id:
            return real_has_session(candidate)
        checks += 1
        if checks == 1:
            return False
        store.ensure_session(session_id, persona="luna")
        return real_has_session(candidate)

    monkeypatch.setattr(store, "has_session", transition_to_durable)
    try:
        resolution = resolve_session(store, new_session=False, explicit=session_id)
        live.mark_persisted(session_id, owner)
    finally:
        live.release(session_id, owner)

    assert checks == 2
    assert resolution == SessionResolution(session_id, True, persona="luna")


def test_rename_session_endpoint(data_dir: Path, client: HttpTestClient) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()

    ok = client.patch(
        f"/api/sessions/{session_id}", json={"title": "  Sueño y traba jo  "}
    )
    assert ok.status_code == 200
    assert ok.json()["title"] == "Sueño y traba jo"
    assert (
        client.patch(f"/api/sessions/{session_id}", json={"title": "  "}).status_code
        == 422
    )
    assert client.patch("/api/sessions/nope", json={"title": "x"}).status_code == 404

    assert store.sessions()[0]["title"] == "Sueño y traba jo"


class _InterleavingOwners(dict[str, object]):
    """Runs a rival claim inside `mark_persisted`'s read-modify-write.

    The window is real and unreachable by luck: `mark_persisted` runs on the
    worker thread that did the durable write, `claim` runs on the event loop,
    and the two touch the same entry. This makes the interleaving happen on
    purpose, at the one point where it costs ownership.
    """

    def __init__(self, rival: threading.Thread, window: float) -> None:
        super().__init__()
        self._rival = rival
        self._window = window
        self.interleaved = False

    def get(self, key: str, default: object = None) -> object:
        value = super().get(key, default)
        if not self.interleaved:
            self.interleaved = True
            self._rival.start()
            # Bounded wait for the rival to finish claiming. Under the lock it
            # cannot, and the timeout expiring is that exclusion being observed
            # rather than a delay being tolerated; unguarded, it finishes here.
            self._rival.join(self._window)
        return value


def test_marking_a_session_durable_cannot_undo_a_reconnects_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reconnect that claims mid-transition keeps the session it is writing to.

    Losing here is quiet and expensive: the new pipeline's finalizer becomes a
    no-op, and the review API stops seeing the session as active, so it will let
    it be deleted while a live pipeline is still writing turns into it.
    """
    session_id = uuid.uuid4().hex
    claimed: list[object] = []

    def claim_from_a_reconnect() -> None:
        claimed.append(live.claim(session_id, persona="luna"))

    rival = threading.Thread(target=claim_from_a_reconnect, name="reconnect-claim")
    owners = _InterleavingOwners(rival, 0.5)
    monkeypatch.setattr(live, "_owners", owners)

    first = live.claim(session_id, persona="alder", allow_materialization=True)
    live.mark_persisted(session_id, first)
    rival.join(5.0)

    assert owners.interleaved, "the rival claim never interleaved with the transition"
    assert not rival.is_alive(), "the reconnect's claim never returned"
    assert claimed, "the reconnect never completed its claim"
    assert live.owns(session_id, claimed[0]), (
        "recording the durable transition put the superseded owner back in place: "
        f"{live.snapshot(session_id)!r}"
    )


def test_a_reconnect_survives_its_lineage_turning_durable_mid_claim() -> None:
    """A lineage that persists between the recheck and the claim is not fatal.

    The offer path rechecks durability and then claims, with no await in
    between — but the durable write happens on a worker thread, so the window
    cannot be closed from the caller. Refusing the claim would end the
    reconnect over a race it cannot avoid, for a session that by then exists.
    """
    session_id = uuid.uuid4().hex
    first = live.claim(session_id, persona="alder", allow_materialization=True)
    snapshot = live.snapshot(session_id)
    assert snapshot is not None
    capability = snapshot.materialization_capability
    assert capability is not None
    assert live.consume_materialization(session_id, capability)
    live.mark_persisted(session_id, first)

    second = live.claim(
        session_id,
        persona="alder",
        allow_materialization=True,
        materialization_parent=capability,
    )
    try:
        assert live.owns(session_id, second)
        resumed = live.snapshot(session_id)
        assert resumed is not None
        assert resumed.materialization_capability is None, (
            "a durable session handed out authority to create itself again: "
            f"{resumed!r}"
        )
    finally:
        live.release(session_id, second)


def test_two_offers_for_one_ephemeral_session_both_get_it() -> None:
    """A flapping client posts the same ephemeral id twice; neither offer dies.

    Durability, not arity, is what stops a resurrection: while the lineage is
    still ephemeral there is no row to resurrect, and the second offer is
    exactly the reconnect this authority exists to serve.
    """
    session_id = uuid.uuid4().hex
    owner = live.claim(session_id, persona="alder", allow_materialization=True)
    try:
        snapshot = live.snapshot(session_id)
        assert snapshot is not None
        capability = snapshot.materialization_capability
        assert capability is not None
        assert live.consume_materialization(session_id, capability)
        assert live.consume_materialization(session_id, capability), (
            "the second offer for a still-ephemeral session was refused"
        )
        live.mark_persisted(session_id, owner)
        assert not live.consume_materialization(session_id, capability), (
            "a durable session was still offering authority to create itself"
        )
    finally:
        live.release(session_id, owner)
