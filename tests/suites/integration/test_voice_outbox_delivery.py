"""A released voice message the page could not send on its channel is delivered over HTTP.

Owner directive 2026-12-07: a message the user released is sent by the app, not parked
behind a card. The page posts it to its own conversation; the server accepts it exactly
as a channel's `audio_turn`: once per turn id, refused for a deleted conversation.
"""

from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tests.utils.type_contracts import HttpTestClient
from therapy.memory import MemoryStore
from therapy.server import app as app_module


def _api(store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> HttpTestClient:
    monkeypatch.setattr(app_module, "_store", lambda: store)
    monkeypatch.setattr(app_module, "_voice_gateway", None)
    return cast(HttpTestClient, TestClient(app_module.app))


def _post(api: HttpTestClient, session: str, turn: str, pcm: bytes) -> int:
    response = api.post(
        f"/api/sessions/{session}/voice-turns/{turn}",
        content=pcm,
        headers={"Content-Type": "application/octet-stream"},
    )
    return response.status_code


def test_a_released_recording_is_accepted_once_into_its_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    api = _api(store, monkeypatch)
    session = uuid4().hex
    pcm = b"\x15\x00\xeb\xff" * 8000

    assert _post(api, session, "released", pcm) == 202
    assert _post(api, session, "released", pcm) == 202

    intake = store.voice_intake("released")
    assert intake is not None
    assert intake.session_id == session
    assert intake.pcm == pcm
    assert intake.sample_rate == 16_000
    assert intake.state == "pending_transcription"
    assert len(store.session_voice_intakes(session)) == 1
    assert store.session_owes_voice_work(session) == frozenset({"released"})


@pytest.mark.parametrize(
    ("said", "kept"),
    [("hands_free", True), ("manual", False), ("", False), ("something-newer", False)],
)
def test_the_capture_mode_the_page_names_is_kept_with_the_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str, kept: bool,
) -> None:
    store = MemoryStore(tmp_path)
    api = _api(store, monkeypatch)
    session = uuid4().hex

    query = f"?capture_mode={said}" if said else ""
    assert _post(api, session, f"part{query}", b"\x15\x00" * 8000) == 202

    for intake in (
        store.voice_intake("part"),
        store.voice_intake("part", include_pcm=False),
        *store.claim_pending_voice_intakes(session, claimant="worker"),
    ):
        assert intake is not None
        assert intake.hands_free is kept


def test_other_audio_under_an_accepted_turn_id_is_a_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    api = _api(store, monkeypatch)
    session = uuid4().hex
    assert _post(api, session, "turn", b"\x01\x00" * 32) == 202
    assert _post(api, session, "turn", b"\x02\x00" * 32) == 409
    intake = store.voice_intake("turn")
    assert intake is not None
    assert intake.pcm == b"\x01\x00" * 32


def test_first_upload_stores_the_selected_persona_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    api = _api(store, monkeypatch)
    session = uuid4().hex
    pcm = b"\x15\x00\xeb\xff" * 8000

    assert _post(api, session, "first?persona=nico", pcm) == 202
    assert store.session_persona(session) == "nico"
    assert _post(api, session, "second?persona=luna", pcm) == 202
    assert store.session_persona(session) == "nico"
    intake = store.voice_intake("first")
    assert intake is not None
    assert intake.pcm == pcm


def test_a_deleted_conversation_refuses_the_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    api = _api(store, monkeypatch)
    session = uuid4().hex
    store.ensure_session(session)
    assert store.delete_session(session)
    assert _post(api, session, "late", b"\x01\x00" * 32) == 410
    assert store.voice_intake("late") is None


@pytest.mark.parametrize("pcm", [b"", b"\x01\x00\x02"])
def test_an_empty_or_torn_recording_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pcm: bytes,
) -> None:
    store = MemoryStore(tmp_path)
    api = _api(store, monkeypatch)
    assert _post(api, uuid4().hex, "turn", pcm) == 422
    assert store.voice_intake("turn") is None


def test_accepted_work_wakes_its_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    store = MemoryStore(tmp_path)
    api = _api(store, monkeypatch)
    woken: list[str] = []
    gateway = object.__new__(WorkerDispatcher)

    def wake(_self: WorkerDispatcher, session: str, account: object = None) -> None:
        del account
        woken.append(session)

    monkeypatch.setattr(WorkerDispatcher, "wake_intake_owner", wake)
    monkeypatch.setattr(app_module, "_voice_gateway", gateway)
    session = uuid4().hex
    assert _post(api, session, "turn", b"\x01\x00" * 32) == 202
    assert woken == [session]


def test_a_recording_longer_than_any_other_api_body_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    api = _api(store, monkeypatch)
    session = uuid4().hex
    pcm = b"\x15\x00\xeb\xff" * (16_000 * 40 // 2)
    assert len(pcm) > app_module.MAX_API_BODY_BYTES

    assert _post(api, session, "long", pcm) == 202

    intake = store.voice_intake("long")
    assert intake is not None
    assert intake.pcm == pcm


def test_a_recording_past_ten_minutes_is_refused_before_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    api = _api(store, monkeypatch)
    assert _post(api, uuid4().hex, "huge", b"\x01\x00" * (16_000 * 600 + 1)) == 413
    assert store.voice_intake("huge") is None



def test_an_invited_accounts_recording_wakes_that_account(
    data_dir: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.utils.accounts_mode import accounts_required
    from therapy.accounts.catalog import catalog_for
    from therapy.accounts.middleware import SESSION_COOKIE
    from therapy.voice.workers.dispatcher import WorkerDispatcher

    woken: list[tuple[str, object]] = []
    gateway = object.__new__(WorkerDispatcher)

    def wake(_self: WorkerDispatcher, session: str, account: object = None) -> None:
        woken.append((session, account))

    monkeypatch.setattr(WorkerDispatcher, "wake_intake_owner", wake)
    monkeypatch.setattr(app_module, "_voice_gateway", gateway)
    with accounts_required(monkeypatch):
        catalog = catalog_for(data_dir)
        owner_invite, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
        catalog.sign_in_with_provider("https://issuer.test", "owner", None, invitation=owner_invite)
        invite, _ = catalog.create_invitation(ttl_seconds=3600)
        member = catalog.sign_in_with_provider("https://issuer.test", "member", None, invitation=invite)
        browser = TestClient(app_module.app, base_url="https://testserver")
        browser.portal = client.portal
        signed_in = cast(HttpTestClient, browser)
        signed_in.headers["cookie"] = f"{SESSION_COOKIE}={catalog.issue_session(member, method='test')}"
        session = uuid4().hex
        signed_in.headers["X-Therapy-Account"] = "previous-account"
        assert _post(signed_in, session, "wrong-account", b"\x01\x00" * 32) == 403
        signed_in.headers["X-Therapy-Account"] = member
        assert _post(signed_in, session, "turn", b"\x01\x00" * 32) == 202
    assert woken == [(session, member)]


def test_a_live_upload_takes_only_a_conversation_already_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live page posts with `existing=1`. A new conversation's first turn is stored by its
    pipeline, with its persona and lease, so the route refuses it and the page uses its channel."""
    store = MemoryStore(tmp_path)
    api = _api(store, monkeypatch)
    pcm = b"\x01\x00" * 32
    unstored = uuid4().hex
    assert _post(api, f"{unstored}", "first?existing=1", pcm) == 404
    assert store.voice_intake("first") is None
    assert not store.has_session(unstored)

    stored = uuid4().hex
    store.ensure_session(stored)
    assert _post(api, stored, "next?existing=1", pcm) == 202
    intake = store.voice_intake("next")
    assert intake is not None
    assert intake.session_id == stored
    assert intake.pcm == pcm
