from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tests.utils.accounts_mode import accounts_required
from tests.utils.type_contracts import HttpTestClient
from tests.utils.voice_stream_client import CAPTURE, Client, serve, sha256
from therapy import extensions
from therapy.accounts.catalog import catalog_for
from therapy.extensions import (
    CaptureOnset,
    Extension,
    LifecycleOperation,
    PresentationReceipt,
)
from therapy.memory import MemoryStore
from therapy.server import app as app_mod

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("clean_app_singletons")]


@pytest.fixture
def install_extension() -> Iterator[None]:
    previous = extensions.get_extensions()
    try:
        yield
    finally:
        extensions.install_extensions(previous)


@pytest.mark.usefixtures("install_extension")
def test_receipt_endpoint_delivers_only_a_valid_answer(data_dir: Path) -> None:
    receipts: list[PresentationReceipt] = []
    extensions.install_extensions((Extension(on_presentation_receipt=receipts.append),))
    store = MemoryStore(data_dir)
    session = store.create_session()
    user = store.add_turn(session, "user", "text", "en", "Test question")
    answer = store.add_turn(session, "assistant", "text", "en", "Test answer")
    client = cast(HttpTestClient, TestClient(app_mod.app))
    receipt = {
        "kind": "text_displayed",
        "session_id": session,
        "answer_turn_id": answer,
        "client_session_epoch_id": "test-clock",
        "event_mono_ms": 26.25,
    }
    assert client.post("/api/presentation-receipts", json=receipt).status_code == 204
    assert client.post(
        "/api/presentation-receipts", json={**receipt, "answer_turn_id": user}
    ).status_code == 404
    assert client.post(
        "/api/presentation-receipts", json={**receipt, "session_id": uuid4().hex}
    ).status_code == 404
    [received] = receipts
    assert received.answer_turn_id == answer
    assert received.event_mono_ms == 26.25


@pytest.mark.usefixtures("install_extension")
def test_voice_upload_reports_onset_before_pcm_is_stored(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    seen: list[CaptureOnset] = []

    def on_onset(event: CaptureOnset) -> None:
        assert store.voice_intake(event.client_turn_id) is None
        seen.append(event)

    extensions.install_extensions((Extension(on_capture_onset=on_onset),))
    session = uuid4().hex
    pcm = b"\x01\x02" * 128
    client = cast(HttpTestClient, TestClient(app_mod.app))
    response = client.post(
        f"/api/sessions/{session}/voice-turns/test-upload",
        params={"client_session_epoch_id": "test-clock", "onset_mono_ms": "15.25"},
        content=pcm,
    )
    assert response.status_code == 202, response.text
    assert len(seen) == 1
    [event] = seen
    assert (event.session_id, event.client_turn_id) == (session, "test-upload")
    assert (event.client_session_epoch_id, event.onset_mono_ms) == ("test-clock", 15.25)
    recording = store.voice_intake("test-upload")
    assert recording is not None
    assert recording.pcm == pcm


@pytest.mark.usefixtures("install_extension")
def test_voice_stream_reports_onset_before_any_pcm(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    seen: list[CaptureOnset] = []

    def on_onset(event: CaptureOnset) -> None:
        assert store.voice_intake(event.client_turn_id) is None
        seen.append(event)

    extensions.install_extensions((Extension(on_capture_onset=on_onset),))
    session = uuid4().hex
    turn = uuid4().hex
    pcm = b"\x01\x02" * 128

    async def drive(url: str) -> None:
        client = await Client.open(url)
        try:
            await client.send({
                "type": "turn_begin", "turn_id": turn, "session_id": session,
                "slot": 0, "rate": 16000, "live": False, "capture": CAPTURE,
                "client_session_epoch_id": "stream-clock", "onset_mono_ms": 123.5,
            })
            progress = await client.expect("turn_progress", turn)
            assert "refused" not in progress
            assert len(seen) == 1
            [event] = seen
            assert (event.session_id, event.client_turn_id) == (session, turn)
            assert (event.client_session_epoch_id, event.onset_mono_ms) == ("stream-clock", 123.5)
            await client.frame(0, 0, pcm)
            ack = await client.end(turn, 0, 128, sha256(pcm))
            assert ack["status"] == "accepted"
        finally:
            await client.ws.close()

    with serve(app_mod.app) as server:
        asyncio.run(drive(server.url))
    recording = store.voice_intake(turn)
    assert recording is not None
    assert recording.pcm == pcm


@pytest.mark.parametrize("mode", ["keep_knowledge", "remove_derived"])
@pytest.mark.usefixtures("install_extension")
def test_session_delete_reports_policy_and_tombstone(data_dir: Path, mode: str) -> None:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "Test")
    states: list[tuple[str | None, str | None, bool]] = []

    def record(event: LifecycleOperation) -> None:
        assert event.kind == "session_delete"
        states.append((event.session_id, event.delete_mode, store.session_deleted(session_id)))

    extensions.install_extensions((Extension(before_lifecycle=record, after_lifecycle=record),))
    client = cast(HttpTestClient, TestClient(app_mod.app))
    response = client.delete(f"/api/sessions/{session_id}", params={"mode": mode})
    assert response.status_code == 200, response.text
    assert states == [(session_id, mode, False), (session_id, mode, True)]


@pytest.mark.usefixtures("install_extension")
def test_boot_recovery_unions_catalog_and_extension_intents(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.accounts import erase_recovery

    catalog = catalog_for(data_dir)
    invited, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    catalog.sign_in_with_provider("https://issuer.test", "owner", None, invitation=invited)
    invited, _ = catalog.create_invitation(ttl_seconds=3600)
    member = catalog.sign_in_with_provider("https://issuer.test", "member", None, invitation=invited)
    assert catalog.interrupted_erases() == []
    pending = {member, "acct_already_gone"}
    completed: list[str] = []
    child_calls: list[str] = []

    def complete(event: LifecycleOperation) -> None:
        assert event.kind == "account_erase"
        completed.append(event.account_id)
        pending.discard(event.account_id)

    async def child(account_id: str, timeout: float, fds: tuple[int, ...]) -> bool:
        assert account_id in catalog.interrupted_erases()
        assert timeout > 0
        assert fds
        child_calls.append(account_id)
        catalog.forget_account(account_id)
        return True

    extensions.install_extensions((Extension(
        pending_account_erases=lambda: frozenset(pending), after_lifecycle=complete,
    ),))
    monkeypatch.setattr(erase_recovery, "recover_erase", child)
    with accounts_required(monkeypatch):
        app_mod._own_the_data_dir()  # pyright: ignore[reportPrivateUsage]
        try:
            asyncio.run(app_mod._finish_interrupted_erases())  # pyright: ignore[reportPrivateUsage]
        finally:
            app_mod._let_go_of_the_data_dir()  # pyright: ignore[reportPrivateUsage]
    assert child_calls == [member]
    assert set(completed) == {member, "acct_already_gone"}
    assert not pending
