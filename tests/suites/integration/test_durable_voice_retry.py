"""HTTP fence for explicit retry of retained voice input."""

from contextlib import closing
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tests.utils.type_contracts import HttpTestClient
from therapy.memory import MemoryStore
from therapy.memory.store import RowDict
from therapy.server import app as app_module


def test_retry_requeues_only_the_failed_revision_in_the_named_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    monkeypatch.setattr(app_module, "_store", lambda: store)
    session_id, other = uuid4().hex, uuid4().hex
    pcm = b"\x15\x00" * 12
    store.accept_voice_intake(session_id, "recording", pcm, 16_000)
    claimed = store.claim_voice_intake("recording", claimant="failed-worker")
    assert claimed is not None
    assert claimed.claim_token is not None
    assert store.finish_voice_intake("recording", "failed", claim_token=claimed.claim_token)
    failed = store.voice_intake("recording")
    assert failed is not None
    assert store.session_voice_intakes(session_id)[0]["retryable"] is True
    api = cast(HttpTestClient, TestClient(app_module.app))
    body: dict[str, object] = {"turn_id": "recording", "revision": failed.revision}
    path = f"/api/sessions/{session_id}/voice-retry"

    assert api.post(f"/api/sessions/{other}/voice-retry", json=body).status_code == 404
    assert api.post(path, json={**body, "revision": failed.revision + 1}).status_code == 409
    assert store.voice_intake("recording") == failed
    assert api.post(path, json=body).status_code == 202
    assert api.post(path, json=body).status_code == 202
    resumed = store.voice_intake("recording")
    assert resumed is not None
    assert resumed.pcm == pcm
    assert resumed.revision == failed.revision + 1
    assert resumed.attempts == 0
    next_claim = store.claim_voice_intake("recording", claimant="retry-worker")
    assert next_claim is not None
    assert next_claim.claim_token is not None
    assert store.finish_voice_intake("recording", "completed", claim_token=next_claim.claim_token)
    assert api.post(path, json=body).status_code == 409


def test_session_detail_keeps_archived_reply_and_retry_completion_in_one_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    writer = MemoryStore(tmp_path)
    monkeypatch.setattr(app_module, "_store", lambda: store)
    session = uuid4().hex
    turn_id = "retained"
    store.accept_voice_intake(session, turn_id, b"\x15\x00" * 12, 16_000)
    claim = store.claim_voice_intake(turn_id, claimant="initial-worker")
    assert claim is not None
    assert claim.claim_token is not None
    assert store.finish_voice_intake(turn_id, "failed", claim_token=claim.claim_token)
    [failed] = store.session_voice_intakes(session)
    path = f"/api/sessions/{session}"
    transcript = store.session_transcript
    archive = b"\x12\x00" * 12
    reply_id: int | None = None

    with (
        closing(TestClient(app_module.app)) as observing_transport,
        closing(TestClient(app_module.app)) as retry_transport,
    ):
        client = cast(HttpTestClient, observing_transport)
        retry_view = cast(HttpTestClient, retry_transport)

        def read_then_publish(
            session_id: str, *, limit: int | None = None,
        ) -> list[RowDict]:
            nonlocal reply_id
            rows = transcript(session_id, limit=limit)
            if reply_id is None:
                assert retry_view.post(
                    f"{path}/voice-retry",
                    json={"turn_id": turn_id, "revision": failed["revision"]},
                ).status_code == 202
                retry = writer.claim_voice_intake(turn_id, claimant="retry-worker")
                assert retry is not None
                assert retry.claim_token is not None
                writer.add_turn_once(
                    session, "user", "voice", "en", "my words",
                    client_turn_id=turn_id, voice_intake_claim=retry.claim_token,
                )
                answer = writer.commit_voice_reply(
                    session, [turn_id], {turn_id: retry.claim_token}, "voice", "en", "the answer",
                )
                reply_id = answer.turn_id
                assert writer.set_turn_audio(
                    session, reply_id, archive, 16_000, voice_intake_claim=retry.claim_token,
                )
            return rows

        monkeypatch.setattr(store, "session_transcript", read_then_publish)
        old_view = client.get(path)
        current_view = client.get(path)

    assert old_view.status_code == current_view.status_code == 200
    assert old_view.json()["turns"] == []
    [old_intake] = old_view.json()["voice_intakes"]
    assert (old_intake["status"], old_intake["revision"], old_intake.get("retryable")) == (
        "failed", failed["revision"], True,
    ), "a completion escaped its WAL view without the published reply"
    [user, answer] = current_view.json()["turns"]
    [complete] = current_view.json()["voice_intakes"]
    assert user["client_turn_id"] == turn_id
    assert answer["id"] == reply_id
    assert answer["has_audio"]
    assert complete["status"] == "completed"
    assert complete["revision"] > old_intake["revision"]
