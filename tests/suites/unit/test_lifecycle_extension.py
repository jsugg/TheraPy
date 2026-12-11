from collections.abc import Mapping
from pathlib import Path

import pytest
from fastapi import HTTPException

from therapy import extensions
from therapy.data import DataSovereignty
from therapy.extensions import Extension, LifecycleOperation, PresentationReceipt
from therapy.lifecycle import suppress_lifecycle_notification
from therapy.presentation import PresentationReceiptBody, submit_presentation_receipt
from therapy.server.freeze import DestructiveFreeze
from therapy.voice.stream_wire import Message, decode_text, encode_text

pytestmark = pytest.mark.unit


def test_restore_activation_exposes_imported_ids_and_generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = DataSovereignty(tmp_path)
    session_id = service.store.create_session()
    archived_id = service.store.add_turn(session_id, "user", "text", "en", "Archived")
    service.store.accept_voice_intake(session_id, "archived-audio", b"\x01\x00" * 16, 16000)
    snapshot = service.export_snapshot()
    service.store.add_turn(session_id, "user", "text", "en", "After export")
    events: list[tuple[str, LifecycleOperation, str]] = []
    target = "a" * 32

    def before(operation: LifecycleOperation) -> None:
        events.append(("intent", operation, service.store.transcript_generation()))

    def after(operation: LifecycleOperation) -> None:
        events.append(("active", operation, service.store.transcript_generation()))

    extension = Extension(before_lifecycle=before, after_lifecycle=after)
    monkeypatch.setattr(extensions, "get_extensions", lambda: (extension,))
    service.restore_snapshot(snapshot, target_restore_token=target)

    assert [(phase, generation) for phase, _, generation in events] == [
        ("intent", "original"),
        ("active", target),
    ]
    operation = events[0][1]
    assert operation == events[1][1]
    assert operation.kind == "transcript_restore"
    assert operation.source_restore_token == "original"
    assert operation.target_restore_token == target
    assert operation.imported_max_turn_id == archived_id
    assert operation.imported_voice_ids == {"archived-audio"}


def test_wipe_intent_precedes_mutation_and_inherited_erase_is_silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = DataSovereignty(tmp_path)
    session_id = service.store.create_session()
    events: list[tuple[str, bool]] = []
    extension = Extension(
        before_lifecycle=lambda event: events.append((event.kind, service.store.has_session(session_id))),
        after_lifecycle=lambda event: events.append((event.kind, service.store.has_session(session_id))),
    )
    monkeypatch.setattr(extensions, "get_extensions", lambda: (extension,))
    service.delete_all()
    assert events == [("owner_wipe", True), ("owner_wipe", False)]
    with suppress_lifecycle_notification():
        service.delete_all()
    assert len(events) == 2
    service.delete_all()
    assert events[2:] == [("owner_wipe", False), ("owner_wipe", False)]


def test_writer_and_destructive_freeze_exclude_each_other() -> None:
    fence = DestructiveFreeze()
    with fence.writer() as admitted:
        assert admitted
        assert fence.acquire() is None
    token = fence.acquire()
    assert token is not None
    with fence.writer() as admitted:
        assert not admitted
    assert fence.release(token)
    with fence.writer() as admitted:
        assert admitted


def test_voice_stream_round_trip_keeps_capture_onset_clock() -> None:
    message: Message = {
        "type": "turn_begin",
        "turn_id": "test",
        "session_id": "1" * 32,
        "slot": 1,
        "rate": 16000,
        "live": False,
        "capture": {
            "kind": "worklet",
            "settings": {
                "echoCancellation": None,
                "noiseSuppression": None,
                "autoGainControl": None,
                "sampleRate": None,
                "channelCount": None,
            },
            "browser": {"family": "test", "version": "1"},
            "resampler": {"id": "test", "version": "1"},
            "build": "test",
        },
        "client_session_epoch_id": "test-clock",
        "onset_mono_ms": 1.25,
    }
    assert decode_text(encode_text(message)) == message


def test_receipts_bind_to_assistant_turn_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = DataSovereignty(tmp_path).store
    session_id = store.create_session()
    user_turn = store.add_turn(session_id, "user", "text", "en", "Test question")
    answer = store.add_turn(session_id, "assistant", "text", "en", "Test answer")
    receipts: list[PresentationReceipt] = []
    extension = Extension(on_presentation_receipt=receipts.append)
    monkeypatch.setattr(extensions, "get_extensions", lambda: (extension,))

    payload = PresentationReceiptBody(
        kind="text_displayed",
        session_id=session_id,
        answer_turn_id=answer,
        client_session_epoch_id="test-clock",
        event_mono_ms=12.5,
        generation=store.transcript_generation(),
    )
    response = submit_presentation_receipt(store, payload)
    assert response.status_code == 204
    assert len(receipts) == 1
    assert receipts[0].generation == payload.generation
    assert receipts[0].event_mono_ms == 12.5
    assert receipts[0].server_received_at_ms > 0

    for overrides in ({"answer_turn_id": user_turn}, {"generation": "f" * 32}):
        with pytest.raises(HTTPException):
            submit_presentation_receipt(store, payload.model_copy(update=overrides))
    assert len(receipts) == 1


def test_erase_child_does_not_import_server_extension_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from therapy.accounts import erase_recovery

    class Child:
        returncode = 0

        async def wait(self) -> int:
            return self.returncode

    async def spawn(*args: object, env: Mapping[str, str], **kwargs: object) -> Child:
        assert env.get("THERAPY_EXTENSIONS", "") == ""
        return Child()

    monkeypatch.setenv("THERAPY_EXTENSIONS", "synthetic_extension")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert asyncio.run(erase_recovery.recover_erase("acct_example", 1, (1,)))


def test_destructive_cli_respects_existing_owner_when_extensions_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.memory.__main__ import main
    from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_EXTENSIONS", "tests.suites.unit.test_lifecycle_extension")
    service = DataSovereignty(tmp_path)
    session_id = service.store.create_session()
    owner = DataDirOwnership.take(ownership_lock(tmp_path / "voice-workers.json"))
    assert owner is not None
    try:
        assert main(["delete", "--yes"]) == 1
    finally:
        owner.release()
    assert service.store.has_session(session_id)


def create_extension() -> Extension:
    return Extension()


def test_restore_keeps_archived_accessibility_choices(tmp_path: Path) -> None:
    service = DataSovereignty(tmp_path)
    service.store.set_conversation_style("standard")
    service.store.set_accessibility_preferences(
        voice_timing="extra_patient", voice_speed=0.85, reading_comfort="spacious",
    )
    snapshot = service.export_snapshot()
    assert snapshot["preferences"] == {
        "conversation_style": "standard",
        "voice_timing": "extra_patient",
        "voice_speed": 0.85,
        "reading_comfort": "spacious",
    }
    service.store.set_accessibility_preferences(voice_timing="quick", voice_speed=1.15)
    service.restore_snapshot(snapshot)
    assert service.store.get_accessibility_preferences() == ("extra_patient", 0.85, "spacious")
    assert service.store.get_conversation_style_state() == ("standard", True)
