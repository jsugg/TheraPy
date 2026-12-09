"""Executable, network-free interaction journal replay integration tests."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import cast

import pytest

from scripts.observability import replay_interaction as replay_cli
from tests.utils.interaction_corpus import (
    as_json_object,
    as_list,
    as_object,
    as_text,
    load_fixture,
    started_record,
)
from therapy.observability.interactions import JsonValue
from therapy.observability.journal import JournalStore
from therapy.observability.model import InteractionEventKind
from therapy.observability.replay import (
    ReplayVerificationError,
    reconstruct,
    replay_execute,
    replay_render,
)


def _journal_fixture(
    path: Path, repo_root: Path
) -> tuple[dict[str, object], dict[str, JsonValue]]:
    fixture = load_fixture(repo_root)
    record_payload = as_object(fixture.get("record"), "fixture.record")
    native = as_object(
        record_payload.get("provider_native"), "fixture.record.provider_native"
    )
    record = started_record(fixture)
    store = JournalStore(path)
    store.start_attempt(record)
    for sequence, raw_event in enumerate(
        as_list(native.get("ordered_events"), "provider_native.ordered_events")
    ):
        store.append_stream_event(
            record.interaction_id,
            sequence,
            InteractionEventKind.PROVIDER_EVENT,
            f"fixture-{sequence}",
            as_json_object(raw_event, "provider_native.ordered_events item"),
        )
    terminal_response = native.get("terminal_response")
    assert terminal_response is None or isinstance(terminal_response, dict)
    store.finish_success(
        record.interaction_id,
        {
            "response": as_json_object(
                record_payload.get("response"), "record.response"
            ),
            "provider_terminal": cast(JsonValue, terminal_response),
        },
        completed_at=as_text(record_payload.get("completed_at"), "record.completed_at"),
    )
    loaded = store.load(record.interaction_id)
    assert loaded is not None
    row = as_json_object(loaded.get("interaction"), "journal interaction row")
    store.close()
    return fixture, row


def test_fixture_attempt_round_trips_exact_requests(
    tmp_path: Path, repo_root: Path
) -> None:
    journal_path = tmp_path / "journal" / "interactions.sqlite3"
    fixture, row = _journal_fixture(journal_path, repo_root)
    interaction_id = as_text(row.get("interaction_id"), "interaction_id")

    envelope = reconstruct(journal_path, interaction_id)
    rendered = replay_render(envelope)

    assert rendered.verified
    assert (
        rendered.canonical_json.encode()
        == as_text(row.get("canonical_record_json"), "canonical_record_json").encode()
    )
    assert (
        rendered.canonical_request_json.encode()
        == as_text(row.get("canonical_request_json"), "canonical_request_json").encode()
    )
    assert (
        rendered.provider_request_json.encode()
        == as_text(row.get("provider_request_json"), "provider_request_json").encode()
    )
    fixture_record = as_object(fixture.get("record"), "fixture.record")
    fixture_request = as_object(fixture_record.get("request"), "fixture.record.request")
    tools = as_list(fixture_request.get("tools"), "request.tools")
    assert tools == [], "selected replay fixture must not declare tools"
    response_schema = fixture_request.get("response_schema")
    assert response_schema is None
    fixture_native = as_object(
        fixture_record.get("provider_native"), "fixture.record.provider_native"
    )
    assert rendered.provider_request == as_json_object(
        fixture_native.get("request"), "provider_native.request"
    )
    assert envelope.record["status"] == "succeeded"
    assert isinstance(envelope.record.get("terminal"), dict)

    executed: list[dict[str, JsonValue]] = []

    def fake_executor(request: dict[str, JsonValue]) -> str:
        executed.append(request)
        return "executed"

    assert replay_execute(envelope, fake_executor) == "executed"
    assert executed == [rendered.provider_request]


def test_tampered_canonical_row_fails_verification(
    tmp_path: Path, repo_root: Path
) -> None:
    journal_path = tmp_path / "tampered.sqlite3"
    fixture, row = _journal_fixture(journal_path, repo_root)
    fixture_record = as_object(fixture.get("record"), "fixture.record")
    fixture_request = as_object(fixture_record.get("request"), "fixture.record.request")
    original = as_text(
        fixture_request.get("system_instructions"), "request.system_instructions"
    )
    with sqlite3.connect(journal_path) as connection:
        cursor = connection.execute(
            "UPDATE interactions SET canonical_record_json="
            "replace(canonical_record_json, ?, ?) WHERE interaction_id=?",
            (original, "tampered", row["interaction_id"]),
        )
        assert cursor.rowcount == 1

    envelope = reconstruct(
        journal_path, as_text(row.get("interaction_id"), "interaction_id")
    )
    rendered = replay_render(envelope)
    assert rendered.checksum_verified is False
    assert rendered.verified is False

    executed: list[dict[str, JsonValue]] = []
    with pytest.raises(ReplayVerificationError, match="failed replay verification"):
        replay_execute(envelope, executed.append)
    assert executed == []


def test_tampered_provider_request_fails_exact_render(
    tmp_path: Path, repo_root: Path
) -> None:
    journal_path = tmp_path / "provider-tampered.sqlite3"
    _, row = _journal_fixture(journal_path, repo_root)
    with sqlite3.connect(journal_path) as connection:
        cursor = connection.execute(
            "UPDATE interactions SET provider_request_json=? WHERE interaction_id=?",
            ('{"model":"tampered"}', row["interaction_id"]),
        )
        assert cursor.rowcount == 1

    envelope = reconstruct(
        journal_path, as_text(row.get("interaction_id"), "interaction_id")
    )
    rendered = replay_render(envelope)
    assert rendered.checksum_verified is True
    assert rendered.exact_match is False
    assert rendered.verified is False


def test_cli_emits_stdout_only_json_summary(
    tmp_path: Path, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    journal_path = tmp_path / "cli.sqlite3"
    _, row = _journal_fixture(journal_path, repo_root)

    result = replay_cli.main(
        [
            "--journal",
            str(journal_path),
            "--interaction-id",
            as_text(row.get("interaction_id"), "interaction_id"),
            "--json",
        ]
    )

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert json.loads(captured.out)["verified"] is True
