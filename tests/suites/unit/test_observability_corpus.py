"""Network-free replay gate over every versioned synthetic interaction."""

from __future__ import annotations

import hashlib
import inspect
import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.observability.gen_interaction_fixtures import CASES
from tests.utils.interaction_corpus import (
    as_json_object,
    as_list,
    as_object,
    as_text,
    started_record,
)
from therapy.observability.interactions import JsonValue, canonical_json
from therapy.observability.journal import JournalStore
from therapy.observability.model import InteractionEventKind
from therapy.observability.replay import reconstruct, replay_execute, replay_render

ROOT = Path(__file__).resolve().parents[3] / "tests/data/observability"


def test_corpus_is_versioned_complete_and_reproducible() -> None:
    assert (ROOT / "corpus-v1.json").is_file(), (
        "synthetic corpus has no version manifest"
    )
    manifest = as_json_object(
        json.loads((ROOT / "corpus-v1.json").read_text()), "manifest"
    )
    assert manifest["version"] == 1
    files = as_json_object(manifest["files"], "manifest.files")
    expected = {f"interactions/{build()['case']}.json" for build in CASES}
    expected |= {"canaries.json", "classification.json"}
    assert set(files) == expected
    assert {path.name for path in (ROOT / "interactions").glob("*.json")} == {
        Path(name).name for name in expected if name.startswith("interactions/")
    }
    for name, digest in files.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    for build in CASES:
        fixture = build()
        encoded = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
        assert (ROOT / f"interactions/{fixture['case']}.json").read_text() == encoded


@pytest.mark.parametrize("case", [str(build()["case"]) for build in CASES])
def test_every_synthetic_attempt_round_trips_losslessly(
    case: str,
    tmp_path: Path,
) -> None:
    fixture = as_object(
        json.loads((ROOT / f"interactions/{case}.json").read_text()), "fixture"
    )
    expected = as_json_object(fixture["record"], "fixture.record")
    native = as_json_object(expected["provider_native"], "provider_native")
    started = started_record(fixture)
    start_json = started.to_json_dict()
    assert start_json["request"] == expected["request"]
    start_native = as_json_object(start_json["provider_native"], "start native")
    assert {
        key: value
        for key, value in start_native.items()
        if key
        not in (
            "ordered_events",
            "terminal_response",
            "terminal_error",
        )
    } == {
        key: value
        for key, value in native.items()
        if key
        not in (
            "ordered_events",
            "terminal_response",
            "terminal_error",
        )
    }

    path = tmp_path / "journal.sqlite3"
    store = JournalStore(path)
    try:
        store.start_attempt(started)
        rows: list[tuple[InteractionEventKind, str, dict[str, JsonValue]]] = []
        for event in as_list(expected["stream"], "stream"):
            payload = as_json_object(event, "stream event")
            rows.append(
                (
                    InteractionEventKind.STREAM_DELTA,
                    as_text(payload["observed_at"], "observed_at"),
                    payload,
                )
            )
        for event in as_list(native["ordered_events"], "native events"):
            rows.append(
                (
                    InteractionEventKind.PROVIDER_EVENT,
                    started.started_at,
                    as_json_object(event, "native event"),
                )
            )
        for sequence, (kind, observed_at, payload) in enumerate(rows):
            store.append_stream_event(
                started.interaction_id, sequence, kind, observed_at, payload
            )
        completed_at = as_text(expected["completed_at"], "completed_at")
        terminal = {
            "response": expected["response"],
            "error": expected["error"],
            "provider_terminal": native["terminal_response"],
            "provider_error": native["terminal_error"],
        }
        if expected["status"] == "succeeded":
            store.finish_success(started.interaction_id, terminal, completed_at)
        elif expected["status"] == "failed":
            store.finish_error(started.interaction_id, terminal, completed_at)
        else:
            assert "terminal" in inspect.signature(store.mark_incomplete).parameters, (
                "incomplete attempts cannot retain partial response and native terminal evidence"
            )
            store.mark_incomplete(
                started.interaction_id,
                "synthetic_interruption",
                completed_at,
                terminal=terminal,
            )
        loaded = store.load(started.interaction_id)
        assert loaded is not None
        assert [json.loads(row["payload_json"]) for row in loaded["events"]] == [
            payload for _, _, payload in rows
        ]
    finally:
        store.close()

    envelope = reconstruct(path, started.interaction_id)
    rendered = replay_render(envelope)
    assert rendered.verified
    assert rendered.canonical_request_json == canonical_json(
        as_json_object(expected["request"], "request")
    )
    assert rendered.provider_request_json == canonical_json(
        as_json_object(native["request"], "native request")
    )
    assert replay_execute(envelope, canonical_json) == rendered.provider_request_json
    assert envelope.record["status"] == expected["status"]
    assert envelope.record["completed_at"] == completed_at
    persisted_terminal = as_json_object(envelope.record["terminal"], "terminal")
    evidence = {
        key: value
        for key, value in persisted_terminal.items()
        if key not in {"kind", "reason"}
    }
    assert evidence == terminal
    round_trip = deepcopy(envelope.record)
    round_trip.pop("terminal")
    round_trip.update(
        status=envelope.record["status"],
        completed_at=envelope.record["completed_at"],
        response=evidence["response"],
        error=evidence["error"],
    )
    round_trip["stream"] = [
        {
            key: value
            for key, value in as_json_object(event, "stream event").items()
            if key != "kind"
        }
        for event in as_list(envelope.record["stream"], "replayed stream")
    ]
    reconstructed_native = as_json_object(round_trip["provider_native"], "native")
    reconstructed_native.update(
        ordered_events=[
            {
                key: value
                for key, value in as_json_object(event, "native event").items()
                if key not in {"sequence", "observed_at", "kind"}
            }
            for event in as_list(
                reconstructed_native["ordered_events"], "replayed native events"
            )
        ],
        terminal_response=evidence["provider_terminal"],
        terminal_error=evidence["provider_error"],
    )
    round_trip["provider_native"] = reconstructed_native
    assert canonical_json(round_trip).encode("utf-8") == canonical_json(
        expected
    ).encode("utf-8")
