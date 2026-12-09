"""The detached reply must finish on the attempt that existed before hiding."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.server_events import JsonRecord

_START: JsonRecord = {
    "event.name": "llm.attempt_started",
    "operation": "reply",
    "outcome": "started",
    "service.instance.id": "worker",
    "trace_id": "trace",
    "span_id": "span",
    "turn_id": "turn",
    "pc_id": "original-peer",
}
_DETACH: JsonRecord = {
    "event.name": "voice.answer_detached",
    "operation": "disconnect",
    "outcome": "started",
    "service.instance.id": "worker",
    "pc_id": "original-peer",
    "session_id": "session",
}
_DETACH_DONE = {**_DETACH, "outcome": "success"}
_DEPARTURE = {**_DETACH, "event.name": "voice.departure", "outcome": "completed"}
_SUCCESS: JsonRecord = {
    **{key: value for key, value in _START.items() if key != "pc_id"},
    "event.name": "llm.attempt",
    "outcome": "success",
}


def test_original_reply_finishes_inside_detach() -> None:
    from tests.suites.e2e.test_an_answer_being_written_survives_the_owner_backgrounding_the_app import (
        original_reply_detachment,
    )

    result = original_reply_detachment(
        [_START, _DETACH, _SUCCESS, _DETACH_DONE, _DEPARTURE], _START
    )
    assert result.witnessed
    assert result.completed
    assert result.session_id == "session"


def test_recovery_of_same_turn_cannot_replace_the_original_reply() -> None:
    from tests.suites.e2e.test_an_answer_being_written_survives_the_owner_backgrounding_the_app import (
        original_reply_detachment,
    )

    result = original_reply_detachment(
        [
            _START,
            _DETACH,
            _DETACH_DONE,
            {**_SUCCESS, "outcome": "incomplete"},
            _DEPARTURE,
            {**_SUCCESS, "trace_id": "recovery"},
            {**_DETACH, "event.name": "voice.reply_archived", "pc_id": "headless"},
        ],
        _START,
    )
    assert result.witnessed
    assert result.terminal_after_detach == "incomplete"
    assert not result.completed


@pytest.mark.parametrize(
    "records",
    [
        [_START, _SUCCESS, _DETACH, _DETACH_DONE, _DEPARTURE],
        [_START, _DETACH, _DEPARTURE, _SUCCESS, _DETACH_DONE],
        [_START, {**_DETACH, "pc_id": "headless"}, _SUCCESS, _DETACH_DONE],
        *(
            [_START, _DETACH, {**_SUCCESS, field: "other"}, _DETACH_DONE]
            for field in ("service.instance.id", "trace_id", "span_id", "turn_id")
        ),
    ],
)
def test_reply_completion_requires_original_identity_and_order(
    records: list[JsonRecord],
) -> None:
    from tests.suites.e2e.test_an_answer_being_written_survives_the_owner_backgrounding_the_app import (
        original_reply_detachment,
    )

    assert not original_reply_detachment(records, _START).completed


def test_red_checker_accepts_incomplete_original_with_recovered_audio(
    tmp_path: Path,
) -> None:
    from tests.suites.unit.test_apply_mutation import check_new_log, new_ac_evidence

    marker, conjuncts, measured, extra = new_ac_evidence("AC-8")
    conjuncts.update(
        answer_stored_with_text_and_audio=True,
        original_reply_detach_witnessed=True,
        original_reply_completed_after_detach=False,
    )
    measured["original_reply_terminal_after_detach"] = "incomplete"

    assert check_new_log(tmp_path, "AC-8", marker, extra) == 0


@pytest.mark.parametrize(
    "publisher", ["original-peer", "headless", "other-turn", "other-row"]
)
def test_carrier_requires_audio_published_by_the_original_peer_for_its_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publisher: str
) -> None:
    import io
    import json
    import sqlite3
    import subprocess
    from contextlib import closing
    from types import SimpleNamespace
    from typing import cast

    from playwright.sync_api import Page

    from tests.suites.e2e import (
        test_an_answer_being_written_survives_the_owner_backgrounding_the_app as carrier,
    )
    from tests.utils import container_files

    log = tmp_path / "server.log"
    payloads: dict[str, dict[str, object]] = {
        "/api/sessions": {"sessions": [{"id": "session"}]},
        "/api/sessions/session": {
            "turns": [
                {"id": 1, "role": "user"},
                {
                    "id": 2,
                    "role": "assistant",
                    "text": "I hear you.",
                    "has_audio": True,
                },
            ],
        },
    }

    def write(*records: JsonRecord) -> None:
        with log.open("a", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record) + "\n")

    def hide(_page: Page) -> tuple[None, str]:
        write(_DETACH, _SUCCESS)
        if publisher != "original-peer":
            write(
                {
                    **_DETACH,
                    "event.name": "voice.reply_released",
                    "outcome": "cut_off",
                    "assistant_turn_ids": "2",
                }
            )
            write(_DETACH_DONE, _DEPARTURE)
        write(
            {
                "event.name": "voice.reply_archived",
                "operation": "archive",
                "outcome": "archived",
                "service.instance.id": "worker",
                "turn_id": "turn",
                "count": 4096,
            }
        )
        if publisher == "original-peer":
            write(_DETACH_DONE, _DEPARTURE)
        return None, "offline"

    initial: dict[str, object] = {"sessions": []}
    reads = iter((initial,))

    def get_json(url: str) -> dict[str, object]:
        path = url.removeprefix("http://fixture")
        if path == "/api/sessions":
            return next(reads, payloads[path])
        return payloads[path]

    def read_publications(*command: str) -> subprocess.CompletedProcess[bytes]:
        assert command[-2] == "/e2e-tmp/therapy-v2.db"
        peer = "headless" if publisher == "headless" else "original-peer"
        turn = "different-turn" if publisher == "other-turn" else "turn"
        assistant = 3 if publisher == "other-row" else 2
        with closing(sqlite3.connect(":memory:")) as store:
            store.execute(
                "CREATE TABLE voice_reply_publication "
                "(assistant_turn_id INTEGER, session_id TEXT, client_turn_ids TEXT, published_by TEXT)"
            )
            store.execute(
                "INSERT INTO voice_reply_publication VALUES (?, ?, ?, ?)",
                (assistant, "session", json.dumps([turn]), f"{peer}:claimant"),
            )
            rows = store.execute(command[-1]).fetchall()
        return subprocess.CompletedProcess(command, 0, json.dumps(rows).encode(), b"")

    def host_access(_path: Path) -> bool:
        raise AssertionError("AC-8 must read the live WAL in the app container")

    def ignore(*_args: object) -> None:
        pass

    def speak(_page: Page) -> None:
        write(_START)

    def audio(_url: str, *, timeout: float) -> io.BytesIO:
        assert timeout == 30
        return io.BytesIO(bytes(4140))

    monkeypatch.setattr(carrier, "watch_the_wire", ignore)
    monkeypatch.setattr(carrier, "start_new_conversation", ignore)
    monkeypatch.setattr(carrier, "say_the_sentence", speak)
    monkeypatch.setattr(carrier, "hide_the_page", hide)
    monkeypatch.setattr(carrier, "_get_json", get_json)
    monkeypatch.setattr(container_files, "SCRATCH_ROOT", tmp_path)
    monkeypatch.setattr(container_files, "closed_to_host", host_access)
    monkeypatch.setattr(container_files, "_exec", read_publications)
    monkeypatch.setattr(carrier.urllib.request, "urlopen", audio)
    ticks = iter((0.0, 0.1, 0.2, 0.3, 241.0))
    monkeypatch.setattr(
        carrier,
        "time",
        SimpleNamespace(
            monotonic=lambda: next(ticks, 241.0),
            sleep=ignore,
        ),
    )
    run_carrier = (
        carrier.test_an_answer_being_written_survives_the_owner_backgrounding_the_app
    )
    if publisher == "original-peer":
        run_carrier(cast("Page", object()), "http://fixture", log)
    else:
        with pytest.raises(AssertionError, match="original peer.*turn"):
            run_carrier(cast("Page", object()), "http://fixture", log)
