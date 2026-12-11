"""An answer that lands in a worker is pushed by main, and no worker loads the server.

LD17 (C2 S7f). Before S7b a departure sent its own push, importing
`therapy.server.app` onto the worker's loop. A real browser hides the page with
its answer in flight, on the production stack with OTel on (G1), and the
workers are then asked what they have imported, over `test_seam`.

**Observation window (G-17).** From the cursor opening before the press to the
module report, which is asked after A's `voice.departure complete`. Absence of the
server module is read against a positive witness: the same reply reports the
module that hosts the conversation as loaded.

RED before S7f: the conversation runs in main, so its departure names main.
Mutation: restore the in-worker push -> the push names a worker -> RED.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Final, cast
from urllib.parse import urlencode

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.carrier_guards import reply_observation_s
from tests.suites.e2e.voice_helpers import (
    capture_turn_ids,
    current_session_id,
    open_empty_conversation,
    play_spoken_fixture,
    press_held_utterance,
    process_identities,
    release_held_utterance,
)
from tests.utils.gate_marker import GateMarker
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.server_events import ServerEventCursor

pytestmark = pytest.mark.e2e

#: The contract under test, spelled here rather than imported from what it judges.
_MODULES_PATH: Final = "/api/testing/worker-modules"
_SERVER_MODULE: Final = "therapy.server.app"
_HOST_MODULE: Final = "therapy.voice.workers.host"
_VOICE_STACK: Final = "pipecat"
_WORKERS: Final = 2
#: The model starting, its answer and its voice, on the lane's capped model.
_ANSWER_BUDGET_S: Final = reply_observation_s(voice=True)
_REQUEST_TIMEOUT_S: Final = 10.0


def _module_report(server: str, module: str) -> dict[str, object]:
    """Whether main and each worker have imported one module, by their own word."""
    url = f"{server}{_MODULES_PATH}?{urlencode({'module': module})}"
    with urllib.request.urlopen(url, timeout=_REQUEST_TIMEOUT_S) as response:  # noqa: S310
        return cast("dict[str, object]", json.loads(response.read()))


def _loaded_in_workers(report: dict[str, object]) -> list[object]:
    workers = cast("list[dict[str, object]]", report["workers"])
    return [worker["loaded"] for worker in workers]


def test_an_answer_landing_in_a_worker_is_pushed_by_main_and_no_worker_loads_the_server(
    lifecycle_fault_page: Page,
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    page = lifecycle_fault_page
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    open_empty_conversation(page, server)
    session = current_session_id(page)

    before = capture_turn_ids(page)
    press_held_utterance(page)
    opened = capture_turn_ids(page) - before
    assert len(opened) == 1, f"one press opened {len(opened)} turns: {opened!r}"
    turn_id = opened.pop()

    visibility = None
    with ServerEventCursor(log) as cursor:
        try:
            try:
                play_spoken_fixture(page)
            finally:
                release_held_utterance(page)
            visibility, _mechanism = hide_page(page)
            push = cursor.wait_for_fields(
                {
                    "event.name": "voice.answer_push",
                    "session_id": session,
                    "turn_id": turn_id,
                },
                timeout=_ANSWER_BUDGET_S,
            ).record
            departed = cursor.wait_for_fields(
                {
                    "event.name": "voice.departure",
                    "operation": "complete",
                    "session_id": session,
                },
                timeout=_ANSWER_BUDGET_S,
            ).record
        finally:
            if visibility is not None:
                show_page(page, visibility)

    processes = process_identities(log)
    deciding: dict[str, object] = {
        "main": processes.main,
        "workers": sorted(processes.workers),
        "departure_host": departed.get("service.instance.id"),
        "push_host": push.get("service.instance.id"),
    }
    print("[ld17] " + json.dumps(deciding, sort_keys=True), flush=True)
    gate = GateMarker(
        "AC-8",
        "departure-in-worker-pushed-by-main-without-loading-server",
        start="cursor opening before the press",
        end="module report after voice.departure complete",
        session=session,
        turn_id=turn_id,
    )
    gate.measured.update(deciding)
    departure_in_worker = departed.get("service.instance.id") in processes.workers
    gate.record({"departure_hosted_in_worker": departure_in_worker})
    assert departure_in_worker, f"no worker hosted that departure: {deciding!r}"
    push_in_main = push.get("service.instance.id") == processes.main
    gate.record({"push_sent_by_main": push_in_main})
    assert push_in_main, f"main did not send that push: {deciding!r}"

    server_loaded = _module_report(server, _SERVER_MODULE)
    host_loaded = _module_report(server, _HOST_MODULE)
    voice_stack = _module_report(server, _VOICE_STACK)
    print(
        f"[ld17] server={server_loaded} host={host_loaded} pipecat={voice_stack}",
        flush=True,
    )
    host_witness = _loaded_in_workers(host_loaded) == [True] * _WORKERS
    gate.record({"worker_host_module_witnessed": host_witness})
    assert host_witness, "the module report cannot see what a worker imported"
    no_server_in_workers = _loaded_in_workers(server_loaded) == [False] * _WORKERS
    gate.record({"no_worker_imported_server": no_server_in_workers})
    assert no_server_in_workers, "a worker imported the server"
    main_server_witness = server_loaded["main"] is True
    gate.record({"main_server_module_witnessed": main_server_witness})
    assert main_server_witness, "the report cannot see what main imported"
    voice_in_workers = _loaded_in_workers(voice_stack) == [True] * _WORKERS
    gate.record({"workers_imported_voice_stack": voice_in_workers})
    assert voice_in_workers, f"a worker did not import the voice stack: {voice_stack!r}"
    no_voice_in_main = voice_stack["main"] is False
    gate.record({"main_did_not_import_voice_stack": no_voice_in_main})
    assert no_voice_in_main, "main hosts nothing and imported pipecat (G12)"
    gate.emit()
