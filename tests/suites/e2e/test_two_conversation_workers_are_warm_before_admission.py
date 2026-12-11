"""Two conversation workers are warm, each in a process of its own, before I connect.

Step C1 of the per-conversation process design: the server starts
`THERAPY_VOICE_WORKERS` workers (2 unless configured; this lane does not
configure it), each a fresh interpreter that warms everything a conversation
would otherwise pay for on its first connection and then logs one
`worker.warm`, stamped like every record with its own process's
`service.instance.id` (made once per process at import,
`observability/logging.py`). Main still answers the offer itself, whichever
worker the conversation goes on to run in.

Real e2e: a real browser speaking a real recording over WebRTC to the
production-mode server (`real_voice_server`), whose models are real.

RED at c48814b: that server starts no workers, logs no `worker.warm`, and its
`/ready` has no `workers` line.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.utils.gate_marker import GateMarker

pytestmark = pytest.mark.e2e

#: Long enough for the recording to play through the fake microphone.
SPEAKING_MS = 6500
#: A connection the owner would still be waiting through is a failure either way.
CONNECT_BUDGET_MS = 60_000
#: Being answered by a real model on a shared box is slow; this is not a gate.
ANSWER_BUDGET_MS = 120_000
#: `THERAPY_VOICE_WORKERS`' default; the lane's server does not set it.
EXPECTED_WORKERS = 2


def _records(text: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in text.splitlines():
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict):
            records.append(cast("dict[str, object]", decoded))
    return records


def _read_from(log_path: Path, offset: int = 0) -> str:
    with log_path.open("rb") as log:
        log.seek(offset)
        return log.read().decode("utf-8", errors="replace")


def _await_archived_reply(log_path: Path, offset: int) -> None:
    deadline = time.monotonic() + ANSWER_BUDGET_MS / 1000
    while not any(
        record.get("event.name") == "voice.reply_archived"
        for record in _records(_read_from(log_path, offset))
    ):
        if time.monotonic() > deadline:
            raise AssertionError("the spoken turn was not fully answered")
        time.sleep(0.05)


def _say_the_sentence(page: Page) -> None:
    box = page.locator("#mic").bounding_box()
    assert box is not None, "the microphone button was not on screen"
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.wait_for_timeout(SPEAKING_MS)
    page.mouse.up()


def test_two_conversation_workers_are_warm_before_admission(
    speaking_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
) -> None:
    """Warm, separate workers first; then a turn, its offer answered through main.

    Observation windows (G-17). Workers: from the first byte of this server's
    log to the `/ready` request made before the page is told to connect; every
    `worker.warm` in it counts, whatever its outcome. Turn: from the byte offset
    of `server.log` taken immediately before the page connects, to the server's
    record that the turn's reply was archived (its synthesis complete). The
    deciding values are printed before they are asserted on.
    """
    page = speaking_page
    readiness_response = page.context.request.get(f"{real_voice_server}/ready")
    readiness = cast("dict[str, object]", readiness_response.json())
    checks = cast("dict[str, object]", readiness.get("checks", {}))
    warm_records = [
        record
        for record in _records(_read_from(real_voice_server_log_path))
        if record.get("event.name") == "worker.warm"
    ]

    with real_voice_server_log_path.open("rb") as server_log:
        server_log.seek(0, os.SEEK_END)
        offset = server_log.tell()

    page.goto(f"{real_voice_server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text("listening", timeout=CONNECT_BUDGET_MS)
    already = page.locator(".msg.assistant").count()
    _say_the_sentence(page)
    try:
        page.wait_for_function(
            "(before) => document.querySelectorAll('.msg.assistant').length > before",
            arg=already,
            timeout=ANSWER_BUDGET_MS,
        )
    except PlaywrightTimeoutError:
        raise AssertionError("I spoke and the main voice path never answered") from None
    _await_archived_reply(real_voice_server_log_path, offset)

    turn_records = _records(_read_from(real_voice_server_log_path, offset))
    offers = [
        record for record in turn_records if record.get("event.name") == "voice.offer"
    ]
    requests = [
        record
        for record in turn_records
        if record.get("event.name") == "inference.request"
        and record.get("outcome") == "success"
    ]
    worker_indexes = [record.get("index") for record in warm_records]
    worker_instances = {record.get("service.instance.id") for record in warm_records}
    serving_instances = {record.get("service.instance.id") for record in offers}
    inference_instances = {record.get("service.instance.id") for record in requests}
    deciding = {
        "ready_status": readiness_response.status,
        "workers_readiness": checks.get("workers"),
        "models_readiness": checks.get("models"),
        "worker_indexes": worker_indexes,
        "worker_outcomes": [record.get("outcome") for record in warm_records],
        "worker_phase_ms": [record.get("phase_ms") for record in warm_records],
        "worker_rss_mb": [record.get("rss_mb") for record in warm_records],
        "worker_instances": sorted(map(str, worker_instances)),
        "serving_instances": sorted(map(str, serving_instances)),
        "inference_instances": sorted(map(str, inference_instances)),
        "inference_operations": [record.get("operation") for record in requests],
    }
    print("WORKER_PLACEMENT " + json.dumps(deciding, sort_keys=True), flush=True)
    gate = GateMarker(
        "AC-16",
        "two-conversation-workers-warm-before-admission",
        start="first byte of server log through /ready before connect",
        end="turn reply archived",
        server=real_voice_server,
    )
    gate.measured.update(deciding)

    gate.record({"readiness_ok": readiness_response.ok})
    assert readiness_response.ok, "readiness did not answer before I connected"
    workers_ready = checks.get("workers") == "ready"
    gate.record({"workers_ready_before_admission": workers_ready})
    assert workers_ready, (
        "the server admitted me before its conversation workers were warm"
    )
    models_ready = checks.get("models") == "ready"
    gate.record({"models_ready_before_admission": models_ready})
    assert models_ready, f"readiness checks: {checks!r}"
    all_workers_warm = [record.get("outcome") for record in warm_records] == [
        "success"
    ] * EXPECTED_WORKERS
    gate.record({"every_configured_worker_warmed": all_workers_warm})
    assert all_workers_warm, "not exactly one successful warm-up per configured worker"
    one_per_slot = sorted(map(str, worker_indexes)) == [
        str(index) for index in range(1, EXPECTED_WORKERS + 1)
    ]
    gate.record({"one_warm_worker_per_slot": one_per_slot})
    assert one_per_slot, "the warm workers are not one per slot"
    distinct_worker_procs = len(worker_instances) == EXPECTED_WORKERS
    gate.record({"distinct_worker_processes": distinct_worker_procs})
    assert distinct_worker_procs, "two workers were warmed in one process"
    gate.record({"voice_offer_witnessed": bool(offers)})
    assert offers, "no voice.offer in the window: the serving process is unknown"
    both_ops = {"transcribe", "synthesize"} <= {
        str(record.get("operation")) for record in requests
    }
    gate.record({"turn_served_by_inference": both_ops})
    assert both_ops, "the turn was not recognised and spoken by the inference service"
    workers_not_main = worker_instances.isdisjoint(serving_instances)
    gate.record({"workers_distinct_from_main": workers_not_main})
    assert workers_not_main, "a worker is the process that answered the offer"
    workers_not_inference = worker_instances.isdisjoint(inference_instances)
    gate.record({"workers_distinct_from_inference": workers_not_inference})
    assert workers_not_inference, "a worker is the inference process"
    main_not_inference = serving_instances.isdisjoint(inference_instances)
    gate.record({"main_distinct_from_inference": main_not_inference})
    assert main_not_inference, (
        f"main {serving_instances!r} shares an instance with inference {inference_instances!r}"
    )
    gate.emit()
