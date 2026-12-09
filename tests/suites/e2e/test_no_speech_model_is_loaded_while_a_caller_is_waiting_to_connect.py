"""A caller must not wait behind construction of the voice that will answer."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from functools import partial
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.utils.gate_marker import print_gate_assertion

pytestmark = pytest.mark.e2e

#: Long enough for the recording to play through the fake microphone.
SPEAKING_MS = 6500
#: A connection the owner would still be waiting through is a failure either way.
CONNECT_BUDGET_MS = 60_000
#: Being answered by a real model on a shared box is slow; this is not a gate.
ANSWER_BUDGET_MS = 120_000
#: Spec-controlled (AC-14): an entry is a spec amendment, never a code edit.
#: `tts.voice.load`: the per-connection Kokoro engine wrapper over the shared
#: ONNX session (voices archive, tokenizer, espeak bind) — owner ruling 2026-10-09.
ALLOWLIST: frozenset[str] = frozenset({"tts.voice.load"})
#: Catches a multi-second GIL-holding constructor; not a performance gate.
ALLOWLISTED_BUDGET_MS = 50.0
#: The per-connection build emitted on every connection: proof the matcher sees.
WITNESS_EVENT = "tts.voice.load"
#: Each process's record that it declared serving (`announce_serving`). A process
#: without one labels every build ``startup``, which this matcher passes over.
SERVING_EVENT = "models.serving"


def _wait_until_models_are_ready(base_url: str) -> dict[str, object]:
    """Poll readiness until every startup-warmed model is available."""
    while True:
        with urllib.request.urlopen(f"{base_url}/ready", timeout=30) as response:
            payload = cast("dict[str, object]", json.loads(response.read()))
        checks = payload.get("checks")
        if isinstance(checks, dict):
            models = cast("dict[str, object]", checks).get("models")
            if models == "ready":
                return payload


def _model_loads_on_the_request_path(log_text: str) -> list[str]:
    """Every model-load event the server logged while serving a request.

    Structural rather than named: any event called ``<something>.load`` carrying
    ``operation: connection`` is an inference session being built while somebody
    is waiting. Naming only ``tts.load`` would guard the one C extension already
    known to do this and leave the lane blind to the next one.
    """
    found: list[str] = []
    for line in log_text.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        name = event.get("event.name")
        if isinstance(name, str) and name.endswith(".load"):
            if event.get("operation") == "connection":
                found.append(line)
    return found


def _records(log_text: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in log_text.splitlines():
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict):
            records.append(cast("dict[str, object]", decoded))
    return records


def _instances(records: list[dict[str, object]], **fields: object) -> set[str]:
    """The `service.instance.id`s of the records matching every field given."""
    return {
        str(record.get("service.instance.id"))
        for record in records
        if all(record.get(name) == value for name, value in fields.items())
    }


def _archived_replies(log_path: Path, offset: int) -> int:
    """How many replies the server has archived since ``offset`` in its log."""
    with log_path.open("rb") as log:
        log.seek(offset)
        text = log.read().decode("utf-8", errors="replace")
    count = 0
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event.name") == "voice.reply_archived":
            count += 1
    return count


def _await_archived_replies(log_path: Path, offset: int, wanted: int) -> None:
    """Wait on the server's own record that ``wanted`` replies are fully spoken."""
    deadline = time.monotonic() + ANSWER_BUDGET_MS / 1000
    while _archived_replies(log_path, offset) < wanted:
        if time.monotonic() > deadline:
            raise AssertionError(
                f"the server archived fewer than {wanted} replies, so their "
                "synthesis is not inside the window; a lane failure, not a pass"
            )
        time.sleep(0.05)


def _answer_one_turn(page: Page) -> None:
    """Speak once and wait until the reply shows up in the transcript."""
    already = page.locator(".msg.assistant").count()
    _say_the_sentence(page)
    try:
        page.wait_for_function(
            "(already) => document.querySelectorAll('.msg.assistant').length > already",
            arg=already,
            timeout=ANSWER_BUDGET_MS,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            "I spoke and was never answered, so this run cannot say whether "
            "a model was built for the turn. That is a failure of this lane, "
            "not a pass."
        ) from None


def _say_the_sentence(page: Page) -> None:
    """Hold the halo and let the microphone play the recording through."""
    box = page.locator("#mic").bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.wait_for_timeout(SPEAKING_MS)
    page.mouse.up()


# One marker per binding assert, printed ahead of it: no `finally` to print from.
_print_gate_assertion = partial(
    print_gate_assertion,
    "AC-14",
    "no-unallowlisted-model-build-on-the-request-path-after-ready",
    start="the connection offer (log offset before the press)",
    end="the server archives the second answered turn's reply",
)


def test_no_speech_model_is_loaded_while_a_caller_is_waiting_to_connect(
    speaking_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
) -> None:
    """Require zero request-path model construction once the server says ready.

    A zero count encodes the defect itself instead of timing a machine-dependent
    symptom: every request-path load in this window is a GIL-holding ONNX
    session build performed while the caller's handshake, or their sentence, is
    waiting. Warming a throwaway session at startup cannot satisfy this
    assertion, because only constructions the server itself labels
    ``operation: connection`` are counted — a warmup is labelled ``startup``.

    The window runs from the offer to a *completed turn*, not to data-channel
    open. Measured 2026-07-29, the server emitted ``voice.negotiate`` at
    10:47:16.960 and ``tts.load`` at 10:47:21.631 — 4671 ms later, and after the
    channel was already open. A window that closes at ``dc_open`` therefore
    reports zero while the load it exists to catch happens just outside it,
    which is what the first version of this test did.
    """
    _wait_until_models_are_ready(real_voice_server)

    page = speaking_page
    page.goto(f"{real_voice_server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()

    with real_voice_server_log_path.open("rb") as server_log:
        server_log.seek(0, os.SEEK_END)
        offer_log_offset = server_log.tell()
        server_log.seek(0)
        before_offer = server_log.read(offer_log_offset).decode(
            "utf-8", errors="replace"
        )

        page.locator("#session-new").click()
        expect(page.locator("#status")).to_have_text(
            "listening", timeout=CONNECT_BUDGET_MS
        )
        expect(page.locator(".msg")).to_have_count(0, timeout=CONNECT_BUDGET_MS)

        # Two answered turns, each closed on the server's record that its reply
        # was fully synthesized and archived: the transcript reaches the page
        # before the rest of the reply is spoken, so a lazy build there would
        # otherwise land outside the window. The second turn is the
        # requirement's "any subsequent turn".
        _answer_one_turn(page)
        _await_archived_replies(real_voice_server_log_path, offer_log_offset, 1)
        _answer_one_turn(page)
        _await_archived_replies(real_voice_server_log_path, offer_log_offset, 2)

        server_log.seek(offer_log_offset)
        window = server_log.read().decode("utf-8", errors="replace")

    loads = [
        cast("dict[str, object]", json.loads(line))
        for line in _model_loads_on_the_request_path(window)
    ]
    builds = [
        {
            "name": load.get("event.name"),
            "artifact": load.get("artifact"),
            "duration_ms": load.get("duration_ms"),
            "cpu_ms": load.get("cpu_ms"),
            "gc_ms": load.get("gc_ms"),
            "cpu_by_thread": load.get("cpu_by_thread"),
            "outcome": load.get("outcome"),
        }
        for load in loads
    ]
    unallowlisted = [b for b in builds if b["name"] not in ALLOWLIST]
    over_budget = [
        b
        for b in builds
        if b["name"] in ALLOWLIST
        and not (
            isinstance(b["duration_ms"], (int, float))
            and math.isfinite(b["duration_ms"])
            and 0 <= b["duration_ms"] < ALLOWLISTED_BUDGET_MS
        )
    ]
    evidence = {
        "allowlist": sorted(ALLOWLIST),
        "allowlisted_budget_ms": ALLOWLISTED_BUDGET_MS,
        "request_path_builds": builds,
        "unallowlisted": unallowlisted,
        "over_budget": over_budget,
    }
    print(f"AC14_REQUEST_PATH_BUILDS {json.dumps(evidence)}", flush=True)
    gate_measured: dict[str, object] = {
        "request_path_builds": [
            {"name": b["name"], "duration_ms": b["duration_ms"]} for b in builds
        ],
        "unallowlisted": [b["name"] for b in unallowlisted],
        "over_budget_reported_not_gated": [b["name"] for b in over_budget],
    }
    gate_witness: dict[str, object] = {
        "server": real_voice_server,
        "offer_log_offset": offer_log_offset,
        "build_trace_ids": [load.get("trace_id") for load in loads],
    }
    _print_gate_assertion(
        {
            "per_connection_build_witnessed": any(
                b["name"] == WITNESS_EVENT for b in builds
            )
        },
        measured=gate_measured,
        witness=gate_witness,
    )
    assert any(b["name"] == WITNESS_EVENT for b in builds), (
        f"no {WITNESS_EVENT} in the window: the matcher cannot see per-connection "
        f"builds, so an empty result would prove nothing: {evidence}"
    )
    # Reported, not gated here (owner ruling 2026-10-09): in this lane the
    # in-server wall time of a millisecond build measures VM scheduling. The
    # budget is proven by the warm-process contract
    # tests/suites/integration/test_the_per_connection_voice_build_fits_its_budget.py.
    print(f"AC14_INSERVER_DURATIONS {json.dumps(over_budget)}", flush=True)
    _print_gate_assertion(
        {"no_unallowlisted_request_path_build": not unallowlisted},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert not unallowlisted, (
        f"the server reported models ready, then built {len(unallowlisted)} "
        "unallowlisted model artifact(s) on the request path between the "
        f"connection offer and the end of the second answered turn: {evidence}"
        "\nEach one is a multi-second C++ constructor that does not release "
        "the GIL, so while it runs the event loop cannot service an ICE, DTLS "
        "or SCTP callback, and the caller waits."
    )
    # C2 S1: a zero count above only covers processes that declared serving.
    # Inference: every instance that emitted the witness recorded it. Workers:
    # every warm incarnation before the offer recorded it (harness M3). RED at
    # 175ada5 on this conjunct alone: the witness above holds since 056229a.
    started = _records(before_offer)
    whole = started + _records(window)
    witness_instances = _instances(loads, **{"event.name": WITNESS_EVENT})
    inference_serving = _instances(
        whole, **{"event.name": SERVING_EVENT, "component": "inference"}
    )
    warm_workers = _instances(
        started, **{"event.name": "worker.warm", "outcome": "success"}
    )
    worker_serving = _instances(
        whole, **{"event.name": SERVING_EVENT, "component": "worker"}
    )
    serving = {
        "witness_instances": sorted(witness_instances),
        "inference_serving": sorted(inference_serving),
        "warm_workers": sorted(warm_workers),
        "worker_serving": sorted(worker_serving),
    }
    print(f"AC14_SERVING {json.dumps(serving)}", flush=True)
    every_process_serving = (
        bool(witness_instances)
        and witness_instances <= inference_serving
        and bool(warm_workers)
        and warm_workers <= worker_serving
    )
    _print_gate_assertion(
        {"every_model_process_declared_serving": every_process_serving},
        measured={**gate_measured, "serving": serving},
        witness=gate_witness,
    )
    assert every_process_serving, (
        "a process that serves this conversation never recorded that it is "
        "serving, so its request-path builds read `startup` and were not "
        f"counted above: {serving}"
    )
