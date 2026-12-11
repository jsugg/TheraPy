"""The speech models run in their own process, not in the one serving the voice.

Spec Decisions 2026-11-04: speech-to-text and text-to-speech run in one shared
inference process, so that heavy model work and its CPU never share the
interpreter whose event loop carries every connection's ICE, DTLS and SCTP.

The witness is the server's own record: the inference service logs each request
it serves (`inference.request`), stamped like every record with its process's
`service.instance.id` (a random id made once per process at import,
`observability/logging.py:32`). For one answered turn, the
recognition and the synthesis must both be served by a process other than the
one that answered the offer (`voice.offer`, which is main now that conversations
are hosted) and every conversation worker (`worker.warm`). Today both run in the
serving process and no `inference.request` is logged at all.

Real e2e: a real browser speaking a real recording over WebRTC to the
production-mode server (`real_voice_server`), whose models are real.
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

from tests.suites.e2e.carrier_guards import reply_observation_ms, reply_observation_s
from tests.suites.e2e.voice_helpers import process_identities
from tests.utils.gate_marker import GateMarker

pytestmark = pytest.mark.e2e

#: Long enough for the recording to play through the fake microphone.
SPEAKING_MS = 6500
#: A connection the owner would still be waiting through is a failure either way.
CONNECT_BUDGET_MS = 60_000
#: From one release through decode, words, and the stored reply.
ANSWER_BUDGET_MS = reply_observation_ms()
#: The same start, through synthesis and the archive commit.
ARCHIVE_BUDGET_S = reply_observation_s(voice=True)


def _records(text: str) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            out.append(cast("dict[str, object]", record))
    return out


def _read_from(log_path: Path, offset: int) -> str:
    with log_path.open("rb") as log:
        log.seek(offset)
        return log.read().decode("utf-8", errors="replace")


def _await_archived_reply(log_path: Path, offset: int, *, deadline: float) -> None:
    """Wait on the server's own record that the reply was fully synthesized."""
    while not any(
        r.get("event.name") == "voice.reply_archived"
        for r in _records(_read_from(log_path, offset))
    ):
        if time.monotonic() > deadline:
            raise AssertionError(
                "the reply was never archived, so its synthesis is not inside the "
                "window; a lane failure, not a pass"
            )
        time.sleep(0.05)


def _say_the_sentence(page: Page) -> None:
    box = page.locator("#mic").bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.wait_for_timeout(SPEAKING_MS)
    page.mouse.up()


def test_a_turn_is_recognised_and_spoken_by_a_process_other_than_the_voice_one(
    speaking_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
) -> None:
    """One answered turn: both its recognition and its synthesis served elsewhere.

    Observation window (G-17): from the byte offset of `server.log` taken
    immediately before the page is told to connect, to the server's record that
    the turn's reply was archived (its synthesis complete). The deciding values
    are printed before they are asserted on.
    """
    page = speaking_page
    page.goto(f"{real_voice_server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()

    with real_voice_server_log_path.open("rb") as server_log:
        server_log.seek(0, os.SEEK_END)
        offset = server_log.tell()

    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text("listening", timeout=CONNECT_BUDGET_MS)
    already = page.locator(".msg.assistant").count()
    _say_the_sentence(page)
    archive_by = time.monotonic() + ARCHIVE_BUDGET_S
    try:
        page.wait_for_function(
            "(already) => document.querySelectorAll('.msg.assistant').length > already",
            arg=already,
            timeout=ANSWER_BUDGET_MS,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            "I spoke and was never answered, so this run cannot say where the "
            "models ran; a lane failure, not a pass"
        ) from None
    _await_archived_reply(real_voice_server_log_path, offset, deadline=archive_by)

    window = _records(_read_from(real_voice_server_log_path, offset))
    offers = [r for r in window if r.get("event.name") == "voice.offer"]
    processes = process_identities(real_voice_server_log_path)
    serving_instances = {
        *(r.get("service.instance.id") for r in offers),
        *processes.workers,
    }
    served = [
        {
            "operation": r.get("operation"),
            "instance": r.get("service.instance.id"),
            "outcome": r.get("outcome"),
        }
        for r in window
        if r.get("event.name") == "inference.request"
    ]
    print(
        "INFERENCE_PLACEMENT "
        + json.dumps(
            {"serving_instances": sorted(map(str, serving_instances)), "served": served}
        ),
        flush=True,
    )
    gate = GateMarker(
        "AC-13",
        "speech-recognised-and-spoken-outside-voice-process",
        start="byte offset of server.log before page connects",
        end="turn reply archived",
        server=real_voice_server,
    )
    gate.measured.update(
        serving_instances=sorted(map(str, serving_instances)),
        served=served,
    )
    gate.record({"voice_offer_witnessed": bool(offers)})
    assert offers, "no voice.offer in the window: the serving process is unknown"
    elsewhere = {
        str(s["operation"])
        for s in served
        if s["instance"] not in serving_instances and s["outcome"] == "success"
    }
    both_elsewhere = {"transcribe", "synthesize"} <= elsewhere
    gate.record({"transcribe_and_synthesize_outside_voice_process": both_elsewhere})
    assert both_elsewhere, (
        "this turn's speech was not both recognised and spoken by a process other "
        f"than the one serving the voice (instances {sorted(map(str, serving_instances))}): "
        f"served elsewhere {sorted(elsewhere)}, all inference requests {served}"
    )
    gate.emit()
