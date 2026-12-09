"""C3 Part 9: a marked Web Push outlives the publishing worker."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from http.server import HTTPServer
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import CDPSession, Page

from tests.scripts.push_probe_server import serve
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    SeamName,
    await_quiescence,
    drive_seam,
    measure_server_clock,
    say_one_turn,
    server_event_epoch,
    void_carrier,
    wait_for_held,
    wait_until_accepted,
)
from tests.suites.e2e.test_an_answer_that_lands_while_the_app_is_hidden_reaches_the_owner_as_a_push import (
    _ANSWER_TAG,  # pyright: ignore[reportPrivateUsage]
    _PROBE_PORT,  # pyright: ignore[reportPrivateUsage]
    _subscribe_to_real_push,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_main_discovers_a_published_answer_its_worker_never_reported import (
    _worker_epoch,  # pyright: ignore[reportPrivateUsage]
    await_the_answer_push,
)
from tests.suites.e2e.test_my_answer_survives_the_worker_under_my_conversation_being_killed import (
    _kill,  # pyright: ignore[reportPrivateUsage]
    _warm_record,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import current_session_id, open_empty_conversation
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.push_correlation import install_push_correlation
from tests.utils.server_events import ServerEventCursor

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier, pytest.mark.t1]

_WORKERS: Final = 2
_HELD_WITHIN_S: Final = 180.0
_RECEIPT_WITHIN_S: Final = 30.0
# Covers arm/record/accept and kill/release outside the publication and mark waits.
_ARM_MARGIN_S: Final = 60.0
_PUSH_ARM_DEADLINE_S: Final = _HELD_WITHIN_S + _RECEIPT_WITHIN_S + _ARM_MARGIN_S


def marked_barrier_failure(log: Path, since: int, before_wait: int) -> str:
    """Diagnose an unused main seam's expiry before the marked-barrier wait."""
    expired = [
        row
        for row in records(log, since, before_wait)
        if row.get("event.name") == "test_seam"
        and row.get("operation") == "hold_before_push_send"
        and row.get("outcome") == "released_by_timeout"
        and row.get("count") == 0
        and row.get("incarnation") is None
    ]
    if expired:
        return (
            "invalid boundary: hold_before_push_send expired unused before the "
            "marked-barrier wait (released_by_timeout, count=0); "
            f"arm deadline={_PUSH_ARM_DEADLINE_S:g}s; main expiry={expired[-1]!r}"
        )
    return "main did not reach the held post-mark/pre-send boundary"


@pytest.fixture
def probe_server() -> Iterator[tuple[HTTPServer, list[dict[str, Any]]]]:
    """The AC-8b evidence collector, running for one test."""
    server, events = serve(_PROBE_PORT)
    events.clear()
    try:
        yield server, events
    finally:
        server.shutdown()


def test_a_marked_push_outlives_the_worker_that_published_its_answer(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
    probe_server: tuple[HTTPServer, list[dict[str, Any]]],
) -> None:
    """Worker death cannot cancel or re-arm main's in-flight attempt.

    The page is hidden once U is durably accepted, so nobody watches when the answer
    becomes whole. Observation window: the publication barrier is reached within 180 s,
    main's post-mark/pre-send barrier within 30 s, and the real SW receipt within 30 s
    after release, read while still hidden. The exact session then renders a playable
    reply within 10 s.
    """
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    _probe, events = probe_server
    await_quiescence(server, workers=_WORKERS)
    page = lifecycle_fault_pages()
    endpoint = _subscribe_to_real_push(page, server, log)
    assert endpoint.startswith("https://"), endpoint
    read_worker_receipts = install_push_correlation(page, probe_port=_PROBE_PORT, answer_tag=_ANSWER_TAG)
    open_empty_conversation(page, server)
    session_id = current_session_id(page)
    exact_url = f"/#session/{session_id}"
    start_offset = log.stat().st_size
    arms: tuple[tuple[SeamName, float], ...] = (
        ("hold_before_landing_report", 300.0),
        ("hold_before_push_send", _PUSH_ARM_DEADLINE_S),
    )
    for seam, deadline in arms:
        drive_seam(server, seam, "arm", session_id=session_id, deadline_s=deadline)
    visibility: CDPSession | None = None
    released: set[str] = set()
    try:
        turn_id = say_one_turn(page)
        wait_until_accepted(page, turn_id)
        visibility, hidden_by = hide_page(page)
        publication = wait_for_held(
            log,
            start_offset,
            "hold_before_landing_report",
            within_s=_HELD_WITHIN_S,
            session_id=session_id,
            turn_id=turn_id,
        )
        assert publication is not None, "the answer never became playable"
        victim = _warm_record(log, publication.get("service.instance.id"))
        assert victim.get("pid") == publication.get("pid"), (publication, victim)
        before_mark_wait = log.stat().st_size
        marked = wait_for_held(
            log,
            start_offset,
            "hold_before_push_send",
            within_s=_RECEIPT_WITHIN_S,
            session_id=session_id,
        )
        assert marked is not None, marked_barrier_failure(
            log, start_offset, before_mark_wait
        )
        on_host = measure_server_clock(server, log)
        with ServerEventCursor(log) as cursor:
            _kill(cast(int, victim["pid"]))
            ack = drive_seam(server, "hold_before_push_send", "release", session_id=session_id)
            assert ack.get("outcome") == "released", f"main did not release the held push: {ack!r}"
            released.add("hold_before_push_send")
            # Main stamps the release before the sender can resume; bound delivery of that log by the receipt budget.
            witness = cursor.wait_for(
                lambda row: row.get("event.name") == "test_seam"
                and row.get("operation") == "hold_before_push_send"
                and row.get("outcome") == "released"
                and row.get("incarnation") is None
                and row.get("pid") == marked.get("pid")
                and row.get("count") == 1,
                timeout=_RECEIPT_WITHIN_S,
            )
        release = on_host(server_event_epoch(witness.record))
        drive_seam(
            server, "hold_before_landing_report", "release", session_id=session_id
        )
        released.add("hold_before_landing_report")
        _shown, receipts = await_the_answer_push(
            page, events, exact_url, expires_at=release.latest + _RECEIPT_WITHIN_S,
            query_native=False, not_before=release.earliest, read_worker_receipts=read_worker_receipts,
            require_worker_after_release=True,
        )
    finally:
        for seam in ("hold_before_push_send", "hold_before_landing_report"):
            if seam not in released:
                cleanup.release(seam, session_id=session_id)
        if visibility is not None:
            show_page(page, visibility)

    page.goto(f"{server}{exact_url}")
    page.wait_for_selector(".msg.assistant[data-audio-url]", timeout=10_000)
    window = records(log, start_offset, log.stat().st_size)
    marks = [
        row
        for row in window
        if row.get("event.name") == "voice.answer_push_attempt"
        and row.get("session_id") == session_id
    ]
    sends = [
        row
        for row in window
        if row.get("event.name") == "voice.answer_push"
        and row.get("session_id") == session_id
    ]
    checks = {"one_mark": len(marks) == 1, "one_send": len(sends) == 1, "one_receipt": len(receipts) == 1}
    receipt_timing: bool | None = False
    if len(receipts) == 1:
        worker_at = _worker_epoch(receipts[0])
        reported_at: float = receipts[0]["received_at"]
        receipt_timing = release.receipt_within(worker_at, reported_at, budget_s=_RECEIPT_WITHIN_S)
        if receipt_timing is None and all(checks.values()):
            reason = "measured clock uncertainty straddles the push receipt window"
            void_carrier(
                reason,
                {"release_earliest": release.earliest, "release_latest": release.latest,
                 "budget_s": _RECEIPT_WITHIN_S, "worker_at": worker_at, "reported_at": reported_at},
                pending={**checks, "receipt_within_window": False},
                explains={"receipt_within_window": reason},
            )
    print(
        "[c3-part9] "
        + json.dumps(
            {
                "session": session_id,
                "turn": turn_id,
                "hidden_by": hidden_by,
                "marks": len(marks),
                "sends": len(sends),
                "receipts": len(receipts),
            }
        )
    )
    print_gate_assertion(
        "AC-8",
        "worker death neither cancels nor repeats main's marked push attempt",
        {**checks, "receipt_within_window": receipt_timing is True},
        start="main's attempt marked, worker killed with the send held",
        end="service-worker receipt for the exact session",
        measured={"marks": len(marks), "sends": len(sends), "receipts": len(receipts)},
        witness={"session": session_id, "turn": turn_id, "url": exact_url},
    )
    assert len(marks) == 1
    assert len(sends) == 1
    assert len(receipts) == 1, "expected one receipt after main's actual release"
    assert receipt_timing is True, f"receipt was outside the window for the measured release: {release!r}"
    cleanup.judge()
