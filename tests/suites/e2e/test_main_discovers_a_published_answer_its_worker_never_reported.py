"""C3 Part 8: main discovers a durable answer after its worker dies pre-report."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Callable, Iterator
from http.server import HTTPServer
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import CDPSession, Page

from tests.scripts.push_probe_server import serve
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    PageSilence,
    await_quiescence,
    drive_seam,
    say_one_turn,
    wait_for_held,
    wait_until_accepted,
)
from tests.suites.e2e.test_an_answer_that_lands_while_the_app_is_hidden_reaches_the_owner_as_a_push import (
    _ANSWER_TAG,  # pyright: ignore[reportPrivateUsage]
    _PROBE_PORT,  # pyright: ignore[reportPrivateUsage]
    _correlated_receipts,  # pyright: ignore[reportPrivateUsage]
    _subscribe_to_real_push,  # pyright: ignore[reportPrivateUsage]
    probe_events_before,
    probe_shown_notification,
    shown_answer_notification,
)
from tests.suites.e2e.test_my_answer_survives_the_worker_under_my_conversation_being_killed import (
    _kill,  # pyright: ignore[reportPrivateUsage]
    _warm_record,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import current_session_id, open_empty_conversation
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.push_correlation import install_push_correlation

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier, pytest.mark.t1]

_WORKERS: Final = 2
_HELD_WITHIN_S: Final = 180.0
_SEAM_DEADLINE_S: Final = 300.0
_RECEIPT_WITHIN_S: Final = 30.0
#: How often the hidden page's notification and the probe's receipts are read.
_POLL_S: Final = 0.5


def _worker_epoch(event: dict[str, Any]) -> float:
    stamp: object = event.get("sw_event_at")
    assert isinstance(stamp, (int, float)), "push receipt report has no worker timestamp"
    assert math.isfinite(stamp), "push receipt report has an invalid worker timestamp"
    return stamp / 1_000


def _reconcile_push_reports(
    worker_receipts: list[dict[str, Any]],
    collected: list[dict[str, Any]],
    expires_at: float,
) -> None:
    """Require an acknowledged host report for each worker delivery by cutoff."""
    recorded = Counter[float]()
    for receipt in worker_receipts:
        stamp = _worker_epoch(receipt)
        if stamp <= expires_at:
            assert receipt.get("reported") is True, (
                f"push receipt report failed or was unacknowledged at worker time {stamp}"
            )
            recorded[stamp] += 1
    received = Counter(
        _worker_epoch(event)
        for event in probe_events_before(collected, expires_at)
        if event.get("name") == "sw_push"
    )
    assert recorded == received, (
        f"push receipt report missing or duplicated: worker={recorded!r}, collector={received!r}"
    )


def await_the_answer_push(
    page: Page, events: list[dict[str, Any]], exact_url: str, *, expires_at: float,
    read_worker_receipts: Callable[[], list[dict[str, Any]]],
    query_native: bool = True,
    not_before: float = -math.inf,
    require_worker_after_release: bool = False,
) -> tuple[dict[str, object] | None, list[dict[str, Any]]]:
    """The answer notification for `exact_url` and its correlated push receipts, read
    while hidden. Exactly-once callers read receipts through the release cutoff.

    The registration can miss a notification the OS took (trap 6c), so the probe's
    `sw_notification_shown` witnesses it too. Receipt-only carriers can omit the
    native query without shortening the window for observing duplicate receipts.
    """
    # Evidence uses host wall time; polling gets only the time left at entry.
    remaining = max(0.0, expires_at - time.time())
    deadline = time.monotonic() + remaining
    shown: dict[str, object] | None = None
    while True:
        shown = shown or probe_shown_notification(
            probe_events_before(events, expires_at, not_before=not_before), exact_url
        )
        if shown is None and query_native:
            shown = (
                shown_answer_notification(page, deadline=deadline, exact_url=exact_url)
                or probe_shown_notification(
                    probe_events_before(events, expires_at, not_before=not_before), exact_url
                )
            )
        if time.monotonic() >= deadline:
            # Sample again after seeing expiry so in-budget arrivals aren't lost to scheduling.
            collected = list(events)
            _reconcile_push_reports(read_worker_receipts(), collected, expires_at)
            admitted = probe_events_before(collected, expires_at, not_before=not_before)
            receipts = _correlated_receipts(admitted, exact_url)
            if require_worker_after_release:
                receipts = [receipt for receipt in receipts if not_before <= _worker_epoch(receipt) <= expires_at]
            return shown or probe_shown_notification(admitted, exact_url), receipts
        time.sleep(min(_POLL_S, max(0.0, deadline - time.monotonic())))


@pytest.fixture
def probe_server() -> Iterator[tuple[HTTPServer, list[dict[str, Any]]]]:
    """The AC-8b evidence collector, running for one test."""
    server, events = serve(_PROBE_PORT)
    events.clear()
    try:
        yield server, events
    finally:
        server.shutdown()


def test_main_discovers_a_published_answer_its_worker_never_reported(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
    probe_server: tuple[HTTPServer, list[dict[str, Any]]],
) -> None:
    """A killed pre-report worker cannot keep its playable reply undiscoverable.

    The page is hidden and silenced once U is durably accepted, so nobody watches when
    the answer becomes whole. Observation window: the durable-publication barrier is
    observed within 180 s; after the kill, Chrome's service-worker notification for the
    exact session and its correlated receipt appear within 30 s, read while still
    hidden. Opening its exact URL must show the archived-audio assistant turn within
    10 s.
    """
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    _probe, events = probe_server
    await_quiescence(server, workers=_WORKERS)
    page = lifecycle_fault_pages()
    silence = PageSilence.install(page)
    endpoint = _subscribe_to_real_push(page, server, log)
    assert endpoint.startswith("https://"), endpoint
    read_worker_receipts = install_push_correlation(page, probe_port=_PROBE_PORT, answer_tag=_ANSWER_TAG)
    open_empty_conversation(page, server)
    session_id = current_session_id(page)
    exact_url = f"/#session/{session_id}"
    start_offset = log.stat().st_size
    drive_seam(
        server,
        "hold_before_landing_report",
        "arm",
        session_id=session_id,
        deadline_s=_SEAM_DEADLINE_S,
    )
    visibility: CDPSession | None = None
    released = False
    try:
        turn_id = say_one_turn(page)
        wait_until_accepted(page, turn_id)
        silence.silence(True)
        visibility, hidden_by = hide_page(page)
        held = wait_for_held(
            log,
            start_offset,
            "hold_before_landing_report",
            within_s=_HELD_WITHIN_S,
            session_id=session_id,
            turn_id=turn_id,
        )
        assert held is not None, "the playable publication never reached its barrier"
        victim = _warm_record(log, held.get("service.instance.id"))
        assert victim.get("pid") == held.get("pid"), (held, victim)
        _kill(cast(int, victim["pid"]))
        release_started_at = time.time()
        expires_at = release_started_at + _RECEIPT_WITHIN_S
        drive_seam(
            server, "hold_before_landing_report", "release", session_id=session_id
        )
        released = True
        shown, receipts = await_the_answer_push(
            page, events, exact_url, expires_at=expires_at, not_before=release_started_at,
            read_worker_receipts=read_worker_receipts,
        )
    finally:
        if not released:
            cleanup.release("hold_before_landing_report", session_id=session_id)
        if visibility is not None:
            show_page(page, visibility)

    print(
        "[c3-part8] "
        + json.dumps(
            {
                "session": session_id,
                "turn": turn_id,
                "hidden_by": hidden_by,
                "shown": shown,
                "receipts": receipts,
            },
            default=str,
        )
    )
    print_gate_assertion(
        "AC-8",
        "main discovers a publication its worker never reported and pushes it",
        {
            "shown": shown is not None,
            "exact_url": shown is not None and shown.get("url") == exact_url,
            "one_receipt": len(receipts) == 1,
        },
        start="worker killed at hold_before_landing_report",
        end="service-worker receipt for the exact session",
        measured={"receipts": len(receipts)},
        witness={"session": session_id, "turn": turn_id, "url": exact_url},
    )
    assert shown is not None
    assert shown.get("url") == exact_url
    assert len(receipts) == 1
    page.goto(f"{server}{exact_url}")
    page.locator(".msg.assistant[data-audio-url]").wait_for(
        state="visible", timeout=10_000
    )
    cleanup.judge()
