"""AC-8b: the answer that outlived the owner's attention comes back to find them.

The turn already survives being backgrounded — that is AC-8's precondition, and
its own test proves the answer is written, spoken and stored with nobody
listening. This asks the question that makes the survival worth anything: does
the owner ever learn the answer arrived?

Everything here is real. A real Chrome with Google's API keys, a real push
subscription against the real service, a real VAPID-signed send from the server,
and the browser's own service worker waking on the real push event. Nothing is
injected: a simulated push proves the handler and nothing about the path, and
the path is what failed in the field.

The two timestamps AC-8b asks for are collected by the probe server on :9099 —
when the answer was generated, read from the server's own log, and when the push
landed, timestamped when the worker reports receipt and posted once the shown
notification supplies its session correlation. They are
written by two different observers watching two different halves, which is the
point of collecting them in one place.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import sys
import time
import urllib.request
from collections.abc import Iterator
from http.server import HTTPServer
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import Page

from tests.scripts.push_probe_server import serve
from tests.suites.e2e.carrier_guards import (
    model_start_observation_s,
    recognized_reply_observation_s,
)
from tests.suites.e2e.lifecycle_carriers import (
    HostTimeBounds,
    measure_server_clock,
    server_event_epoch,
    void_carrier,
)
from tests.suites.e2e.test_voice_real_pipeline import (
    CONNECT_BUDGET_MS,
    say_the_sentence,
    start_new_conversation,
)
from tests.utils.deadline import DeadlineExpired, declared_wait, fail_after
from tests.utils.page_visibility import hide_page
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.push_correlation import install_push_correlation, subscribe_and_witness
from tests.utils.reply_boundaries import _wait_for_reply_window
from tests.utils.server_events import ServerEvent, ServerEventCursor

#: AC-8b runs from completed reply generation to the SW's received event,
#: including push dispatch; `voice.answer_push` is logged only AFTER send returns.
_PUSH_BUDGET_S = 30.0
_WITNESS_LAG_CEILING_S = 10.0

#: How long the model call may take to start after the microphone is released.
#: STT has to finish first, so this is not instant.
_MODEL_START_BUDGET_S = model_start_observation_s()

#: After model entry, observe generation and voice publication separately from the push limit.
_DETACH_BUDGET_S = recognized_reply_observation_s(voice=True)

#: The port the harness reserves for the probe server, and the one T2 reverses
#: over adb. Same collector for both tiers so the evidence has one shape.
_PROBE_PORT = 9099

_POLL_S = 0.5

#: What the service worker must call this notification. A digest already stands
#: under `therapy-reflection-available`, and a shared tag REPLACES rather than
#: adds — so the wrong tag here is not cosmetic, it is the notification not
#: arriving.
_ANSWER_TAG = "therapy-answer-available"


@pytest.fixture
def probe_server() -> Iterator[tuple[HTTPServer, list[dict[str, Any]]]]:
    """The AC-8b evidence collector, running for one test."""
    server, events = serve(_PROBE_PORT)
    events.clear()
    try:
        yield server, events
    finally:
        server.shutdown()


def _report(observation: dict[str, object]) -> None:
    """Put one observation in the probe server's log, from the test's side."""
    request = urllib.request.Request(  # noqa: S310 - fixed loopback probe
        f"http://127.0.0.1:{_PROBE_PORT}/",
        data=json.dumps(observation).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5):  # noqa: S310
        return


def server_accepted_subscription(server_log: Path) -> bool:
    """Whether THIS epoch's server logged a successful subscription POST.

    A browser-held endpoint is not proof the server can push to it. A server
    that never saw the POST refuses the send with `answer_push no_subscription`.
    """
    if not server_log.exists():
        return False
    for line in server_log.read_text(encoding="utf-8", errors="replace").splitlines():
        if '"api.request"' not in line or "push/subscriptions" not in line:
            continue
        try:
            record = cast("dict[str, Any]", json.loads(line))
        except ValueError:
            continue
        if (
            record.get("event.name") == "api.request"
            and record.get("http.route") == "/api/push/subscriptions"
            and record.get("operation") == "POST"
            and record.get("outcome") == "success"
        ):
            return True
    return False


def _subscribe_to_real_push(page: Page, server: str, server_log: Path) -> str:
    """Click the shipped control and witness this browser's accepted subscription."""
    # Navigation uses the app connection budget; waits for the workspace controls retain 15 s.
    page.goto(f"{server}/#model", timeout=CONNECT_BUDGET_MS)
    page.wait_for_selector("#model-workspace", state="visible", timeout=15_000)
    page.click('#memory-tabs [data-memory-tab="outreach"]')
    page.wait_for_selector("#push-subscribe", state="visible", timeout=15_000)
    with ServerEventCursor(server_log) as cursor:
        return subscribe_and_witness(
            page,
            server,
            lambda: page.click("#push-subscribe"),
            # Preserve the push setup minute after the shipped click returns.
            setup_budget=lambda: 60.0,
            cursor=cursor,
        )


def _gcm_registration_witness(
    page: Page,
    origin: str,
    *,
    nav_timeout_ms: int = 5_000,
    lookup_timeout_s: float = 15.0,
) -> dict[str, object]:
    """Read Chrome's own GCM diagnostics for this origin's web-push registration."""
    app_id_prefix = f"wp:{origin.rstrip('/')}"
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "Chrome to open GCM diagnostics"):
        diagnostics = page.context.new_page()
    registered = False
    connected = False
    text = ""
    registered_app_ids: list[str] = []
    connection_state = ""
    try:
        diagnostics.goto("chrome://gcm-internals/", timeout=nav_timeout_ms)
        lookup_deadline = time.monotonic() + lookup_timeout_s
        while time.monotonic() < lookup_deadline:
            remaining_ms = max(1, round((lookup_deadline - time.monotonic()) * 1_000))
            diagnostics.click("text=Refresh", timeout=remaining_ms)
            remaining_ms = max(1, round((lookup_deadline - time.monotonic()) * 1_000))
            text = diagnostics.locator("body").inner_text(timeout=remaining_ms)
            fields: dict[str, str] = {}
            for line in text.splitlines():
                parts = [part.strip() for part in line.split("\t")]
                if len(parts) >= 2 and parts[0] in {
                    "Registered App Ids",
                    "Connection State",
                }:
                    fields[parts[0]] = "\t".join(parts[1:]).strip()
            registered_app_ids = [
                value.strip("[],'\"")
                for value in re.split(r"[,\s]+", fields.get("Registered App Ids", ""))
                if value.strip("[],'\"")
            ]
            connection_state = fields.get("Connection State", "")
            registered = any(
                value.startswith(app_id_prefix) for value in registered_app_ids
            )
            connected = connection_state == "CONNECTED"
            if registered and connected:
                break
            diagnostics.wait_for_timeout(500)
        dump = re.sub(r"[A-Za-z0-9_\-:]{40,}", "<TOKEN>", text)[:1_500]
    finally:
        primary = sys.exception()
        try:
            with fail_after(BROWSER_COMMAND_TIMEOUT_S, "Chrome to close GCM diagnostics"):
                diagnostics.close()
        except (Exception, asyncio.CancelledError) as cleanup_error:
            if primary is None:
                raise
            primary.add_note(f"GCM diagnostics cleanup failed: {cleanup_error}")
    return {
        "app_id_prefix": app_id_prefix,
        "registered_app_id_visible": registered,
        "registered_app_ids": registered_app_ids,
        "connection_state": connection_state,
        "gcm_connected": connected,
        "visible": registered and connected,
        "diagnostics_dump_redacted": dump,
    }


def shown_answer_notification(
    page: Page, *, deadline: float, exact_url: str | None = None
) -> dict[str, object] | None:
    """The answer notification the service worker posted, if it has posted it.

    Asked of the registration rather than of a mock: this is the browser's own
    record of what is on screen, so it answers both halves at once — that the
    worker woke on a real push, and that what it showed carries the answer's tag
    instead of quietly replacing a digest.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    operation = "Chrome to read the answer notification"
    try:
        # The native query uses only the remaining push window.
        with fail_after(remaining, operation):
            shown = page.evaluate(
            """async ({tag, exactUrl}) => {
              const registration = await navigator.serviceWorker.getRegistration();
              if (!registration) return null;
              const notifications = (await registration.getNotifications({tag}))
                .filter((item) => exactUrl === null || item.data?.url === exactUrl);
              if (notifications.length === 0) return null;
              const notification = notifications[0];
              return {
                tag: notification.tag,
                body: notification.body,
                url: notification.data?.url || "",
                count: notifications.length,
              };
            }""",
                {"tag": _ANSWER_TAG, "exactUrl": exact_url},
            )
    except DeadlineExpired as error:
        if error.what != operation:
            raise
        return None
    return cast("dict[str, object] | None", shown) if time.monotonic() <= deadline else None


def probe_events_before(
    events: list[dict[str, Any]], expires_at: float, *, not_before: float = -math.inf
) -> list[dict[str, Any]]:
    """Select evidence stamped by the host collector before the original cutoff."""
    return [
        event for event in list(events)
        if isinstance(event.get("received_at"), (float, int))
        and not_before <= event["received_at"] <= expires_at
    ]


def probe_shown_notification(
    events: list[dict[str, Any]], exact_url: str
) -> dict[str, object] | None:
    """Read the worker's own shown event for this session without querying Chrome."""
    return next(
        (
            {"tag": event.get("tag"), "url": exact_url, "count": None}
            for event in list(events)
            if event.get("name") == "sw_notification_shown"
            and event.get("tag") == _ANSWER_TAG
            and event.get("url") == exact_url
        ),
        None,
    )


def _correlated_receipts(
    events: list[dict[str, Any]], exact_url: str
) -> list[dict[str, Any]]:
    """Select receipts for this fresh session's sole answer, never shown events."""
    return [
        event
        for event in list(events)
        if event.get("name") == "sw_push"
        and event.get("outcome") == "received"
        and event.get("payload_type") == "answer_available"
        and event.get("expected_tag") == _ANSWER_TAG
        and event.get("notification_url") == exact_url
        and event.get("session_id") == exact_url.removeprefix("/#session/")
    ]


def _observe_t1_push(
    page: Page, events: list[dict[str, Any]], exact_url: str,
    cursor: ServerEventCursor, *, generated_at: HostTimeBounds, after_ordinal: int,
) -> tuple[dict[str, object] | None, list[dict[str, Any]], list[ServerEvent]]:
    """Observe the answer notification, receipts and sender records."""
    # Include every possible in-window receipt; the verdict checks the proven window.
    expires_at = generated_at.latest + _PUSH_BUDGET_S
    remaining = max(0.0, expires_at - time.time())
    deadline = time.monotonic() + remaining
    not_before = generated_at.earliest
    shown: dict[str, object] | None = None
    while True:
        shown = (
            shown or probe_shown_notification(
                probe_events_before(events, expires_at, not_before=not_before), exact_url
            )
            or shown_answer_notification(page, deadline=deadline, exact_url=exact_url)
            or probe_shown_notification(
                probe_events_before(events, expires_at, not_before=not_before), exact_url
            )
        )
        if time.monotonic() >= deadline:
            break
        time.sleep(min(_POLL_S, max(0.0, deadline - time.monotonic())))

    admitted = probe_events_before(events, expires_at, not_before=not_before)
    # The send is diagnostic; the archived reply remains the latency anchor.
    sends = [
        event
        for event in cursor.snapshot()
        if event.ordinal > after_ordinal
        and event.record.get("event.name") == "voice.answer_push"
    ]
    return (
        shown or probe_shown_notification(admitted, exact_url),
        _correlated_receipts(admitted, exact_url),
        sends,
    )


@pytest.mark.t1
def test_an_answer_that_lands_while_the_app_is_hidden_reaches_the_owner_as_a_push(
    voice_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
    probe_server: tuple[HTTPServer, list[dict[str, Any]]],
) -> None:
    """A hidden app is told, by real push, that its answer is ready."""
    _server, events = probe_server
    page = voice_page

    endpoint = _subscribe_to_real_push(
        page, real_voice_server, real_voice_server_log_path
    )
    # A browser without Google's API keys returns no endpoint at all. That is a
    # harness misconfiguration and the spec says so in as many words — it is not
    # a reason to skip, and a skipped tier leaves AC-8 unproven.
    https_endpoint = endpoint.startswith("https://")
    fcm_endpoint = "fcm" in endpoint
    gcm = _gcm_registration_witness(page, real_voice_server)
    ac8a_conjuncts = {
        "https_endpoint": https_endpoint,
        "fcm_endpoint": fcm_endpoint,
        "registered_app_id_matches_origin": gcm["registered_app_id_visible"] is True,
        "connection_state_exactly_connected": gcm["connection_state"] == "CONNECTED",
    }
    ac8a_gate: dict[str, object] = {
        "ac": "AC-8",
        "claim": "real-fcm-subscription-and-gcm-diagnostics",
        "evaluated": True,
        "passed": all(ac8a_conjuncts.values()),
        "conjuncts": ac8a_conjuncts,
        "window": {
            "start": "accepted subscription POST",
            "end": "chrome://gcm-internals registration lookup",
        },
        "witness": {
            "accepted_post": True,
            "endpoint_scheme": endpoint.split(":", 1)[0],
            "fcm_endpoint": fcm_endpoint,
            **gcm,
        },
        "reddening": (
            "non-FCM endpoint, no wp:<origin> app id registered, "
            "or GCM connection state != CONNECTED"
        ),
    }
    print(f"GATE_ASSERTION {json.dumps(ac8a_gate, sort_keys=True)}", flush=True)
    _report({"name": "push_registration_diagnostics", **ac8a_gate})
    assert https_endpoint, (
        f"push subscription produced no usable endpoint: {endpoint!r}"
    )
    assert fcm_endpoint, (
        f"push subscription produced no usable FCM endpoint: {endpoint!r}"
    )
    assert gcm["visible"] is True, (
        f"AC-8a GCM diagnostics did not record this origin's registration: {gcm!r}"
    )
    install_push_correlation(page, probe_port=_PROBE_PORT, answer_tag=_ANSWER_TAG)

    start_new_conversation(page, real_voice_server)
    # A blank conversation is named by the channel's greeting, after `listening`.
    page.wait_for_function(
        "() => typeof openSessionId === 'string'", timeout=CONNECT_BUDGET_MS
    )
    # The connection wait above already saw the greeting; this just reads its ID.
    with fail_after(CONNECT_BUDGET_MS / 1_000, "browser to read the push session ID"):
        session_id: object = page.evaluate("() => openSessionId")
    assert isinstance(session_id, str), "no fresh live session ID"
    assert session_id, "empty live session ID"
    exact_url = f"/#session/{session_id}"

    with ServerEventCursor(real_voice_server_log_path) as cursor:
        say_the_sentence(page)
        # The release ends the gesture; the turn's `end` follows once the capture
        # producer has placed the stop (about 110 ms on the track processor).
        page.wait_for_function(
            """() => Object.values(window.__captured || {})
              .some((turn) => turn.phases.includes("end") && turn.chunks > 0)""",
            timeout=10_000,
        )
        turn_ids: object = page.evaluate(
            """() => Object.entries(window.__captured || {})
              // A cancelled calibration press ends without audio; not a message.
              .filter(([, turn]) => turn.phases.includes("end") && turn.chunks > 0)
              .map(([id]) => id)"""
        )
        assert isinstance(turn_ids, list)
        candidates = cast("list[object]", turn_ids)
        assert len(candidates) == 1, (
            f"the hidden flow did not send exactly one turn: {candidates!r}"
        )
        turn_id = candidates[0]
        assert isinstance(turn_id, str), f"invalid captured turn ID: {turn_id!r}"
        # An unrelated model call (or one from an earlier run) is not this reply.
        with declared_wait(_MODEL_START_BUDGET_S + BROWSER_COMMAND_TIMEOUT_S, "the model started on the reply"):
            model_start = cursor.wait_for_fields(
                {
                    "event.name": "llm.attempt_started",
                    "operation": "reply",
                    "turn_id": turn_id,
                },
                timeout=_MODEL_START_BUDGET_S,
            )
        assert not any(
            event.record.get("event.name") == "voice.reply_archived"
            for event in cursor.snapshot()
        ), "the answer completed before the required background"
        hide_page(page)
        hidden_at = time.time()
        with declared_wait(_DETACH_BUDGET_S + BROWSER_COMMAND_TIMEOUT_S, "the hidden turn's reply window"):
            reply_window = _wait_for_reply_window(
                cursor, {turn_id}, deadline=time.monotonic() + _DETACH_BUDGET_S
            )
        completion_observed_at = time.time()
        assert not reply_window.timed_out, (
            f"the hidden turn never completed: {reply_window!r}"
        )
        assert not reply_window.pending_drains, (
            f"the hidden turn has unclaimed drains: {reply_window!r}"
        )
        assert len(reply_window.boundaries) == 1, (
            f"the hidden turn did not own one reply boundary: {reply_window!r}"
        )
        boundary = reply_window.boundaries[0]
        assert boundary.started == model_start
        assert len(boundary.archives) == 1
        assert len(boundary.terminals) == 1
        terminal = boundary.terminals[0]
        for key in ("turn_id", "trace_id", "span_id"):
            assert model_start.record.get(key), f"reply start missing {key}"
            assert terminal.record.get(key) == model_start.record[key], (
                f"reply terminal does not match the hidden turn's {key}"
            )
        completion = boundary.archives[0]
        # Archived marks the complete, durable text+TTS answer before the detach
        # waiter dispatches push; the LLM terminal alone can precede audio finish.
        server_generated_at = server_event_epoch(completion.record)
        on_host = measure_server_clock(real_voice_server, real_voice_server_log_path)
        measured_generation = on_host(server_generated_at)
        generated_at = HostTimeBounds(
            measured_generation.earliest, min(measured_generation.latest, completion_observed_at)
        )
        assert generated_at.earliest <= generated_at.latest, (
            "server clock bracket disagrees with the reply observation"
        )
        assert generated_at.earliest >= hidden_at, "cannot prove the answer finished after the app hid"
        server_clock_lag = completion_observed_at - generated_at.earliest

        _report(
            {
                "name": "answer_generated",
                "hidden_at": hidden_at,
                "generated_at": generated_at.earliest,
                "generated_at_latest": generated_at.latest,
                "generation_event": completion.record,
                "turn_id": turn_id,
                "notification_url": exact_url,
                "server_clock_alignment_lag_seconds": server_clock_lag,
            }
        )
        shown, arrivals, sends = _observe_t1_push(
            page, events, exact_url, cursor,
            generated_at=generated_at, after_ordinal=completion.ordinal,
        )
        reply_starts = [
            event
            for event in cursor.snapshot()
            if event.record.get("event.name") == "llm.attempt_started"
            and event.record.get("operation") == "reply"
        ]

    landed_at: float | None = None
    probe_received_at: float | None = None
    if len(arrivals) == 1:
        # The probe stamps the service worker's push event in epoch ms.
        client_at: object = arrivals[0].get("sw_event_at")
        received_at: object = arrivals[0].get("received_at")
        if isinstance(client_at, (int, float)) and math.isfinite(client_at):
            landed_at = client_at / 1_000
        if isinstance(received_at, (int, float)) and math.isfinite(received_at):
            probe_received_at = float(received_at)
    delta_ms = (landed_at - generated_at.earliest) * 1_000 if landed_at is not None else None
    probe_delta_ms = (
        (probe_received_at - generated_at.earliest) * 1_000
        if probe_received_at is not None
        else None
    )
    receipt_clock_lag = (
        probe_received_at - landed_at
        if probe_received_at is not None and landed_at is not None
        else None
    )
    sent = sends[0] if len(sends) == 1 else None
    server_sent_at = server_event_epoch(sent.record) if sent else None
    sent_at = on_host(server_sent_at).earliest if server_sent_at is not None else None
    other_checks_passed = (
        reply_starts == [model_start]
        and shown is not None
        and shown.get("tag") == _ANSWER_TAG
        and shown.get("url") == exact_url
        and len(arrivals) == 1
        and sent is not None
        and sent.record.get("outcome") == "success"
        and server_sent_at is not None
        and server_sent_at >= server_generated_at
        and 0 <= server_clock_lag <= _WITNESS_LAG_CEILING_S
        and receipt_clock_lag is not None
        and 0 <= receipt_clock_lag <= _WITNESS_LAG_CEILING_S
    )
    receipt_timing = (
        generated_at.receipt_within(landed_at, probe_received_at, budget_s=_PUSH_BUDGET_S)
        if landed_at is not None and probe_received_at is not None else False
    )
    passed = other_checks_passed and receipt_timing is True
    gate: dict[str, object] = {
        "ac": "AC-8",
        "claim": "sw-push-within-30s-of-reply-generation",
        "evaluated": True,
        "passed": passed,
        "window": {
            "start_epoch": generated_at.earliest,
            "start_epoch_latest": generated_at.latest,
            "end_epoch": generated_at.latest + _PUSH_BUDGET_S,
            "budget_ms": _PUSH_BUDGET_S * 1_000,
            "clock_alignment_ceiling_seconds": _WITNESS_LAG_CEILING_S,
        },
        "witness": {
            "turn_id": turn_id,
            "reply_start_ordinal": model_start.ordinal,
            "generation_ordinal": completion.ordinal,
            "generation_event": completion.record.get("event.name"),
            "generation_outcome": completion.record.get("outcome"),
            "notification_url": exact_url,
            "tag": _ANSWER_TAG,
            "correlated_receipts": len(arrivals),
            "job_id": arrivals[0].get("job_id") if len(arrivals) == 1 else None,
            "send_outcomes": [event.record.get("outcome") for event in sends],
        },
        "measured": {
            "generated_at": generated_at.earliest,
            "generated_at_latest": generated_at.latest,
            "sw_received_at": landed_at,
            "probe_received_at": probe_received_at,
            "sent_at": sent_at,
            "delta_ms": delta_ms,
            "probe_delta_ms": probe_delta_ms,
            "server_clock_alignment_lag_seconds": server_clock_lag,
            "receipt_clock_alignment_lag_seconds": receipt_clock_lag,
        },
        "reddening": {"delta_ms_gt": 30_000, "missing_correlation": True},
    }
    if receipt_timing is None and other_checks_passed:
        reason = "measured clock uncertainty straddles the push receipt window"
        void_carrier(
            reason,
            {"window": gate["window"], "measured": gate["measured"]},
            pending={"reply_and_push_evidence": other_checks_passed, "receipt_within_window": False},
            explains={"receipt_within_window": reason},
        )
    print(f"GATE_ASSERTION {json.dumps(gate, sort_keys=True)}", flush=True)
    _report(
        {
            "name": "answer_push_timing",
            **gate,
            "hidden_at": hidden_at,
            "sent_at": sent_at,
        }
    )

    assert shown is not None, (
        f"the service worker never showed the answer notification; probe log: {events}"
    )
    assert shown["tag"] == _ANSWER_TAG, (
        f"the answer notification carried {shown['tag']!r}, which would replace "
        "a standing digest instead of arriving beside it"
    )
    assert shown["url"] == exact_url, (
        f"a tap on this notification opens {shown['url']!r}, not the "
        "conversation holding the answer"
    )

    assert len(arrivals) == 1, (
        f"expected one exactly correlated SW receipt; probe log: {events}"
    )
    assert sent is not None, "the server never logged sending the answer push"
    outcome = sent.record.get("outcome")
    assert outcome == "success", (
        f"the server's own send reported {outcome!r}, so whatever the browser "
        "showed did not come from this answer"
    )
    assert passed, (
        f"AC-8b timing/correlation failed: {json.dumps(gate, sort_keys=True)}"
    )
