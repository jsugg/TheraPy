"""AC-11 foreground half (e2e): voice messaging stays fully functional with no Push.

The DOM lane already pins the labelling half — on a browser without the Push
API the push control is hidden or labelled unavailable instead of inviting a
press (tests/suites/dom/
test_a_browser_that_cannot_push_says_so_instead_of_offering_it.py). What those
nodes cannot prove is the sentence AC-11 finishes with: that *nothing else about
the companion changes*. That is a property of the real pipeline — real
getUserMedia capture, real transport, real STT, real reply — so it only closes
on the e2e lane.

This leg drives the shipped app with `window.PushManager` deleted before any app
script runs (the exact absence an iOS < 16.4 Safari presents), then speaks one
real utterance through the app's capture graph and asserts the full foreground
cycle completes: the user's words reach the wire and the assistant answers. A
no-push platform that broke voice messaging would red on the missing reply
exactly as a push-capable one would; only the push control is meant to
disappear.

Real e2e: a real-browser page against `real_voice_server`, real getUserMedia
capture, real WebRTC transport and real STT. The microphone mechanism is the
canonical in-page injection shared via `voice_helpers`.
"""

from __future__ import annotations

from functools import partial
from typing import cast

import pytest
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.voice_helpers import (
    TURN_CEILING_MS,
    audio_turn_ids,
    open_empty_conversation,
    received,
    say_one_utterance,
    voice_transcripts,
)
from tests.utils.gate_marker import GateMarker, print_gate_assertion

pytestmark = pytest.mark.e2e

_NO_PUSH = """
(() => {
  delete window.PushManager;
})();
"""

_DENIED_NOTIFICATIONS = """
(() => {
  Object.defineProperty(Notification, "permission", {
    configurable: true,
    get: () => "denied",
  });
})();
"""

_WATCH_PAGE_ERRORS = """
(() => {
  window.__ac11PageErrors = [];
  window.addEventListener("unhandledrejection", (event) => {
    window.__ac11PageErrors.push(String(event.reason));
  });
  window.addEventListener("error", (event) => {
    window.__ac11PageErrors.push(String(event.message));
  });
})();
"""

_OPEN_CHECK_INS_TIMEOUT_MS = 15_000


def _open_check_ins_and_read_push_control(page: Page) -> dict[str, object]:
    """Open the real check-ins panel against the live server and read its push control."""
    page.locator("#more").click()
    page.locator("button.opt[data-id='memory']").click()
    page.locator("#memory-tab-outreach").click()
    page.wait_for_selector(
        "[data-memory-panel='outreach']:not([hidden])",
        timeout=_OPEN_CHECK_INS_TIMEOUT_MS,
    )
    page.wait_for_selector(
        "#model-nodes:not([aria-busy])",
        state="attached",
        timeout=_OPEN_CHECK_INS_TIMEOUT_MS,
    )
    control = cast(
        "dict[str, object]",
        page.evaluate(
            """() => {
                const t = (key) => window.I18n.t(key);
                const button = document.getElementById("push-subscribe");
                const caption = document.getElementById("push-consequence");
                return {
                    label: (button?.textContent || "").trim(),
                    key: button?.dataset.i18n || "",
                    disabled: button?.disabled === true,
                    hidden: button ? button.offsetParent === null : true,
                    caption: (caption?.textContent || "").trim(),
                    captionKey: caption?.dataset.i18n || "",
                    inviting: (button?.textContent || "").trim() === t("enablePush"),
                    enablePushLabel: t("enablePush"),
                    pageErrors: [...(window.__ac11PageErrors || [])],
                };
            }"""
        ),
    )
    page.locator("#model-close").click()
    page.wait_for_selector(
        "#model-workspace[hidden]",
        state="attached",
        timeout=_OPEN_CHECK_INS_TIMEOUT_MS,
    )
    return control


def test_voice_messaging_stays_fully_functional_in_the_foreground_without_push(
    speaking_page: Page, real_voice_server: str
) -> None:
    """A no-push platform still completes a full foreground turn.

    Observation window, stated before the run: from page load to the assistant
    transcript landing on the wire, bounded by `TURN_CEILING_MS`. The reply is
    the product observable for "voice messaging works"; if PushManager deletion
    had broken the app (exception at boot, a stalled connect, a dropped capture)
    the reply would never arrive inside this window and the test would red.
    `say_one_utterance` also asserts the injected microphone traversed the real
    worklet (the mechanism's liveness precondition, per the audio-input rules).
    """
    speaking_page.add_init_script(_NO_PUSH)
    open_empty_conversation(speaking_page, real_voice_server)

    assert voice_transcripts(speaking_page, "user") == [], (
        "the fresh conversation already carried a user transcript"
    )
    previous_turn_ids = audio_turn_ids(speaking_page)
    gate_witness: dict[str, object] = {
        "page_url": speaking_page.url,
        "previous_turn_ids": sorted(previous_turn_ids),
    }

    say_one_utterance(speaking_page)

    # Wait until a NEW turn id appears, then until the assistant's reply lands.
    _wait_for_new_turn(speaking_page, previous_turn_ids)

    user_transcripts = voice_transcripts(speaking_page, "user")
    assistant_transcripts = voice_transcripts(speaking_page, "assistant")
    gate_measured: dict[str, object] = {
        "user_transcripts": len(user_transcripts),
        "assistant_transcripts": len(assistant_transcripts),
    }
    _print_gate_assertion(
        {"user_transcript_present": len(user_transcripts) >= 1},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert len(user_transcripts) >= 1, (
        "the utterance reached no user transcript without push: "
        f"{received(speaking_page)!r}"
    )
    _print_gate_assertion(
        {"assistant_reply_present": len(assistant_transcripts) >= 1},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert len(assistant_transcripts) >= 1, (
        "the app produced no assistant reply in the foreground without push: "
        f"{received(speaking_page)!r}"
    )


# One marker per binding assert, printed ahead of it: no `finally` to print from.
_print_gate_assertion = partial(
    print_gate_assertion,
    "AC-11",
    "voice-messaging-completes-a-foreground-turn-without-push",
    start="page load with PushManager deleted",
    end="assistant transcript lands on the wire, within TURN_CEILING_MS",
)


def _wait_for_new_turn(
    page: Page, previous: set[str], *, emit_gate: bool = True
) -> None:
    """Wait for a turn-id the page has not sent yet, then for its reply."""
    gate_witness: dict[str, object] = {
        "page_url": page.url,
        "previous_turn_ids": sorted(previous),
    }
    gate_measured: dict[str, object] = {"wait_timeout_ms": TURN_CEILING_MS}
    try:
        page.wait_for_function(
            """(previous) => (window.__voiceSent || []).some(
              (message) => message
                && message.type === "audio_turn"
                && message.turn_id
                && !previous.includes(message.turn_id)
            )""",
            arg=sorted(previous),
            timeout=TURN_CEILING_MS,
        )
    except PlaywrightTimeoutError:
        if emit_gate:
            _print_gate_assertion(
                {"utterance_reached_the_wire": False},
                measured=gate_measured,
                witness=gate_witness,
            )
        raise AssertionError(
            "the pressed utterance was never put on the wire without push; "
            f"sent={ received(page)!r}"
        ) from None
    if emit_gate:
        _print_gate_assertion(
            {"utterance_reached_the_wire": True},
            measured=gate_measured,
            witness=gate_witness,
        )
    # The reply is the pipe's far end; wait for the assistant transcript.
    try:
        page.wait_for_function(
            """() => (window.__voiceReceived || []).some(
              (message) => message.type === 'transcript'
                && message.role === 'assistant'
            )""",
            timeout=TURN_CEILING_MS,
        )
    except PlaywrightTimeoutError:
        if emit_gate:
            _print_gate_assertion(
                {"assistant_reply_reached_the_wire": False},
                measured=gate_measured,
                witness=gate_witness,
            )
        raise AssertionError(
            "no assistant transcript arrived in the foreground without push; "
            f"received={ received(page)!r}"
        ) from None
    if emit_gate:
        _print_gate_assertion(
            {"assistant_reply_reached_the_wire": True},
            measured=gate_measured,
            witness=gate_witness,
        )


def test_denied_notifications_label_push_unavailable_and_keep_foreground_voice_working(
    speaking_page: Page, real_voice_server: str
) -> None:
    """Denied notification permission: push UI is unavailable and foreground voice works.

    Observation window (G-17): from page load with `Notification.permission === "denied"`
    through opening the check-ins panel (real `/api/proactivity*` and `renderPushState()`)
    and completing one real foreground voice turn (user transcript + assistant reply on
    the wire, bounded by `TURN_CEILING_MS`).

    Positive witness (G-8): the check-ins panel renders `#push-subscribe` and
    `#push-consequence` with non-empty text (proving `renderPushState` ran), and the
    real foreground turn produces >= 1 user transcript and >= 1 assistant transcript.

    Reddening value: `inviting == True` or (`not disabled and not hidden`) or empty
    caption or `len(pageErrors) > 0` or missing user/assistant transcript.
    """
    speaking_page.add_init_script(_DENIED_NOTIFICATIONS)
    speaking_page.add_init_script(_WATCH_PAGE_ERRORS)
    open_empty_conversation(speaking_page, real_voice_server)

    control = _open_check_ins_and_read_push_control(speaking_page)
    page_errors = cast("list[str]", control["pageErrors"])
    inviting = bool(control["inviting"])
    disabled_or_hidden = bool(control["disabled"]) or bool(control["hidden"])
    caption = str(control["caption"])
    key = str(control["key"])

    gate = GateMarker(
        "AC-11",
        "denied-notifications-unavailable-ui-and-foreground-voice",
        start="page load with Notification.permission === 'denied'",
        end="check-ins push UI verified and foreground assistant reply lands within TURN_CEILING_MS",
        page_url=speaking_page.url,
        push_key=key,
        push_label=control["label"],
        push_caption=caption,
    )
    gate.measured.update(control=control)
    gate.record(
        {
            "push_control_not_inviting": not inviting,
            "push_control_hidden_or_disabled": disabled_or_hidden,
            "push_consequence_caption_present": bool(caption),
            "push_key_reports_blocked": key == "pushBlocked",
            "no_page_errors_on_denied_permission": page_errors == [],
        }
    )
    assert not inviting, (
        "notifications are denied, yet the push control still invites a press: "
        f"{control!r}"
    )
    assert disabled_or_hidden, (
        f"the push control is still pressable while notifications are denied: {control!r}"
    )
    assert caption, f"nothing explains why push is unavailable: {control!r}"
    assert key == "pushBlocked", (
        f"expected pushBlocked state for denied permission, got {key!r}: {control!r}"
    )
    assert page_errors == [], f"page threw under denied notifications: {page_errors!r}"

    assert voice_transcripts(speaking_page, "user") == [], (
        "the fresh conversation already carried a user transcript"
    )
    previous_turn_ids = audio_turn_ids(speaking_page)

    say_one_utterance(speaking_page)
    try:
        _wait_for_new_turn(speaking_page, previous_turn_ids, emit_gate=False)
    except AssertionError:
        gate.record(
            {
                "user_transcript_present": len(voice_transcripts(speaking_page, "user"))
                >= 1,
                "assistant_reply_present": len(
                    voice_transcripts(speaking_page, "assistant")
                )
                >= 1,
            }
        )
        raise

    user_transcripts = voice_transcripts(speaking_page, "user")
    assistant_transcripts = voice_transcripts(speaking_page, "assistant")
    post_turn_errors = cast(
        "list[str]",
        speaking_page.evaluate("() => [...(window.__ac11PageErrors || [])]"),
    )
    gate.measured.update(
        user_transcripts=len(user_transcripts),
        assistant_transcripts=len(assistant_transcripts),
        post_turn_errors=post_turn_errors,
    )
    gate.record(
        {
            "user_transcript_present": len(user_transcripts) >= 1,
            "assistant_reply_present": len(assistant_transcripts) >= 1,
            "no_page_errors_after_turn": post_turn_errors == [],
        }
    )
    assert len(user_transcripts) >= 1, (
        "the utterance reached no user transcript with denied notifications: "
        f"{received(speaking_page)!r}"
    )
    assert len(assistant_transcripts) >= 1, (
        "the app produced no assistant reply with denied notifications: "
        f"{received(speaking_page)!r}"
    )
    assert post_turn_errors == [], (
        f"page threw during foreground turn with denied notifications: {post_turn_errors!r}"
    )
    gate.emit()


def test_missing_push_manager_labels_push_unavailable_in_real_app(
    speaking_page: Page, real_voice_server: str
) -> None:
    """Missing PushManager: check-ins push UI is labelled unavailable and disabled.

    Observation window (G-17): from page load with `window.PushManager` deleted
    through opening the check-ins panel and reading `#push-subscribe` and
    `#push-consequence` after `loadWorkspace` / `renderPushState` settles.

    Positive witness (G-8): `#push-subscribe` and `#push-consequence` are rendered
    with non-empty text and `key == "pushUnavailable"` (not the default `enablePush`).

    Reddening value: `inviting == True`, or `not (disabled or hidden)`, or
    `key != "pushUnavailable"`, or empty caption, or any page error.
    """
    speaking_page.add_init_script(_NO_PUSH)
    speaking_page.add_init_script(_WATCH_PAGE_ERRORS)
    open_empty_conversation(speaking_page, real_voice_server)

    control = _open_check_ins_and_read_push_control(speaking_page)
    page_errors = cast("list[str]", control["pageErrors"])
    inviting = bool(control["inviting"])
    disabled_or_hidden = bool(control["disabled"]) or bool(control["hidden"])
    caption = str(control["caption"])
    key = str(control["key"])

    gate = GateMarker(
        "AC-11",
        "no-push-manager-labels-push-unavailable",
        start="page load with PushManager deleted",
        end="check-ins panel settles and push control state is read",
        page_url=speaking_page.url,
        push_key=key,
        push_label=control["label"],
        push_caption=caption,
    )
    gate.measured.update(control=control)
    gate.record(
        {
            "push_control_not_inviting": not inviting,
            "push_control_hidden_or_disabled": disabled_or_hidden,
            "push_consequence_caption_present": bool(caption),
            "push_key_reports_unavailable": key == "pushUnavailable",
            "no_page_errors_without_push_manager": page_errors == [],
        }
    )
    assert not inviting, (
        "PushManager is absent, yet the push control still invites a press: "
        f"{control!r}"
    )
    assert disabled_or_hidden, (
        f"the push control is still pressable without PushManager: {control!r}"
    )
    assert caption, f"nothing explains why push is unavailable: {control!r}"
    assert key == "pushUnavailable", (
        f"expected pushUnavailable state without PushManager, got {key!r}: {control!r}"
    )
    assert page_errors == [], f"page threw without PushManager: {page_errors!r}"
    gate.emit()
