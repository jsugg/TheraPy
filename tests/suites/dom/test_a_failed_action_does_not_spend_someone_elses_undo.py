"""A message arriving must never commit an undoable action the owner still holds.

A destructive action here is deferred: the toast shows an undo, and the DELETE
runs when the window closes. So "the window elapsed" is the whole authorization,
and anything else that settles the entry is a decision nobody made. Before this
was serialized, `show()` force-committed whatever was pending -- so a background
request losing, a session pin failing, any unrelated message at all, executed the
delete and took the undo off screen with it.

The intruders below are ordinary `Toast.show()` calls, not the module's internal
failure path, because that is what the real producers are: `app.js:374`,
`app.js:4099`, `app.js:4129`, `ui/sessions.js:493`, `ui/sessions.js:528`.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from playwright.sync_api import Page, expect

pytestmark = pytest.mark.dom

_TOAST = "ui/toast.js"

_ARM_PENDING_DELETE = """() => {
  window.__ran = [];
  window.Toast.show({
    message: "Boundary removed",
    undoLabel: "Undo",
    duration: 5000,
    onExpire: () => { window.__ran.push("delete"); },
    onUndo: () => { window.__ran.push("undo"); },
  });
}"""

# Exactly the shape of ui/sessions.js:528 when a pin request loses.
_UNSOLICITED_NOTICE = """() => {
  window.Toast.show({ message: "That did not work.", duration: 3000 });
}"""


def test_an_unrelated_notice_does_not_commit_a_pending_undoable_action(
    load_ui: Callable[..., Page],
) -> None:
    page = load_ui(_TOAST)
    page.evaluate(_ARM_PENDING_DELETE)
    page.evaluate(_UNSOLICITED_NOTICE)

    # Observation window: both calls have returned, so the intruder has already
    # done whatever it is going to do synchronously. The pending toast's own
    # 5000ms timer has not run, so a committed delete here can only have come
    # from the intruder.
    assert page.evaluate("() => window.__ran") == [], (
        "an unrelated notice committed a pending undoable action: the owner's "
        "delete ran without them choosing it"
    )


def test_the_pending_undo_stays_on_screen_and_still_works(
    load_ui: Callable[..., Page],
) -> None:
    """Surviving is not enough -- the undo has to remain reachable."""
    page = load_ui(_TOAST)
    page.evaluate(_ARM_PENDING_DELETE)
    page.evaluate(_UNSOLICITED_NOTICE)

    expect(page.locator(".toast .msg")).to_have_text("Boundary removed")
    page.locator(".toast .undo").click()

    assert page.evaluate("() => window.__ran") == ["undo"], (
        "the pending action did not respond to the owner's own undo"
    )


def test_the_queued_notice_is_delivered_once_the_pending_entry_resolves(
    load_ui: Callable[..., Page],
) -> None:
    """Waiting its turn must not mean being dropped."""
    page = load_ui(_TOAST)
    page.evaluate(_ARM_PENDING_DELETE)
    page.evaluate(_UNSOLICITED_NOTICE)

    page.locator(".toast .undo").click()

    expect(page.locator(".toast .msg")).to_have_text("That did not work.")
    expect(page.locator(".toast .undo")).to_be_hidden()


def test_a_callback_failure_is_reported_through_the_callers_handler(
    load_ui: Callable[..., Page],
) -> None:
    """`toast.js` reports failures to the caller rather than composing copy."""
    page = load_ui(_TOAST)
    page.evaluate(
        """() => {
          window.__errors = [];
          window.__release = null;
          window.Toast.show({
            message: "Confirming",
            duration: 10,
            onExpire: () => new Promise((_, reject) => { window.__release = reject; }),
            onError: (error) => { window.__errors.push(String(error.message)); },
          });
        }"""
    )
    page.wait_for_function("() => window.__release !== null")
    page.evaluate("() => window.__release(new Error('stale insight'))")
    page.wait_for_function("() => window.__errors.length > 0")

    assert page.evaluate("() => window.__errors") == ["stale insight"]


def test_a_burst_of_identical_notices_is_said_once(
    load_ui: Callable[..., Page],
) -> None:
    """A poll that keeps losing must not queue the same sentence behind itself."""
    page = load_ui(_TOAST)
    page.evaluate(
        """() => {
          for (let i = 0; i < 5; i += 1) {
            window.Toast.reportFailure(new Error(`attempt ${i}`));
          }
        }"""
    )

    expect(page.locator(".toast .msg")).to_contain_text("did not finish")
    page.evaluate("() => window.Toast.dismiss()")

    # A queue that had stacked the other four would show the same line again.
    expect(page.locator(".toast")).not_to_have_class("toast show")


def test_dismiss_does_not_run_the_destructive_branch(
    load_ui: Callable[..., Page],
) -> None:
    """Taking a message off screen is not the owner declining to undo."""
    page = load_ui(_TOAST)
    page.evaluate(_ARM_PENDING_DELETE)
    page.evaluate("() => window.Toast.dismiss()")

    assert page.evaluate("() => window.__ran") == [], (
        "a programmatic dismissal executed the destructive callback"
    )
