"""The undo on screen must belong to the action the owner just took.

There is one toast slot and one undo button in it, so "which action does this
Undo belong to" is answered entirely by which entry holds the slot. Before this,
a message that was already on screen kept the slot while a freshly confirmed
destructive action queued behind it with its clock stopped -- so the owner
confirmed a removal, was shown someone else's Undo, pressed it, and undid the
other thing. The removal then committed five seconds later against a world that
had moved.

The rule is about the SHAPE of an entry, not its subject. An entry carrying
`onExpire` has not happened yet and its window is the authorization for it; an
entry carrying only `onUndo` describes something already applied, and a bare
notice carries nothing. Authorization goes ahead of courtesy, arrival order
decides within each kind, and only an authorization may hold the slot against
another of its kind.

Displacement is a SUSPENSION, not a settlement: the displaced entry runs neither
branch, keeps its unspent window and comes back when the slot frees. Withdrawing
it instead would destroy an undo the owner was already offered, or drop a message
that was never delivered -- a smaller version of the same wrong-owner harm.

Companion to `test_a_failed_action_does_not_spend_someone_elses_undo.py`, which
guards the other direction: nothing may COMMIT a pending entry either.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from playwright.sync_api import Page, expect

pytestmark = pytest.mark.dom

_TOAST = "ui/toast.js"

# Exactly the shape of `app.js:5184` -- the boundary was already POSTed, so undo
# compensates for it. No `onExpire`.
_COMPENSATING = """() => {
  window.__ran = window.__ran || [];
  window.Toast.show({
    message: "Privacy boundary added",
    undoLabel: "Undo",
    duration: 5000,
    onUndo: () => { window.__ran.push("undo-the-add"); },
  });
}"""

# Exactly the shape of `app.js:4538` -- the DELETE has not run, and letting the
# window close is what performs it.
_DEFERRED = """() => {
  window.__ran = window.__ran || [];
  window.Toast.show({
    message: "Change pending",
    undoLabel: "Undo",
    duration: 5000,
    onExpire: () => { window.__ran.push("commit-the-removal"); },
  });
}"""

# The shape of `ui/sessions.js:630` -- pure information, no decision attached.
_NOTICE = """() => {
  window.Toast.show({ message: "Conversation ended", duration: 4000 });
}"""

# A second authorization, distinguishable from the first: two identical messages
# cannot tell "deferred never displaces deferred" apart from plain arrival order.
_DEFERRED_SECOND = """() => {
  window.__ran = window.__ran || [];
  window.Toast.show({
    message: "Second change pending",
    undoLabel: "Undo",
    duration: 5000,
    onExpire: () => { window.__ran.push("commit-the-second-removal"); },
  });
}"""


def test_a_confirmed_removal_takes_the_screen_from_an_earlier_notice(
    load_ui: Callable[..., Page],
) -> None:
    page = load_ui(_TOAST)
    page.evaluate(_COMPENSATING)
    page.evaluate(_DEFERRED)

    # Observation window: both `show()` calls have returned and `drain()` is
    # synchronous, so the slot's occupant is already final. Neither entry's
    # 5000ms timer has run.
    expect(page.locator(".toast .msg")).to_have_text("Change pending")


def test_being_displaced_neither_commits_nor_reverses_the_displaced_action(
    load_ui: Callable[..., Page],
) -> None:
    """CANCEL runs no branch: the add is not undone, and nothing else fires."""
    page = load_ui(_TOAST)
    page.evaluate(_COMPENSATING)
    page.evaluate(_DEFERRED)

    assert page.evaluate("() => window.__ran") == [], (
        "losing the slot ran a callback: the owner's action was decided for them"
    )


def test_the_visible_undo_belongs_to_the_action_just_confirmed(
    load_ui: Callable[..., Page],
) -> None:
    """The bug this file exists for: pressing Undo must cancel the removal."""
    page = load_ui(_TOAST)
    page.evaluate(_COMPENSATING)
    page.evaluate(_DEFERRED)

    page.locator(".toast .undo").click()

    # The removal carries no `onUndo`, so cancelling it is precisely "nothing
    # runs" -- the DELETE never happens. What must NOT appear is the add's undo.
    assert page.evaluate("() => window.__ran") == [], (
        "the undo on screen belonged to a different action than the one the "
        "owner had just confirmed"
    )


def test_the_earlier_notice_is_still_delivered_afterwards(
    load_ui: Callable[..., Page],
) -> None:
    """Displaced is not dropped for a queued entry; only the holder is withdrawn."""
    page = load_ui(_TOAST)
    page.evaluate(_DEFERRED)
    page.evaluate(_COMPENSATING)

    # Reverse arrival order: the deferred entry got there first, so it keeps the
    # slot and the compensating one waits rather than displacing it.
    expect(page.locator(".toast .msg")).to_have_text("Change pending")
    page.locator(".toast .undo").click()
    expect(page.locator(".toast .msg")).to_have_text("Privacy boundary added")


def test_a_pending_removal_is_never_displaced_by_another_one(
    load_ui: Callable[..., Page],
) -> None:
    """`604c919` intact: an entry with `onExpire` yields the slot to nothing."""
    page = load_ui(_TOAST)
    page.evaluate(_DEFERRED)
    page.evaluate(_DEFERRED_SECOND)

    assert page.evaluate("() => window.__ran") == [], (
        "a second deferred entry settled the first one, committing or "
        "discarding a decision its owner never made"
    )
    # Distinguishable messages: this asserts WHICH authorization holds the slot,
    # not merely that one of them does.
    expect(page.locator(".toast .msg")).to_have_text("Change pending")

    # And the one that waited is not lost -- it takes the slot with its own
    # window once the first is settled.
    page.locator(".toast .undo").click()
    expect(page.locator(".toast .msg")).to_have_text("Second change pending")


def test_a_bare_notice_does_not_take_an_undo_off_the_screen(
    load_ui: Callable[..., Page],
) -> None:
    """Only an authorization displaces a courtesy -- information does not."""
    page = load_ui(_TOAST)
    page.evaluate(_COMPENSATING)
    page.evaluate(_NOTICE)

    expect(page.locator(".toast .msg")).to_have_text("Privacy boundary added")
    expect(page.locator(".toast .undo")).to_be_visible()


def test_a_retired_entry_leaves_no_undo_behind_it(
    load_ui: Callable[..., Page],
) -> None:
    """`.toast` only fades, so a button left in it stays keyboard-reachable."""
    page = load_ui(_TOAST)
    page.evaluate(_COMPENSATING)
    page.evaluate("() => window.Toast.dismiss()")

    expect(page.locator(".toast .undo")).to_be_hidden()
    assert page.evaluate(
        """() => {
          const undo = document.querySelector('.toast .undo');
          return undo === null || undo.offsetParent === null;
        }"""
    ), "a settled entry left a tabbable undo button wired to the next occupant"


def test_a_confirmed_removal_outranks_a_notice_already_waiting_in_line(
    load_ui: Callable[..., Page],
) -> None:
    """Freeing the slot is pointless if the entry it was freed for is not next.

    Every earlier test displaces against an EMPTY queue, where "take the slot"
    and "go to the back of the line" are indistinguishable.
    """
    page = load_ui(_TOAST)
    page.evaluate(_COMPENSATING)
    page.evaluate(_NOTICE)
    page.evaluate(_DEFERRED)

    # Observation window: read ONCE, with no retry. `drain()` is synchronous, so
    # the occupant is already final -- and a retrying `expect` would be unsound
    # here: its 5s window outlasts the notice's 4000ms duration, so the wrong
    # occupant would expire and hand the slot over inside the retry, turning a
    # real failure green.
    assert (
        page.evaluate("() => document.querySelector('.toast .msg').textContent")
        == "Change pending"
    ), "the freed slot went to whatever was already queued, not to the newcomer"


def test_a_displaced_notice_is_still_delivered(
    load_ui: Callable[..., Page],
) -> None:
    """A message that never reached the screen has not been delivered."""
    page = load_ui(_TOAST)
    page.evaluate(_NOTICE)
    page.evaluate(_DEFERRED)

    expect(page.locator(".toast .msg")).to_have_text("Change pending")

    # Settling the authorization by its own undo -- it carries no `onUndo`, so
    # this runs nothing and simply ends its turn.
    page.locator(".toast .undo").click()

    expect(page.locator(".toast .msg")).to_have_text("Conversation ended")


def test_a_displaced_undo_is_still_offered_afterwards(
    load_ui: Callable[..., Page],
) -> None:
    """Losing the slot must not quietly spend the owner's chance to reverse."""
    page = load_ui(_TOAST)
    page.evaluate(_COMPENSATING)
    page.evaluate(_DEFERRED)

    page.locator(".toast .undo").click()

    expect(page.locator(".toast .msg")).to_have_text("Privacy boundary added")
    expect(page.locator(".toast .undo")).to_be_visible()

    page.locator(".toast .undo").click()
    assert page.evaluate("() => window.__ran") == ["undo-the-add"], (
        "the undo offered before the displacement was destroyed by it"
    )
