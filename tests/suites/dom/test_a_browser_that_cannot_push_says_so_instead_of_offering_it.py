"""AC-11: where push cannot work, the app says so instead of offering it.

The one control that asks for notification permission already exists — the
button on the check-ins panel — so this is about the state it is missing rather
than about a new switch. Today that button paints "Enable this browser for
encrypted push" on every browser alive, including the ones that can never
honour it: iOS and iPadOS before 16.4, a Safari tab outside an installed app,
and any site where the owner has already refused notifications. Pressing it
there does not fail politely. The handler throws outright when the Push API is
absent, and returns in silence when permission is denied, leaving the same
inviting label to be pressed again.

Both readings are the state AC-11 forbids: a push-dependent control that is
neither hidden nor labelled unavailable, and a broken action behind it. What
the owner is owed instead is the truth and its consequence — that check-ins
will wait until they open the app, and that nothing else about the companion
changes.

The two causes are kept apart on purpose. A browser that cannot receive push is
not something the owner can act on; permission they refused is. Collapsing them
into one "unavailable" sends half the readers to look for a setting that does
not exist, and leaves the other half never knowing they have one.
"""

from __future__ import annotations

from typing import Any, cast

import pytest

from tests.suites.dom.harness import AppHarness

# The check-ins panel is where the push control lives, so its render helpers are
# the ones that put this button on screen; a private copy here would drift from
# the panel the owner actually opens.
from tests.suites.dom.test_check_ins import open_check_ins, stub_check_ins

pytestmark = pytest.mark.dom


def _without_the_push_api(app: AppHarness) -> None:
    """Make the page look like a browser with no Push API, before it renders.

    Deleting the constructor is what the feature detection reads, so this is the
    same absence an iOS 16.3 Safari presents rather than a flag invented for the
    test.
    """
    app.page.evaluate("() => { delete window.PushManager; }")


def _with_notifications_refused(app: AppHarness) -> None:
    """Make the page report notifications as already denied for this origin.

    `Notification.permission` is a getter on the constructor, and redefining it
    is the only way to reach the denied state without a browser prompt no
    headless run can answer.
    """
    app.page.evaluate(
        """() => {
            Object.defineProperty(Notification, "permission", {
                configurable: true,
                get: () => "denied",
            });
        }"""
    )


def _watch_for_thrown_errors(app: AppHarness) -> None:
    """Record anything the page throws or rejects, so a click can be judged.

    An `async` click handler that throws produces an unhandled rejection rather
    than an uncaught exception, and only one of those two is an error event —
    so both are collected or the throw this test exists to catch goes unseen.
    """
    app.page.evaluate(
        """() => {
            window.__pushFailures = [];
            window.addEventListener("unhandledrejection", (event) => {
                window.__pushFailures.push(String(event.reason));
            });
            window.addEventListener("error", (event) => {
                window.__pushFailures.push(String(event.message));
            });
        }"""
    )


def _push_control(app: AppHarness) -> dict[str, Any]:
    """What the push control says and whether it still invites a press."""
    return cast(
        "dict[str, Any]",
        app.page.evaluate(
            """() => {
                const t = (key) => window.I18n.t(key);
                const button = document.getElementById("push-subscribe");
                const caption = document.getElementById("push-consequence");
                return {
                    label: (button.textContent || "").trim(),
                    key: button.dataset.i18n || "",
                    disabled: button.disabled === true,
                    hidden: button.offsetParent === null,
                    caption: (caption.textContent || "").trim(),
                    captionKey: caption.dataset.i18n || "",
                    inviting: (button.textContent || "").trim() === t("enablePush"),
                    failures: window.__pushFailures || [],
                };
            }"""
        ),
    )


def test_a_browser_without_the_push_api_is_not_offered_push(app: AppHarness) -> None:
    """A pin: no Push API means the control says unavailable, not "enable".

    This is the iOS-before-16.4 reading, and the one an owner meets without ever
    having chosen anything. Offering them a button that cannot work is the
    perpetual waiting state AC-11 names: they press it, nothing happens, and
    they are left believing check-ins are on their way.
    """
    stub_check_ins(app)
    _without_the_push_api(app)
    open_check_ins(app)

    control = _push_control(app)
    assert not control["inviting"], (
        "this browser has no Push API, yet the control still reads "
        f"{control['label']!r} — an offer it cannot keep"
    )
    # Hidden or labelled: AC-11 accepts either, so the assertion accepts either
    # and only refuses a live-looking button that does nothing.
    assert control["hidden"] or control["disabled"], (
        f"the push control is still pressable while unavailable: {control}"
    )
    assert control["caption"], "nothing tells the owner why push is unavailable"


def test_refused_notifications_are_named_rather_than_left_inviting(
    app: AppHarness,
) -> None:
    """A pin: permission the owner already refused is reported back to them.

    Distinct from the browser that cannot push at all, because this one has a
    remedy. The current handler returns in silence on a denied permission and
    leaves the label unchanged, so the only feedback for refusing is a button
    that keeps asking.
    """
    stub_check_ins(app)
    _with_notifications_refused(app)
    open_check_ins(app)

    control = _push_control(app)
    assert not control["inviting"], (
        "notifications are blocked for this site, yet the control still reads "
        f"{control['label']!r}"
    )
    assert control["hidden"] or control["disabled"], (
        f"the push control is still pressable while blocked: {control}"
    )
    assert control["caption"], "nothing tells the owner their refusal is why"


def test_the_two_reasons_push_is_off_do_not_read_the_same(app: AppHarness) -> None:
    """A pin: "this browser cannot" and "you refused" are different sentences.

    One is actionable and one is not. A single shared string sends the owner of
    an iPhone on iOS 16.3 hunting a permission screen that will not help, and
    tells the owner who blocked notifications nothing about the setting that
    would unblock them.
    """
    stub_check_ins(app)
    _without_the_push_api(app)
    open_check_ins(app)
    unsupported = _push_control(app)

    stub_check_ins(app)
    _with_notifications_refused(app)
    app.page.reload()
    stub_check_ins(app)
    _with_notifications_refused(app)
    open_check_ins(app)
    blocked = _push_control(app)

    assert unsupported["caption"] != blocked["caption"], (
        "a browser that cannot push and a permission that was refused explain "
        f"themselves with the same sentence: {unsupported['caption']!r}"
    )


def test_pressing_push_where_it_cannot_work_never_throws(app: AppHarness) -> None:
    """A pin: the handler itself is safe, not merely unreachable.

    Asserted through a dispatched click rather than a real press because the
    disabled attribute is the outer guard and this is about the inner one: a
    later refactor that re-enables the button, or any programmatic press, must
    not put an unhandled `Encrypted push is unavailable in this browser` on the
    owner's console and leave the panel mid-render.
    """
    stub_check_ins(app)
    _without_the_push_api(app)
    _watch_for_thrown_errors(app)
    open_check_ins(app)

    app.page.evaluate(
        """() => document.getElementById("push-subscribe")
            .dispatchEvent(new MouseEvent("click", { bubbles: true }))"""
    )
    # The handler is async; its rejection lands a task later, so read after the
    # page has had a turn rather than in the same tick as the dispatch.
    app.page.wait_for_timeout(250)

    control = _push_control(app)
    assert control["failures"] == [], (
        f"pressing an unavailable push control threw: {control['failures']}"
    )
    assert not control["inviting"], (
        f"after the press the control still offers push: {control['label']!r}"
    )
