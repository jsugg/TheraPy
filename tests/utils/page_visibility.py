"""Background a page in a browser that has no window manager to do it with.

`page.bring_to_front()` is the obvious way and it does not work. Headless has no
window manager, so nothing is ever backgrounded by it: measured on both engines,
opening a second page in the same context and bringing it forward leaves the
first reporting `visible` throughout, with no `visibilitychange` at all. A test
that then waits for `document.visibilityState === "hidden"` waits until its
timeout, whichever browser it is running.

Chromium can be told directly, through CDP. Firefox has no CDP, so there the
`visibilityState` and `hidden` getters are overridden and a real
`visibilitychange` is dispatched to the listeners that read them.

What is stood in for, either way, is the window manager the browser does not
have -- the phone in the owner's pocket going to the home screen. The app's own
lifecycle listeners and the release path they drive are the subject, and they
run untouched, off a real event.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from playwright.sync_api import Error as PlaywrightError

from tests.utils.deadline import fail_after
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.type_contracts import CdpCommands

if TYPE_CHECKING:
    from playwright.sync_api import CDPSession, Page


def hide_page(page: Page) -> tuple[CDPSession | None, str]:
    """Make the page hidden, returning the session to restore it and how.

    The mechanism is returned rather than logged, because which one ran is
    something a failing test wants to say: a release that works under the DOM
    fallback and not under CDP is a different finding from one that fails under
    both, and a caller that cannot name the mechanism cannot tell them apart.
    """
    # Opening the session is inside the guard, not before it: on Firefox it is
    # `new_cdp_session` itself that raises ("CDP session is only available in
    # Chromium"), so a `try` that starts one line later never runs on the engine
    # the fallback exists for.
    session: CDPSession | None = None
    try:
        # CDP attachment has its own driver acknowledgement.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "attach visibility CDP session"):
            session = page.context.new_cdp_session(page)
        commands = cast("CdpCommands", session)
        # The command reply is separate from the renderer verification below.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "set CDP hidden visibility"):
            commands.send("Emulation.setPageVisibilityOverride", {"visibilityState": "hidden"})
        # Asked rather than assumed: the command is accepted by builds that do
        # not act on it, and a silent no-op here would background nothing while
        # reporting that it had.
        # Verify the renderer's snapshot with its own reply budget.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "verify hidden renderer visibility"):
            hidden = page.evaluate("() => document.hidden === true")
        if hidden:
            return session, "CDP Emulation.setPageVisibilityOverride"
        # Revert the attempted override before falling back to DOM dispatch.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "revert CDP visibility override"):
            commands.send("Emulation.setPageVisibilityOverride", {"visibilityState": "visible"})
        reason = "CDP command returned without making document.hidden true"
    except PlaywrightError as error:
        reason = str(error)
    if session is not None:
        # Detaching is another driver command even after the override is reverted.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "detach visibility CDP session"):
            session.detach()

    # The fallback waits on the renderer, not a CDP session.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "dispatch DOM hidden visibility"):
        page.evaluate(
        """(reason) => {
          window.__forcedVisibilityState = "hidden";
          Object.defineProperty(document, "visibilityState", {
            configurable: true,
            get: () => window.__forcedVisibilityState,
          });
          Object.defineProperty(document, "hidden", {
            configurable: true,
            get: () => window.__forcedVisibilityState === "hidden",
          });
          window.__visibilityFallbackReason = reason;
          document.dispatchEvent(new Event("visibilitychange"));
        }""",
        reason,
        )
    return None, f"document visibility getters plus real visibilitychange ({reason})"


def show_page(page: Page, session: CDPSession | None) -> None:
    """Bring the page back, by whichever route took it away."""
    if session is not None:
        try:
            # Give the override its own CDP acknowledgement budget.
            with fail_after(BROWSER_COMMAND_TIMEOUT_S, "restore CDP visibility"):
                cast("CdpCommands", session).send(
                    "Emulation.setPageVisibilityOverride",
                    {"visibilityState": "visible"},
                )
        finally:
            # The detach reply can take its own command allowance.
            with fail_after(BROWSER_COMMAND_TIMEOUT_S, "detach restored visibility session"):
                session.detach()
        return
    # The DOM fallback requires a single renderer acknowledgement.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "dispatch DOM visible state"):
        page.evaluate(
        """() => {
          window.__forcedVisibilityState = "visible";
          document.dispatchEvent(new Event("visibilitychange"));
        }"""
        )
