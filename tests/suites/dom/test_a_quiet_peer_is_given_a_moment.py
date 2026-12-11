"""A connection that goes quiet for a second is not a connection that failed.

`disconnected` is the state a peer reaches whenever packets stop arriving for a
moment: a Wi-Fi roam, an ICE consent refresh, the phone changing cell, the
machine too busy for a beat. The spec says so in as many words — it may resolve
by itself without anything being done about it, which is why `failed` exists
separately.

This client did not wait to find out. The first retry lands 500 ms after the
peer goes quiet, so a blip that would have healed on its own is answered with a
whole new connection instead — and a new connection is not free. The server
takes it as the owner arriving again and tears down the pipeline that was
mid-answer, which lands in the logs as `llm.attempt outcome=incomplete` and, on
the owner's side, as a reply that simply stops being spoken.

So: a peer that has gone quiet is given a moment to come back, and a peer that
has actually failed is not made to wait for one.
"""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Error as PlaywrightError

from tests.suites.dom.harness import AppHarness

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]


def _live(app: AppHarness) -> int:
    """A conversation that is carrying, and how many peers it took to get there."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    return cast(int, app.page.evaluate("() => window.__rtc.peers.length"))


def _peers(app: AppHarness) -> int:
    return cast(int, app.page.evaluate("() => window.__rtc.peers.length"))


#: The page clock's whole budget for the grace this file probes, from `app.js`.
_GRACE_MS = 3000

#: How long the negative test may spend watching for a rebuild that must not
#: come. Every millisecond of it is spent out of `_GRACE_MS`, because the page
#: clock here is jumpable but NOT frozen — see `_a_replacement_is_built`. The
#: test advances 1000 ms itself, so 1200 here lands at ~2200 of 3000 and keeps
#: ~800 ms of margin. It is not a guess about how fast the machine is: a rebuild
#: that should not happen is one whose timer has ALREADY fired during the
#: advance, so all this window has to cover is the promise chain behind it, and
#: that is milliseconds. The margin is checked afterwards rather than assumed —
#: `_the_page_stayed_inside_the_grace`.
_NEGATIVE_WATCH_MS = 1200


def _a_replacement_is_built(app: AppHarness, after: int, budget: int = 2000) -> bool:
    """Whether the client builds another connection, waited for in real time.

    Moving the page's clock is what fires the retry — but the work the retry
    starts is a real chain of promises (the microphone, the offer) that the
    browser runs on its own time. Reading the peer count the instant after the
    timer fires reports "nothing happened" for a rebuild that is simply half a
    millisecond away, which is a pass every one of these tests would rather not
    have.

    **The budget is real time, and real time is also page time here.**
    `page.clock.install()` makes the clock jumpable, not frozen: it keeps
    advancing with the wall clock, so seconds spent blocking in here are seconds
    the page believes have passed since the peer went quiet. For the two tests
    that WANT a rebuild that costs nothing — they have already advanced past the
    grace on purpose. For the one that wants no rebuild it is the whole problem,
    because `app.js:2998` re-arms the rebuild at `QUIET_PEER_GRACE_MS - quietFor`
    and a long enough wait simply walks into it. That test passes a shorter
    budget and checks the page's own clock afterwards.

    Freezing the clock instead was considered and does not work: Playwright's
    clock stubs `requestAnimationFrame` and `setInterval` along with everything
    else, and those are what `wait_for_function` polls on. A paused clock makes
    this function return False without ever having looked, which is a false pass
    on exactly the assertion it exists to make. (Pausing lane-wide was tried and
    reverted for separate reasons — `dom/conftest.py:369`.)
    """
    try:
        app.page.wait_for_function(
            "(count) => window.__rtc.peers.length > count", arg=after, timeout=budget
        )
    except PlaywrightError:
        return False
    return True




def _mark_page_time(app: AppHarness) -> None:
    """Stamp the page's own clock, so elapsed page time can be read back later."""
    app.page.evaluate("() => { window.__t0 = Date.now(); }")


def _page_ms_since_mark(app: AppHarness) -> int:
    """How much time the PAGE thinks has passed since the mark."""
    return cast("int", app.page.evaluate("() => Date.now() - (window.__t0 || 0)"))


def _the_page_stayed_inside_the_grace(app: AppHarness) -> None:
    """Require that the test asked its question inside the window it meant to.

    The test intends to advance one second and look, and whether the page agrees
    is a separate question. A fake clock that keeps ticking with real time also
    counts the seconds the helpers spend blocking, and the grace being probed is
    three seconds long. If the page has travelled past it, then a rebuild is the
    app keeping its promise rather than breaking it, and the assertion below is
    not measuring what it says it measures.

    **So the run is VOID rather than red**, and this fails saying so instead of
    letting a correct app be reported as a defective one. That is not the same
    as tolerating a failure: a red here still stops the suite. It changes what
    the red is about — the test's timeline, which is fixable, rather than the
    client's behaviour, which on this evidence was never wrong. It is the same
    rule the gate logs already use, where an unreconciled count is void and not
    a verdict.

    Reported measured-first, because the number is the finding: this exact check
    is what turned a 2026-08-03 ruling that the client violated an AC back into
    a test defect, on a page clock reading 3040 ms against a 3000 ms grace.
    """
    elapsed = _page_ms_since_mark(app)
    assert elapsed < _GRACE_MS, (
        f"VOID, not a defect: the page's own clock reached {elapsed} ms since the "
        f"peer went quiet, past the {_GRACE_MS} ms grace, so a rebuild is correct "
        "and this test never observed the window it claims to. The test's "
        "timeline moved, not the app's behaviour — shorten what it waits for."
    )

def _who_built_the_replacements(app: AppHarness, before: int) -> str:
    """Name the code path that built each peer beyond the expected count.

    A peer count says a replacement exists; it cannot say which of the three
    `Reconnect.schedule` call sites asked for it, and only one of them is
    wrapped in the quiet-peer grace. The fake records its author at
    construction, so the failure can point at a line instead of a suspicion.
    """
    stacks = cast(
        "list[str]",
        app.page.evaluate(
            "(from_) => window.__rtc.peers.slice(from_).map((p) => p.builtBy || '(no stack)')",
            before,
        ),
    )
    if not stacks:
        return "no extra peer recorded a stack"
    return "\n".join(
        f"--- replacement #{i + 1} was built by ---\n{stack}"
        for i, stack in enumerate(stacks)
    )

def test_a_peer_that_goes_quiet_and_comes_back_is_not_torn_down(
    app: AppHarness,
) -> None:
    """The point: a blip that heals itself costs me nothing.

    A second of silence on the wire is the most ordinary thing that happens to
    a phone. Answering it with a fresh connection turns it into an interrupted
    answer, and the owner hears their companion stop mid-sentence for a reason
    that had already gone away by itself.
    """
    before = _live(app)

    _mark_page_time(app)
    app.drive("disconnected")
    app.fast_forward(1)  # longer than the old first retry, shorter than a blip

    rebuilt = _a_replacement_is_built(app, before, budget=_NEGATIVE_WATCH_MS)
    peers_while_quiet = _peers(app)
    # Read before the guard, so the guard is judged on the clock as it stood when
    # the question was asked rather than after `drive` has done more work.
    _the_page_stayed_inside_the_grace(app)
    app.drive("connected")

    assert not rebuilt, (
        "the connection went quiet for a second and the app threw it away and "
        "started another one"
        f"\n{_who_built_the_replacements(app, before)}"
    )
    assert peers_while_quiet == before, (
        "the connection came back by itself and the app had already replaced it"
        f"\n{_who_built_the_replacements(app, before)}"
    )


def test_a_peer_that_goes_quiet_and_stays_quiet_is_rebuilt(app: AppHarness) -> None:
    """The inverse: waiting is not the same as waiting for ever.

    A moment's grace that never ends is the outage the recovery exists to
    prevent — the owner sitting in front of a connection that is not coming
    back, with nothing being done about it.
    """
    before = _live(app)

    app.drive("disconnected")
    for _ in range(8):  # past the grace, and past the first retry after it
        app.fast_forward(1)

    assert _a_replacement_is_built(app, before), (
        "the connection went quiet and stayed quiet and nothing was ever done about it"
    )


def test_a_peer_that_has_failed_is_rebuilt_without_being_given_a_moment(
    app: AppHarness,
) -> None:
    """The inverse that matters most: a failure is not a blip.

    `failed` is the peer saying it is not coming back. Making the owner sit
    through a grace period for it would slow down every real outage to buy
    nothing, and it is the state the grace period must not be extended to.
    """
    before = _live(app)

    app.drive("failed")
    app.fast_forward(1)

    assert _a_replacement_is_built(app, before), (
        "the connection failed outright and the app sat waiting for it to heal"
    )
