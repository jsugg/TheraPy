"""The lane's own recovery from a dead renderer, tested rather than assumed.

The container this lane used to run in killed renderers on its own — measured at
7-15% of page loads, convicted by an A/B against the macOS host. The lane moved
to the host on 2026-08-07 and has measured 0 crashed loads in 672 since, so a
crash there is no longer absorbed: one is a failure. `AppHarness.reopen` is the
single exception, and only when the caller says it did the killing, because a
renderer that has died does not come back on the same page object and recovering
means building a replacement page inside the same context.

That recovery had never been exercised on purpose. It ran only when the
container happened to kill a renderer under a test that happened to reopen,
which was both rare and invisible — the retry warned and the test passed, so a
recovery that silently stopped working would surface as an unrelated red weeks
later, in whichever file reopened most. It did: `test_offline_recovery.py`
escaped every attempt for `fake_clock` tests, and read as a product defect.
On a lane that no longer crashes by itself, these two tests are the *only*
thing keeping that path alive at all.

So these kill the renderer deliberately and require the client to come back.
They are a pair on purpose. The two tests differ by one marker and nothing else,
which is what makes them an A/B rather than two examples: `fake_clock` is the
only thing that puts a context-scoped `Clock.install` on the recovery path, and
a failure in one but not the other names that branch without any further work.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import (
    AppHarness,
    crash_the_renderer,
    renderer_is_dead,
)

pytestmark = pytest.mark.dom

# Written before the crash and read after it. Storage is what forbids the easy
# recovery — rebuilding the *context* would fix every crash and hand a reopen
# test an empty app, silently passing tests whose whole subject is that the
# conversation survived. A witness here is what tells the two apart.
WITNESS = "crash-recovery-witness"

READ_WITNESS = f"() => localStorage.getItem({WITNESS!r})"
WRITE_WITNESS = f"() => localStorage.setItem({WITNESS!r}, 'written before the crash')"


def _kill_it(app: AppHarness) -> None:
    """Leave something behind worth recovering, then take the renderer down.

    `crash_the_renderer` proves the death itself, so a trigger that silently did
    nothing fails there rather than letting everything below assert recovery
    from a crash that never happened.
    """
    app.page.evaluate(WRITE_WITNESS)
    crash_the_renderer(app.page)


def _assert_the_client_came_back(app: AppHarness) -> None:
    """The app is live again, on a page that kept everything it had."""
    assert not renderer_is_dead(app.page), "reopen returned a dead page"
    assert app.page.evaluate("() => typeof startConversation") == "function", (
        "the client did not finish loading after the crash"
    )
    assert app.page.evaluate(READ_WITNESS) == "written before the crash", (
        "the reopened page lost the storage the context was holding, so the "
        "recovery rebuilt more than the page and a reopen test would now be "
        "asserting against an empty app"
    )


def test_a_crashed_renderer_is_reopened_into_a_working_client(app: AppHarness) -> None:
    """A reopen after a crash comes back, with everything the context held."""
    _kill_it(app)

    app.reopen(after_a_deliberate_crash=True)

    _assert_the_client_came_back(app)


@pytest.mark.fake_clock
def test_a_crashed_renderer_is_reopened_even_under_a_frozen_clock(
    app: AppHarness,
) -> None:
    """The same recovery, for a test that drives page time.

    `page.clock` is the *context's* clock, not the page's, so installing it on
    the replacement page reaches every page the context still holds. That is the
    only difference between this test and its unmarked twin above, and it is
    enough to decide the recovery on its own.

    The advance at the end is the part worth keeping honest: a clock that was
    never installed raises nothing and simply does not move, so asserting that
    `install` did not throw would pass on a page whose timers are real. Moving
    the clock and watching a timer fire is what says it is actually there.
    """
    _kill_it(app)

    app.reopen(after_a_deliberate_crash=True)

    _assert_the_client_came_back(app)
    app.page.evaluate("() => { window.__ticked = false;"
                      " setTimeout(() => { window.__ticked = true; }, 60_000); }")
    app.fast_forward(120)
    assert app.page.evaluate("() => window.__ticked") is True, (
        "the replacement page's clock did not move, so `fake_clock` is not "
        "installed on it and any test advancing time here would wait in real time"
    )
