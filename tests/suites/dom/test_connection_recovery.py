"""The client announces a lost peer and never takes it back.

`surfaceConnectionLoss` raises the offline banner and disables the microphone
(`app.js:930` → `Companion.setNetworkUnavailable(true)`). Exactly one place
lowers them again — `app.js:1027`, the success path of `connect()` — so the
banner clears only when a *new* connection is built. The recovery branch of
`onconnectionstatechange` (`app.js:965`) clears `connectionLossTimer` and
`connectionLossReported`, which is the loss bookkeeping, but not the loss
*display*: the peer is carrying audio again while the page still says it is
offline and the halo is still disabled. Recovering from a dropped call is the
common case, not the rare one, which is why this is the finding it is.

Four tests, and the first two of each pair fail before the fix. The other two
are the inverse: a banner that clears whenever anything moves would pass the
first pair and be a worse bug than the one being fixed, because it would hide a
real outage.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _why_the_retry_never_carried(
    app: AppHarness, before: int, console: list[str]
) -> str:
    """Say which half of the wait stayed false, and what the client said about it.

    Read only after the wait has already given up, so every value here is the
    settled end state rather than a sample of a race still running.
    """
    state = app.page.evaluate(
        """() => ({
            peers: window.__rtc.peers.length,
            attempt: connectionAttempt && {
                id: connectionAttempt.id,
                target: connectionAttempt.target,
                stage: connectionAttempt.stage,
                aborted: connectionAttempt.controller.signal.aborted,
            },
            transport: window.Transport.state,
            recovering: window.Reconnect.recovering,
            abandoned: window.Reconnect.abandoned,
            // The `microphone` stage is two awaits, and they fail differently:
            // a page the browser calls hidden never reaches the device at all,
            // while a device that never answers has already been asked.
            visibility: document.visibilityState,
            micAsks: window.__micAsks,
        })""",
    )
    # The console tail, not the whole log: a failing attempt re-schedules
    # itself, so these eight seconds can hold a dozen identical stanzas and the
    # ones that name the stage are the last of them.
    return (
        "the owner asked again and the connection never carried: peers "
        f"{before} -> {state['peers']}, connectionAttempt {state['attempt']}, "
        f"transport {state['transport']}, recovering {state['recovering']}, "
        f"abandoned {state['abandoned']}, visibility {state['visibility']}, "
        f"micAsks {state['micAsks']}, console {console[-12:]}"
    )


def _owner_retries_and_it_carries(app: AppHarness) -> None:
    """The way back from a settled failure: the owner asks, and it carries.

    An abandoned peer is closed and its late states are nobody's news, so
    recovery is a fresh connection — and only one that actually carries (peer
    connected AND channel open) clears the outage. Driving the dead peer to
    "connected" is exactly the half-open lie the transport no longer believes.

    The wait is a conjunction over two independent facts — whether the click
    built a peer at all, and whether the attempt it started ever settled — and a
    bare Playwright timeout names neither. This one went red once in seven full
    lane runs (2026-08-09) and left behind nothing but "the predicate stayed
    false", which is not something an RCA can start from. The client already
    writes the answer down as it happens (`[connection attempt N failed at
    STAGE]`, `[ICE relay configuration attempt N failed]`); the console listener
    is what keeps it instead of discarding it.
    """
    console: list[str] = []
    app.page.on("console", lambda message: console.append(
        f"{message.type}: {message.text}",
    ))
    before = app.page.evaluate("() => window.__rtc.peers.length")
    # The handler, not the pointer: in this viewport the dock overlays the
    # connect button, and what these tests pin is the recovery contract, not
    # the layout's hit-targets.
    app.page.evaluate("() => document.getElementById('connect').click()")
    try:
        app.page.wait_for_function(
            "(n) => window.__rtc.peers.length > n && connectionAttempt === null",
            arg=before,
            timeout=8000,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            _why_the_retry_never_carried(app, before, console),
        ) from None
    app.drive("connected")
    app.open_channel()


@pytest.mark.fake_clock
def test_the_offline_banner_clears_when_the_connection_carries_again(
    app: AppHarness,
) -> None:
    """A pin: a connection that carries again clears the banner it earned."""
    app.start_conversation()
    app.drive("failed")
    app.exhaust_recovery()  # the drop is announced once retrying it has run out
    assert app.banner_visible, "a peer that stayed failed should raise the banner"
    app.screenshot("recovery-outage-announced")

    _owner_retries_and_it_carries(app)

    assert not app.banner_visible, (
        "the connection is carrying again; the page is still telling the owner "
        "they are offline"
    )
    app.screenshot("recovery-peer-back")


@pytest.mark.fake_clock
def test_the_microphone_is_re_enabled_when_the_connection_carries_again(
    app: AppHarness,
) -> None:
    """A pin: a carrying connection re-enables the mic that the drop disabled."""
    app.start_conversation()
    app.drive("failed")
    app.exhaust_recovery()
    assert app.mic_disabled, "a peer that stayed failed should disable the halo"

    _owner_retries_and_it_carries(app)

    assert not app.mic_disabled, (
        "the connection is carrying again; the owner still cannot talk without "
        "reloading the page"
    )


@pytest.mark.fake_clock
def test_the_banner_survives_a_disconnect_that_does_not_recover(
    app: AppHarness,
) -> None:
    """The inverse: nothing may clear the banner but an actual recovery."""
    app.start_conversation()
    app.drive("failed")
    app.exhaust_recovery()

    # State churn that is not a recovery: a real peer emits several of these on
    # the way down, and each one is a chance to clear the banner by accident.
    app.drive("disconnected")
    app.drive("failed")

    assert app.banner_visible, "the peer never reconnected; the banner must stand"
    assert app.mic_disabled


def test_the_microphone_stays_disabled_while_genuinely_offline(app: AppHarness) -> None:
    """The inverse that matters most: the peer is not the only thing that can fail.

    `updateNetworkBanner` reads `navigator.onLine` as well as the transport, so
    a fix that clears the transport flag on reconnect must still leave the
    banner up when the device itself has no network. Clearing the banner
    outright — rather than clearing the one input the peer owns — passes the
    first two tests and tells the owner they are online while they are not.
    """
    app.start_conversation()
    app.drive("failed")
    app.go_offline()

    app.drive("connected")

    assert app.banner_visible, "the device is offline; a live peer does not change that"
    assert app.mic_disabled
