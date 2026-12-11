"""A connected peer with no open channel is not a connection — stop saying it is.

The 2026-07-24 field incident, second half: after the first peer died, the
retry's peer reached ``connectionState "connected"`` while its data channel
stayed ``"connecting"`` forever. That single peer-level event stopped the
reconnect budget — the alarm that would have ended the recovery — and the
transport derived CONNECTED because the channel was merely "not closed". The
owner saw a solid listening ring over a conversation that could carry nothing,
for four minutes, and the failure banner appeared only after backgrounding tore
the zombie peer down.

The invariant these tests pin: *carrying* means peer connected AND channel
open. Anything less never reads as listening, never cancels the recovery, and
— once the recovery's budget is spent — settles as the failure it is. A
settled failure is also not overwritten by whatever states the dead peer still
emits afterwards.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _retry_builds_a_second_peer(app: AppHarness) -> None:
    """Fail the first peer, let the recovery's retry build the second."""
    app.start_conversation()
    app.drive("failed")
    app.fast_forward(1)  # past the first jittered retry delay
    app.page.wait_for_function(
        "() => window.__rtc.peers.length >= 2 && connectionAttempt === null",
        timeout=8000,
    )


def _spend_the_recovery_budget(app: AppHarness) -> None:
    """Step past the reconnect deadline, a second at a time, in order."""
    budget = app.page.evaluate("() => window.Reconnect.BUDGET_MS") // 1000
    for _ in range(budget + 1):
        app.fast_forward(1)


def test_a_peer_without_its_channel_never_reads_as_connected(
    app: AppHarness,
) -> None:
    """Peer connected, channel still connecting: that is connecting, not carrying.

    The false success in one step. The transport called this CONNECTED because
    the channel was not closed — but a channel that has never opened has
    carried nothing, and everything CONNECTED promises (a listening ring, an
    enabled halo, silence from the banner) is untrue of it.
    """
    app.start_conversation()
    app.drive("connected")

    assert app.page.evaluate("() => window.__rtc.channel().readyState") == "connecting"
    assert app.transport == "connecting", "an unopened channel read as carrying"


@pytest.mark.fake_clock
def test_a_retry_whose_channel_never_opens_settles_as_failed(
    app: AppHarness,
) -> None:
    """The field sequence: the retry's half-open peer must not end the recovery.

    Peer-level "connected" stopped the reconnect budget, so nothing was left
    to notice that the channel never followed. With the budget allowed to run,
    the recovery ends the way it really went: failed, named as the network
    blocking calls, banner up, halo down.
    """
    _retry_builds_a_second_peer(app)

    app.drive("connected")  # the peer transport comes up; the channel never does
    _spend_the_recovery_budget(app)

    app.page.wait_for_function(
        "() => window.Transport.state === 'failed'",
        timeout=4000,
    )
    assert app.transport_cause == "calls_blocked"
    assert app.banner_visible, "the settled failure was never announced"
    assert app.mic_disabled, "a halo that can deliver nothing stayed enabled"


@pytest.mark.fake_clock
def test_a_settled_failure_survives_the_dead_peers_late_states(
    app: AppHarness,
) -> None:
    """A dead peer keeps talking; none of it may resurrect the spinner.

    Once the recovery has been given up on, the failure is said and it stays
    said. The peer the budget abandoned still emits state changes, and before
    the fix a late "connecting" flipped the transport back to CONNECTING —
    which hides the banner and shows a spinner nothing is behind.
    """
    _retry_builds_a_second_peer(app)
    _spend_the_recovery_budget(app)
    app.page.wait_for_function(
        "() => window.Transport.state === 'failed'",
        timeout=4000,
    )
    assert app.banner_visible

    app.drive("connecting")  # the abandoned peer's spasm

    assert app.transport == "failed", "a dead peer's spasm reopened the recovery"
    assert app.banner_visible, "the announced failure was withdrawn by a zombie"


@pytest.mark.fake_clock
def test_a_channel_opening_ends_the_recovery_and_reads_connected(
    app: AppHarness,
) -> None:
    """The inverse: a retry that truly carries recovers, once, quietly.

    Peer connected and channel open is the one condition that ends a recovery.
    It reads CONNECTED, the banner stays away, and the budget's alarm — now
    disarmed by success — never fires a failure at a working conversation.
    """
    _retry_builds_a_second_peer(app)

    app.drive("connected")
    app.open_channel()

    assert app.transport == "connected"
    assert not app.banner_visible

    _spend_the_recovery_budget(app)
    _spend_the_recovery_budget(app)
    assert app.transport == "connected", "success did not disarm the deadline"
    assert not app.banner_visible
    assert not app.mic_disabled


def test_a_recovered_peer_never_announces_failure_between_connected_states(
    app: AppHarness,
) -> None:
    """Publishing recovery facts is atomic from the owner's point of view."""
    app.start_conversation()
    app.drive("disconnected")
    app.page.evaluate(
        """() => {
            window.__transportTransitions = [];
            window.Transport.subscribe((state) => {
                window.__transportTransitions.push(state);
            });
            // Reproduce Chromium's channel-first recovery ordering without
            // firing `onopen`; the peer event must publish both live facts.
            window.__rtc.channel().readyState = "open";
        }"""
    )

    app.drive("connected")

    transitions = app.page.evaluate("() => window.__transportTransitions")
    assert transitions[-1] == "connected"
    assert "failed" not in transitions, transitions
