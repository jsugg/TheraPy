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
open. Anything less never reads as listening and never ends the recovery: the
half-open peer is replaced, and once enough of them have failed the outage is
told. What is told is also not overwritten by whatever states a dead peer still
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
def test_a_first_connection_whose_channel_never_opens_is_replaced_without_being_asked(
    app: AppHarness,
) -> None:
    """Nobody has said anything yet, so no message is there to notice it. RED on the old code:
    one peer, "connecting" for ever."""
    app.start_conversation()
    app.drive("connected")
    app.let_attempts_run(12)
    assert app.page.evaluate("() => window.__rtc.peers.length") == 1, "it was not given its time"

    app.let_attempts_run(6)

    assert app.page.evaluate("() => window.__rtc.peers.length") == 2, "a dead first connection was kept"
    assert not app.banner_visible


@pytest.mark.fake_clock
def test_a_retry_whose_channel_never_opens_is_replaced_and_in_the_end_told(
    app: AppHarness,
) -> None:
    """The field sequence: the retry's half-open peer must not end the recovery.

    Peer-level "connected" ended it, so nothing was left to notice that the channel
    never followed. It is an attempt nothing moves any more: replaced, and once
    enough of them have gone the same way, told as the network blocking calls.
    """
    _retry_builds_a_second_peer(app)

    app.drive("connected")  # the peer transport comes up; the channel never does
    app.let_attempts_run(app.page.evaluate("() => Reconnect.STALL_MS") / 1000 + 6)

    assert app.page.evaluate("() => window.__rtc.peers.length") > 2, "the half-open peer was kept"
    assert not app.banner_visible, "one attempt that failed was already told"

    app.exhaust_recovery()

    assert app.transport_cause == "calls_blocked"
    assert app.banner_visible, "the failure was never told"


@pytest.mark.fake_clock
def test_a_told_failure_holds_through_the_attempts_that_follow_it(
    app: AppHarness,
) -> None:
    """Peers keep coming and going behind the banner; none of it may make it blink.

    Only a connection that carries takes the banner away. A peer an attempt has
    just built, or one that says "connecting", has carried nothing yet.
    """
    _retry_builds_a_second_peer(app)
    app.exhaust_recovery()
    app.page.evaluate(
        """() => {
            window.__told = [];
            Transport.subscribe((state) => window.__told.push(state));
        }"""
    )

    app.drive("connecting")
    app.let_attempts_run(40)

    assert app.page.evaluate("() => window.__told") == ["failed"], (
        "an attempt behind the banner made it blink"
    )
    assert app.banner_visible


@pytest.mark.fake_clock
def test_a_channel_opening_ends_the_recovery_and_reads_connected(
    app: AppHarness,
) -> None:
    """The inverse: a retry that truly carries recovers, once, quietly.

    Peer connected and channel open is the one condition that ends a recovery.
    It reads CONNECTED, the banner stays away, and the watch on the attempt, now
    disarmed by success, never fires a failure at a working conversation.
    """
    _retry_builds_a_second_peer(app)

    app.drive("connected")
    app.open_channel()

    assert app.transport == "connected"
    assert not app.banner_visible

    app.let_attempts_run(40)
    assert app.transport == "connected", "success did not disarm the watch"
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
