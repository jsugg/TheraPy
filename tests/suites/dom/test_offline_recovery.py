"""Losing the connection, and what the app owes the owner while it is gone.

There was one message for every way this can fail — dropped Wi-Fi, our own
server being down, a refused microphone, a network that blocks calls — and it
appeared the instant anything went wrong, before the app had tried again even
once. It stated a fact, blamed nothing, and offered nothing to do about it.

These tests are written against what replaces it. Try first and announce
second, because most drops resolve inside two attempts and a banner for every
blip teaches the owner to ignore the banner. Name the cause, because the remedy
differs and "reconnect to continue" is not one. And never leave a dead end: the
transcript stays readable, the composer stays live, and a message typed while
disconnected is delivered when the connection comes back rather than discarded.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

# The recovery policy, read back from the module rather than restated here, so
# changing it stays a one-line change in one place.
DELAYS = "() => window.Reconnect.DELAYS_MS"

WaitUntil = Callable[[Callable[[], bool], float], None]
Failure = Callable[[AppHarness], None]


def _live(app: AppHarness) -> None:
    """Take the client all the way to a conversation that is actually carrying."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _attempts(app: AppHarness) -> int:
    """How many times the client has tried to build a connection."""
    return app.page.evaluate("() => window.__rtc.peers.length")


def _retry_lands(app: AppHarness, after: int) -> bool:
    """Wait for a scheduled retry to get as far as building a peer.

    The timer is fake and the work it starts is not: firing the schedule only
    begins an attempt whose microphone and network lookups settle in real time.
    A count read the instant the clock moves is taken before any of that.
    """
    try:
        app.page.wait_for_function(
            "(n) => window.__rtc.peers.length > n",
            arg=after,
            timeout=4000,
        )
    except PlaywrightTimeoutError:
        return False
    return True


def _wait_until_scheduled(app: AppHarness, count: int) -> None:
    """Wait until the client has arranged its `count`-th attempt."""
    app.page.wait_for_function(
        "(n) => Reconnect.recovering && Reconnect.attempts >= n && connectionAttempt === null",
        arg=count,
        timeout=8000,
    )


# ---- the five ways a conversation fails to start or to survive -------------
# Each leaves the app announcing something, and the point of the table is that
# what it announces is not the same sentence five times.


def _device_offline(app: AppHarness) -> None:
    app.go_offline()


def _server_unreachable(app: AppHarness) -> None:
    app.break_endpoint("/api/offer")
    app.attempt_conversation()
    app.exhaust_recovery()


def _microphone_denied(app: AppHarness) -> None:
    app.refuse_microphone("NotAllowedError")
    app.attempt_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate("() => startVoiceInput()")


def _microphone_unavailable(app: AppHarness) -> None:
    app.refuse_microphone("NotReadableError")
    app.attempt_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate("() => startVoiceInput()")


def _calls_blocked(app: AppHarness) -> None:
    # Our side answered and the peer was built; it is the path between the two
    # ends that never carried anything.
    app.begin_conversation()
    app.drive("failed")
    app.exhaust_recovery()


FAILURES: dict[str, Failure] = {
    "device_offline": _device_offline,
    "server_unreachable": _server_unreachable,
    "microphone_denied": _microphone_denied,
    "microphone_unavailable": _microphone_unavailable,
    "calls_blocked": _calls_blocked,
}


# ---- try first, announce second --------------------------------------------


@pytest.mark.fake_clock
def test_a_lost_connection_is_retried_before_it_is_mentioned(app: AppHarness) -> None:
    """A pin: a dropped connection is retried before it is mentioned.

    A peer drops on every consent refresh and Wi-Fi roam, and nearly all of
    them come back. Announcing before trying meant the owner was told about
    outages that were over before they finished reading the sentence.
    """
    _live(app)
    tried = _attempts(app)

    app.drive("failed")

    assert not app.banner_visible, "the connection was announced before it was retried"

    app.fast_forward(app.page.evaluate(f"{DELAYS}[0] / 1000"))

    assert _retry_lands(app, tried), "nothing was retried; the app only complained"
    assert not app.banner_visible, "a retry in flight was announced as an outage"


@pytest.mark.fake_clock
def test_the_wait_before_each_retry_grows(app: AppHarness) -> None:
    """A pin: the wait before each retry grows.

    A fixed interval against a server that is down is a request every half
    second for as long as the owner leaves the app open. Backing off is what
    makes retrying automatic acceptable at all.
    """
    _live(app)
    # Every retry has to fail, or the app stops after the first one and there is
    # no second wait to measure — a green test that checked nothing.
    app.break_endpoint("/api/offer")
    step = app.page.evaluate(f"{DELAYS}[0] / 1000")

    app.drive("failed")
    app.fast_forward(step)
    _wait_until_scheduled(app, 2)  # the first retry ran, failed, and queued another
    after_first = _attempts(app)

    app.fast_forward(step)

    assert _attempts(app) == after_first, (
        "the second retry came as fast as the first, so the app asks a server "
        "that is down again every half second"
    )


@pytest.mark.fake_clock
def test_retrying_goes_on_behind_the_banner_and_never_hammers(app: AppHarness) -> None:
    """Told is not given up: the server is asked again for as long as I can see the app.

    A phone in a pocket tries nothing (`test_a_locked_phone_...`), and a server
    that is down is asked every few seconds, not every half second. Mutations:
    stop retrying once the outage is told -> RED, no attempts; let the pause stay
    at its first length -> RED, too many.
    """
    _live(app)
    app.break_endpoint("/api/offer")

    app.drive("failed")
    app.exhaust_recovery()
    told = _attempts(app)
    app.let_attempts_run(120)
    more = _attempts(app) - told

    assert app.banner_visible, "nothing carries yet; the banner must stand"
    assert more >= 20, f"{more} attempts in two minutes: the app gave up quietly"
    assert more <= 40, f"{more} attempts in two minutes hammer a server that is down"


@pytest.mark.fake_clock
def test_a_server_that_is_restarting_is_not_told_as_an_outage(app: AppHarness) -> None:
    """The owner, 2026-12-23: "only when there's nothing else we can do, when we give up".

    Three minutes of failed attempts are a server restarting, and say nothing. Mutation: tell
    at the first failed attempt, or after so many -> RED.
    """
    _live(app)
    app.break_endpoint("/api/offer")

    app.drive("failed")
    app.let_attempts_run(180)
    assert not app.banner_visible, "a server still inside a restart was told as an outage"
    assert app.page.evaluate("() => Reconnect.attempts") > 30
    assert app.presence == "reconnecting", "nothing small said that it is reconnecting"

    app.exhaust_recovery()
    assert app.banner_visible


@pytest.mark.fake_clock
def test_the_banner_leaves_by_itself_once_a_retry_carries(app: AppHarness) -> None:
    """Nobody has to press anything for the outage to be over."""
    _live(app)
    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    tried = _attempts(app)

    app.repair_endpoint("/api/offer")
    app.let_attempts_run(6)
    assert _attempts(app) > tried, "the server was back and nothing reached for it within seconds"
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")

    assert app.transport == "connected"
    assert not app.banner_visible, "the outage was over and the banner stayed"


@pytest.mark.fake_clock
def test_an_attempt_that_is_getting_somewhere_is_never_thrown_away(app: AppHarness) -> None:
    """Field 2026-12-22: the recovery's own clock ran out on an attempt being answered.

    Each stage here takes ten seconds, inside what the server allows it. Mutation:
    bound the recovery rather than the silence of an attempt -> RED, a second peer.
    """
    _live(app)
    app.hang("/api/offer")
    app.drive("failed")
    app.let_attempts_run(1)
    assert _retry_lands(app, 1)
    app.let_attempts_run(10)
    app.answer_held("/api/offer", {**app.api["/api/offer"], "pc_id": "slow-peer"})
    app.await_connection_attempt()
    building = _attempts(app)
    for state in ("connecting", "connected"):
        app.let_attempts_run(10)
        app.drive(state)
    app.let_attempts_run(10)
    app.open_channel()

    assert _attempts(app) == building == 2, "an attempt that was getting somewhere was replaced"
    assert app.transport == "connected"
    assert not app.banner_visible


def _hold_retry(app: AppHarness, wait_until: WaitUntil, *, real_clock: bool = False) -> None:
    app.break_endpoint("/api/offer")
    app.drive("failed")
    if real_clock:
        # A page clock jump leaves a new microphone ahead of its worker. Expedite only setup.
        for count in range(1, 6):
            _wait_until_scheduled(app, count)
            app.page.evaluate("() => Reconnect.now()")
    else:
        app.let_attempts_run(30)
    _wait_until_scheduled(app, 6)
    app.hang("/api/offer")
    app.repair_endpoint("/api/offer")
    pause = app.page.evaluate("() => Reconnect.DELAYS_MS.at(-1) / 1000")
    if not real_clock:
        app.fast_forward(pause)
    wait_until(
        lambda: app.page.evaluate("() => connectionAttempt !== null") and len(app.held.get("/api/offer", [])) == 1,
        4.0 + (pause if real_clock else 0),
    )


def _fresh_pause(app: AppHarness, wait_until: WaitUntil) -> int:
    """Date.now advances with wall time too. Bound the earliest ordinary retry from before the 503."""
    _hold_retry(app, wait_until)
    [offer] = app.held.pop("/api/offer")
    scheduled, earliest = app.page.evaluate(
        """() => [Reconnect.attempts, Date.now() + Reconnect.DELAYS_MS.at(-1) * (1 - Reconnect.JITTER)]"""
    )
    offer.fulfill(status=503, json={})
    _wait_until_scheduled(app, scheduled + 1)
    app.hung.remove("/api/offer")
    return earliest


def _tap_open_microphone(app: AppHarness, *, pending: bool) -> str:
    before = app.page.evaluate_handle(
        "pending => ({pending, attempt: connectionAttempt, peer: pc, scheduled: Reconnect.attempts})", pending,
    )
    # A failed attempt releases an idle track. Reopen only the microphone, without asking for a peer.
    assert app.page.evaluate("() => requestVoiceMicrophone()")
    # A relay fallback can retire the ready graph between page calls. Only poll before the tap.
    result = app.page.wait_for_function(
        """({pending, attempt, peer, scheduled}) => {
            const sameRetry = () => Reconnect.recovering && Reconnect.attempts === scheduled
                && (connectionAttempt !== null) === pending && connectionAttempt === attempt && pc === peer;
            if (!sameRetry()) return {error: 'retry changed before tap'};
            const ready = micTrack?.readyState === 'live' && captureGraph?.source?.track === micTrack
                && micInputPolicyReady() && !nativeGesture && captureRuntime.hydrated
                && captureGraph.ledger?.renderNode
                && (captureGraph.kind === 'worklet' || typeof MediaStreamTrackGenerator !== 'function'
                    || NativeCaptureClock.forPage().status === 'ready');
            if (!ready) return false;
            const detail = {mode: 'tap'};
            document.dispatchEvent(new CustomEvent('therapy:voice-start', {detail}));
            if (pending && !sameRetry()) return {error: 'offer replaced at tap'};
            return {turn: detail.admission === true && Turn.state === 'capturing' && nativeGesture};
        }""",
        arg=before, timeout=4000,
    ).json_value()
    assert "error" not in result, result
    assert result["turn"], "the live microphone tap was not admitted in the expected retry state"
    return result["turn"]


@pytest.mark.fake_clock
def test_an_attempt_asked_for_meanwhile_is_not_replaced_when_the_pause_ends(
    app: AppHarness, wait_until: WaitUntil,
) -> None:
    """I type between two tries and the app reaches out for it. The pause it interrupted is
    over with it. Mutation: let that pause run on -> RED, the peer being built is replaced."""
    _live(app)
    earliest = _fresh_pause(app, wait_until)
    tried = _attempts(app)
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:text-submit', {detail: {text: 'Are you there?'}}))"
    )
    assert _retry_lands(app, tried), "nothing reached out for the message"
    assert app.page.evaluate("Date.now()") < earliest, "the message waited for the ordinary retry"
    app.await_connection_attempt()

    app.let_attempts_run(8)

    assert _attempts(app) == tried + 1, "the peer being built was replaced"


@pytest.mark.fake_clock
@pytest.mark.parametrize("sign", ["network", "microphone", "open-microphone"])
def test_a_sign_that_it_may_work_now_is_acted_on_at_once(
    app: AppHarness, sign: str, wait_until: WaitUntil,
) -> None:
    """The network back, or a press on the microphone, open or not yet, does not wait out the pause."""
    _live(app)
    if sign == "open-microphone":
        assert app.page.evaluate("() => startVoiceInput()")
    earliest = _fresh_pause(app, wait_until)
    if sign == "network":
        app.go_offline()
        app.let_attempts_run(30)
        tried = _attempts(app)
        app.go_offline(False)
    else:
        tried = _attempts(app)
        if sign == "microphone":
            app.page.evaluate("() => { void startVoiceInput(); }")
        else:
            _tap_open_microphone(app, pending=False)
    app.fast_forward(0.001)

    assert _retry_lands(app, tried), f"{sign}: nothing was tried until the pause was over"
    if sign != "network":
        assert app.page.evaluate("Date.now()") < earliest, f"{sign}: waited for the ordinary retry"
    if sign == "open-microphone":
        assert _attempts(app) == tried + 1, "one tap started multiple retries"


def test_a_microphone_tap_keeps_the_offer_already_in_flight(app: AppHarness, wait_until: WaitUntil) -> None:
    _live(app)
    assert app.page.evaluate("() => startVoiceInput()")
    _hold_retry(app, wait_until, real_clock=True)
    tried = _attempts(app)
    peer = app.page.evaluate_handle("() => __rtc.latest()")
    turn = _tap_open_microphone(app, pending=True)
    assert app.page.evaluate("peer => pc === peer && connectionAttempt !== null", peer), "offer replaced at tap"
    app.answer_held("/api/offer", {**app.api["/api/offer"], "pc_id": "held-peer"})
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "id => nativeRows.get(id)?.policyAdmitted && nativeRows.get(id).sounded", arg=turn, timeout=4000,
    )
    app.page.evaluate("() => new Promise(done => setTimeout(done, Reconnect.DELAYS_MS.at(-1)))")

    assert _attempts(app) == tried, "the pending peer was replaced"
    assert app.page.evaluate(
        """peer => pc === peer && peerConnectionId === 'held-peer' && pc.connectionState === 'connected'
            && __rtc.channel().readyState === 'open'""", peer,
    )
    assert app.transport == "connected"
    assert not app.banner_visible
    assert app.page.evaluate("id => nativeGesture === id && Turn.state === 'capturing'", turn), "capture lost"


@pytest.mark.fake_clock
def test_a_connection_that_comes_back_is_never_announced(app: AppHarness) -> None:
    """The inverse that matters most: recovery is silence, not an apology.

    The whole point of retrying first is that a blip the app fixed itself is
    not news. If the banner appears anyway, the retry only changed how long the
    owner waits to be told about something that no longer applies.
    """
    _live(app)

    app.drive("failed")
    app.fast_forward(app.page.evaluate(f"{DELAYS}[0] / 1000"))
    assert _retry_lands(app, 1), "there was no retry to come back on"
    app.open_channel()
    app.drive("connected")

    assert app.transport == "connected"
    assert not app.banner_visible, "a connection that came back apologised for leaving"

    app.let_attempts_run(40)

    assert app.transport == "connected", "a recovered connection was retried out of"
    assert not app.banner_visible


# ---- name the cause, because the remedy differs ----------------------------


@pytest.mark.fake_clock
def test_every_way_of_failing_says_something_different(app: AppHarness) -> None:
    """A pin: each way of failing says something different.

    "Offline. Reconnect to continue" was shown to someone whose microphone is
    denied, someone whose network blocks calls, and someone whose server is
    down. Two of them cannot act on it at all and the third was being blamed for
    our outage.
    """
    seen: dict[str, object] = {}
    for name, fail in FAILURES.items():
        app.reopen()
        app.restore_environment()
        fail(app)
        banner = app.microphone_notice if name.startswith("microphone_") else app.banner
        app.screenshot(f"outage-{name}")
        assert banner is not None, f"{name} was not announced at all"
        seen[name] = banner["text"]

    distinct = set(seen.values())
    assert len(distinct) == len(seen), (
        f"failures that need different remedies share one message: {seen}"
    )


@pytest.mark.fake_clock
@pytest.mark.parametrize("cause", sorted(FAILURES))
def test_each_failure_names_itself(app: AppHarness, cause: str) -> None:
    """The machine's answer, not the copy's: what happened has to be nameable.

    Copy is translated three ways and rewritten whenever it reads badly. If the
    only record of which failure this was is the sentence on screen, then every
    translation is its own state and nothing can be logged or tested about it.
    """
    FAILURES[cause](app)

    if cause.startswith("microphone_"):
        notice = app.microphone_notice
        assert notice is not None
        assert notice["cause"] == cause
        assert app.transport == "connected"
    else:
        assert app.transport_cause == cause


def test_a_denied_microphone_is_told_how_to_allow_it(app: AppHarness) -> None:
    """A permission the owner has to grant, and nowhere in the app to grant it.

    The remedy lives in browser chrome the app cannot open, so the only useful
    thing to say is where it is. "Try again" without that is a button that
    fails again.
    """
    _microphone_denied(app)
    notice = app.microphone_notice

    assert notice is not None
    assert notice["cause"] == "microphone_denied"
    help_button = app.page.locator("#microphone-retry")
    assert help_button.is_visible()
    assert help_button.inner_text() == "Where to allow it", (
        f"nothing said where the microphone permission lives: {notice}"
    )


def test_a_microphone_someone_else_is_holding_offers_a_retry(app: AppHarness) -> None:
    """The other microphone failure, and the one where trying again is the fix.

    A device another app has open is free the moment that app lets go, so this
    is the case where a retry is exactly right — and the case a denied
    permission must not be confused with, because there the retry is theatre.
    """
    _microphone_unavailable(app)
    notice = app.microphone_notice

    assert notice is not None
    assert notice["cause"] == "microphone_unavailable"
    assert app.page.locator("#microphone-retry").is_visible()


@pytest.mark.fake_clock
def test_our_own_server_being_down_does_not_blame_the_owner(app: AppHarness) -> None:
    """When the fault is ours, say so plainly.

    Telling someone to check their network while our server is refusing every
    request sends them to reboot a router that is working. The app knows the
    difference — the device is online and we are the one not answering.
    """
    _server_unreachable(app)
    banner = app.banner

    assert banner is not None
    assert banner["cause"] == "server_unreachable"
    assert "transport-retry" in app.banner_actions


@pytest.mark.fake_clock
def test_a_network_that_blocks_calls_offers_the_thing_that_still_works(
    app: AppHarness,
) -> None:
    """A pin: the one failure with a real way around it hands that way over.

    A network that blocks calls has not blocked anything else. Saying so and
    handing over a way to keep talking is the difference between an outage and
    a degraded mode, and it is the only cause in the table where the app can
    offer the remedy itself.
    """
    _calls_blocked(app)
    banner = app.banner

    assert banner is not None
    assert banner["cause"] == "calls_blocked"
    assert "transport-text-only" in app.banner_actions, (
        f"a network that blocks calls offered no way to keep talking: {banner}"
    )


# ---- never a dead end ------------------------------------------------------


@pytest.mark.fake_clock
def test_the_conversation_stays_readable_while_the_connection_is_gone(
    app: AppHarness,
) -> None:
    """Losing the connection must not lose what was already said.

    Everything in the transcript arrived before the failure and is still true
    after it. Clearing it turns a connection problem into the appearance of
    lost history.
    """
    _live(app)
    app.receive({"type": "transcript", "role": "assistant", "text": "I hear you"})
    app.page.wait_for_function(
        "() => document.getElementById('chat').textContent.includes('I hear you')",
        timeout=8000,
    )

    app.drive("failed")
    app.exhaust_recovery()

    transcript = app.page.evaluate("() => document.getElementById('chat').textContent")
    assert "I hear you" in transcript, "the outage took the conversation with it"


@pytest.mark.fake_clock
def test_a_message_typed_while_disconnected_is_delivered_when_it_comes_back(
    app: AppHarness,
) -> None:
    """A therapy app that discards what someone just wrote is doing the opposite of its job.

    The moment after a connection drops is exactly when someone finishes the
    sentence they were in the middle of. It has to survive the reconnection.
    """
    _live(app)
    app.drive("failed")
    app.exhaust_recovery()
    settled = _attempts(app)

    app.type_message("I need to say this now")
    app.await_connection_attempt()
    assert _attempts(app) > settled, "saying something did not reach for a connection"
    app.open_channel()

    sent = [message for message in app.sent() if message.get("type") == "user_text"]
    assert [message["text"] for message in sent] == ["I need to say this now"], (
        f"what was typed while disconnected never arrived: {app.sent()}"
    )


@pytest.mark.fake_clock
def test_nothing_typed_while_disconnected_is_lost(app: AppHarness) -> None:
    """A pin: nothing typed while disconnected is lost.

    One pending message is not a queue. Holding only the latest meant the app
    accepted everything the owner typed and silently delivered one of them, which
    they only discovered by re-reading the transcript later.
    """
    _live(app)
    app.drive("failed")
    app.exhaust_recovery()
    settled = _attempts(app)

    app.type_message("first thing")
    app.type_message("second thing")
    app.await_connection_attempt()
    assert _attempts(app) > settled, "saying something did not reach for a connection"
    app.open_channel()

    said = [
        message["text"] for message in app.sent() if message.get("type") == "user_text"
    ]
    assert said == ["first thing", "second thing"], (
        f"messages typed while disconnected were dropped or reordered: {said}"
    )


@pytest.mark.fake_clock
def test_a_waiting_message_says_it_is_waiting(app: AppHarness) -> None:
    """A pin: a waiting message says it is waiting.

    The input cleared either way, so the owner had no way to tell whether what
    they wrote was on its way or sitting in a queue. Showing it as waiting is
    the affordance that makes queueing honest rather than merely quiet.
    """
    _live(app)
    app.drive("failed")
    app.exhaust_recovery()

    app.type_message("still here")
    app.screenshot("queued-message")

    transcript = app.page.evaluate("() => document.getElementById('chat').innerHTML")
    assert (
        app.page.evaluate(
            """() => document.querySelectorAll(
            "#chat .msg.user[data-queued]").length""",
        )
        == 1
    ), f"a message waiting for the connection was not drawn as waiting: {transcript}"


def test_a_message_sent_on_a_live_connection_is_not_queued(app: AppHarness) -> None:
    """The inverse: queueing must not become the normal path.

    A queue that also holds messages on a healthy connection would put a delay
    and a pending mark on every ordinary turn, which is the same defect wearing
    the fix's clothes.
    """
    _live(app)

    app.type_message("just talking")

    assert (
        app.page.evaluate(
            """() => document.querySelectorAll(
            "#chat .msg.user[data-queued]").length""",
        )
        == 0
    ), "an ordinary message was drawn as if it were waiting for something"
    said = [
        message["text"] for message in app.sent() if message.get("type") == "user_text"
    ]
    assert said == ["just talking"]


def test_words_a_leaving_conversation_did_not_take_go_out_on_the_next_one(
    app: AppHarness,
) -> None:
    """D:8: words the server handed back (`user_text_refused`, its conversation was
    leaving) wait as queued words do and are sent again on the next connection.
    Reddening values: the bubble still awaiting an echo that will never come, or the
    words never sent again."""
    _live(app)
    app.type_message("said as it was leaving")
    app.receive({"type": "user_text_refused", "text": "said as it was leaving"})

    held = app.page.evaluate(
        """() => [...document.querySelectorAll("#chat .msg.user")].map((bubble) => ({
            queued: bubble.dataset.queued === "true",
            awaiting: bubble.hasAttribute("data-awaiting-echo"),
        }))"""
    )
    assert held == [{"queued": True, "awaiting": False}], f"the handed-back words: {held}"
    previous_peers = app.page.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    app.page.evaluate("() => { startConversation().catch(observeConnectionRejection); }")
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count && window.__rtc.channel()?.onmessage",
        arg=previous_peers,
        timeout=8000,
    )
    app.open_channel()

    said = [
        message["text"] for message in app.sent_on_every_peer() if message.get("type") == "user_text"
    ]
    assert said == ["said as it was leaving", "said as it was leaving"], (
        f"the handed-back words were not sent again: {said}"
    )
