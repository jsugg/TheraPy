"""A message finished while its new conversation's channel is opening stays in that conversation.

**Defect (production e2e, AC-1 carrier, 2 of 14 runs).** About 50 ms after a fresh
conversation's peer connected, the client closed it and asked the server for a
second new conversation. Between DTLS completing and the data channel opening a
real peer is `connected` with its channel still `connecting`. A held message
finished there, or a typed one sent there, read that as the dead peer of
2026-07-24 and reconnected; nothing had named the conversation yet (the answer
to `?new_session=1` carries `session_id: null`, the `session` message names it
over the channel), so the reconnect asked for another new one.

**Rule.** A channel opening on a peer still connecting, or connected for less
than `CHANNEL_OPEN_GRACE_MS`, is progress. One still closed when that grace
ends is the dead shape, and a waiting message then starts one recovery through
`Reconnect`: bounded by its budget, and settled as failed if the replacement
does not carry either.

**Clock.** Every test freezes the page's clock once the conversation exists and
advances it itself, so a product timer fires only where the test puts it. Real
time is waited on only for what is not a timer: an offer being answered, a peer
being built. A held turn cannot be captured on a frozen clock, so it is spoken
first, on the running one.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import cast
from urllib.parse import urlparse

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Request, Route

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.voice_capture_observer import wait_until_heard

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock, pytest.mark.usefixtures("speaking_microphone")]

# Spelled here rather than read from what they judge.
_GRACE_MS = 3000  # CHANNEL_OPEN_GRACE_MS
_RETRY_MS = (
    375,
    500,
)  # Reconnect's first slot: 500 ms, jittered down by at most a quarter
_BUDGET_MS = 12000  # Reconnect.BUDGET_MS
_LEDGER = "capture-v62/app.js"

_STATE = """() => ({
    attempt_in_flight: connectionAttempt !== null,
    peer: pc.connectionState,
    channel: channel.readyState,
    session: openSessionId,
    fresh_wanted: freshConversationWanted,
    peers: window.__rtc.peers.length,
    recovering: Reconnect.recovering,
})"""
_CONNECTED = {
    "attempt_in_flight": False,
    "peer": "connected",
    "channel": "connecting",
    "session": None,
    "fresh_wanted": True,
    "peers": 1,
    "recovering": False,
}


@pytest.fixture
def client(request: pytest.FixtureRequest) -> AppHarness:
    """The client named by the test."""
    app = cast("AppHarness", request.getfixturevalue("app"))
    loaded = app.page.evaluate(
        """() => document.querySelector('script[src="/capture-v62/bootstrap.js"]') !== null"""
    )
    assert loaded, f"the page did not load {request.param}"
    return app


_V62 = pytest.mark.parametrize("client", [_LEDGER], indirect=True)

_SPY_RETAINED = """() => {
    const store = captureRecoveryStore;
    const retain = store.retain.bind(store);
    window.__retained = [];
    store.retain = (effect) => {
        window.__retained.push({type: effect.type, id: effect.id, disposition: effect.disposition ?? null,
            rate: effect.rate ?? null, missingPcm: effect.missingPcm ?? null,
            pcm: effect.pcm ? Array.from(effect.pcm) : []});
        return retain(effect);
    };
}"""


class _Deliveries:
    """The outbox's posts, each accepted."""

    def __init__(self, app: AppHarness) -> None:
        self.posted: list[tuple[str, bytes]] = []
        app.page.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        self.posted.append((urlparse(request.url).path, request.post_data_buffer or b""))
        route.fulfill(status=202, content_type="application/json", body='{"status": "accepted"}')


def _watch_the_outbox(app: AppHarness) -> _Deliveries:
    app.page.evaluate(_SPY_RETAINED)
    return _Deliveries(app)


def _sent_to_a_conversation_of_its_own(app: AppHarness, deliveries: _Deliveries) -> None:
    """No conversation was ever named: the released turn is kept, waits for a name, and is then
    sent as it was kept, once, to a conversation of its own."""
    _until(app, "() => window.__retained.some((effect) => effect.type === 'draft')", "the released turn kept")
    (draft,) = [effect for effect in app.page.evaluate("() => window.__retained") if effect["type"] == "draft"]
    assert draft["disposition"] in ("unsent-incomplete", "unsent-complete"), draft["disposition"]
    pcm = cast("list[int]", draft["pcm"])
    assert any(pcm), "the kept turn has no sound"
    for _ in range(60):
        if deliveries.posted:
            break
        app.page.clock.run_for(2_000)
        time.sleep(0.05)
    _until(app, "() => captureRecoveryStore.items().length === 0", "the sent turn let go")
    _advance(app, 4_000)
    assert len(deliveries.posted) == 1, [path for path, _ in deliveries.posted]
    path, body = deliveries.posted[0]
    named = re.fullmatch(r"/api/sessions/([0-9a-f]{32})/voice-turns/([^/]+)", path)
    assert named is not None, path
    assert named.group(2) == draft["id"], path
    sent = [int.from_bytes(body[i:i + 2], "little", signed=True) for i in range(0, len(body), 2)]
    missing = cast("list[dict[str, int]] | None", draft["missingPcm"])
    if draft["rate"] == 16_000 and not missing:
        assert sent == pcm, "what was sent is not what was kept"
    else:
        kept = len(pcm) - sum(gap["end"] - gap["first"] for gap in missing or [])
        assert len(sent) == round(kept * 16_000 / cast("int", draft["rate"])), (len(sent), kept)
        assert any(sent), "what was sent is silent"


def _until(app: AppHarness, condition: str, what: str) -> None:
    """Wait in real time for something no page timer produces."""
    deadline = time.monotonic() + 8.0
    while not app.page.evaluate(condition):
        assert time.monotonic() < deadline, f"never observed: {what}"
        time.sleep(0.02)


def _now(app: AppHarness) -> int:
    return int(app.page.evaluate("() => Date.now()"))


def _advance(app: AppHarness, milliseconds: int) -> None:
    app.page.clock.run_for(milliseconds)


def _a_fresh_conversation(app: AppHarness) -> None:
    """The owner's "new conversation", answered as the server answers it: unnamed."""
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": None}
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"
    )
    app.page.wait_for_function("() => window.__rtc.latest() !== null")
    app.page.wait_for_function(
        "() => document.getElementById('controls').hidden === false"
        " && connectionAttempt === null",
    )
    app.page.evaluate(
        """() => {
            window.__transport = [];
            Transport.subscribe((state) => window.__transport.push([state, Date.now()]));
        }"""
    )


def _freeze(app: AppHarness) -> None:
    """Pause the page's clock a little ahead of now, wherever now has got to."""
    ahead_ms = 250
    while True:
        try:
            app.page.clock.pause_at((_now(app) + ahead_ms) / 1000)  # seconds, in Python
            return
        except PlaywrightError as error:
            # The page's clock passed the instant asked for before the call landed.
            if "to the past" not in str(error) or ahead_ms > 8000:
                raise
            ahead_ms *= 2


def _a_fresh_conversation_on_a_frozen_clock(app: AppHarness) -> None:
    """Freeze the clock on a new conversation."""
    _a_fresh_conversation(app)
    _freeze(app)


def _the_peer_connects(app: AppHarness) -> int:
    """Drive the newest peer to `connected`, its channel left closed; the instant it did."""
    app.drive("connected")
    return _now(app)


def _the_first_peer_connects_before_its_channel(app: AppHarness) -> int:
    connected_at = _the_peer_connects(app)
    state = app.page.evaluate(_STATE)
    assert state == _CONNECTED, f"the state under test was not reached: {state}"
    assert len(app.offers) == 1, app.offers
    assert "new_session=1" in app.offers[0], app.offers
    return connected_at


def _type(app: AppHarness) -> None:
    """Submit a typed message as the composer does."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:text-submit", { detail: { text: "hola" } }),
        )"""
    )
    assert app.page.evaluate(
        "() => queuedMessages.length === 1"
        " && document.querySelector('.msg.user[data-queued]') !== null"
    ), "the typed message was not queued"


_QUEUED = """want => {
    if (captureGraph?.ledger) {
      return want === 'begin'
        ? !!nativeRows.get(nativeGesture)?.policyAdmitted
        : [...audioTurnOutbox.values()].some(entry=>entry.ledger);
    }
    return queuedAudioTurns.some(
      message=>message.type==='audio_turn' && message.phase===want);
}"""


def _pointer(app: AppHarness, kind: str) -> None:
    app.page.evaluate(
        """(kind) => {
            const event = new PointerEvent(kind, {
                pointerId: 1, isPrimary: true, button: 0,
                buttons: kind === "pointerdown" ? 1 : 0, clientY: 200, bubbles: true,
            });
            Object.defineProperty(event, "timeStamp", {value: performance.now()});
            document.getElementById("mic").dispatchEvent(event);
        }""",
        kind,
    )


def _typed_on_the_connected_peer(app: AppHarness) -> int:
    connected_at = _the_first_peer_connects_before_its_channel(app)
    _type(app)
    return connected_at


def _typed_while_the_peer_was_connecting(app: AppHarness) -> int:
    app.drive("connecting")
    _type(app)
    return _the_first_peer_connects_before_its_channel(app)


_Act = Callable[[AppHarness], int]
# The ledger client's held turn is not here: in a conversation nothing has named
# yet it does not reach the outbox, with or without this rule.
_CASES: list[tuple[str, _Act, str]] = [
    (_LEDGER, _typed_on_the_connected_peer, "user_text"),
    (_LEDGER, _typed_while_the_peer_was_connecting, "user_text"),
]
_IDS = [
    "ledger-typed_on_connected",
    "ledger-typed_while_connecting",
]
_BY_CASE = pytest.mark.parametrize(
    ("client", "act", "wanted"), _CASES, ids=_IDS, indirect=["client"]
)

_CARRIED = """(wanted) => window.__rtc.peers.length > 1 || window.__rtc.peers[0].channels
    .flatMap((channel) => channel.sent)
    .map((raw) => JSON.parse(raw))
    .some((message) => wanted === "user_text"
        ? message.type === "user_text" && message.text === "hola"
        : message.type === "audio_turn" && message.phase === "end")"""


def _first_peer_carried(app: AppHarness, wanted: str) -> bool:
    """Wait until the message is on the first peer's channel, or that peer is replaced."""
    deadline = time.monotonic() + 8.0
    while not app.page.evaluate(_CARRIED, wanted):
        assert time.monotonic() < deadline, (
            "the message neither went out nor lost its peer"
        )
        time.sleep(0.02)
    return bool(app.page.evaluate("() => window.__rtc.peers.length === 1"))


@_BY_CASE
def test_a_message_finished_as_its_channel_opens_goes_out_on_that_channel_and_stays_there(
    client: AppHarness, act: _Act, wanted: str
) -> None:
    """RED at 90b9390: a second `/api/offer?new_session=1` and the first peer closed.

    Window: from the act to one second past the grace and the first retry slot,
    on the page's clock. Mutations: treat the opening channel as dead at once ->
    RED on the first assertion; let the grace's timer act on a channel that has
    opened -> RED on the last, a second offer after the grace.
    """
    app = client
    _a_fresh_conversation_on_a_frozen_clock(app)

    connected_at = act(app)
    waiting = app.page.evaluate(_STATE)
    app.open_channel()
    carried = _first_peer_carried(app, wanted)
    _advance(app, _GRACE_MS + _RETRY_MS[1] + 1000 - (_now(app) - connected_at))
    _until(app, "() => connectionAttempt === null", "no attempt left in flight")

    assert (waiting["peers"], waiting["recovering"]) == (1, False), (
        f"the message did not wait for its channel: {waiting}, offers={app.offers}"
    )
    assert carried, "the message is not on the channel it waited for"
    assert app.offers[1:] == [], (
        "I finished a message in the conversation I had just started, and the app "
        f"asked the server for another one: {app.offers}"
    )
    settled = app.page.evaluate(_STATE)
    assert (settled["peers"], settled["recovering"]) == (1, False), settled


def _recovering(app: AppHarness) -> tuple[bool, int]:
    recovering, attempts = app.page.evaluate(
        "() => [Reconnect.recovering, Reconnect.attempts]"
    )
    return bool(recovering), int(attempts)


@_BY_CASE
def test_a_channel_still_closed_starts_its_recovery_at_the_grace_from_the_connect(
    client: AppHarness, act: _Act, wanted: str
) -> None:
    """The grace is counted from the peer's connect, wherever in it the message arrived.

    Exact on the page's clock: no recovery one millisecond before the grace
    ends, one retry scheduled when it does. Mutations: count the grace from
    the message -> RED, no recovery at the instant; a grace of 4000 -> RED,
    the same; arm nothing when the peer connects -> RED for the messages that
    waited while it was connecting.
    """
    app = client
    _a_fresh_conversation_on_a_frozen_clock(app)

    connected_at = act(app)
    before_the_grace = _GRACE_MS - 1 - (_now(app) - connected_at)
    assert before_the_grace > 0, "the act outlasted the grace on the page's clock"
    _advance(app, before_the_grace)
    just_before = _recovering(app)
    _advance(app, 1)

    assert just_before == (False, 0), "a recovery started before the grace ended"
    assert _recovering(app) == (True, 1), "no recovery started when the grace ended"
    assert app.page.evaluate("() => window.__rtc.peers.length") == 1


@pytest.mark.parametrize("since_connect_ms", [1, 1000, 2999])
@_V62
def test_a_message_any_time_inside_the_grace_recovers_at_the_same_instant(
    client: AppHarness, since_connect_ms: int
) -> None:
    """Mutation: a flat grace from the message -> RED for every value but none."""
    app = client
    _a_fresh_conversation_on_a_frozen_clock(app)
    _the_first_peer_connects_before_its_channel(app)

    _advance(app, since_connect_ms)
    _type(app)
    _advance(app, _GRACE_MS - since_connect_ms - 1)
    just_before = _recovering(app)
    _advance(app, 1)

    assert just_before == (False, 0)
    assert _recovering(app) == (True, 1)


@_V62
def test_a_message_on_a_channel_closed_past_the_grace_starts_the_recovery_at_once(
    client: AppHarness,
) -> None:
    """A peer connected that long with no channel is dead already: no second grace.

    The recovery is scheduled with the clock still frozen, and replaces the
    peer in its first slot.
    """
    app = client
    _a_fresh_conversation_on_a_frozen_clock(app)
    _the_first_peer_connects_before_its_channel(app)
    _advance(app, _GRACE_MS)

    _type(app)
    at_once = _recovering(app)
    _advance(app, _RETRY_MS[1])

    assert at_once == (True, 1)
    _until(app, "() => window.__rtc.peers.length === 2", "the recovery's replacement")


@_V62
def test_a_channel_that_opens_between_the_grace_and_the_retry_keeps_its_peer(
    client: AppHarness,
) -> None:
    """The recovery is scheduled, then the channel opens before its slot.

    Opened without the server's `control_ready`, which would end the recovery
    by itself. Mutation: let the scheduled retry run on an open channel -> RED,
    a second offer.
    """
    app = client
    _a_fresh_conversation_on_a_frozen_clock(app)
    _typed_on_the_connected_peer(app)
    _advance(app, _GRACE_MS)
    scheduled = _recovering(app)

    app.page.evaluate(
        """() => {
            const opened = window.__rtc.channel();
            opened.readyState = "open";
            opened.dispatchEvent(new Event("open"));
        }"""
    )
    _advance(app, _RETRY_MS[1])
    _until(app, "() => connectionAttempt === null", "no attempt left in flight")

    still_armed = _recovering(app)
    app.receive({"type": "control_ready"})

    assert scheduled == (True, 1)
    assert (still_armed[0], _recovering(app)[0]) == (True, False)
    assert app.page.evaluate(_CARRIED, "user_text")
    assert (app.offers[1:], app.page.evaluate("() => window.__rtc.peers.length")) == (
        [],
        1,
    )


def _let_the_recovery_run(app: AppHarness, connected_at: int, *, rounds: int) -> None:
    """Step to each grace's end and then past the retry's slot, connecting each new peer.

    In two steps a round, so a retry's answer lands on the clock at its slot's end.
    """
    connected = 1
    for _ in range(rounds):
        _advance(app, max(0, connected_at + _GRACE_MS - _now(app)))
        _until(app, "() => connectionAttempt === null", "the grace's attempt to settle")
        _advance(app, _RETRY_MS[1])
        _until(app, "() => connectionAttempt === null", "the retry's attempt to settle")
        peers = int(app.page.evaluate("() => window.__rtc.peers.length"))
        if peers > connected:
            connected = peers
            _the_peer_connects(app)
        connected_at = _now(app)


def _failed_at(app: AppHarness) -> list[int]:
    return [
        at
        for state, at in app.page.evaluate("() => window.__transport")
        if state == "failed"
    ]


@_BY_CASE
def test_channels_that_never_open_end_in_one_bounded_recovery_and_a_visible_failure(
    client: AppHarness, act: _Act, wanted: str
) -> None:
    """RED at 417eed2 for a typed message: a new peer every grace, and never `failed`.

    Every peer here connects and none of their channels opens. Window: six
    graces, then a whole budget, then a minute more. Mutations: reconnect
    outside `Reconnect` -> RED, more than two peers and no failure; let the
    grace start a recovery inside a recovery -> RED, the same.
    """
    app = client
    _a_fresh_conversation_on_a_frozen_clock(app)

    connected_at = act(app)
    _let_the_recovery_run(app, connected_at, rounds=6)
    _advance(app, _BUDGET_MS)
    failed_at = _failed_at(app)
    app.page.clock.fast_forward(60_000)
    _until(
        app, "() => connectionAttempt === null", "nothing left in flight a minute on"
    )

    assert (len(app.offers), app.page.evaluate("() => window.__rtc.peers.length")) == (
        2,
        2,
    ), f"the dead channel was replaced more than once: {app.offers}"
    assert app.transport == "failed", (
        "channels that never open never became a failure I can see"
    )
    assert app.banner_visible
    assert len(failed_at) == 1
    earliest = _GRACE_MS + _RETRY_MS[0] + _BUDGET_MS
    latest = _GRACE_MS + _RETRY_MS[1] + _BUDGET_MS
    assert earliest <= failed_at[0] - connected_at <= latest, (
        failed_at[0] - connected_at
    )


def test_a_grace_that_ends_while_an_attempt_is_in_flight_recovers_once_it_settles(
    app: AppHarness,
) -> None:
    """RED at 417eed2: the grace's timer fired into the attempt and nothing looked again.

    The attempt is held in setRemoteDescription while its peer connects. Mutation:
    do not look again when the attempt settles -> RED, no recovery.
    """
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": None}
    app.page.evaluate(
        """() => {
            const peer = RTCPeerConnection.prototype;
            const setRemoteDescription = peer.setRemoteDescription;
            peer.setRemoteDescription = async function (answer) {
                peer.setRemoteDescription = setRemoteDescription;
                await setRemoteDescription.call(this, answer);
                await new Promise((resolve) => { window.__releaseAnswer = resolve; });
            };
            document.dispatchEvent(new CustomEvent('therapy:session-new'));
        }"""
    )
    _until(
        app,
        "() => typeof window.__releaseAnswer === 'function' && window.__rtc.latest().remoteDescription !== null"
        " && connectionAttempt?.stage === 'remote_description'",
        "the attempt still applying its answer",
    )
    _freeze(app)
    _the_peer_connects(app)
    _type(app)

    _advance(app, _GRACE_MS)
    in_flight = (
        app.page.evaluate("() => connectionAttempt !== null"),
        _recovering(app),
    )
    app.page.evaluate("() => window.__releaseAnswer()")
    _until(app, "() => connectionAttempt === null", "the attempt to settle")
    _until(app, "() => Reconnect.recovering", "a recovery once the attempt had settled")

    assert in_flight == (True, (False, 0)), "the attempt in flight was interrupted"
    assert _recovering(app) == (True, 1)
    assert len(app.offers) == 1


@_V62
def test_a_typed_message_on_a_peer_that_fails_while_connecting_is_recovered_and_bounded(
    client: AppHarness,
) -> None:
    """A message waiting on a connecting peer is bounded by that peer's own failure.

    Chromium 149 fails a peer whose candidates never answer 15.0 s after it
    began connecting (measured 2026-11-25); the handler then starts the
    recovery, which this pins: one replacement, then `failed`.
    """
    app = client
    _a_fresh_conversation_on_a_frozen_clock(app)
    app.drive("connecting")
    _type(app)
    _advance(app, 60_000)
    waited = (app.page.evaluate("() => window.__rtc.peers.length"), _recovering(app))

    app.drive("failed")
    _advance(app, _RETRY_MS[1])
    _until(app, "() => window.__rtc.peers.length === 2", "the recovery's replacement")
    _until(
        app, "() => connectionAttempt === null", "the replacement's attempt to settle"
    )
    _let_the_recovery_run(app, _the_peer_connects(app), rounds=3)
    _advance(app, _BUDGET_MS)

    assert waited == (1, (False, 0)), (
        "a peer still connecting was replaced under the message"
    )
    assert (len(app.offers), app.page.evaluate("() => window.__rtc.peers.length")) == (
        2,
        2,
    )
    assert app.transport == "failed"


@pytest.mark.parametrize("again", ["typed"])
def test_a_message_after_a_failure_gets_a_whole_bounded_recovery_of_its_own(
    app: AppHarness, again: str
) -> None:
    """RED at c5fd2ef: the recovery stayed given up, so the next peer's dead channel
    was never replaced and the status said `connecting` for good.

    Window: one cycle after the second message, then a minute. Mutation: do
    not start a given-up recovery over for a message -> RED, three offers and
    no second failure.
    """
    _a_fresh_conversation(app)
    _freeze(app)
    connected_at = _typed_on_the_connected_peer(app)
    _let_the_recovery_run(app, connected_at, rounds=1)
    _advance(app, _BUDGET_MS)
    first = (app.transport, len(_failed_at(app)), len(app.offers))

    _type_again(app)
    _until(app, "() => window.__rtc.peers.length === 3", "the message's own attempt")
    _until(app, "() => connectionAttempt === null", "that attempt to settle")
    _let_the_recovery_run(app, _the_peer_connects(app), rounds=1)
    _advance(app, _BUDGET_MS)
    app.page.clock.fast_forward(60_000)
    _until(
        app, "() => connectionAttempt === null", "nothing left in flight a minute on"
    )

    assert first == ("failed", 1, 2)
    assert (app.transport, len(_failed_at(app)), len(app.offers)) == ("failed", 2, 4)
    assert app.banner_visible


def _type_again(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:text-submit", { detail: { text: "otra" } }),
        )"""
    )


def test_a_message_during_a_recovery_does_not_replace_its_peer_or_extend_its_budget(
    app: AppHarness,
) -> None:
    """The recovery's own replacement is connected, dead and past its grace; I type again.

    Mutation: let a message replace the peer a running recovery is waiting on
    -> RED, a third offer and a later failure.
    """
    _a_fresh_conversation_on_a_frozen_clock(app)
    connected_at = _typed_on_the_connected_peer(app)
    _let_the_recovery_run(app, connected_at, rounds=1)
    _advance(app, _GRACE_MS + 1000)
    recovering = _recovering(app)[0]

    _type_again(app)
    _advance(app, _RETRY_MS[1] + 1000)
    _until(app, "() => connectionAttempt === null", "no attempt left in flight")
    offers = len(app.offers)
    _advance(app, _BUDGET_MS)

    assert (recovering, offers) == (True, 2)
    (failed_at,) = _failed_at(app)
    assert failed_at - connected_at <= _GRACE_MS + _RETRY_MS[1] + _BUDGET_MS
    assert len(app.offers) == 2


def test_a_channel_that_closes_inside_the_retry_slot_is_still_replaced(
    app: AppHarness,
) -> None:
    """RED at c5fd2ef: the slot's retry returned on a closed channel and no attempt was made.

    Mutation: retry only a channel still connecting -> RED, one offer.
    """
    _a_fresh_conversation_on_a_frozen_clock(app)
    _typed_on_the_connected_peer(app)
    _advance(app, _GRACE_MS)
    scheduled = _recovering(app)

    app.close_channel()
    _advance(app, _RETRY_MS[1])

    assert scheduled == (True, 1)
    _until(app, "() => window.__rtc.peers.length === 2", "the retry's replacement")
    assert len(app.offers) == 2


_LEAVING = {
    "another conversation": "() => document.dispatchEvent(new CustomEvent("
    "'therapy:session-open', { detail: { sessionId: 'another-session' } }))",
    "ending this one": "() => document.dispatchEvent(new CustomEvent('therapy:session-end-live'))",
}


@pytest.mark.parametrize("leaving", list(_LEAVING))
def test_a_grace_that_ends_during_my_hang_up_does_not_restart_what_i_am_leaving(
    app: AppHarness, leaving: str
) -> None:
    """The hang-up POST is still out when the grace ends.

    Mutation: let the grace recover a peer marked as left on purpose -> RED, a
    recovery and a second offer for the conversation being left.
    """
    _a_fresh_conversation_on_a_frozen_clock(app)
    _typed_on_the_connected_peer(app)
    app.hang("/api/voice/disconnect")

    app.page.evaluate(_LEAVING[leaving])
    _until(app, "() => disconnectAttempt !== null", "the hang-up on its way")
    leaving_state = app.page.evaluate(
        "() => [pc !== null, channel?.readyState ?? null]"
    )
    _advance(app, _GRACE_MS + _RETRY_MS[1] + 1000)

    assert leaving_state == [True, "connecting"], "the peer was gone before the grace"
    assert _recovering(app) == (False, 0)
    assert len(app.offers) == 1, app.offers


def _warm_voice_input(app: AppHarness) -> None:
    assert app.page.evaluate("() => startVoiceInput()")
    app.page.wait_for_function("() => voiceCaptureWasLive", timeout=8000)


def _a_v62_turn_held_and_released_while_connecting(app: AppHarness) -> None:
    """v62: press, speak, release while the new conversation's peer is still connecting.

    Captured on the running clock, before the test freezes it. Nothing names the conversation
    yet, so the released turn waits for its channel; there is no outbox call to hold back.
    """
    _a_fresh_conversation(app)
    app.drive("connecting")
    _pointer(app, "pointerdown")
    app.page.wait_for_function(_QUEUED, arg="begin", timeout=8000)
    wait_until_heard(app)
    app.page.wait_for_timeout(300)  # the message being spoken
    _pointer(app, "pointerup")
    app.page.wait_for_function("() => hasNativeReleasedTurn()", timeout=8000)
    _freeze(app)


@_V62
def test_a_v62_held_turn_goes_out_on_the_channel_it_waited_for(
    client: AppHarness,
) -> None:
    """The held turn waits for its peer and channel, then goes out there once the channel names
    the conversation; nothing asks the server for another conversation."""
    app = client
    _a_v62_turn_held_and_released_while_connecting(app)
    connected_at = _the_first_peer_connects_before_its_channel(app)
    app.open_channel()
    app.receive(
        {
            "type": "session",
            "session_id": "named-by-the-channel",
            "turns": [],
            "resumed": False,
        }
    )
    _advance(app, 1000)
    carried = _first_peer_carried(app, "audio_turn")
    _advance(app, _GRACE_MS + _RETRY_MS[1] + 1000 - (_now(app) - connected_at))
    _until(app, "() => connectionAttempt === null", "no attempt left in flight")
    assert carried, "the held turn is not on the channel it waited for"
    assert app.offers[1:] == [], f"a second conversation was asked for: {app.offers}"


@_V62
def test_a_v62_held_turn_on_channels_that_never_open_gets_one_bounded_recovery_and_is_kept(
    client: AppHarness,
) -> None:
    """A released turn waiting on a channel that never opens starts the same bounded recovery a
    typed message does: one replacement peer, then the visible failure, and the turn is kept and
    sent by the outbox, never a silent wait."""
    app = client
    deliveries = _watch_the_outbox(app)
    _a_v62_turn_held_and_released_while_connecting(app)
    connected_at = _the_first_peer_connects_before_its_channel(app)
    _let_the_recovery_run(app, connected_at, rounds=6)
    _advance(app, _BUDGET_MS)
    failed_at = _failed_at(app)
    app.page.clock.fast_forward(60_000)
    _until(
        app, "() => connectionAttempt === null", "nothing left in flight a minute on"
    )
    assert (len(app.offers), app.page.evaluate("() => window.__rtc.peers.length")) == (
        2,
        2,
    ), f"not one bounded recovery: {app.offers}"
    assert app.transport == "failed", (
        "the dead channel never became a failure I can see"
    )
    assert app.banner_visible
    assert len(failed_at) == 1
    _sent_to_a_conversation_of_its_own(app, deliveries)


@_V62
def test_a_v62_turn_released_after_its_peer_connected_gets_the_same_bounded_recovery(
    client: AppHarness,
) -> None:
    """The peer connected with its channel still closed, then the owner held and released: the
    turn starts the grace-bounded recovery itself, as a typed message does, and is kept and sent
    by the outbox when that recovery fails."""
    app = client
    deliveries = _watch_the_outbox(app)
    _a_fresh_conversation(app)
    connected_at = _the_first_peer_connects_before_its_channel(app)
    _pointer(app, "pointerdown")
    app.page.wait_for_function(_QUEUED, arg="begin", timeout=8000)
    wait_until_heard(app)
    app.page.wait_for_timeout(300)  # the message being spoken
    _pointer(app, "pointerup")
    app.page.wait_for_function("() => hasNativeReleasedTurn()", timeout=8000)
    _freeze(app)
    _let_the_recovery_run(app, connected_at, rounds=6)
    _advance(app, _BUDGET_MS)
    app.page.clock.fast_forward(60_000)
    _until(
        app, "() => connectionAttempt === null", "nothing left in flight a minute on"
    )
    assert (len(app.offers), app.page.evaluate("() => window.__rtc.peers.length")) == (
        2,
        2,
    ), f"not one bounded recovery: {app.offers}"
    assert app.transport == "failed", (
        "the dead channel never became a failure I can see"
    )
    _sent_to_a_conversation_of_its_own(app, deliveries)


@_V62
def test_a_v62_held_turn_goes_out_on_the_peer_that_replaced_a_dead_one(
    client: AppHarness,
) -> None:
    """The first peer's channel never opens; the bounded recovery's replacement opens and names
    the conversation, and the held turn goes out there: one replacement, nothing lost."""
    app = client
    _a_v62_turn_held_and_released_while_connecting(app)
    connected_at = _the_first_peer_connects_before_its_channel(app)
    _advance(app, max(0, connected_at + _GRACE_MS - _now(app)))
    _until(app, "() => connectionAttempt === null", "the grace's attempt to settle")
    _advance(app, _RETRY_MS[1])
    _until(
        app,
        "() => window.__rtc.peers.length === 2 && connectionAttempt === null",
        "the replacement peer",
    )
    app.drive("connected")
    app.open_channel()
    app.receive(
        {
            "type": "session",
            "session_id": "named-by-the-channel",
            "turns": [],
            "resumed": False,
        }
    )
    _advance(app, 1000)
    _until(
        app,
        """() => (window.__rtc.peers[1].channels || []).flatMap((c) => c.sent).map((raw) => JSON.parse(raw))
            .some((m) => m.type === 'audio_turn' && m.phase === 'end')""",
        "the held turn on the replacement's channel",
    )
    assert len(app.offers) == 2, f"more than one replacement: {app.offers}"
    assert app.page.evaluate("() => captureRecoveryStore.items().length") == 0, (
        "the delivered turn was also kept"
    )


_HIDE = """() => {
    Object.defineProperty(document, "hidden", {configurable: true, value: true});
    Object.defineProperty(document, "visibilityState", {configurable: true, value: "hidden"});
    document.dispatchEvent(new Event("visibilitychange"));
    window.dispatchEvent(new Event("pagehide"));
}"""


@_V62
def test_a_v62_page_hidden_with_a_turn_on_a_dead_channel_starts_no_recovery(
    client: AppHarness,
) -> None:
    """The page waits for the released turn's cut before it disconnects; its grace ends inside
    that wait and must not start a reconnect for a page the owner left."""
    app = client
    _a_v62_turn_held_and_released_while_connecting(app)
    _the_first_peer_connects_before_its_channel(app)
    app.page.evaluate(_HIDE)
    recovering: list[bool] = []
    for _ in range(60):
        _advance(app, 250)
        recovering.append(
            app.page.evaluate(
                "() => Reconnect.recovering || connectionAttempt !== null"
            )
        )
    assert not any(recovering), "the hidden page started a recovery"
    assert len(app.offers) == 1, app.offers


@_V62
def test_a_v62_held_turn_after_a_failure_gets_a_whole_bounded_recovery_of_its_own(
    client: AppHarness,
) -> None:
    """A typed message's recovery failed; the owner then holds and releases a voice turn. That
    release starts one whole bounded recovery again, as a typed message does."""
    app = client
    _a_fresh_conversation(app)
    _freeze(app)
    connected_at = _typed_on_the_connected_peer(app)
    _let_the_recovery_run(app, connected_at, rounds=1)
    _advance(app, _BUDGET_MS)
    first = (app.transport, len(_failed_at(app)), len(app.offers))

    app.page.clock.resume()
    # The transport timers advanced by seconds. The capture worker and audio device
    # still run on real time, so put page gesture timestamps back on that clock.
    app.page.evaluate("() => { window.performance = window.__pwClock.builtins.performance; }")
    _warm_voice_input(app)
    _pointer(app, "pointerdown")
    wait_until_heard(app)
    app.page.wait_for_timeout(600)
    _pointer(app, "pointerup")
    app.page.wait_for_function("() => hasNativeReleasedTurn()", timeout=8000)
    _freeze(app)
    _until(app, "() => window.__rtc.peers.length === 3", "the held turn's own attempt")
    _until(app, "() => connectionAttempt === null", "that attempt to settle")
    _let_the_recovery_run(app, _the_peer_connects(app), rounds=1)
    _advance(app, _BUDGET_MS)
    app.page.clock.fast_forward(60_000)
    _until(
        app, "() => connectionAttempt === null", "nothing left in flight a minute on"
    )

    assert first == ("failed", 1, 2)
    assert (app.transport, len(_failed_at(app)), len(app.offers)) == ("failed", 2, 4)
    assert app.banner_visible


@_V62
def test_a_v62_channel_that_opened_before_its_peer_connected_is_not_given_a_grace(
    client: AppHarness,
) -> None:
    """The order a real peer can report: the channel opens, then `connected`. The held turn went
    out on the open channel and waits for its acknowledgement; the connect arms no grace."""
    app = client
    _a_fresh_conversation(app)
    app.drive("connecting")
    app.open_channel()
    app.receive(
        {
            "type": "session",
            "session_id": "named-by-the-channel",
            "turns": [],
            "resumed": False,
        }
    )
    _warm_voice_input(app)
    _pointer(app, "pointerdown")
    wait_until_heard(app)
    app.page.wait_for_timeout(400)
    _pointer(app, "pointerup")
    app.page.wait_for_function(_QUEUED, arg="end", timeout=8000)
    _freeze(app)
    carried = _first_peer_carried(app, "audio_turn")
    unacknowledged = app.page.evaluate("() => audioTurnOutbox.size")

    connected_at = _the_peer_connects(app)
    _advance(app, _GRACE_MS + _RETRY_MS[1] + 1000 - (_now(app) - connected_at))
    _until(app, "() => connectionAttempt === null", "no attempt left in flight")

    assert (carried, unacknowledged) == (True, 1)
    assert (len(app.offers), _recovering(app)) == (1, (False, 0)), app.offers


def _released_while_connecting_then_the_channel_opens(app: AppHarness) -> int:
    _a_v62_turn_held_and_released_while_connecting(app)
    connected_at = _the_first_peer_connects_before_its_channel(app)
    app.open_channel()
    app.receive({"type": "control_ready"})
    return connected_at


def _released_on_an_open_channel_not_yet_named(app: AppHarness) -> int:
    _a_fresh_conversation(app)
    app.drive("connected")
    connected_at = _now(app)
    app.open_channel()
    app.receive({"type": "control_ready"})
    _pointer(app, "pointerdown")
    app.page.wait_for_function(_QUEUED, arg="begin", timeout=8000)
    wait_until_heard(app)
    app.page.wait_for_timeout(300)  # the message being spoken
    _pointer(app, "pointerup")
    app.page.wait_for_function("() => hasNativeReleasedTurn()", timeout=8000)
    _freeze(app)
    return connected_at


@_V62
@pytest.mark.parametrize(
    "act",
    [
        _released_while_connecting_then_the_channel_opens,
        _released_on_an_open_channel_not_yet_named,
    ],
    ids=["released_then_opened", "opened_then_released"],
)
@pytest.mark.parametrize(
    "replacement_opens_first",
    [False, True],
    ids=["connects_then_opens", "opens_then_connects"],
)
def test_a_v62_open_channel_whose_conversation_is_never_named_ends_in_one_bounded_recovery(
    client: AppHarness, act: Callable[[AppHarness], int], replacement_opens_first: bool
) -> None:
    """The channel opens but its `session` frame never comes, so the released turn cannot go
    out: the same grace, the same bounded recovery and the same visible failure as a channel
    that never opens, and the turn is kept and sent by the outbox."""
    app = client
    deliveries = _watch_the_outbox(app)
    connected_at = act(app)
    connected = 1
    for _ in range(6):
        _advance(app, max(0, connected_at + _GRACE_MS - _now(app)))
        _until(app, "() => connectionAttempt === null", "the grace's attempt to settle")
        _advance(app, _RETRY_MS[1])
        _until(app, "() => connectionAttempt === null", "the retry's attempt to settle")
        peers = int(app.page.evaluate("() => window.__rtc.peers.length"))
        if peers > connected:
            connected = peers
            if replacement_opens_first:
                app.open_channel()
                app.receive({"type": "control_ready"})
            _the_peer_connects(app)
            if not replacement_opens_first:
                app.open_channel()
                app.receive({"type": "control_ready"})
        connected_at = _now(app)
    _advance(app, _BUDGET_MS)
    failed_at = _failed_at(app)
    app.page.clock.fast_forward(60_000)
    _until(
        app, "() => connectionAttempt === null", "nothing left in flight a minute on"
    )
    assert (len(app.offers), app.page.evaluate("() => window.__rtc.peers.length")) == (
        2,
        2,
    ), f"not one bounded recovery: {app.offers}"
    assert app.transport == "failed", (
        "an unnamed channel never became a failure I can see"
    )
    assert app.banner_visible
    assert len(failed_at) == 1
    _sent_to_a_conversation_of_its_own(app, deliveries)


@_V62
def test_a_v62_turn_waiting_for_its_name_goes_out_once_the_replacement_names_it(
    client: AppHarness,
) -> None:
    """The first channel opens unnamed; the recovery's replacement opens and names the
    conversation: the recovery ends there, the turn goes out and nothing fails."""
    app = client
    connected_at = _released_while_connecting_then_the_channel_opens(app)
    _advance(app, max(0, connected_at + _GRACE_MS - _now(app)))
    _until(app, "() => connectionAttempt === null", "the grace's attempt to settle")
    _advance(app, _RETRY_MS[1])
    _until(
        app,
        "() => window.__rtc.peers.length === 2 && connectionAttempt === null",
        "the replacement peer",
    )
    _the_peer_connects(app)
    app.open_channel()
    app.receive({"type": "control_ready"})
    app.receive(
        {
            "type": "session",
            "session_id": "named-by-the-channel",
            "turns": [],
            "resumed": False,
        }
    )
    _advance(app, 1000)
    _until(
        app,
        """() => (window.__rtc.peers[1].channels || []).flatMap((c) => c.sent).map((raw) => JSON.parse(raw))
            .some((m) => m.type === 'audio_turn' && m.phase === 'end')""",
        "the held turn on the replacement's channel",
    )
    recovering = _recovering(app)
    _advance(app, _BUDGET_MS)
    assert recovering == (False, 0), "the recovery outlived the named replacement"
    assert app.transport != "failed"
    assert len(app.offers) == 2, app.offers
