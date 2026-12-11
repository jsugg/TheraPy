"""The connection had no model of itself, so nothing could be shown about it.

Connection health was kept in three places that had to be talked into agreeing:
two locals inside `connect()`, a boolean on the companion, and the text of the
status element, which a `MutationObserver` parsed back out to decide what the
avatar should look like. Presentation was the source of truth for state, so a
copy change was a state change and every translation was a variant of the machine.

That is why the symptoms were what they were. Loss was announced from one place
and withdrawn from another. A live peer with a dead data channel read as healthy.
A hung request had no state at all, so the page said "connecting…" indefinitely
while nothing was connecting. None of these were separate bugs.

What replaces it is one machine over three facts — peer state, channel state,
`navigator.onLine` — with presentation subscribing and never sourcing. These
tests pin that contract now that it exists.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

# How long a drop stays the app's problem before it becomes the owner's. Read
# back from the client rather than restated here, so moving it stays a one-line
# change in one place.
BUDGET = "() => window.Reconnect.BUDGET_MS / 1000"


def _live(app: AppHarness) -> None:
    """Take the client all the way to a conversation that is actually carrying."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def test_the_transport_names_its_own_state(app: AppHarness) -> None:
    """A pin: the transport can be asked for its own state.

    Every other test here is a statement about a named state. If state cannot
    be named it cannot be logged, counted, tested or shown, and the only way to
    find out what the connection was doing would be to read the screen and guess.
    """
    _live(app)

    assert app.transport == "connected"


@pytest.mark.fake_clock
def test_every_transport_state_has_exactly_one_visible_representation(
    app: AppHarness,
) -> None:
    """A pin: five states, each with a rendering the page can tell apart.

    Distinct renderings are the whole point of naming the states: "connecting",
    "reconnecting after a drop" and "gave up" are three different things to be
    told, and before the fix the first and third looked identical for two minutes.
    """
    seen: dict[str, object] = {}

    seen["idle"] = app.rendering
    app.screenshot("transport-idle")

    app.start_conversation()
    seen["connecting"] = app.rendering
    app.screenshot("transport-connecting")

    app.open_channel()
    app.drive("connected")
    seen["connected"] = app.rendering
    app.screenshot("transport-connected")

    app.drive("disconnected")
    seen["degraded"] = app.rendering
    app.screenshot("transport-degraded")

    app.drive("failed")
    app.exhaust_recovery()  # failing is where the app stops trying, not where it starts
    seen["failed"] = app.rendering
    app.screenshot("transport-failed")

    app.go_offline()
    seen["offline"] = app.rendering
    app.screenshot("transport-offline")

    distinct = {repr(rendering) for rendering in seen.values()}
    assert len(distinct) == len(seen), (
        f"states share a rendering, so the page cannot say which one it is in: {seen}"
    )


@pytest.mark.fake_clock
def test_the_same_state_looks_the_same_however_it_was_reached(app: AppHarness) -> None:
    """The inverse: one state, one rendering, no matter the route in.

    A peer that fails outright and a peer that drops and never comes back are
    the same situation for the person waiting. If the two paths render
    differently, the rendering is following the path rather than the state, and
    the machine is decorative.
    """
    _live(app)
    app.drive("failed")
    app.exhaust_recovery()
    outright = app.rendering

    # A fresh page rather than a second drop in the same one: the recovery just
    # spent is over, and reusing it would compare a failure to its own aftermath.
    app.reopen()
    _live(app)
    app.drive("disconnected")
    app.exhaust_recovery()
    by_expiry = app.rendering

    assert outright == by_expiry, (
        "the same failed transport renders two ways depending on how it got there"
    )


def test_no_state_is_derived_from_rendered_text(app: AppHarness) -> None:
    """A pin: presentation copy is not read back as state.

    `presenceFromStatus` matched on `"error:"`, `"connecting…"`, `"listening"`
    and `"resumed"`. Those are English strings in a trilingual app, which made
    every locale its own state machine, and it meant writing to a screen-reader
    live region silently changed what the connection was believed to be doing.

    The element is for announcing, and this test says so: whatever is written
    there, the transport must not move.
    """
    _live(app)
    before = app.rendering

    for text in ("error: everything is broken", "disconnected", "connecting…"):
        app.write_status(text)
        app.page.wait_for_timeout(50)  # a mutation observer would have run by now
        assert app.transport == "connected", (
            f"{text!r} in a live region moved the state"
        )

    assert app.rendering == before, (
        "copy written for a screen reader changed the display"
    )


def test_a_live_peer_with_a_dead_channel_is_not_a_healthy_connection(
    app: AppHarness,
) -> None:
    """A pin: a live peer with a dead channel is not a healthy connection.

    Audio and messages ride different paths. The channel can close while the
    peer stays `connected`, which is the shape of the outage where the owner
    keeps talking and is never answered — and before the fix the recovery branch
    cleared the banner on peer state alone, so the page insisted all was fine.
    """
    _live(app)
    app.close_channel()
    assert app.banner_visible, "a dead channel should already be an outage"

    app.drive("connected")

    assert app.banner_visible, (
        "the data channel is closed; nothing the owner types or says can arrive, "
        "and the page took the peer's word for it"
    )
    assert app.transport != "connected"


@pytest.mark.fake_clock
def test_a_brief_drop_is_not_announced_as_an_outage(app: AppHarness) -> None:
    """A peer drops on every consent refresh and Wi-Fi roam. Most come back.

    Announcing each one would train the owner to ignore the banner, which is
    worse than not having it. The wait belongs to the recovery, in one place,
    rather than to a timer local to a connection attempt.
    """
    _live(app)

    app.drive("disconnected")
    app.fast_forward(app.page.evaluate(BUDGET) - 1)

    assert app.transport == "degraded"
    assert not app.banner_visible, (
        "a drop the app was still recovering from was announced"
    )

    # The quiet-peer grace fires inside that window and its replacement's
    # answer restarts the recovery clock: the budget bounds one recovery
    # epoch, not the whole wait since the first drop (gate m36 — a spent
    # budget must not execute the connect it waited for). Cross the second
    # epoch too before expecting the announcement.
    app.fast_forward(2 * app.page.evaluate(BUDGET))

    assert app.transport == "failed"
    assert app.banner_visible, "a drop that outlasted the recovery was never announced"


@pytest.mark.fake_clock
def test_the_offer_request_gives_up_within_its_budget(app: AppHarness) -> None:
    """A pin: the offer request gives up within its budget.

    Every other wait here is bounded — ICE gathering, connection loss, the typed
    echo. The offer POST aborted only when a newer attempt superseded it, so a
    server that accepts and never answers was left to the browser's own default,
    minutes away. The page said "connecting…" for all of it.
    """
    app.hang("/api/offer")
    app.begin_conversation()

    app.fast_forward(30)

    assert app.transport != "connecting", (
        "the client is still waiting on a dead request"
    )

    # Giving up on the request is not giving up on the conversation; the outage
    # is announced once the retries that follow have run out too.
    app.exhaust_recovery()

    assert app.banner_visible


@pytest.mark.fake_clock
def test_a_wait_says_it_is_still_waiting_before_it_gives_up(app: AppHarness) -> None:
    """A pin: a wait says it is still waiting before it gives up.

    Shortening the wait without saying anything during it replaces a long lie
    with a short one. The state has to change on the way, or the only signal the
    owner gets is the failure.
    """
    app.hang("/api/offer")
    app.begin_conversation()
    opening = app.rendering

    app.fast_forward(5)

    assert app.transport == "connecting", "gave up while it should still be trying"
    assert app.rendering != opening, (
        "nothing on screen changed while the wait dragged on"
    )


@pytest.mark.fake_clock
def test_a_connection_that_succeeded_is_not_torn_down_by_its_own_budget(
    app: AppHarness,
) -> None:
    """The inverse, and the bug a bounded wait invites: a timer left armed.

    The budget exists to end a request that never answered. One that answered
    must be able to sit in a long conversation without its own deadline
    arriving to close it.
    """
    _live(app)

    app.fast_forward(600)

    assert app.transport == "connected", "a live conversation hit its connect deadline"
    assert not app.banner_visible


@pytest.mark.fake_clock
def test_a_failed_connection_offers_a_way_to_try_again(app: AppHarness) -> None:
    """A pin: a failed connection offers a way to try again.

    Before the fix a stuck transport only disabled the halo, which explained
    nothing and offered nothing — the owner's own workaround was to leave the
    conversation and come back. A failed state has to carry the action that
    leaves it.
    """
    app.hang("/api/offer")
    app.begin_conversation()
    app.fast_forward(30)
    app.exhaust_recovery()

    assert app.rendering["retry"] is True, "a failed transport offered no way out"

    app.hung.clear()
    app.page.locator("#transport-retry").click()

    app.page.wait_for_function("() => window.__rtc.peers.length > 1")
    assert app.transport != "failed", "the retry did not start a new attempt"


def test_an_app_that_has_not_connected_yet_is_not_an_outage(app: AppHarness) -> None:
    """A pin: an app that has not connected yet is not an outage.

    Before the fix, having no peer and having lost one derived to the same
    state, so a shell that had never tried to connect greeted the owner with
    "You're offline" and a microphone it had disabled. The device is online and
    nothing has gone wrong; the app simply has not started yet, which is not
    something to be told about, and certainly not by taking the halo away.
    """
    assert not app.banner_visible, "an outage was announced before anything was tried"
    assert not app.mic_disabled, "the halo was disabled before anything was tried"


def test_ending_a_conversation_is_not_an_outage_either(app: AppHarness) -> None:
    """The same state by the other route in, and the same obligation.

    A conversation the owner ended leaves no peer, exactly like one that never
    started. Being told the connection failed because you hung up is the
    version of this the owner would actually notice.
    """
    _live(app)
    app.page.evaluate("() => window.Transport.reset()")

    assert not app.banner_visible, "hanging up was announced as an outage"
    assert not app.mic_disabled


def test_being_genuinely_offline_is_still_announced(app: AppHarness) -> None:
    """The inverse: not every quiet transport is fine.

    Distinguishing "not started" from "lost" must not swallow the case the
    banner is for. Someone who opens the app on a plane needs to be told
    before they start talking to it, not after.
    """
    app.go_offline()

    assert app.transport == "offline"
    assert app.banner_visible, "a device with no network was told nothing"


@pytest.mark.fake_clock
def test_a_transport_that_gave_up_stops_announcing_that_it_is_connecting(
    app: AppHarness,
) -> None:
    """A pin: what a screen reader is told ends where the attempt ended.

    The banner, the presence label and the retry button all move when an
    attempt runs out of road. The live region does not: it was written once at
    the top of `connect()` and never again, so it goes on saying "connecting…"
    for the rest of the page's life.

    Sighted owners have four other things to read and never notice. Anyone
    listening to this app has only this element, and for them the app never
    stops trying — there is nothing to tell them the attempt is over, and
    nothing to suggest pressing the retry the rest of the page is showing.
    """
    app.hang("/api/offer")
    app.begin_conversation()
    assert app.announced["state"] == "connecting", (
        "the attempt was never announced as under way"
    )

    app.fast_forward(30)
    app.exhaust_recovery()

    assert app.transport == "failed"
    assert app.announced["state"] != "connecting", (
        "the app gave up and is still telling a screen reader it is connecting: "
        f"{app.announced}"
    )
