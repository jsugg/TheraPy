"""The client times its own wait for a reply, and times it off the audio.

The server measures this too, and it cannot measure it honestly: its stamp
lands three processors and a whole transport before the peer, so it excludes
the relay, the jitter buffer and playback. That makes `therapy_turn_ttfa_seconds`
a lower bound on the wait rather than the wait, and the audit report's D.1
names the gap: *"how long after I let go of the button did I actually hear
something?"* is the only form of the question the owner asks, and nothing was
answering it.

Three things have to hold for the answer to be worth having, and the first two
pull in opposite directions:

* **A reply that arrives is measured, and measured from the release.** Not from
  the message announcing the reply — that travels the data channel while the
  audio travels the media track, and the gap between them is precisely the part
  the server already cannot see.
* **A reply that never arrives is not measured at all.** The slowest waits are
  the ones that time out, so recording a timeout as a duration would mean the
  app getting worse makes the histogram look better. It is counted as an event
  and contributes no observation.
* **A turn that dies before a reply is counted too.** Otherwise the two above
  sum to the turns that survived long enough to be measured, and the ratio
  between them says nothing about the turns that did not.

The fake peer carries a real oscillator through a gain node, so the track is
genuinely audible and genuinely silent before it is — a stub stream would leave
the client's analyser reading silence forever and both tests would pass for the
wrong reason.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Response

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

# Nothing in the client flushes telemetry until a batch fills or the page is
# hidden, so a single event would sit in the queue for the length of the test.
# The pump is the test's own, never the client's behaviour under test: it only
# decides *when* what was recorded is posted, never what was recorded.
_FLUSH_PUMP = "() => { window.__pump = setInterval(() => void telemetry.flush(), 50); }"


def _ttfa_was_posted(response: Response) -> bool:
    """The *response*, not the request, and the difference is load-bearing.

    The harness records a posted body inside its route handler, which runs
    after the request event fires. Waiting on the request therefore returns
    before the body is readable, and the assertions below then run against a
    batch the harness has not stored yet — green code failing on the clock.
    """
    request = response.request
    return "/api/telemetry/client" in request.url and "client_ttfa" in (
        request.post_data or ""
    )


def _a_connected_conversation_with_the_replys_track(app: AppHarness) -> None:
    """Live peer, open channel, and the reply's track arrived and silent.

    Silent is the point: that is what an idle connection sounds like, and it is
    the state the client has to be able to tell apart from a reply.
    """
    app.start_conversation()
    app.drive("connected")
    app.open_channel()
    app.page.evaluate("() => window.__rtc.deliverReplyTrack()")
    app.page.evaluate(_FLUSH_PUMP)


def _release_a_recorded_turn(app: AppHarness) -> None:
    """The owner lets go of the button, with something recorded.

    Driven through `Turn` rather than the dock's pointer events because what is
    under test is the measurement, not the gesture: `endCapture` is the single
    transition every release path in `app.js` funnels into, and the dock's own
    handling of a press is pinned by its own tests.
    """
    app.page.evaluate("() => window.Turn.endCapture()")


def _ttfa_events(app: AppHarness) -> list[dict[str, object]]:
    return [
        event for event in app.telemetry_events if event.get("name") == "client_ttfa"
    ]


def test_a_reply_i_heard_is_reported_with_how_long_i_waited_for_it(
    app: AppHarness,
) -> None:
    """The clock starts at the release and stops at the first sound."""
    _a_connected_conversation_with_the_replys_track(app)
    _release_a_recorded_turn(app)

    # Not a sync wait — nothing is being waited *for*. It is the window in
    # which the absence below is asserted, and it has to be several poll
    # intervals wide or "nothing was reported yet" would mean only that the
    # first poll had not run. If silence counted as a reply, every turn would
    # report about one poll interval and this measurement would be of
    # `TTFA_POLL_MS` rather than of the wait.
    app.page.wait_for_timeout(400)
    assert _ttfa_events(app) == [], "silence between turns was read as a reply"

    with app.page.expect_response(_ttfa_was_posted, timeout=8000):
        app.page.evaluate("() => window.__rtc.speak()")

    heard = _ttfa_events(app)
    assert len(heard) == 1, f"expected one client_ttfa event, got {heard}"
    assert heard[0]["outcome"] == "success"
    waited = heard[0].get("duration_ms")
    assert isinstance(waited, int | float), (
        f"a heard reply carries no duration: {heard}"
    )
    # It sat through the 400 ms of silence above and cannot have taken the whole
    # budget. The point of asserting both ends is that this is a measured
    # interval rather than a constant, which either bound alone would admit.
    assert 400 <= waited < 120000, f"implausible measured wait: {waited} ms"


def test_a_reply_i_never_heard_is_counted_but_never_timed(
    app: AppHarness,
) -> None:
    """A wait that ran out is a failure to report, not a latency to record.

    The inverse of the test above, and the one that matters more: it is what
    stops the histogram improving every time the app stops answering at all.
    """
    _a_connected_conversation_with_the_replys_track(app)

    # The track stays silent; nothing is ever spoken on it. The wait is started
    # already spent, which reaches past the module's own surface deliberately:
    # the alternative is a two-minute test, and a cutoff short enough to sit
    # through would not be the cutoff that ships.
    with app.page.expect_response(_ttfa_was_posted, timeout=8000):
        app.page.evaluate(
            """() => {
                window.Turn.endCapture();
                ttfaStartedAt = performance.now() - TTFA_STOP_LISTENING_AFTER_MS;
            }"""
        )

    timed_out = _ttfa_events(app)
    assert len(timed_out) == 1, f"expected one client_ttfa event, got {timed_out}"
    assert timed_out[0]["outcome"] == "timeout"
    assert "duration_ms" not in timed_out[0], (
        "a reply that was never heard was recorded as a latency measurement; "
        "the slowest waits are the ones that time out, so this makes the "
        f"histogram improve as the app gets worse: {timed_out}"
    )


def test_a_turn_that_dies_mid_wait_is_reported_rather_than_forgotten(
    app: AppHarness,
) -> None:
    """A wait cut short by the turn failing is still a wait that happened.

    The third way a wait can end, and for a while the only one that reported
    nothing at all. That silence is what makes the other two unreadable: with
    only `success` and `timeout` ever emitted, they sum to the turns that lived
    long enough to be measured, so a release that broke every second turn
    outright would leave both counts and their ratio exactly where they were.
    The turns being dropped were the failures.
    """
    _a_connected_conversation_with_the_replys_track(app)

    # The turn is answered by the server saying it could not answer it, which
    # is the real path here: `report` only accepts `failed` while a turn is in
    # flight, so this is the same transition a rejected utterance produces.
    with app.page.expect_response(_ttfa_was_posted, timeout=8000):
        app.page.evaluate(
            """() => {
                window.Turn.endCapture();
                window.Turn.report("failed", "transcription_failed");
            }"""
        )

    abandoned = _ttfa_events(app)
    assert len(abandoned) == 1, f"expected one client_ttfa event, got {abandoned}"
    assert abandoned[0]["outcome"] == "failed"
    assert "duration_ms" not in abandoned[0], (
        "a turn that died before anything was heard was recorded as a latency "
        f"measurement of a reply that never came: {abandoned}"
    )
