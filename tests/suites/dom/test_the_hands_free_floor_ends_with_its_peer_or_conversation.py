"""The owner's hands-free floor (`user_speaking`) and the reply it silences belong to one
peer and one conversation: a dropped peer leaves no reply muted and no stale reply clock,
a switched conversation hears the old turn end (`lifecycle`) and never its id or
heartbeat, and an onset that is not admitted after all takes its floor back.
"""

from __future__ import annotations

import json
from typing import Final, cast

import pytest

from tests.suites.dom.harness import LANE_CAPTURE_KIND, AppHarness
from tests.suites.dom.ramp_microphone import WAIT_MS, go_live

pytestmark = pytest.mark.dom

HEARTBEAT_MS: Final = 2000


def _floor(app: AppHarness) -> dict[str, object]:
    return cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => ({speaking: userSpeaking?.turnId ?? null, silenced: silencingTurnId !== null,
              muted: botAudio.muted, volume: botAudio.volume, startedAt: liveReplyStartedAt})"""
        ),
    )


def _user_speaking(app: AppHarness) -> list[dict[str, object]]:
    return [m for m in app.sent_on_every_peer() if m.get("type") == "user_speaking"]


def _live(app: AppHarness) -> None:
    """Live, the owner's onsets driven directly: the fake device's own sound would
    open hands-free turns of its own."""
    go_live(app, LANE_CAPTURE_KIND)


def test_a_dropped_peer_leaves_no_reply_muted(app: AppHarness) -> None:
    """Reddening values: the ducked reply's volume raised before it is muted;
    `liveReplyStartedAt` kept past the drop, so the next onset
    mutes a reply that is not playing and the next reply (`presence: speaking`) is
    never restored while the owner speaks; `botAudio.muted` left true by the drop."""
    _live(app)
    app.receive({"type": "presence", "state": "speaking"})
    # Layer 1's duck: the reply was playing quieter, and must not swell before it mutes.
    swelled = app.page.evaluate(
        """() => {
          botAudio.volume = 0.3;
          const volume = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, "volume");
          const swelled = [];
          Object.defineProperty(botAudio, "volume", {configurable: true,
            get() { return volume.get.call(this); },
            set(v) { if (v > volume.get.call(this) && !this.muted) swelled.push(v); volume.set.call(this, v); }});
          userSpeakingBegan('turn-a');
          delete botAudio.volume;
          return swelled;
        }"""
    )
    during = _floor(app)
    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.drive("failed")
    app.page.wait_for_function(
        "(n) => window.__rtc.peers.length > n", arg=before, timeout=WAIT_MS
    )
    app.open_channel()
    app.drive("connected")
    dropped = _floor(app)
    app.page.evaluate("() => userSpeakingEnded('turn-a', 'endpoint')")
    app.page.evaluate("() => userSpeakingBegan('turn-b')")
    next_onset = _floor(app)
    app.receive({"type": "presence", "state": "speaking"})
    next_reply = _floor(app)
    evidence = json.dumps(
        {"swelled": swelled, "during": during, "dropped": dropped, "next_onset": next_onset,
         "next_reply": next_reply}
    )

    assert swelled == [], evidence
    assert during["muted"] is True, evidence
    assert dropped["startedAt"] is None, evidence
    assert dropped["muted"] is False, evidence
    assert next_onset["muted"] is False, evidence
    assert next_reply["muted"] is False, evidence


def test_switching_conversations_mid_speech_ends_the_floor(app: AppHarness) -> None:
    """Reddening values: no `user_speaking: false` (`lifecycle`) for the old turn on
    the old channel; the old `turn_id` (its reconnect heartbeat or its 2 s renewal) on
    the new conversation's channel; the old reply left silenced."""
    _live(app)
    app.receive({"type": "presence", "state": "speaking"})
    app.page.evaluate("() => userSpeakingBegan('turn-old')")
    old_channel = app.page.evaluate("() => window.__rtc.peers.length")
    app.page.evaluate("() => { void startConversation({newSession: true}); }")
    app.page.wait_for_function(
        "(n) => window.__rtc.peers.length > n", arg=old_channel, timeout=WAIT_MS
    )
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_timeout(HEARTBEAT_MS * 1.5)
    new_channel = cast(
        "list[dict[str, object]]",
        app.page.evaluate(
            """() => (window.__rtc.channel()?.sent || []).map((raw) => JSON.parse(raw))
              .filter((m) => m.type === "user_speaking")"""
        ),
    )
    speaking = _user_speaking(app)
    after = _floor(app)
    evidence = json.dumps({"speaking": speaking, "new_channel": new_channel, "after": after})

    ends = [m for m in speaking if m["turn_id"] == "turn-old" and m["active"] is False]
    assert [m["reason"] for m in ends] == ["lifecycle"], evidence
    assert [m for m in new_channel if m["turn_id"] == "turn-old"] == [], evidence
    assert after["speaking"] is None, evidence
    assert after["silenced"] is False, evidence


def test_an_onset_not_admitted_after_all_takes_its_floor_back(app: AppHarness) -> None:
    """Reddening values: `userSpeaking` still held (and renewed) or the reply still
    silenced after `admitNativeGesture` returns false because its graph was replaced
    while it waited for the microphone."""
    _live(app)
    app.receive({"type": "presence", "state": "speaking"})
    app.page.evaluate(
        """() => {
          window.__real = captureGraph;
          const graph = {source: null};
          captureGraph = graph;
          nativeRows.set("turn-c", {graph, owner: conversationOwnershipToken});
          window.__admitted = admitNativeGesture(graph, {id: "turn-c", mode: "hands-free"});
        }"""
    )
    waiting = _floor(app)
    admitted = app.page.evaluate(
        """async () => {
          captureGraph = window.__real;
          nativeRows.get("turn-c").micReady();
          return await window.__admitted;
        }"""
    )
    app.page.wait_for_timeout(HEARTBEAT_MS * 1.5)
    after = _floor(app)
    speaking = [m for m in _user_speaking(app) if m["turn_id"] == "turn-c"]
    evidence = json.dumps({"waiting": waiting, "after": after, "speaking": speaking})

    assert waiting["speaking"] == "turn-c", evidence
    assert waiting["muted"] is True, evidence
    assert admitted is False, evidence
    assert after["speaking"] is None, evidence
    assert after["silenced"] is False, evidence
    assert after["muted"] is False, evidence
    assert speaking[-1]["active"] is False, evidence
    assert speaking[-1]["reason"] == "cancelled", evidence
