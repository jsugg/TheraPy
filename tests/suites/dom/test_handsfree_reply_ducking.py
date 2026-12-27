"""Hands-free hears a reply the speaker plays: the capture worker is told while it plays, and a
candidate barge-in lowers the reply instead of cutting it until real speech confirms."""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

RECORD_METER_POLICY = """
(() => {
  const ids = new WeakMap();
  let next = 0;
  window.__meterPolicy = [];
  const post = Worker.prototype.postMessage;
  Worker.prototype.postMessage = function (message, transfer) {
    if (message?.type === "meter-policy") {
      if (!ids.has(this)) ids.set(this, ++next);
      window.__meterPolicy.push({worker: ids.get(this), ...message});
    }
    return post.call(this, message, transfer);
  };
  window.__workerId = worker => ids.get(worker) ?? null;
})();
"""


def _live(app: AppHarness) -> None:
    app.page.add_init_script(RECORD_METER_POLICY)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureGraph.worker instanceof Worker",
        timeout=8000,
    )


def _policies(app: AppHarness) -> list[dict[str, object]]:
    return app.page.evaluate(
        "() => __meterPolicy.filter(p => p.worker === __workerId(captureGraph.worker) && 'replyPlaying' in p)"
    )


def _volume(app: AppHarness, value: float) -> None:
    app.page.wait_for_function("(v) => botAudio.volume === v", arg=value, timeout=2000)


def _barge(app: AppHarness, active: bool) -> None:
    app.page.evaluate(
        """(active) => applyGraphEffect(captureGraph,
            {type: "detector", source: captureGraph.source?.id, edge: "barge-candidate", active})""",
        active,
    )


def test_a_silent_peer_does_not_turn_the_first_utterance_into_a_barge_in(
    app: AppHarness,
) -> None:
    _live(app)
    p = app.page
    p.evaluate("() => window.__rtc.deliverReplyTrack()")
    p.wait_for_function("() => !botAudio.paused && !botAudioIsAudible()")
    p.locator("#hands-free").click()
    p.wait_for_function("() => !pushToTalk && !botAudio.muted")
    p.locator("#speaker").evaluate("el => el.click()")
    p.locator("#speaker").evaluate("el => el.click()")
    p.wait_for_function("() => !botAudio.muted")
    _barge(app, True)
    p.wait_for_timeout(200)
    assert p.evaluate("() => botAudio.volume") == 1
    assert not _policies(app)[-1]["replyPlaying"]

    app.receive({"type": "presence", "state": "speaking"})
    p.wait_for_function("() => replyPlaying")
    _barge(app, True)
    _volume(app, 0.25)
    app.receive({"type": "presence", "state": "listening"})
    _volume(app, 1)


def test_the_worker_hears_when_a_reply_plays_and_a_candidate_ducks_it(
    app: AppHarness,
) -> None:
    _live(app)
    p = app.page
    assert p.evaluate("() => speakerOverride && !botAudio.muted")
    assert not any(policy["replyPlaying"] for policy in _policies(app))

    p.evaluate("() => { Turn.send(); Turn.report(Turn.STATES.ANSWERING); }")
    p.wait_for_function("() => replyPlaying === true")
    assert _policies(app)[-1] == {
        "worker": _policies(app)[-1]["worker"],
        "type": "meter-policy",
        "replyPlaying": True,
    }

    _barge(app, True)
    _volume(app, 0.25)
    assert p.evaluate(
        "() => !botAudio.muted && Turn.state === Turn.STATES.ANSWERING"
    ), "ducking cut the reply"
    _barge(app, False)
    _volume(app, 1)

    # A reply that ends while ducked is heard at full volume next time.
    _barge(app, True)
    _volume(app, 0.25)
    p.evaluate("() => Turn.complete()")
    p.wait_for_function("() => replyPlaying === false")
    _volume(app, 1)
    assert _policies(app)[-1]["replyPlaying"] is False

    # Nothing plays: a candidate cannot lower anything.
    _barge(app, True)
    p.wait_for_timeout(200)
    assert p.evaluate("() => botAudio.volume") == 1


def _onset(app: AppHarness) -> None:
    app.page.evaluate(
        """() => applyGraphEffect(captureGraph,
            {type: "detector", source: captureGraph.source?.id, edge: "onset", nativeUs: 0})"""
    )


def test_a_confirmed_barge_in_keeps_the_reply_lowered_until_it_ends(
    app: AppHarness,
) -> None:
    _live(app)
    p = app.page
    p.evaluate("() => { Turn.send(); Turn.report(Turn.STATES.ANSWERING); }")
    p.wait_for_function("() => replyPlaying === true")
    p.evaluate("""() => {
        window.__volumes = [];
        botAudio.addEventListener("volumechange", () => __volumes.push(botAudio.volume));
    }""")

    # The worker confirms onset, then retires the candidate it ducked for.
    _barge(app, True)
    _volume(app, 0.25)
    _onset(app)
    _barge(app, False)
    p.wait_for_timeout(300)
    assert p.evaluate("() => botAudio.volume") == 0.25, (
        "the reply swelled back over the barge-in"
    )
    assert max(p.evaluate("() => __volumes.slice(__volumes.indexOf(0.25))")) == 0.25

    p.evaluate("() => Turn.complete()")
    p.wait_for_function("() => replyPlaying === false")
    _volume(app, 1)

    # A candidate that never confirms is a false alarm: the next reply comes straight back up.
    p.evaluate("() => { Turn.send(); Turn.report(Turn.STATES.ANSWERING); }")
    p.wait_for_function("() => replyPlaying === true")
    _barge(app, True)
    _volume(app, 0.25)
    _barge(app, False)
    _volume(app, 1)


def test_a_muted_speaker_is_not_a_playing_reply(app: AppHarness) -> None:
    _live(app)
    p = app.page
    p.evaluate("() => { Turn.send(); Turn.report(Turn.STATES.ANSWERING); }")
    p.wait_for_function("() => replyPlaying === true")
    p.locator("#speaker").click()
    p.wait_for_function("() => botAudio.muted && replyPlaying === false")
    assert _policies(app)[-1]["replyPlaying"] is False
    p.locator("#speaker").click()
    p.wait_for_function("() => !botAudio.muted && replyPlaying === true")
    assert _policies(app)[-1]["replyPlaying"] is True
    # The owner paused the live reply: the speaker stays on, the reply is muted.
    p.evaluate("() => { pauseSilencesReply = true; applySpeaker(); }")
    p.wait_for_function(
        "() => speakerOverride && botAudio.muted && replyPlaying === false"
    )
    assert _policies(app)[-1]["replyPlaying"] is False


def test_a_graph_built_while_a_reply_plays_starts_with_it(app: AppHarness) -> None:
    _live(app)
    p = app.page
    p.evaluate("() => { Turn.send(); Turn.report(Turn.STATES.ANSWERING); }")
    p.wait_for_function("() => replyPlaying === true")
    seeded = p.evaluate(
        """() => {
            const graph = createTrackProcessorCaptureGraph();
            const id = __workerId(graph.worker);
            const policies = __meterPolicy.filter(p => p.worker === id);
            graph.close();
            return policies;
        }"""
    )
    assert any(policy.get("replyPlaying") is True for policy in seeded), seeded


def test_archived_playback_through_the_speaker_counts_as_a_playing_reply(
    app: AppHarness,
) -> None:
    _live(app)
    p = app.page
    p.evaluate("""() => {
        Object.defineProperty(Companion, "isPlaying", {configurable: true, value: () => window.__archived === true});
        window.__archived = true;
        document.dispatchEvent(new Event("play"));
    }""")
    p.wait_for_function("() => replyPlaying === true")
    p.evaluate(
        "() => { window.__archived = false; document.dispatchEvent(new Event('pause')); }"
    )
    p.wait_for_function("() => replyPlaying === false")


def test_live_speech_after_its_text_completed_is_still_a_playing_reply(
    app: AppHarness,
) -> None:
    _live(app)
    p = app.page
    p.evaluate("() => { Turn.send(); Turn.report(Turn.STATES.ANSWERING); }")
    app.receive({"type": "presence", "state": "speaking"})
    p.evaluate("() => Turn.complete()")
    p.wait_for_timeout(100)
    assert p.evaluate("() => replyPlaying") is True, (
        "the reply's text ending stopped guarding its audio"
    )
    app.receive({"type": "presence", "state": "listening"})
    p.wait_for_function("() => replyPlaying === false")
    assert _policies(app)[-1]["replyPlaying"] is False
