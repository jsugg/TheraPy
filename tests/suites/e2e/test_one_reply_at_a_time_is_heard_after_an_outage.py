"""One reply at a time is marked as playing, and it is the one that is heard.

Field, 2026-12-22, Android Chrome: two messages waited out a lost connection and each was
answered. Both replies then showed the pause sign and moved at once, and later one stood at
its end with the sign still on. The page took every reply it drew for the one the call was
saying, whenever the call's sound element was open, and an open call that says nothing is
always "playing".

Real server, real call, spoken replies of six seconds. Every 100 ms the page is asked which
replies are marked, and the sound itself which one is heard: the call's own stream through an
analyser, and the page's player.
"""

from __future__ import annotations

import os
import signal
from collections.abc import Iterator
from itertools import groupby
from typing import Any, Final, cast

import pytest
from playwright.sync_api import Playwright

from tests.suites.e2e.outage_server import OutageServer
from tests.suites.e2e.outage_speech import REPLY_S_ENV
from tests.suites.e2e.test_an_outage_is_repaired_quietly_and_loses_nothing import (
    _Conversation,  # pyright: ignore[reportPrivateUsage]
    _launch,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.e2e

_REPLY_S: Final = 6
#: A mark may lead or trail its sound by the call's own delay.
_LAG_S: Final = 1.5

_LISTEN_JS: Final = """() => {
  const log = window.__heard = [];
  const bot = document.getElementById("bot-audio");
  const context = new AudioContext();
  const samples = new Float32Array(2048);
  let stream = null, analyser = null;
  const live = () => {
    if (bot.srcObject !== stream) {
      stream = bot.srcObject;
      analyser = null;
      if (stream?.getAudioTracks().length) {
        analyser = context.createAnalyser();
        analyser.fftSize = 2048;
        context.createMediaStreamSource(stream).connect(analyser);
      }
    }
    if (!analyser || bot.paused || bot.muted || bot.volume === 0) return false;
    analyser.getFloatTimeDomainData(samples);
    return Math.sqrt(samples.reduce((sum, value) => sum + value * value, 0) / samples.length) > 0.005;
  };
  const stored = () => [...document.querySelectorAll("audio")].find(audio => audio !== bot
    && !audio.paused && !audio.ended && !audio.muted && audio.volume > 0 && audio.readyState > 2)?.currentSrc ?? null;
  setInterval(() => {
    const rows = [...document.querySelectorAll("#chat > .msg.assistant")];
    log.push({
      live: live(), stored: stored(),
      marked: rows.flatMap((row, index) =>
        row.querySelector("button.play-button")?.dataset.i18nAria === "pauseAudio" ? [index] : []),
      recorded: rows.map(row => row.dataset.audioUrl ? new URL(row.dataset.audioUrl, location.href).href : null),
    });
  }, 100);
}"""


@pytest.fixture
def conversation(playwright: Playwright, request: pytest.FixtureRequest) -> Iterator[_Conversation]:
    server = OutageServer(extra_env={REPLY_S_ENV: str(_REPLY_S), "THERAPY_REPLY_STREAMING": "on"})
    browser = _launch(playwright.chromium)
    context = browser.new_context(viewport={"width": 390, "height": 844}, permissions=["microphone"])
    try:
        server.start()
        held = _Conversation(context.new_page(), server, spoken_replies=True)
        yield held
        held.keep(cast(pytest.Item, request.node).name)  # pyright: ignore[reportUnknownMemberType]
    finally:
        context.close()
        browser.close()
        server.close()


def _opened_again(conversation: _Conversation) -> None:
    """A conversation with a reply in it, opened anew: the call has said nothing yet."""
    page = conversation.page
    conversation.say("before")
    conversation.wait_answered("before")
    conversation.tick(_REPLY_S * 1000 + 2000)
    page.reload()
    page.wait_for_function("() => typeof startConversation === 'function' && captureRuntime?.hydrated", timeout=90_000)
    page.evaluate("() => { void startConversation(); }")
    conversation.wait_connected(60)


def _two_messages_wait_out_a_frozen_voice_process(conversation: _Conversation) -> None:
    os.kill(conversation.server.worker_of_the_conversation(), signal.SIGSTOP)
    conversation.tick(500)
    conversation.say("during")
    conversation.say("later")


def _heard(conversation: _Conversation) -> list[dict[str, Any]]:
    return cast("list[dict[str, Any]]", conversation.page.evaluate("() => window.__heard"))


def _until_it_is_quiet(conversation: _Conversation) -> list[dict[str, Any]]:
    """Until both messages are answered and no sound has been heard for a whole reply."""
    for phrase in ("during", "later"):
        conversation.wait_answered(phrase)
    for _ in range(120):
        conversation.tick(1000)
        last = _heard(conversation)[-10 * (_REPLY_S + 2):]
        if not any(sample["live"] or sample["stored"] for sample in last):
            return _heard(conversation)
    raise AssertionError("the replies never ended")


def _story(samples: list[dict[str, Any]]) -> str:
    """What was heard and marked, and for how long."""
    parts: list[str] = []
    for (live, stored, marked), run in groupby(samples, lambda s: (s["live"], bool(s["stored"]), tuple(s["marked"]))):
        sound = " and ".join(name for name, on in (("the call", live), ("a stored reply", stored)) if on) or "silence"
        parts.append(f"{len(list(run)) / 10:g} s {sound}, marked {list(marked)}")
    return "; ".join(parts)


def _judge(samples: list[dict[str, Any]]) -> None:
    story = _story(samples)
    assert not [s for s in samples if len(s["marked"]) > 1], f"two replies marked as playing: {story}"
    assert not [s for s in samples if s["live"] and s["stored"]], f"two voices at once: {story}"
    for sample in samples:
        if sample["stored"] and sample["marked"]:
            assert sample["recorded"][sample["marked"][0]] == sample["stored"], f"the mark is on another reply: {story}"
    for wrong, run in groupby(samples, lambda s: bool(s["marked"]) != bool(s["live"] or s["stored"])):
        length = len(list(run)) / 10
        assert not wrong or length <= _LAG_S, f"for {length} s the marks and the sound disagreed: {story}"


def _said(samples: list[dict[str, Any]]) -> dict[int, float]:
    """How long each reply was marked while the call was heard."""
    said: dict[int, float] = {}
    for sample in samples:
        if sample["live"] and sample["marked"]:
            said[sample["marked"][0]] = said.get(sample["marked"][0], 0) + 0.1
    return {index: seconds for index, seconds in said.items() if seconds > _LAG_S}


def test_two_replies_said_one_after_the_other_are_marked_one_after_the_other(
    conversation: _Conversation,
) -> None:
    """The second one's sound is ready while the first is still being said. Mutation: mark a reply
    when its sound is ready -> RED, the mark leaves the one that is heard."""
    conversation.page.evaluate(_LISTEN_JS)
    _two_messages_wait_out_a_frozen_voice_process(conversation)

    samples = _until_it_is_quiet(conversation)

    _judge(samples)
    said = _said(samples)
    assert sorted(said) == [0, 1], f"marked while the call was heard: {said}: {_story(samples)}"
    assert all(abs(seconds - _REPLY_S) <= _LAG_S for seconds in said.values()), said


def test_an_open_call_that_says_nothing_marks_no_reply(conversation: _Conversation) -> None:
    """Mutation: take a reply that is drawn for the one being said -> RED, an old reply plays in
    silence as soon as the conversation is open."""
    _opened_again(conversation)
    conversation.page.evaluate(_LISTEN_JS)
    conversation.tick(3000)
    _two_messages_wait_out_a_frozen_voice_process(conversation)

    _judge(_until_it_is_quiet(conversation))


def test_a_stored_reply_makes_way_for_the_one_being_said(conversation: _Conversation) -> None:
    """I play a reply again, and the call begins to say the next one. Mutation: leave the stored
    one playing -> RED, two voices."""
    _opened_again(conversation)
    conversation.page.evaluate(_LISTEN_JS)
    conversation.say("during")
    conversation.page.locator("#chat > .msg.assistant").first.locator("button.play-button").click()
    conversation.wait_answered("during")
    conversation.tick((_REPLY_S + 3) * 1000)

    samples = _heard(conversation)
    _judge(samples)
    played = sum(bool(sample["stored"]) for sample in samples) / 10
    assert 0 < played < _REPLY_S - 0.5, f"the stored reply was not interrupted: {_story(samples)}"
    assert sum(sample["live"] for sample in samples) / 10 >= _REPLY_S - _LAG_S, _story(samples)
