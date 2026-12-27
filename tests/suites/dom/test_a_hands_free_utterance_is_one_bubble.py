"""A hands-free utterance is one voice message from the moment it appears.

Hands-free sends speech in parts while the owner goes on. The page used to draw a bubble
for each part and join them only when the one reply to all of them arrived.

Real speech plays into the shipped worklet recorder and Silero opens and ends each part.
The recordings the page puts on the wire go through the store's own voice path, and the
real endpoints serve them back, the joined recording included. The visible user bubbles
are counted on every animation frame.
"""

from __future__ import annotations

import io
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

import numpy as np
import pytest
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.ramp_microphone import (
    go_live,
    hold,
    open_ramp_microphone,
    reconnect_mid_turn,
    release,
    speak_in_band,
    wire_turns,
)
from tests.suites.dom.test_a_turn_costs_the_page_only_what_changed import (
    SESSION,
    Backend,
    new_backend,
)
from tests.suites.dom.test_coalesced_user_voice_turns_merge_into_one_bubble import (
    _live_messages,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_handsfree_silero_vad import (
    _PLAYER,  # pyright: ignore[reportPrivateUsage]
    with_app_headers,
)

pytestmark = [pytest.mark.dom, pytest.mark.neural_vad, pytest.mark.realtime_audio]

_AUDIO: Final = Path(__file__).resolve().parents[2] / "data/audio"
CLIPS: Final = ("one_sentence_16k", "como-estas", "hola-alder")
WORDS: Final = ("I went to the lake", "and the water was cold", "but I stayed.")
WAIT_MS: Final = 20_000

#: Every frame from the first paint on: each visible user bubble, and the replies.
_FRAMES: Final = """
window.__frames = [];
(() => {
  const ids = new WeakMap();
  let next = 0;
  const seen = (node) => {
    if (!ids.has(node)) ids.set(node, ++next);
    const box = node.getBoundingClientRect();
    return {node: ids.get(node), top: Math.round(box.top), height: Math.round(box.height),
      turn: node.dataset.clientTurnId ?? null, status: node.dataset.voiceStatus ?? null,
      duration: node.querySelector(".voice-duration")?.textContent ?? null,
      dots: [...node.querySelectorAll(".voice-status-dots")].filter((d) => d.getClientRects().length).length};
  };
  const frame = () => {
    const chat = document.getElementById("chat");
    if (chat) {
      const visible = (selector) => [...chat.querySelectorAll(selector)]
        .filter((node) => node.getClientRects().length).map(seen);
      __frames.push({at: performance.now(), users: visible(".msg.user"),
        replies: visible(".msg.assistant").length});
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
})();
"""


#: The device's store opens after the conversation has been read, as on a slow phone.
_SLOW_STORE: Final = """(() => {
  const open = IDBFactory.prototype.open;
  const {set} = Object.getOwnPropertyDescriptor(IDBRequest.prototype, "onsuccess");
  IDBFactory.prototype.open = function (name, ...rest) {
    const request = Reflect.apply(open, this, [name, ...rest]);
    if (name === "therapy-voice-outbox") Object.defineProperty(request, "onsuccess", {
      set(handler) { set.call(request, (event) => setTimeout(() => handler.call(request, event), 400)); },
    });
    return request;
  };
})();"""


@pytest.fixture
def backend(data_dir: Path, clean_app_singletons: None) -> Iterator[Backend]:
    with new_backend(data_dir) as served:
        yield served


def _clip(name: str) -> list[int]:
    with wave.open(str(_AUDIO / f"{name}.wav")) as clip:
        assert clip.getframerate() == 16_000
        return np.frombuffer(clip.readframes(clip.getnframes()), "<i2").tolist()


@dataclass
class Voice:
    """The server's side of each recording: held, recognized, then answered."""

    app: AppHarness
    backend: Backend
    claims: dict[str, str] = field(default_factory=lambda: {})
    rows: dict[str, int] = field(default_factory=lambda: {})
    pcm: dict[str, bytes] = field(default_factory=lambda: {})

    def released(self, count: int) -> list[str]:
        """The turns whose `end` went out, in order, once there are `count`."""
        self.app.page.wait_for_function(
            """(count) => new Set(window.__rtc.peers.flatMap((peer) => peer.channels || [])
                .flatMap((channel) => channel.sent || []).map((raw) => JSON.parse(raw))
                .filter((m) => m.type === "audio_turn" && m.phase === "end").map((m) => m.turn_id)).size >= count""",
            arg=count, timeout=WAIT_MS,
        )
        return list(dict.fromkeys(
            cast(str, m["turn_id"]) for m in self.app.sent_on_every_peer()
            if m.get("type") == "audio_turn" and m.get("phase") == "end"
        ))

    def accept(self, turn_id: str) -> None:
        self.pcm[turn_id] = np.array(wire_turns(self.app)[turn_id], "<i2").tobytes()
        self.backend.store.accept_voice_intake(SESSION, turn_id, self.pcm[turn_id], 16_000)
        self.app.receive({"type": "audio_turn_ack", "turn_id": turn_id, "status": "accepted",
                          "acceptance": "durable_audio", "session_id": SESSION})

    def recognize(self, turn_id: str, words: str) -> dict[str, object]:
        message = self.hear(turn_id, words)
        self.app.receive(message)
        return message

    def hear(self, turn_id: str, words: str) -> dict[str, object]:
        store = self.backend.store
        [claim] = store.claim_pending_voice_intakes(
            SESSION, claimant="floor-hold", limit=1, allow_behind_claims=dict(self.claims),
        )
        assert claim.client_turn_id == turn_id
        assert claim.claim_token is not None
        self.claims[turn_id] = claim.claim_token
        self.rows[turn_id] = store.add_turn_once(
            SESSION, "user", "voice", "en", words, client_turn_id=turn_id,
            audio=self.pcm[turn_id], voice_intake_claim=claim.claim_token,
        ).turn_id
        return self._message(self.rows[turn_id], [turn_id])

    def answer(self, turn_ids: list[str], words: str) -> None:
        self.app.receive(self.reply(turn_ids, words))

    def reply(self, turn_ids: list[str], words: str) -> dict[str, object]:
        reply = self.backend.store.commit_voice_reply(
            SESSION, turn_ids, {turn: self.claims.pop(turn) for turn in turn_ids}, "text", "en", words,
        )
        assert reply.verdict == "won"
        return self._message(reply.turn_id, turn_ids)

    def _message(self, row: int, turn_ids: list[str]) -> dict[str, object]:
        [message] = [m for m in _live_messages(self.backend, turn_ids) if m["id"] == row]
        return message


def _go_hands_free(app: AppHarness, backend: Backend) -> Voice:
    app.page.context.route("**/*", with_app_headers([]))
    app.page.add_init_script(_FRAMES)
    backend.serve(app.page)
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": SESSION}
    app.api["/api/voice/turn-complete"] = {"decision": "commit"}
    open_ramp_microphone(app, "worklet")
    go_live(app, "worklet")
    app.page.evaluate(_PLAYER)
    app.page.evaluate("() => VoiceDock.setEndpoint('quick')")
    app.page.click("#hands-free")
    app.page.wait_for_function(
        "() => __effects.some(e => e.name === 'capture.vad' && e.state === 'ready')", timeout=30_000,
    )
    app.page.evaluate("() => { window.__frames.length = 0; }")
    return Voice(app, backend)


def _say(app: AppHarness, clip: str) -> None:
    """Starts speaking and returns once the page is recording it."""
    app.page.evaluate("pcm => { void __playPcm(pcm); }", _clip(clip))
    app.page.wait_for_function("() => userSpeaking !== null", timeout=WAIT_MS)


def _frames(page: Page) -> list[dict[str, object]]:
    return cast("list[dict[str, object]]", page.evaluate("() => window.__frames"))


def _shown(page: Page) -> list[str]:
    """What the owner reads, bubble by bubble."""
    return cast("list[str]", page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg')].filter(m => m.getClientRects().length)
          .map(m => m.querySelector('.voice-transcript p')?.textContent
            ?? [...m.childNodes].filter(n => n.nodeType === Node.TEXT_NODE).map(n => n.textContent).join(''))"""
    ))


def _users(frame: dict[str, object]) -> list[dict[str, object]]:
    return cast("list[dict[str, object]]", frame["users"])


def _never_more_than_one(page: Page) -> list[dict[str, object]]:
    """The frames with the bubble on screen: one, and never gone again once drawn."""
    frames = _frames(page)
    crowded = [frame for frame in frames if len(_users(frame)) > 1]
    assert not crowded, f"{len(crowded)} of {len(frames)} frames drew several bubbles, first {crowded[0]}"
    first = next(i for i, frame in enumerate(frames) if _users(frame))
    gaps = [frame["at"] for frame in frames[first:] if not _users(frame)]
    assert not gaps, f"the bubble left the screen for {len(gaps)} frames, first at {gaps[0]}"
    return [_users(frame)[0] for frame in frames[first:]]


def _label(seconds: float) -> str:
    whole = int(seconds + 0.5)
    return f"{whole // 60}:{whole % 60:02d}"


def _whole_message(voice: Voice, turn_ids: list[str], words: str) -> None:
    """One message: every part's words, their joined length, and their sound in order."""
    page = voice.app.page
    if page.locator("#focus-mode").is_visible():
        page.locator("#focus-exit").click()
        expect(page.locator("#focus-mode")).to_be_hidden()
    bubble = page.locator("#chat .msg.user:visible")
    expect(bubble).to_have_count(1)
    expect(bubble.locator(".voice-transcript p")).to_have_text(words)
    said = b"".join(voice.pcm[turn] for turn in turn_ids)
    expect(bubble.locator(".voice-duration")).to_have_text(_label(len(said) / 32_000))
    bars = cast("list[str]", bubble.locator(".wave-bar").evaluate_all("bars => bars.map(b => b.style.height)"))
    assert len(bars) == 40
    assert len(set(bars)) > 3, bars
    bubble.locator(".play-button").click()
    page.wait_for_function(
        "() => [...document.querySelectorAll('audio')].some(a => a.currentSrc.includes('merged-audio')"
        " && !a.paused && a.currentTime > 0.1)", timeout=WAIT_MS,
    )
    source = cast(str, page.evaluate(
        "() => [...document.querySelectorAll('audio')].find(a => a.currentSrc.includes('merged-audio')).currentSrc"
    ))
    bubble.locator(".play-button").click()
    served = voice.backend.client.get(source[source.index("/api/"):])
    with wave.open(io.BytesIO(served.content)) as clip:
        assert clip.readframes(clip.getnframes()) == said, "the message does not play what was said, in order"


def _fits(page: Page) -> None:
    for width in (320, 375, 414, 1280):
        page.set_viewport_size({"width": width, "height": 800})
        escaped = page.evaluate(
            """() => {
              const out = [];
              for (const bubble of document.querySelectorAll("#chat .msg")) {
                const box = bubble.getBoundingClientRect();
                for (const inner of bubble.querySelectorAll("*")) {
                  const part = inner.getBoundingClientRect();
                  if (!inner.checkVisibility() || !part.width || !part.height
                      || inner.closest(".voice-status-text")) continue;
                  if (part.left < box.left - 0.5 || part.right > box.right + 0.5
                      || part.top < box.top - 0.5 || part.bottom > box.bottom + 0.5) {
                    out.push(`${inner.className || inner.tagName} outside its bubble`);
                  }
                }
              }
              return out;
            }"""
        )
        assert escaped == [], f"at {width} px: {escaped}"


def test_speech_sent_in_parts_is_one_bubble_until_and_after_its_reply(
    app: AppHarness, backend: Backend
) -> None:
    """Reddening values: a second user bubble in any frame, the bubble leaving the screen,
    a length or words of one part only, parts played out of order, a reply above it."""
    voice = _go_hands_free(app, backend)

    _say(app, CLIPS[0])
    [first] = voice.released(1)
    voice.accept(first)
    _say(app, CLIPS[1])
    voice.recognize(first, WORDS[0])
    _, second = voice.released(2)
    _say(app, CLIPS[2])
    voice.accept(second)
    app.page.wait_for_timeout(300)
    _fits(app.page)
    voice.recognize(second, WORDS[1])
    turns = voice.released(3)
    voice.accept(turns[2])
    voice.recognize(turns[2], WORDS[2])
    app.page.wait_for_timeout(300)
    _whole_message(voice, turns, " ".join(WORDS))
    voice.answer(turns, "That sounds bracing.")
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(1)
    app.page.wait_for_timeout(300)

    drawn = _never_more_than_one(app.page)
    lengths = list(dict.fromkeys(b["duration"] for b in drawn if b["duration"]))
    expected = [_label(sum(len(voice.pcm[t]) for t in turns[:n]) / 32_000) for n in (1, 2, 3)]
    assert lengths == expected, lengths
    _whole_message(voice, turns, " ".join(WORDS))
    order = app.page.evaluate(
        "() => [...document.querySelectorAll('#chat .msg')].filter(m => m.getClientRects().length)"
        ".map(m => m.classList.contains('user') ? 'user' : 'assistant')"
    )
    assert order == ["user", "assistant"]
    _fits(app.page)


def test_a_new_utterance_after_the_reply_is_a_new_bubble(app: AppHarness, backend: Backend) -> None:
    """Reddening values: the second utterance joined to the answered one, or drawn above its reply."""
    voice = _go_hands_free(app, backend)
    _say(app, CLIPS[0])
    [first] = voice.released(1)
    voice.accept(first)
    voice.recognize(first, WORDS[0])
    voice.answer([first], "Tell me more.")
    _say(app, CLIPS[1])
    _, second = voice.released(2)
    voice.accept(second)
    voice.recognize(second, WORDS[1])
    app.page.wait_for_timeout(300)
    assert _shown(app.page) == [WORDS[0], "Tell me more.", WORDS[1]]


def test_words_too_faint_to_be_sure_of_are_told_on_the_microphone(app: AppHarness, backend: Backend) -> None:
    """Reddening values: no ring around the microphone, nothing for a screen reader, or a bubble left behind."""
    voice = _go_hands_free(app, backend)
    _say(app, CLIPS[0])
    [first] = voice.released(1)
    voice.accept(first)
    voice.recognize(first, WORDS[0])
    voice.answer([first], "Tell me more.")
    _say(app, CLIPS[1])
    _, second = voice.released(2)
    voice.accept(second)
    app.receive({"type": "audio_turn_outcome", "turn_id": second, "session_id": SESSION,
                 "status": "unheard", "revision": 2})
    expect(app.page.locator("#voice-cue-status")).to_have_text("Voice message — I could not make out any words.")
    assert app.page.evaluate("() => getComputedStyle(document.querySelector('.halo'), '::after').animationName") == (
        "voice-cue"
    )
    assert _shown(app.page) == [WORDS[0], "Tell me more."]


def test_a_reply_drawn_late_parts_the_utterances_it_sits_between(app: AppHarness, backend: Backend) -> None:
    """The first reply is stored before the second utterance but drawn after its words.
    Reddening value: the second utterance left in the bubble above a reply that never heard it."""
    voice = _go_hands_free(app, backend)
    _say(app, CLIPS[0])
    [first] = voice.released(1)
    voice.accept(first)
    voice.recognize(first, WORDS[0])
    late = voice.reply([first], "Tell me more.")
    _say(app, CLIPS[1])
    _, second = voice.released(2)
    voice.accept(second)
    voice.recognize(second, WORDS[1])
    app.page.wait_for_timeout(300)
    assert _shown(app.page) == [" ".join(WORDS[:2])]
    app.receive(late)
    app.page.wait_for_timeout(300)
    assert _shown(app.page) == [WORDS[0], "Tell me more.", WORDS[1]]
    lengths = app.page.locator("#chat .msg.user:visible .voice-duration").all_text_contents()
    assert lengths == [_label(len(voice.pcm[turn]) / 32_000) for turn in (first, second)]


def _own_bubbles(voice: Voice, turns: list[str], replies: list[str]) -> None:
    """Each message with its own words and length, then the replies, on screen in stored order."""
    page = voice.app.page
    assert _shown(page) == [*WORDS[:len(turns)], *replies]
    assert page.locator("#chat .msg.user:visible .voice-duration").all_text_contents() == [
        _label(len(voice.pcm[turn]) / 32_000) for turn in turns
    ]


@pytest.mark.parametrize("away", [False, True], ids=["live", "reply-while-away"])
@pytest.mark.parametrize("words", ["after-the-reply", "before-the-reply"])
def test_speech_a_reply_left_out_is_a_message_of_its_own(
    app: AppHarness, backend: Backend, words: str, away: bool
) -> None:
    """The second message is said while the first still waits for its reply, which answers the
    first alone. Reddening values: the second hidden while its words are awaited, or its words
    and length added to the first message, above a reply that never heard them."""
    voice = _go_hands_free(app, backend)
    _say(app, CLIPS[0])
    [first] = voice.released(1)
    voice.accept(first)
    _say(app, CLIPS[1])
    voice.recognize(first, WORDS[0])
    _, second = voice.released(2)
    voice.accept(second)
    if words == "before-the-reply":
        voice.recognize(second, WORDS[1])
        app.page.wait_for_timeout(300)
        assert _shown(app.page) == [" ".join(WORDS[:2])]
    reply = voice.reply([first], "Tell me more.")
    if away:
        _reconnect(app, backend)
    else:
        app.receive(reply)
    expect(app.page.locator("#chat .msg.assistant:visible")).to_have_count(1)
    if words == "after-the-reply":
        expect(app.page.locator("#chat .msg.user:visible")).to_have_count(2)
        waiting = app.page.locator("#chat .msg.user:visible").last
        expect(waiting).to_have_attribute("data-client-turn-id", second)
        expect(waiting.locator(".voice-status-dots")).to_be_visible()
        expect(app.page.locator("#chat .msg.user:visible").first.locator(".voice-status-dots")).to_have_count(0)
        _fits(app.page)
        voice.recognize(second, WORDS[1])
    app.page.wait_for_timeout(300)
    _own_bubbles(voice, [first, second], ["Tell me more."])
    voice.answer([second], "And then?")
    app.page.wait_for_timeout(300)
    _own_bubbles(voice, [first, second], ["Tell me more.", "And then?"])
    _reload(app, backend)
    expect(app.page.locator("#chat .msg.assistant:visible")).to_have_count(2)
    _own_bubbles(voice, [first, second], ["Tell me more.", "And then?"])


def test_words_that_come_out_of_order_still_play_in_order(app: AppHarness, backend: Backend) -> None:
    """Reddening value: the third part joined ahead of the second, whose words come last."""
    voice = _go_hands_free(app, backend)
    for count, clip in enumerate(CLIPS, 1):
        _say(app, clip)
        voice.accept(voice.released(count)[count - 1])
    turns = voice.released(3)[:3]
    first, second, third = (voice.hear(turn, words) for turn, words in zip(turns, WORDS, strict=True))
    for message in (first, third, second):
        app.receive(message)
        app.page.wait_for_timeout(200)
    _never_more_than_one(app.page)
    _whole_message(voice, turns, " ".join(WORDS))


def test_debug_notices_show_the_parts(app: AppHarness, backend: Backend) -> None:
    """Reddening value: one bubble while Debug notices are on, or two once they are off."""
    voice = _go_hands_free(app, backend)
    app.page.evaluate("() => setVoiceDebugNotices(true)")
    for count, clip in enumerate(CLIPS[:2], 1):
        _say(app, clip)
        voice.accept(voice.released(count)[-1])
    expect(app.page.locator("#chat .msg.user:visible")).to_have_count(2)
    app.page.evaluate("() => setVoiceDebugNotices(false)")
    expect(app.page.locator("#chat .msg.user:visible")).to_have_count(1)


def test_two_held_messages_stay_two_bubbles_until_their_reply(app: AppHarness, backend: Backend) -> None:
    """Reddening value: push-to-talk messages joined before one reply answers both."""
    app.page.add_init_script(_FRAMES)
    backend.serve(app.page)
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": SESSION}
    open_ramp_microphone(app, "worklet")
    go_live(app, "worklet")
    speak_in_band(app)
    voice = Voice(app, backend)
    for count in (1, 2):
        hold(app)
        app.page.wait_for_function("() => Turn.state === 'capturing'", timeout=WAIT_MS)
        app.page.evaluate("() => window.__rampMic.play(16000, 4000)")
        release(app)
        voice.accept(voice.released(count)[-1])
    turns = voice.released(2)
    expect(app.page.locator("#chat .msg.user:visible")).to_have_count(2)
    for turn, words in zip(turns, WORDS[:2], strict=True):
        voice.recognize(turn, words)
    expect(app.page.locator("#chat .msg.user:visible")).to_have_count(2)


def _reload(app: AppHarness, backend: Backend) -> None:
    app.api["/api/resumable"] = backend.client.get(
        "/api/resumable", headers={"x-therapy-tail": "1"}
    ).json()
    app.page.reload()
    wait_for_client(app.page)


def _reconnect(app: AppHarness, backend: Backend) -> None:
    detail = backend.client.get(f"/api/sessions/{SESSION}").json()
    app.api["/api/offer"] = {
        **app.api["/api/offer"], "resumed": True, "turns": detail["turns"],
        "voice_intakes": detail["voice_intakes"], "owner_generation": detail["owner_generation"],
        "publication_watermark": detail["publication_watermark"],
    }
    reconnect_mid_turn(app)


def _open_from_the_list(app: AppHarness, backend: Backend) -> None:
    app.api["/api/resumable"] = {"session_id": None}
    app.page.reload()
    wait_for_client(app.page)
    app.page.evaluate(
        """(id) => document.dispatchEvent(
            new CustomEvent('therapy:session-open', { detail: { sessionId: id } }))""",
        SESSION,
    )


def test_a_reconnect_mid_utterance_keeps_one_bubble(app: AppHarness, backend: Backend) -> None:
    """The peer is replaced between two parts. Reddening value: a second user bubble in any frame."""
    voice = _go_hands_free(app, backend)
    _say(app, CLIPS[0])
    [first] = voice.released(1)
    voice.accept(first)
    voice.recognize(first, WORDS[0])
    _say(app, CLIPS[1])
    _, second = voice.released(2)
    voice.accept(second)
    _reconnect(app, backend)
    app.page.wait_for_timeout(500)
    voice.recognize(second, WORDS[1])
    app.page.wait_for_timeout(300)
    _never_more_than_one(app.page)
    _whole_message(voice, [first, second], " ".join(WORDS[:2]))


@pytest.mark.parametrize("back", [_reload, _open_from_the_list], ids=["reload", "list"])
def test_coming_back_mid_utterance_still_draws_one_bubble(
    app: AppHarness, backend: Backend, back: Callable[[AppHarness, Backend], None]
) -> None:
    """The page goes between the words of two parts and those of the third. Reddening
    values: a second user bubble in any frame after it, or one that is not the whole."""
    voice = _go_hands_free(app, backend)
    for count, clip in enumerate(CLIPS, 1):
        _say(app, clip)
        turn = voice.released(count)[-1]
        voice.accept(turn)
        if count < 3:
            voice.recognize(turn, WORDS[count - 1])
    turns = voice.released(3)
    app.page.wait_for_timeout(300)
    _never_more_than_one(app.page)

    app.page.add_init_script(_SLOW_STORE)
    back(app, backend)
    expect(app.page.locator("#chat .msg.user:visible .voice-duration")).to_have_count(1, timeout=WAIT_MS)
    app.page.wait_for_timeout(500)
    _never_more_than_one(app.page)

    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    voice.recognize(turns[2], WORDS[2])
    app.page.wait_for_timeout(300)
    _never_more_than_one(app.page)
    _whole_message(voice, turns, " ".join(WORDS))
    voice.answer(turns, "That sounds bracing.")
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(1)
    _never_more_than_one(app.page)

    back(app, backend)
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(1, timeout=WAIT_MS)
    app.page.wait_for_timeout(300)
    _never_more_than_one(app.page)
    _whole_message(voice, turns, " ".join(WORDS))
