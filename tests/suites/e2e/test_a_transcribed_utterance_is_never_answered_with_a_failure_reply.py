"""A clear utterance gets a real answer, and a failed one gets no reply storm.

This is the field failure where the companion understood the owner and then
said it could not understand them anyway. The second half preserves the other
edge of the contract: audio that genuinely contains no speech may produce the
apology, but never more than once.

Both paths use the shipped browser app, a real MediaStream carrying PCM, the
real recogniser and model, and the real WebRTC data channel. The in-page audio
source replaces only the microphone driver, which the voice-messaging spec
explicitly permits; it does not replace capture, transport, STT, or reply
generation.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import ConsoleMessage, Error, Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
    wait_for_new_voice_session,
)
from tests.utils.gate_marker import GateMarker
from tests.utils.mic_keep_alive import MIC_KEEP_ALIVE_JS, assert_mic_keep_alive_is_exact
from tests.utils.type_contracts import PointerDispatcher
from therapy.voice import unheard

pytestmark = pytest.mark.e2e

_SPOKEN_WAV = (
    Path(__file__).resolve().parents[2] / "data" / "audio" / "one_sentence_16k.wav"
)
_SPOKEN_PHRASES = ("long day", "talk about it")
_CONNECT_CEILING_MS = 60_000
_GESTURE_CEILING_MS = 5_000
_TURN_CEILING_MS = 120_000
_SILENCE_SECONDS = 3

_REAL_AUDIO_AND_WIRE_PROBE = """
(() => {
  window.__voiceReceived = [];
  window.__voiceSent = [];
  window.__voiceSentAt = []; // performance.now() of each __voiceSent entry
  window.__voiceReleasedAt = null;
  document.addEventListener("pointerup", () => {
    window.__voiceReleasedAt = performance.now();
  }, true);

  const createDataChannel = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function (...args) {
    const channel = createDataChannel.apply(this, args);
    const send = channel.send.bind(channel);
    channel.send = (data) => {
      try {
        window.__voiceSent.push(JSON.parse(data));
        window.__voiceSentAt.push(performance.now());
      } catch (error) {}
      return send(data);
    };
    channel.addEventListener("message", (event) => {
      try { window.__voiceReceived.push(JSON.parse(event.data)); } catch (error) {}
    });
    return channel;
  };

  const micIsLive = (destination) => (
    destination?.stream?.getAudioTracks()[0]?.readyState === "live"
  );

  const audioSource = () => {
    // A destination whose track has been stopped can never carry audio again,
    // and nothing revives it -- so when that has happened, mint a new one. The
    // app stops the microphone when it hangs up a conversation, which is
    // correct, and a real browser answers the next getUserMedia with a fresh
    // track. Sharing one destination for the life of the page instead made
    // every restart permanently deaf: `stop()` fires no `ended` event, a
    // BufferSource connected to a dead destination raises nothing, and the
    // page then sends well-formed frames of pure zeros. A gate run refused two
    // turns that way and the server was right to -- detail in VERIFICATION.md,
    // "The red, run and recorded: the lead is CONFIRMED". The AudioContext is
    // reused deliberately: contexts are a limited resource and only the
    // destination goes stale.
    let context = window.__voiceAudioContext;
    if (!context) {
      context = new AudioContext();
      window.__voiceAudioContext = context;
      window.__voiceLifecycleRegisterFixtureContext?.(context);
    }
    if (!micIsLive(window.__voiceAudioDestination)) {
      window.__voiceAudioDestination = context.createMediaStreamDestination();
      window.__keepMicAlive(context, window.__voiceAudioDestination);
      window.__voiceMicRemints = (window.__voiceMicRemints || 0) + 1;
      console.info(
        `[voice-fixture] reminted #${window.__voiceMicRemints},`,
        `track ${window.__voiceAudioDestination.stream.getAudioTracks()[0]?.id}`,
      );
    }
    return {context, destination: window.__voiceAudioDestination};
  };

  // A stopped track is the one microphone failure with no symptom of its own,
  // so the count and the per-handout readyState are what a human debugging a
  // silent run has to read. They are also what told the confirmed defect above
  // apart from a recogniser problem, and they stay after the fix so a
  // regression says which of the two it is.
  const stopTrack = MediaStreamTrack.prototype.stop;
  MediaStreamTrack.prototype.stop = function (...args) {
    if (this.kind === "audio") {
      window.__voiceMicStops = (window.__voiceMicStops || 0) + 1;
    }
    console.warn(
      `[voice-fixture] stop() on ${this.kind} track, was ${this.readyState}`,
      new Error("stopped from").stack,
    );
    return stopTrack.apply(this, args);
  };

  navigator.mediaDevices.getUserMedia = async () => {
    const stream = audioSource().destination.stream;
    window.__voiceMicHandouts = (window.__voiceMicHandouts || 0) + 1;
    const track = stream.getAudioTracks()[0];
    console.info(
      `[voice-fixture] handout #${window.__voiceMicHandouts},`,
      `track ${track?.id} is ${track?.readyState}`,
    );
    return stream;
  };

  window.__playVoiceFixture = async (encoded, onStarted) => {
    const {context, destination} = audioSource();
    await context.resume();
    const bytes = Uint8Array.from(atob(encoded), (value) => value.charCodeAt(0));
    const buffer = await context.decodeAudioData(bytes.buffer);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(destination);
    source.start();
    onStarted?.();
    await new Promise((resolve) => { source.onended = resolve; });
  };

  window.__playVoiceSilence = async (seconds) => {
    const {context, destination} = audioSource();
    await context.resume();
    const frames = Math.ceil(context.sampleRate * seconds);
    const source = context.createBufferSource();
    source.buffer = context.createBuffer(1, frames, context.sampleRate);
    // A quiet room has a noise floor. Exact digital zeros mean no microphone
    // sound to v62 and are rejected before STT (owner ruling 2026-11-26).
    // Keep nonzero PCM below the recogniser service's no-signal ceiling (4
    // int16 counts); louder noise can make Whisper invent a transcript.
    const noise = source.buffer.getChannelData(0);
    let state = 1;
    for (let index = 0; index < noise.length; index += 1) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      noise[index] = (state / 0x100000000 - 0.5) * 0.0001;
    }
    source.connect(destination);
    source.start();
    await new Promise((resolve) => { source.onended = resolve; });
  };
})();
"""


def _describe_leftover_messages(page: Page, complaints: list[str]) -> str:
    """Say what the messages in a supposedly blank conversation actually are.

    This precondition has stopped two gates, and both times the whole record was
    "expected 0, got 1" -- which cannot tell a failure bubble the app drew for
    itself from a row that survived `#session-new`, and cannot tell either from a
    render caught mid-flight. The three need different fixes, so the count alone
    is not a finding. Their text is.
    """
    found = cast(
        "list[dict[str, object]]",
        page.evaluate(
            """() => [...document.querySelectorAll(".msg")].map((el) => ({
                text: (el.textContent || "").trim().slice(0, 300),
                cls: el.className,
                data: { ...el.dataset },
            }))"""
        ),
    )
    # The count is re-read here rather than reused, so the record says whether the
    # end state was stable instead of leaving it to be inferred from one sample.
    lines = [f"[leftover] count={len(found)} re-read after the assertion settled"]
    lines += [
        f"[leftover] msg#{i}: {json.dumps(found[i], sort_keys=True)}"
        for i in range(len(found))
    ]
    # The one bubble path this campaign has proven logs `[resumable session probe
    # failed]` from `app.js`, so the console is what tells the two candidate 500s
    # apart. Silence here is a finding too, and says so rather than printing nothing.
    lines += [f"[leftover] console: {c}" for c in complaints] or [
        "[leftover] console: silent -- no probe announced a failure"
    ]
    return "\n".join(lines)


def _open_empty_conversation(page: Page, server: str) -> None:
    """Open one blank real-voice conversation with controllable PCM input."""
    assert _SPOKEN_WAV.is_file(), f"the spoken fixture is missing: {_SPOKEN_WAV}"
    # Attached before `goto`, or it describes a window that opened after the one
    # whose failure it is meant to explain.
    complaints: list[str] = []

    def _note_console(message: ConsoleMessage) -> None:
        if message.type in ("error", "warning"):
            complaints.append(f"{message.type}: {message.text}")

    def _note_page_error(error: Error) -> None:
        complaints.append(f"pageerror: {error.message}")

    page.on("console", _note_console)
    page.on("pageerror", _note_page_error)
    page.add_init_script(MIC_KEEP_ALIVE_JS + _REAL_AUDIO_AND_WIRE_PROBE + V62_CAPTURE_PROBE)
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_CEILING_MS
    )
    try:
        expect(page.locator(".msg")).to_have_count(0, timeout=_CONNECT_CEILING_MS)
    except AssertionError:
        # Evidence first, then the original failure, unchanged.
        print(_describe_leftover_messages(page, complaints))
        raise


def _spoken_fixture() -> str:
    """Encode the checked-in WAV without involving the app's service worker."""
    return base64.b64encode(_SPOKEN_WAV.read_bytes()).decode("ascii")


def _hold_while_source_plays(page: Page, expression: str, argument: object) -> None:
    """Hold the real control until the injected PCM source reports completion."""
    mic = page.locator("#mic")
    box = mic.bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    pointer: dict[str, object] = {
        "pointerId": 1,
        "isPrimary": True,
        "button": 0,
        "buttons": 1,
        "clientX": box["x"] + box["width"] / 2,
        "clientY": box["y"] + box["height"] / 2,
    }
    previous_ids = sorted(_audio_turn_ids(page))
    presser = cast("PointerDispatcher", mic)
    presser.dispatch_event("pointerdown", pointer)
    _wait_for(
        page,
        """() => window.__v62CaptureProbe?.workers > 0
          ? window.__v62CaptureProbe.held().length === 1
          : (window.__voiceSent || []).some(
            (message) => message
              && message.type === "audio_turn"
              && message.phase === "begin"
          )""",
        None,
        "holding the shipped microphone button never opened a voice turn",
        timeout_ms=_GESTURE_CEILING_MS,
    )
    try:
        assert_mic_keep_alive_is_exact(page)
        page.evaluate(expression, argument)
    finally:
        presser.dispatch_event(
            "pointerup",
            {
                **pointer,
                "buttons": 0,
            },
        )

    assert_v62_capture_probe_clean(page)
    _wait_for(
        page,
        """(previousIds) => (window.__voiceSent || []).some(
          (message) => message?.type === "audio_turn" && message.phase === "end"
            && !previousIds.includes(message.turn_id)
        )""",
        previous_ids,
        "the released held turn never published its complete wire envelope",
        timeout_ms=_GESTURE_CEILING_MS,
    )


def _received(page: Page) -> list[Mapping[str, object]]:
    """Return every decoded server message observed on the real data channel."""
    return cast(
        "list[Mapping[str, object]]",
        page.evaluate("() => window.__voiceReceived || []"),
    )


def _sent(page: Page) -> list[Mapping[str, object]]:
    """Return every decoded client message observed on the real data channel."""
    return cast(
        "list[Mapping[str, object]]",
        page.evaluate("() => window.__voiceSent || []"),
    )


def _wait_for(
    page: Page,
    predicate: str,
    argument: object,
    failure: str,
    *,
    timeout_ms: int = _TURN_CEILING_MS,
) -> None:
    """Wait once for a product observable, then turn timeout into a useful failure."""
    try:
        page.wait_for_function(predicate, arg=argument, timeout=timeout_ms)
    except PlaywrightTimeoutError:
        raise AssertionError(
            f"{failure}. Sent={_sent(page)!r}; received={_received(page)!r}"
        ) from None


def _audio_turn_ids(page: Page) -> set[str]:
    """Return every audio turn id the page has sent, across all its conversations.

    The probe array behind this outlives any one conversation, so this total only
    grows. A test that speaks twice has to diff it rather than read it.
    """
    return {
        str(message["turn_id"])
        for message in _sent(page)
        if message.get("type") == "audio_turn" and message.get("turn_id")
    }


def _only_audio_turn_id(page: Page) -> str:
    """Require the gesture to have produced exactly one correlated audio turn."""
    turn_ids = _audio_turn_ids(page)
    assert len(turn_ids) == 1, (
        f"one held gesture produced {len(turn_ids)} turn ids: {sorted(turn_ids)}"
    )
    return turn_ids.pop()


def _wait_for_ack(page: Page, turn_id: str, status: str) -> None:
    """Wait for the server's terminal acknowledgement of one named turn."""
    _wait_for(
        page,
        """([turnId, status]) => (window.__voiceReceived || []).some(
          (message) => message
            && message.type === "audio_turn_ack"
            && message.turn_id === turnId
            && message.status === status
        )""",
        [turn_id, status],
        f"turn {turn_id!r} never received its {status!r} acknowledgement",
    )


def _assistant_transcripts(page: Page) -> list[str]:
    """Return assistant replies from the wire, including replies the UI may hide."""
    return [
        str(message.get("text", "")).strip()
        for message in _received(page)
        if message.get("type") == "transcript" and message.get("role") == "assistant"
    ]


def _wait_for_settled_reply(page: Page, starting_at: int) -> None:
    """Wait through the reply until the server reports listening again."""
    _wait_for(
        page,
        """(startingAt) => {
          const messages = window.__voiceReceived || [];
          const replyAt = messages.findIndex(
            (message, index) => index >= startingAt
              && message
              && message.type === "transcript"
              && message.role === "assistant"
          );
          if (replyAt < 0) return false;
          return messages.slice(replyAt + 1).some(
            (message) => message
              && message.type === "presence"
              && message.state === "listening"
          );
        }""",
        starting_at,
        "the assistant never completed its reply and returned to listening",
    )


@pytest.mark.browser_process_isolated
def test_a_successfully_transcribed_utterance_never_gets_an_unheard_reply(
    webrtc_page: Page, real_voice_server: str
) -> None:
    """A reply to words the real recogniser heard never claims it heard nothing."""
    page = webrtc_page
    _open_empty_conversation(page, real_voice_server)
    received_before = len(_received(page))

    _hold_while_source_plays(
        page,
        "(encoded) => window.__playVoiceFixture(encoded)",
        _spoken_fixture(),
    )

    turn_id = _only_audio_turn_id(page)
    _wait_for_ack(page, turn_id, "accepted")
    _wait_for(
        page,
        """(phrases) => (window.__voiceReceived || []).some(
          (message) => message
            && message.type === "transcript"
            && message.role === "user"
            && phrases.some(
              (phrase) => String(message.text || "").toLowerCase().includes(phrase)
            )
        )""",
        list(_SPOKEN_PHRASES),
        "the real recogniser never produced the words in the spoken fixture",
    )
    failure_reply = unheard.what_to_say("en")
    _wait_for(
        page,
        """(failureReply) => (window.__voiceReceived || []).some(
          (message) => message
            && message.type === "transcript"
            && message.role === "assistant"
            && String(message.text || "").trim() !== failureReply
        )""",
        failure_reply,
        "the successfully transcribed turn never received a real assistant reply",
    )
    _wait_for_settled_reply(page, received_before)

    wire_replies = _assistant_transcripts(page)
    visible_replies = [
        text.strip() for text in page.locator(".msg.assistant").all_text_contents()
    ]
    gate = GateMarker(
        "AC-6",
        "a-transcribed-utterance-never-gets-the-unheard-reply",
        start="the held spoken turn is released into a blank conversation",
        end="its reply has settled and the server reports listening again",
        turn_id=turn_id,
    )
    gate.measured.update(wire_replies=wire_replies, visible_replies=visible_replies)
    gate.record({"no_unheard_reply_on_the_wire": failure_reply not in wire_replies})
    assert failure_reply not in wire_replies, (
        f"turn {turn_id!r} was transcribed successfully but the server also sent "
        f"the unheard reply: {wire_replies!r}"
    )
    gate.record({"no_unheard_reply_rendered": failure_reply not in visible_replies})
    assert failure_reply not in visible_replies, (
        f"turn {turn_id!r} was transcribed successfully but the app rendered "
        f"the unheard reply: {visible_replies!r}"
    )
    gate.emit()


def test_one_real_unheard_turn_produces_at_most_one_unheard_reply(
    webrtc_page: Page, real_voice_server: str
) -> None:
    """One quiet-room PCM turn cannot fan out into repeated apologies."""
    page = webrtc_page
    _open_empty_conversation(page, real_voice_server)
    received_before = len(_received(page))

    _hold_while_source_plays(
        page,
        "(seconds) => window.__playVoiceSilence(seconds)",
        _SILENCE_SECONDS,
    )

    turn_id = _only_audio_turn_id(page)
    # The track processor puts a turn on the wire at its stop's `done`, at least
    # its margin after the release: the chunks are read once the `end` is out.
    _wait_for(
        page,
        """(turnId) => (window.__voiceSent || []).some(
          (message) => message
            && message.type === "audio_turn"
            && message.turn_id === turnId
            && message.phase === "end"
        )""",
        turn_id,
        f"turn {turn_id!r} never put its end on the wire after the release",
        timeout_ms=_GESTURE_CEILING_MS,
    )
    print(
        "UNHEARD_TURN_RELEASE "
        + json.dumps(
            page.evaluate(
                """(turnId) => {
                  const sentAt = (phase) => {
                    const index = window.__voiceSent.findIndex((message) => (
                      message.type === "audio_turn"
                      && message.turn_id === turnId
                      && message.phase === phase
                    ));
                    return index < 0 ? null : window.__voiceSentAt[index];
                  };
                  const released = window.__voiceReleasedAt;
                  const chunk = sentAt("chunk");
                  const end = sentAt("end");
                  return {
                    releaseToFirstChunkMs: chunk === null ? null : chunk - released,
                    releaseToEndMs: end === null ? null : end - released,
                  };
                }""",
                turn_id,
            ),
            sort_keys=True,
        ),
        flush=True,
    )
    chunks = [
        message
        for message in _sent(page)
        if message.get("type") == "audio_turn"
        and message.get("turn_id") == turn_id
        and message.get("phase") == "chunk"
    ]
    assert chunks, (
        f"the silence never entered the real capture path for turn {turn_id!r}"
    )
    # The page negotiates durable acceptance: an unheard turn is ACKed `accepted`
    # when stored, and its terminal result is the later `unheard` outcome.
    _wait_for_ack(page, turn_id, "accepted")
    _wait_for(
        page,
        """([startingAt, turnId]) => {
          const messages = window.__voiceReceived || [];
          const outcomeAt = messages.findIndex(
            (message, index) => index >= startingAt
              && message
              && message.type === "audio_turn_outcome"
              && message.turn_id === turnId
              && message.status === "unheard"
          );
          if (outcomeAt < 0) return false;
          return messages.slice(outcomeAt + 1).some(
            (message) => message
              && message.type === "presence"
              && message.state === "listening"
          );
        }""",
        [received_before, turn_id],
        f"the real failure for turn {turn_id!r} never returned to a settled state",
    )

    failure_reply = unheard.what_to_say("en")
    wire_failures = _assistant_transcripts(page).count(failure_reply)
    visible_failures = [
        text.strip() for text in page.locator(".msg.assistant").all_text_contents()
    ].count(failure_reply)
    gate = GateMarker(
        "AC-6",
        "one-real-failure-yields-at-most-one-unheard-reply",
        start="the held quiet-room turn is released into a blank conversation",
        end="its unheard outcome has settled and the server reports listening again",
        turn_id=turn_id,
    )
    gate.measured.update(
        wire_unheard_replies=wire_failures, visible_unheard_replies=visible_failures
    )
    gate.record({"at_most_one_unheard_reply_on_the_wire": wire_failures <= 1})
    assert wire_failures <= 1, (
        f"one real failure for turn {turn_id!r} sent {wire_failures} unheard replies"
    )
    gate.record({"at_most_one_unheard_reply_rendered": visible_failures <= 1})
    assert visible_failures <= 1, (
        f"one real failure for turn {turn_id!r} rendered {visible_failures} "
        "unheard replies"
    )
    gate.emit()


def _start_another_conversation(page: Page) -> None:
    """Hang up the live conversation and connect a new one, as a user would."""
    # The button lives in the conversation list, which the app closes once a
    # conversation is running, so it has to be reopened first when it is not
    # already reachable. Same helper shape as the microphone node's.
    new_conversation = page.locator("#session-new")
    if not new_conversation.is_visible():
        page.locator("#history").click()
    previous_session = page.evaluate("() => openSessionId")
    new_conversation.click()
    wait_for_new_voice_session(page, previous_session)


def test_the_audio_fixture_still_carries_sound_after_a_conversation_restart(
    webrtc_page: Page, real_voice_server: str
) -> None:
    """Audio played after a restart must still leave the page.

    A gate run refused two turns because the page sent 128,480 bytes of pure
    zeros -- four turns had played fine before them -- and the server was right
    to refuse: silence in, no detector trigger, no recogniser, twelve seconds of
    correctly quiet progress signals, then the no-progress backstop. Detail in
    VERIFICATION.md, "GATE RED at 1219f45".

    The suspected mechanism is this instrument's own: it shares ONE
    `MediaStreamDestination` for the life of the page, and the app stops that
    track when it hangs up a conversation -- correctly, the device should not
    stay open. `stop()` fires no `ended` event, so nothing downstream can see
    it, and a `BufferSource` connected to a dead destination plays into silence
    with no error anywhere. That is indistinguishable, from outside the page,
    from a run where nobody spoke.

    Waiting for that to happen by itself took four turns and did not repeat on
    demand, so this reaches the state deliberately: start another conversation,
    which is the ordinary way the microphone gets stopped, then play a real
    recording into it and require the server to accept the turn. If the
    mechanism is real this reds every run; if it stays green, the silence in
    that gate run came from somewhere else and the lead is refuted.

    Real e2e: the shipped app in a real browser against `real_voice_server`,
    with the lane's standard synthetic audio input. Nothing in the path under
    test is stubbed.
    """
    page = webrtc_page
    _open_empty_conversation(page, real_voice_server)

    _hold_while_source_plays(
        page,
        "(encoded) => window.__playVoiceFixture(encoded)",
        _spoken_fixture(),
    )
    _wait_for_ack(page, _only_audio_turn_id(page), "accepted")

    _start_another_conversation(page)

    # Observation windows, both stated before the assertions run. The counters
    # are read once, after the restart has settled, from an init script
    # installed before the first navigation -- so their window strictly contains
    # both conversations and the values are settled rather than sampled
    # mid-flight. The ack wait below is `_wait_for_ack`'s own ceiling; under the
    # suspected defect the server refuses the turn at its no-progress budget and
    # sends `rejected`, so the window closes on a settled outcome, not a slow one.
    stopped = page.evaluate("() => window.__voiceMicStops || 0")
    handouts = page.evaluate("() => window.__voiceMicHandouts || 0")
    live = page.evaluate(
        """() => window.__voiceAudioDestination
             ?.stream?.getAudioTracks()[0]?.readyState ?? "absent" """
    )

    # The precondition is that the state was entered, and the state IS "the
    # microphone was stopped". Whether the track is still live afterwards is the
    # thing under observation, not evidence that the run got here, so it is
    # reported rather than asserted.
    assert stopped >= 1, (
        "restarting the conversation did not stop the microphone, so this run "
        f"never reached the state under test (stops={stopped}, "
        f"handouts={handouts}, track={live!r})"
    )

    # The wire probe outlives the conversation, so the first turn's id is still
    # in the array. What this needs is the one the restarted conversation sent.
    already_sent = _audio_turn_ids(page)
    _hold_while_source_plays(
        page,
        "(encoded) => window.__playVoiceFixture(encoded)",
        _spoken_fixture(),
    )
    fresh = _audio_turn_ids(page) - already_sent
    assert len(fresh) == 1, (
        f"one held gesture after the restart produced {len(fresh)} new turn "
        f"ids: {sorted(fresh)}"
    )
    turn_id = fresh.pop()
    try:
        _wait_for_ack(page, turn_id, "accepted")
    except AssertionError:
        raise AssertionError(
            f"the recording played after the restart was never accepted. The "
            f"microphone was stopped {stopped}x, the page has taken "
            f"{handouts} handouts, and the shared destination's track is "
            f"{live!r} -- so the audio was played into a destination nobody "
            "was carrying. Turn: " + turn_id
        ) from None
