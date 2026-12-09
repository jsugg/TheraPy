# ruff: noqa: F403, F405
from __future__ import annotations

import pytest

pytest.importorskip("pipecat")

from tests.utils.pipecat_frames_harness import *


def test_presencerelay_emits_listening_thinking_speaking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = PresenceRelay(ReplyModality())
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(BotStartedSpeakingFrame(), DOWN))
    states = _messages(pushed)
    for expected in ("listening", "thinking", "speaking"):
        assert presence_message(expected) in states
def test_presencerelay_does_not_call_itself_idle_over_a_recording_it_is_working_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the avatar never says "go ahead" about a turn I already sent.

    A held recording reaches the pipeline whole, after I let go, and the
    recogniser is free to split it into more than one speech segment while it
    works — which it does on a couple of runs in fifteen. Each split opens a new
    user turn, and this relay used to publish "listening" for every one of them:
    the app announcing it is idle and waiting for me, in the middle of answering
    something I have already said. It also gives back the floor as it goes, so
    the background housekeeping was invited onto the model at the same moment.
    """
    in_flight = True
    relay = PresenceRelay(ReplyModality(), lambda: in_flight)
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))

    assert presence_message("listening") not in _messages(pushed), (
        "the app said it was listening while it was working on what I had sent"
    )
    assert _messages(pushed) == [presence_message("thinking")], (
        "a recording already in the machine did not read as being worked on"
    )
def test_presencerelay_still_yields_the_floor_when_i_interrupt_the_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inverse: speaking over the reply is me taking the floor back.

    The suppression above must not swallow this one. A turn is in flight for
    the whole of the reply, so a rule that read only "in flight" would stop the
    avatar ever reacting to being interrupted.
    """
    relay = PresenceRelay(ReplyModality(), lambda: True)
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(BotStartedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))

    assert _messages(pushed) == [
        presence_message("speaking"),
        presence_message("listening"),
    ], "interrupting the reply did not read as taking the floor back"
def test_turnstaterelay_reports_the_states_the_client_cannot_witness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gap between "I stopped speaking" and a reply, which the client is
    blind to and where silence reads the same as a dropped turn."""
    relay = TurnStateRelay("pc-7")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))
    asyncio.run(
        relay.process_frame(
            TranscriptionFrame(user_id="u", timestamp="t", text="hola"), DOWN
        )
    )
    states = _messages(pushed)
    for expected in ("received", "transcribing", "answering"):
        assert turn_message("pc-7", expected) in states
def test_turnstaterelay_addresses_every_state_to_its_own_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A state still in flight when a connection is replaced must not be
    applied to the new conversation's turn, so the peer travels with it."""
    relay = TurnStateRelay("pc-7")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))
    assert _messages(pushed), "the relay reported nothing to address"
    sent = [cast(dict[str, object], m) for m in _messages(pushed)]
    assert all(message["pc_id"] == "pc-7" for message in sent)
def test_turnstaterelay_says_why_a_turn_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "Something went wrong" is what the app said before this existed. The
    reason follows where the turn died, because that is what differs for the
    person deciding whether to say it again."""
    relay = TurnStateRelay("pc-7")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(ErrorFrame("stt exploded"), DOWN))
    sent = [cast(dict[str, object], m) for m in _messages(pushed)]
    failures = [m for m in sent if m["state"] == "failed"]
    assert failures == [turn_message("pc-7", "failed", "transcription_unavailable")]
def test_turnstaterelay_starts_each_turn_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inverse: states are deduped, so a second turn that repeated the
    first one's states would report none of them and look stuck."""
    relay = TurnStateRelay("pc-7")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))
    sent = [cast(dict[str, object], m) for m in _messages(pushed)]
    received = [m for m in sent if m["state"] == "received"]
    assert len(received) == 2, "the second turn reported nothing"
def test_presencerelay_barge_in_records_success_outcome(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    relay = PresenceRelay(ReplyModality())
    _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(BotStartedSpeakingFrame(), DOWN)
    )  # state → speaking
    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))  # barge begins
    asyncio.run(relay.process_frame(BotStoppedSpeakingFrame(), DOWN))  # barge resolved
    assert {"outcome": "success"} in _named(metric_calls, "therapy_barge_ins_total")
def test_presencerelay_barge_in_records_error_on_cancel(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    relay = PresenceRelay(ReplyModality())
    _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(BotStartedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(CancelFrame(), DOWN))
    assert _named(metric_calls, "therapy_barge_ins_total") == [{"outcome": "error"}]
def test_presencerelay_silent_reply_returns_to_listening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modality = ReplyModality()
    modality.set_override(False)  # typed → silent reply, no bot audio
    relay = PresenceRelay(modality)
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))  # thinking
    pushed.clear()
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))
    assert presence_message("listening") in _messages(pushed)
def test_presencerelay_typed_turn_transcript_marks_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = PresenceRelay(ReplyModality())
    pushed = _capture(monkeypatch, relay)
    typed = OutputTransportMessageUrgentFrame(
        message={"type": "transcript", "role": "user", "modality": "text", "text": "hi"}
    )
    asyncio.run(relay.process_frame(typed, DOWN))
    assert presence_message("thinking") in _messages(pushed)
def test_turnstaterelay_says_transcribing_when_the_decode_starts_not_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A held recording's turn ends only once its words exist, so states keyed to
    the turn's end said "transcribing" after transcription was over: real-e2e
    `.e2e-tmp/flaplog-1.log`, decode 18:09:37.956-42.054, `turn received` and
    `turn transcribing` reached the browser at 42.602. Observation window: one
    held turn through the relay; reddens if `transcribing` is not reported at the
    decode's start, or the turn's later end steps the state back from answering.
    """
    decode_started = vars(pipeline)["_DecodeStartedFrame"]
    relay = TurnStateRelay("pc-7")
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(decode_started(client_turn_id="held-1"), DOWN))
    at_decode_start = list(_messages(pushed))
    asyncio.run(
        relay.process_frame(
            TranscriptionFrame(user_id="u", timestamp="t", text="hola"), DOWN
        )
    )
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))

    assert at_decode_start == [
        turn_message("pc-7", "received"),
        turn_message("pc-7", "transcribing"),
    ], f"the decode started without the owner being told: {at_decode_start!r}"
    assert _messages(pushed)[-1] == turn_message("pc-7", "answering"), (
        "the turn's end, arriving after its words, stepped the state back to "
        f"transcribing: {_messages(pushed)!r}"
    )
