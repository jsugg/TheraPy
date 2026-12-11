"""One utterance, split across a thinking pause, answered twice.

The report was filed against `stop_secs = 1.2` on the theory that VAD alone
decides where a turn ends. Reading the stack we actually run says otherwise, and
the difference matters enough to write down:

`LLMContextAggregatorPair(context)` is constructed with no `user_turn_strategies`,
so it silently inherits Pipecat's default — `TurnAnalyzerUserTurnStopStrategy`
wrapping a `LocalSmartTurnAnalyzerV3` ONNX model. Semantic endpointing is
already running in production; nothing in this repository names it. VAD stop is
not the endpointer. It is the trigger to *ask* the endpointer.

That reframes `stop_secs = 1.2` from "the turn-end threshold" to two side
effects on a model nobody configured:

1. Pipecat calibrates the analyzer for `VAD_STOP_SECS = 0.2`. We hand it
   segments with six times that much trailing silence.
2. The strategy's safety net for slow STT is `max(0, ttfs_p99 - stop_secs)`.
   Advertising no p99 left Pipecat substituting its 1.0 s cloud-STT default,
   and `max(0, 1.0 - 1.2)` was **exactly zero**. Pipecat logged a warning
   about it on every session and nothing was listening. The fix advertises a
   real p99 (`STT_TTFS_P99_SECONDS`), so the window opens again.

A zero safety net was the split. It is the window in which a second transcript
can still join the turn already in progress — and our STT is a local Whisper
decoding in a worker thread, which is precisely the slow case the window exists
for. At zero, the first transcript to arrive ended the turn and the rest of the
sentence arrived to a companion already answering. These tests hold the window
open; each goes red if it collapses to zero again.

This is the splitting, not the truncation that made a decode drop the middle of
a long answer. The two look alike to whoever is talking and share no mechanism:
splitting cannot happen at all while the talk button is held, because the lease
suppresses endpointing outright.

Container-only: the container is the supported runtime for the `pipecat`
realtime stack. The host can import it, at older pinned versions, so a host
run would answer for a stack that is not the shipped one.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from pipecat.audio.turn.base_turn_analyzer import (
    BaseTurnAnalyzer,
    BaseTurnParams,
    EndOfTurnState,
)
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    STTMetadataFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.user_stop import (
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.utils.asyncio.task_manager import TaskManager

from therapy.integrations.pipecat.pipeline import (
    TurnHoldLease,
    vad_params,
)

pytestmark = pytest.mark.integration


class _ScriptedAnalyzer(BaseTurnAnalyzer):
    """A turn analyzer whose verdict is an input, not an opinion.

    The real analyzer is an ONNX model. Asking it to judge synthetic audio
    would make these tests assert on a prediction rather than on the wiring
    around it, so the verdict is scripted and the wiring is what is measured.
    """

    def __init__(self, verdict: EndOfTurnState) -> None:
        super().__init__(sample_rate=16000)
        self._verdict = verdict
        self._params = BaseTurnParams()

    @property
    def speech_triggered(self) -> bool:
        return True

    @property
    def params(self) -> BaseTurnParams:
        return self._params

    def append_audio(self, buffer: bytes, is_speech: bool) -> EndOfTurnState:
        return EndOfTurnState.INCOMPLETE

    async def analyze_end_of_turn(self) -> tuple[EndOfTurnState, Any]:
        return self._verdict, None

    def clear(self) -> None:
        return None


class _Turn:
    """Records whether the strategy declared the user turn over."""

    def __init__(self) -> None:
        self.stopped = 0

    async def on_stopped(self, *_: object) -> None:
        self.stopped += 1


async def _strategy(
    verdict: EndOfTurnState, *, stop_secs: float
) -> tuple[TurnAnalyzerUserTurnStopStrategy, _Turn]:
    """A real Pipecat stop strategy, set up and told what our VAD does."""
    strategy = TurnAnalyzerUserTurnStopStrategy(
        turn_analyzer=_ScriptedAnalyzer(verdict)
    )
    await strategy.setup(TaskManager(loop=asyncio.get_running_loop()))

    turn = _Turn()
    strategy.add_event_handler("on_user_turn_stopped", turn.on_stopped)  # pyright: ignore[reportUnknownMemberType]

    # What our STT advertises about itself, and what our VAD reports —
    # the two numbers whose difference is the safety-net window.
    await strategy.process_frame(
        STTMetadataFrame(service_name="whisper", ttfs_p99_latency=_advertised_p99())
    )
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=stop_secs))
    # Let the safety-net timer run before any transcript arrives. Whisper takes
    # a second or more to hand back an utterance it has only just stopped
    # hearing, so in production the timer has always had its chance by then;
    # sending the transcript in the same tick would test the scheduler instead.
    await asyncio.sleep(0.05)
    return strategy, turn


def _advertised_p99() -> float:
    """The p99 our STT service tells the turn strategy to expect.

    Pipecat substitutes a 1.0 s default — tuned for streaming cloud STT — when
    a service says nothing, which is what ours does today.
    """
    from pipecat.services.stt_latency import DEFAULT_TTFS_P99

    from therapy.integrations.pipecat import pipeline

    return float(getattr(pipeline, "STT_TTFS_P99_SECONDS", DEFAULT_TTFS_P99))


def _transcript(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="owner", timestamp=str(time.time()))


def test_the_stt_safety_net_is_not_collapsed_to_zero() -> None:
    """A pin: the window that re-joins a split utterance stays wider than zero.

    `TurnAnalyzerUserTurnStopStrategy` computes it as
    `max(0, ttfs_p99 - stop_secs)`. This is Pipecat's own arithmetic, not a
    restatement of it — the point is that our two configured numbers, chosen
    years apart, must not cancel each other back to zero.
    """
    window = max(0.0, _advertised_p99() - vad_params().stop_secs)

    assert window > 0.0, (
        f"the turn strategy waits max(0, {_advertised_p99()} - "
        f"{vad_params().stop_secs}) = {window}s for a late transcript, so the "
        "first transcript to arrive ends the turn and the rest of the sentence "
        "becomes a second one"
    )


def test_the_turn_strategy_is_told_what_our_stt_actually_costs() -> None:
    """A pin: we tell Pipecat our STT's real cost instead of letting it guess.

    The 1.0 s default is a streaming cloud transcriber's p99. Ours is a local
    Whisper decoding a whole utterance in a worker thread after the speech has
    already ended. Guessing low is not conservative here — it shrinks the very
    window that keeps one sentence in one turn.
    """
    from therapy.integrations.pipecat import pipeline

    advertised = getattr(pipeline, "STT_TTFS_P99_SECONDS", None)

    assert advertised is not None, (
        "the pipeline advertises no STT p99, so Pipecat substitutes its "
        "cloud-STT default and warns about it on every session"
    )


def test_a_late_second_transcript_joins_the_same_turn() -> None:
    """A pin: a late second transcript joins the turn already in progress.

    One sentence, decoded in two pieces because the owner paused to think.
    Both pieces belong to one turn; the first must not end it before the second
    arrives.
    """

    async def scenario() -> int:
        strategy, turn = await _strategy(
            EndOfTurnState.COMPLETE, stop_secs=vad_params().stop_secs
        )
        await strategy.process_frame(_transcript("I have been thinking about"))
        first = turn.stopped
        await asyncio.sleep(0.05)
        await strategy.process_frame(_transcript(" what you said last week."))
        await strategy.cleanup()
        return first

    stopped_before_the_rest_arrived = asyncio.run(scenario())

    assert stopped_before_the_rest_arrived == 0, (
        "the turn ended on the first half of the sentence; the second half "
        "arrives to a companion that is already answering"
    )


def test_silence_alone_does_not_end_a_turn_the_analyzer_calls_incomplete() -> None:
    """A pin: semantic endpointing already works, and must keep working.

    This is the property the whole report is really about, and it is already
    true — the
    inherited analyzer's INCOMPLETE verdict does hold the turn open. Naming the
    strategy explicitly must not cost it.
    """

    async def scenario() -> int:
        strategy, turn = await _strategy(
            EndOfTurnState.INCOMPLETE, stop_secs=vad_params().stop_secs
        )
        await strategy.process_frame(_transcript("I have been thinking about"))
        await asyncio.sleep(0.05)
        await strategy.cleanup()
        return turn.stopped

    assert asyncio.run(scenario()) == 0


def test_the_analyzer_still_ends_a_turn_it_calls_complete() -> None:
    """The inverse: a turn that never ends is worse than one that ends early.

    Widening the safety net trades latency for cohesion, and the trade has a
    far end. A finalized transcript on a COMPLETE verdict must end the turn
    without waiting out the window — otherwise every answer arrives late and
    the fix reads as a hang.
    """

    async def scenario() -> int:
        strategy, turn = await _strategy(
            EndOfTurnState.COMPLETE, stop_secs=vad_params().stop_secs
        )
        final = _transcript("That is the whole of it.")
        final.finalized = True
        await strategy.process_frame(final)
        await strategy.cleanup()
        return turn.stopped

    assert asyncio.run(scenario()) == 1


def test_a_pause_longer_than_stop_secs_does_not_end_a_held_turn() -> None:
    """A pin: hold-to-speak is not on the splitting path and must not move.

    While the button is held the lease suppresses endpointing outright, so no
    amount of silence reaches the turn strategy. Whatever widens the open-mic
    window, this boundary is the one it must not cross.
    """
    applied: list[float] = []

    class _Analyzer:
        def set_params(self, params: VADParams) -> None:
            applied.append(params.stop_secs)

    async def scenario() -> None:
        lease = TurnHoldLease(_Analyzer(), vad_params())
        lease.acquire()
        await asyncio.sleep(0.01)
        lease.release()

    asyncio.run(scenario())

    held, restored = applied
    assert held > 60.0, "a held turn must outlast any thinking pause"
    assert restored == vad_params().stop_secs


def _held_turn_finished() -> object:
    """The marker that says the owner let go of the button."""
    from therapy.integrations.pipecat.pipeline import HeldTurnFinishedFrame

    return HeldTurnFinishedFrame()


def test_a_turn_the_owner_ended_is_not_endpointed_all_over_again() -> None:
    """The point: letting go of the button is the end of the message.

    A held turn is replayed into the pipeline as one burst that stops dead at
    the last spoken sample — no trailing breath, no fading off. The analyzer
    reads that the way it reads anyone cut off mid-thought and says INCOMPLETE,
    which is the correct reading of the audio and the wrong answer about the
    conversation. Nothing then ends the turn except the aggregator's own
    five-second watchdog, and those five seconds are dead air the owner sits
    through after every single held message.

    There is no guessing to do here. The owner already said the message was
    finished, in the only way this app offers: they let go.
    """

    async def scenario() -> tuple[int, int]:
        from therapy.integrations.pipecat.pipeline import HeldTurnStopStrategy

        strategy = HeldTurnStopStrategy()
        await strategy.setup(TaskManager(loop=asyncio.get_running_loop()))
        turn = _Turn()
        inference = _Turn()
        strategy.add_event_handler("on_user_turn_stopped", turn.on_stopped)  # pyright: ignore[reportUnknownMemberType]
        strategy.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
            "on_user_turn_inference_triggered", inference.on_stopped
        )

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(
            VADUserStoppedSpeakingFrame(stop_secs=vad_params().stop_secs)
        )
        await strategy.process_frame(_transcript("I had a long day."))
        await strategy.process_frame(_held_turn_finished())  # pyright: ignore[reportArgumentType]
        await strategy.cleanup()
        return turn.stopped, inference.stopped

    stopped, inferred = asyncio.run(scenario())

    assert stopped == 1, (
        "the turn the owner ended stayed open, so the only thing that closes "
        "it is the five-second watchdog"
    )
    assert inferred == 1, (
        "the turn was closed without anything being asked of the model, so the "
        "words go nowhere"
    )


def test_the_owners_own_end_of_turn_is_one_of_the_strategies_we_run() -> None:
    """The point: a strategy nobody installed cannot end anything.

    The analyzer is still in the list and still has the last word on an
    open-mic turn, where there really is nothing but the audio to go on. This
    one sits beside it for the case where there is something better.
    """
    from therapy.integrations.pipecat.pipeline import (
        HeldTurnStopStrategy,
        user_aggregator_params,
    )

    strategies = user_aggregator_params().user_turn_strategies
    stop_strategies = (strategies.stop or []) if strategies else []
    kinds = [type(strategy) for strategy in stop_strategies]

    assert HeldTurnStopStrategy in kinds, (
        "nothing in the pipeline acts on the owner ending their own turn"
    )
    assert TurnAnalyzerUserTurnStopStrategy in kinds, (
        "an open-mic turn lost the only thing that could end it"
    )
