"""Press-and-hold suppresses VAD endpointing, and always recovers.

A held press is one whole message: pausing mid-sentence to find a word must not
read as end-of-turn. The risk in suppressing endpointing is the opposite
failure — a lost release leaving the mic open for the rest of the connection —
so the fail-safe is pinned here alongside the happy path.

Container-only: the container is the supported runtime for the `pipecat`
realtime stack. The host can import it, at older pinned versions, so a host
run would answer for a stack that is not the shipped one.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Coroutine
from typing import Any

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams

from therapy.integrations.pipecat.pipeline import (
    TurnHoldLease,
    vad_params,
)

_CONFIGURED_STOP_SECS = 1.2


class _RecordingAnalyzer:
    """Stands in for SileroVADAnalyzer; records every params swap."""

    def __init__(self) -> None:
        self.applied: list[float] = []

    def set_params(self, params: VADParams) -> None:
        self.applied.append(params.stop_secs)


def _lease(**kwargs: float) -> tuple[_RecordingAnalyzer, TurnHoldLease]:
    analyzer = _RecordingAnalyzer()
    base = VADParams(
        confidence=0.6,
        start_secs=0.2,
        stop_secs=_CONFIGURED_STOP_SECS,
        min_volume=0.3,
    )
    return analyzer, TurnHoldLease(analyzer, base, **kwargs)


def _run(coroutine: Coroutine[Any, Any, None]) -> None:
    asyncio.run(coroutine)


def test_hold_suppresses_endpointing_and_release_restores_it() -> None:
    analyzer, lease = _lease()

    async def scenario() -> None:
        lease.acquire()
        assert lease.held
        assert analyzer.applied[-1] >= TurnHoldLease.HELD_STOP_SECS

        lease.release()
        assert not lease.held
        assert analyzer.applied[-1] == _CONFIGURED_STOP_SECS
        lease.close()

    _run(scenario())


def test_release_without_hold_does_not_touch_the_analyzer() -> None:
    analyzer, lease = _lease()

    lease.release()

    assert analyzer.applied == []
    assert not lease.held


def test_repeated_acquire_still_releases_to_the_configured_value() -> None:
    analyzer, lease = _lease()

    async def scenario() -> None:
        lease.acquire()
        lease.acquire()
        lease.release()
        assert not lease.held
        assert analyzer.applied[-1] == _CONFIGURED_STOP_SECS
        lease.close()

    _run(scenario())


def test_lost_release_expires_instead_of_holding_the_mic_open() -> None:
    """The fail-safe: no release arrives, and endpointing comes back anyway.

    Without this, a pointercancel or a backgrounded tab would leave the user
    talking to a companion that never answers, with no recovery but a reload.
    """
    analyzer, lease = _lease(ceiling_secs=0.05)

    async def scenario() -> None:
        lease.acquire()
        assert lease.held

        await asyncio.sleep(0.2)

        assert not lease.held, "the lease outlived its ceiling"
        assert analyzer.applied[-1] == _CONFIGURED_STOP_SECS
        lease.close()

    _run(scenario())


def test_release_cancels_the_expiry_so_it_cannot_fire_later() -> None:
    analyzer, lease = _lease(ceiling_secs=0.05)

    async def scenario() -> None:
        lease.acquire()
        lease.release()
        settled = list(analyzer.applied)

        await asyncio.sleep(0.2)

        assert analyzer.applied == settled, "the expiry fired after release"
        lease.close()

    _run(scenario())


def test_close_cancels_a_pending_expiry() -> None:
    """A preempted pipeline must not leave an expiry firing at a dead peer."""
    analyzer, lease = _lease(ceiling_secs=0.05)

    async def scenario() -> None:
        lease.acquire()
        lease.close()
        settled = list(analyzer.applied)
        assert not lease.held

        await asyncio.sleep(0.2)

        assert analyzer.applied == settled, "the expiry fired after close"

    _run(scenario())


def test_a_missing_analyzer_is_tolerated() -> None:
    """Test mode swaps in deterministic audio input with no analyzer at all."""
    lease = TurnHoldLease(None, vad_params())

    async def scenario() -> None:
        lease.acquire()
        lease.release()
        lease.close()
        assert not lease.held

    _run(scenario())


def test_holding_before_the_pipeline_has_started_is_not_an_error() -> None:
    """The point: pressing the button early must not throw the message away.

    A real analyzer is told its sample rate by the StartFrame, and until that
    frame reaches it the rate is zero — asking it to change its parameters
    divides by that zero. The first message of a conversation is spoken into
    exactly that window: the owner presses the moment the app says it is
    listening, which is sooner than the pipeline finishes starting.

    Nothing here is worth an exception. The suppression this lease exists to
    apply is meaningless to an analyzer that has not begun looking at audio
    yet, and the caller is holding a whole spoken message it is about to hand
    over on the next line. Raising here dropped that message on the floor.
    """
    analyzer = SileroVADAnalyzer(params=vad_params())
    lease = TurnHoldLease(analyzer, vad_params())

    async def scenario() -> None:
        assert not analyzer.sample_rate, "this analyzer has already been started"

        lease.acquire()

        assert lease.held, "the hold was refused before the pipeline started"
        lease.release()
        lease.close()

    _run(scenario())


def test_a_hold_taken_early_still_reaches_a_started_analyzer() -> None:
    """The point: surviving the early press is not the same as honouring it.

    Once the StartFrame lands, the analyzer reapplies the parameters it was
    built with — the ordinary ones, not the held ones. So tolerating the early
    hold quietly is only half an answer: said out of band, the suppression is
    either too early to land or lost to the start that follows it.

    So the lease hands back the same instruction as something to send down the
    pipeline, where it queues behind the start and arrives just ahead of the
    audio it is meant to bracket. Whoever has the frames to deliver puts it at
    the front of them.
    """
    analyzer = SileroVADAnalyzer(params=vad_params())
    lease = TurnHoldLease(analyzer, vad_params())

    async def scenario() -> None:
        spoken_for = lease.acquire()
        assert spoken_for is not None, "the hold had nothing to say to the pipeline"

        analyzer.set_sample_rate(16_000)  # what the StartFrame does
        assert analyzer.params.stop_secs == vad_params().stop_secs, (
            "starting up was expected to undo an out-of-band hold; it did not"
        )

        analyzer.set_params(spoken_for.params)  # what VADController does with it

        assert analyzer.params.stop_secs >= TurnHoldLease.HELD_STOP_SECS, (
            "the pipeline started and forgot I was still holding the button"
        )
        lease.release()
        assert analyzer.params.stop_secs == vad_params().stop_secs
        lease.close()

    _run(scenario())


class _SnapshotAnalyzer(_RecordingAnalyzer):
    """A stand-in that reports a VAD verdict, as the real analyzer does.

    The lease reads the verdict *before* it swaps the params, because
    `VADAnalyzer.set_params` resets the state machine to QUIET and zeroes both
    of its counts. Reading it afterwards would report the reset, not what the
    reset destroyed, and the whole question is which of the two happened.
    """

    def __init__(self, verdict: str = "quiet") -> None:
        super().__init__()
        self.verdict = verdict
        self.windows = 0
        self.seconds = 0.0

    def snapshot(self) -> tuple[str, int, float]:
        return self.verdict, self.windows, self.seconds


def _events(broad_log: io.StringIO, name: str) -> list[dict[str, Any]]:
    return [
        record
        for line in broad_log.getvalue().splitlines()
        if line.strip()
        for record in [json.loads(line)]
        if record.get("event.name") == name
    ]


def test_every_params_swap_names_the_transition_that_caused_it(
    broad_log: io.StringIO,
) -> None:
    """Which lease transition reset the VAD state machine, said out loud.

    Three different transitions apply params, and each one resets the
    analyzer. A run whose VAD never leaves QUIET on audio that reaches
    SPEAKING offline is asking which of them landed while the utterance was
    being analysed, and until this event existed the answer was not on disk in
    any lane: the vendor logs it at DEBUG, which this deployment does not keep.
    """
    analyzer = _SnapshotAnalyzer(verdict="speaking")
    analyzer.windows = 41
    analyzer.seconds = 1.312
    lease = TurnHoldLease(analyzer, vad_params())

    async def scenario() -> None:
        lease.acquire()
        lease.release()
        lease.release_after_replay()
        lease.close()

    _run(scenario())

    applied = _events(broad_log, "voice.vad_params_applied")
    assert [record["operation"] for record in applied] == [
        "acquire",
        "release",
        "release_after_replay",
    ], f"the transitions did not reach the log in order: {applied!r}"
    assert applied[0]["outcome"] == "speaking", (
        "the event reported the state after the reset, not the state the reset "
        f"destroyed: {applied[0]!r}"
    )
    assert applied[0]["count"] == 41, applied[0]
    assert applied[0]["audio_seconds"] == 1.312, applied[0]


def test_an_analyzer_without_a_verdict_still_says_a_swap_happened(
    broad_log: io.StringIO,
) -> None:
    """The instrument must not depend on the witness being installed.

    `TurnHoldLease` is handed whatever analyzer the pipeline built, and only
    one of them keeps a verdict. An event that appeared only for the
    instrumented build would be missing from exactly the runs a bug report
    arrives about.
    """
    _, lease = _lease()

    async def scenario() -> None:
        lease.acquire()
        lease.close()

    _run(scenario())

    applied = _events(broad_log, "voice.vad_params_applied")
    assert len(applied) == 1, f"the swap did not reach the log: {applied!r}"
    assert applied[0]["operation"] == "acquire"
    assert "outcome" in applied[0], (
        f"an event without an outcome cannot be read by anything: {applied[0]!r}"
    )


def test_replay_acquire_travels_with_the_burst_not_through_the_lease(
    broad_log: io.StringIO,
) -> None:
    """The replay hold must not mutate live VAD, so it cannot go through _apply.

    `acquire_for_replay()` returns the hold as a pipeline-ordered
    ``_ReplayVADParamsUpdateFrame`` ahead of the burst; the lease's own
    ``_apply`` is for the live path and resets VAD immediately. The real
    pipeline applies the replay hold in ``_ReplayReleasingVADProcessor``,
    which is the site that emits ``voice.vad_params_applied`` with
    ``operation=acquire_for_replay`` — this pin exists to catch a regression
    to emitting at creation time or to not emitting at all.
    """
    from pipecat.processors.frame_processor import FrameDirection

    from therapy.integrations.pipecat.pipeline import (
        _ReplayVADParamsUpdateFrame,  # pyright: ignore[reportPrivateUsage]
    )

    # Live-side _apply must not fire for a replay acquire: the analyzer
    # records every live swap, and the replay creation must leave it alone.
    analyzer = _SnapshotAnalyzer(verdict="quiet")
    lease = TurnHoldLease(analyzer, vad_params())

    frame = lease.acquire_for_replay()
    assert isinstance(frame, _ReplayVADParamsUpdateFrame)
    assert analyzer.applied == [], (
        f"acquire_for_replay mutated live VAD at creation: {analyzer.applied!r}"
    )
    assert _events(broad_log, "voice.vad_params_applied") == [], (
        "replay acquire emitted before the burst reached the VAD stage"
    )

    # The real pipeline site DOES emit, once, with a before-reset snapshot.
    # Drive a minimal downstream: the processor owns a _VerdictVADAnalyzer
    # (which satisfies _ReportsItsVerdict), and broad_log captures the event.
    processor, replay_analyzer = _replay_processor_with_verdict("speaking", 7, 0.224)
    # Replay analyzer's snapshot is what the emit must carry (not the lease's
    # analyzer above, which is a different VAD instance in production).
    assert replay_analyzer.snapshot()[0] == "speaking"

    async def scenario() -> None:
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]

    _run(scenario())

    applied = _events(broad_log, "voice.vad_params_applied")
    assert len(applied) == 1, f"replay VAD stage did not emit: {applied!r}"
    assert applied[0]["operation"] == "acquire_for_replay", applied[0]
    # Snapshot was before super().process_frame, so outcome is the pre-reset
    # verdict, not the QUIET that set_params produced.
    assert applied[0]["outcome"] == "speaking", applied[0]
    assert applied[0]["count"] == 7, applied[0]
    assert applied[0]["audio_seconds"] == 0.224, applied[0]


def _replay_processor_with_verdict(
    verdict: str, windows: int, seconds: float
) -> tuple[object, _SnapshotAnalyzer]:
    """A _ReplayReleasingVADProcessor wired to a snapshot-capable analyzer.

    Pipecat's real analyzer needs a sample rate before set_params divides by
    it; the helper seeds one so the replay path does not silently no-op.
    """
    from therapy.integrations.pipecat.pipeline import (
        _ReplayReleasingVADProcessor,  # pyright: ignore[reportPrivateUsage]
        _VerdictVADAnalyzer,  # pyright: ignore[reportPrivateUsage]
    )

    class _ReplayVerdictAnalyzer(_VerdictVADAnalyzer, _SnapshotAnalyzer):
        def __init__(self) -> None:
            _VerdictVADAnalyzer.__init__(self, params=vad_params())
            _SnapshotAnalyzer.__init__(self, verdict=verdict)
            self.windows = windows
            self.seconds = seconds
            # Seed the rate that StartFrame would have set; without it
            # VADAnalyzer.set_params would divide by zero and the stage
            # would short-circuit with no observable effect.
            self.set_sample_rate(16_000)
            # set_sample_rate re-derived thresholds and reset state to
            # QUIET; restore the snapshot the test wants the emit to carry.
            self.verdict = verdict
            self.windows = windows
            self.seconds = seconds
            # Make snapshot() return the witness fields, not the base counters.
            self._verdict = self._VerdictVADAnalyzer__dict_get_verdict(verdict)

        def _VerdictVADAnalyzer__dict_get_verdict(self, verdict: str) -> object:
            from pipecat.audio.vad.vad_analyzer import VADState

            return VADState[verdict.upper()]

        def snapshot(self) -> tuple[str, int, float]:
            return self.verdict, self.windows, self.seconds

    analyzer: _SnapshotAnalyzer = _ReplayVerdictAnalyzer()
    # Wire the witness the processor actually reads: _VerdictVADAnalyzer alias
    # is satisfied structurally via snapshot(); keep the same object.
    processor = _ReplayReleasingVADProcessor(analyzer, on_release=lambda: None)
    return processor, analyzer
