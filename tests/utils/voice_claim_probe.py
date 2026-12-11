"""Bounded passive evidence for a voice whose claim expires during synthesis.

Only the test that installs this probe is observed. Wrappers call the original
methods and callbacks once, preserve their results, and propagate exceptions.
Producer entry and supervisor-matched progress are separate observations.
Snapshots before and after a method are separate reads, not one transaction.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Any, cast

import pytest
from pipecat.frames.frames import Frame, TTSAudioRawFrame, TTSStartedFrame
from pipecat.processors.frame_processor import FrameDirection

from therapy.integrations.pipecat import pipeline
from therapy.memory.store import VoiceIntakeRecord


class VoiceClaimProbe:
    """Observe hold bookkeeping and synthesis without changing their decisions."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._events: deque[dict[str, object]] = deque(maxlen=2048)
        self._count = 0
        self._lock = threading.Lock()
        probe = self
        holds_type = pipeline._ClaimHolds  # pyright: ignore[reportPrivateUsage]
        real_hold, real_again, real_due = (
            holds_type.hold,
            holds_type.hold_again,
            holds_type.due,
        )

        def hold(holds: Any, *args: Any, **kwargs: Any) -> None:
            real_hold(holds, *args, **kwargs)
            snapshot = probe._snapshot(holds)
            if snapshot:
                probe.note("hold", holds=snapshot)

        def again(holds: Any, *args: Any, **kwargs: Any) -> None:
            before = probe._snapshot(holds)
            real_again(holds, *args, **kwargs)
            probe.note("renew", before=before, after=probe._snapshot(holds))

        def due(holds: Any, now: float) -> Any:
            before = probe._snapshot(holds)
            result = real_due(holds, now)
            if before or result[1]:
                probe.note(
                    "due",
                    read_at=now,
                    before=before,
                    claims=result[0],
                    lapsed=[probe._describe(item) for item in result[1]],
                    after=probe._snapshot(holds),
                )
            return result

        monkeypatch.setattr(holds_type, "hold", hold)
        monkeypatch.setattr(holds_type, "hold_again", again)
        monkeypatch.setattr(holds_type, "due", due)

        voice_type = pipeline._DeterministicTestTTS  # pyright: ignore[reportPrivateUsage]
        real_synthesize = voice_type._synthesize  # pyright: ignore[reportPrivateUsage]

        async def synthesize(
            voice: Any, context_id: str, direction: FrameDirection
        ) -> None:
            probe.note("producer_entry", context_id=context_id)
            await real_synthesize(voice, context_id, direction)

        monkeypatch.setattr(voice_type, "_synthesize", synthesize)

        class ObservedSupervisor(pipeline._SynthesisExecutionSupervisor):  # pyright: ignore[reportPrivateUsage]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                observed = cast(Any, self)
                real_started = observed._on_started
                real_progress = observed._on_progress

                async def started(execution: Any) -> bool:
                    identity = probe._execution(execution)
                    probe.note("start_enter", **identity)
                    accepted: bool = await real_started(execution)
                    probe.note("start_result", accepted=accepted, **identity)
                    return accepted

                def progress(execution: Any) -> None:
                    identity = probe._execution(execution)
                    probe.note(
                        "matched_audio",
                        context_id=observed._execution_contexts.get(
                            execution.execution_id
                        ),
                        **identity,
                    )
                    real_progress(execution)
                    probe.note("progress_return", **identity)

                observed._on_started = started
                if real_progress is not None:
                    observed._on_progress = progress

            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame)):
                    probe.note(
                        "supervisor_input",
                        frame=type(frame).__name__,
                        context_id=frame.context_id,
                        direction=direction.name,
                    )
                await super().process_frame(frame, direction)

        monkeypatch.setattr(
            pipeline, "_SynthesisExecutionSupervisor", ObservedSupervisor
        )

    @staticmethod
    def _execution(execution: Any) -> dict[str, object]:
        return {"execution_id": execution.execution_id, "turn_id": execution.turn_id}

    @staticmethod
    def _describe(hold: Any) -> dict[str, object]:
        return {
            "subject": hold.subject,
            "claim": hold.claim,
            "phase": hold.phase,
            "taken_at": hold.taken_at,
            "renew_until": hold.renew_until,
        }

    def _snapshot(self, holds: Any) -> list[dict[str, object]]:
        with holds._lock:
            return [
                self._describe(hold)
                for held in holds._holds.values()
                for hold in held
                if hold.subject[0] == "voice"
            ]

    def note(self, kind: str, **fields: object) -> None:
        at = time.monotonic()
        thread = threading.get_ident()
        with self._lock:
            self._count += 1
            self._events.append(
                {"seq": self._count, "at": at, "thread": thread, "kind": kind, **fields}
            )

    def dump(self) -> str:
        with self._lock:
            evidence = {
                "clock": "time.monotonic",
                "dropped": self._count - len(self._events),
                "events": list(self._events),
            }
        return json.dumps(evidence, separators=(",", ":"))


def stored_lease_renewal(
    *, token: str, before: VoiceIntakeRecord | None, entered_wall: float,
    effective_lease_s: float, after: VoiceIntakeRecord | None,
    observed_wall: float, returned_wall: float, closed_wall: float | None = None,
) -> dict[str, object]:
    """One renewal in the isolated, sequential, sole-renewer test.

    BEGIN IMMEDIATE precedes the store's wall read, and MAX(old, now+lease)
    means only a strictly increased same-token expiry identifies grant time.
    Unchanged expiry says nothing about this call's grant. Reads are separate;
    callers must serialize observations and account for a closing window.
    """
    def row(record: VoiceIntakeRecord | None) -> dict[str, object] | None:
        if record is None:
            return None
        return {"token": record.claim_token, "state": record.state,
                "expiry": record.claim_expires_at}

    old = None if before is None else before.claim_expires_at
    new = None if after is None else after.claim_expires_at
    in_window = closed_wall is None or entered_wall < closed_wall
    valid_before = (before is not None and before.claim_token == token
                    and before.state == "transcribed" and old is not None)
    invalid = "missing_or_changed_entry_claim" if in_window and not valid_before else None
    grant = None
    if (valid_before and old is not None and after is not None
            and after.claim_token == token and after.state == "transcribed"
            and new is not None and new > old):
        grant = new - effective_lease_s
        if not entered_wall <= grant <= returned_wall:
            invalid = "inferred_grant_outside_real_call"
    gap = None
    if in_window and valid_before and old is not None:
        if old <= entered_wall:
            gap = "expired_at_entry"
        elif (grant is not None and grant >= old
              and (closed_wall is None or old < closed_wall)):
            gap = "expired_during_write_wait"
        elif (new is not None and after is not None and after.claim_token == token
              and new <= observed_wall
              and (closed_wall is None or new < closed_wall)):
            gap = "expired_after_renewal"
    return {"before": row(before), "entered_wall": entered_wall,
            "effective_lease_s": effective_lease_s, "after": row(after),
            "returned_wall": returned_wall, "observed_wall": observed_wall,
            "closed_wall": closed_wall, "token": token,
            "grant_wall_inferred": grant, "gap": gap, "invalid": invalid,
            "snapshots": "separate_reads_not_atomic"}
