"""Launch the real test-mode application with a deterministic speech boundary.

Test mode intentionally has no speech recognizer, so raw browser PCM otherwise
ends with the honest terminal disposition ``unheard``. The delivery topology
needs to reach the later persistence-and-acknowledgement boundary without
credentials or network access. This launcher follows the integration lane's
existing seam: when the complete held turn reaches its release marker, it emits
one deterministic transcript through the real pipeline and leaves every
transport, message, persistence, dedupe, and acknowledgement stage unchanged.
"""

from __future__ import annotations

from typing import Protocol, cast

from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from therapy.integrations.pipecat import pipeline


class _ProcessFrame(Protocol):
    """Typed contract for the test boundary's original frame handler."""

    async def __call__(
        self,
        processor: FrameProcessor,
        frame: Frame,
        direction: FrameDirection,
    ) -> None: ...


def _install_deterministic_transcript() -> None:
    """Emit one transcript when a complete buffered browser turn is released."""
    vad_value: object = vars(pipeline).get("_DeterministicTestAudioInput")
    release_value: object = vars(pipeline).get("_ReleaseAudioFrame")
    if not isinstance(vad_value, type) or not isinstance(release_value, type):
        raise RuntimeError("test-mode speech boundary is unavailable")
    vad_type = cast(type[FrameProcessor], vad_value)
    release_type = cast(type[Frame], release_value)
    process_value: object = vars(vad_type).get("process_frame")
    if not callable(process_value):
        raise RuntimeError("test-mode speech boundary cannot process frames")
    original = cast(_ProcessFrame, process_value)

    async def transcribe_complete_turn(
        processor: FrameProcessor,
        frame: Frame,
        direction: FrameDirection,
    ) -> None:
        if not isinstance(frame, release_type):
            await original(processor, frame, direction)
            return
        await processor.push_frame(
            UserStartedSpeakingFrame(),
            FrameDirection.DOWNSTREAM,
        )
        await processor.push_frame(
            TranscriptionFrame(
                text="I am checking that my voice message arrives once.",
                user_id="owner",
                timestamp="2026-07-26T00:00:00.000Z",
                language=None,
            ),
            FrameDirection.DOWNSTREAM,
        )
        await original(processor, frame, direction)
        await processor.push_frame(
            UserStoppedSpeakingFrame(),
            FrameDirection.DOWNSTREAM,
        )

    method_name = "process_frame"
    setattr(vad_type, method_name, transcribe_complete_turn)


def main() -> int:
    """Install the test speech seam before starting the owned server launcher."""
    _install_deterministic_transcript()
    from therapy.server.__main__ import main as server_main

    return server_main()


if __name__ == "__main__":
    raise SystemExit(main())
