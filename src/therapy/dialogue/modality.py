"""Reply-modality policy: voice-first replies, explicit mute wins.

Framework-free. Voice replies are expected after both typed and spoken turns.
The explicit speaker control may mute them. The Pipecat pipeline consults this
state to tell the LLM/TTS stage whether to synthesize the upcoming reply.
"""

VOICE = "voice"
TEXT = "text"


class ReplyModality:
    """Tracks input modality and speaker override; decides if replies speak."""

    def __init__(self) -> None:
        self._last_input: str = VOICE
        self._override: bool | None = None  # None preserves the voice-on default.

    @property
    def speak(self) -> bool:
        """Whether the next reply should be synthesized to speech."""
        if self._override is not None:
            return self._override
        return True

    @property
    def last_input(self) -> str:
        """Return the finite modality of the most recent accepted user turn."""
        return self._last_input

    @staticmethod
    def _transition(outcome: str) -> None:
        """Finite modality transition evidence — state change only."""
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_language_transitions_total",
            1,
            {"kind": "modality", "outcome": outcome},
        )

    def note_turn(self, modality: str) -> bool:
        """Record a user turn's modality; returns the resulting `speak`."""
        if modality not in (VOICE, TEXT):
            self._transition("invalid")
            raise ValueError(f"Unknown modality: {modality!r}")
        if modality != self._last_input:
            self._transition("changed")
        self._last_input = modality
        return self.speak

    def set_override(self, enabled: bool | None) -> bool:
        """Set (or clear, with None) the user's speaker override."""
        if enabled != self._override:
            self._transition("pinned" if enabled is not None else "auto")
        self._override = enabled
        return self.speak
