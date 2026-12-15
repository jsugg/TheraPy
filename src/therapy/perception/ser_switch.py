"""The switch for voice-tone readings, light enough to read before anything of SER's loads."""

from collections.abc import Mapping

SWITCH = "THERAPY_SER_ENABLED"


def emotion_enabled(env: Mapping[str, str]) -> bool:
    return env.get(SWITCH, "").strip().lower() in {"1", "true", "yes", "on"}


def stream_limit(env: Mapping[str, str]) -> int:
    slots = int(env.get("THERAPY_SER_MAX_CONCURRENT_STREAMS", "4"))
    if not 1 <= slots <= 64:
        raise ValueError("invalid SER stream limit")
    return slots
