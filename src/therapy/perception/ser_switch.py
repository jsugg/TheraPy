"""The switch for voice-tone readings, light enough to read before anything of SER's loads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

SWITCH: Final = "THERAPY_SER_ENABLED"
EXTERNAL_SER_ENV: Final = "THERAPY_EXTERNAL_SER"
OSS_STREAM_LIMIT: Final = 1


def emotion_enabled(env: Mapping[str, str]) -> bool:
    return env.get(SWITCH, "").strip().lower() in {"1", "true", "yes", "on"}


def external_ser_enabled(env: Mapping[str, str]) -> bool:
    """Whether an external supervisor or extension owns `THERAPY_SER_SOCKET`."""
    return env.get(EXTERNAL_SER_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def stream_limit(env: Mapping[str, str]) -> int:
    """Return the active SER live-stream ceiling.

    Standalone OSS runs single-stream SER (`1` active live utterance). Installed
    extensions may supply a higher limit via `Extension.ser_stream_limit`.
    """
    from therapy.extensions import get_extensions

    for extension in get_extensions():
        if extension.ser_stream_limit is not None:
            slots = int(extension.ser_stream_limit(env))
            if not 1 <= slots <= 64:
                raise ValueError("invalid SER stream limit")
            return slots
    return OSS_STREAM_LIMIT
