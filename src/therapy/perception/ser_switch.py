"""The switch for voice-tone readings, light enough to read before anything of SER's loads."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Final

SWITCH: Final = "THERAPY_SER_ENABLED"
PROMPT_NOTES_SWITCH: Final = "THERAPY_SER_PROMPT_NOTES"
EXTERNAL_SER_ENV: Final = "THERAPY_EXTERNAL_SER"
OSS_STREAM_LIMIT: Final = 1
_FALSY: Final = frozenset({"0", "false", "no", "off"})


def emotion_enabled(env: Mapping[str, str]) -> bool:
    return env.get(SWITCH, "").strip().lower() in {"1", "true", "yes", "on"}


def emotion_prompt_notes_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Whether categorical voice-tone notes are injected into LLM prompts.

    Defaults to True so existing sessions keep current behavior. Set
    `THERAPY_SER_PROMPT_NOTES=0` (or `false`/`no`/`off`) to run SER in
    shadow-recording mode: recordings are still analysed and stored in SQLite,
    while neither same-turn nor late-carryover voice-tone notes reach replies.
    """
    source = os.environ if env is None else env
    return source.get(PROMPT_NOTES_SWITCH, "1").strip().lower() not in _FALSY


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
