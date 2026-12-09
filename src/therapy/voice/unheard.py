"""The say-it-again line this companion used to speak for a wordless recording.

It no longer says it (owner ruling 2026-12-08): a recording with no words gets
an `unheard` status for the client and no reply. The phrases stay so tests can
prove none of them comes back.
"""

from __future__ import annotations

_SAY_AGAIN = {
    "en": "Sorry — I could not make that out. Could you say it again?",
    "es": "Perdona, no logré entenderlo. ¿Puedes repetirlo?",
    "pt": "Desculpa, não consegui entender. Pode repetir?",
}

_FALLBACK = "en"


def what_to_say(language: str) -> str:
    """The retired say-it-again line, in `language` or English."""
    return _SAY_AGAIN.get(language, _SAY_AGAIN[_FALLBACK])
