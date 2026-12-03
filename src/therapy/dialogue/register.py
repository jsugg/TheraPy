"""Conversation-owned register selection from text and mapped voice estimates."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from therapy.perception.emotion import EmotionFrame
from therapy.perception.emotion_adapter import TurnEmotion, from_record
from therapy.perception.emotion_mapping import EmotionMapping, ProductEmotion

type Register = Literal["neutral", "supportive", "direct"]
type AvatarRegisterState = Literal["neutral", "supportive", "engaged"]


@dataclass(frozen=True)
class RegisterProfile:
    tone: str
    pace: Literal["steady", "slow", "brisk"]
    challenge: Literal["low", "none", "moderate"]
    avatar_state: AvatarRegisterState
    instruction: str


_PROFILES: dict[Register, RegisterProfile] = {
    "neutral": RegisterProfile(
        "warm",
        "steady",
        "low",
        "neutral",
        "Current register: neutral. Use a warm tone and steady pace. Validate first; "
        "keep challenge low and check readiness before pushing. State estimates are "
        "uncertain; do not claim to know the user's feelings.",
    ),
    "supportive": RegisterProfile(
        "gentle",
        "slow",
        "none",
        "supportive",
        "Current register: supportive. Use a gentle tone and slow pace, with short "
        "sentences and room to pause. Validate and ground; do not challenge or "
        "confront. State estimates are uncertain; do not claim to know the user's feelings.",
    ),
    "direct": RegisterProfile(
        "direct",
        "brisk",
        "moderate",
        "engaged",
        "Current register: direct. Use a direct tone and brisk pace. Validate first, "
        "then offer one concrete question or moderate challenge tied to the user's "
        "own goals. Never confront a dysregulated user. State estimates are uncertain; "
        "do not claim to know the user's feelings.",
    ),
}

_DISTRESS = re.compile(
    r"\b(?:i(?:'m| am)|i feel) (?:really |very |so )?"
    r"(?:(?:ready|grounded|energized|happy)[\s,;:.!?]+(?:but|and) )?"
    r"(?:overwhelmed|overloaded|exhausted|panicking|distressed|low)\b"
    r"|\bi (?:can't|cannot) cope\b|\bplease slow down\b"
    r"|\b(?:estoy|me siento) (?:desbordad[oa]|abrumad[oa]|agotad[oa])\b"
    r"|\b(?:estou|me sinto) (?:sobrecarregad[oa]|exaust[oa])\b"
    r"|\bnão consigo lidar\b"
)
_NOT_READY = re.compile(
    r"\bi(?:'m not| am not| (?:don't|do not) feel) (?:ready|grounded|energized)\b"
    r"|\bno estoy (?:preparad[oa]|list[oa])\b|\bnão estou pront[oa]\b"
)
_READY = re.compile(
    r"\b(?:i(?:'m| am)|i feel) (?:ready|grounded|energized)\b"
    r"|\bestoy (?:preparad[oa]|list[oa])\b|\bestou pront[oa]\b"
)
_DISTRESSED_EMOTIONS = frozenset({"angry", "fearful", "sad", "disgust"})
_READY_EMOTIONS = frozenset({"calm", "happy"})


def register_profile(register: Register) -> RegisterProfile:
    return _PROFILES[register]


class AdaptiveRegister:
    """Use one instance per conversation, called once for each ordered user turn.

    `grounded` must come from stable user-model/context evidence, never SER alone.
    Distress softens immediately; other usable cues must agree on two consecutive
    turns. Missing evidence clears stale state rather than retaining challenge.
    """

    def __init__(self, mapping: EmotionMapping) -> None:
        self._mapping = mapping
        self._current: Register = "neutral"
        self._pending: Register | None = None

    def _project(self, emotion: object) -> ProductEmotion | None:
        if (
            not isinstance(emotion, TurnEmotion)
            or emotion.status != "ok"
            or not isinstance(emotion.frame, EmotionFrame)
            or not isinstance(emotion.record, Mapping)
        ):
            return None
        try:
            checked = from_record(
                emotion.turn_id,
                emotion.frame.start_s,
                emotion.frame.end_s,
                emotion.record,
            )
            frame = checked.frame
            if frame is None or checked.record is None or frame != emotion.frame:
                return None
            confidence = checked.record.get("confidence")
            top = checked.record.get("top_label")
            if (
                not isinstance(confidence, int | float)
                or isinstance(confidence, bool)
                or not 0.7 <= confidence <= 1
                or not isinstance(top, str)
                or frame.raw_labels[top] < max(frame.raw_labels.values())
            ):
                return None
            return self._mapping.project(checked)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None

    def update(
        self,
        *,
        text: object = "",
        emotion: object = None,
        grounded: object = False,
    ) -> Register:
        text = (
            " ".join(text.casefold().replace("’", "'").split())
            if isinstance(text, str)
            else ""
        )
        grounded = grounded is True
        product = self._project(emotion)
        if _DISTRESS.search(text) or (
            product is not None and product.emotion in _DISTRESSED_EMOTIONS
        ):
            self._current, self._pending = "supportive", None
            return self._current
        ready = bool(_READY.search(text)) or (
            product is not None and product.emotion in _READY_EMOTIONS
        )
        if (
            _NOT_READY.search(text)
            or (product is None and not ready)
            or (self._current == "direct" and not grounded)
        ):
            self._current, self._pending = "neutral", None
            return self._current
        candidate: Register = "direct" if ready and grounded else "neutral"
        if candidate == self._current:
            self._pending = None
        elif candidate == self._pending:
            self._current, self._pending = candidate, None
        else:
            self._pending = candidate
        return self._current
