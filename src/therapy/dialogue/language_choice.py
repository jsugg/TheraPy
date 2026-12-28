"""Reply-language choice: Auto · ES · EN · PT.

Framework-free. The user picks the reply language in the PWA; the choice
arrives over the data channel as a `reply_language` override (`null` = auto)
and lives here as server-authoritative state.

- **Auto (default):** reply in the dominant language of the last user
  phrase — word-level majority via lingua (restricted to es/en/pt), because
  Whisper labels whole utterances only, which is too coarse for
  code-switched phrases. Near-even mixes and empty/undetectable phrases
  keep the language currently in use — no ping-ponging. Before any phrase,
  that is the language of recent conversations, else the app's. An opening too
  short for the detector to name leaves the choice to the model, which reads the
  words itself; a companion's name on its own follows the person.
- **Pinned (es/en/pt):** replies (text and TTS voice) always come back in
  the pinned language. The pin constrains replies only: STT keeps
  auto-detecting for transcripts and the timeline, and the auto choice
  keeps tracking the user underneath, so unpinning restores it.
"""

import re
from dataclasses import dataclass

from lingua import Language, LanguageDetector, LanguageDetectorBuilder

from therapy.dialogue.persona import persona_names
from therapy.dialogue.policy import follow_words_note, language_pin_note
from therapy.perception.stt import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES, is_supported

_LINGUA_TO_CODE = {
    Language.ENGLISH: "en",
    Language.SPANISH: "es",
    Language.PORTUGUESE: "pt",
}

_detector = None


def _build_detector() -> "LanguageDetector":
    """Build the 3-language reply detector with its models already in memory.

    `with_preloaded_language_models` reads the n-gram data off disk at build
    time rather than lazily on the first detect — that lazy read is what put a
    5 s disk hold on the event loop during a reply (`language_choice.label_language`
    is the single most-named on-loop stall in the AC-1 corpus). Building here,
    off the loop during prewarm, makes every later detect a pure in-memory
    computation.
    """
    return (
        LanguageDetectorBuilder.from_languages(*_LINGUA_TO_CODE)
        .with_preloaded_language_models()
        .build()
    )


def _detector_instance():
    """Lazy singleton — built with preloaded models on first use."""
    global _detector
    if _detector is None:
        _detector = _build_detector()
    return _detector


def word_language_counts(text: str) -> dict[str, int]:
    """Word counts per supported language for a (possibly code-switched) phrase.

    lingua segments the text into contiguous same-language sections; summing
    each section's word count gives the word-level majority the reply-language
    rule asks for
    without classifying single words out of context (hopeless for es/pt).
    """
    counts: dict[str, int] = {}
    for section in _detector_instance().detect_multiple_languages_of(text):
        code = _LINGUA_TO_CODE.get(section.language)
        if code:
            counts[code] = counts.get(code, 0) + section.word_count
    return counts


def utterance_language(text: str) -> tuple[str | None, float]:
    """The es/en/pt language of a transcript as a whole, and its confidence.

    The stand-in for Whisper's per-utterance language ID when the recogniser
    has none (Parakeet): one label per utterance, as Whisper gives.
    """
    confidences = _detector_instance().compute_language_confidence_values(text)
    if not confidences or confidences[0].value <= 0.0:
        return None, 0.0
    best = confidences[0]
    return _LINGUA_TO_CODE.get(best.language), best.value


_WEAK_CONFIDENCE = 0.70
_SHORT_SWITCH_WORDS = 6
_ESTABLISHED_SWITCH_MARGIN = 0.25
_NEAR_TIE_MARGIN = 0.015

# Cross-language vocal hesitations that carry no language signal and must neither
# pad a short phrase past MIN_WORDS_TO_SWITCH nor skew lingua toward Spanish
# (field defect 2026-12-28: "Ah, ela fala fácil." scored es=0.5005 vs pt=0.4986).
# Excludes real content words such as "ha", "he", "um", "é", "ahí", and "ahora".
_VOCAL_FILLERS = re.compile(
    r"\b(?:a+h+|e+h+|o+h+|u+h+|h+m+|h+ã+)\b",
    re.IGNORECASE,
)


def _without_names(text: str) -> str:
    """`text` without the companions' names: "Luna" alone reads as Spanish."""
    return re.sub(rf"\b(?:{'|'.join(persona_names())})\b", "", text, flags=re.IGNORECASE)


def _without_fillers(text: str) -> str:
    """Drop pure vocal fillers when real words remain so they cannot skew detection."""
    cleaned = _VOCAL_FILLERS.sub("", text)
    return cleaned if re.search(r"[^\W\d_]", cleaned) else text


def _content_for_detection(text: str) -> str:
    """Words that carry language signal: companion names and vocal fillers stripped."""
    return _without_fillers(_without_names(text))


def _confidence_scores(text: str) -> dict[str, float]:
    """Per-language confidence map from the 3-language detector."""
    return {
        _LINGUA_TO_CODE[c.language]: c.value
        for c in _detector_instance().compute_language_confidence_values(text)
        if c.language in _LINGUA_TO_CODE
    }


def names_its_language(text: str) -> bool:
    """Whether the words are enough for the detector to tell which language they are in."""
    return utterance_language(_content_for_detection(text))[1] >= _WEAK_CONFIDENCE


def dominant_language(text: str, current: str) -> str:
    """Dominant language; ties, shared acknowledgements and uncertainty keep `current`."""
    text = _content_for_detection(text)
    words = re.findall(r"[^\W\d_]+", text.casefold())
    if len(words) == 1 and words[0] in {"ok", "okay"}:
        return current
    counts = word_language_counts(text)
    if not counts:
        return current
    # The segmenter only splits reliably between lexically distinct languages.
    # Between es and pt it cuts monolingual speech at shared cognates ("Não,
    # acho que vai-- ela vai instalar" came back as Spanish inside a pt 0.94
    # utterance), so their sections count as one bloc against English and the
    # whole utterance decides which of the two it is.
    english = counts.get("en", 0)
    iberian = counts.get("es", 0) + counts.get("pt", 0)
    if english and iberian:
        if english == iberian:
            return current
        if english > iberian:
            return "en"
    confidences = _detector_instance().compute_language_confidence_values(text)
    if not confidences or (len(words) == 1 and confidences[0].value < _WEAK_CONFIDENCE):
        return current
    if english and iberian:
        return next(
            code
            for code in (_LINGUA_TO_CODE[c.language] for c in confidences)
            if code != "en"
        )
    best = _LINGUA_TO_CODE.get(confidences[0].language, current)
    if current and best != current:
        scores = {_LINGUA_TO_CODE[c.language]: c.value for c in confidences}
        if confidences[0].value - scores.get(current, 0.0) < _NEAR_TIE_MARGIN:
            return current
    return best


@dataclass(frozen=True, slots=True)
class ReplyLanguageBaseline:
    auto: str
    established: bool


class ReplyLanguage:
    """Server-authoritative reply-language state: auto tracking + user pin."""

    def __init__(
        self, initial: str = DEFAULT_LANGUAGE, established: bool = False
    ) -> None:
        """Args:
        initial: Reply language before the user has said anything.
        established: Whether `initial` reflects actual conversation history
            (a resumed session) rather than a cold default — an established
            language only yields to the full switch-hysteresis rule.
        """
        self._auto = initial
        self._pin: str | None = None
        self._established = established
        self._known: str | None = None
        self._last_reply: str | None = None
        self._unsure = False

    def note_known_language(self, language: str | None) -> None:
        """What the person is known to use, for a conversation whose words do not say.

        English is everyone's default, so it never displaces another language.
        """
        if language is None or not is_supported(language) or self._established:
            return
        if self._known in (None, DEFAULT_LANGUAGE):
            self._auto = self._known = language

    def note_reply(self, language: str) -> None:
        """Record the language the last reply actually came back in."""
        self._last_reply = language
        if self.unsure and is_supported(language):
            # The model read the words the detector could not: the conversation is in this language.
            self._auto, self._established, self._unsure = language, True, False

    def drifted(self, expected: str) -> bool:
        """Whether the last reply came back in a language other than `expected`."""
        return self._last_reply not in (None, expected)

    @property
    def language(self) -> str:
        """The language the next reply must be written and voiced in."""
        return self._pin or self._auto

    @property
    def pinned(self) -> str | None:
        return self._pin

    @property
    def unsure(self) -> bool:
        """Whether an opening message says too little for the detector to name its language."""
        return self._unsure and self._pin is None

    @property
    def follow_words(self) -> str:
        """The note that leaves the reply language to the model, which reads the words itself."""
        return follow_words_note(self._known)

    @property
    def baseline(self) -> ReplyLanguageBaseline:
        return ReplyLanguageBaseline(self._auto, self._established)

    @staticmethod
    def _transition(outcome: str) -> None:
        """Finite reply-language transition evidence — only on
        state change, never the language code itself as a free value."""
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_language_transitions_total",
            1,
            {"kind": "reply_language", "outcome": outcome},
        )

    def set_pin(self, code: str | None) -> str:
        """Pin the reply language (`None` = back to auto); returns the result."""
        if code is not None and code not in SUPPORTED_LANGUAGES:
            self._transition("unsupported")
            raise ValueError(f"Unsupported reply language: {code!r}")
        if code != self._pin:
            self._transition("pinned" if code else "auto")
        self._pin = code
        return self.language

    # A quoted foreign fragment ("what I said was 'muriendo de sueño'"), a
    # courtesy ("Thanks.") or a VAD-clipped shard must not flip the conversation
    # language. Phrases shorter than this keep the current language — deliberate
    # switches are full sentences (both normative examples are 6+ words).
    MIN_WORDS_TO_SWITCH = 4

    def note_phrase(self, text: str, heard: str | None = None) -> str:
        """Track a user phrase; returns the reply language for this turn.

        `heard` is the language the recogniser, or a typed message's label, gave it: it helps
        with an unclear opening, never in an established conversation.

        The auto choice updates even while pinned, so unpinning resumes
        from the user's actual current language, not a stale one.

        Switch hysteresis only applies once a language is established: a
        conversation-opening "¡Hola! ¿Cómo estás?" is three words — the
        cold-start default must yield to the first detectable phrase, or
        the greeting gets answered in English (field test 2026-07-10).
        """
        return self.recompute_coalesced_turn(self.baseline, text, heard)

    def recompute_coalesced_turn(
        self, base: ReplyLanguageBaseline, text: str, heard: str | None = None
    ) -> str:
        """Read the complete utterance using the state before its first fragment."""
        auto, established = base.auto, base.established
        content = _content_for_detection(text)
        total = sum(word_language_counts(content).values())
        clear = bool(total) and names_its_language(text)
        unsure = not established and not clear
        if self._known and text.strip() and not re.search(r"[^\W\d_]", _without_names(text)):
            unsure = False
        if total:
            detected = dominant_language(text, current="")
            short = total < self.MIN_WORDS_TO_SWITCH
            if unsure and short:
                # The detector mixes up short Spanish and Portuguese, seldom English with either.
                if heard is not None and is_supported(heard):
                    detected = heard
                elif not detected or DEFAULT_LANGUAGE not in (detected, self._known):
                    detected = self._known or detected
            if detected and (not established or not short):
                if established and detected != auto and not clear:
                    # Switching an established conversation requires conviction,
                    # never a low-confidence lingua split between sister languages.
                    scores = _confidence_scores(content)
                    margin = scores.get(detected, 0.0) - scores.get(auto, 0.0)
                    if (
                        heard == auto
                        or margin < _NEAR_TIE_MARGIN
                        or (total < _SHORT_SWITCH_WORDS and margin < _ESTABLISHED_SWITCH_MARGIN)
                    ):
                        detected = auto
                auto, established = detected, True
        previous = self._auto
        self._auto, self._established, self._unsure = auto, established and not unsure, unsure
        if auto != previous:
            self._transition("changed")
        return self.language


def reply_language_override_effect(
    code: str | None, reply: str, relay_language: str | None
) -> tuple[str | None, str | None]:
    """Effect of a client `reply_language` override on the pipeline.

    The PWA replays its selector on every connect and on every change. This
    returns `(tts_language, note)`: re-voice the TTS to `tts_language` when it
    is not None, and append `note` to the LLM context when it is not None.

    Auto mode (`code` falsy) follows the user and must assert **nothing**. On
    a fresh connect the relay language is still unset while auto defaults to
    English, so asserting the auto choice injected an English "the user is now
    speaking English" anchor ahead of the first turn — a small model then
    answered a Spanish greeting in English (field test 2026-07-11). Only an
    explicit pin anchors the reply language; auto is handled per turn as the
    user actually speaks.
    """
    if not code:
        return None, None
    return (reply if reply != relay_language else None), language_pin_note(reply)


# Reply language is es/en/pt (above). The DISPLAY tag, though, should name a
# turn's language honestly even when it is out of scope — German shown as "de",
# not forced onto Portuguese (field test 2026-07-11). This broader detector
# backs only the shown/stored tag; it never changes which language a reply is
# written in (an out-of-scope tag keeps the reply in the conversation's
# language). Kept to languages a user of this app might plausibly speak.
_LABEL_TO_CODE = {
    Language.ENGLISH: "en",
    Language.SPANISH: "es",
    Language.PORTUGUESE: "pt",
    Language.GERMAN: "de",
    Language.FRENCH: "fr",
    Language.ITALIAN: "it",
    Language.ARABIC: "ar",
}

_label_detector = None


def _build_label_detector() -> "LanguageDetector":
    """Build the 7-language display-tag detector with models preloaded.

    Same rationale as `_build_detector`: the per-language n-gram read is moved
    to build time, so `label_language` never pays it on the reply/transcript
    path. The 7-language set is deliberately broader than the reply set — it
    backs only the honest display tag, never which language a reply is written
    in.
    """
    return (
        LanguageDetectorBuilder.from_languages(*_LABEL_TO_CODE)
        .with_preloaded_language_models()
        .build()
    )


def _label_detector_instance():
    global _label_detector
    if _label_detector is None:
        _label_detector = _build_label_detector()
    return _label_detector


def preload_language_models() -> None:
    """Build both detectors with models in memory, off the reply path.

    The preloaded builds read every n-gram model off disk here, so the first
    reply/transcript never pays that cost on the event loop (it previously
    caused a 5 s on-loop stall). Call from the prewarm worker thread.
    """
    _detector_instance()
    _label_detector_instance()


def supported_language(text: str) -> str | None:
    """The es/en/pt language of words a recogniser tagged as one TheraPy does not speak.

    None when the words are in that other language. A short "Oi, Luna. Bom dia!" comes
    back tagged Italian; its words are still Portuguese.
    """
    if label_language(_without_names(text), "") not in ("", *SUPPORTED_LANGUAGES):
        return None
    if len(re.findall(r"[^\W\d_]+", _without_names(text))) < ReplyLanguage.MIN_WORDS_TO_SWITCH:
        # Too short to tell another language from es/en/pt: the tag alone is not believed.
        return dominant_language(text, "") or None
    confidences = _label_detector_instance().compute_language_confidence_values(_without_names(text))
    # Dutch, Polish or Swedish, which the detector does not know, stay under this.
    if not confidences or confidences[0].value < 0.40:
        return None
    best = _LABEL_TO_CODE.get(confidences[0].language)
    return dominant_language(text, best) if best is not None and is_supported(best) else None


def label_language(text: str, fallback: str, min_confidence: float = 0.70) -> str:
    """Honest display/storage tag for a user turn's text (may be out of scope).

    Whisper's per-utterance language ID and the es/en/pt reply detector both
    mislabel out-of-scope speech (German heard as `pt`, or unlabeled). A
    broader detector over the transcript names it correctly for the tag only.
    Short or low-confidence text keeps `fallback`, so labels don't flap on a
    stray word; the reply language is never affected.

    The reply gate reuses this same detector (see pipeline `_language_of`):
    routing the gate to the narrower 3-language detector would let an
    out-of-scope reply — e.g. an LLM that emits German in an auto-EN session —
    fall back to the expected language and slip past the withhold check. The
    regression `test_regression_german_reply_never_reaches_transcript_or_tts`
    pins that guard, so the broader detector stays on the reply path.
    """
    stripped = text.strip() if text else ""
    if not stripped:
        return fallback
    confidences = _label_detector_instance().compute_language_confidence_values(
        stripped
    )
    if confidences:
        best = confidences[0]
        code = _LABEL_TO_CODE.get(best.language)
        if code and best.value >= min_confidence:
            return code
    return fallback
