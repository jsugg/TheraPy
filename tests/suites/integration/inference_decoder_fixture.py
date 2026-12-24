"""Process fixture used by the inference service integration tests."""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path

from therapy.inference.types import DecodedUtterance
from therapy.perception.stt import TranscriptQuality, classify_whisper_quality


class FileControlledDecoder:
    """Record each decode and optionally wait for a file-based release."""

    def __init__(self) -> None:
        delay = float(os.environ.get("THERAPY_INFERENCE_FIXTURE_WARM_DELAY_S", "0"))
        if delay > 0:
            time.sleep(delay)
        pid_path = os.environ.get("THERAPY_INFERENCE_FIXTURE_PID_PATH")
        if pid_path:
            destination = Path(pid_path)
            staged = destination.with_suffix(".tmp")
            staged.write_text(str(os.getpid()))
            staged.replace(destination)

    def __call__(
        self, audio: bytes, no_speech: float, language: str | None
    ) -> dict[str, object]:
        marker = audio.rstrip(b"\0").decode("ascii")
        log_path = Path(os.environ["THERAPY_INFERENCE_FIXTURE_LOG_PATH"])
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(marker + "\n")
            stream.flush()
        if marker.startswith("hold"):
            release = Path(os.environ["THERAPY_INFERENCE_FIXTURE_RELEASE_PATH"])
            deadline = time.monotonic() + 10.0
            while not release.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("fixture release did not arrive")
                time.sleep(0.01)
        return {
            "text": marker,
            # Echoes the hint, so a test can see whether it reached the decoder.
            "language": language or "en",
            "language_probability": 1.0,
            "segments": 1,
            "implausible": 0,
            "rejected": False,
            "rejected_by": [],
            "peak_no_speech_prob": 0.0,
            "lowest_avg_logprob": 0.0,
            "peak_compression_ratio": 0.0,
            "no_speech_threshold": no_speech,
            **({"quality": "low"} if marker == "low-words" else {}),
        }


#: What the stand-in hears once its first decode has hung: the words a re-decode
#: of the same recording must bring back.
HEARD_AFTER_A_HANG = "I had a long day"
#: The longest the hung decode holds, should nothing end its process first.
_HANG_CEILING_S = 25.0


class HangsOnceDecoder:
    """Hang the first decode any service process is given; answer every later one.

    "First" is across processes: the first caller creates `<log>.hung`, so the
    replacement of the process that hung hears the same recording at once. Each
    decode records `hung:<pid>` or `heard:<pid>` in the fixture log. The hang
    sleeps with the GIL released, as a stuck native decode does.
    """

    def __call__(
        self, audio: bytes, no_speech: float, language: str | None
    ) -> dict[str, object]:
        del audio
        log_path = Path(os.environ["THERAPY_INFERENCE_FIXTURE_LOG_PATH"])
        try:
            log_path.with_suffix(".hung").open("x").close()
        except FileExistsError:
            first = False
        else:
            first = True
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"{'hung' if first else 'heard'}:{os.getpid()}\n")
            stream.flush()
        if first:
            time.sleep(_HANG_CEILING_S)
            raise TimeoutError("the hung stand-in decode was never ended")
        return {
            "text": HEARD_AFTER_A_HANG,
            "language": language or "en",
            "language_probability": 0.99,
            "segments": 1,
            "implausible": 0,
            "rejected": False,
            "rejected_by": [],
            "peak_no_speech_prob": 0.0,
            "lowest_avg_logprob": 0.0,
            "peak_compression_ratio": 0.0,
            "no_speech_threshold": no_speech,
        }


class UnsupportedFirstDecoder:
    """Answer the first decode, across processes, as an unsupported language whose
    words died in the filter; hear every later one.

    The pipeline answers that first result with a redecode anchored to the
    conversation's language, under the same claim. Each decode records
    `unsupported:<pid>` or `heard:<pid>` in the fixture log.
    """

    def __call__(
        self, audio: bytes, no_speech: float, language: str | None
    ) -> dict[str, object]:
        del audio
        log_path = Path(os.environ["THERAPY_INFERENCE_FIXTURE_LOG_PATH"])
        try:
            log_path.with_suffix(".unsupported").open("x").close()
        except FileExistsError:
            first = False
        else:
            first = True
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"{'unsupported' if first else 'heard'}:{os.getpid()}\n")
            stream.flush()
        return {
            "text": "" if first else HEARD_AFTER_A_HANG,
            "language": "ko" if first else (language or "en"),
            "language_probability": 0.99,
            "segments": 1,
            "implausible": 1 if first else 0,
            "rejected": False,
            "rejected_by": [],
            "peak_no_speech_prob": 0.0,
            "lowest_avg_logprob": 0.0,
            "peak_compression_ratio": 0.0,
            "no_speech_threshold": no_speech,
        }


class NoAudioSynthesizer:
    """Provide a warm synthesis model for recognition-only service tests."""

    voices_artifact = "no-audio"

    def bind(self, voice: str) -> str:
        return voice

    def prepare(self, voice: object, text: str, language: str) -> list[object]:
        del voice, text, language
        return []

    def synthesize(self, batch: object) -> tuple[object, int]:
        del batch
        raise AssertionError("recognition-only fixture synthesized audio")


def create_decoder() -> FileControlledDecoder:
    """Build the file-controlled decoder."""
    return FileControlledDecoder()


def create_decoder_that_hangs_once() -> HangsOnceDecoder:
    """Build the decoder whose first decode, across processes, hangs."""
    return HangsOnceDecoder()


def create_decoder_unsupported_first() -> UnsupportedFirstDecoder:
    """Build the decoder whose first answer, across processes, is unsupported."""
    return UnsupportedFirstDecoder()


class FailingDecoder:
    """A live decoder that accepts the request but produces no usable result."""

    def __call__(self, audio: bytes, no_speech: float, language: str | None) -> dict[str, object]:
        raise ValueError("fixture decoder failed after admission")


def create_failing_decoder() -> FailingDecoder:
    """Build the decoder that fails without harming service readiness."""
    return FailingDecoder()


def create_synthesizer() -> NoAudioSynthesizer:
    """Build the recognition-only synthesis fixture."""
    return NoAudioSynthesizer()


class ShortAudioSynthesizer(NoAudioSynthesizer):
    """Voice every reply as a tenth of a second of audio, so its voice ends."""

    voices_artifact = "short-audio"

    def prepare(self, voice: object, text: str, language: str) -> list[object]:
        del voice, language
        return [text]

    def synthesize(self, batch: object) -> tuple[object, int]:
        import numpy as np

        del batch
        return np.full(2_400, 0.1, dtype=np.float32), 24_000


def create_audio_synthesizer() -> ShortAudioSynthesizer:
    """Build the synthesis fixture that voices its replies."""
    return ShortAudioSynthesizer()


def read_markers(path: Path) -> list[str]:
    """Read complete marker lines emitted by the fixture."""
    if not path.exists():
        return []
    return path.read_text().splitlines()

WHOLE_TURN_PARTS = (b"quiet opening " * 200, b"plausible speech" * 200)
WHOLE_TURN_PCM = b"".join(WHOLE_TURN_PARTS)
WHOLE_TURN_TEXT = "I have been thinking about what you said last week."
CLEAN_TURN_TEXT = "I remember what you said last week."


class WholeTurnDecoder:
    """Witness exactly which recording and language reached the native edge."""

    def __call__(
        self, pcm: bytes, _no_speech: float, language: str | None,
    ) -> DecodedUtterance:
        log = Path(os.environ["THERAPY_INFERENCE_FIXTURE_LOG_PATH"])
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"{hashlib.sha256(pcm).hexdigest()} {language}\n")
        failing = log.with_suffix(".fail-whole").exists()
        opening, remainder = WHOLE_TURN_PARTS
        if failing and pcm == WHOLE_TURN_PCM:
            raise ValueError("the required whole-turn decode failed")
        text = {
            opening: "I remember" if log.with_suffix(".keep-parts").exists() else "",
            remainder: "" if log.with_suffix(".reject-parts").exists() else "what you said last week.",
            WHOLE_TURN_PCM: "" if log.with_suffix(".empty-whole").exists() else WHOLE_TURN_TEXT,
        }[pcm]
        return DecodedUtterance(
            text, "en", 0.99, 1, int(not text), pcm != WHOLE_TURN_PCM and not text,
            no_speech_threshold=_no_speech,
        )


def create_whole_turn_decoder() -> WholeTurnDecoder:
    return WholeTurnDecoder()


#: Two recordings said close together, told apart by their own PCM; the first's
#: decode waits for a release file beside the log, so a test can place the second
#: before or after the first's reply is dispatched.
FIRST_CLOSE_PCM = b"first close message " * 400
SECOND_CLOSE_PCM = b"second, said close behind " * 320
FIRST_CLOSE_TEXT = "I had a long day"
SECOND_CLOSE_TEXT = "and I am tired"
FIELD_PT_TEXT = "Gente, pergunta. Acho que não. Talvez foi por aí pooor..."
FIELD_ES_TAIL = "Sí, la cual se humanó."
FIELD_ES_SWITCH = "Hola, podemos hablar en español por favor?"
THIRD_CLOSE_PCM = b"a third, after a pause " * 300
THIRD_CLOSE_TEXT = "and work keeps piling up"


class CloseMessagesDecoder:
    def __call__(self, pcm: bytes, _no_speech: float, language: str | None) -> DecodedUtterance:
        log = Path(os.environ["THERAPY_INFERENCE_FIXTURE_LOG_PATH"])
        which, text = (
            ("first", FIRST_CLOSE_TEXT) if pcm.endswith(FIRST_CLOSE_PCM)
            else ("second", SECOND_CLOSE_TEXT) if pcm.endswith(SECOND_CLOSE_PCM)
            else ("third", THIRD_CLOSE_TEXT) if pcm.endswith(THIRD_CLOSE_PCM)
            else ("other", "")
        )
        fixture = os.environ.get("THERAPY_INFERENCE_CLOSE_LANGUAGE_FIXTURE")
        if fixture:
            phrases = {
                "first": (FIELD_PT_TEXT, "pt"),
                "second": (FIELD_ES_TAIL, "es"),
                "third": (FIELD_ES_SWITCH, "es"),
            }
            if fixture == "reverse":
                phrases["first"], phrases["second"] = phrases["second"], phrases["first"]
            text, language = phrases.get(which, (text, language))
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"start {which}\n")
        # The second is held only when a test asks for it (`.hold-second`).
        if which == "first" or (which == "second" and log.with_suffix(".hold-second").exists()):
            release = log.with_suffix(f".release-{which}")
            deadline = time.monotonic() + 30.0
            while not release.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"the {which} close message was never released")
                time.sleep(0.01)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"done {which}\n")
        return DecodedUtterance(
            text, language or "en", 0.99, 1, int(not text), not text,
            no_speech_threshold=_no_speech,
        )


def create_close_messages_decoder() -> CloseMessagesDecoder:
    return CloseMessagesDecoder()


HEARD_ANY_VOICE = "I wanted to tell you about my week"
HEARD_LIVE = "and one more thing"
#: What Whisper makes of a door or a cup, and how sure of it it is.
HEARD_IN_THE_ROOM = "Thank you."
#: Whisper's no-speech probability and average logprob for each part of two recordings of
#: about 45 s: a made-up whisper it read almost without a mistake, and talk across a room.
LONG_WHISPER = ((0.463, -0.283), (0.856, -0.259))
LONG_ROOM_TALK = ((0.906, -0.728), (0.911, -0.49))


@dataclass(frozen=True)
class _Part:
    no_speech_prob: float
    avg_logprob: float
    text: str = HEARD_ANY_VOICE


def whisper_quality(parts: tuple[tuple[float, float], ...]) -> TranscriptQuality:
    return classify_whisper_quality([_Part(*scores) for scores in parts])


class AnyVoiceDecoder:
    """Words for any segment that is not digital silence, logged by length.

    While `<log>.slow-live` exists, the next decode takes that file's seconds and
    is heard as `HEARD_LIVE`; the file is consumed. While `<log>.room-sound` exists,
    every decode is `HEARD_IN_THE_ROOM` with no confidence in it, or refused whole
    if the file says "refused". "whisper" and "room-talk" are the two long recordings.
    """

    def __call__(self, pcm: bytes, no_speech: float, language: str | None) -> DecodedUtterance:
        log = Path(os.environ["THERAPY_INFERENCE_FIXTURE_LOG_PATH"])
        room_sound = log.with_suffix(".room-sound")
        # Read before the log says this decode has begun: a test writes it for the next one.
        sound = room_sound.read_text() if room_sound.exists() else None
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"{len(pcm)}\n")
        text = HEARD_ANY_VOICE if any(pcm) else ""
        slow = log.with_suffix(".slow-live")
        if slow.exists():
            delay = float(slow.read_text() or "0")
            slow.unlink()
            time.sleep(delay)
            text = HEARD_LIVE
        if sound is not None:
            if long := {"whisper": LONG_WHISPER, "room-talk": LONG_ROOM_TALK}.get(sound):
                return DecodedUtterance(
                    " ".join([HEARD_ANY_VOICE] * len(long)), language or "en", 0.99, len(long), 0, False,
                    no_speech_threshold=no_speech, quality=whisper_quality(long),
                )
            refused = sound == "refused"
            return DecodedUtterance(
                "" if refused else HEARD_IN_THE_ROOM, language or "en", 0.99, 1, int(refused), refused,
                no_speech_threshold=no_speech, quality="empty" if refused else "low",
            )
        return DecodedUtterance(
            text, language or "en", 0.99, 1, int(not text), not text,
            no_speech_threshold=no_speech,
        )


def create_any_voice_decoder() -> AnyVoiceDecoder:
    return AnyVoiceDecoder()
