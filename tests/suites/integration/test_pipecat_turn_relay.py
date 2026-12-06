from __future__ import annotations

import asyncio
import types
from collections.abc import Mapping

import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (  # noqa: E402
    LLMConfigureOutputFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.transcriptions.language import Language  # noqa: E402

from tests.utils.pipecat_frames_harness import (  # noqa: E402
    DOWN,
    MetricCall,
    Pushed,
)
from tests.utils.pipecat_frames_harness import Clock as _Clock  # noqa: E402
from tests.utils.pipecat_frames_harness import capture as _capture  # noqa: E402
from tests.utils.pipecat_frames_harness import metrics as metrics  # noqa: E402
from tests.utils.pipecat_frames_harness import named as _named  # noqa: E402
from tests.utils.pipecat_frames_harness import of_type as _of_type  # noqa: E402
from therapy.dialogue.language_choice import ReplyLanguage  # noqa: E402
from therapy.dialogue.modality import ReplyModality  # noqa: E402
from therapy.dialogue.policy import (  # noqa: E402
    language_pin_note,
    language_switch_note,
    reply_language_reminder,
)
from therapy.integrations.pipecat import pipeline  # noqa: E402
from therapy.integrations.pipecat.pipeline import TurnRelay  # noqa: E402


def _system_notes(pushed: Pushed) -> list[str]:
    """Content strings of every `LLMMessagesAppendFrame` pushed (system notes)."""
    notes: list[str] = []
    for frame in _of_type(pushed, LLMMessagesAppendFrame):
        for message in frame.messages:
            if isinstance(message, Mapping):
                content = message.get("content")
                if isinstance(content, str):
                    notes.append(content)
    return notes


def _transcription(text: str, language: Language) -> TranscriptionFrame:
    return TranscriptionFrame(
        text=text, user_id="user", timestamp="2026-07-17T00:00:00Z", language=language
    )


def test_turnrelay_supported_switch_emits_tts_and_switch_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    pushed = _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(
            _transcription("Hola, hoy me siento cansado y con poca energía.", Language.ES),
            DOWN,
        )
    )
    assert _of_type(pushed, TTSUpdateSettingsFrame), "supported switch re-voices TTS"
    assert language_switch_note("es") in _system_notes(pushed)


def test_turnrelay_unsupported_language_keeps_tag_without_steering_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply_language = ReplyLanguage()  # auto, defaults to "en"
    relay = TurnRelay(ReplyModality(), reply_language)
    relay.note_language("en")  # already established at en → no switch on this turn
    pushed = _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(_transcription("Ich fühle mich heute sehr müde.", Language.DE), DOWN)
    )
    transcript = _of_type(pushed, OutputTransportMessageUrgentFrame)[0].message
    assert isinstance(transcript, Mapping)
    assert transcript["language"] == "de"  # honest tag kept
    assert reply_language.language == "en"  # 'de' did not steer the reply
    assert not _of_type(pushed, TTSUpdateSettingsFrame)  # no re-voice to unsupported lang


def test_turnrelay_pinned_reply_language_emits_pin_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply_language = ReplyLanguage()
    reply_language.set_pin("en")
    relay = TurnRelay(ReplyModality(), reply_language)
    relay.note_language("en")  # reply pins en and we are at en → no switch
    pushed = _capture(monkeypatch, relay)
    asyncio.run(
        relay.process_frame(_transcription("Hola, me siento cansado hoy.", Language.ES), DOWN)
    )
    assert language_pin_note("en") in _system_notes(pushed)


@pytest.mark.parametrize("text", ["No.", "OK."])
def test_turnrelay_cold_fallback_sets_voice_without_language_instruction(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    relay = TurnRelay(ReplyModality(), ReplyLanguage(initial="en"))
    pushed = _capture(monkeypatch, relay)
    frame = _transcription(text, Language.ES)

    asyncio.run(relay.process_frame(frame, DOWN))

    assert relay.language == "en"
    assert len(_of_type(pushed, TTSUpdateSettingsFrame)) == 1
    assert _system_notes(pushed) == []
    assert pushed[-1] == (frame, DOWN)


def test_turnrelay_keeps_spanish_instruction_on_short_english_followup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock(102.0)
    monkeypatch.setattr(pipeline, "time", types.SimpleNamespace(monotonic=clock))
    relay = TurnRelay(ReplyModality(), ReplyLanguage(initial="en"))
    pushed = _capture(monkeypatch, relay)

    asyncio.run(relay.process_frame(_transcription("Sí.", Language.ES), DOWN))
    assert _system_notes(pushed) == [language_switch_note("es")]

    clock.value = 104.0
    pushed.clear()
    followup = _transcription("I agree.", Language.EN)
    asyncio.run(relay.process_frame(followup, DOWN))

    assert _system_notes(pushed) == [reply_language_reminder("es")]
    assert not _of_type(pushed, TTSUpdateSettingsFrame)
    assert pushed[-1] == (followup, DOWN)


def test_turnrelay_instructs_each_distinct_turn_inside_four_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock(100.0)
    monkeypatch.setattr(pipeline, "time", types.SimpleNamespace(monotonic=clock))
    relay = TurnRelay(ReplyModality(), ReplyLanguage(initial="en", established=True))
    relay.note_language("en")
    pushed = _capture(monkeypatch, relay)

    for timestamp, text in [(100.0, "I feel tired today."), (102.0, "I slept badly last night.")]:
        clock.value = timestamp
        pushed.clear()
        frame = _transcription(text, Language.EN)
        asyncio.run(relay.process_frame(frame, DOWN))
        assert _system_notes(pushed) == [reply_language_reminder("en")]
        assert pushed[-1] == (frame, DOWN)


@pytest.mark.parametrize(("override", "expected_skip"), [(None, False), (False, True)])
def test_turnrelay_mirrors_modality_into_skip_tts(
    monkeypatch: pytest.MonkeyPatch, override: bool | None, expected_skip: bool
) -> None:
    modality = ReplyModality()
    if override is not None:
        modality.set_override(override)
    relay = TurnRelay(modality, ReplyLanguage())
    relay.note_language("en")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(_transcription("I feel tired today.", Language.EN), DOWN))
    config = _of_type(pushed, LLMConfigureOutputFrame)[0]
    assert config.skip_tts is expected_skip


def test_turnrelay_relays_transcript_and_counts_data_channel(
    monkeypatch: pytest.MonkeyPatch, metrics: list[MetricCall]
) -> None:
    relay = TurnRelay(ReplyModality(), ReplyLanguage())
    relay.note_language("en")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(_transcription("I feel tired today.", Language.EN), DOWN))
    transcript = _of_type(pushed, OutputTransportMessageUrgentFrame)[0].message
    assert transcript == {
        "type": "transcript",
        "role": "user",
        "modality": "voice",
        "language": "en",
        "text": "I feel tired today.",
    }
    assert {"type_class": "transcript", "outcome": "sent"} in _named(
        metrics, "therapy_data_channel_messages_total"
    )


def test_turnrelay_memory_refresher_pushes_transform_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    async def refresher(text: str) -> str | None:
        seen.append(text)
        return "a bounded memory note"

    relay = TurnRelay(ReplyModality(), ReplyLanguage(), memory_refresher=refresher)
    relay.note_language("en")
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(_transcription("I feel tired today.", Language.EN), DOWN))
    assert seen == ["I feel tired today."]
    assert _of_type(pushed, LLMMessagesTransformFrame)
