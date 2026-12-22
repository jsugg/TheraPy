"""Provider framing must stop before app delivery, speech and durable voice history."""

import json
import uuid
import wave
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest

from tests.suites.integration.test_reply_plain_limit import (
    ReplyClock,
    ScriptedProvider,
    ask,
    assert_answer,
    send,
)
from tests.suites.integration.test_reply_plain_limit import (
    rig as rig,
)
from tests.suites.integration.test_streaming_reply_pipeline import (
    _real_voice,  # pyright: ignore[reportPrivateUsage]
    _rows,  # pyright: ignore[reportPrivateUsage]
    _Scene,  # pyright: ignore[reportPrivateUsage]
    _streaming_scene,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_voice_turn_pipeline import (
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _deliver_audio_turn,  # pyright: ignore[reportPrivateUsage]
    _recorded_assistant_transcripts,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore

_PRIVATE = "Private draft with enough words for speech to start. Another complete private sentence."


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(("mode", "capture", "prefix", "answer"), [
    ("on", "hands_free", ["ant", "ml:ans", "wer\n"], "Hola. ¿Cómo va la tarde?"),
    ("ptt", "manual", ["antml:thin", "king_mode>\n", _PRIVATE, "\n</thinking", "_mode>\n\n"],
     "It is good to see you here."),
    ("off", "manual", [f"antml:thinking_mode>\n{_PRIVATE}\n</thinking_mode>\n\n"],
     "Vamos conversar sobre isso."),
    ("on", "hands_free", ["antml:thinking_mode>", _PRIVATE], ""),
    ("on", "hands_free", ["\n ", "antml:thinking_mode", "\n", _PRIVATE, "</thinking_mode>\n",
                          "antml:answer", "\n"], "Hola. ¿Cómo estás?"),
    ("on", "hands_free", [], "an"),
    ("on", "hands_free", [], "I appreciate the time you took."),
])
def test_only_the_public_reply_reaches_voice_and_history(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, capture: str,
    prefix: list[str], answer: str,
) -> None:
    voice = _real_voice(monkeypatch, data_dir, "elevenlabs")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data_dir))
    turn = f"voice-framing-{uuid.uuid4().hex}"

    async def deliver(scene: _Scene) -> None:
        await _deliver_audio_turn(scene.handler, scene.transport, turn, capture_mode=capture)
        scene.gate.set()
        await _until(lambda: bool(_recorded_assistant_transcripts()), "assistant transcript", 10.0)
        store = MemoryStore()
        await _until(
            lambda: bool(_rows(store, "SELECT 1 FROM turns WHERE role='assistant' AND audio_path IS NOT NULL")),
            "archived reply", 10.0,
        )

    _streaming_scene(monkeypatch, mode, deliver, words=[*prefix, answer], voice=voice.service)
    expected = answer or "I'm still here. I lost my words for a moment. Could you say that again?"
    [message] = _recorded_assistant_transcripts()
    [stored] = _rows(MemoryStore(), "SELECT text, audio_path FROM turns WHERE role='assistant'")
    assert (voice.requests(), cast(Mapping[str, object], message)["text"], stored["text"]) == (
        [expected], expected, expected,
    )
    transport = _RecordingTransport.current
    assert transport is not None
    output = transport.output_processor
    for payload in (output.messages, voice.posted):
        wire = json.dumps(payload)
        assert "antml:" not in wire
        assert "Private draft" not in wire
    played = b"".join(f.audio for f in output.tts_audio)
    assert played == voice.pcm(expected)
    with wave.open(str(data_dir / stored["audio_path"]), "rb") as saved:
        assert saved.readframes(saved.getnframes()) == played


def test_private_text_cannot_start_the_spoken_reply_clock(
    monkeypatch: pytest.MonkeyPatch, rig: tuple[ReplyClock, ScriptedProvider, list[str]],
) -> None:
    clock, provider, spoken = rig

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        await ask(handler, transport)
        await provider.opened.wait()
        await clock.advance(40)
        await send(provider, "antml:thinking_mode>\n" + _PRIVATE)
        await clock.advance(4.9)
        assert not _recorded_assistant_transcripts()
        assert not spoken
        await clock.advance(0.1)
        await assert_answer(pipeline.reply_deadline_note("en"), spoken, True)
        assert provider.cancelled.is_set()

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, deliver, runner=runner)
