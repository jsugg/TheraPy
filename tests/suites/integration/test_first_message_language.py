"""The first message of a conversation is answered in its own language.

Each test reads what the model is given: the last instruction before the person's words
must name the language of those words, or tell the model to read it from them, with earlier
conversations in other languages in view.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration.test_voice_turn_pipeline import (
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _deliver_audio_turn,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _simulate_stt_on_release,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.dialogue.policy import (
    follow_words_note,
    language_pin_note,
    language_switch_note,
    misheard_note,
    plain_text_reply_note,
    reply_language_reminder,
)
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.context import MEMORY_MARKER
from therapy.memory import MemoryStore

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

_ELSEWHERE = {
    "en": "Work was long today and I am tired.",
    "es": "Hoy el trabajo fue largo y estoy cansado.",
    "pt": "Hoje o trabalho foi longo e estou cansado.",
}
_INSTRUCTIONS = {
    note(language): language
    for language in _ELSEWHERE
    for note in (language_switch_note, reply_language_reminder, language_pin_note)
}

#: Notes that leave the language to the model, which reads the words.
_FOLLOW = {
    *(follow_words_note(usual) for usual in (None, *_ELSEWHERE)), misheard_note("es"), misheard_note("pt"),
}

type _Deliver = Callable[[_AppMessageHandler, object], Awaitable[None]]


def _asked(
    monkeypatch: pytest.MonkeyPatch, deliver: _Deliver, *, resume: str | None = None
) -> list[tuple[str, str]]:
    """The first request the model got, as role and text."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    requests: list[list[tuple[str, str]]] = []
    real_process = pipeline.DeterministicTestLLM.process_frame

    async def heard(
        llm: pipeline.DeterministicTestLLM, frame: Frame, direction: FrameDirection
    ) -> None:
        if isinstance(frame, LLMContextFrame):
            requests.append([
                (str(message.get("role")), str(message.get("content")))
                for message in frame.context.get_messages()
                if isinstance(message, dict)
            ])
        await real_process(llm, frame, direction)

    monkeypatch.setattr(pipeline.DeterministicTestLLM, "process_frame", heard)

    async def deliver_and_wait(handler: _AppMessageHandler, transport: object) -> None:
        await deliver(handler, transport)
        await _until(lambda: bool(requests), "the model to be asked", 5.0)

    with finalizing_runner(10.0) as runner:
        _run_bot_with_delivery(
            monkeypatch, deliver_and_wait, new_session=resume is None,
            resume_session_id=resume, runner=runner,
        )
    return requests[0]


def _talked_before(store: MemoryStore, language: str) -> None:
    for other, words in _ELSEWHERE.items():
        if other != language:
            session = store.create_session()
            store.add_turn(session, "user", "voice", other, words)
            store.end_session(session, "The user talked about a long working day.")


def _assert_told(request: list[tuple[str, str]], said: str, language: str) -> None:
    words = request.index(("user", said))
    memory = [i for i, (_, text) in enumerate(request) if text.startswith(MEMORY_MARKER)]
    named = [
        (i, language if text in _FOLLOW else _INSTRUCTIONS[text])
        for i, (_, text) in enumerate(request) if text in _INSTRUCTIONS or text in _FOLLOW
    ]
    assert named, "the model was left to guess the language"
    assert {named_language for _, named_language in named} == {language}
    last = named[-1][0]
    assert last < words
    assert all(i < last for i in memory), "English memory came between the instruction and the words"
    notes = {plain_text_reply_note(either) for either in (_ELSEWHERE if request[last][1] in _FOLLOW else [language])}
    assert all(text in notes for _, text in request[last + 1 : words])


@pytest.mark.parametrize(
    ("said", "label", "language"),
    [
        ("Oi, Luna. Bom dia!", "pt", "pt"),
        ("Oi, Luna. Bom dia!", "gl", "pt"),
        ("Oi, Luna. Bom dia!", "it", "pt"),
        ("Oi", "pt", "pt"),
        ("Olá, Luna.", "pt", "pt"),
        ("Tudo bem?", "gl", "pt"),
        ("Hola, ¿cómo estás?", "es", "es"),
        ("Hola, ¿cómo estás?", "ca", "es"),
        ("Hola", "es", "es"),
        ("Good morning", "en", "en"),
        ("Good morning", "cy", "en"),
        ("Hi Luna", "en", "en"),
    ],
)
def test_a_first_voice_message_is_answered_in_its_own_language(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, said: str, label: str, language: str
) -> None:
    _talked_before(MemoryStore(data_dir), language)
    _simulate_stt_on_release(monkeypatch, [said])
    add_text = pipeline.UserTurnBuffer.add_text

    def labelled(
        buffer: pipeline.UserTurnBuffer, text: str, _language: str, *args: object, **kwargs: object
    ) -> None:
        add_text(buffer, text, label, *args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(pipeline.UserTurnBuffer, "add_text", labelled)

    async def speak(handler: _AppMessageHandler, transport: object) -> None:
        await _deliver_audio_turn(handler, transport, "first-message")

    _assert_told(_asked(monkeypatch, speak), said, language)


@pytest.mark.parametrize(
    ("said", "language"),
    [
        ("Oi, Luna. Bom dia!", "pt"), ("Oi", "pt"), ("Olá, Luna", "pt"),
        ("Hola, ¿cómo estás?", "es"), ("Hola", "es"),
        ("Good morning", "en"), ("Hi Luna", "en"),
    ],
)
def test_a_first_typed_message_is_answered_in_its_own_language(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, said: str, language: str
) -> None:
    _talked_before(MemoryStore(data_dir), language)

    async def write(handler: _AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "user_text", "text": said}, "test-client")

    _assert_told(_asked(monkeypatch, write), said, language)


@pytest.mark.parametrize(
    ("said", "label", "language"),
    [
        ("Oi, Luna. Bom dia!", "pt", "pt"),
        ("Oi, Luna. Bom dia!", "gl", "pt"),
        ("Hola, ¿cómo estás?", "es", "es"),
        ("Good morning", "en", "en"),
    ],
)
@pytest.mark.parametrize("recognized", [False, True], ids=["reconnect", "recognized"])
def test_a_first_message_answered_after_a_dropped_connection_keeps_its_language(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
    said: str, label: str, language: str, recognized: bool,
) -> None:
    store = MemoryStore(data_dir)
    _talked_before(store, language)
    monkeypatch.setattr(pipeline, "_REPLY_OBLIGATION_GRACE_S", 0.05)
    if recognized:
        session = "f" * 32
        store.accept_voice_intake(
            session, "first-message", b"\x10\x27\xf0\xd8" * 800, 16_000, persona="luna"
        )
        [claim] = store.claim_pending_voice_intakes(session, claimant="old-connection")
        store.add_turn_once(
            session, "user", "voice", label, said,
            client_turn_id="first-message", voice_intake_claim=claim.claim_token,
        )
        assert store.release_voice_intake_claims("old-connection") == 1
    else:
        session = store.create_session()
        store.add_turn(session, "user", "voice", label, said)

    async def return_to_it(handler: _AppMessageHandler, transport: object) -> None:
        del handler, transport
        await asyncio.sleep(0)

    _assert_told(_asked(monkeypatch, return_to_it, resume=session), said, language)


def _speaks(store: MemoryStore, language: str) -> None:
    session = store.create_session()
    for _ in range(2):
        store.add_turn(session, "user", "voice", language, _ELSEWHERE[language])
    store.end_session(session, "The user talked about a long working day.")


@pytest.mark.parametrize(
    ("said", "label", "usual"), [("¿Qué día?", "es", "pt"), ("Por quê?", "pt", "es")]
)
@pytest.mark.parametrize("spoken", [True, False], ids=["voice", "typed"])
def test_only_a_short_spoken_opening_may_be_the_usual_language_misheard(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
    said: str, label: str, usual: str, spoken: bool,
) -> None:
    _speaks(MemoryStore(data_dir), usual)
    recognisers: list[pipeline._DeterministicTestPassthrough] = []  # pyright: ignore[reportPrivateUsage]
    build = pipeline._DeterministicTestPassthrough.__init__  # pyright: ignore[reportPrivateUsage]

    def built(self: pipeline._DeterministicTestPassthrough, language: str = "en") -> None:  # pyright: ignore[reportPrivateUsage]
        build(self, language)
        recognisers.append(self)

    monkeypatch.setattr(pipeline._DeterministicTestPassthrough, "__init__", built)  # pyright: ignore[reportPrivateUsage]
    _simulate_stt_on_release(monkeypatch, [said])
    add_text = pipeline.UserTurnBuffer.add_text

    def labelled(
        buffer: pipeline.UserTurnBuffer, text: str, _language: str, *args: object, **kwargs: object
    ) -> None:
        recognisers[0].current_language = label
        add_text(buffer, text, label, *args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(pipeline.UserTurnBuffer, "add_text", labelled)
    answer = {"es": "Entiendo que estás cansado.", "pt": "Entendo que você não está bem."}[usual]
    real_process = pipeline.DeterministicTestLLM.process_frame

    async def answered(
        llm: pipeline.DeterministicTestLLM, frame: Frame, direction: FrameDirection
    ) -> None:
        if isinstance(frame, LLMContextFrame):
            await llm.push_frame(LLMFullResponseStartFrame())
            await llm.push_frame(LLMTextFrame(text=answer))
            await llm.push_frame(LLMFullResponseEndFrame())
        else:
            await real_process(llm, frame, direction)

    monkeypatch.setattr(pipeline.DeterministicTestLLM, "process_frame", answered)

    async def say(handler: _AppMessageHandler, transport: object) -> None:
        if spoken:
            await _deliver_audio_turn(handler, transport, "first-message")
        else:
            await handler(transport, {"type": "user_text", "text": said}, "test-client")
        store = MemoryStore(data_dir)
        await _until(
            lambda: any(
                turn["text"] == answer
                for session in store.sessions() for turn in store.session_turns(str(session["id"]))
            ),
            "the reply to be stored", 5.0,
        )

    request = _asked(monkeypatch, say)
    told = [text for _, text in request if text in _INSTRUCTIONS or text in _FOLLOW]
    if spoken:
        assert told == [misheard_note(usual)]
        assert recognisers[0].current_language == usual, "the next recording would be decoded in the wrong language"
    else:
        assert told in ([language_switch_note(label)], [follow_words_note(usual)])


def test_a_chosen_reply_language_wins_over_the_first_message(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    _talked_before(MemoryStore(data_dir), "es")
    said = "Oi, Luna. Bom dia!"

    async def write(handler: _AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "reply_language", "language": "es"}, "test-client")
        await handler(transport, {"type": "user_text", "text": said}, "test-client")

    _assert_told(_asked(monkeypatch, write), said, "es")


@pytest.mark.parametrize("known_from", ["app", "history"])
def test_a_first_message_that_names_no_language_follows_the_person(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, known_from: str
) -> None:
    store = MemoryStore(data_dir)
    if known_from == "history":
        _talked_before(store, "pt")
        session = store.create_session()
        for words in ("Hoje dormi mal.", "Estou cansado.", "Vou descansar."):
            store.add_turn(session, "user", "voice", "pt", words)
        store.end_session(session, "The user slept badly.")

    async def write(handler: _AppMessageHandler, transport: object) -> None:
        app_language = "pt" if known_from == "app" else "es"
        await handler(
            transport,
            {"type": "reply_language", "language": None, "app_language": app_language},
            "test-client",
        )
        await handler(transport, {"type": "user_text", "text": "Ok"}, "test-client")

    _assert_told(_asked(monkeypatch, write), "Ok", "pt")


def test_a_short_second_message_after_a_reconnect_leaves_the_wrong_language(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    store = MemoryStore(data_dir)
    _talked_before(store, "pt")
    session = store.create_session()
    first = store.add_turn(session, "user", "voice", "it", "Oi, Luna. Bom dia!")
    store.commit_answer(session, first, "voice", "en", "Good morning. How are you doing today?")

    async def write(handler: _AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "user_text", "text": "Estou bem."}, "test-client")

    _assert_told(_asked(monkeypatch, write, resume=session), "Estou bem.", "pt")
