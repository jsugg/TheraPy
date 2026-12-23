# pyright: reportPrivateUsage=false
"""The companion's one birthday wish: inside a reply, once, and only when it is welcome."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path

import pytest
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.suites.integration import test_voice_turn_pipeline as voice
from therapy import extensions
from therapy.acceptance import AcceptanceEmbedding
from therapy.dialogue.outreach import ProactivityService
from therapy.dialogue.responder import Message, system_text
from therapy.dialogue.styles import ConversationStyle
from therapy.dialogue.text_turn import TextTurnService
from therapy.extensions import (
    ReplyPolicyContext,
    ReplyPolicyOverride,
    WorkerPolicy,
)
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.context import ContextAssembler, TurnContext
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory import store as store_module

pytestmark = pytest.mark.integration

BORN = date(1990, 5, 17)
NOON = datetime(2027, 5, 17, 12, tzinfo=UTC)
ASKED = "Today is their birthday. If it suits"
SAID = "already wished them a happy one"
WISH = "Happy birthday, Ana! Good to hear from you."


class _Clock:
    """The store's clock: what time it is, moved by hand."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = NOON
        clock = self

        class Moment(datetime):
            @classmethod
            def now(cls, tz: tzinfo | None = None) -> datetime:
                return clock.now.astimezone(tz)

        monkeypatch.setattr(store_module, "datetime", Moment)

    def forward(self, **by: float) -> None:
        self.now += timedelta(**by)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    return _Clock(monkeypatch)


@pytest.fixture
def store(clock: _Clock, data_dir: Path) -> MemoryStore:
    del clock
    ProactivityService(data_dir)
    store = MemoryStore(data_dir)
    store.set_profile(name="Ana", birthday=BORN)
    return store


def _ask(store: MemoryStore, session: str | None = None) -> tuple[str, int]:
    session = session or store.create_session()
    return session, store.add_turn(session, "user", "text", "en", "Hello.")


def _answer(store: MemoryStore, asked: tuple[str, int], text: str) -> None:
    session, turn = asked
    assert store.commit_answer(session, turn, "text", "en", text).verdict == "won"


def test_a_stored_wish_is_the_last_one(store: MemoryStore, data_dir: Path, clock: _Clock) -> None:
    first = _ask(store)
    assert ASKED in store.person_note(first[1])
    _answer(store, first, WISH)
    elsewhere = store.create_session(persona="nico")
    for asked in (_ask(store, first[0]), _ask(store, elsewhere)):
        assert ASKED not in store.person_note(asked[1])
        assert SAID in store.person_note(asked[1])
    store.delete_session(first[0])
    restarted = MemoryStore(data_dir)
    clock.forward(hours=11)
    assert ASKED not in restarted.person_note(_ask(restarted)[1])


def test_two_devices_at_once_are_not_both_asked(store: MemoryStore) -> None:
    phone, laptop = _ask(store), _ask(store)
    assert ASKED in store.person_note(phone[1])
    assert "birthday" not in store.person_note(laptop[1])


def test_a_reply_that_left_it_out_lets_the_next_one_say_it(store: MemoryStore) -> None:
    sad = _ask(store)
    assert ASKED in store.person_note(sad[1])
    _answer(store, sad, "I'm sorry. That sounds heavy.")
    assert ASKED in store.person_note(_ask(store, sad[0])[1])


def test_an_instruction_whose_reply_never_arrived_counts_for_nothing(store: MemoryStore, clock: _Clock) -> None:
    lost = _ask(store)
    assert ASKED in store.person_note(lost[1])
    assert ASKED in store.person_note(lost[1]), "the same reply, asked for again"
    other = _ask(store)
    assert ASKED not in store.person_note(other[1])
    clock.forward(minutes=4)
    assert ASKED in store.person_note(other[1])


def test_a_reply_that_lost_to_a_stored_one_said_nothing(store: MemoryStore) -> None:
    asked = _ask(store)
    _answer(store, asked, "Good to hear from you.")
    assert store.commit_answer(asked[0], asked[1], "text", "en", WISH).verdict == "lost"
    assert ASKED in store.person_note(_ask(store)[1])


def test_the_next_birthday_is_wished_again(store: MemoryStore, clock: _Clock) -> None:
    _answer(store, _ask(store), WISH)
    clock.now = NOON.replace(year=2028)
    assert ASKED in store.person_note(_ask(store)[1])


@pytest.mark.parametrize(("zone", "offset_hours"), [
    ("Pacific/Kiritimati", -14), ("Asia/Kolkata", -5.5), ("UTC", 0), ("America/Sao_Paulo", 3), ("Pacific/Pago_Pago", 11),
])
def test_only_the_local_day_counts(
    store: MemoryStore, data_dir: Path, clock: _Clock, zone: str, offset_hours: float,
) -> None:
    ProactivityService(data_dir).detected_timezone(zone)
    midnight = datetime(2027, 5, 17, tzinfo=UTC) + timedelta(hours=offset_hours)
    asked = _ask(store)
    for moment, today in (
        (midnight - timedelta(minutes=1), False), (midnight, True),
        (midnight + timedelta(hours=23, minutes=59), True), (midnight + timedelta(hours=24), False),
    ):
        clock.now = moment
        assert (ASKED in store.person_note(asked[1])) is today, moment


def test_no_birthday_or_no_celebration_means_no_instruction(store: MemoryStore, data_dir: Path) -> None:
    store.set_profile(celebrate=False)
    assert "birthday" not in store.person_note(_ask(store)[1])
    fresh = MemoryStore(data_dir / "someone-else")
    assert fresh.person_note(1) == ""


@pytest.mark.parametrize("topic", ["birthday", "mi cumpleaños", "Meu aniversário"])
def test_a_topic_the_companion_may_never_raise_stays_unraised(store: MemoryStore, data_dir: Path, topic: str) -> None:
    UserModel(data_dir).add_boundary("never_initiate", topic)
    assert "birthday" not in store.person_note(_ask(store)[1])


def test_after_the_safety_rules_decide_a_reply_the_day_stays_unsaid_for_a_while(
    store: MemoryStore, clock: _Clock,
) -> None:
    crisis = _ask(store)
    assert "birthday" not in store.person_note(crisis[1], withheld=True)
    _answer(store, crisis, "I'm here with you.")
    clock.forward(minutes=29)
    assert "birthday" not in store.person_note(_ask(store)[1])
    clock.forward(minutes=2)
    assert ASKED in store.person_note(_ask(store)[1])


class _Companion:
    """Answers with the words given, one after another, keeping what it was told."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def respond(
        self, text: str, context: TurnContext, *, history: list[Message], language: str,
        persona: str | None = None, style: ConversationStyle = "standard",
    ) -> str:
        del text, history
        self.prompts.append(system_text(context, persona, language=language, style=style))
        return self.replies.pop(0)


def _service(store: MemoryStore, companion: _Companion) -> TextTurnService:
    model = UserModel(store.data_dir)
    return TextTurnService(
        store=store, model=model, responder=companion,
        context=ContextAssembler(model, store, embedder=AcceptanceEmbedding()),
    )


def test_a_typed_wish_is_stored_in_the_reply_and_never_asked_for_again(store: MemoryStore) -> None:
    companion = _Companion("I'm sorry about your dog.", WISH, "Tell me more.", "Of course.")
    service = _service(store, companion)

    async def talk() -> str:
        first = await service.turn("My dog died this morning.", "en")
        for words in ("Thanks. I feel a bit better.", "So, about work."):
            await service.turn(words, "en", session_id=first.session_id)
        await service.turn("A new conversation.", "en")
        return first.session_id

    session = asyncio.run(talk())
    assert [ASKED in prompt for prompt in companion.prompts] == [True, True, False, False]
    assert [SAID in prompt for prompt in companion.prompts] == [False, False, True, True]
    replies = [turn["text"] for turn in store.session_turns(session) if turn["role"] == "assistant"]
    assert replies == ["I'm sorry about your dog.", WISH, "Tell me more."]


@pytest.mark.parametrize("override", [
    ReplyPolicyOverride(safety_action=True, requires_draft_qualification=False),
    ReplyPolicyOverride(elevated=True, requires_draft_qualification=False),
])
def test_a_typed_reply_the_safety_rules_decide_is_told_nothing(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch, override: ReplyPolicyOverride,
) -> None:
    decide: list[ReplyPolicyOverride | None] = [override]
    policy: Callable[[ReplyPolicyContext], ReplyPolicyOverride | None] = lambda _context: decide[0]  # noqa: E731
    monkeypatch.setattr(extensions, "worker_policies", lambda: (WorkerPolicy(reply_policy=policy),))
    companion = _Companion("I'm here with you.", "I'm still here.")
    service = _service(store, companion)

    async def talk() -> None:
        first = await service.turn("I can't go on.", "en")
        decide[0] = None
        await service.turn("I don't know.", "en", session_id=first.session_id)

    asyncio.run(talk())
    assert len(companion.prompts) == 2
    for prompt in companion.prompts:
        assert '"Ana"' in prompt
        assert "birthday" not in prompt


def test_an_override_that_decides_nothing_keeps_the_wish(store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    standing = ReplyPolicyOverride(extra_prompt_sections=("Be plain.",), requires_draft_qualification=False)
    monkeypatch.setattr(extensions, "worker_policies", lambda: (WorkerPolicy(reply_policy=lambda _context: standing),))
    companion = _Companion(WISH)
    asyncio.run(_service(store, companion).turn("Good morning!", "en"))
    assert ASKED in companion.prompts[0]


class _VoiceModel(pipeline.DeterministicTestLLM):
    """The voice pipeline's model: scripted replies, and every prompt it was handed."""

    replies: list[str] = []
    prompts: list[str] = []
    meanwhile: Callable[[], None] | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if not isinstance(frame, LLMContextFrame):
            await super().process_frame(frame, direction)
            return
        await FrameProcessor.process_frame(self, frame, direction)
        self.prompts.append("\n".join(
            str(message.get("content")) for message in frame.context.get_messages()
            if isinstance(message, dict) and message.get("role") == "system"
        ))
        if self.meanwhile is not None:
            await asyncio.to_thread(self.meanwhile)
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame(text=self.replies.pop(0)))
        await self.push_frame(LLMFullResponseEndFrame())


def _talk(
    monkeypatch: pytest.MonkeyPatch, store: MemoryStore, session: str, turns: dict[str, str], *, spoken: bool,
) -> list[str]:
    """One live conversation; what the model was told before each reply."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", voice._RecordingTransport)
    monkeypatch.setattr(pipeline, "DeterministicTestLLM", _VoiceModel)
    monkeypatch.setattr(_VoiceModel, "replies", list(turns.values()))
    monkeypatch.setattr(_VoiceModel, "prompts", [])
    if spoken:
        voice._simulate_stt_on_release(monkeypatch, list(turns))
    stored = len([turn for turn in store.session_turns(session) if turn["role"] == "assistant"])

    async def deliver(handler: voice._AppMessageHandler, transport: object) -> None:
        for count, words in enumerate(turns, stored + 1):
            if spoken:
                await voice._deliver_audio_turn(handler, transport, f"turn-{count}", session_id=session)
            else:
                await handler(transport, {"type": "user_text", "text": words}, "test-client")
            assert await voice._await_assistant_turns(session, count)

    voice._run_bot_with_delivery(monkeypatch, deliver, new_session=False, resume_session_id=session)
    return list(_VoiceModel.prompts)


@pytest.fixture
def today(data_dir: Path) -> MemoryStore:
    ProactivityService(data_dir)
    store = MemoryStore(data_dir)
    store.set_profile(name="Ana", birthday=datetime.now(UTC).date().replace(year=1992))
    return store


@pytest.mark.parametrize("spoken", [False, True])
def test_a_live_conversation_wishes_once_and_a_reconnect_does_not_repeat_it(
    monkeypatch: pytest.MonkeyPatch, today: MemoryStore, spoken: bool,
) -> None:
    session = today.create_session()
    prompts = _talk(monkeypatch, today, session, {
        "My dog died this morning.": "I'm sorry.", "I feel a bit better.": WISH, "So, about work.": "Tell me more.",
    }, spoken=spoken)
    assert [ASKED in prompt for prompt in prompts] == [True, True, False]
    assert SAID in prompts[2]
    prompts = _talk(monkeypatch, today, session, {"I'm back.": "Welcome back."}, spoken=False)
    assert [ASKED in prompt for prompt in prompts] == [False]
    replies = [turn["text"] for turn in today.session_turns(session) if turn["role"] == "assistant"]
    assert replies == ["I'm sorry.", WISH, "Tell me more.", "Welcome back."]


def test_a_voice_reply_the_safety_rules_decide_is_told_nothing(
    monkeypatch: pytest.MonkeyPatch, today: MemoryStore,
) -> None:
    asked: list[str] = []

    async def complete(messages: Callable[[], list[Message]], _route: object) -> str:
        asked.append("\n".join(message["content"] for message in messages() if message["role"] == "system"))
        return "I'm here with you."

    monkeypatch.setattr(pipeline, "complete_policy_reply", complete)
    override = ReplyPolicyOverride(safety_action=True, requires_draft_qualification=False)
    monkeypatch.setattr(extensions, "worker_policies", lambda: (WorkerPolicy(reply_policy=lambda _context: override),))
    _talk(monkeypatch, today, today.create_session(), {"I can't go on.": "unused"}, spoken=False)
    assert asked
    for prompt in asked:
        assert '"Ana"' in prompt
        assert "birthday" not in prompt


@pytest.mark.parametrize("spoken", [False, True])
def test_another_device_is_not_asked_while_a_voice_reply_may_say_it(
    monkeypatch: pytest.MonkeyPatch, today: MemoryStore, spoken: bool,
) -> None:
    other = _ask(today)
    told: list[str] = []
    monkeypatch.setattr(_VoiceModel, "meanwhile", staticmethod(lambda: told.append(today.person_note(other[1]))))
    prompts = _talk(monkeypatch, today, today.create_session(), {"Good morning!": "Good morning."}, spoken=spoken)
    assert ASKED in prompts[0]
    assert len(told) == 1
    assert "birthday" not in told[0]
    assert ASKED in today.person_note(other[1]), "the voice reply is over and left it out"
