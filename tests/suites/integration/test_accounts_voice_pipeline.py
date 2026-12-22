"""A spoken turn of an invited account is stored, recalled and read in its own root alone.

The conversation runs through the real `run_bot` in test mode with the account and
data root a worker hands it. The owner's root is seeded with a mark that must never
reach the invited account's stored turns, nor the model it talks to; the owner's own
call, run the same way, does recall it, so the check can see a leak when there is one.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transcriptions.language import Language

from tests.suites.integration.test_accounts_locked_speech import (
    _spoken_call,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.untouched_root import root_state
from therapy.database import database_path
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.voice.fence import DEFAULT_ACCOUNT_ID, session_owner

pytestmark = pytest.mark.integration

OWNER_MARK = "Owner-only secret Zanzibar"
OWNER_PREFERENCE = "Give me one question at a time."
RECALL_REQUEST = "What do you remember about Zanzibar?"


def _seed_owner(root: Path) -> None:
    store = MemoryStore(root)
    session = store.create_session()
    store.add_turn(session, "user", "voice", "en", f"{OWNER_MARK} said aloud")
    store.add_turn(session, "assistant", "text", "en", f"{OWNER_MARK} reply")
    model = UserModel(root)
    assert model.add_user_statement("pattern", f"{OWNER_MARK} pattern.") is not None
    assert model.add_user_statement("preference", OWNER_PREFERENCE) is not None


def _rows(root: Path) -> list[tuple[str, str, str]]:
    database = database_path(root)
    if not database.exists():
        return []
    with sqlite3.connect(database) as connection:
        return [
            (str(session), str(role), str(text))
            for session, role, text in connection.execute(
                "SELECT session_id, role, text FROM turns ORDER BY id"
            )
        ]


def _call_as(
    monkeypatch: pytest.MonkeyPatch,
    *,
    account_id: str,
    data_dir: Path | None,
    said: str,
    language: Language = Language.ES,
    resume: str | None = None,
) -> tuple[list[str], list[str], list[Path | None]]:
    """What the model was given, whose conversation the pipeline said it served, and
    the roots its voice-tone readings were asked for."""
    contexts: list[str] = []
    owners: list[str] = []
    readings_for: list[Path | None] = []
    real_process = pipeline.DeterministicTestLLM.process_frame
    real_readings = pipeline._emotion_readings_for  # pyright: ignore[reportPrivateUsage]

    def readings(root: Path | None) -> object:
        readings_for.append(root)
        return real_readings(root)

    monkeypatch.setattr(pipeline, "_emotion_readings_for", readings)

    async def heard(
        llm: pipeline.DeterministicTestLLM, frame: Frame, direction: FrameDirection
    ) -> None:
        if isinstance(frame, LLMContextFrame):
            contexts.append(repr(frame.context.get_messages()))
            owners.append(session_owner().account_id)
        await real_process(llm, frame, direction)

    monkeypatch.setattr(pipeline.DeterministicTestLLM, "process_frame", heard)
    real_run_bot: Callable[..., object] = pipeline.run_bot
    kwargs: dict[str, object] = {}
    if account_id != DEFAULT_ACCOUNT_ID:
        kwargs = {"account_id": account_id, "data_dir": data_dir}
    if resume is not None:
        kwargs |= {"resume_session_id": resume, "resume_session_resolved": True}
    monkeypatch.setattr(pipeline, "run_bot", partial(real_run_bot, **kwargs))
    _spoken_call(monkeypatch, [True], said=said, language=language)
    return contexts, owners, readings_for


@pytest.mark.parametrize("said", ["Hola, soy la invitada.", RECALL_REQUEST])
def test_an_invited_accounts_spoken_turn_is_stored_in_its_own_root_alone(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, tmp_path: Path, said: str
) -> None:
    _seed_owner(data_dir)
    owner_before = root_state(data_dir)
    member_root = tmp_path / "accounts" / "member"

    contexts, owners, readings_for = _call_as(
        monkeypatch, account_id="member", data_dir=member_root, said=said
    )

    member_rows = _rows(member_root)
    assert ("user", said) in [(role, text) for _s, role, text in member_rows]
    assert any(role == "assistant" for _s, role, _t in member_rows)
    assert not any(OWNER_MARK in text for _s, _r, text in member_rows)
    assert root_state(data_dir) == owner_before
    assert contexts, "the model was never asked"
    assert not any(OWNER_MARK in context for context in contexts)
    assert not any(OWNER_PREFERENCE in context for context in contexts)
    assert set(owners) == {"member"}
    assert readings_for == [member_root]


@pytest.mark.parametrize(("said", "recall_pattern"), [("I am back.", False), (RECALL_REQUEST, True)])
def test_the_owners_spoken_turn_still_recalls_his_own_memory(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, tmp_path: Path, said: str, recall_pattern: bool
) -> None:
    _seed_owner(data_dir)
    member_root = tmp_path / "accounts" / "member"
    member_root.mkdir(parents=True)

    contexts, owners, readings_for = _call_as(
        monkeypatch, account_id=DEFAULT_ACCOUNT_ID, data_dir=None, said=said
    )

    assert any(OWNER_PREFERENCE in context for context in contexts)
    assert any(f"{OWNER_MARK} pattern." in context for context in contexts) is recall_pattern
    assert any(f"{OWNER_MARK} said aloud" in context for context in contexts)
    assert ("user", said) in [(role, text) for _s, role, text in _rows(data_dir)]
    assert _rows(member_root) == []
    assert set(owners) == {DEFAULT_ACCOUNT_ID}
    assert readings_for == [None]


def test_spoken_two_chat_request_reaches_the_model_with_both_summaries(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    for summary in ("Tambor antigo.", "Vaso azul.", "Saturno pelo telescópio."):
        previous = store.create_session()
        store.add_turn(previous, "user", "voice", "pt", summary)
        store.end_session(previous, summary)
    question = "Aqui testando a voooz. Aliás, o que você lembraaa dos nossos últimos dois papos?"
    contexts, _, _ = _call_as(
        monkeypatch, account_id=DEFAULT_ACCOUNT_ID, data_dir=None, said=question, language=Language.PT
    )
    answered = [context for context in contexts if question in context]
    assert answered
    for context in answered:
        newest_first = [
            context.index(text)
            for text in ("Saturno pelo telescópio.", "Vaso azul.", "Tambor antigo.")
        ]
        assert newest_first == sorted(newest_first)
    assert ("user", question) in [(role, text) for _s, role, text in _rows(data_dir)]


def test_a_reconnect_gives_the_model_the_conversation_from_its_first_word(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    for turn in range(60):
        store.add_turn(session, "user", "voice", "en", f"Remark {turn} of mine.")
        store.add_turn(session, "assistant", "voice", "en", f"Answer {turn} of yours.")
    question = "What did I tell you at the start?"
    contexts, _, _ = _call_as(
        monkeypatch, account_id=DEFAULT_ACCOUNT_ID, data_dir=None, said=question,
        language=Language.EN, resume=session,
    )
    answered = [context for context in contexts if question in context]
    assert answered
    for context in answered:
        assert "Remark 0 of mine." in context
        assert "Answer 59 of yours." in context
