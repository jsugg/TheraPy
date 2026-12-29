"""A conversation is named after what the *user* said.

The reported bug: a session was titled "Claro. Aquí soy yo, lista para
ayudarte…" — the companion's own opening greeting, promoted to the name of
someone's conversation. Titles exist so a person can find their own thoughts
again, so an assistant line is never a candidate.

These pin the three parts of the fix and the rule that binds them: the titler
is structurally unable to see an assistant turn, a provisional title exists
from the first user turn onward, the model upgrade only runs once there is
something to summarise, and a user rename beats all of it forever.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest

from therapy.memory import MemoryStore
from therapy.memory.store import PROVISIONAL_TITLE_CHARS, provisional_title
from therapy.memory.summarizer import (
    TITLE_UPGRADE_MIN_USER_TURNS,
    entitle,
    user_turns,
)

#: The exact line from the report — the companion clearing its throat.
GREETING = "Claro. Aquí soy yo, lista para ayudarte con lo que necesites hoy."
OPENING = "Voltei a tocar guitarra ao fim da tarde e senti-me melhor."


def _titles(store: MemoryStore, session_id: str) -> Mapping[str, object]:
    return next(row for row in store.sessions() if row["id"] == session_id)


class TestProvisionalTitle:
    """The deterministic half: no model, no network, no waiting."""

    def test_short_opening_is_used_whole(self) -> None:
        assert provisional_title("Hoje foi difícil.") == "Hoje foi difícil."

    def test_long_opening_cuts_on_a_word_boundary(self) -> None:
        title = provisional_title(OPENING)
        assert title is not None
        assert len(title) <= PROVISIONAL_TITLE_CHARS
        assert OPENING.startswith(title)
        # Mid-word truncation ("guitarr") reads as a rendering bug, not a title.
        assert not title.endswith(("guitarr", "tard", "senti-m"))
        assert title == "Voltei a tocar guitarra ao fim da tarde e"

    def test_whitespace_is_collapsed_not_preserved(self) -> None:
        assert provisional_title("  olá\n\n  mundo  ") == "olá mundo"

    def test_dangling_punctuation_is_dropped(self) -> None:
        assert provisional_title("a" * 40 + " tarde, noite") == "a" * 40 + " tarde"

    def test_a_single_overlong_word_still_yields_a_title(self) -> None:
        # No boundary to cut on. A hard slice beats no title at all.
        title = provisional_title("x" * 120)
        assert title == "x" * PROVISIONAL_TITLE_CHARS

    @pytest.mark.parametrize("text", ["", "   ", "\n\t "])
    def test_empty_input_yields_nothing_rather_than_an_empty_title(
        self, text: str
    ) -> None:
        assert provisional_title(text) is None


class TestTitleIsWrittenFromTheOpeningLine:
    """Storage half: the window between first turn and finalize is covered."""

    def test_first_user_turn_names_the_session_immediately(
        self, data_dir: Path
    ) -> None:
        assert data_dir.exists()
        store = MemoryStore()
        session_id = store.create_session()
        assert _titles(store, session_id)["title"] is None

        store.add_turn(session_id, "user", "text", "pt", OPENING)

        row = _titles(store, session_id)
        assert row["title"] == "Voltei a tocar guitarra ao fim da tarde e"
        assert row["title_source"] == "provisional"

    def test_an_assistant_turn_never_names_a_session(self, data_dir: Path) -> None:
        """The reported bug, at the storage layer.

        A companion that speaks first — a greeting, a check-in follow-up —
        must leave the session unnamed rather than name it after itself.
        """
        assert data_dir.exists()
        store = MemoryStore()
        session_id = store.create_session()

        store.add_turn(session_id, "assistant", "text", "es", GREETING)

        assert _titles(store, session_id)["title"] is None

        store.add_turn(session_id, "user", "text", "es", "Tuve una semana pesada.")
        assert _titles(store, session_id)["title"] == "Tuve una semana pesada."

    def test_later_user_turns_do_not_rename_the_session(self, data_dir: Path) -> None:
        """The *opening* line, not the most recent one."""
        assert data_dir.exists()
        store = MemoryStore()
        session_id = store.create_session()
        store.add_turn(session_id, "user", "text", "pt", "Primeira coisa.")
        store.add_turn(session_id, "user", "text", "pt", "Outra coisa diferente.")

        assert _titles(store, session_id)["title"] == "Primeira coisa."


class TestTheTitlerCannotSeeAssistantTurns:
    """The structural guarantee, asserted without reaching a model."""

    def test_user_turns_filters_the_companion_out(self) -> None:
        turns: Sequence[Mapping[str, object]] = [
            {"role": "assistant", "text": GREETING, "language": "es"},
            {"role": "user", "text": "Tuve una semana pesada.", "language": "es"},
        ]
        assert [turn["text"] for turn in user_turns(turns)] == [
            "Tuve una semana pesada."
        ]

    def test_a_greeting_only_session_is_not_titled_at_all(self) -> None:
        """No user turns means no eligible input, so no LLM call is made.

        `entitle` returning None here is what keeps the greeting out: there is
        no path where the model is handed the assistant's words and asked to
        name the conversation after them.
        """
        turns: Sequence[Mapping[str, object]] = [
            {"role": "assistant", "text": GREETING, "language": "es"},
        ]
        assert asyncio.run(entitle(turns)) is None

    def test_a_thin_session_is_not_sent_to_the_model(self) -> None:
        """Below the substance bar the provisional title already wins.

        Asserted by the absence of a network call: `complete()` is not
        monkeypatched here, so any attempt to reach a provider would fail
        loudly rather than return None.
        """
        turns: Sequence[Mapping[str, object]] = [
            {"role": "user", "text": "Olá.", "language": "pt"},
            {"role": "assistant", "text": "Olá. Como está?", "language": "pt"},
            {"role": "user", "text": "Bem.", "language": "pt"},
        ]
        assert len(user_turns(turns)) < TITLE_UPGRADE_MIN_USER_TURNS
        assert asyncio.run(entitle(turns)) is None

    def test_the_model_receives_only_user_lines(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[str] = []

        async def fake_complete(system: str, user: str, **_: object) -> str:
            seen.append(user)
            return "Uma semana pesada"

        monkeypatch.setattr("therapy.memory.summarizer.complete", fake_complete)
        turns: Sequence[Mapping[str, object]] = [
            {
                "role": "assistant",
                "text": GREETING,
                "language": "es",
                "modality": "text",
            },
            {
                "role": "user",
                "text": "Tuve una semana pesada.",
                "language": "es",
                "modality": "text",
            },
            {
                "role": "assistant",
                "text": "¿Qué pesó más?",
                "language": "es",
                "modality": "text",
            },
            {
                "role": "user",
                "text": "El trabajo, sobre todo.",
                "language": "es",
                "modality": "text",
            },
            {
                "role": "user",
                "text": "Y me siento culpable.",
                "language": "es",
                "modality": "text",
            },
        ]

        assert asyncio.run(entitle(turns)) == "Uma semana pesada"

        transcript = seen[0]
        assert "Claro" not in transcript, transcript
        assert "¿Qué pesó más?" not in transcript, transcript
        assert "assistant" not in transcript, transcript
        assert "El trabajo, sobre todo." in transcript


class TestManualOverrideOutlivesEveryGeneration:
    """The rule the spec calls the manual-override rule, end to end."""

    def test_a_rename_survives_three_more_turns_and_an_upgrade(
        self, data_dir: Path
    ) -> None:
        """The spec's acceptance case, replayed.

        Rename the `guitarra` session, keep talking, then let the finalizer's
        upgrade fire. The chosen name has to still be there.
        """
        assert data_dir.exists()
        store = MemoryStore()
        session_id = store.create_session()
        store.add_turn(session_id, "user", "text", "pt", OPENING)
        assert _titles(store, session_id)["title_source"] == "provisional"

        assert store.set_title(session_id, "A minha guitarra") is True

        for text in ("Toquei outra vez.", "Fez-me bem.", "Amanhã repito."):
            store.add_turn(session_id, "user", "text", "pt", text)
        store.set_auto_title(session_id, "Voltar à música ao fim do dia")

        row = _titles(store, session_id)
        assert row["title"] == "A minha guitarra"
        assert row["title_source"] == "user"

    def test_the_upgrade_replaces_a_provisional_title(self, data_dir: Path) -> None:
        """The other half: without a rename, the upgrade must land.

        A latch that never opens would be as wrong as one that never closes.
        """
        assert data_dir.exists()
        store = MemoryStore()
        session_id = store.create_session()
        store.add_turn(session_id, "user", "text", "pt", OPENING)

        store.set_auto_title(session_id, "Voltar à música ao fim do dia")

        row = _titles(store, session_id)
        assert row["title"] == "Voltar à música ao fim do dia"
        assert row["title_source"] == "auto"

    def test_a_failed_upgrade_leaves_the_working_title_standing(
        self, data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Blanking a title on a provider outage is worse than not upgrading."""
        assert data_dir.exists()
        store = MemoryStore()
        session_id = store.create_session()
        store.add_turn(session_id, "user", "text", "pt", OPENING)
        provisional = cast(str, _titles(store, session_id)["title"])

        async def exploding_complete(*_: object, **__: object) -> str:
            raise RuntimeError("provider is down")

        monkeypatch.setattr("therapy.memory.summarizer.complete", exploding_complete)
        turns: Sequence[Mapping[str, object]] = [
            {"role": "user", "text": OPENING, "language": "pt", "modality": "text"},
            {
                "role": "user",
                "text": "Mais uma coisa.",
                "language": "pt",
                "modality": "text",
            },
            {"role": "user", "text": "E outra.", "language": "pt", "modality": "text"},
        ]
        with pytest.raises(RuntimeError):
            asyncio.run(entitle(turns))

        # The finalizer's `if title:` guard is what stops the write; the row
        # is untouched either way.
        assert _titles(store, session_id)["title"] == provisional


def test_http_acceptance_labels_opening_fragment_as_provisional(data_dir: Path) -> None:
    store = MemoryStore(data_dir)
    sid, *_ = store.accept_http_turn(
        None, OPENING, "pt", submission_id=None, expected_generation=store.transcript_generation()
    )
    assert _titles(store, sid)["title_source"] == "provisional"
    store.set_auto_title(sid, "Voltar à música")
    assert _titles(store, sid)["title_source"] == "auto"
