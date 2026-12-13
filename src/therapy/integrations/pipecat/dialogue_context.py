"""Stored dialogue identity alongside Pipecat's provider-compatible messages."""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import cast

from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage


def _is_dialogue(message: LLMContextMessage) -> bool:
    return isinstance(message, dict) and message.get("role") in ("user", "assistant")


@dataclass(frozen=True, slots=True)
class DialogueRow:
    id: int
    role: str
    words: str


class DialogueContext(LLMContext):
    """One conversation view. Each snapshot owns both its messages and row membership."""

    def __init__(self, source: LLMContext) -> None:
        original = source.get_messages()
        messages = deepcopy(original)
        super().__init__(messages=messages)
        by_object = dict(zip(map(id, original), messages, strict=True))
        self._rows: dict[int, LLMContextMessage] = {}
        #: Notes placed by `note_before`, each with the row it belongs to.
        self._notes: list[tuple[int, LLMContextMessage]] = []
        if isinstance(source, DialogueContext):
            self._rows.update(
                (row, by_object[id(message)])
                for row, message in source._rows.items()
                if id(message) in by_object
            )
            self._notes = [
                (row, by_object[id(note)])
                for row, note in source._notes
                if id(note) in by_object
            ]
        self._next_row: ContextVar[int | None] = ContextVar("assistant_context_row", default=None)

    def set_messages(self, messages: list[LLMContextMessage]) -> None:
        """Keep identity through transforms that preserve a dialogue message.

        A note leaves with the row it belongs to.
        """
        alive = {id(message) for message in messages}
        self._rows = {row: message for row, message in self._rows.items() if id(message) in alive}
        orphaned = {id(note) for row, note in self._notes if row not in self._rows}
        self._notes = [
            (row, note) for row, note in self._notes
            if id(note) in alive and id(note) not in orphaned
        ]
        super().set_messages([message for message in messages if id(message) not in orphaned])

    def notes(self) -> tuple[tuple[int, LLMContextMessage], ...]:
        """The notes placed by `note_before`, each with the row it belongs to."""
        return tuple(self._notes)

    def is_note(self, message: object) -> bool:
        """Whether this message is a request-only note, never to be recorded."""
        return any(note is message for _, note in self._notes)

    def discard_notes(self, rows: frozenset[int]) -> None:
        omitted = {id(note) for row, note in self._notes if row in rows}
        if omitted:
            self.set_messages([item for item in self.get_messages() if id(item) not in omitted])

    def identify_tail(self, rows: Sequence[int | None]) -> None:
        """Bind freshly rehydrated dialogue to the corresponding durable rows."""
        if rows:
            dialogue = [message for message in self.get_messages() if _is_dialogue(message)]
            self._rows.update(
                (row, message) for row, message in zip(rows, dialogue[-len(rows):], strict=True)
                if row is not None
            )

    def restrict(self, through: int) -> None:
        """Keep a detached request from including a later committed dialogue row."""
        later = {id(message) for row, message in self._rows.items() if row > through}
        if later:
            self.set_messages([message for message in self.get_messages() if id(message) not in later])

    def omit_rows(self, rows: frozenset[int]) -> None:
        """Remove selected identities from this private request."""
        omitted = {id(self._rows[row]) for row in rows if row in self._rows}
        if omitted:
            self.set_messages([message for message in self.get_messages() if id(message) not in omitted])

    def holds(self, row: int) -> bool:
        return row in self._rows

    def replace_words(self, row: int, words: str) -> bool:
        """Say a row differently in this request only; it keeps its place and notes."""
        message = self._rows.get(row)
        messages = self.get_messages()
        for index, item in enumerate(messages):
            if item is message:
                replaced = cast(LLMContextMessage, {**cast(dict[str, object], message), "content": words})
                messages[index] = replaced
                self._rows[row] = replaced
                return True
        return False

    def next_row(self, after: int, role: str) -> int | None:
        """The first row after `after` in session order that `role` spoke, if held."""
        return min(
            (
                row for row, message in self._rows.items()
                if row > after and isinstance(message, dict) and message.get("role") == role
            ),
            default=None,
        )

    def words_for(self, row: int, role: str) -> str | None:
        message = self._rows.get(row)
        if isinstance(message, dict) and message.get("role") == role:
            content = message.get("content")
            if isinstance(content, str):
                return content
        return None

    def matches_words(self, row: int, role: str, words: str) -> bool:
        return self.words_for(row, role) == words

    def merge(self, rows: Sequence[DialogueRow], *, through: int | None = None) -> tuple[DialogueRow, ...]:
        """Install the eligible rows of this history, by its own membership."""
        return tuple(
            row for row in rows
            if (through is None or row.id <= through)
            and self.install_words(row.id, row.role, row.words)
        )

    def install_words(self, row: int, role: str, words: str) -> bool:
        message = cast(LLMContextMessage, {"role": role, "content": words})
        return self.install(row, message)

    def note_before(self, row: int, note: LLMContextMessage) -> bool:
        """Put a note immediately before a dialogue row, in this request only."""
        message = self._rows.get(row)
        messages = self.get_messages()
        for index, item in enumerate(messages):
            if item is message:
                messages.insert(index, note)
                self._notes.append((row, note))
                return True
        return False

    def reposition_before(
        self,
        anchor: int,
        predicate: Callable[[LLMContextMessage], bool],
    ) -> bool:
        """Move matching standalone system notes immediately ahead of `anchor` and its notes."""
        target = self._rows.get(anchor)
        if target is None:
            return False
        messages = self.get_messages()
        matching = [item for item in messages if predicate(item)]
        if not matching:
            return False
        matching_ids = {id(item) for item in matching}
        kept = [item for item in messages if id(item) not in matching_ids]
        anchor_note_ids = {id(note) for row, note in self._notes if row == anchor}
        insert_at = next(
            (
                index
                for index, item in enumerate(kept)
                if item is target or id(item) in anchor_note_ids
            ),
            len(kept),
        )
        kept[insert_at:insert_at] = matching
        self._notes = [
            (row, note) for row, note in self._notes if id(note) not in matching_ids
        ]
        super().set_messages(kept)
        return True

    def discard_matching_notes(
        self, predicate: Callable[[LLMContextMessage], bool]
    ) -> None:
        """Remove request-only notes matching `predicate` without touching dialogue rows."""
        omitted = {
            id(note) for _row, note in self._notes if predicate(note)
        }
        if omitted:
            self.set_messages(
                [item for item in self.get_messages() if id(item) not in omitted]
            )

    def install_words_before(
        self, anchor: int, row: int, role: str, words: str
    ) -> bool:
        """Install a row ahead of `anchor` and the notes leading to it, by position."""
        target = self._rows.get(anchor)
        if target is None:
            return self.install_words(row, role, words)
        if row in self._rows:
            return False
        message = cast(LLMContextMessage, {"role": role, "content": words})
        messages = self.get_messages()
        previous_dialogue: int | None = None
        for index, item in enumerate(messages):
            if item is target:
                messages.insert(
                    index if previous_dialogue is None else previous_dialogue + 1,
                    message,
                )
                break
            if _is_dialogue(item):
                previous_dialogue = index
        else:
            messages.append(message)
        self._rows[row] = message
        return True

    def install(self, row: int, message: LLMContextMessage) -> bool:
        """Insert a durable message in session order, leaving existing notes in place."""
        if row in self._rows:
            return False
        owned = {id(item): stored for stored, item in self._rows.items()}
        messages = self.get_messages()
        previous_dialogue: int | None = None
        for index, item in enumerate(messages):
            if (stored := owned.get(id(item))) is not None and stored > row:
                # The notes between these two speakers stay with the following
                # speaker. A leading system prompt remains at the front.
                at = index if previous_dialogue is None else previous_dialogue + 1
                messages.insert(at, message)
                break
            if _is_dialogue(item):
                previous_dialogue = index
        else:
            messages.append(message)
        self._rows[row] = message
        return True

    @contextmanager
    def identify_next_addition(self, row: int | None) -> Generator[None]:
        """Identify the assistant slot when Pipecat itself adds the aggregation."""
        token = self._next_row.set(row)
        try:
            yield
        finally:
            self._next_row.reset(token)

    def add_message(self, message: LLMContextMessage) -> None:
        if (row := self._next_row.get()) is None:
            super().add_message(message)
        else:
            self._next_row.set(None)
            self.install(row, message)
