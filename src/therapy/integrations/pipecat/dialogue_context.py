"""Stored dialogue identity alongside Pipecat's provider-compatible messages."""

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import cast

from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage


def _is_dialogue(message: LLMContextMessage) -> bool:
    return isinstance(message, dict) and message.get("role") in ("user", "assistant")


type OrderKey = tuple[int, ...]


def _default_order(row: int, role: object = None) -> OrderKey:
    return (row, 1 if role == "assistant" else 0, row, row)


@dataclass(frozen=True, slots=True)
class DialogueRow:
    id: int
    role: str
    words: str
    order_key: OrderKey | None = None


class DialogueContext(LLMContext):
    """One conversation view. Each snapshot owns both its messages and row membership."""

    def __init__(self, source: LLMContext) -> None:
        original = source.get_messages()
        messages = deepcopy(original)
        super().__init__(messages=messages)
        by_object = dict(zip(map(id, original), messages, strict=True))
        self._rows: dict[int, LLMContextMessage] = {}
        self._orders: dict[int, OrderKey] = {}
        #: Notes placed by `note_before`, each with the row it belongs to.
        self._notes: list[tuple[int, LLMContextMessage]] = []
        if isinstance(source, DialogueContext):
            self._rows.update(
                (row, by_object[id(message)])
                for row, message in source._rows.items()
                if id(message) in by_object
            )
            self._orders.update(
                (row, order)
                for row, order in source._orders.items()
                if row in self._rows
            )
            self._notes = [
                (row, by_object[id(note)])
                for row, note in source._notes
                if id(note) in by_object
            ]
        self._next_row: ContextVar[int | None] = ContextVar("assistant_context_row", default=None)

    def _order_for(self, row: int) -> OrderKey:
        stored = self._orders.get(row)
        if stored is not None:
            return stored
        msg = self._rows.get(row)
        role = msg.get("role") if isinstance(msg, dict) else None
        return _default_order(row, role)

    def max_assistant_row(self) -> int:
        return max(
            (
                row
                for row, msg in self._rows.items()
                if isinstance(msg, dict) and msg.get("role") == "assistant"
            ),
            default=0,
        )

    def refresh_orders(self, orders: Mapping[int, OrderKey]) -> None:
        """Update order keys on all currently held rows (including startup rows) and reorder if changed."""
        changed = False
        for row in self._rows:
            new_order = orders.get(row)
            if new_order is not None and self._orders.get(row) != new_order:
                self._orders[row] = new_order
                changed = True
        if changed:
            self.reorder_by_orders()

    def set_messages(self, messages: list[LLMContextMessage]) -> None:
        """Keep identity through transforms that preserve a dialogue message.

        A note leaves with the row it belongs to.
        """
        alive = {id(message) for message in messages}
        self._rows = {row: message for row, message in self._rows.items() if id(message) in alive}
        self._orders = {row: order for row, order in self._orders.items() if row in self._rows}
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

    def relocate_notes(self, from_rows: frozenset[int], to_row: int) -> None:
        """Move anchored notes from `from_rows` to immediately before `to_row`."""
        if not from_rows or to_row not in self._rows:
            return
        moving = [
            (row, note)
            for row, note in self._notes
            if row in from_rows and row != to_row
        ]
        if not moving:
            return
        moving_ids = {id(note) for _, note in moving}
        messages = [m for m in self.get_messages() if id(m) not in moving_ids]
        anchor = self._rows[to_row]
        at = next((idx for idx, msg in enumerate(messages) if msg is anchor), -1)
        if at < 0:
            return
        for offset, (_, note) in enumerate(moving):
            messages.insert(at + offset, note)
        self.set_messages(messages)
        # Preserve original row membership in self._notes so emotion anchor
        # discard_notes(later_row) still finds the relocated note if invalidated.
        self._notes = [
            (row, note) for row, note in self._notes if id(note) not in moving_ids
        ] + moving

    def reorder_by_orders(self, *, force: bool = False) -> None:
        """Physically order tracked dialogue rows (with their anchored and preceding notes) by OrderKey."""
        if len(self._rows) < 2 or (not force and not self._orders):
            return
        messages = self.get_messages()
        owned = {id(msg): row for row, msg in self._rows.items()}
        note_owner = {id(note): row for row, note in self._notes}
        leading_prefix: list[LLMContextMessage] = []
        notes_for_row: dict[int, list[LLMContextMessage]] = {}
        blocks: list[tuple[int, list[LLMContextMessage]]] = []
        pending_notes: list[LLMContextMessage] = []
        seen_dialogue = False
        for item in messages:
            if (anchored_row := note_owner.get(id(item))) is not None and anchored_row in self._rows:
                notes_for_row.setdefault(anchored_row, []).append(item)
                continue
            row_id = owned.get(id(item))
            if row_id is not None:
                seen_dialogue = True
                blocks.append((row_id, [*pending_notes, item]))
                pending_notes = []
            elif not seen_dialogue:
                # Preserve leading system instructions AND any untracked
                # opening dialogue ahead of the first tracked row while still
                # allowing tracked rows behind them to reorder cleanly.
                leading_prefix.append(item)
            elif _is_dialogue(item):
                # Untracked dialogue between tracked rows stays attached behind
                # its preceding tracked block rather than aborting reordering.
                blocks[-1][1].extend(pending_notes)
                blocks[-1][1].append(item)
                pending_notes = []
            else:
                pending_notes.append(item)
        if len(blocks) < 2:
            return
        order_keys = [self._order_for(row_id) for row_id, _ in blocks]
        if all(order_keys[i] <= order_keys[i + 1] for i in range(len(order_keys) - 1)):
            return
        blocks.sort(key=lambda pair: self._order_for(pair[0]))
        rebuilt: list[LLMContextMessage] = list(leading_prefix)
        for row_id, chunk in blocks:
            rebuilt.extend(notes_for_row.get(row_id, ()))
            rebuilt.extend(chunk)
        rebuilt.extend(pending_notes)
        self.set_messages(rebuilt)

    def identify_tail(
        self,
        rows: Sequence[int | None],
        *,
        orders: Mapping[int, OrderKey] | None = None,
    ) -> None:
        """Bind freshly rehydrated dialogue to the corresponding durable rows."""
        if rows:
            dialogue = [message for message in self.get_messages() if _is_dialogue(message)]
            self._rows.update(
                (row, message) for row, message in zip(rows, dialogue[-len(rows):], strict=True)
                if row is not None
            )
            if orders is not None:
                for row in rows:
                    if row is not None and row in orders and row in self._rows:
                        self._orders[row] = orders[row]
                self.reorder_by_orders()

    def restrict(
        self, through: int, *, through_order: OrderKey | None = None
    ) -> None:
        """Keep a detached request from including a later committed dialogue row."""
        if through_order is not None:
            later = {
                id(message)
                for row, message in self._rows.items()
                if self._order_for(row) > through_order
            }
        else:
            later = {
                id(message) for row, message in self._rows.items() if row > through
            }
        if later:
            self.set_messages(
                [message for message in self.get_messages() if id(message) not in later]
            )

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

    def merge(
        self,
        rows: Sequence[DialogueRow],
        *,
        through: int | None = None,
        through_order: OrderKey | None = None,
    ) -> tuple[DialogueRow, ...]:
        """Install the eligible rows of this history in O(M + N log N), preserving note placement."""
        merged: list[DialogueRow] = []
        unseen: list[DialogueRow] = []
        orders_updated = False
        seen_unseen_ids: set[int] = set()
        for row in rows:
            row_order = row.order_key
            if through_order is not None:
                effective = row_order if row_order is not None else _default_order(row.id)
                if effective > through_order:
                    continue
            elif through is not None and row.id > through:
                continue
            if row.id in self._rows:
                if row_order is not None and self._orders.get(row.id) != row_order:
                    self._orders[row.id] = row_order
                    orders_updated = True
                continue
            if row.id in seen_unseen_ids:
                continue
            seen_unseen_ids.add(row.id)
            unseen.append(row)
        if orders_updated:
            self.reorder_by_orders()
        if not unseen:
            return ()
        if len(unseen) == 1:
            row = unseen[0]
            if self.install_words(row.id, row.role, row.words, order_key=row.order_key):
                return (row,)
            return ()
        # Sort incoming unseen rows once (O(N log N)), then perform one linear
        # merge pass over existing messages (O(M + N)) matching `install()`
        # placement semantics for both leading/trailing notes and untracked
        # dialogue rows.
        unseen_prepared = [
            (
                row,
                row.order_key
                if row.order_key is not None
                else _default_order(row.id, row.role),
                cast(LLMContextMessage, {"role": row.role, "content": row.words}),
            )
            for row in unseen
        ]
        unseen_prepared.sort(key=lambda item: item[1])
        messages = self.get_messages()
        owned = {id(msg): stored for stored, msg in self._rows.items()}
        anchored_note_ids = {id(note) for _r, note in self._notes}
        rebuilt: list[LLMContextMessage] = []
        pending_notes: list[LLMContextMessage] = []
        seen_dialogue = False
        u_idx = 0
        u_total = len(unseen_prepared)
        for item in messages:
            stored = owned.get(id(item))
            if stored is not None:
                stored_order = self._order_for(stored)
                while u_idx < u_total:
                    u_row, u_order, u_msg = unseen_prepared[u_idx]
                    is_later = (
                        stored_order > u_order
                        if (u_row.order_key is not None or stored in self._orders)
                        else stored > u_row.id
                    )
                    if not is_later:
                        break
                    rebuilt.append(u_msg)
                    u_idx += 1
                rebuilt.extend(pending_notes)
                pending_notes.clear()
                rebuilt.append(item)
                seen_dialogue = True
            elif _is_dialogue(item):
                rebuilt.extend(pending_notes)
                pending_notes.clear()
                rebuilt.append(item)
                seen_dialogue = True
            elif not seen_dialogue and id(item) not in anchored_note_ids:
                rebuilt.append(item)
            else:
                pending_notes.append(item)
        rebuilt.extend(pending_notes)
        while u_idx < u_total:
            rebuilt.append(unseen_prepared[u_idx][2])
            u_idx += 1
        for u_row, _u_order, u_msg in unseen_prepared:
            self._rows[u_row.id] = u_msg
            if u_row.order_key is not None:
                self._orders[u_row.id] = u_row.order_key
            merged.append(u_row)
        super().set_messages(rebuilt)
        return tuple(merged)

    def install_words(
        self,
        row: int,
        role: str,
        words: str,
        *,
        order_key: OrderKey | None = None,
    ) -> bool:
        message = cast(LLMContextMessage, {"role": role, "content": words})
        return self.install(row, message, order_key=order_key)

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

    def install(
        self,
        row: int,
        message: LLMContextMessage,
        *,
        order_key: OrderKey | None = None,
    ) -> bool:
        """Insert a durable message in session/epoch order, leaving existing notes in place."""
        if row in self._rows:
            return False
        role = message.get("role") if isinstance(message, dict) else None
        my_order = order_key if order_key is not None else _default_order(row, role)
        owned = {id(item): stored for stored, item in self._rows.items()}
        messages = self.get_messages()
        previous_dialogue: int | None = None
        for index, item in enumerate(messages):
            if (stored := owned.get(id(item))) is not None:
                is_later = (
                    self._order_for(stored) > my_order
                    if (order_key is not None or stored in self._orders)
                    else stored > row
                )
                if is_later:
                    # The notes between these two speakers stay with the following
                    # speaker. A leading system prompt remains at the front, while
                    # notes anchored to `stored` stay directly ahead of `stored`.
                    if previous_dialogue is None:
                        anchored_ids = {
                            id(note) for r, note in self._notes if r == stored
                        }
                        at = next(
                            (
                                i
                                for i, cand in enumerate(messages[:index])
                                if id(cand) in anchored_ids
                            ),
                            index,
                        )
                    else:
                        at = previous_dialogue + 1
                    messages.insert(at, message)
                    break
            if _is_dialogue(item):
                previous_dialogue = index
        else:
            messages.append(message)
        self._rows[row] = message
        if order_key is not None:
            self._orders[row] = order_key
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
