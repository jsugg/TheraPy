"""Group drained voice turns by their server reply boundaries."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from tests.utils.server_events import ServerEvent, ServerEventCursor

__all__ = ["_analyse_reply_window", "_wait_for_reply_window"]


@dataclass(frozen=True)
class _ReplyBoundary:
    """One group of drained turns and the reply events that follow it."""

    drains: tuple[ServerEvent, ...]
    started: ServerEvent
    terminals: tuple[ServerEvent, ...]
    archives: tuple[ServerEvent, ...]


@dataclass(frozen=True)
class _ReplyWindow:
    """Server events from the first target drain through reply completion."""

    events: tuple[ServerEvent, ...]
    boundaries: tuple[_ReplyBoundary, ...]
    pending_drains: tuple[ServerEvent, ...]
    timed_out: bool


def _belongs_to_reply_boundary(
    event: ServerEvent,
    started_turn_id: object,
    next_start_ordinal: int | None,
    next_same_turn_start_ordinal: int | None,
) -> bool:
    """Match identified events to the latest same-turn reply start."""
    event_turn_id = event.record.get("turn_id")
    if event_turn_id is not None:
        return (
            started_turn_id is not None
            and event_turn_id == started_turn_id
            and (
                next_same_turn_start_ordinal is None
                or event.ordinal < next_same_turn_start_ordinal
            )
        )
    return next_start_ordinal is None or event.ordinal < next_start_ordinal


def _analyse_reply_window(
    events: tuple[ServerEvent, ...],
    turn_ids: set[str],
    *,
    close_ordinal: int | None = None,
) -> _ReplyWindow:
    """Group target drains and every reply attempt through an independent close."""
    first_drain = next(
        (
            index
            for index, event in enumerate(events)
            if event.record.get("event.name") == "voice.turn_drained"
            and event.record.get("turn_id") in turn_ids
        ),
        None,
    )
    if first_drain is None:
        return _ReplyWindow((), (), (), timed_out=False)

    window_events = tuple(
        event
        for event in events[first_drain:]
        if close_ordinal is None or event.ordinal <= close_ordinal
    )
    pending: list[ServerEvent] = []
    groups: list[tuple[tuple[ServerEvent, ...], ServerEvent]] = []
    for event in window_events:
        record = event.record
        if (
            record.get("event.name") == "voice.turn_drained"
            and record.get("turn_id") in turn_ids
        ):
            pending.append(event)
        elif (
            record.get("event.name") == "llm.attempt_started"
            and record.get("operation") == "reply"
        ):
            groups.append((tuple(pending), event))
            pending.clear()

    boundaries: list[_ReplyBoundary] = []
    for index, (drains, started) in enumerate(groups):
        next_start_ordinal = (
            groups[index + 1][1].ordinal if index + 1 < len(groups) else None
        )

        started_turn_id = started.record.get("turn_id")
        next_same_turn_start_ordinal = next(
            (
                later_started.ordinal
                for _later_drains, later_started in groups[index + 1 :]
                if later_started.record.get("turn_id") == started_turn_id
            ),
            None,
        )
        reply_events = tuple(
            event
            for event in window_events
            if event.ordinal > started.ordinal
            and _belongs_to_reply_boundary(
                event,
                started_turn_id,
                next_start_ordinal,
                next_same_turn_start_ordinal,
            )
        )
        trace_id = started.record.get("trace_id")
        span_id = started.record.get("span_id")
        boundaries.append(
            _ReplyBoundary(
                drains=drains,
                started=started,
                terminals=tuple(
                    event
                    for event in reply_events
                    if event.record.get("event.name") == "llm.attempt"
                    and event.record.get("operation") == "reply"
                    and trace_id is not None
                    and span_id is not None
                    and event.record.get("trace_id") == trace_id
                    and event.record.get("span_id") == span_id
                ),
                archives=tuple(
                    event
                    for event in reply_events
                    if event.record.get("event.name") == "voice.reply_archived"
                    and event.record.get("outcome") == "archived"
                    and trace_id is not None
                    and event.record.get("trace_id") == trace_id
                ),
            )
        )
    return _ReplyWindow(
        events=window_events,
        boundaries=tuple(boundaries),
        pending_drains=tuple(pending),
        timed_out=False,
    )


def _wait_for_reply_window(
    cursor: ServerEventCursor,
    turn_ids: set[str],
    *,
    deadline: float,
    close_when: Callable[[ServerEvent], bool] | None = None,
) -> _ReplyWindow:
    """Wait for complete replies, optionally through an independent close event."""
    while True:
        observed = _analyse_reply_window(cursor.snapshot(), turn_ids)
        drain_counts = Counter(
            str(event.record.get("turn_id"))
            for event in observed.events
            if event.record.get("event.name") == "voice.turn_drained"
            and event.record.get("turn_id") in turn_ids
        )
        complete = (
            all(drain_counts[turn_id] >= 1 for turn_id in turn_ids)
            and bool(observed.boundaries)
            and not observed.pending_drains
            and all(
                boundary.terminals and boundary.archives
                for boundary in observed.boundaries
            )
        )
        close_event = (
            next(
                (event for event in observed.events if close_when(event)),
                None,
            )
            if close_when is not None
            else None
        )
        if complete and close_when is not None and close_event is not None:
            return _analyse_reply_window(
                cursor.snapshot(), turn_ids, close_ordinal=close_event.ordinal
            )
        if complete and close_when is None:
            completion_ordinal = max(
                max(boundary.terminals[0].ordinal, boundary.archives[0].ordinal)
                for boundary in observed.boundaries
            )
            bounded_events = tuple(
                event
                for event in cursor.snapshot()
                if event.ordinal <= completion_ordinal
            )
            return _analyse_reply_window(bounded_events, turn_ids)
        if time.monotonic() >= deadline:
            return _ReplyWindow(
                events=observed.events,
                boundaries=observed.boundaries,
                pending_drains=observed.pending_drains,
                timed_out=True,
            )
        time.sleep(0.05)
