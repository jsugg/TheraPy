"""Reply-boundary attribution contracts for structured server events."""

from tests.utils.reply_boundaries import _analyse_reply_window
from tests.utils.server_events import ServerEvent

_U1 = "e36d7b08-d05d-4647-8ea4-14600e26f4a7"
_U2 = "1c30c43f-3161-4883-b078-ca5f0294278a"


def _event(ordinal: int, name: str, **record: object) -> ServerEvent:
    """Build one ordered structured event."""
    return ServerEvent(ordinal, {"event.name": name, **record})


def test_identified_archive_stays_with_its_reply_after_the_next_reply_starts() -> None:
    """Fill 11: a late U1 archive cannot be reassigned to U2 by position."""
    events = (
        _event(1, "voice.turn_drained", turn_id=_U1),
        _event(
            2,
            "llm.attempt_started",
            operation="reply",
            turn_id=_U1,
            trace_id="shared-trace",
            span_id="shared-span",
        ),
        _event(
            3,
            "llm.attempt",
            operation="reply",
            turn_id=_U1,
            trace_id="shared-trace",
            span_id="shared-span",
        ),
        _event(4, "voice.turn_drained", turn_id=_U2),
        _event(
            5,
            "llm.attempt_started",
            operation="reply",
            turn_id=_U2,
            trace_id="shared-trace",
            span_id="shared-span",
        ),
        _event(
            6,
            "voice.reply_archived",
            outcome="archived",
            turn_id=_U1,
            trace_id="shared-trace",
        ),
        _event(
            7,
            "llm.attempt",
            operation="reply",
            turn_id=_U2,
            trace_id="shared-trace",
            span_id="shared-span",
        ),
        _event(
            8,
            "voice.reply_archived",
            outcome="archived",
            turn_id=_U2,
            trace_id="shared-trace",
        ),
    )

    window = _analyse_reply_window(events, {_U1, _U2})

    assert len(window.boundaries) == 2
    assert [
        [event.record.get("turn_id") for event in boundary.terminals]
        for boundary in window.boundaries
    ] == [[_U1], [_U2]]
    assert [
        [event.record.get("turn_id") for event in boundary.archives]
        for boundary in window.boundaries
    ] == [[_U1], [_U2]]


def test_identity_less_terminals_and_archives_keep_positional_attribution() -> None:
    """Older logs without event identity retain the original window semantics."""
    events = (
        _event(1, "voice.turn_drained", turn_id=_U1),
        _event(
            2,
            "llm.attempt_started",
            operation="reply",
            turn_id=_U1,
            trace_id="shared-trace",
            span_id="shared-span",
        ),
        _event(
            3,
            "llm.attempt",
            operation="reply",
            trace_id="shared-trace",
            span_id="shared-span",
        ),
        _event(
            4,
            "voice.reply_archived",
            outcome="archived",
            trace_id="shared-trace",
        ),
        _event(5, "voice.turn_drained", turn_id=_U2),
        _event(
            6,
            "llm.attempt_started",
            operation="reply",
            turn_id=_U2,
            trace_id="shared-trace",
            span_id="shared-span",
        ),
        _event(
            7,
            "llm.attempt",
            operation="reply",
            trace_id="shared-trace",
            span_id="shared-span",
        ),
        _event(
            8,
            "voice.reply_archived",
            outcome="archived",
            trace_id="shared-trace",
        ),
    )

    window = _analyse_reply_window(events, {_U1, _U2})

    assert [len(boundary.terminals) for boundary in window.boundaries] == [1, 1]
    assert [len(boundary.archives) for boundary in window.boundaries] == [1, 1]


def test_identified_archive_belongs_only_to_latest_start_for_the_same_turn() -> None:
    """A repeated turn identity cannot complete two reply boundaries."""
    events = (
        _event(1, "voice.turn_drained", turn_id=_U1),
        _event(
            2,
            "llm.attempt_started",
            operation="reply",
            turn_id=_U1,
            trace_id="shared-trace",
            span_id="first-span",
        ),
        _event(
            3,
            "llm.attempt",
            operation="reply",
            turn_id=_U1,
            trace_id="shared-trace",
            span_id="first-span",
        ),
        _event(
            4,
            "llm.attempt_started",
            operation="reply",
            turn_id=_U1,
            trace_id="shared-trace",
            span_id="second-span",
        ),
        _event(
            5,
            "llm.attempt",
            operation="reply",
            turn_id=_U1,
            trace_id="shared-trace",
            span_id="second-span",
        ),
        _event(
            6,
            "voice.reply_archived",
            outcome="archived",
            turn_id=_U1,
            trace_id="shared-trace",
        ),
    )

    window = _analyse_reply_window(events, {_U1})

    assert [
        [event.ordinal for event in boundary.archives] for boundary in window.boundaries
    ] == [[], [6]]
