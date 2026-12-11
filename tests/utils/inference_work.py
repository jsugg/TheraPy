"""What recognition or reply work a server still has open, read from its log records."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

__all__ = ["CLOSING_EVENTS", "open_inference_work"]

#: Every record that can close open work: a waiter wakes on any of these.
#: `voice.decode_skipped` is not one: the decode it skips still ends in a
#: `voice.recording_heard_out`, and counting both closed a decode twice.
CLOSING_EVENTS = frozenset(
    {
        "voice.recording_heard_out",
        "llm.attempt",
        "voice.reply_archived",
        "voice.turn_refused",
    }
)


def open_inference_work(records: Iterable[Mapping[str, object]]) -> dict[str, int]:
    """Count the recognition and reply work still open, by kind.

    `decoding` and `answering` pair each stage's start with its end. Alone they
    read the gaps between stages as nothing at all: a turn whose words are back
    but whose reply has not started, and a reply whose words are done but whose
    speech is still being made. `unanswered` holds a turn across both, from its
    words coming back until a `voice.reply_archived` or `voice.turn_refused`
    names it.

    Only the turn id settles a turn. One connection's replies share a trace and
    a span, so either would settle a later turn with an earlier reply's archive;
    an archive that names no turn settles none, and a reply answering several
    turns, which names none, holds this open until a waiter's deadline says so.
    """
    counts = {"decoding": 0, "answering": 0}
    worded: dict[str, None] = {}
    settled: set[str] = set()
    for record in records:
        name = record.get("event.name")
        turn_id = record.get("turn_id")
        if name == "voice.decode_started":
            counts["decoding"] += 1
        elif name == "voice.recording_heard_out":
            counts["decoding"] -= 1
            if record.get("outcome") == "success" and isinstance(turn_id, str):
                worded[turn_id] = None
        elif name == "llm.attempt_started":
            counts["answering"] += 1
        elif name == "llm.attempt":
            counts["answering"] -= 1
        elif name in {"voice.reply_archived", "voice.turn_refused"} and isinstance(
            turn_id, str
        ):
            settled.add(turn_id)
    counts["unanswered"] = sum(1 for turn_id in worded if turn_id not in settled)
    return counts
