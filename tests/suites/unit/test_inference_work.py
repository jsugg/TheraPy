"""When a server's log says its recognition and reply work is done."""

from __future__ import annotations

import pytest

from tests.utils.inference_work import CLOSING_EVENTS, open_inference_work

type Record = dict[str, object]

# Shapes as a real server writes them: one connection's replies share its trace
# and its pipeline's span (`real-voice-vo1endys`: two replies under b804710d).
_TRACE = "b11b05d5f0c24c63a0f4e3c2d1b0a998"
_PIPELINE_SPAN = "b804710dee357e98"
_T1 = "540aaec9-3d2f-4f1e-9a51-0c6b7d8e9f10"
_T2 = "1a1c5bb6-8e7d-4c3b-a291-f0e1d2c3b4a5"


def _identity(turn_id: str | None) -> Record:
    record: Record = {"trace_id": _TRACE, "span_id": _PIPELINE_SPAN}
    if turn_id is not None:
        record["turn_id"] = turn_id
    return record


def _heard(turn_id: str, *, words: bool = True) -> list[Record]:
    """One recording decoded: with words, or back empty."""
    return [
        {"event.name": "voice.decode_started", "turn_id": turn_id},
        {
            "event.name": "voice.recording_heard_out",
            "outcome": "success" if words else "empty",
            "turn_id": turn_id,
        },
    ]


def _skipped(turn_id: str) -> list[Record]:
    """A silent recording: skipped, and still heard out, as the decoder reports it."""
    return [
        {"event.name": "voice.decode_started", "turn_id": turn_id},
        {
            "event.name": "voice.decode_skipped",
            "outcome": "no_signal",
            "turn_id": turn_id,
        },
        {
            "event.name": "voice.recording_heard_out",
            "outcome": "empty",
            "turn_id": turn_id,
        },
    ]


def _drained(turn_id: str) -> Record:
    return {"event.name": "voice.turn_drained", **_identity(turn_id)}


def _replied(turn_id: str) -> list[Record]:
    """The reply's words, start to end; its speech is made after."""
    return [
        {
            "event.name": "llm.attempt_started",
            "operation": "reply",
            **_identity(turn_id),
        },
        {"event.name": "llm.attempt", "operation": "reply", **_identity(turn_id)},
    ]


def _archived(turn_id: str | None, outcome: str = "archived") -> Record:
    return {
        "event.name": "voice.reply_archived",
        "outcome": outcome,
        **_identity(turn_id),
    }


def _answered(turn_id: str) -> list[Record]:
    return [*_heard(turn_id), _drained(turn_id), *_replied(turn_id), _archived(turn_id)]


def _quiet(records: list[Record]) -> bool:
    return all(count <= 0 for count in open_inference_work(records).values())


def test_a_turn_whose_words_are_back_before_its_reply_starts_is_still_open() -> None:
    """The gap a gate red measured in: words back, reply not yet started."""
    records = [*_heard(_T1), _drained(_T1)]

    assert not _quiet(records), open_inference_work(records)


def test_a_reply_whose_words_are_done_before_its_speech_is_archived_is_open() -> None:
    """The reply's speech is still being made after its words end."""
    records = [*_heard(_T1), _drained(_T1), *_replied(_T1)]

    assert not _quiet(records), open_inference_work(records)


def test_a_turn_is_done_once_its_answer_is_archived() -> None:
    records = _answered(_T1)

    assert _quiet(records), open_inference_work(records)


def test_an_answer_settles_only_its_own_turn_not_one_heard_meanwhile() -> None:
    """Words that come back while the last reply is still being spoken are owed."""
    records = [
        *_heard(_T1),
        _drained(_T1),
        *_replied(_T1),
        *_heard(_T2),
        _archived(_T1),
    ]

    assert open_inference_work(records)["unanswered"] == 1


def test_an_earlier_reply_on_the_same_connection_does_not_settle_a_later_turn() -> None:
    """Both replies carry one trace and span; only the turn id tells them apart."""
    records = [*_answered(_T1), *_heard(_T2), _drained(_T2)]

    assert open_inference_work(records)["unanswered"] == 1


@pytest.mark.parametrize("outcome", ["discarded", "nothing"])
def test_an_archive_that_names_no_turn_settles_none(outcome: str) -> None:
    """An interruption reports `discarded` with no turn even when nothing was active."""
    records = [*_heard(_T1), _drained(_T1), _archived(None, outcome)]

    assert open_inference_work(records)["unanswered"] == 1


def test_a_turn_whose_memory_was_lost_is_still_answered() -> None:
    """`voice.turn_words_lost`: "the turn is still answerable" — it is not an end."""
    records = [
        *_heard(_T1),
        {"event.name": "voice.turn_words_lost", "outcome": "lost", "turn_id": _T1},
    ]

    assert open_inference_work(records)["unanswered"] == 1


def test_a_skipped_decode_closes_once() -> None:
    """A skipped decode is also heard out; closing it twice hid the next one."""
    records = [*_skipped(_T1), {"event.name": "voice.decode_started", "turn_id": _T2}]

    assert open_inference_work(records)["decoding"] == 1


def test_a_recording_that_came_back_empty_is_not_waited_on() -> None:
    assert _quiet(_heard(_T1, words=False))
    assert _quiet(_skipped(_T1))


def test_a_turn_the_server_refused_is_not_waited_on() -> None:
    records: list[Record] = [
        *_heard(_T1),
        {"event.name": "voice.turn_refused", "outcome": "unheard", "turn_id": _T1},
    ]

    assert _quiet(records), open_inference_work(records)


def test_a_decode_still_running_is_open() -> None:
    records: list[Record] = [{"event.name": "voice.decode_started", "turn_id": _T1}]

    assert not _quiet(records)


@pytest.mark.parametrize(
    "records",
    [
        _heard(_T1, words=False),
        _skipped(_T1),
        [*_heard(_T1, words=False), *_replied(_T1)],
        _answered(_T1),
        [*_heard(_T1), {"event.name": "voice.turn_refused", "turn_id": _T1}],
    ],
    ids=["heard-out", "skipped", "reply-ended", "archived", "refused"],
)
def test_the_record_that_ends_the_last_open_work_wakes_a_waiter(
    records: list[Record],
) -> None:
    """A closer the waiter does not wake on is seen only at its deadline."""
    *before, last = records

    assert not _quiet(before)
    assert _quiet(records)
    assert last["event.name"] in CLOSING_EVENTS
