"""Where a message's wait went, read back from the `voice.turn` records over weeks.

The pipeline already writes one content-free `voice.turn` line per answered
turn, with every stage's milliseconds in `phase_ms`. These tests hold the
reader to that writer and to its arithmetic.
"""

from __future__ import annotations

from datetime import UTC, datetime

from scripts.observability import turn_wait

WRITTEN = int(datetime(2026, 11, 20, 10, tzinfo=UTC).timestamp()) * 10**9


def _as_loki(record: dict[str, object]) -> dict[str, object]:
    """The record as Loki answers it: attributes as string labels, dots as
    underscores, the line its body."""
    labels = {
        key.replace(".", "_"): str(value)
        for key, value in record.items()
        if key not in {"timestamp", "severity"}
    }
    return {
        "status": "success",
        "data": {
            "resultType": "streams",
            "result": [{"stream": labels, "values": [[str(WRITTEN), "voice.turn"]]}],
        },
    }


def _turn(at: str, total_ms: float, stages: dict[str, float]) -> turn_wait.Turn:
    return turn_wait.Turn(
        at=datetime.fromisoformat(at),
        total_ms=total_ms,
        stages={name: stages.get(name, 0.0) for name in turn_wait.STAGES},
    )


def test_a_turn_record_is_read_back_stage_by_stage() -> None:
    record: dict[str, object] = {
        "event_name": "voice.turn",
        "component": "voice",
        "operation": "turn",
        "outcome": "success",
        "service_name": "therapy",
        "deployment_environment": "test",
        "duration_ms": 3620.0,
        "phase_ms": (
            "endpoint=250,stt=700,context=100,persist_user=10,"
            "llm=2000,reply_gate=10,tts=500,output=50"
        ),
    }

    reading = turn_wait.read_loki(
        [_as_loki(record)],
        environment="test",
    )

    assert reading.rejected == {}
    assert len(reading.turns) == 1
    turn = reading.turns[0]
    assert round(turn.total_ms, 6) == 3620.0
    assert turn.stages == {
        "endpoint": 250.0,
        "stt": 700.0,
        "context": 100.0,
        "persist_user": 10.0,
        "llm": 2000.0,
        "reply_gate": 10.0,
        "tts": 500.0,
        "output": 50.0,
    }
    assert abs(turn.unattributed_ms) < 0.5


def test_a_week_of_messages_is_summarised_by_stage() -> None:
    turns = [
        _turn(
            f"2026-11-{16 + day:02d}T12:00:00+00:00",
            total,
            {"stt": stt, "llm": llm, "tts": tts},
        )
        for day, (total, stt, llm, tts) in enumerate(
            [
                (1000.0, 200.0, 600.0, 200.0),
                (2000.0, 200.0, 1600.0, 200.0),
                (3000.0, 400.0, 2400.0, 100.0),
                (4000.0, 400.0, 3000.0, 500.0),
            ]
        )
    ]
    turns.append(_turn("2026-11-23T12:00:00+00:00", 9000.0, {"llm": 9000.0}))

    weeks = turn_wait.summarise(turns, by="week")

    assert [week.label for week in weeks] == ["2026-W47", "2026-W48"]
    week = weeks[0]
    assert week.count == 4
    assert week.total.p50 == 2000.0
    assert week.total.p95 == 4000.0
    assert week.total.max == 4000.0
    assert week.stages["llm"].p50 == 1600.0
    assert week.stages["stt"].p95 == 400.0
    assert week.share["llm"] == 7600.0 / 10000.0
    assert week.share["context"] == 0.0
    assert round(week.unattributed_share, 9) == 0.02
    assert weeks[1].count == 1


def test_a_day_and_a_week_are_utc() -> None:
    late = _turn("2026-11-22T23:30:00+00:00", 1000.0, {"llm": 1000.0})
    ahead = _turn("2026-11-23T00:30:00+01:00", 1000.0, {"llm": 1000.0})

    assert [d.label for d in turn_wait.summarise([late, ahead], by="day")] == [
        "2026-11-22"
    ]
    assert [w.label for w in turn_wait.summarise([late, ahead], by="week")] == [
        "2026-W47"
    ]


def test_the_slowest_messages_say_which_stage_took_their_time() -> None:
    turns = [
        _turn("2026-11-20T10:00:00+00:00", 3000.0, {"llm": 2000.0, "tts": 1000.0}),
        _turn("2026-11-20T11:00:00+00:00", 9000.0, {"context": 7000.0, "llm": 2000.0}),
        _turn("2026-11-20T12:00:00+00:00", 1000.0, {"stt": 1000.0}),
    ]

    slowest = turn_wait.slowest(turns, 2)

    assert [turn.total_ms for turn in slowest] == [9000.0, 3000.0]
    assert [turn.dominant_stage for turn in slowest] == ["context", "llm"]
