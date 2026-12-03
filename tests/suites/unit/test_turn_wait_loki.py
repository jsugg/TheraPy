"""The turn-wait report reads the same `voice.turn` records back from Loki.

The server exports every owned log record over OTLP, and Loki keeps them past
the life of a container. Two kinds of fixture: `query_range` responses recorded
unredacted from the live store (tests/fixtures/loki, both encodings, seven days
of `|= "voice.turn"` with limit 20), and hand-built ones in the same shape whose
attributes come from the real `emit_event` record, so they cannot drift from
what the server sends. The live store holds two environments: `dogfood`, the
owner's server, and `test`, the end-to-end servers that export to it too.
"""

from __future__ import annotations

import io
import json
import logging
import warnings
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts.observability import turn_wait
from therapy.observability.logging import (
    RateLimitFilter,
    RootPolicyFilter,
    broad_logger,
    emit_event,
)
from therapy.observability.routing import is_forbidden_broad_key

CANARY = "CANARY-51c2-said-out-loud"
DAY_NS = 86_400 * 10**9
PHASES = "endpoint=250,stt=700,context=100,persist_user=10,llm=2000,reply_gate=10,tts=300,output=20"


def _exported_turn_attributes() -> dict[str, object]:
    """The attributes OTLP carries for one `voice.turn`, from the real handler."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
        from opentelemetry.sdk._logs.export import (
            InMemoryLogRecordExporter,
            SimpleLogRecordProcessor,
        )
    exporter = InMemoryLogRecordExporter()
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
    handler = LoggingHandler(level=logging.NOTSET, logger_provider=provider)
    for log_filter in (
        RootPolicyFilter(),
        RateLimitFilter(),
    ):
        handler.addFilter(log_filter)
    root = logging.getLogger()
    broad = broad_logger()
    therapy = logging.getLogger("therapy")
    level = root.level
    broad_state = (broad.level, broad.propagate, broad.disabled)
    therapy_state = (therapy.level, therapy.propagate, therapy.disabled)
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    broad.setLevel(logging.NOTSET)
    broad.propagate = True
    broad.disabled = False
    therapy.setLevel(logging.NOTSET)
    therapy.propagate = True
    therapy.disabled = False
    try:
        emit_event(
            "voice.turn",
            component="voice",
            operation="turn",
            outcome="success",
            duration_ms=3400.0,
        )
    finally:
        root.setLevel(level)
        root.removeHandler(handler)
        broad.setLevel(broad_state[0])
        broad.propagate = broad_state[1]
        broad.disabled = broad_state[2]
        therapy.setLevel(therapy_state[0])
        therapy.propagate = therapy_state[1]
        therapy.disabled = therapy_state[2]
    (exported,) = exporter.get_finished_logs()
    record = exported.log_record
    assert record.body == "voice.turn"
    attrs: dict[str, object] = dict(record.attributes or {})
    attrs["phase_ms"] = PHASES
    return attrs


def _as_loki_metadata(attributes: Mapping[str, object]) -> dict[str, str]:
    return {key.replace(".", "_"): str(value) for key, value in attributes.items()}


def _ns(at: datetime) -> str:
    return str(int(at.timestamp() * 10**9))


def _stream(
    metadata: Mapping[str, str], values: list[list[object]], instance: str = "inst-a"
) -> dict[str, object]:
    labels = {
        "service_name": "therapy",
        "service_instance_id": instance,
        "deployment_environment": "dogfood",
        "detected_level": "info",
        **metadata,
    }
    return {"stream": labels, "values": values}


def _document(*streams: dict[str, object]) -> dict[str, object]:
    return {
        "status": "success",
        "data": {"resultType": "streams", "result": list(streams), "stats": {}},
    }


def _turn_metadata(duration_ms: str, phases: str = PHASES) -> dict[str, str]:
    metadata = _as_loki_metadata(_exported_turn_attributes())
    metadata["duration_ms"] = duration_ms
    metadata["phase_ms"] = phases
    return metadata


FIRST = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
SECOND = datetime(2026, 11, 3, 21, 30, tzinfo=UTC)


def _hand_built_response() -> dict[str, object]:
    """Default encoding: structured metadata merged into each stream's labels."""
    drained = _as_loki_metadata(_exported_turn_attributes())
    drained["event_name"] = "voice.turn_drained"
    return _document(
        _stream(_turn_metadata("3400.0"), [[_ns(FIRST), "voice.turn"]]),
        _stream(_turn_metadata("5000.0"), [[_ns(SECOND), "voice.turn"]]),
        _stream(drained, [[_ns(SECOND), "voice.turn_drained"]]),
    )


def assert_content_free(document: Mapping[str, object]) -> None:
    """A `voice.turn` response carries no key the broad plane forbids, and no words.

    Applied to the hand-built fixture and to any recorded live response, which
    must pass it unredacted.
    """
    data = cast("dict[str, object]", document["data"])
    for stream in cast("list[dict[str, object]]", data["result"]):
        labels = cast("dict[str, str]", stream["stream"])
        for value in cast("list[list[object]]", stream["values"]):
            fields = dict(labels)
            if len(value) > 2:
                for section in cast("dict[str, dict[str, str]]", value[2]).values():
                    fields.update(section)
            for key in fields:
                assert not is_forbidden_broad_key(key), key
                assert not is_forbidden_broad_key(key.replace("_", ".")), key
            assert value[1] in {"voice.turn", fields.get("event_name")}, value[1]


def test_the_hand_built_response_is_content_free_and_the_check_bites() -> None:
    document = _hand_built_response()
    assert_content_free(document)
    leaked = _hand_built_response()
    stream = cast(
        "list[dict[str, dict[str, str]]]",
        cast("dict[str, object]", leaked["data"])["result"],
    )[0]
    stream["stream"]["transcript"] = CANARY
    with pytest.raises(AssertionError):
        assert_content_free(leaked)


def test_loki_records_read_as_the_turns_the_server_wrote() -> None:
    reading = turn_wait.read_loki([_hand_built_response()])

    assert [(turn.at, turn.total_ms) for turn in reading.turns] == [
        (FIRST, 3400.0),
        (SECOND, 5000.0),
    ]
    assert reading.turns[0].stages["llm"] == 2000.0
    assert reading.turns[1].unattributed_ms == 1610.0
    assert reading.rejected == {"wrong_event": 1}


def test_an_entry_the_store_returns_twice_is_an_error_not_collapsed() -> None:
    twice = _document(
        _stream(
            _turn_metadata("5000.0"),
            [[_ns(SECOND), "voice.turn"], [_ns(SECOND), "voice.turn"]],
        )
    )

    with pytest.raises(turn_wait.Unreadable, match="the store returned a record twice"):
        turn_wait.read_loki([twice])


def test_categorised_labels_read_the_same_as_merged_ones() -> None:
    metadata = _turn_metadata("3400.0")
    categorised = _document(
        {
            "stream": {"service_name": "therapy", "deployment_environment": "dogfood"},
            "values": [
                [
                    _ns(FIRST),
                    "voice.turn",
                    {"structuredMetadata": metadata, "parsed": {}},
                ]
            ],
        }
    )
    merged = _document(_stream(metadata, [[_ns(FIRST), "voice.turn"]]))

    assert (
        turn_wait.read_loki([categorised]).turns == turn_wait.read_loki([merged]).turns
    )


def test_unreadable_loki_records_are_counted_by_reason_and_never_echoed() -> None:
    document = _document(
        _stream(_turn_metadata(CANARY), [[_ns(FIRST), "voice.turn"]]),
        _stream(_turn_metadata("10.0", f"llm={CANARY}"), [[_ns(FIRST), "voice.turn"]]),
        _stream(_turn_metadata("10.0"), [[CANARY, "voice.turn"]]),
        _stream(
            {
                key: value
                for key, value in _turn_metadata("1.0").items()
                if key != "phase_ms"
            },
            [[_ns(FIRST), "voice.turn"]],
        ),
        _stream(
            {**_turn_metadata("4000.0"), "unexpected": CANARY},
            [[_ns(SECOND), "voice.turn"]],
        ),
        _stream(
            {"event_name": "llm.attempt", "reason": CANARY}, [[_ns(FIRST), CANARY]]
        ),
    )

    reading = turn_wait.read_loki([document])

    assert reading.rejected == {
        "bad_number": 1,
        "bad_phase": 1,
        "bad_timestamp": 1,
        "missing_field": 1,
        "wrong_event": 1,
    }
    assert len(reading.turns) == 1
    rendered = turn_wait.render_text(reading, by="day", slowest_count=5, messages=True)
    as_json = json.dumps(
        turn_wait.as_json(reading, by="day", slowest_count=5, messages=True)
    )
    assert CANARY not in rendered
    assert CANARY not in as_json


def _honest_count(document: Mapping[str, object], url: str) -> io.BytesIO:
    """What Loki's count query answers for the records in `document`: those of
    the queried environment in `(time - w, time]`."""
    params = {key: values[0] for key, values in parse_qs(urlsplit(url).query).items()}
    query, at = params["query"], int(params["time"])
    window = int(query.rsplit("[", 1)[1].split("s]", 1)[0]) * 10**9
    data = cast("dict[str, object]", document["data"])
    counted = sum(
        1
        for stream in cast("list[dict[str, dict[str, str]]]", data["result"])
        if f'deployment_environment="{_environment_of(stream)}"' in query
        for value in cast("list[list[str]]", stream["values"])
        if at - window < int(value[0]) <= at
    )
    result: list[object] = (
        []
        if counted == 0
        else [{"metric": {}, "value": [(at // 10**6) / 1000, str(counted)]}]
    )
    answer = {"status": "success", "data": {"resultType": "vector", "result": result}}
    return io.BytesIO(json.dumps(answer).encode())


def _environment_of(stream: Mapping[str, object]) -> object:
    return cast("dict[str, object]", stream["stream"]).get("deployment_environment")


def _is_count(url: str) -> bool:
    return urlsplit(url).path.endswith("/loki/api/v1/query")


class _FakeLoki:
    """Answers `query_range` from a list of entries, `limit` at a time, forward,
    and the count of them honestly."""

    def __init__(self, entries: list[tuple[int, str]]) -> None:
        self.entries = sorted(entries)
        self.requests: list[dict[str, str]] = []

    def __call__(self, url: str, timeout: float) -> io.BytesIO:
        if _is_count(url):
            every = [
                _stream(_turn_metadata(duration), [[str(at), "voice.turn"]])
                for at, duration in self.entries
            ]
            return _honest_count(_document(*every), url)
        parts = urlsplit(url)
        assert parts.path.endswith("/loki/api/v1/query_range"), url
        params = {key: values[0] for key, values in parse_qs(parts.query).items()}
        self.requests.append(params)
        start, end, limit = (
            int(params["start"]),
            int(params["end"]),
            int(params["limit"]),
        )
        assert params["direction"] == "forward"
        page = [(at, duration) for at, duration in self.entries if start <= at < end][
            :limit
        ]
        streams = [
            _stream(_turn_metadata(duration), [[str(at), "voice.turn"]])
            for at, duration in page
        ]
        return io.BytesIO(json.dumps(_document(*streams)).encode())


def _entries() -> list[tuple[int, str]]:
    base = int(datetime(2026, 11, 2, tzinfo=UTC).timestamp() * 10**9)
    return [
        (base + day * DAY_NS + n * 60 * 10**9, f"{4000 + n}.0")
        for day in range(3)
        for n in range(7)
    ]


def test_the_fetch_walks_the_days_and_pages_until_every_record_is_read() -> None:
    loki = _FakeLoki(_entries())

    documents = list(
        turn_wait.fetch_loki(
            "http://127.0.0.1:3100",
            since=date(2026, 11, 2),
            until=date(2026, 11, 4),
            as_of=datetime(2026, 11, 5, tzinfo=UTC),
            limit=3,
            open_url=loki,
        )
    )
    reading = turn_wait.read_loki(documents)

    assert len(reading.turns) == 21
    assert {request["query"] for request in loki.requests} == {turn_wait.LOKI_QUERY}
    starts = [int(request["start"]) for request in loki.requests]
    assert starts == sorted(starts)
    windows = sorted({int(request["end"]) for request in loki.requests})
    first = int(datetime(2026, 11, 2, tzinfo=UTC).timestamp() * 10**9)
    assert windows == [first + DAY_NS * (n + 1) for n in range(3)]


def test_main_reads_loki_and_says_nothing_it_was_not_built_to_say(
    capsys: pytest.CaptureFixture[str],
) -> None:
    loki = _FakeLoki(_entries())

    code = turn_wait.main(
        [
            "--loki",
            "http://127.0.0.1:3100",
            "--since",
            "2026-11-02",
            "--until",
            "2026-11-03",
            "--by",
            "day",
            "--json",
        ],
        open_url=loki,
    )

    out, err = capsys.readouterr()
    assert code == 0, err
    document = json.loads(out)
    assert [period["count"] for period in document["periods"]] == [7, 7]
    assert err == ""


def test_main_needs_a_source_and_a_first_day_for_loki(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert turn_wait.main([]) == 2
    assert (
        turn_wait.main(["--loki", "http://127.0.0.1:3100"], open_url=_FakeLoki([])) == 2
    )
    assert capsys.readouterr() == (
        "",
        "turn_wait: the arguments are not valid; see --help.\n" * 2,
    )


def test_an_unreachable_loki_is_reported_without_a_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse(url: str, timeout: float) -> io.BytesIO:
        raise OSError("connection refused")

    code = turn_wait.main(
        [
            "--loki",
            "http://127.0.0.1:9",
            "--since",
            "2026-11-02",
            "--until",
            "2026-11-02",
        ],
        open_url=refuse,
    )

    _, err = capsys.readouterr()
    assert code == 2
    assert err.startswith("turn_wait: cannot read Loki"), err


RECORDED = Path(__file__).resolve().parents[2] / "fixtures/loki"
RECORDED_DAY = date(2026, 11, 24)


def _recorded_raw(name: str) -> dict[str, object]:
    return cast(
        "dict[str, object]",
        json.loads((RECORDED / name).read_text(encoding="utf-8")),
    )


def _event_of(stream: Mapping[str, object], value: list[object]) -> object:
    fields = dict(cast("dict[str, object]", stream["stream"]))
    if len(value) > 2:
        for section in cast("dict[str, dict[str, object]]", value[2]).values():
            fields.update(section)
    return fields.get("event_name")


def _recorded(name: str) -> dict[str, object]:
    """What Loki answers for the exact filter `| event_name="voice.turn"`.

    The recordings were captured with the earlier substring filter
    `|= "voice.turn"`, so they also hold the other `voice.turn_*` events;
    the exact filter never returns those."""
    document = _recorded_raw(name)
    data = cast("dict[str, object]", document["data"])
    streams = [
        {
            **stream,
            "values": [
                v for v in stream["values"] if _event_of(stream, v) == "voice.turn"
            ],
        }
        for stream in cast("list[dict[str, list[list[object]]]]", data["result"])
    ]
    kept = [stream for stream in streams if stream["values"]]
    return {**document, "data": {**data, "result": kept}}


@pytest.mark.parametrize("name", ["voice_turn.json", "voice_turn_categorized.json"])
def test_the_recorded_live_responses_are_content_free(name: str) -> None:
    assert_content_free(_recorded_raw(name))


def test_events_the_exact_filter_excludes_are_rejected_if_an_answer_holds_them() -> (
    None
):
    reading = turn_wait.read_loki(
        [_recorded_raw("voice_turn.json")], environment="test"
    )

    assert len(reading.turns) == 3
    assert reading.rejected == {"wrong_event": 17}


def test_the_recorded_response_reads_its_turns_and_no_other_voice_turn_event() -> None:
    merged = turn_wait.read_loki([_recorded("voice_turn.json")], environment="test")
    categorised = turn_wait.read_loki(
        [_recorded("voice_turn_categorized.json")], environment="test"
    )

    assert [turn.total_ms for turn in merged.turns] == [12215.937, 95424.057, 10335.85]
    assert [turn.stages["llm"] for turn in merged.turns] == [1165.0, 59800.0, 237.0]
    assert merged.rejected == {}
    assert categorised.turns == merged.turns
    with pytest.raises(turn_wait.Unreadable, match="the store returned a record twice"):
        turn_wait.read_loki(
            [_recorded("voice_turn.json"), _recorded("voice_turn.json")],
            environment="test",
        )


def test_the_live_environment_is_the_default_and_never_mixed_with_another() -> None:
    document = _recorded("voice_turn.json")

    assert turn_wait.read_loki([document]).turns == []
    assert turn_wait.read_loki([document], environment="dogfood").turns == []
    assert len(turn_wait.read_loki([document], environment="test").turns) == 3


def test_the_query_selects_one_environment_and_the_exact_event() -> None:
    assert turn_wait.LOKI_QUERY == turn_wait.loki_query("dogfood")
    assert turn_wait.loki_query("test") == (
        '{service_name="therapy", deployment_environment="test"}'
        ' | event_name="voice.turn"'
    )
    assert turn_wait.count_query("test", 86400) == (
        f"sum(count_over_time({turn_wait.loki_query('test')} [86400s]))"
    )


class _RecordedLoki:
    """Answers every `query_range` with the recorded entries of the queried
    environment inside its window, and the count of them honestly."""

    def __init__(self, document: dict[str, object]) -> None:
        self.document = document
        self.queries: list[str] = []

    def __call__(self, url: str, timeout: float) -> io.BytesIO:
        if _is_count(url):
            return _honest_count(self.document, url)
        params = {
            key: values[0] for key, values in parse_qs(urlsplit(url).query).items()
        }
        self.queries.append(params["query"])
        start, end = int(params["start"]), int(params["end"])
        data = cast("dict[str, object]", self.document["data"])
        streams = [
            {
                **stream,
                "values": [v for v in stream["values"] if start <= int(v[0]) < end],
            }
            for stream in cast("list[dict[str, list[list[str]]]]", data["result"])
            if f'deployment_environment="{_environment_of(stream)}"' in params["query"]
        ]
        answer = {**self.document, "data": {**data, "result": streams}}
        return io.BytesIO(json.dumps(answer).encode())


@pytest.mark.parametrize(
    ("argv", "count"),
    [((), 0), (("--environment", "dogfood"), 0), (("--environment", "test"), 3)],
)
def test_main_reports_one_environment_and_asks_loki_for_that_one_only(
    argv: tuple[str, ...], count: int, capsys: pytest.CaptureFixture[str]
) -> None:
    loki = _RecordedLoki(_recorded("voice_turn.json"))
    day = RECORDED_DAY.isoformat()

    code = turn_wait.main(
        [
            "--loki",
            "http://127.0.0.1:3100",
            "--since",
            day,
            "--until",
            day,
            "--json",
            *argv,
        ],
        open_url=loki,
    )

    out, err = capsys.readouterr()
    assert code == 0, err
    assert sum(period["count"] for period in json.loads(out)["periods"]) == count
    environment = argv[1] if argv else "dogfood"
    assert set(loki.queries) == {turn_wait.loki_query(environment)}
