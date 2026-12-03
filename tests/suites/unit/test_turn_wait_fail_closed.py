"""The turn-wait report fails closed: no number is better than a wrong one.

Each test rebuilds a probe from review R38. The owner judges weeks of use from
this report, so a read that cannot be trusted ends with a fixed message and a
non-zero exit, and nothing a response, a record or an exception carries is
ever printed.
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import urllib.error
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from email.message import Message
from pathlib import Path
from typing import IO, cast
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts.observability import disk_guard, turn_wait

CANARY = "CANARY-r38-said-out-loud"
REPO = Path(__file__).resolve().parents[3]
DAY = date(2026, 11, 2)
FIRST = int(datetime(2026, 11, 2, 9, 0, tzinfo=UTC).timestamp()) * 10**9
PHASES = "endpoint=1,stt=2,context=3,persist_user=4,llm=5,reply_gate=6,tts=7,output=8"

Opener = Callable[[str, float], IO[bytes]]


def _labels(**override: str) -> dict[str, str]:
    return {
        "service_name": "therapy",
        "service_instance_id": "a",
        "deployment_environment": "dogfood",
        "event_name": "voice.turn",
        "component": "voice",
        "operation": "turn",
        "outcome": "success",
        "duration_ms": "50",
        "phase_ms": PHASES,
        **override,
    }


def _stream(
    at: int = FIRST,
    line: str = "voice.turn",
    metadata: Mapping[str, Mapping[str, str]] | None = None,
    labels: Mapping[str, str] | None = None,
) -> dict[str, object]:
    value: list[object] = [str(at), line]
    if metadata is not None:
        value.append(dict(metadata))
    return {"stream": _labels(**(labels or {})), "values": [value]}


def _document(*streams: dict[str, object]) -> dict[str, object]:
    return {
        "status": "success",
        "data": {"resultType": "streams", "result": list(streams)},
    }


def _counted(document: object, url: str) -> bytes:
    """Loki's honest count of the records in `document` that fall in the
    count query's window `(time - w, time]`."""
    params = {key: values[0] for key, values in parse_qs(urlsplit(url).query).items()}
    at = int(params["time"])
    window = int(params["query"].rsplit("[", 1)[1].split("s]", 1)[0]) * 10**9
    data = cast("dict[str, object]", document).get("data")
    streams: object = (
        cast("dict[str, object]", data).get("result") if isinstance(data, dict) else []
    )
    counted = sum(
        1
        for stream in cast("list[dict[str, object]]", streams)
        for value in cast("list[list[str]]", stream["values"])
        if at - window < int(value[0]) <= at
    )
    result: list[object] = (
        []
        if counted == 0
        else [{"metric": {}, "value": [(at // 10**6) / 1000, str(counted)]}]
    )
    return json.dumps(
        {"status": "success", "data": {"resultType": "vector", "result": result}}
    ).encode()


def _is_count(url: str) -> bool:
    return urlsplit(url).path.endswith("/loki/api/v1/query")


def _answer(document: object) -> Opener:
    """Answers every page with `document` and the count with the number of
    its records, so a test exercises the records, not the count check."""
    body = json.dumps(document).encode()

    def answer(url: str, timeout: float) -> IO[bytes]:
        if _is_count(url):
            return io.BytesIO(_counted(document, url))
        return io.BytesIO(body)

    return answer


def _run(argv: list[str], *, opener: Opener | None = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = turn_wait.main(
            argv,
            **({"open_url": opener} if opener else {}),
        )
    return code, out.getvalue(), err.getvalue()


def _loki(opener: Opener, *argv: str) -> tuple[int, str, str]:
    day = DAY.isoformat()
    return _run(
        ["--loki", "http://127.0.0.1:3000/loki", "--since", day, "--until", day, *argv],
        opener=opener,
    )


def _http_error(url: str, timeout: float) -> IO[bytes]:
    headers = Message()
    headers["X-Canary"] = CANARY
    raise urllib.error.HTTPError(url, 503, CANARY, headers, io.BytesIO(CANARY.encode()))


def _unreachable(url: str, timeout: float) -> IO[bytes]:
    raise urllib.error.URLError(CANARY)


class _Truncated(io.BytesIO):
    def read(self, size: int | None = -1) -> bytes:
        raise http.client.IncompleteRead(CANARY.encode(), 100)


class _Dropped(io.BytesIO):
    def read(self, size: int | None = -1) -> bytes:
        raise ConnectionResetError(CANARY)


FAILURES: dict[str, Opener] = {
    "reason phrase, headers and error body": _http_error,
    "transport error text": _unreachable,
    "truncated transfer": lambda url, timeout: _Truncated(),
    "dropped transfer": lambda url, timeout: _Dropped(),
    "error envelope": _answer({"status": "error", "error": CANARY}),
    "not JSON": lambda url, timeout: io.BytesIO(CANARY.encode()),
    "truncated JSON": lambda url, timeout: io.BytesIO(f'{{"e":"{CANARY}'.encode()),
    "nested too deep": lambda url, timeout: io.BytesIO(
        ("[" * 100_000 + json.dumps(CANARY) + "]" * 100_000).encode()
    ),
}


@pytest.mark.parametrize("failure", FAILURES)
@pytest.mark.parametrize("as_json", [False, True])
def test_a_failed_read_says_only_what_the_tool_owns(
    failure: str, as_json: bool
) -> None:
    code, out, err = _loki(FAILURES[failure], *(["--json"] if as_json else []))

    assert code == 2
    assert out == ""
    assert err.startswith("turn_wait: cannot read Loki: ")
    assert err.count("\n") == 1
    assert CANARY not in err


def test_an_http_error_names_its_validated_status_code() -> None:
    _, _, err = _loki(_http_error)
    assert err == "turn_wait: cannot read Loki: it answered HTTP 503.\n"


RECORD_POSITIONS: dict[str, dict[str, object]] = {
    "label value": {"service_instance_id": CANARY},
    "unknown label": {"transcript": CANARY},
    "line": {"line": CANARY},
    "timestamp": {"at_text": CANARY},
    "metadata value": {"metadata": {"structuredMetadata": {"reason": CANARY}}},
    "metadata key": {"metadata": {"structuredMetadata": {CANARY: "1"}}},
    "metadata section": {"metadata": {CANARY: {CANARY: CANARY}}},
    "parsed field": {"metadata": {"parsed": {"message": CANARY}}},
    "duration": {"duration_ms": CANARY},
    "phase": {"phase_ms": f"llm={CANARY}"},
}


@pytest.mark.parametrize("position", RECORD_POSITIONS)
@pytest.mark.parametrize("as_json", [False, True])
def test_a_canary_anywhere_in_a_record_never_reaches_the_output(
    position: str, as_json: bool
) -> None:
    planted = dict(RECORD_POSITIONS[position])
    metadata = planted.pop("metadata", None)
    line = str(planted.pop("line", "voice.turn"))
    at_text = planted.pop("at_text", None)
    stream = _stream(
        line=line,
        metadata=metadata,  # type: ignore[arg-type]
        labels={key: str(value) for key, value in planted.items()},
    )
    if at_text is not None:
        stream["values"] = [[at_text, line]]
    document = _document(stream, _stream(FIRST + 1))

    code, out, err = _loki(
        _answer(document), "--messages", *(["--json"] if as_json else [])
    )

    assert CANARY not in out + err
    assert code in {0, 2, 4}


@pytest.mark.parametrize(
    "text",
    [
        f"12\t/data/{CANARY}\nFilesystem 1024-blocks Used Available Capacity Mounted on\n"
        "dev 20000000 1 15000000 15% /data\n",
        f"{CANARY}\t/data/loki\nFilesystem 1024-blocks Used Available Capacity Mounted on\n"
        "dev 20000000 1 15000000 15% /data\n",
        "12\t/data/loki\nFilesystem 1024-blocks Used Available Capacity Mounted on\n"
        f"dev 20000000 1 {CANARY} 15% /data\n",
    ],
)
def test_the_disk_guard_repeats_no_text_it_was_given(text: str) -> None:
    out, err = io.StringIO(), io.StringIO()
    disk_guard.main([], stdin=io.StringIO(text), stdout=out, stderr=err)

    assert CANARY not in out.getvalue() + err.getvalue()


class _PagedLoki:
    """Answers `query_range` forward, `limit` entries at a time, as Loki does."""

    def __init__(self, stamps: list[int]) -> None:
        self.stamps = sorted(stamps)
        self.requests = 0

    def __call__(self, url: str, timeout: float) -> IO[bytes]:
        if _is_count(url):
            every = [_stream(at) for at in self.stamps]
            return io.BytesIO(_counted(_document(*every), url))
        self.requests += 1
        params = {
            key: values[0] for key, values in parse_qs(urlsplit(url).query).items()
        }
        start, end, limit = (
            int(params["start"]),
            int(params["end"]),
            int(params["limit"]),
        )
        page = [(n, at) for n, at in enumerate(self.stamps) if start <= at < end][
            :limit
        ]
        streams = [_stream(at, labels={"duration_ms": str(50 + n)}) for n, at in page]
        return io.BytesIO(json.dumps(_document(*streams)).encode())


def _fetch(loki: _PagedLoki, limit: int) -> turn_wait.Reading:
    return turn_wait.read_loki(
        turn_wait.fetch_loki(
            "http://127.0.0.1:3000/loki",
            since=DAY,
            until=DAY,
            as_of=datetime(2026, 11, 3, tzinfo=UTC),
            limit=limit,
            open_url=loki,
        )
    )


def test_a_full_page_replays_its_last_timestamp_until_every_record_there_is_read() -> (
    None
):
    shared = [FIRST + 5] * 3
    loki = _PagedLoki([FIRST, FIRST + 1, *shared, FIRST + 9])

    reading = _fetch(loki, limit=4)

    assert sorted(turn.total_ms for turn in reading.turns) == [
        50.0 + n for n in range(6)
    ]


def test_more_records_at_one_timestamp_than_a_page_holds_fail_by_the_count() -> None:
    loki = _PagedLoki([FIRST] * 8 + [FIRST + 1])

    with pytest.raises(turn_wait.Unreadable, match="the read is incomplete"):
        _fetch(loki, limit=3)

    code, out, err = _loki(_PagedLoki([FIRST] * 1001 + [FIRST + 1]))
    assert (code, out) == (2, "")
    assert err == (
        "turn_wait: cannot read Loki: for 2026-11-02 it counts 1002 records and "
        "returned 1001; the read is incomplete.\n"
    )


def test_a_full_page_at_one_timestamp_is_read_on_when_the_count_agrees() -> None:
    reading = _fetch(_PagedLoki([FIRST] * 3 + [FIRST + 1]), limit=3)

    assert sorted(turn.total_ms for turn in reading.turns) == [50.0, 51.0, 52.0, 53.0]


@pytest.mark.parametrize(
    ("stream", "metadata"), [("dogfood", "test"), ("test", "dogfood")]
)
def test_metadata_never_overrides_the_streams_environment(
    stream: str, metadata: str
) -> None:
    conflicting = {"structuredMetadata": {"deployment_environment": metadata}}
    document = _document(
        _stream(metadata=conflicting, labels={"deployment_environment": stream}),
        _stream(FIRST + 1),
    )

    reading = turn_wait.read_loki([document], environment="dogfood")

    assert len(reading.turns) == 1
    assert reading.rejected == {"conflicting_fields": 1}


def test_a_stream_without_an_environment_label_is_rejected_not_guessed() -> None:
    stream = _stream(
        metadata={"structuredMetadata": {"deployment_environment": "dogfood"}}
    )
    labels = cast("dict[str, str]", stream["stream"])
    del labels["deployment_environment"]

    reading = turn_wait.read_loki([_document(stream)], environment="dogfood")

    assert (reading.turns, reading.rejected) == ([], {"no_environment": 1})


def test_a_stream_of_the_other_environment_is_rejected_as_a_conflict() -> None:
    document = _document(_stream(labels={"deployment_environment": "test"}))

    reading = turn_wait.read_loki([document], environment="dogfood")

    assert (reading.turns, reading.rejected) == ([], {"conflicting_fields": 1})


@pytest.mark.parametrize(
    ("line", "parsed"),
    [
        ("voice.turn_drained", {"event_name": "voice.turn"}),
        ("voice.turn", {"event_name": "voice.turn_drained"}),
    ],
)
def test_the_line_and_the_event_name_must_both_say_voice_turn(
    line: str, parsed: dict[str, str]
) -> None:
    stream = _stream(line=line, metadata={"parsed": parsed})
    labels = cast("dict[str, str]", stream["stream"])
    del labels["event_name"]

    reading = turn_wait.read_loki([_document(stream)])

    assert (reading.turns, reading.rejected) == ([], {"wrong_event": 1})


def test_another_event_in_an_answer_is_rejected_as_the_wrong_event() -> None:
    document = _document(
        _stream(line="voice.turn_drained", labels={"event_name": "voice.turn_drained"})
    )

    reading = turn_wait.read_loki([document])

    assert (reading.turns, reading.rejected) == ([], {"wrong_event": 1})


MALFORMED: dict[str, object] = {
    "no data": {"status": "success"},
    "matrix result": {
        "status": "success",
        "data": {"resultType": "matrix", "result": []},
    },
    "result not a list": {
        "status": "success",
        "data": {"resultType": "streams", "result": {}},
    },
    "stream not an object": _document(cast("dict[str, object]", [])),
    "labels not strings": _document({"stream": {"a": 1}, "values": []}),
    "values not a list": _document({"stream": {}, "values": {}}),
    "empty value": _document({"stream": {}, "values": [[], [str(FIRST)]]}),
    "value too long": _document(
        {"stream": {}, "values": [[str(FIRST), "voice.turn", {}, "x"]]}
    ),
    "line not a string": _document({"stream": {}, "values": [[str(FIRST), 1]]}),
    "metadata not sections": _document(
        {"stream": {}, "values": [[str(FIRST), "voice.turn", {"parsed": "x"}]]}
    ),
}


@pytest.mark.parametrize("shape", MALFORMED)
def test_an_answer_of_the_wrong_shape_is_unreadable_not_empty(shape: str) -> None:
    code, out, err = _loki(_answer(MALFORMED[shape]))

    assert (code, out) == (2, "")
    assert err.startswith("turn_wait: cannot read Loki: ")
    with pytest.raises(turn_wait.Unreadable):
        turn_wait.read_loki([cast("dict[str, object]", MALFORMED[shape])])


def test_an_empty_answer_says_the_store_holds_none_for_that_environment_and_range() -> (
    None
):
    code, out, _ = _loki(_answer(_document()))

    assert code == 0
    assert (
        "No messages in dogfood from 2026-11-02 to 2026-11-02 (UTC): "
        "Loki counts none and returned none." in out
    )

    code, out, _ = _loki(_answer(_document()), "--json")
    report = json.loads(out)
    assert code == 0
    assert report["in_range"]["messages"] == 0
    assert report["environment"] == "dogfood"
    assert report["range"] == {
        "since": "2026-11-02",
        "until": "2026-11-02",
        "tz": "UTC",
        "as_of": None,
    }


STAGES = turn_wait.STAGES


def test_loki_records_one_nanosecond_apart_are_both_kept() -> None:
    reading = turn_wait.read_loki(
        [_document(_stream(FIRST + 1), _stream(FIRST + 2))], environment="dogfood"
    )

    assert len(reading.turns) == 2


def _turn(total: str, phases: str = PHASES) -> dict[str, object]:
    return _document(_stream(labels={"duration_ms": total, "phase_ms": phases}))


def test_stages_over_the_total_by_the_producers_rounding_are_tolerated() -> None:
    reading = turn_wait.read_loki([_turn("33")])

    assert len(reading.turns) == 1
    assert reading.turns[0].unattributed_ms == 0


@pytest.mark.parametrize(
    ("total", "phases", "reason"),
    [
        ("25", PHASES, "stages_exceed_total"),
        ("31.999", PHASES, "stages_exceed_total"),
        (
            "0",
            "endpoint=1," + ",".join(f"{s}=0" for s in STAGES[1:]),
            "total_below_minimum",
        ),
    ],
)
def test_stages_that_could_not_fit_their_total_are_rejected(
    total: str, phases: str, reason: str
) -> None:
    reading = turn_wait.read_loki([_turn(total, phases)])
    code, out, err = _loki(_answer(_turn(total, phases)), "--json")

    assert reading.turns == []
    assert reading.rejected == {reason: 1}
    assert (code, out) == (4, "")
    assert f"{reason}=1" in err


def test_eight_stages_each_rounded_up_half_a_millisecond_fit_their_total() -> None:
    # 1 + 2 + ... + 8 = 36 written; each could have been up to 0.5 ms less.
    reading = turn_wait.read_loki([_turn("32")])

    assert [turn.total_ms for turn in reading.turns] == [32.0]


def test_no_share_is_negative_and_unattributed_never_below_zero() -> None:
    document = _document(
        _stream(labels={"duration_ms": "33"}),
        _stream(FIRST + 1, labels={"duration_ms": "100"}),
    )

    code, out, _ = _loki(_answer(document), "--json", "--messages")
    report = json.loads(out)
    period = report["periods"][0]

    assert code == 0
    assert [(m["total_ms"], m["unattributed_ms"]) for m in report["messages"]] == [
        (33.0, 0.0),
        (100.0, 64.0),
    ]
    assert all(share >= 0 for share in period["share"].values())
    assert abs(period["unattributed_share"] - 64 / 133) < 1e-3
    assert abs(period["share"]["endpoint"] - 2 / 133) < 1e-3


class _Bounded(io.BytesIO):
    """A body that records how much the reader asked for."""

    asked: list[int | None]

    def __init__(self, body: bytes) -> None:
        super().__init__(body)
        self.asked = []

    def read(self, size: int | None = -1) -> bytes:
        self.asked.append(size)
        return super().read(size)


def test_a_loki_answer_over_the_byte_ceiling_is_refused_without_reading_it_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(turn_wait, "MAX_RESPONSE_BYTES", 64)
    body = _Bounded(json.dumps(_document(_stream())).encode())

    code, out, err = _loki(lambda url, timeout: body)

    assert (code, out) == (2, "")
    assert err == "turn_wait: cannot read Loki: its answer is over 64 bytes.\n"
    assert body.asked == [65]


def test_a_loki_timestamp_in_other_digits_is_rejected() -> None:
    reading = turn_wait.read_loki(
        [_document({"stream": _labels(), "values": [["\u0661" * 19, "voice.turn"]]})]
    )

    assert (reading.turns, reading.rejected) == ([], {"bad_timestamp": 1})


DEFINITIONS = (
    "nearest rank",
    "ceil(q × n)",
    "sum of that stage over the sum of the waits",
    "Loki record timestamp sets the UTC day and ISO week",
    "0.5 ms",
    "0.0005 ms",
)


def test_the_report_and_its_help_state_how_every_figure_is_computed() -> None:
    _, text, _ = _loki(_answer(_document(_stream())))
    _, document, _ = _loki(_answer(_document(_stream())), "--json")

    definitions = json.loads(document)["definitions"]
    for phrase in DEFINITIONS:
        assert phrase in text
        assert any(phrase in value for value in definitions.values())


def test_help_states_the_definitions(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        turn_wait.main(["--help"])

    shown = " ".join(capsys.readouterr().out.split())
    for phrase in DEFINITIONS:
        assert phrase in shown


def test_every_text_figure_names_its_environment_and_range() -> None:
    code, out, _ = _loki(_answer(_document(_stream())), "--by", "week")

    assert code == 0
    assert "Covers dogfood from 2026-11-02 to 2026-11-02 (UTC), read from Loki." in out
    assert (
        "2026-W45 in dogfood, window 2026-11-02 to 2026-11-02 (UTC), observed on 1 day "
        "(2026-11-02 to 2026-11-02)  1 messages"
    ) in out
    assert "Slowest 1 in dogfood from 2026-11-02 to 2026-11-02 (UTC) (ms):" in out


def test_every_json_figure_names_its_environment_and_range() -> None:
    code, out, _ = _loki(
        _answer(_document(_stream())), "--by", "week", "--json", "--messages"
    )
    report = json.loads(out)

    assert code == 0
    period = report["periods"][0]
    assert period["environment"] == "dogfood"
    assert period["window"] == {"from": "2026-11-02", "to": "2026-11-02"}
    assert report["slowest"][0]["environment"] == "dogfood"
    assert report["messages"][0]["environment"] == "dogfood"
