"""The turn-wait report is complete or it fails (review R38b).

The reader no longer infers completeness from its paging. For every window it
asks Loki how many matching records exist and compares that with the records
it read; any difference fails the read. Each test rebuilds a probe from R38 or
R38b against a fake Loki that answers both questions honestly unless a test
tampers with one of them.
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import re
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import IO, cast
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts.observability import turn_wait

CANARY = "CANARY-r38b-said-out-loud"
LOKI = "http://127.0.0.1:3000/api/datasources/proxy/uid/loki"
DAY = date(2026, 11, 2)
START = int(datetime(2026, 11, 2, tzinfo=UTC).timestamp()) * 10**9
END = START + 86_400 * 10**9
FIRST = START + 9 * 3600 * 10**9
PHASES = "endpoint=1,stt=2,context=3,persist_user=4,llm=5,reply_gate=6,tts=7,output=8"

Page = list[tuple[int, dict[str, str]]]
# A record's line, when a test needs one other than "voice.turn".
LINE = "__line__"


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


def _record(at: int, **override: str) -> tuple[int, dict[str, str]]:
    return at, _labels(**override)


def _streams(page: Page) -> list[dict[str, object]]:
    streams: dict[str, dict[str, object]] = {}
    for at, labels in page:
        line = labels.get(LINE, "voice.turn")
        labels = {key: value for key, value in labels.items() if key != LINE}
        key = json.dumps(labels, sort_keys=True)
        stream = streams.setdefault(key, {"stream": labels, "values": []})
        values = cast("list[object]", stream["values"])
        values.append([str(at), line])
    return list(streams.values())


def _body(document: object) -> IO[bytes]:
    return io.BytesIO(json.dumps(document).encode())


class FakeLoki:
    """Answers `query_range` forward a page at a time, and the count query
    over `(time - window, time]` as Loki's range vectors do. `pages` may
    tamper with each page it returns; `count` with each count."""

    def __init__(
        self,
        records: list[tuple[int, dict[str, str]]],
        *,
        pages: Callable[[int, Page], Page] | None = None,
        count: Callable[[int], object] | None = None,
    ) -> None:
        self.records = sorted(records, key=lambda record: record[0])
        self.tamper_page = pages
        self.tamper_count = count
        self.ranges: list[dict[str, str]] = []
        self.counts: list[dict[str, str]] = []

    def __call__(self, url: str, timeout: float) -> IO[bytes]:
        parts = urlsplit(url)
        params = {key: values[0] for key, values in parse_qs(parts.query).items()}
        if parts.path.endswith("/loki/api/v1/query_range"):
            self.ranges.append(params)
            start, end, limit = (int(params[key]) for key in ("start", "end", "limit"))
            assert params["direction"] == "forward"
            page = [r for r in self.records if start <= r[0] < end][:limit]
            if self.tamper_page is not None:
                page = self.tamper_page(len(self.ranges), page)
            return _body(
                {
                    "status": "success",
                    "data": {"resultType": "streams", "result": _streams(page)},
                }
            )
        assert parts.path.endswith("/loki/api/v1/query"), parts.path
        self.counts.append(params)
        at = int(params["time"])
        match = re.search(r"\[(\d+)s\]\)\)$", params["query"])
        assert match, params["query"]
        window = int(match.group(1)) * 10**9
        counted = sum(1 for r in self.records if at - window < r[0] <= at)
        if self.tamper_count is not None:
            return _body(self.tamper_count(counted))
        return _body(_vector(counted, at))


def _vector(counted: int, at: int = END - 1) -> dict[str, object]:
    """Loki's answer to the count query evaluated at `at` nanoseconds: its
    sample carries that time in whole milliseconds, written as seconds."""
    result: list[object] = (
        []
        if counted == 0
        else [{"metric": {}, "value": [(at // 10**6) / 1000, str(counted)]}]
    )
    return {"status": "success", "data": {"resultType": "vector", "result": result}}


def _run(argv: list[str], *, opener: object = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = turn_wait.main(
            argv,
            **({"open_url": opener} if opener else {}),  # type: ignore[arg-type]
        )
    return code, out.getvalue(), err.getvalue()


def _loki(opener: object, *argv: str, since: date = DAY, until: date = DAY):
    return _run(
        [
            "--loki",
            LOKI,
            "--since",
            since.isoformat(),
            "--until",
            until.isoformat(),
            *argv,
        ],
        opener=opener,
    )


def _shared(records: int, at: int = FIRST) -> list[tuple[int, dict[str, str]]]:
    return [_record(at, duration_ms=str(50 + n)) for n in range(records)]


# Ruling 1: completeness is proved by an independent count.


def test_the_count_asks_for_the_same_records_over_the_same_window() -> None:
    loki = FakeLoki([_record(FIRST)])

    code, _, _ = _loki(loki)

    assert code == 0
    (asked,) = loki.counts
    (paged,) = loki.ranges
    selector = paged["query"]
    assert selector == (
        '{service_name="therapy", deployment_environment="dogfood"}'
        ' | event_name="voice.turn"'
    )
    assert asked["query"] == f"sum(count_over_time({selector} [86400s]))"
    assert int(asked["time"]) == int(paged["end"]) - 1 == END - 1
    assert int(paged["start"]) == START


def test_a_complete_read_reports_what_loki_counted() -> None:
    code, out, err = _loki(FakeLoki(_shared(3)), "--json")

    report = json.loads(out)
    assert (code, err) == (0, "")
    assert report["counted"] == 3
    assert report["in_range"]["messages"] == 3


@pytest.mark.parametrize(
    "tamper",
    [
        "drop one record from a page",
        "repeat one record",
        "return a page twice",
        "lose a row at the replayed boundary",
        "return the first page out of order",
        "drop the replayed bucket",
        "return an empty page",
        "saturate one timestamp past a page",
    ],
)
def test_every_paging_fault_fails_the_count_check(
    tamper: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(turn_wait, "LOKI_PAGE", 4)
    records = [
        _record(FIRST, duration_ms="50"),
        _record(FIRST + 1, duration_ms="51"),
        *_shared(3, FIRST + 5),
        _record(FIRST + 9, duration_ms="60"),
    ]
    if tamper == "saturate one timestamp past a page":
        records = _shared(5, FIRST)

    def pages(call: int, page: Page) -> Page:
        if tamper == "drop one record from a page" and call == 1:
            return page[:-2] + page[-1:]
        if tamper == "repeat one record" and call == 2:
            return [*page, page[-1]]
        if tamper == "return a page twice" and call == 2:
            return page + page
        if tamper == "lose a row at the replayed boundary" and call == 2:
            return page[1:]
        if tamper == "return the first page out of order" and call == 1:
            # The store picked its first rows in storage order, not by time.
            return [records[0], *records[2:5]]
        if tamper == "drop the replayed bucket" and call == 2:
            return [r for r in page if r[0] != FIRST + 5]
        if tamper == "return an empty page":
            return []
        return page

    code, out, err = _loki(FakeLoki(records, pages=pages))

    assert (code, out) == (2, "")
    assert err.startswith("turn_wait: cannot read Loki: ")
    assert err.count("\n") == 1


def test_the_mismatch_names_the_window_and_both_numbers_only() -> None:
    loki = FakeLoki(_shared(3), pages=lambda call, page: page[:1])

    code, out, err = _loki(loki)

    assert (code, out) == (2, "")
    assert err == (
        "turn_wait: cannot read Loki: for 2026-11-02 it counts 3 records "
        "and returned 1; the read is incomplete.\n"
    )


def test_more_records_returned_than_counted_is_a_failure_too() -> None:
    code, out, _ = _loki(FakeLoki(_shared(2), count=lambda counted: _vector(1)))

    assert (code, out) == (2, "")


def test_a_false_empty_fails_the_count_check() -> None:
    code, out, err = _loki(FakeLoki(_shared(3), pages=lambda call, page: []))

    assert (code, out) == (2, "")
    assert "counts 3 records and returned 0" in err
    assert "No messages" not in out + err


def test_no_messages_is_said_only_when_the_count_is_zero_and_nothing_was_read() -> None:
    code, out, _ = _loki(FakeLoki([]))

    assert code == 0
    assert (
        "No messages in dogfood from 2026-11-02 to 2026-11-02 (UTC): "
        "Loki counts none and returned none." in out
    )
    code, out, _ = _loki(FakeLoki([]), "--json")
    report = json.loads(out)
    assert report["counted"] == 0
    assert report["in_range"]["messages"] == 0


_BAD_COUNTS: list[object] = [
    {"status": "error", "error": "x"},
    {"status": "success", "data": {"resultType": "matrix", "result": []}},
    {"status": "success", "data": {"resultType": "vector", "result": {}}},
    _vector(1) | {"data": {"resultType": "vector", "result": [{}, {}]}},
    {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [{"metric": {"a": "b"}, "value": [1, "3"]}],
        },
    },
    {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [{"metric": {}, "value": [1, "3.5"]}],
        },
    },
    {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [{"metric": {}, "value": [1, 3]}],
        },
    },
    {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [{"metric": {}, "value": [1, "9" * 40]}],
        },
    },
    {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [{"metric": {}, "value": [1, "0"]}],
        },
    },
]


@pytest.mark.parametrize("answer", _BAD_COUNTS)
@pytest.mark.parametrize("records", [[], _shared(3)], ids=["empty-page", "with-rows"])
def test_a_count_of_the_wrong_shape_is_unreadable(
    answer: object, records: Page
) -> None:
    code, out, err = _loki(FakeLoki(records, count=lambda counted: answer))

    assert (code, out) == (2, "")
    assert err.startswith("turn_wait: cannot read Loki: ")


def test_each_day_is_counted_on_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    next_day = END + 3600 * 10**9
    loki = FakeLoki([_record(FIRST), _record(next_day)])

    code, out, _ = _loki(loki, "--json", until=date(2026, 11, 3))

    assert code == 0
    assert len(loki.counts) == 2
    assert json.loads(out)["in_range"]["messages"] == 2


def test_inverted_dates_are_an_error_before_any_request() -> None:
    loki = FakeLoki([_record(FIRST)])

    code, out, err = _loki(loki, since=date(2026, 11, 3), until=DAY)

    assert (code, out) == (2, "")
    assert err == "turn_wait: --since is after --until.\n"
    assert loki.ranges == loki.counts == []


def test_the_last_window_ends_at_the_frozen_moment_of_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen = datetime(2026, 11, 2, 12, 0, 30, tzinfo=UTC)
    monkeypatch.setattr(turn_wait, "_now", lambda: frozen)
    loki = FakeLoki([_record(FIRST)])

    code, out, _ = _loki(loki, "--json")

    as_of = int(frozen.timestamp()) - turn_wait.SETTLE_SECONDS
    assert code == 0
    assert int(loki.ranges[0]["end"]) == as_of * 10**9
    assert int(loki.counts[0]["time"]) == as_of * 10**9 - 1
    assert loki.counts[0]["query"].endswith(f"[{as_of - START // 10**9}s]))")
    assert (
        json.loads(out)["range"]["as_of"]
        == datetime.fromtimestamp(as_of, UTC).isoformat()
    )


def test_a_range_that_starts_after_the_run_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        turn_wait, "_now", lambda: datetime(2026, 11, 1, 12, tzinfo=UTC)
    )
    loki = FakeLoki([])

    code, out, err = _loki(loki)

    assert (code, out) == (2, "")
    assert err == "turn_wait: --since is after the moment of the run.\n"
    assert loki.ranges == []


def test_more_entries_than_the_page_limit_is_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(turn_wait, "LOKI_PAGE", 2)
    loki = FakeLoki(
        _shared(3, FIRST) + [_record(FIRST + 1)],
        pages=lambda call, page: [*page, _record(FIRST + 2)] if call == 1 else page,
    )

    code, out, _ = _loki(loki)

    assert (code, out) == (2, "")


def test_the_loki_query_option_is_gone() -> None:
    code, out, _ = _loki(FakeLoki([]), "--loki-query", "{}")

    assert (code, out) == (2, "")


# Ruling 2: Loki is the one certified source; log input says it is not.


_REQUIRES_MAKE = pytest.mark.skipif(
    shutil.which("make") is None,
    reason="make CLI not installed in this environment",
)


@_REQUIRES_MAKE
def test_make_turn_wait_reads_loki_by_default() -> None:
    repo = Path(__file__).resolve().parents[3]
    recipe = subprocess.run(
        ["make", "-n", "-s", "-C", str(repo), "obs-turn-wait"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout

    assert f"turn_wait.py --loki {LOKI}" in recipe
    assert "logs" not in recipe.replace("turn_wait.py", "")


# Ruling 3: a strict schema; every rejection is counted and fails the run.

REJECTED = "turn_wait: {count} candidate records were rejected ({reasons}); no report."


def _rejected_message(**reasons: int) -> str:
    listed = ", ".join(f"{reason}={count}" for reason, count in sorted(reasons.items()))
    return REJECTED.format(count=sum(reasons.values()), reasons=listed)


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"component": None}, "missing_field"),
        ({"operation": None}, "missing_field"),
        ({"outcome": None}, "missing_field"),
        ({"phase_ms": None}, "missing_field"),
        ({"event_name": "voice.negotiate"}, "wrong_event"),
        ({LINE: "voice.negotiate"}, "wrong_event"),
        ({"component": "audio"}, "wrong_event"),
        ({"operation": "negotiate"}, "wrong_event"),
        ({"outcome": "error"}, "wrong_event"),
        ({"duration_ms": "1e3"}, "bad_number"),
        ({"duration_ms": "50.1234"}, "bad_number"),
        ({"duration_ms": "-5"}, "bad_number"),
        ({"duration_ms": "NaN"}, "bad_number"),
        ({"duration_ms": "inf"}, "bad_number"),
        ({"duration_ms": "\uff15\uff10"}, "bad_number"),
        ({"duration_ms": " 50"}, "bad_number"),
        ({"duration_ms": "1_000"}, "bad_number"),
        ({"duration_ms": ""}, "bad_number"),
        ({"duration_ms": "9" * 5000}, "bad_number"),
        ({"duration_ms": "90000000"}, "bad_number"),
        ({"duration_ms": "0"}, "total_below_minimum"),
        ({"duration_ms": "0.001"}, "total_below_minimum"),
        ({"duration_ms": "0.999"}, "total_below_minimum"),
        ({"duration_ms": "10"}, "stages_exceed_total"),
        ({"phase_ms": PHASES.removesuffix(",output=8")}, "bad_phase"),
        ({"phase_ms": PHASES + ",output=8"}, "bad_phase"),
        ({"phase_ms": PHASES.replace("llm=5", "llm=1.5")}, "bad_phase"),
        ({"phase_ms": PHASES.replace("llm=5", "llm=-0")}, "bad_phase"),
        ({"phase_ms": PHASES.replace("llm=5", "llm=+5")}, "bad_phase"),
        ({"phase_ms": PHASES.replace("llm=5", "llm=\uff15")}, "bad_phase"),
        ({"phase_ms": PHASES.replace("llm=5", "llm=" + "9" * 5000)}, "bad_phase"),
        ({"phase_ms": PHASES.replace("llm=5", "brain=5")}, "unknown_stage"),
    ],
)
def test_a_loki_record_outside_the_schema_is_rejected_and_fails_the_run(
    override: dict[str, str | None], reason: str
) -> None:
    labels = _labels()
    for key, value in override.items():
        if value is None:
            del labels[key]
        else:
            labels[key] = value
    records = [(FIRST, labels), _record(FIRST + 1)]

    code, out, err = _loki(FakeLoki(records))

    assert code == 4
    assert out == ""
    assert err.strip() == _rejected_message(**{reason: 1})


def test_loki_record_without_a_field_says_which_reason_not_silently_skipped() -> None:
    labels = _labels()
    del labels["component"]

    code, _, err = _loki(FakeLoki([(FIRST, labels)]), "--json")

    assert code == 4
    assert "missing_field=1" in err


@pytest.mark.parametrize("at", [1, 10**18 * 9])
def test_read_loki_rejects_a_timestamp_outside_a_sane_window(at: int) -> None:
    document = {
        "status": "success",
        "data": {"resultType": "streams", "result": _streams([_record(at)])},
    }

    reading = turn_wait.read_loki([document])

    assert reading.turns == []
    assert reading.rejected == {"bad_timestamp": 1}


def test_a_loki_timestamp_of_thousands_of_digits_fails_with_a_fixed_message() -> None:
    def opener(url: str, timeout: float) -> IO[bytes]:
        if "query_range" in url:
            stream = {"stream": _labels(), "values": [["9" * 5000, "voice.turn"]]}
            return _body(
                {
                    "status": "success",
                    "data": {"resultType": "streams", "result": [stream]},
                }
            )
        return _body(_vector(1))

    code, out, err = _loki(opener)

    assert (code, out) == (2, "")
    assert err.startswith("turn_wait: cannot read Loki: ")
    assert "Traceback" not in err


def test_a_loki_answer_with_a_repeated_key_is_not_read() -> None:
    labels = json.dumps(_labels())[1:-1]
    body = (
        '{"status": "success", "data": {"resultType": "streams", "result": [{'
        '"stream": {' + labels + ', "deployment_environment": "test"}, '
        f'"values": [["{FIRST}", "voice.turn"]]'
        "}]}}"
    ).encode()

    def opener(url: str, timeout: float) -> IO[bytes]:
        return io.BytesIO(body) if "query_range" in url else _body(_vector(1))

    code, out, err = _loki(opener)

    assert (code, out) == (2, "")
    assert err.strip() == "turn_wait: cannot read Loki: its answer repeats a key."


# Ruling 4: nothing from the input is ever printed; arguments have fixed forms.

USAGE = "turn_wait: the arguments are not valid; see --help.\n"


def _valid(**override: str) -> list[str]:
    options = {
        "--loki": LOKI,
        "--since": DAY.isoformat(),
        "--until": DAY.isoformat(),
        "--environment": "dogfood",
        "--by": "day",
        "--slowest": "5",
        **override,
    }
    return [part for option, value in options.items() for part in (option, value)]


def test_the_fixed_forms_of_every_argument_are_accepted() -> None:
    for argv in (
        _valid(),
        _valid(**{"--environment": "test", "--by": "week"}),
        _valid(**{"--slowest": "0"}),
        _valid(**{"--loki": "http://localhost:3000/api/datasources/proxy/uid/loki"}),
        _valid(**{"--loki": "http://[::1]:3000"}),
        _valid(**{"--loki": "http://127.0.0.1:3100/"}),
    ):
        environment = argv[argv.index("--environment") + 1]
        loki = FakeLoki([_record(FIRST, deployment_environment=environment)])
        code, _, err = _run(argv, opener=loki)
        assert (code, err) == (0, ""), argv


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--environment", "staging"),
        ("--environment", "Dogfood"),
        ("--environment", CANARY),
        ("--by", "month"),
        ("--by", CANARY),
        ("--since", "20261102"),
        ("--since", "2026-11-02T00:00"),
        ("--since", "2026-W45-1"),
        ("--since", "\u0662\u0660\u0662\u0666-11-02"),
        ("--since", CANARY),
        ("--until", "2026-13-01"),
        ("--until", CANARY),
        ("--slowest", "-1"),
        ("--slowest", "+5"),
        ("--slowest", "12345"),
        ("--slowest", "\u0665"),
        ("--slowest", "9" * 5000),
        ("--slowest", CANARY),
        ("--loki", "https://127.0.0.1:3000"),
        ("--loki", "file:///etc/passwd"),
        ("--loki", "http://example.com:3000"),
        ("--loki", "http://127.0.0.2:3000"),
        ("--loki", "http://user:secret@127.0.0.1:3000"),
        ("--loki", "http://127.0.0.1:3000/?query=x"),
        ("--loki", "http://127.0.0.1:3000/#x"),
        ("--loki", "http://127.0.0.1:99999"),
        ("--loki", "http://127.0.0.1:3000/a b"),
        ("--loki", f"http://{CANARY}:3000"),
    ],
)
def test_an_argument_outside_its_fixed_form_is_refused_without_echo(
    option: str, value: str
) -> None:
    loki = FakeLoki([_record(FIRST)])

    code, out, err = _run(_valid(**{option: value}), opener=loki)

    assert (code, out, err) == (2, "", USAGE)
    assert loki.ranges == loki.counts == []


@pytest.mark.parametrize(
    "argv",
    [
        [f"--{CANARY}"],
        [f"--{CANARY}={CANARY}"],
        ["--json", CANARY],
        [CANARY],
        ["--since"],
    ],
)
def test_unknown_options_and_stray_values_are_refused_without_echo(
    argv: list[str],
) -> None:
    code, out, err = _run(_valid() + argv, opener=FakeLoki([]))

    assert (code, out, err) == (2, "", USAGE)


class _Response(io.BytesIO):
    """An answer with headers, as urllib returns one."""

    def __init__(self, body: bytes, headers: dict[str, str]) -> None:
        super().__init__(body)
        self.headers = headers
        self.status = 200


def _http_error(url: str, timeout: float) -> IO[bytes]:
    import email.message
    import urllib.error

    headers = email.message.Message()
    headers["X-Planted"] = CANARY
    raise urllib.error.HTTPError(url, 502, CANARY, headers, io.BytesIO(CANARY.encode()))


def _with_headers(url: str, timeout: float) -> IO[bytes]:
    answer = FakeLoki([_record(FIRST)])(url, timeout)
    body = answer.read()
    return _Response(body, {"Content-Length": str(len(body)), "X-Planted": CANARY})


def _answering(answer: IO[bytes]) -> Callable[[str, float], IO[bytes]]:
    body = answer.read()
    return lambda url, timeout: io.BytesIO(body)


def _rejecting(field: str) -> FakeLoki:
    return FakeLoki([_record(FIRST, **{field: CANARY}), _record(FIRST + 1)])


def test_a_canary_anywhere_in_the_input_reaches_no_output_on_any_exit_path() -> None:
    runs: list[tuple[list[str], object]] = []
    for option in ("--environment", "--by", "--since", "--until", "--slowest"):
        runs.append((_valid(**{option: CANARY}), FakeLoki([])))
    runs.append((_valid(**{"--loki": f"http://127.0.0.1:3000/{CANARY}"}), _http_error))
    runs.append((_valid(**{"--loki": f"http://{CANARY}"}), FakeLoki([])))
    for field in _labels():
        runs.append((_valid(), _rejecting(field)))
        runs.append((_valid(), FakeLoki([_record(FIRST, **{f"x_{field}": CANARY})])))
    runs.append((_valid(), FakeLoki([_record(FIRST, **{CANARY: "1"})])))
    runs.append((_valid(), FakeLoki([_record(FIRST, **{LINE: CANARY})])))
    runs.append((_valid(), _with_headers))
    runs.append((_valid(), _answering(_body({"status": CANARY}))))
    runs.append((_valid(), _answering(io.BytesIO(CANARY.encode()))))

    exits: set[int] = set()
    for argv in runs:
        for extra in ([], ["--json"], ["--messages"], ["--messages", "--json"]):
            code, out, err = _run(argv[0] + extra, opener=argv[1])
            exits.add(code)
            assert CANARY not in out + err, (argv[0], extra)
    assert exits == {0, 2, 4}


@_REQUIRES_MAKE
def test_make_turn_wait_does_not_pass_a_producers_stderr_through(
    tmp_path: Path,
) -> None:
    repo = Path(__file__).resolve().parents[3]
    for target, script in (
        ("obs-disk-guard", f"echo {CANARY} >&2\nexit 17\n"),
        ("obs-disk-guard", f"echo {CANARY} >&2\nprintf '1\\t/data/loki\\n'\n"),
    ):
        fake = tmp_path / "compose"
        fake.write_text("#!/bin/sh\n" + script)
        fake.chmod(0o755)
        done = subprocess.run(
            ["make", "-s", "-C", str(repo), target, f"COMPOSE={fake}"],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert CANARY not in done.stdout + done.stderr, (target, script)


# Ruling 5: the transport refuses what it cannot vouch for.

UNEXPECTED = "turn_wait: an unexpected error stopped the run; no report.\n"


class _Wire:
    """Supply raw HTTP responses to urllib without a listening socket."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        answer: Callable[[str], tuple[int, dict[str, str], bytes]],
    ) -> None:
        self.paths: list[str] = []
        self.requests: list[bytes] = []
        wire = self

        class Connection:
            def __init__(self) -> None:
                self.response = b""

            def sendall(self, request: bytes) -> None:
                path = request.split(b" ", 2)[1].decode()
                wire.paths.append(path)
                wire.requests.append(request)
                status, headers, body = answer(path)
                head = "".join(
                    f"{name}: {value}\r\n" for name, value in headers.items()
                )
                self.response = f"HTTP/1.1 {status} test\r\n{head}\r\n".encode() + body

            def makefile(self, mode: str) -> IO[bytes]:
                return io.BytesIO(self.response)

            def close(self) -> None:
                pass

        def connect(connection: http.client.HTTPConnection) -> None:
            monkeypatch.setattr(connection, "sock", Connection())

        monkeypatch.setattr(http.client.HTTPConnection, "connect", connect)


def _served(argv_url: str, *extra: str) -> tuple[int, str, str]:
    argv = [*_valid(**{"--loki": argv_url}), *extra]
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = turn_wait.main(argv)
    return code, out.getvalue(), err.getvalue()


def _honest(path: str) -> tuple[int, dict[str, str], bytes]:
    body = FakeLoki([_record(FIRST)])(f"http://127.0.0.1{path}", 5).read()
    return 200, {"Content-Length": str(len(body))}, body


def test_a_wire_shaped_loki_response_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = _Wire(monkeypatch, _honest)

    code, out, err = _served(LOKI, "--json")

    assert (code, err) == (0, "")
    assert len(wire.requests) == 2
    assert b"X-Loki-Response-Encoding-Flags: categorize-labels\r\n" in wire.requests[0]
    report = json.loads(out)
    assert (report["counted"], report["in_range"]["messages"]) == (1, 1)


def test_a_redirect_is_not_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    def answer(path: str) -> tuple[int, dict[str, str], bytes]:
        if path.startswith("/elsewhere"):
            return _honest(path.removeprefix("/elsewhere"))
        return 302, {"Location": f"/elsewhere{path}", "Content-Length": "0"}, b""

    _Wire(monkeypatch, answer)

    code, out, err = _served(LOKI)

    assert (code, out) == (2, "")
    assert err == "turn_wait: cannot read Loki: it answered a redirect, not followed.\n"


def test_a_redirect_target_is_never_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    def answer(path: str) -> tuple[int, dict[str, str], bytes]:
        if path.startswith("/elsewhere"):
            return _honest(path.removeprefix("/elsewhere"))
        return 307, {"Location": f"/elsewhere{path}", "Content-Length": "0"}, b""

    wire = _Wire(monkeypatch, answer)

    code, _, _ = _served(LOKI)

    assert code == 2
    assert len(wire.paths) == 1
    assert "/elsewhere" not in wire.paths[0]


def test_a_body_shorter_than_its_content_length_is_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def answer(path: str) -> tuple[int, dict[str, str], bytes]:
        _, _, body = _honest(path)
        return 200, {"Content-Length": str(len(body) + 40)}, body

    _Wire(monkeypatch, answer)

    code, out, err = _served(LOKI)

    assert (code, out) == (2, "")
    assert err == "turn_wait: cannot read Loki: the transfer ended early.\n"


def test_a_partial_http_response_is_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    def answer(path: str) -> tuple[int, dict[str, str], bytes]:
        _, headers, body = _honest(path)
        return 206, headers, body

    _Wire(monkeypatch, answer)

    code, out, err = _served(LOKI)

    assert (code, out) == (2, "")
    assert err == "turn_wait: cannot read Loki: its answer is not HTTP 200.\n"


@pytest.mark.parametrize("length", ["abc", "-1", "1e3", "9" * 40, "12, 12", "", " 12"])
def test_a_content_length_outside_its_fixed_form_is_unreadable(length: str) -> None:
    def opener(url: str, timeout: float) -> IO[bytes]:
        body = FakeLoki([_record(FIRST)])(url, timeout).read()
        return _Response(body, {"Content-Length": length})

    code, out, err = _loki(opener)

    assert (code, out) == (2, "")
    assert err == "turn_wait: cannot read Loki: its length header is not valid.\n"


@pytest.mark.parametrize(
    ("difference", "message"),
    [
        (1, "the transfer ended early."),
        (-1, "its answer is longer than its length header."),
    ],
)
def test_a_body_that_differs_from_its_content_length_is_unreadable(
    difference: int, message: str
) -> None:
    def opener(url: str, timeout: float) -> IO[bytes]:
        body = FakeLoki([_record(FIRST)])(url, timeout).read()
        return _Response(body, {"Content-Length": str(len(body) + difference)})

    code, out, err = _loki(opener)

    assert (code, out) == (2, "")
    assert err == f"turn_wait: cannot read Loki: {message}\n"


class _Unread(_Response):
    asked: list[int | None]

    def read(self, size: int | None = -1) -> bytes:
        self.asked = [*getattr(self, "asked", []), size]
        return super().read(size)


def test_a_content_length_over_the_ceiling_is_refused_before_reading() -> None:
    answers: list[_Unread] = []

    def opener(url: str, timeout: float) -> IO[bytes]:
        answer = _Unread(b"{}", {"Content-Length": str(10**9)})
        answers.append(answer)
        return answer

    code, out, err = _loki(opener)

    assert (code, out) == (2, "")
    assert err == (
        f"turn_wait: cannot read Loki: its answer is over "
        f"{turn_wait.MAX_RESPONSE_BYTES} bytes.\n"
    )
    assert getattr(answers[0], "asked", []) == []


@pytest.mark.parametrize("encoding", ["gzip", "br", CANARY])
def test_an_encoded_answer_is_unreadable(encoding: str) -> None:
    def opener(url: str, timeout: float) -> IO[bytes]:
        body = FakeLoki([_record(FIRST)])(url, timeout).read()
        return _Response(body, {"Content-Encoding": encoding})

    code, out, err = _loki(opener)

    assert (code, out) == (2, "")
    assert err == "turn_wait: cannot read Loki: its answer is encoded.\n"


@pytest.mark.parametrize("where", ["open_url", "read_loki", "render_text"])
def test_an_unexpected_error_is_one_fixed_message_and_no_traceback(
    monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    def explode(*args: object, **kwargs: object) -> object:
        raise RuntimeError(CANARY)

    opener: object = FakeLoki([_record(FIRST)])
    if where == "open_url":
        opener = explode
    else:
        monkeypatch.setattr(turn_wait, where, explode)

    code, out, err = _loki(opener)

    assert (code, out, err) == (2, "", UNEXPECTED)


class _Writes(io.StringIO):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.writes = 0
        self.fail = fail

    def write(self, text: str) -> int:
        self.writes += 1
        if self.fail:
            raise BrokenPipeError(CANARY)
        return super().write(text)


@pytest.mark.parametrize("argv", [[], ["--json"], ["--messages"]])
def test_the_report_is_written_in_one_piece(argv: list[str]) -> None:
    out, err = _Writes(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = turn_wait.main(_valid() + argv, open_url=FakeLoki([_record(FIRST)]))

    assert (code, err.getvalue()) == (0, "")
    assert out.writes == 1


def test_a_report_that_cannot_be_written_is_a_fixed_error() -> None:
    out, err = _Writes(fail=True), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = turn_wait.main(_valid(), open_url=FakeLoki([_record(FIRST)]))

    assert code == 2
    assert err.getvalue() == "turn_wait: the report could not be written.\n"


# Ruling 6: every counter says what it covers.


def _json(code_out_err: tuple[int, str, str]) -> dict[str, object]:
    code, out, err = code_out_err
    assert (code, err) == (0, "")
    return cast("dict[str, object]", json.loads(out))


def test_loki_counters_cover_the_requested_range() -> None:
    report = _json(_loki(FakeLoki([_record(FIRST)]), "--json"))
    code, out, _ = _loki(FakeLoki([_record(FIRST)]))

    assert (report["counted"], report["in_range"]) == (1, {"messages": 1})
    assert code == 0
    assert (
        "In range: 1 message in dogfood from 2026-11-02 to 2026-11-02 (UTC); "
        "Loki counted 1." in out
    )


def test_a_period_names_its_window_and_the_days_actually_observed() -> None:
    nov_4 = START + (2 * 86_400 + 9 * 3600) * 10**9
    loki = FakeLoki([_record(nov_4), _record(nov_4 + 86_400 * 10**9)])
    report = _json(_loki(loki, "--by", "week", "--json", until=date(2026, 11, 8)))
    period = cast("list[dict[str, object]]", report["periods"])[0]

    assert period["window"] == {"from": "2026-11-02", "to": "2026-11-08"}
    assert period["observed"] == {
        "days": 2,
        "first": "2026-11-04",
        "last": "2026-11-05",
    }
    assert "from" not in period


def test_a_period_line_says_window_and_observed_days() -> None:
    nov_4 = START + (2 * 86_400 + 9 * 3600) * 10**9
    code, out, _ = _loki(
        FakeLoki([_record(nov_4)]), "--by", "week", until=date(2026, 11, 8)
    )

    assert code == 0
    assert (
        "2026-W45 in dogfood, window 2026-11-02 to 2026-11-08 (UTC), "
        "observed on 1 day (2026-11-04 to 2026-11-04)"
    ) in out


# Ruling 7: the contract heads the help, ten lines, one per line.


def test_help_opens_with_the_ten_line_contract(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        turn_wait.main(["--help"])
    shown = capsys.readouterr().out
    clauses = [line for line in shown.splitlines() if re.match(r"^ ?\d{1,2}\. ", line)]

    assert [int(line.split(".")[0]) for line in clauses] == list(range(1, 11))
    assert "Contract" in shown.split(clauses[0])[0]
    for phrase in (
        "the owner's own Loki on this host, through Grafana's datasource proxy",
        "One environment per run: dogfood or test",
        "Complete or it fails",
        "count_over_time",
        "Nothing from the input is printed",
        "Days and ISO weeks are UTC",
        "record the store returns twice",
        "exits 4",
        "no report is printed from a partial reading",
        "Equal counts cannot detect substitutions",
    ):
        assert any(phrase in line for line in clauses), phrase
    for removed in ("unverified", "--allow-rejected", "--tz", "log file", "stdin"):
        assert removed not in shown, removed


# Review R38c: a smaller tool. UTC only, Loki only, no report from a partial
# reading, no de-duplication, and a count whose sample is checked too.


def _sample_time(time_ns: int) -> float:
    """Loki's evaluation time for an instant query at `time_ns`: whole
    milliseconds, written as seconds."""
    return (time_ns // 10**6) / 1000


@pytest.mark.parametrize(
    "extra",
    [["--tz", "UTC"], ["--tz", "Europe/Berlin"], ["--allow-rejected"]],
)
def test_the_removed_options_are_refused(extra: list[str]) -> None:
    loki = FakeLoki([_record(FIRST)])

    code, out, err = _loki(loki, *extra)

    assert (code, out, err) == (2, "", USAGE)
    assert loki.ranges == loki.counts == []


@pytest.mark.parametrize(
    "argv",
    [
        ["-"],
        ["-", "--json"],
        ["server.log", "--since", "2026-11-02"],
        ["server.log", "--loki", LOKI, "--since", "2026-11-02"],
        ["--since", "2026-11-02"],
        ["--loki", LOKI],
    ],
)
def test_loki_and_a_first_day_are_the_only_input(argv: list[str]) -> None:
    code, out, err = _run(argv, opener=FakeLoki([]))

    assert (code, out, err) == (2, "", USAGE)


def test_the_report_says_its_days_and_weeks_are_utc() -> None:
    code, out, _ = _loki(FakeLoki([_record(FIRST)]))
    _, document, _ = _loki(FakeLoki([_record(FIRST)]), "--json")

    assert code == 0
    assert "Days and ISO weeks are UTC." in out.split("\n\n")[1]
    assert "UTC day and ISO week" in turn_wait.DEFINITIONS["period"]
    assert "local" not in turn_wait.DEFINITIONS["period"]
    assert json.loads(document)["range"]["tz"] == "UTC"


def test_the_json_carries_no_counter_of_a_removed_feature() -> None:
    _, document, _ = _loki(FakeLoki([_record(FIRST)]), "--json")
    report = json.loads(document)

    for key in ("verified", "excluded", "whole_input", "source"):
        assert key not in report
    assert report["counted"] == 1


@_REQUIRES_MAKE
def test_the_log_target_is_gone_from_make() -> None:
    repo = Path(__file__).resolve().parents[3]
    done = subprocess.run(
        ["make", "-n", "-s", "-C", str(repo), "obs-turn-wait-log"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert done.returncode != 0


def test_a_rejected_record_stops_the_report_and_nothing_else_is_printed() -> None:
    labels = _labels()
    del labels["component"]

    code, out, err = _loki(FakeLoki([(FIRST, labels), _record(FIRST + 1)]), "--json")

    assert (code, out) == (4, "")
    assert err == _rejected_message(missing_field=1) + "\n"


def test_a_record_returned_twice_is_an_error_not_collapsed() -> None:
    code, out, err = _loki(FakeLoki([_record(FIRST), _record(FIRST)]), "--json")

    assert (code, out) == (2, "")
    assert err == "turn_wait: cannot read Loki: the store returned a record twice.\n"


def test_a_record_repeated_by_the_store_on_a_page_is_an_error() -> None:
    loki = FakeLoki([_record(FIRST)], pages=lambda call, page: page + page)

    code, out, err = _loki(loki)

    assert (code, out) == (2, "")
    assert "the store returned a record twice." in err


def test_records_of_two_streams_that_would_flatten_alike_are_both_kept() -> None:
    """One stream carries `x` as a label, the other as structured metadata:
    the fields agree, the streams do not, so these are two records."""
    plain = _labels()
    streams = [
        {"stream": {**plain, "x": "1"}, "values": [[str(FIRST), "voice.turn"]]},
        {
            "stream": plain,
            "values": [[str(FIRST), "voice.turn", {"structuredMetadata": {"x": "1"}}]],
        },
    ]

    def opener(url: str, timeout: float) -> IO[bytes]:
        if "query_range" in url:
            return _body(
                {
                    "status": "success",
                    "data": {"resultType": "streams", "result": streams},
                }
            )
        return _body(_vector(2, END - 1))

    code, out, err = _loki(opener, "--json")

    assert (code, err) == (0, "")
    assert json.loads(out)["in_range"]["messages"] == 2


def test_a_full_page_at_one_timestamp_is_kept_and_the_count_decides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(turn_wait, "LOKI_PAGE", 2)
    loki = FakeLoki(_shared(2, FIRST) + [_record(FIRST + 1)])

    code, out, err = _loki(loki, "--json")

    assert (code, err) == (0, "")
    assert json.loads(out)["in_range"]["messages"] == 3
    assert [int(asked["start"]) for asked in loki.ranges] == [START, FIRST + 1]


def test_more_records_at_one_timestamp_than_a_page_holds_fail_the_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(turn_wait, "LOKI_PAGE", 2)

    code, out, err = _loki(FakeLoki(_shared(3, FIRST)))

    assert (code, out) == (2, "")
    assert err == (
        "turn_wait: cannot read Loki: for 2026-11-02 it counts 3 records "
        "and returned 2; the read is incomplete.\n"
    )


def test_no_messages_is_said_only_when_the_store_counted_none() -> None:
    reading = turn_wait.Reading(environment="dogfood", since=DAY, until=DAY, counted=3)

    text = turn_wait.render_text(reading, by="day")

    assert "No messages" not in text
    assert "No messages" in turn_wait.render_text(
        turn_wait.Reading(environment="dogfood", since=DAY, until=DAY, counted=0),
        by="day",
    )


@pytest.mark.parametrize(
    "time",
    [CANARY, "1793577599.999", True, None, [1], 1.0, float("nan"), 10**400],
    ids=repr,
)
def test_a_count_sample_at_the_wrong_time_is_unreadable(time: object) -> None:
    def count(counted: int) -> dict[str, object]:
        return {
            "status": "success",
            "data": {
                "resultType": "vector",
                "result": [{"metric": {}, "value": [time, str(counted)]}],
            },
        }

    code, out, err = _loki(FakeLoki([_record(FIRST)], count=count))

    assert (code, out) == (2, "")
    assert err.startswith("turn_wait: cannot read Loki: ")
    assert CANARY not in err


@pytest.mark.parametrize("seconds", [_sample_time(END - 1), (END - 1) // 10**6 / 1000])
def test_a_count_sample_at_the_evaluation_time_is_read(seconds: float) -> None:
    def count(counted: int) -> dict[str, object]:
        return {
            "status": "success",
            "data": {
                "resultType": "vector",
                "result": [{"metric": {}, "value": [seconds, str(counted)]}],
            },
        }

    code, _, err = _loki(FakeLoki([_record(FIRST)], count=count))

    assert (code, err) == (0, "")


@pytest.mark.parametrize(
    ("duration", "phases", "kept"),
    [
        (
            "6",
            "endpoint=0,stt=0,context=0,persist_user=0,llm=10,reply_gate=0,tts=0,output=0",
            False,
        ),
        (
            "9.499",
            "endpoint=0,stt=0,context=0,persist_user=0,llm=10,reply_gate=0,tts=0,output=0",
            False,
        ),
        (
            "9.5",
            "endpoint=0,stt=0,context=0,persist_user=0,llm=10,reply_gate=0,tts=0,output=0",
            True,
        ),
        ("32", PHASES, True),
        ("31.999", PHASES, False),
    ],
)
def test_rounded_stages_must_fit_their_total(
    duration: str, phases: str, kept: bool
) -> None:
    record = _record(FIRST, duration_ms=duration, phase_ms=phases)

    code, _, err = _loki(FakeLoki([record]))

    assert code == (0 if kept else 4)
    if not kept:
        assert err == _rejected_message(stages_exceed_total=1) + "\n"


def test_the_rounding_definition_states_both_precisions() -> None:
    rounding = turn_wait.DEFINITIONS["rounding"]

    assert "whole millisecond" in rounding
    assert "0.001 ms" in rounding


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("repeat", "the store returned a record twice."),
        ("replace", "a replayed page changed records at its starting timestamp."),
    ],
)
def test_a_full_page_boundary_must_have_distinct_and_stable_records(
    fault: str, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(turn_wait, "LOKI_PAGE", 4)
    records = [_record(FIRST), _record(FIRST + 1), *_shared(2, FIRST + 2)]

    def pages(call: int, page: Page) -> Page:
        if fault == "repeat" and call == 1:
            return [*page[:-1], page[-2]]
        if fault == "replace" and call == 2:
            return [page[0], _record(FIRST + 2, duration_ms="75")]
        return page

    code, out, err = _loki(FakeLoki(records, pages=pages))

    assert (code, out) == (2, "")
    assert err == f"turn_wait: cannot read Loki: {message}\n"


@pytest.mark.parametrize("service", [None, "some-other-service"])
def test_log_records_must_belong_to_the_therapy_service(service: str | None) -> None:
    labels = _labels()
    if service is None:
        del labels["service_name"]
    else:
        labels["service_name"] = service

    code, out, err = _loki(FakeLoki([(FIRST, labels)]))

    assert (code, out) == (4, "")
    assert err == _rejected_message(wrong_service=1) + "\n"


def test_a_count_timestamp_between_milliseconds_is_unreadable() -> None:
    answer = _vector(1)
    data = cast("dict[str, object]", answer["data"])
    (sample,) = cast("list[dict[str, object]]", data["result"])
    sample["value"] = [_sample_time(END - 1) + 0.00025, "1"]

    code, out, err = _loki(FakeLoki([_record(FIRST)], count=lambda counted: answer))

    assert (code, out) == (2, "")
    assert "its count is not for the moment it was asked for" in err


@pytest.mark.parametrize("endpoint", ["query", "query_range"])
def test_a_success_envelope_with_warnings_cannot_certify_the_report(
    endpoint: str,
) -> None:
    loki = FakeLoki([])

    def opener(url: str, timeout: float) -> IO[bytes]:
        answer = cast("dict[str, object]", json.load(loki(url, timeout)))
        if urlsplit(url).path.endswith(f"/{endpoint}"):
            answer["warnings"] = [CANARY]
        return _body(answer)

    code, out, err = _loki(opener)

    assert (code, out) == (2, "")
    assert err == "turn_wait: cannot read Loki: its answer carries warnings.\n"


def test_a_report_range_ends_on_the_actual_last_utc_day_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        turn_wait, "_now", lambda: datetime(2026, 11, 3, 0, 1, tzinfo=UTC)
    )
    loki = FakeLoki([_record(FIRST)])

    report = _json(_loki(loki, "--json", until=date(2026, 11, 4)))

    assert report["range"] == {
        "since": "2026-11-02",
        "until": "2026-11-02",
        "tz": "UTC",
        "as_of": None,
    }
    (period,) = cast("list[dict[str, object]]", report["periods"])
    assert period["window"] == {"from": "2026-11-02", "to": "2026-11-02"}
    assert len(loki.counts) == 1


def test_output_explains_coverage_and_rounding_in_both_formats() -> None:
    phases = ",".join(
        f"{stage}={int(stage in {'stt', 'tts'})}" for stage in turn_wait.STAGES
    )
    records = [_record(FIRST, duration_ms="1.001", phase_ms=phases)]

    code, text, _ = _loki(FakeLoki(records), "--messages")
    report = _json(_loki(FakeLoki(records), "--json", "--messages"))

    assert code == 0
    assert "wait p50 1.001 ms" in text
    assert "largest recorded" in text
    assert "server's output landmark" in text
    definitions = cast("dict[str, str]", report["definitions"])
    for phrase in (
        "can exceed 100%",
        "matching records visible",
        "can be absent from Loki",
        "separate queries",
        "Equal counts cannot detect substitutions",
        "Stage percentiles are ranked independently",
        "largest recorded",
    ):
        assert phrase in text
        assert any(phrase in value for value in definitions.values())
