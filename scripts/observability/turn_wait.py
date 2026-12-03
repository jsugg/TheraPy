"""Where each message's wait went, stage by stage, from `voice.turn` records.

Contract (the next review is held to it):
 1. Reads voice.turn records only from the owner's own Loki on this host, through Grafana's datasource proxy on loopback (--loki, --since).
 2. One environment per run: dogfood or test (--environment); a record of any other is rejected, never included.
 3. Days and ISO weeks are UTC; there is no other time zone.
 4. Complete or it fails: per queried UTC day, Loki's count_over_time of the same query must equal the distinct records read. A difference exits 2.
 5. A record the store returns twice on a page (same stream, timestamp and line) is an error. Replayed boundary records must agree.
 6. Strict schema: any rejected candidate exits 4 with counts by fixed reason, and no report is printed from a partial reading.
 7. "No messages" is printed only when Loki's count is 0 for every day of the range.
 8. Nothing from the input is printed: only fixed text, validated numbers and dates, and the chosen environment; arguments are refused without echo.
 9. Exit codes: 0 report written; 2 unreadable, incomplete, invalid arguments, unexpected error or write failure; 4 records rejected.
10. The report covers records visible to these queries. Equal counts cannot detect substitutions, absent telemetry or plausible wrong timings.

Every answered voice turn writes one `voice.turn` record: its total wait from
the end of speech to the server's output landmark, with a stage breakdown in
`phase_ms`. The report reads those records a UTC day at a time and compares
the result with a separate Loki count. The transport is loopback only, with
no redirects or proxies and a byte ceiling on every response.

Stdlib only (Python 3.11+), so it runs with the host's python3:

    python3 scripts/observability/turn_wait.py --since 2026-11-01 \
        --loki http://127.0.0.1:3000/api/datasources/proxy/uid/loki
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import math
import os
import re
import sys
import textwrap
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import IO, Literal, NoReturn, cast
from urllib.parse import urlencode, urlsplit

STAGES: tuple[str, ...] = (
    "endpoint",
    "stt",
    "context",
    "persist_user",
    "llm",
    "reply_gate",
    "tts",
    "output",
)

UNATTRIBUTED = "unattributed"

# The producer rounds each stage to a whole millisecond and the total to
# 0.001 ms: a stage written s took at least s - 0.5 ms, and a total written t
# was at most t + 0.0005 ms.
STAGE_ROUNDING_MS = 0.5
TOTAL_ROUNDING_MS = 0.0005

MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_WAIT_MS = 24 * 60 * 60 * 1000.0

DEFINITIONS: dict[str, str] = {
    "percentile": (
        "p50 and p95 are the nearest rank: the wait at position ceil(q × n) of "
        "the n recorded waits sorted. With fewer than 20 records, p95 is the maximum. "
        "Stage percentiles are ranked independently and can come from different records."
    ),
    "share": (
        "A stage's share is the sum of that stage over the sum of the waits in "
        "the period, so a long wait weighs more than a short one."
    ),
    "period": (
        "The Loki record timestamp sets the UTC day and ISO week. Weeks can be "
        "partial. The observed days are the days with records."
    ),
    "rounding": (
        "Stages are rounded to a whole millisecond and totals to 0.001 ms. "
        "A zero stage can mean it took less than 0.5 ms or did not run. "
        "Rounded shares can exceed 100%, especially for very short waits. "
        "Unattributed time estimates the gap as max(0, total minus rounded stages). "
        "A record is rejected if subtracting up to 0.5 ms from each stage still "
        "leaves a sum above the total plus 0.0005 ms."
    ),
    "coverage": (
        "Figures cover matching records visible to the queries for this environment. "
        "Completed turns can be absent from Loki through export loss, late arrival "
        "or retention. Counts and pages come from separate queries. Equal counts "
        "cannot detect substitutions or plausible but wrong recorded timings. "
        "Record identity uses the stream labels Loki returns, its timestamp and "
        "line. If a proxy merges metadata into stream labels, those labels can "
        "conceal repeats. Distinct records for one logical turn count separately. "
        "The cutoff for a shortened final day is exclusive."
    ),
    "messages": (
        "Per-record timestamps are truncated to seconds in text and milliseconds "
        "in JSON. The largest recorded part uses stage order to break ties."
    ),
}

SCOPE = (
    "Wait per record runs from server-side end of speech to the server's output landmark "
    "for the first reply audio, before transport. It excludes capture, delivery, "
    "playback and turns abandoned before that landmark."
)

LIVE_ENVIRONMENT = "dogfood"
ENVIRONMENTS = ("dogfood", "test")


def loki_query(environment: str) -> str:
    return (
        f'{{service_name="therapy", deployment_environment="{environment}"}}'
        ' | event_name="voice.turn"'
    )


def count_query(environment: str, seconds: int) -> str:
    """How many records `loki_query` matches in the `seconds` up to the
    query's time: Loki counts over `(time - seconds, time]`."""
    return f"sum(count_over_time({loki_query(environment)} [{seconds}s]))"


LOKI_QUERY = loki_query(LIVE_ENVIRONMENT)
LOKI_PAGE = 1000
CONTRACT = __doc__.split("\n\n", 2)[1] if __doc__ else ""
# OTLP batches reach Loki seconds after the turn; the read stops this long
# before the run so a record still in flight is not counted on one side only.
SETTLE_SECONDS = 60
MAX_COUNT_DIGITS = 12

Period = Literal["day", "week"]
OpenUrl = Callable[[str, float], IO[bytes]]
Reason = Literal[
    "not_json",
    "missing_field",
    "bad_timestamp",
    "bad_number",
    "bad_phase",
    "unknown_stage",
    "no_environment",
    "conflicting_fields",
    "wrong_event",
    "wrong_service",
    "duplicate_key",
    "stages_exceed_total",
    "total_below_minimum",
]


class _Rejected(Exception):
    def __init__(self, reason: Reason) -> None:
        super().__init__(reason)
        self.reason: Reason = reason


@dataclass(frozen=True)
class Turn:
    at: datetime
    total_ms: float
    stages: dict[str, float]

    @property
    def unattributed_ms(self) -> float:
        return max(0.0, self.total_ms - sum(self.stages.values()))

    @property
    def dominant_stage(self) -> str:
        name = max(STAGES, key=lambda stage: self.stages[stage])
        return UNATTRIBUTED if self.unattributed_ms > self.stages[name] else name


@dataclass
class Reading:
    turns: list[Turn] = field(default_factory=lambda: list[Turn]())
    rejected: dict[str, int] = field(default_factory=lambda: dict[str, int]())
    environment: str = LIVE_ENVIRONMENT
    since: date | None = None
    until: date | None = None
    as_of: datetime | None = None
    # The sum of Loki's own counts over every day read.
    counted: int = 0


@dataclass(frozen=True)
class Spread:
    p50: float
    p95: float
    max: float


@dataclass(frozen=True)
class Summary:
    label: str
    count: int
    total: Spread
    stages: dict[str, Spread]
    share: dict[str, float]
    unattributed_share: float


# A wait shorter than this is no turn anybody sat through, and dividing by it
# would let one bad record outweigh every real one.
MIN_WAIT_MS = 1.0
# Nothing written before the report existed is read as a turn.
EARLIEST = datetime(2025, 1, 1, tzinfo=UTC)
MAX_NUMBER_CHARS = 32
_DECIMAL = re.compile(r"[0-9]{1,8}(?:\.[0-9]{1,3})?")
_WHOLE = re.compile(r"[0-9]{1,8}")
_NANOS = re.compile(r"[0-9]{1,19}")
_KIND = {"component": "voice", "operation": "turn", "outcome": "success"}


def _sane(at: datetime) -> datetime:
    if not EARLIEST <= at < _now() + timedelta(days=1):
        raise _Rejected("bad_timestamp")
    return at


def _nanoseconds(value: object) -> datetime:
    if not (isinstance(value, str) and _NANOS.fullmatch(value)):
        raise _Rejected("bad_timestamp")
    seconds, nanos = divmod(int(value), 10**9)
    try:
        at = datetime.fromtimestamp(seconds, UTC)
    except (OverflowError, OSError, ValueError):
        raise _Rejected("bad_timestamp") from None
    return _sane(at + timedelta(microseconds=nanos // 1000))


def _total(value: object) -> float:
    """A wait, as Loki stores it: a decimal string, at most 0.001 ms fine."""
    if not (isinstance(value, str) and _DECIMAL.fullmatch(value)):
        raise _Rejected("bad_number")
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= MAX_WAIT_MS:
        raise _Rejected("bad_number")
    if number < MIN_WAIT_MS:
        raise _Rejected("total_below_minimum")
    return number


def _phases(value: object) -> dict[str, float]:
    """Every stage once, each a whole number of milliseconds."""
    if not isinstance(value, str):
        raise _Rejected("bad_phase")
    spent: dict[str, float] = {}
    for pair in value.split(","):
        name, sep, amount = pair.partition("=")
        if not sep:
            raise _Rejected("bad_phase")
        if name not in STAGES:
            raise _Rejected("unknown_stage")
        if name in spent or not _WHOLE.fullmatch(amount):
            raise _Rejected("bad_phase")
        spent[name] = float(amount)
        if spent[name] > MAX_WAIT_MS:
            raise _Rejected("bad_phase")
    if len(spent) != len(STAGES):
        raise _Rejected("bad_phase")
    return {name: spent[name] for name in STAGES}


def _kind(fields: Mapping[str, object]) -> None:
    for key, expected in _KIND.items():
        if key not in fields:
            raise _Rejected("missing_field")
        if fields[key] != expected:
            raise _Rejected("wrong_event")


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    record: dict[str, object] = {}
    for key, value in pairs:
        if key in record:
            raise _Rejected("duplicate_key")
        record[key] = value
    return record


def _bounded(convert: Callable[[str], object]) -> Callable[[str], object]:
    def parse(text: str) -> object:
        if len(text) > MAX_NUMBER_CHARS:
            raise _Rejected("bad_number")
        return convert(text)

    return parse


def _no_constant(text: str) -> NoReturn:
    raise _Rejected("bad_number")


def _parsed(text: str) -> object:
    """`text` as JSON with every key once and every number short and finite;
    a breach raises `_Rejected`."""
    try:
        return json.loads(
            text,
            object_pairs_hook=_pairs,
            parse_float=_bounded(float),
            parse_int=_bounded(int),
            parse_constant=_no_constant,
        )
    except (ValueError, RecursionError):
        raise _Rejected("not_json") from None


def _fits(total: float, stages: Mapping[str, float]) -> bool:
    """Whether stages written rounded could have summed to at most a total
    written rounded."""
    least = sum(max(0.0, spent - STAGE_ROUNDING_MS) for spent in stages.values())
    return least <= total + TOTAL_ROUNDING_MS


class _Collector:
    def __init__(self) -> None:
        self.reading = Reading()
        self._rejected: Counter[str] = Counter()
        self._seen: set[object] = set()

    def identify(self, identity: object) -> None:
        """A record is its stream, its timestamp and its line, as Loki itself
        tells records apart; the store returning one twice is a fault."""
        if identity in self._seen:
            raise Unreadable("the store returned a record twice.")
        self._seen.add(identity)

    def reject(self, rejection: _Rejected) -> None:
        self._rejected[rejection.reason] += 1

    def add(self, at: datetime, duration: object, phases: object) -> None:
        try:
            total = _total(duration)
            stages = _phases(phases)
            if not _fits(total, stages):
                raise _Rejected("stages_exceed_total")
        except _Rejected as rejection:
            self.reject(rejection)
            return
        self.reading.turns.append(Turn(at=at, total_ms=total, stages=stages))

    def done(self) -> Reading:
        self.reading.turns.sort(key=lambda turn: turn.at)
        self.reading.rejected = dict(sorted(self._rejected.items()))
        return self.reading


@dataclass(frozen=True)
class _Entry:
    at: object
    line: object
    labels: dict[str, object]
    fields: dict[str, object]
    conflicting: bool

    @property
    def identity(self) -> tuple[tuple[tuple[str, object], ...], object, object]:
        return tuple(sorted(self.labels.items())), self.at, self.line


def _loki_entries(document: Mapping[str, object]) -> Iterator[_Entry]:
    data = document.get("data")
    result = (
        cast("dict[str, object]", data).get("result")
        if isinstance(data, dict)
        else None
    )
    if not isinstance(result, list):
        return
    for stream in cast("list[object]", result):
        if not isinstance(stream, dict):
            continue
        stream = cast("dict[str, object]", stream)
        labels = stream.get("stream")
        values = stream.get("values")
        if not isinstance(labels, dict) or not isinstance(values, list):
            continue
        labels = cast("dict[str, object]", labels)
        for value in cast("list[object]", values):
            if not isinstance(value, list) or len(cast("list[object]", value)) < 2:
                continue
            entry = cast("list[object]", value)
            fields = dict(labels)
            conflicting = False
            if len(entry) > 2 and isinstance(entry[2], dict):
                for section in cast("dict[str, object]", entry[2]).values():
                    if not isinstance(section, dict):
                        continue
                    for key, field_value in cast("dict[str, object]", section).items():
                        if key in fields and fields[key] != field_value:
                            conflicting = True
                        fields.setdefault(key, field_value)
            # Loki renames a parsed field that collides with a stream label.
            conflicting = conflicting or any(
                key.endswith("_extracted")
                and key.removesuffix("_extracted") in fields
                and fields[key.removesuffix("_extracted")] != fields[key]
                for key in fields
            )
            yield _Entry(entry[0], entry[1], labels, fields, conflicting)


def read_loki(
    documents: Iterable[Mapping[str, object]], *, environment: str = LIVE_ENVIRONMENT
) -> Reading:
    """Every answered turn of `environment`. Every record Loki returns is a
    candidate, since it was asked for turns only: its line and its
    `event_name` must both say `voice.turn`, the stream's own label must name
    `environment`, and every field must agree wherever it appears."""
    collector = _Collector()
    for document in documents:
        for entry in _loki_entries(_validated(document)):
            collector.identify(entry.identity)
            fields = entry.fields
            try:
                if "event_name" not in fields:
                    raise _Rejected("missing_field")
                if fields["event_name"] != "voice.turn" or entry.line != "voice.turn":
                    raise _Rejected("wrong_event")
                if entry.conflicting:
                    raise _Rejected("conflicting_fields")
                if entry.labels.get("service_name") != "therapy":
                    raise _Rejected("wrong_service")
                carried = entry.labels.get("deployment_environment")
                if not isinstance(carried, str):
                    raise _Rejected("no_environment")
                if carried != environment:
                    raise _Rejected("conflicting_fields")
                _kind(fields)
                if "duration_ms" not in fields or "phase_ms" not in fields:
                    raise _Rejected("missing_field")
                when = _nanoseconds(entry.at)
            except _Rejected as rejection:
                collector.reject(rejection)
                continue
            collector.add(when, fields["duration_ms"], fields["phase_ms"])
    return collector.done()


def _strings(value: object) -> bool:
    return isinstance(value, dict) and all(
        isinstance(key, str) and isinstance(item, str)
        for key, item in cast("dict[object, object]", value).items()
    )


def _validated(document: Mapping[str, object]) -> Mapping[str, object]:
    """The answer, if it has exactly the shape of a `streams` result."""
    data = document.get("data")
    if not isinstance(data, dict):
        raise Unreadable("its answer has no data.")
    data = cast("dict[str, object]", data)
    if data.get("resultType") != "streams":
        raise Unreadable("its answer is not a list of log streams.")
    result = data.get("result")
    if not isinstance(result, list):
        raise Unreadable("its answer has no list of streams.")
    for stream in cast("list[object]", result):
        if not isinstance(stream, dict):
            raise Unreadable("a stream in its answer is not an object.")
        stream = cast("dict[str, object]", stream)
        values = stream.get("values")
        if not _strings(stream.get("stream")) or not isinstance(values, list):
            raise Unreadable("a stream in its answer has the wrong shape.")
        for value in cast("list[object]", values):
            if not isinstance(value, list) or len(cast("list[object]", value)) not in (
                2,
                3,
            ):
                raise Unreadable("a record in its answer has the wrong shape.")
            entry = cast("list[object]", value)
            if not isinstance(entry[0], str) or not isinstance(entry[1], str):
                raise Unreadable("a record in its answer has the wrong shape.")
            if len(entry) == 3 and not (
                isinstance(entry[2], dict)
                and all(
                    _strings(section)
                    for section in cast("dict[object, object]", entry[2]).values()
                )
            ):
                raise Unreadable("a record in its answer has the wrong shape.")
    return document


class Unreadable(Exception):
    """A read that cannot be trusted. Its message is one of this module's own
    sentences, never text taken from a response, a record or an exception."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


# No proxy from the environment and no redirect: the request goes to the
# loopback address given, or nowhere.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
_LENGTH = re.compile(r"[0-9]{1,12}")


def _open_url(url: str, timeout: float) -> IO[bytes]:
    request = urllib.request.Request(
        url, headers={"X-Loki-Response-Encoding-Flags": "categorize-labels"}
    )
    return _OPENER.open(request, timeout=timeout)


def _http_status(error: urllib.error.HTTPError) -> str:
    code = cast(object, error.code)
    if isinstance(code, int) and 300 <= code <= 399:
        return "it answered a redirect, not followed."
    if isinstance(code, int) and 100 <= code <= 599:
        return f"it answered HTTP {code}."
    return "it answered an HTTP error."


def _read_json(url: str, timeout: float, open_url: OpenUrl) -> dict[str, object]:
    try:
        response = open_url(url, timeout)
    except urllib.error.HTTPError as error:
        error.close()
        raise Unreadable(_http_status(error)) from None
    except (OSError, http.client.HTTPException, ValueError):
        raise Unreadable("it could not be reached.") from None
    with response:
        if getattr(response, "status", 200) != 200:
            raise Unreadable("its answer is not HTTP 200.")
        declared = _declared_length(response)
        if declared is not None and declared > MAX_RESPONSE_BYTES:
            raise Unreadable(f"its answer is over {MAX_RESPONSE_BYTES} bytes.")
        try:
            body = response.read(MAX_RESPONSE_BYTES + 1)
        except http.client.IncompleteRead:
            raise Unreadable("the transfer ended early.") from None
        except (OSError, http.client.HTTPException, ValueError):
            raise Unreadable("the transfer failed.") from None
    if len(body) > MAX_RESPONSE_BYTES:
        raise Unreadable(f"its answer is over {MAX_RESPONSE_BYTES} bytes.")
    if declared is not None and len(body) < declared:
        raise Unreadable("the transfer ended early.")
    if declared is not None and len(body) > declared:
        raise Unreadable("its answer is longer than its length header.")
    try:
        decoded = _parsed(body.decode("utf-8"))
    except UnicodeDecodeError:
        raise Unreadable("its answer is not UTF-8.") from None
    except _Rejected as rejection:
        if rejection.reason == "duplicate_key":
            raise Unreadable("its answer repeats a key.") from None
        raise Unreadable("its answer is not JSON.") from None
    if not isinstance(decoded, dict):
        raise Unreadable("its answer is not a JSON object.")
    document = cast("dict[str, object]", decoded)
    status = document.get("status")
    if status == "error":
        raise Unreadable("it answered with status error.")
    if status != "success":
        raise Unreadable("its answer has no success status.")
    if document.get("warnings"):
        raise Unreadable("its answer carries warnings.")
    return document


def _declared_length(response: IO[bytes]) -> int | None:
    """The Content-Length an answer declares, or None if it declares none.
    An answer in any encoding but identity is refused: its length would not
    be the length of what is parsed."""
    headers = cast(object, getattr(response, "headers", None))
    if headers is None:
        return None
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        encodings = cast("list[str] | None", get_all("Content-Encoding")) or []
        lengths = cast("list[str] | None", get_all("Content-Length"))
    else:
        mapping = cast("Mapping[str, str]", headers)
        encodings = [mapping[k] for k in mapping if k.lower() == "content-encoding"]
        found = [mapping[k] for k in mapping if k.lower() == "content-length"]
        lengths = found or None
    if any(encoding.strip().lower() != "identity" for encoding in encodings):
        raise Unreadable("its answer is encoded.")
    if lengths is None:
        return None
    if len(lengths) != 1 or not _LENGTH.fullmatch(lengths[0]):
        raise Unreadable("its length header is not valid.")
    return int(lengths[0])


def _read_page(url: str, timeout: float, open_url: OpenUrl) -> dict[str, object]:
    return dict(_validated(_read_json(url, timeout, open_url)))


def _read_count(url: str, timeout: float, open_url: OpenUrl, *, at: int) -> int:
    """The one number a `sum(count_over_time(...))` answer holds, evaluated
    at `at` nanoseconds. Loki answers an empty vector when nothing matched,
    and writes the evaluation time as seconds to the millisecond."""
    data = _read_json(url, timeout, open_url).get("data")
    if not isinstance(data, dict):
        raise Unreadable("its count has no data.")
    data = cast("dict[str, object]", data)
    result = data.get("result")
    if data.get("resultType") != "vector" or not isinstance(result, list):
        raise Unreadable("its count is not a single number.")
    result = cast("list[object]", result)
    if not result:
        return 0
    sample = result[0]
    if len(result) != 1 or not isinstance(sample, dict):
        raise Unreadable("its count is not a single number.")
    sample = cast("dict[str, object]", sample)
    value = sample.get("value")
    if (
        set(sample) != {"metric", "value"}
        or sample["metric"] != {}
        or not isinstance(value, list)
        or len(cast("list[object]", value)) != 2
    ):
        raise Unreadable("its count is not a single number.")
    evaluated, counted = cast("list[object]", value)
    if not _evaluated_at(evaluated, at // 10**6):
        raise Unreadable("its count is not for the moment it was asked for.")
    if not (
        isinstance(counted, str)
        and counted.isascii()
        and counted.isdigit()
        and len(counted) <= MAX_COUNT_DIGITS
        and not counted.startswith("0")
    ):
        raise Unreadable("its count is not a whole number of records.")
    return int(counted)


def _evaluated_at(seconds: object, millisecond: int) -> bool:
    return (
        isinstance(seconds, (int, float))
        and not isinstance(seconds, bool)
        and seconds == millisecond / 1000
    )


def _epoch_ns(day: date) -> int:
    return int(datetime.combine(day, time(), UTC).timestamp()) * 10**9


def fetch_loki(
    base_url: str,
    *,
    since: date,
    until: date,
    as_of: datetime,
    environment: str = LIVE_ENVIRONMENT,
    limit: int | None = None,
    timeout: float = 30.0,
    open_url: OpenUrl = _open_url,
    counts: list[int] | None = None,
) -> Iterator[dict[str, object]]:
    """Each UTC day's records up to `as_of`, a page at a time. After the
    day's pages it asks Loki how many records match and fails unless the
    count equals the number read. Each day's count is appended to `counts`."""
    limit = LOKI_PAGE if limit is None else limit
    base = base_url.rstrip("/")
    stop = int(as_of.timestamp()) * 10**9
    query = loki_query(environment)
    day = since
    while day <= until:
        first = _epoch_ns(day)
        end = min(_epoch_ns(day + timedelta(days=1)), stop)
        if first >= end:
            break
        start, returned = first, 0
        boundary: dict[object, _Entry] = {}
        while start < end:
            params = urlencode(
                {
                    "query": query,
                    "start": start,
                    "end": end,
                    "limit": limit,
                    "direction": "forward",
                }
            )
            document = _read_page(
                f"{base}/loki/api/v1/query_range?{params}", timeout, open_url
            )
            page: dict[object, _Entry] = {}
            stamps: list[int] = []
            for entry in _loki_entries(document):
                stamps.append(_page_stamp(entry.at, start, end))
                key = entry.identity
                if key in page:
                    raise Unreadable("the store returned a record twice.")
                page[key] = entry
            if any(page.get(key) != entry for key, entry in boundary.items()):
                raise Unreadable(
                    "a replayed page changed records at its starting timestamp."
                )
            if len(stamps) > limit:
                raise Unreadable("a page holds more records than it was asked for.")
            if len(stamps) < limit:
                returned += len(stamps)
                yield document
                break
            last = max(stamps)
            if min(stamps) == last:
                # The whole page is one timestamp: keep it and go on past it.
                # If more records share that timestamp the count says so.
                returned += len(stamps)
                yield document
                boundary.clear()
                start = last + 1
                continue
            # A full page may end partway through the records at its last
            # timestamp. Keep what comes before it and ask again from there.
            kept = _before(document, last)
            returned += sum(1 for _ in _loki_entries(kept))
            yield kept
            boundary = {
                key: entry
                for key, entry in page.items()
                if int(cast(str, entry.at)) == last
            }
            start = last
        params = urlencode(
            {
                "query": count_query(environment, (end - first) // 10**9),
                "time": end - 1,
            }
        )
        counted = _read_count(
            f"{base}/loki/api/v1/query?{params}", timeout, open_url, at=end - 1
        )
        if counted != returned:
            raise Unreadable(
                f"for {day.isoformat()} it counts {counted} records and returned "
                f"{returned}; the read is incomplete."
            )
        if counts is not None:
            counts.append(counted)
        day += timedelta(days=1)


def _page_stamp(at: object, start: int, end: int) -> int:
    if not (isinstance(at, str) and _NANOS.fullmatch(at)):
        raise Unreadable("a page holds a record without a valid timestamp.")
    stamp = int(at)
    if not start <= stamp < end:
        raise Unreadable("a page holds a record outside the range asked for.")
    return stamp


def _before(document: Mapping[str, object], stamp: int) -> dict[str, object]:
    data = cast("dict[str, object]", document["data"])
    streams: list[object] = []
    for stream in cast("list[dict[str, object]]", data["result"]):
        values = [
            value
            for value in cast("list[list[object]]", stream["values"])
            if int(cast(str, value[0])) < stamp
        ]
        if values:
            streams.append({**stream, "values": values})
    return {**document, "data": {**data, "result": streams}}


def _nearest_rank(ordered: Sequence[float], quantile: float) -> float:
    return ordered[max(1, math.ceil(quantile * len(ordered))) - 1]


def _spread(values: Iterable[float]) -> Spread:
    ordered = sorted(values)
    return Spread(
        p50=_nearest_rank(ordered, 0.50),
        p95=_nearest_rank(ordered, 0.95),
        max=ordered[-1],
    )


def _label(at: datetime, by: Period) -> str:
    utc = at.astimezone(UTC)
    if by == "day":
        return utc.date().isoformat()
    year, week, _ = utc.isocalendar()
    return f"{year}-W{week:02d}"


def summarise(turns: Sequence[Turn], *, by: Period) -> list[Summary]:
    groups: dict[str, list[Turn]] = {}
    for turn in turns:
        groups.setdefault(_label(turn.at, by), []).append(turn)
    summaries: list[Summary] = []
    for label in sorted(groups):
        group = groups[label]
        waited = sum(turn.total_ms for turn in group)
        summaries.append(
            Summary(
                label=label,
                count=len(group),
                total=_spread(turn.total_ms for turn in group),
                stages={
                    stage: _spread(turn.stages[stage] for turn in group)
                    for stage in STAGES
                },
                share={
                    stage: (sum(turn.stages[stage] for turn in group) / waited)
                    if waited
                    else 0.0
                    for stage in STAGES
                },
                unattributed_share=(
                    sum(turn.unattributed_ms for turn in group) / waited
                )
                if waited
                else 0.0,
            )
        )
    return summaries


def slowest(turns: Sequence[Turn], count: int) -> list[Turn]:
    return sorted(turns, key=lambda turn: turn.total_ms, reverse=True)[: max(0, count)]


def _span(label: str, by: Period, reading: Reading) -> tuple[date, date]:
    """The UTC days `label` covers, cut to the range that was read."""
    if by == "day":
        first = last = date.fromisoformat(label)
    else:
        year, week = label.split("-W")
        first = date.fromisocalendar(int(year), int(week), 1)
        last = first + timedelta(days=6)
    if reading.since:
        first = max(first, reading.since)
    if reading.until:
        last = min(last, reading.until)
    return first, last


def _observed(label: str, by: Period, reading: Reading) -> dict[str, object]:
    days = sorted(
        {
            turn.at.astimezone(UTC).date()
            for turn in reading.turns
            if _label(turn.at, by) == label
        }
    )
    return {
        "days": len(days),
        "first": days[0].isoformat() if days else None,
        "last": days[-1].isoformat() if days else None,
    }


def _covering(label: str, by: Period, reading: Reading) -> str:
    first, last = _span(label, by, reading)
    seen = _observed(label, by, reading)
    days = cast("int", seen["days"])
    return (
        f"in {reading.environment}, window {first} to {last} (UTC), "
        f"observed on {days} day{'' if days == 1 else 's'} "
        f"({seen['first']} to {seen['last']})"
    )


def _turn_json(turn: Turn, environment: str) -> dict[str, object]:
    return {
        "environment": environment,
        "at": turn.at.astimezone(UTC).isoformat(timespec="milliseconds"),
        "total_ms": turn.total_ms,
        "stages": dict(turn.stages),
        "unattributed_ms": round(turn.unattributed_ms, 1),
        "dominant_stage": turn.dominant_stage,
    }


def as_json(
    reading: Reading,
    *,
    by: Period,
    slowest_count: int = 0,
    messages: bool = False,
) -> dict[str, object]:
    document: dict[str, object] = {
        "scope": SCOPE,
        "definitions": DEFINITIONS,
        "environment": reading.environment,
        "range": {
            "since": reading.since.isoformat() if reading.since else None,
            "until": reading.until.isoformat() if reading.until else None,
            "tz": "UTC",
            "as_of": (
                reading.as_of.astimezone(UTC).isoformat() if reading.as_of else None
            ),
        },
        "counted": reading.counted,
        "in_range": {"messages": len(reading.turns)},
        "periods": [
            {
                "label": summary.label,
                "environment": reading.environment,
                "window": {
                    "from": _span(summary.label, by, reading)[0].isoformat(),
                    "to": _span(summary.label, by, reading)[1].isoformat(),
                },
                "observed": _observed(summary.label, by, reading),
                "count": summary.count,
                "total_ms": vars(summary.total),
                "stages_ms": {
                    stage: vars(spread) for stage, spread in summary.stages.items()
                },
                "share": summary.share,
                "unattributed_share": summary.unattributed_share,
            }
            for summary in summarise(reading.turns, by=by)
        ],
        "slowest": [
            _turn_json(turn, reading.environment)
            for turn in slowest(reading.turns, slowest_count)
        ],
    }
    if messages:
        document["messages"] = [
            _turn_json(turn, reading.environment) for turn in reading.turns
        ]
    return document


def _ms(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _turn_line(turn: Turn) -> str:
    parts = " ".join(
        f"{stage}={_ms(turn.stages[stage])}"
        for stage in STAGES
        if turn.stages[stage] > 0
    )
    return (
        f"  {turn.at.astimezone(UTC).isoformat(timespec='seconds')}  {_ms(turn.total_ms):>6} ms"
        f"  largest recorded part {turn.dominant_stage:<12}  {parts}  {UNATTRIBUTED}={_ms(turn.unattributed_ms)}"
    )


def _range(reading: Reading) -> str:
    return f"from {reading.since} to {reading.until} (UTC)"


def _reasons(reading: Reading) -> str:
    return ", ".join(
        f"{reason}={count}" for reason, count in sorted(reading.rejected.items())
    )


def render_text(
    reading: Reading,
    *,
    by: Period,
    slowest_count: int = 0,
    messages: bool = False,
) -> str:
    out = [SCOPE, *DEFINITIONS.values(), ""]
    out.append(f"Covers {reading.environment} {_range(reading)}, read from Loki.")
    out.append("Days and ISO weeks are UTC.")
    count = len(reading.turns)
    out.append(
        f"In range: {count} message{'' if count == 1 else 's'} in "
        f"{reading.environment} {_range(reading)}; Loki counted {reading.counted}."
    )
    if reading.as_of is not None:
        out.append(
            "The last day ends at "
            f"{reading.as_of.astimezone(UTC).isoformat(timespec='seconds')} "
            f"(exclusive), {SETTLE_SECONDS} s before the run."
        )
    if reading.counted == 0:
        out += [
            "",
            f"No messages in {reading.environment} {_range(reading)}: "
            "Loki counts none and returned none.",
        ]
    for summary in summarise(reading.turns, by=by):
        out += [
            "",
            f"{summary.label} {_covering(summary.label, by, reading)}"
            f"  {summary.count} messages  wait p50 {_ms(summary.total.p50)} ms"
            f"  p95 {_ms(summary.total.p95)} ms  max {_ms(summary.total.max)} ms",
            f"  {'stage':<14}{'p50':>8}{'p95':>8}{'max':>8}{'share':>8}",
        ]
        for stage in STAGES:
            spread = summary.stages[stage]
            out.append(
                f"  {stage:<14}{_ms(spread.p50):>8}{_ms(spread.p95):>8}{_ms(spread.max):>8}"
                f"{summary.share[stage]:>8.1%}"
            )
        out.append(f"  {UNATTRIBUTED:<14}{'':>24}{summary.unattributed_share:>8.1%}")
    chosen = slowest(reading.turns, slowest_count)
    if chosen:
        out += [
            "",
            f"Slowest {len(chosen)} in {reading.environment} {_range(reading)} (ms):",
        ] + [_turn_line(turn) for turn in chosen]
    if messages:
        out += [
            "",
            f"Every message in {reading.environment} {_range(reading)} (ms):",
        ] + [_turn_line(turn) for turn in reading.turns]
    return "\n".join(out) + "\n"


class _Usage(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _Usage


def _now() -> datetime:
    return datetime.now(UTC)


_DAY_FORM = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_COUNT_FORM = re.compile(r"[0-9]{1,4}")
_PATH_FORM = re.compile(r"[A-Za-z0-9/_.-]*")
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


def _refused() -> argparse.ArgumentTypeError:
    return argparse.ArgumentTypeError("not in its fixed form")


def _day(text: str) -> date:
    if not _DAY_FORM.fullmatch(text):
        raise _refused()
    try:
        return date.fromisoformat(text)
    except ValueError as error:
        raise _refused() from error


def _count(text: str) -> int:
    if not _COUNT_FORM.fullmatch(text):
        raise _refused()
    return int(text)


def _loopback_url(text: str) -> str:
    """Only http on this host: the owner's Loki through Grafana's proxy."""
    if len(text) > 512 or not text.isascii():
        raise _refused()
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError as error:
        raise _refused() from error
    if (
        parts.scheme != "http"
        or parts.hostname not in _LOOPBACK
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or "?" in text
        or "#" in text
        or (port is not None and not 1 <= port <= 65535)
        or not _PATH_FORM.fullmatch(parts.path)
    ):
        raise _refused()
    return text


UNEXPECTED = "turn_wait: an unexpected error stopped the run; no report."


def main(argv: Sequence[str] | None = None, *, open_url: OpenUrl = _open_url) -> int:
    try:
        return _main(argv, open_url=open_url)
    except Exception:
        print(UNEXPECTED, file=sys.stderr)
        return 2


def _write(text: str) -> int:
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except OSError:
        with contextlib.suppress(OSError, ValueError, AttributeError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        print("turn_wait: the report could not be written.", file=sys.stderr)
        return 2
    return 0


def _main(argv: Sequence[str] | None, *, open_url: OpenUrl) -> int:
    parser = _Parser(
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=CONTRACT,
        epilog="\n\n".join(
            textwrap.fill(text, 79) for text in (SCOPE, *DEFINITIONS.values())
        ),
    )
    parser.add_argument(
        "--loki",
        type=_loopback_url,
        metavar="URL",
        help="Loki through Grafana's datasource proxy on this host (required)",
    )
    parser.add_argument(
        "--environment",
        choices=ENVIRONMENTS,
        default=LIVE_ENVIRONMENT,
        help=f"deployment environment to read (default {LIVE_ENVIRONMENT})",
    )
    parser.add_argument("--by", choices=("day", "week"), default="week")
    parser.add_argument(
        "--since", type=_day, help="first UTC day, YYYY-MM-DD (required)"
    )
    parser.add_argument(
        "--until", type=_day, help="last UTC day, YYYY-MM-DD (up to the query cutoff)"
    )
    parser.add_argument("--slowest", type=_count, default=5, metavar="N")
    parser.add_argument(
        "--messages", action="store_true", help="also list every message"
    )
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
        if args.loki is None or args.since is None:
            raise _Usage
    except _Usage:
        print("turn_wait: the arguments are not valid; see --help.", file=sys.stderr)
        return 2
    run_at = _now()
    as_of = datetime.fromtimestamp(int(run_at.timestamp()) - SETTLE_SECONDS, UTC)
    since: date = args.since
    until: date = args.until if args.until is not None else as_of.date()
    if since > until:
        print("turn_wait: --since is after --until.", file=sys.stderr)
        return 2
    stop = int(as_of.timestamp()) * 10**9
    if _epoch_ns(since) >= stop:
        print("turn_wait: --since is after the moment of the run.", file=sys.stderr)
        return 2
    until = min(until, (as_of - timedelta(seconds=1)).date())
    counts: list[int] = []
    try:
        reading = read_loki(
            fetch_loki(
                args.loki,
                since=since,
                until=until,
                as_of=as_of,
                environment=args.environment,
                open_url=open_url,
                counts=counts,
            ),
            environment=args.environment,
        )
    except Unreadable as error:
        print(f"turn_wait: cannot read Loki: {error.args[0]}", file=sys.stderr)
        return 2
    if reading.rejected:
        print(
            f"turn_wait: {sum(reading.rejected.values())} candidate records were "
            f"rejected ({_reasons(reading)}); no report.",
            file=sys.stderr,
        )
        return 4
    reading.environment = args.environment
    reading.since = since
    reading.until = until
    reading.counted = sum(counts)
    if _epoch_ns(until + timedelta(days=1)) > stop:
        reading.as_of = as_of
    if args.json:
        text = json.dumps(
            as_json(
                reading, by=args.by, slowest_count=args.slowest, messages=args.messages
            ),
            indent=2,
            allow_nan=False,
        )
        return _write(text + "\n")
    return _write(
        render_text(
            reading, by=args.by, slowest_count=args.slowest, messages=args.messages
        )
    )


if __name__ == "__main__":
    sys.exit(main())
