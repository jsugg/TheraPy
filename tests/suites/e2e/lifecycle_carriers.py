"""What the C2 lifecycle carriers share on `lifecycle_fault_server` (spec C2 §8 H5-H7).

Beside `voice_helpers.py` and `inference_fault.py` rather than in the conftest, as
they are: the carriers import these, and importing out of a conftest loads it
twice. Every helper reads the server from the host, by its own word.

- **H7 quiescence** (`await_quiescence`, built on the general `wait_for_ready`):
  a carrier's placement claims hold only on a stack whose workers hold nothing,
  so it waits, bounded, for `/ready` to say so, or the run is VOID. The counts
  are the raw body's `hosts` (`app.ready`, one entry per warm worker,
  `HostLanes.as_readiness`). H7 names `/health` `checks.workers`, which is stale:
  `/health` carries only status and version, and `checks.workers` is one pool
  status; `inference_fault.readiness` returns `checks` alone, so it cannot serve.
- **Seams** (`drive_seam`, `CleanupReleases`): arm or release one seam through
  main's test-only route, which carries it to every warm worker (H6); a release
  sent from a carrier's `finally` never raises past the carrier's judgement.
- **Pages** (`OfferLog`, `peer_id`, `say_one_turn`, `wait_until_accepted`,
  `silence_page`): which page id an offer carried and what it was answered, which
  peer a page holds, one utterance spoken and durably accepted, and a device
  that goes away without a word.
- **Answers** (`stored_answers`, `wait_for_stored_answers`, `stored_conversation`,
  `answer_audio`, `voice_publications`): what the store holds for a conversation, an
  answer's archived voice and the answers it holds as published, read through the app.
- **Barriers** (`wait_for_held`, `page_client_id`, `PageSilence`,
  `promoted_outside`): a C3 carrier kills the process a barrier's `held` record names,
  only once that boundary is reached, keyed by a page id read before it offers; its
  pages are silenced, and let go again, without losing an answer on its way.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import time
import urllib.error
import urllib.request
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final, Literal, Never, cast
from urllib.parse import parse_qs, urlsplit

from tests.suites.e2e.carrier_guards import (
    AnswerObservation,
    observe_answer_count,
    reply_observation_s,
)
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.voice_helpers import (
    capture_turn_ids,
    play_spoken_fixture,
    press_held_utterance,
    release_held_utterance,
    wait_for,
)
from tests.utils.deadline import declared_wait, fail_after
from tests.utils.gate_void import VOID_PRECONDITION_MARKER, VoidKind, declare_void
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.server_events import ServerEventCursor
from therapy.supervision import LivenessSettings
from therapy.voice.workers.dispatcher import CLOSE_WITHIN_S

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.sync_api import Page, Request, Response, Route

    from tests.utils.server_events import JsonRecord

__all__ = [
    "QUIESCENCE_WITHIN_S",
    "VOID_PRECONDITION_MARKER",
    "AnswerAudio",
    "CleanupReleases",
    "HostTimeBounds",
    "OfferLog",
    "PageSilence",
    "ReadyBody",
    "answer_audio",
    "await_quiescence",
    "drive_seam",
    "hosts_quiescent",
    "let_go_before_its_death",
    "measure_server_clock",
    "page_client_id",
    "peer_id",
    "promoted_outside",
    "read_ready",
    "say_one_turn",
    "seams_let_go_at_their_deadline",
    "server_event_epoch",
    "silence_page",
    "stored_answers",
    "stored_conversation",
    "void_carrier",
    "voice_publications",
    "wait_for_held",
    "wait_for_ready",
    "wait_for_stored_answers",
    "wait_until_accepted",
]

#: H7: the longest a carrier waits for quiescent workers before it is VOID. It
#: covers one bounded departure plus its dispatcher close.
QUIESCENCE_WITHIN_S: Final = reply_observation_s(voice=True) + CLOSE_WITHIN_S
#: The contract under test, spelled here rather than imported from what it judges.
_SEAM_PATH: Final = "/api/testing/lifecycle-seam"
_PUBLICATIONS_PATH: Final = "/api/testing/voice-publications"
_OFFER_PATH: Final = "/api/offer"
#: Everything a page sends that can take or end a conversation.
_SILENCED: Final = ("**/api/offer*", "**/api/voice/disconnect*")
_REQUEST_TIMEOUT_S: Final = 10.0
#: How often a host-side wait reads state it can only poll.
_POLL_S: Final = 0.5
#: How often a carrier waiting to kill at a barrier reads the log again.
_HELD_POLL_S: Final = 0.05
#: A durable acceptance: the server stored the recording, ahead of any decode.
_ACCEPTED_WITHIN_MS: Final = 30_000

type ReadyBody = dict[str, object]
type SeamName = Literal[
    "fail_promotion",
    "barrier",
    "hold_departure_completion",
    "hold_before_canonical_commit",
    "hold_after_canonical_commit",
    "hold_before_reply_obligation",
    "hold_before_answer",
    "hold_before_peer_connected",
    "hold_before_committed",
    "hold_before_voice_intake",
    "hold_before_intake_ack",
    "hold_before_decode",
    "hold_after_recognition",
    "hold_before_audio_publication",
    "hold_after_audio_publication",
    "hold_before_landing_report",
    "hold_before_push_send",
]


def void_carrier(
    reason: str,
    evidence: Mapping[str, object],
    *,
    pending: Mapping[str, bool],
    explains: Mapping[str, str],
    kind: VoidKind = "precondition",
) -> Never:
    """End the run as VOID: the carrier's precondition never held, so no verdict.

    `pending` is every gated conjunct the carrier computed before giving up, and
    `explains` says how the missing precondition made each false one false; an
    unexplained false conjunct makes this a RED instead (spec ruling
    2026-11-08 (1)). The message is headed by `VOID_PRECONDITION_MARKER`, or by
    the memory marker for an H8 void.
    """
    __tracebackhide__ = True
    declare_void(kind, reason, evidence, pending=pending, explains=explains)


def read_ready(server: str) -> ReadyBody | None:
    """The raw `/ready` body, or None when it did not answer 200 with an object."""
    try:
        with urllib.request.urlopen(  # noqa: S310
            f"{server}/ready", timeout=_REQUEST_TIMEOUT_S
        ) as answer:
            decoded: object = json.loads(answer.read())
    except (OSError, ValueError):
        return None
    return cast("ReadyBody", decoded) if isinstance(decoded, dict) else None


def wait_for_ready(
    server: str,
    accept: Callable[[ReadyBody], bool],
    *,
    what: str,
    within_s: float,
) -> ReadyBody:
    """The first `/ready` body `accept` holds for, or VOID with the last one seen."""
    with declared_wait(within_s + _REQUEST_TIMEOUT_S, f"/ready to show {what}"):
        deadline = time.monotonic() + within_s
        last: ReadyBody | None = None
        while True:
            body = read_ready(server)
            if body is not None:
                last = body
                if accept(body):
                    return body
            if time.monotonic() >= deadline:
                void_carrier(
                    f"/ready never showed {what} within {within_s:g}s",
                    {"server": server, "last_ready_body": last},
                    pending={},
                    explains={},
                )
            time.sleep(_POLL_S)


def hosts_quiescent(workers: int) -> Callable[[ReadyBody], bool]:
    """Every one of `workers` warm workers free, with no attempt and no departure.

    `LaneCounts.quiescent`'s own definition. The count is the positive witness:
    a body listing fewer hosts (one still respawning, or none reported) is not
    quiescent, never vacuously so.
    """

    def quiescent(body: ReadyBody) -> bool:
        hosts = body.get("hosts")
        if not isinstance(hosts, list):
            return False
        entries = cast("list[object]", hosts)
        return len(entries) == workers and all(
            isinstance(entry, dict)
            and cast("dict[str, object]", entry).get("lane") == "free"
            and cast("dict[str, object]", entry).get("attempts") == 0
            and cast("dict[str, object]", entry).get("departures") == 0
            for entry in entries
        )

    return quiescent


def await_quiescence(
    server: str, *, workers: int, within_s: float = QUIESCENCE_WITHIN_S
) -> ReadyBody:
    """H7: wait until every worker is quiescent, or VOID; the body it saw."""
    started = time.monotonic()
    body = wait_for_ready(
        server,
        hosts_quiescent(workers),
        what=f"{workers} quiescent workers",
        within_s=within_s,
    )
    waited_s = time.monotonic() - started
    print(
        f"[h7] waited_s={waited_s:.1f} hosts={json.dumps(body.get('hosts'))}",
        flush=True,
    )
    return body


@dataclass(frozen=True, slots=True)
class HostTimeBounds:
    """Earliest and latest host times consistent with a server timestamp."""

    earliest: float
    latest: float

    def receipt_within(self, worker_at: float, reported_at: float, *, budget_s: float) -> bool | None:
        """Judge both stamps against the same start; None means only some starts fit."""
        first, last = sorted((worker_at, reported_at))
        if first < self.earliest or last > min(self.latest, first) + budget_s:
            return False
        if self.latest <= first and last <= self.earliest + budget_s:
            return True
        return None


def server_event_epoch(record: Mapping[str, object]) -> float:
    """Decode a structured server log's UTC timestamp as epoch seconds."""
    stamped = record.get("timestamp")
    assert isinstance(stamped, str), f"missing server timestamp: {record!r}"
    moment = datetime.fromisoformat(stamped)
    assert moment.tzinfo is not None, f"naive server timestamp: {stamped!r}"
    return moment.timestamp()


def measure_server_clock(server: str, log: Path) -> Callable[[float], HostTimeBounds]:
    """Bracket a server log stamp with the host request and log observation."""
    # The hidden flow never requests this read-only route; its request log is ours.
    route = "/api/crisis-resources"
    with ServerEventCursor(log) as cursor:
        before = time.time()
        with urllib.request.urlopen(f"{server}{route}", timeout=_REQUEST_TIMEOUT_S) as response:  # noqa: S310
            response.read()
        # Apply the control round-trip budget to the log witness, which may follow HTTP EOF.
        sample = cursor.wait_for_fields(
            {"event.name": "api.request", "http.route": route, "operation": "GET", "outcome": "success"},
            timeout=_REQUEST_TIMEOUT_S,
        )
        after = time.time()
    assert before <= after, "host clock moved backwards during server clock measurement"
    sampled_epoch = server_event_epoch(sample.record)
    # BroadJsonFormatter truncates both event stamps to milliseconds.
    stamp_resolution_s = 1 / 1_000
    offset_min = before - (sampled_epoch + stamp_resolution_s)
    offset_max = after - sampled_epoch

    def on_host(server_epoch: float) -> HostTimeBounds:
        return HostTimeBounds(server_epoch + offset_min, server_epoch + stamp_resolution_s + offset_max)

    return on_host


def drive_seam(
    server: str,
    name: SeamName,
    op: Literal["arm", "release"],
    *,
    client_id: str | None = None,
    session_id: str | None = None,
    deadline_s: float | None = None,
) -> dict[str, object]:
    """Arm or release one seam in main and every warm worker; main's answer."""
    body: dict[str, object] = {"name": name, "op": op}
    if client_id is not None:
        body["client_id"] = client_id
    if session_id is not None:
        body["session_id"] = session_id
    if deadline_s is not None:
        body["deadline_s"] = deadline_s
    request = urllib.request.Request(
        f"{server}{_SEAM_PATH}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(  # noqa: S310
            request, timeout=_REQUEST_TIMEOUT_S
        ) as response:
            decoded: object = json.loads(response.read())
    except urllib.error.HTTPError as refused:
        detail = refused.read().decode("utf-8", errors="replace")
        raise AssertionError(
            f"the seam route refused {body!r}: {refused.code} {detail}"
        ) from None
    assert isinstance(decoded, dict), f"the seam route answered {decoded!r}"
    return cast("dict[str, object]", decoded)


@dataclass
class CleanupReleases:
    """A carrier's seam releases from its `finally`s, and those never answered.

    A release sent there runs ahead of the carrier's judgement, and often while
    what ended its steps is still in flight. A route that does not answer it (a
    refused connection, no answer within `_REQUEST_TIMEOUT_S`) is therefore kept,
    never raised: raised from a `finally` it replaces the verdict the run earned,
    a void or a red of its own, with the route's. `judge` is the carrier's last
    line: a release nobody answered, with nothing else wrong, is a VOID, since a
    seam may have stayed armed under what was measured. A route that answers and
    refuses is the contract broken, and still raises (`drive_seam`).
    """

    server: str
    unanswered: list[dict[str, object]] = field(default_factory=list[dict[str, object]])

    def release(
        self,
        name: SeamName,
        *,
        client_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, object]:
        """Main's answer to the release, or what stands in for it when none came."""
        try:
            return drive_seam(
                self.server,
                name,
                "release",
                client_id=client_id,
                session_id=session_id,
            )
        except (OSError, http.client.HTTPException) as error:
            unanswered: dict[str, object] = {
                "name": name,
                "op": "release",
                "outcome": "unanswered",
                "held": [],
                "error": f"{type(error).__name__}: {error}",
            }
            self.unanswered.append(unanswered)
            return unanswered

    def judge(self) -> None:
        """VOID when a cleanup release was never answered; nothing otherwise."""
        __tracebackhide__ = True
        if self.unanswered:
            void_carrier(
                "a seam's release was never answered",
                {"releases": self.unanswered},
                pending={},
                explains={},
            )


@dataclass
class OfferLog:
    """Every `/api/offer` one page posted: the page id it carried, and its answers.

    The app mints its page id once per load (`offerClientId`, app.js) and puts
    it only in the offer URL, so the URL is where a carrier reads it.
    """

    urls: list[str] = field(default_factory=list[str])
    statuses: list[int] = field(default_factory=list[int])

    @classmethod
    def watch(cls, page: Page) -> OfferLog:
        """Record `page`'s offers from now on; attach before it loads the app."""
        log = cls()
        page.on("request", log._note_request)
        page.on("response", log._note_response)
        return log

    @property
    def client_ids(self) -> list[str]:
        """The page id each offer carried, in posting order."""
        return [
            value
            for url in self.urls
            for value in parse_qs(urlsplit(url).query).get("client_id", [])
        ]

    def client_id(self) -> str:
        """The one page id every offer from this page carried."""
        distinct = set(self.client_ids)
        assert len(distinct) == 1, (
            f"the page's offers carried {sorted(distinct)!r} page ids: {self.urls!r}"
        )
        return distinct.pop()

    def _note_request(self, request: Request) -> None:
        if request.method == "POST" and urlsplit(request.url).path == _OFFER_PATH:
            self.urls.append(request.url)

    def _note_response(self, response: Response) -> None:
        request = response.request
        if request.method == "POST" and urlsplit(request.url).path == _OFFER_PATH:
            self.statuses.append(response.status)


def silence_page(page: Page) -> list[str]:
    """Refuse every offer and hang-up `page` sends from now on; the URLs refused.

    For a second device a carrier is done with. It is silenced and left open
    rather than closed: a failed or retired page re-offers its session on its own,
    which would end ANOTHER device's conversation, and a route never sees the
    hang-ups a closing page sends (`keepalive` fetches). Its owner-left names its
    own page (C2 S9), but a carrier written before that keeps this. So the device
    stays as one that lost its network would, and the refused URLs say whether it
    tried; it closes at teardown, after every assert.
    """
    refused: list[str] = []

    def refuse(route: Route) -> None:
        refused.append(route.request.url)
        route.abort()

    for pattern in _SILENCED:
        page.route(pattern, refuse)
    return refused


#: In the page, ahead of the app: while `__silenced`, an offer or a hang-up fails as
#: one with no network would, and its URL is kept; otherwise each goes as usual.
_PAGE_SILENCE_JS: Final = """
(() => {
  const realFetch = window.fetch.bind(window);
  const silenced = new Set(["/api/offer", "/api/voice/disconnect"]);
  window.__silenced = false;
  window.__silencedUrls = [];
  window.fetch = (input, init) => {
    const url = typeof input === "string" ? input : (input && input.url) || "";
    if (window.__silenced && silenced.has(new URL(url, location.href).pathname)) {
      window.__silencedUrls.push(url);
      return Promise.reject(new TypeError("Failed to fetch"));
    }
    return realFetch(input, init);
  };
})();
"""


@dataclass(frozen=True, slots=True)
class PageSilence:
    """`silence_page`, switchable, and inside the page rather than a route.

    A Playwright route is answered only while the test is inside a Playwright call,
    so a carrier blocked on the server log would hold the very offer it must let by.
    In the page, the switch costs nothing between calls: silenced, every offer and
    hang-up fails as one with no network does, and its URL is kept (`refused`).
    Install it before the page loads the app.
    """

    page: Page

    @classmethod
    def install(cls, page: Page) -> PageSilence:
        # Registering the silence probe only needs the driver's acknowledgement.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to install the silence probe"):
            page.add_init_script(_PAGE_SILENCE_JS)
        return cls(page)

    def silence(self, silenced: bool) -> None:
        self.page.evaluate("(silenced) => { window.__silenced = silenced; }", silenced)

    @property
    def refused(self) -> list[str]:
        return cast(
            "list[str]", self.page.evaluate("() => window.__silencedUrls || []")
        )


def page_client_id(page: Page) -> str:
    """The page id this load minted (`offerClientId`), before it has offered."""
    value = page.evaluate(
        """() => (0, eval)(
          "typeof offerClientId === 'string' ? offerClientId : null"
        )"""
    )
    assert isinstance(value, str), f"the page minted no page id: {value!r}"
    assert value, "the page's page id is empty"
    return value


def wait_for_held(
    log: Path,
    since: int,
    name: SeamName,
    *,
    within_s: float,
    accept: Callable[[JsonRecord], bool] | None = None,
    **fields: object,
) -> JsonRecord | None:
    """A barrier's `held` record once its boundary is reached, or None by `within_s`.

    Arming is not the boundary: only `held` is, and it names the process holding it
    (`incarnation`, `pid`), the one a C3 carrier kills. Read straight from the log,
    from byte `since`, every `_HELD_POLL_S`: a carrier kills on it, and must not
    wait on a file watcher's word that the log grew. `accept`, when given, picks
    among records that match: which process holds it, when several reach it.
    """
    with declared_wait(within_s + _REQUEST_TIMEOUT_S, f"{name} held"):
        expected = {
            "event.name": "test_seam",
            "operation": name,
            "outcome": "held",
            **fields,
        }
        deadline = time.monotonic() + within_s
        while True:
            for record in records(log, since):
                if all(record.get(key) == value for key, value in expected.items()) and (
                    accept is None or accept(record)
                ):
                    return record
            if time.monotonic() >= deadline:
                return None
            time.sleep(_HELD_POLL_S)


def seams_let_go_at_their_deadline(
    log: Path, since: int, observed_to: int
) -> tuple[list[JsonRecord], list[JsonRecord]]:
    """Each seam `released_by_timeout` in a carrier's log from byte `since`: those
    inside its observation (up to byte `observed_to`), and those after it.

    A seam that let go at its own deadline while the carrier was observing means
    the staged window was not held: a VOID. One that expired after the observation
    ended, while the carrier cleaned up (a release nobody answered is waited
    `_REQUEST_TIMEOUT_S`), changed nothing that was judged: it belongs in the
    witness, and must never turn a red the observation earned into a void.
    """

    def expired(window: list[JsonRecord]) -> list[JsonRecord]:
        return [
            record
            for record in window
            if record.get("event.name") == "test_seam"
            and record.get("outcome") == "released_by_timeout"
        ]

    return (
        expired(records(log, since, observed_to)),
        expired(records(log, observed_to)),
    )


#: How a seam's hold ends: its step goes on, so a kill after one is past the boundary.
_HOLD_ENDS: Final = frozenset(
    {
        "cancelled",
        "released",
        "released_by_timeout",
        "released_by_disable",
        "released_on_close",
    }
)


def let_go_before_its_death(
    window: list[dict[str, Any]], held: JsonRecord
) -> list[dict[str, Any]]:
    """Where the process holding `held` let that barrier go: a kill after any of these
    was past the boundary, not at it. A dead process logs nothing, so a release sent
    after the kill can only come from a living one."""
    return [
        record
        for record in window
        if record.get("event.name") == "test_seam"
        and record.get("operation") == held.get("operation")
        and record.get("outcome") in _HOLD_ENDS
        and record.get("service.instance.id") == held.get("service.instance.id")
    ]


def promoted_outside(*excluded: object) -> Callable[[JsonRecord], bool]:
    """A peer promoted from now on, neither by nor as anything in `excluded` (a
    process's `service.instance.id`, or a peer id)."""

    def promoted(record: JsonRecord) -> bool:
        return (
            record.get("event.name") == "voice.peer_promotion"
            and record.get("operation") == "promoted"
            and record.get("pc_id") not in excluded
            and record.get("service.instance.id") not in excluded
        )

    return promoted


def peer_id(page: Page) -> str:
    """The server's id for the peer this page holds now (`peerConnectionId`)."""
    value = page.evaluate(
        """() => (0, eval)(
          "typeof peerConnectionId === 'string' ? peerConnectionId : null"
        )"""
    )
    assert isinstance(value, str), f"the page holds no peer: {value!r}"
    assert value, "the page's peer id is empty"
    return value


def say_one_turn(page: Page) -> str:
    """Hold the shipped mic through the spoken fixture; the one turn it opened."""
    before = capture_turn_ids(page)
    press_held_utterance(page)
    opened = capture_turn_ids(page) - before
    assert len(opened) == 1, f"one press opened {len(opened)} turns: {opened!r}"
    try:
        play_spoken_fixture(page)
    finally:
        release_held_utterance(page)
    return opened.pop()


def wait_until_accepted(page: Page, turn_id: str) -> None:
    """Wait for the server's durable acceptance of `turn_id` on the data channel.

    Past it the turn has left the page's outbox, so no other page of the same
    origin can resend it.
    """
    wait_for(
        page,
        """(turnId) => (window.__voiceReceived || []).some(
          (message) => message
            && message.type === "audio_turn_ack"
            && message.status === "accepted"
            && message.turn_id === turnId
        )""",
        turn_id,
        f"the server never accepted turn {turn_id!r}",
        timeout_ms=_ACCEPTED_WITHIN_MS,
    )


def stored_answers(server: str, session_id: str, *, timeout_s: float = _REQUEST_TIMEOUT_S) -> int:
    """Assistant turns the store holds for one conversation; none before its row."""
    try:
        with urllib.request.urlopen(  # noqa: S310
            f"{server}/api/sessions/{session_id}", timeout=timeout_s
        ) as response:
            payload: object = json.loads(response.read())
    except urllib.error.HTTPError as missing:
        if missing.code == 404:
            return 0
        raise
    assert isinstance(payload, dict), f"invalid session payload: {payload!r}"
    turns = cast("dict[str, object]", payload).get("turns")
    assert isinstance(turns, list), f"the session query returned no turns: {payload!r}"
    return sum(
        isinstance(turn, dict)
        and cast("dict[str, object]", turn).get("role") == "assistant"
        for turn in cast("list[object]", turns)
    )


def wait_for_stored_answers(
    server: str, session_id: str, count: int, *, within_s: float
) -> bool:
    """Whether the conversation stored `count` answers within `within_s`.

    A bool rather than a raise, so a carrier can let go of what it holds before
    it asserts.
    """
    with declared_wait(within_s + _REQUEST_TIMEOUT_S, f"{count} stored answers"):
        deadline = time.monotonic() + within_s
        while stored_answers(server, session_id) < count:
            if time.monotonic() >= deadline:
                return False
            time.sleep(_POLL_S)
        return True


def observe_stored_answers(
    server: str, session_id: str, count: int, *, deadline: float,
    stop: Callable[[], bool] | None = None,
) -> AnswerObservation:
    """Observe delivery and retain a separate RED witness for HTTP timeouts."""
    # Keep the existing ten-second transport allowance: two liveness probe deadlines.
    request_s = 2 * LivenessSettings().deadline_s
    with declared_wait(deadline - time.monotonic() + request_s, f"{count} stored answers"):
        return observe_answer_count(
            lambda timeout_s: stored_answers(server, session_id, timeout_s=timeout_s),
            count, deadline=deadline, request_s=request_s, poll_s=_POLL_S, stop=stop,
        )


def stored_conversation(server: str, session_id: str) -> Mapping[str, object]:
    """A conversation as the app reads it; an unstored one has no turns and intakes."""
    try:
        with urllib.request.urlopen(  # noqa: S310
            f"{server}/api/sessions/{session_id}", timeout=_REQUEST_TIMEOUT_S
        ) as response:
            payload: object = json.loads(response.read())
    except urllib.error.HTTPError as missing:
        if missing.code == 404:
            return {"turns": [], "voice_intakes": []}
        raise
    assert isinstance(payload, dict), f"invalid session payload: {payload!r}"
    return cast("Mapping[str, object]", payload)


@dataclass(frozen=True, slots=True)
class AnswerAudio:
    """An answer's archived voice as the app serves it: its digest and its frames."""

    sha256: str
    frames: int
    sample_rate: int


def answer_audio(server: str, session_id: str, turn_id: int) -> AnswerAudio | None:
    """The archived WAV the app plays for one turn, or None while it serves none."""
    try:
        with urllib.request.urlopen(  # noqa: S310
            f"{server}/api/sessions/{session_id}/turns/{turn_id}/audio",
            timeout=_REQUEST_TIMEOUT_S,
        ) as response:
            payload = response.read()
    except urllib.error.HTTPError as missing:
        if missing.code == 404:
            return None
        raise
    with wave.open(io.BytesIO(payload), "rb") as playable:
        frames, sample_rate = playable.getnframes(), playable.getframerate()
    return AnswerAudio(hashlib.sha256(payload).hexdigest(), frames, sample_rate)


def voice_publications(server: str, session_id: str) -> list[dict[str, object]] | None:
    """The answers the store holds as published for one conversation (C3 Part 7), read
    through the lifecycle server's test-only route; None where no such record exists."""
    try:
        with urllib.request.urlopen(  # noqa: S310
            f"{server}{_PUBLICATIONS_PATH}/{session_id}", timeout=_REQUEST_TIMEOUT_S
        ) as response:
            payload: object = json.loads(response.read())
    except urllib.error.HTTPError as missing:
        if missing.code == 404:
            return None
        raise
    assert isinstance(payload, list), f"invalid publications payload: {payload!r}"
    return cast("list[dict[str, object]]", payload)
