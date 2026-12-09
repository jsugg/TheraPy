"""A lifecycle carrier's cleanup never replaces its verdict, and its seams outlive its waits.

c3r4ft6b AC-5 run 7 went RED on a seam release that timed out inside a `finally`
(`drive_seam`, 10 s): the raise skipped the judgement that would have voided on a
seam `released_by_timeout`. And the reply seam's deadline equalled the words wait it
is armed ~50 s ahead of, so a words wait that ran its course always ended in that
void and could never report its own red.

Real sockets and the real route client (`drive_seam`); nothing of the carrier's is
replaced but the route's patience (`_REQUEST_TIMEOUT_S`), which is what is timed.
"""

from __future__ import annotations

import ast
import json
import re
import socket
import threading
import wave
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final, cast

import pytest

from tests.suites.e2e import lifecycle_carriers
from tests.suites.e2e import (
    test_a_dead_worker_never_leaves_my_message_pending_for_thirty_seconds as carrier,
)
from tests.suites.e2e import (
    test_a_reload_never_restarts_the_thirty_seconds_my_message_was_promised as reload_carrier,
)
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    seams_let_go_at_their_deadline,
)
from tests.utils import gate_void
from tests.utils.gate_void import declaration_of, declare_void
from therapy.inference.client import configured_deadline_s, warm_timeout_s
from therapy.inference.decode_progress import WEDGED_NOTICE_S
from therapy.memory.store import CONNECT_TIMEOUT_S, VOICE_INTAKE_CLAIM_LEASE_S
from therapy.voice.lifecycle_seams import SEAM_DEADLINES_S

_E2E: Final = Path(lifecycle_carriers.__file__).resolve().parent
_EXERCISE: Final = "_exercise_dead_worker_return"


@pytest.fixture(autouse=True)
def void_records_stay_out_of_the_lanes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A void declared here is this test's, not a lane's: its record goes nowhere read."""
    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path / "gate-void")


@pytest.fixture
def refusing_server() -> str:
    """A port nobody listens on: every connection to it is refused."""
    with socket.socket() as placeholder:
        placeholder.bind(("127.0.0.1", 0))
        port = placeholder.getsockname()[1]
    return f"http://127.0.0.1:{port}"


@pytest.fixture
def silent_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A server that takes the connection and never answers, as a stalled loop does."""
    monkeypatch.setattr(lifecycle_carriers, "_REQUEST_TIMEOUT_S", 0.2)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"


class _Route(BaseHTTPRequestHandler):
    status: int = 200

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        body = json.dumps(
            {"outcome": "released", "held": []}
            if self.status == 200
            else {"detail": {"reason": "seam_disabled"}}
        ).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        del format, args


@pytest.fixture(params=[200, 403], ids=["released", "refused"])
def answering_server(request: pytest.FixtureRequest) -> Iterator[tuple[str, int]]:
    """A route that answers every release with one status."""
    status = cast(int, request.param)
    handler = type("_RouteAnswering", (_Route,), {"status": status})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", status
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("unanswering", ["refusing_server", "silent_server"])
def test_a_cleanup_release_nobody_answers_is_kept_not_raised(
    request: pytest.FixtureRequest, unanswering: str
) -> None:
    """Reddening value: any exception out of `release`, or an empty `unanswered`."""
    cleanup = CleanupReleases(cast(str, request.getfixturevalue(unanswering)))

    answer = cleanup.release("hold_before_canonical_commit", session_id="s")

    assert answer["outcome"] == "unanswered"
    assert cleanup.unanswered == [answer]
    assert answer["name"] == "hold_before_canonical_commit"
    expected = "TimeoutError" if unanswering == "silent_server" else "URLError"
    assert str(answer["error"]).startswith(expected), answer


def test_a_void_declared_before_an_unanswered_cleanup_release_still_stands(
    refusing_server: str, tmp_path: Path
) -> None:
    """Run 6's shape: the carrier voids inside its `try`, then its `finally` releases.

    Reddening value: the route's error raised in the void's place, or the void
    carrying an exception in flight (N2 would refuse it).
    """
    cleanup = CleanupReleases(refusing_server)

    def carrier_steps() -> None:
        try:
            declare_void(
                "precondition",
                "U's ACK barrier was never reached in a worker",
                {"held": None},
                pending={},
                explains={},
                node="carrier",
                record_dir=tmp_path,
            )
        finally:
            cleanup.release("hold_before_intake_ack", session_id="s")

    with pytest.raises(pytest.fail.Exception) as caught:
        carrier_steps()

    assert declaration_of(caught.value) is not None
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None
    assert len(cleanup.unanswered) == 1


def test_a_red_raised_before_an_unanswered_cleanup_release_stays_that_red(
    refusing_server: str,
) -> None:
    """Reddening value: anything but the carrier's own assertion reaching pytest."""
    cleanup = CleanupReleases(refusing_server)

    def carrier_steps() -> None:
        try:
            raise AssertionError("U's words were never shown back")
        finally:
            cleanup.release("hold_before_canonical_commit", session_id="s")

    with pytest.raises(AssertionError, match="U's words were never shown"):
        carrier_steps()

    assert len(cleanup.unanswered) == 1


def test_an_unanswered_cleanup_release_with_nothing_else_wrong_is_a_void(
    refusing_server: str,
) -> None:
    """Run 7's shape past its judgement. Reddening value: `judge` returning."""
    cleanup = CleanupReleases(refusing_server)
    cleanup.judge()  # nothing unanswered: nothing to judge
    cleanup.release("hold_before_decode", session_id="s")

    with pytest.raises(pytest.fail.Exception) as caught:
        cleanup.judge()

    declaration = declaration_of(caught.value)
    assert declaration is not None
    assert declaration.kind == "precondition"
    assert declaration.reason == "a seam's release was never answered"
    assert declaration.evidence["releases"] == cleanup.unanswered
    assert caught.value.__context__ is None


def test_a_route_that_answers_is_not_an_unanswered_release(
    answering_server: tuple[str, int],
) -> None:
    """A release the route refuses is the contract broken: it raises, as before."""
    server, status = answering_server
    cleanup = CleanupReleases(server)

    if status == 200:
        assert cleanup.release("barrier", client_id="page")["outcome"] == "released"
    else:
        with pytest.raises(AssertionError, match="the seam route refused"):
            cleanup.release("barrier", client_id="page")
    assert cleanup.unanswered == []
    cleanup.judge()


def _releases_a_seam(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Name)
        and call.func.id == "drive_seam"
        and any(isinstance(a, ast.Constant) and a.value == "release" for a in call.args)
    )


def _constructs_cleanup(function: ast.FunctionDef) -> list[str]:
    return [
        target.id
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "CleanupReleases"
        for target in node.targets
        if isinstance(target, ast.Name)
    ]


def _ends_by_judging(function: ast.FunctionDef, name: str) -> bool:
    last = function.body[-1]
    return (
        isinstance(last, ast.Expr)
        and isinstance(last.value, ast.Call)
        and isinstance(last.value.func, ast.Attribute)
        and last.value.func.attr == "judge"
        and isinstance(last.value.func.value, ast.Name)
        and last.value.func.value.id == name
    )


def test_no_carrier_releases_a_seam_in_a_finally_except_through_its_cleanup() -> None:
    """Every e2e carrier, read as written.

    Reddening values: one `drive_seam(..., "release")` inside a `finally`; a
    function that builds a `CleanupReleases` and does not end on its `judge()`.
    The positive witness is the count of functions that do both.
    """
    raising: list[str] = []
    unjudged: list[str] = []
    judged = 0
    for path in sorted(_E2E.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for attempt in (n for n in ast.walk(tree) if isinstance(n, ast.Try)):
            raising += [
                f"{path.name}:{call.lineno}"
                for statement in attempt.finalbody
                for call in ast.walk(statement)
                if isinstance(call, ast.Call) and _releases_a_seam(call)
            ]
        for function in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
            for name in _constructs_cleanup(function):
                if _ends_by_judging(function, name):
                    judged += 1
                else:
                    unjudged.append(f"{path.name}:{function.name}")
    print(f"[cleanup-contract] judged={judged} raising={raising} unjudged={unjudged}")
    assert not raising, f"a seam release can raise past a judgement: {raising}"
    assert not unjudged, f"cleanup releases nobody judges: {unjudged}"
    assert judged >= 16, f"only {judged} carriers judge their cleanup releases"


def _exercise() -> ast.FunctionDef:
    assert carrier.__file__ is not None
    tree = ast.parse(Path(carrier.__file__).read_text(encoding="utf-8"))
    (function,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == _EXERCISE
    ]
    return function


def _seconds(keyword: ast.keyword) -> float:
    value: object = eval(  # noqa: S307 - the carrier's own constant expression
        compile(ast.Expression(keyword.value), "<carrier>", "eval"),
        dict(vars(carrier)),
    )
    assert isinstance(value, (int, float))
    return value / 1000 if keyword.arg == "timeout_ms" else float(value)


def _bounded_waits() -> tuple[list[float], float]:
    """Each bounded wait the carrier makes before its words wait, and that wait."""
    waits = sorted(
        (
            (call.lineno, keyword)
            for call in ast.walk(_exercise())
            if isinstance(call, ast.Call)
            for keyword in call.keywords
            if keyword.arg in ("within_s", "timeout_ms")
        ),
        key=lambda found: found[0],
    )
    (words_at,) = [
        index
        for index, (_, keyword) in enumerate(waits)
        if isinstance(keyword.value, ast.Name)
        and keyword.value.id == "_WORDS_BACK_WITHIN_MS"
    ]
    return (
        [_seconds(keyword) for _, keyword in waits[:words_at]],
        _seconds(waits[words_at][1]),
    )


def _armed_for(seam_constant: str) -> float:
    """The deadline the carrier arms `seam_constant` with, read off its arm call."""
    deadlines = [
        _seconds(ast.keyword(arg="within_s", value=keyword.value))
        for call in ast.walk(_exercise())
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "drive_seam"
        and any(isinstance(a, ast.Name) and a.id == seam_constant for a in call.args)
        and any(isinstance(a, ast.Constant) and a.value == "arm" for a in call.args)
        for keyword in call.keywords
        if keyword.arg == "deadline_s"
    ]
    assert len(deadlines) == 1, (seam_constant, deadlines)
    return deadlines[0]


def test_the_reply_seam_outlives_the_words_wait_it_is_armed_ahead_of() -> None:
    """A words wait that runs its course must end before the reply seam lets go.

    The waits are read off the carrier's own calls, not off the constants its
    deadline is built from. Reddening value: a reply deadline below the sum of
    every bounded wait before the words wait plus that wait (at 91d5cea: 240 s
    against 60 + 46 + 60 + 60 + 240 = 466 s).
    """
    before, words = _bounded_waits()
    reply = _armed_for("_REPLY_SEAM")
    decode = _armed_for("_DECODE_SEAM")
    measured = {
        "waits_before_s": before,
        "words_wait_s": words,
        "reply_deadline_s": reply,
        "decode_deadline_s": decode,
        "reply_ceiling_s": SEAM_DEADLINES_S["hold_before_canonical_commit"],
        "decode_ceiling_s": SEAM_DEADLINES_S["hold_before_decode"],
    }
    print(f"[seam-budget] {json.dumps(measured)}")
    assert len(before) == 4, measured
    assert reply >= sum(before) + words, measured
    assert reply <= SEAM_DEADLINES_S["hold_before_canonical_commit"], measured
    assert decode >= sum(before), measured
    assert decode <= SEAM_DEADLINES_S["hold_before_decode"], measured


def test_the_words_wait_is_the_sum_of_the_product_terms_it_covers() -> None:
    """The words wait is derived, not a liveness window: nothing in it is a guess.

    Each term is read from the product here, apart from the carrier's own sum: the
    deferral horizon, a decode's hang bound for U's audio, the page's read interval
    and one read's timeout. Reddening values: a words wait that is not that sum (at
    e481663: 240000 ms against 252611 ms at the defaults), or audio allowed for U
    below the fixture plus the server's padding of a held turn.
    """
    page = (_E2E.parents[2] / "src/therapy/server/static/app.js").read_text("utf-8")
    pipeline = (
        _E2E.parents[2] / "src/therapy/integrations/pipecat/pipeline.py"
    ).read_text("utf-8")

    def page_ms(constant: str) -> int:
        (value,) = re.findall(rf"^const {constant} = (\d+);$", page, re.MULTILINE)
        return int(value)

    padding_ms = sum(
        int(value)
        for value in re.findall(
            r"^_HELD_TURN_(?:WARM_UP|RELEASE|TRAILING)_SAMPLES = (\d[\d_]*) \* _HELD_TURN_RATE",
            pipeline,
            re.MULTILINE,
        )
    )
    with wave.open(str(carrier.SPOKEN_WAV), "rb") as fixture:
        spoken_s = fixture.getnframes() / fixture.getframerate()
    audio_s = cast(float, vars(carrier)["_U_AUDIO_AT_MOST_S"])
    write = CONNECT_TIMEOUT_S + 5
    terms = {
        "original_outage_ms": 1000 * warm_timeout_s(),
        "all_entered_decodes_ms": 1000 * 3 * 3 * (
            configured_deadline_s() + configured_deadline_s() + WEDGED_NOTICE_S
        ),
        "two_handoffs_ms": 1000 * 2 * (warm_timeout_s() + VOICE_INTAKE_CLAIM_LEASE_S + write),
        "words_commit_ms": 1000 * write,
        "read_interval_ms": page_ms("DURABLE_VOICE_RECONCILE_INTERVAL_MS"),
        "read_timeout_ms": page_ms("DURABLE_VOICE_STATUS_TIMEOUT_MS"),
    }
    words_ms = cast(int, vars(carrier)["_WORDS_BACK_WITHIN_MS"])
    measured = terms | {
        "words_wait_ms": words_ms,
        "u_audio_at_most_s": audio_s,
        "spoken_s": spoken_s,
        "held_turn_padding_ms": padding_ms,
    }
    print(f"[words-wait] {json.dumps(measured)}")
    assert padding_ms == 1920, measured
    assert audio_s >= spoken_s + padding_ms / 1000, measured
    assert all(term > 0 for term in terms.values()), measured
    assert words_ms == round(sum(terms.values())), measured
    # The reload carrier waits for the same thing, and at e481663 guessed 240000 too.
    reload_ms = cast(int, vars(reload_carrier)["_WORDS_BACK_WITHIN_MS"])
    assert reload_ms == round(sum(terms.values())), {"reload_words_wait_ms": reload_ms}
    waits = [
        ast.unparse(keyword.value)
        for call in ast.walk(
            ast.parse(Path(reload_carrier.__file__).read_text("utf-8"))
        )
        if isinstance(call, ast.Call)
        for keyword in call.keywords
        if keyword.arg == "timeout_ms" and "WORDS_BACK" in ast.unparse(keyword.value)
    ]
    assert waits == ["_WORDS_BACK_WITHIN_MS"] * 2, waits


def test_the_wait_for_a_barrier_is_no_longer_than_its_seam_is_armed() -> None:
    """Past the ACK seam's deadline no `held` can follow: waiting on is 30 s of nothing.

    Reddening value: a held wait above the ACK seam's deadline (at 91d5cea: 60 > 30).
    """
    ack = _armed_for("_ACK_SEAM")
    held_waits = [
        _seconds(keyword)
        for call in ast.walk(_exercise())
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "wait_for_held"
        for keyword in call.keywords
        if keyword.arg == "within_s"
    ]
    print(f"[seam-budget] ack_deadline_s={ack} held_waits_s={held_waits}")
    assert len(held_waits) == 2
    assert ack <= SEAM_DEADLINES_S["hold_before_intake_ack"]
    assert all(wait <= ack for wait in held_waits), (held_waits, ack)


class _Page:
    """What `_what_the_page_sent` reads of a page: its sent messages and transport."""

    def __init__(self) -> None:
        self.sent: list[dict[str, object]] = [
            {"type": "audio_turn", "phase": "begin", "turn_id": "u", "__observedAt": 1},
            {"type": "ping", "__observedAt": 2},
            {"type": "audio_turn", "phase": "end", "turn_id": "u", "__observedAt": 3},
            {"type": "audio_turn", "phase": "end", "turn_id": "v", "__observedAt": 4},
        ]

    def evaluate(self, script: str) -> object:
        if "__voiceSent" in script:
            return self.sent
        assert "connectionState" in script, script
        assert "readyState" in script, script
        return {"peer": {"connection": "failed"}, "channel": "closed"}


def test_the_void_for_an_unreached_ack_barrier_says_what_the_page_sent() -> None:
    """Run 6 could not say whether the page ever sent U's end.

    Reddening values: the void's evidence without a `page` entry; U's sent phases
    missing from it, or another turn's counted as U's.
    """
    voids = [
        call
        for call in ast.walk(_exercise())
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "void_carrier"
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == "U's ACK barrier was never reached in a worker"
    ]
    assert len(voids) == 1
    evidence = ast.unparse(voids[0].args[1])
    assert "'page': _what_the_page_sent(page, turn)" in evidence, evidence

    read = vars(carrier)["_what_the_page_sent"](_Page(), "u")
    assert [message["phase"] for message in read["sent_for_u"]] == ["begin", "end"]
    assert read["sent_total"] == 4
    assert read["transport"] == {"peer": {"connection": "failed"}, "channel": "closed"}


def _log(path: Path, *records: Mapping[str, object]) -> int:
    """Append `records` to a server log, as the server writes them; its size after."""
    with path.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    return path.stat().st_size


def _expiry(seam: str) -> dict[str, object]:
    return {
        "event.name": "test_seam",
        "operation": seam,
        "outcome": "released_by_timeout",
    }


def test_a_seam_expiry_is_judged_by_which_side_of_the_observation_it_fell(
    tmp_path: Path,
) -> None:
    """R4ft6c item 10. Reddening values: an expiry after the observation among those
    inside it (a void over whatever the observation earned), or one inside it lost."""
    log = tmp_path / "server.log"
    since = _log(log, _expiry("an_earlier_carriers"))
    held = {
        "event.name": "test_seam",
        "operation": "hold_before_decode",
        "outcome": "held",
    }
    observed_to = _log(log, held, _expiry("hold_before_intake_ack"))
    _log(log, _expiry("hold_before_canonical_commit"), held)

    inside, after = seams_let_go_at_their_deadline(log, since, observed_to)

    assert [record["operation"] for record in inside] == ["hold_before_intake_ack"]
    assert [record["operation"] for record in after] == ["hold_before_canonical_commit"]


@pytest.mark.parametrize(
    "words_failed", [True, False], ids=["a-red-stays-red", "nothing-else-wrong-voids"]
)
def test_a_seam_that_expires_under_an_unanswered_cleanup_release_voids_no_red(
    refusing_server: str, tmp_path: Path, words_failed: bool
) -> None:
    """R4ft6c item 10, the sequence Astra named: the words wait ends near the reply
    seam's deadline (failed, or not); the cleanup release is not answered; the seam
    expires while that is waited out; then the carrier judges, in its own order
    (`_exercise_dead_worker_return`: seams, the words failure, ..., `judge()` last).

    Observation window: a server log written in that order, the carrier's judgement
    run once over it. Positive witness: the expiry is in the log, after the
    observation, and is kept. Reddening value (`a-red-stays-red`): a VOID ("a seam
    let go at its deadline") where the words failure was earned, as when the judged
    slice ends after cleanup. `nothing-else-wrong-voids`: the unanswered release
    still voids, last. Mutation: the slice judged to the log's end -> RED."""
    log = tmp_path / "server.log"
    since = _log(log)
    cleanup = CleanupReleases(refusing_server)
    words_failure = (
        AssertionError("U's recognised words were never shown back after the return")
        if words_failed
        else None
    )
    witness: dict[str, object] = {}

    # The carrier's `finally`: observation ends, then cleanup.
    observed_to = _log(log, {"event.name": "voice.turn", "outcome": "success"})
    cleanup.release("hold_before_canonical_commit", session_id="s")
    _log(log, _expiry("hold_before_canonical_commit"))

    def judgement() -> None:
        expired, expired_in_cleanup = seams_let_go_at_their_deadline(
            log, since, observed_to
        )
        witness["seams_expired_in_cleanup"] = expired_in_cleanup
        if expired:
            declare_void(
                "precondition",
                "a seam let go at its deadline",
                {"expired": expired},
                pending={},
                explains={},
                node="carrier",
                record_dir=tmp_path,
            )
        if words_failure is not None:
            raise words_failure
        cleanup.judge()

    if words_failed:
        with pytest.raises(AssertionError, match="never shown back") as red:
            judgement()
        assert declaration_of(red.value) is None
    else:
        with pytest.raises(pytest.fail.Exception) as void:
            judgement()
        declaration = declaration_of(void.value)
        assert declaration is not None
        assert declaration.reason == "a seam's release was never answered"
    assert len(cleanup.unanswered) == 1
    assert witness["seams_expired_in_cleanup"] == [
        _expiry("hold_before_canonical_commit")
    ]


def test_the_carrier_judges_its_seams_on_what_it_observed_not_on_its_cleanup() -> None:
    """R4ft6c item 10, the carrier as written: the judged slice ends where the last
    `finally` begins (before any cleanup release), and the seam void and the words
    failure are judged in that order on it.

    Reddening values: `observed_to` not the first thing the cleanup `finally` reads;
    the seams judged on another slice; the words failure raised before the void."""
    function = _exercise()
    last_try = [node for node in function.body if isinstance(node, ast.Try)][-1]
    first = ast.unparse(last_try.finalbody[0])
    releases_at = min(
        call.lineno
        for statement in last_try.finalbody
        for call in ast.walk(statement)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "release"
    )
    judged = [
        ast.unparse(call)
        for call in ast.walk(function)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "seams_let_go_at_their_deadline"
    ]
    void_at = [
        node.lineno
        for node in function.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "expired"
    ]
    raised_at = [
        node.lineno
        for node in ast.walk(function)
        if isinstance(node, ast.Raise) and ast.unparse(node) == "raise words_failure"
    ]
    measured = {
        "first_in_finally": first,
        "first_at": last_try.finalbody[0].lineno,
        "releases_at": releases_at,
        "judged": judged,
        "void_at": void_at,
        "raised_at": raised_at,
    }
    print(f"[seam-judgement] {measured}")
    assert first == "observed_to = log.stat().st_size", measured
    assert last_try.finalbody[0].lineno < releases_at, measured
    assert judged == [
        "seams_let_go_at_their_deadline(log, start_offset, observed_to)"
    ], measured
    assert len(void_at) == 1, measured
    assert len(raised_at) == 1, measured
    assert void_at[0] < raised_at[0], measured
    assert "end_offset" not in ast.unparse(function), "a slice ending after cleanup"


#: Addendum 1 item 9. Carriers whose seam-expiry judgement ends where their cleanup
#: release is sent (AC-5's pattern), with the offset each slice starts at.
_CUT_BEFORE_CLEANUP: Final = {
    "test_a_dead_worker_never_leaves_my_message_pending_for_thirty_seconds.py": "start_offset",
    "test_a_returning_replacement_that_fails_does_not_lose_my_answer.py": "start_offset",
    "test_a_connected_replacement_that_fails_to_start_leaves_my_conversation_live.py": "arm_offset",
    "test_a_worker_killed_during_connection_setup_does_not_take_my_live_conversation.py": "start_offset",
}
_RELEASED_IN_THE_TRY: Final = (
    "the seam is released by `drive_seam` inside the `try` on the only path that "
    "reaches the judgement; the `finally` release runs only on a path that raises"
)
_A_STEP_OF_THE_STIMULUS: Final = (
    "the release is a step of the stimulus and what is judged is observed behind "
    "it: a seam still armed past it is inside the observation, and voids"
)
#: Every other judgement of `released_by_timeout` in the e2e lane, and why its slice
#: may run past a release.
_JUDGED_PAST_A_RELEASE: Final = {
    "test_my_answer_waiting_behind_another_conversations_slow_voice_keeps_its_voice.py": (
        "explicit releases are steps of the stimulus; exact-incarnation seam expiry "
        "and owned-worker claim lapse hard-fail on the pre-finally observation "
        "snapshot, while cleanup diagnostics do not decide the target or void it"
    ),
    "test_my_written_answer_reaches_me_whole_after_its_worker_dies_storing_it.py": _RELEASED_IN_THE_TRY,
    "test_my_accepted_messages_are_answered_after_their_worker_dies_with_me_away.py": _RELEASED_IN_THE_TRY,
    "test_a_reload_never_restarts_the_thirty_seconds_my_message_was_promised.py": _RELEASED_IN_THE_TRY,
    "test_my_new_conversation_survives_its_worker_dying_before_my_first_message.py": _A_STEP_OF_THE_STIMULUS,
    "test_my_recording_survives_a_worker_killed_around_its_durable_ack.py": _A_STEP_OF_THE_STIMULUS,
    "test_hiding_while_my_reconnection_is_promoted_keeps_my_answer.py": _A_STEP_OF_THE_STIMULUS,
    "test_my_return_is_shown_the_answer_my_hidden_page_owed.py": _A_STEP_OF_THE_STIMULUS,
    "test_my_return_never_answers_again_what_my_hidden_page_answered.py": _A_STEP_OF_THE_STIMULUS,
    "test_a_third_device_takes_over_while_two_answers_finish.py": _A_STEP_OF_THE_STIMULUS,
    "test_my_answer_survives_the_worker_under_my_conversation_being_killed.py": (
        "judges the original worker's barrier on a cursor snapshot taken before the "
        "stimulus releases it; nothing after the release is judged"
    ),
    "test_a_marked_push_outlives_the_worker_that_published_its_answer.py": (
        "a diagnosis in a failure message, over a slice that ends before the wait "
        "it explains; it voids nothing"
    ),
}


def _calls(tree: ast.AST, name: str) -> list[ast.Call]:
    return [
        call
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == name
    ]


def _judges_expiry_itself(tree: ast.AST) -> bool:
    """Whether code here compares against `released_by_timeout` (docstrings aside)."""
    return any(
        isinstance(node, ast.Constant) and node.value == "released_by_timeout"
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize("name", sorted(_CUT_BEFORE_CLEANUP))
def test_a_swept_carrier_judges_seam_expiry_up_to_where_its_cleanup_release_is_sent(
    name: str,
) -> None:
    """Addendum 1 item 9: no swept carrier judges seam expiry past its observation.

    A cleanup release nobody answers is waited `_REQUEST_TIMEOUT_S`; a seam that
    expires meanwhile is in the log before the carrier judges. Read into the judged
    slice it voids ("a seam let go at its deadline") the red the observation earned.

    Reddening values, per carrier as written: no `observed_to` read in the `finally`
    ahead of its cleanup release; the seams judged on another slice than
    `(log, <start>, observed_to)`; a judgement of `released_by_timeout` of the
    carrier's own beside it (at e481663, three of these four: `_named(window, ...)`
    over a slice ending after the release); the later expiries not kept as witness.
    """
    tree = ast.parse((_E2E / name).read_text(encoding="utf-8"))
    finals = [
        attempt.finalbody
        for attempt in ast.walk(tree)
        if isinstance(attempt, ast.Try)
        and any(
            ast.unparse(statement) == "observed_to = log.stat().st_size"
            for statement in attempt.finalbody
        )
    ]
    judged = [
        ast.unparse(call) for call in _calls(tree, "seams_let_go_at_their_deadline")
    ]
    measured: dict[str, object] = {"judged": judged, "cut_in_finallys": len(finals)}
    assert len(finals) == 1, measured
    (final,) = finals
    cut_at = next(
        statement.lineno
        for statement in final
        if ast.unparse(statement) == "observed_to = log.stat().st_size"
    )
    releases_at = [
        call.lineno
        for statement in final
        for call in ast.walk(statement)
        if isinstance(call, ast.Call) and _releases_a_seam_through_cleanup(call)
    ]
    measured |= {"cut_at": cut_at, "releases_at": releases_at}
    print(f"[expiry-cut] {name}: {measured}")
    assert releases_at, measured
    assert cut_at < min(releases_at), measured
    assert judged == [
        f"seams_let_go_at_their_deadline(log, {_CUT_BEFORE_CLEANUP[name]}, observed_to)"
    ], measured
    assert not _judges_expiry_itself(tree), "a judgement of its own beside the cut one"
    assert "seams_expired_in_cleanup" in ast.unparse(tree), (
        "later expiries not witnessed"
    )


def _releases_a_seam_through_cleanup(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "release"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "cleanup"
    )


def test_every_judgement_of_a_seam_expiry_in_the_e2e_lane_is_accounted_for() -> None:
    """Addendum 1 item 9, the audit as a contract: each carrier that judges
    `released_by_timeout` either cuts its slice before cleanup or is listed with why
    its slice may run past a release.

    Reddening values: a carrier judging expiry on a slice of its own that is not
    listed (a new one, or one of the three changed here reverted), or a listed
    carrier that no longer judges it.
    """
    cut: set[str] = set()
    own: set[str] = set()
    for path in sorted(_E2E.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if _calls(tree, "seams_let_go_at_their_deadline"):
            cut.add(path.name)
        if _judges_expiry_itself(tree):
            own.add(path.name)
    print(f"[expiry-audit] cut={sorted(cut)} own={sorted(own)}")
    assert cut == set(_CUT_BEFORE_CLEANUP), cut ^ set(_CUT_BEFORE_CLEANUP)
    assert own == set(_JUDGED_PAST_A_RELEASE), own ^ set(_JUDGED_PAST_A_RELEASE)
    assert all(why.strip() for why in _JUDGED_PAST_A_RELEASE.values())
