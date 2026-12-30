"""The dom lane's library: what its tests drive, and what its fixtures build.

Split out of `conftest.py` because a conftest is a pytest plugin file, not a
module to import from. There is no `__init__.py` under `tests/` and `importmode`
is left at `prepend`, so a conftest that test files also import is loaded twice:
once as the anonymous `conftest` plugin pytest runs the fixtures from, and once
as `tests.suites.dom.conftest` for the importers. Two module objects, one file —
and which copy of a module-level value gets read is then decided by which of the
two the reader happened to be compiled against.

Nothing auto-imports this file, so it is only ever `tests.suites.dom.harness`:
one identity by construction, for the 49 test modules and for the conftest
alike, which reaches it by the same dotted path they do.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import warnings
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import BrowserContext, Page, Route
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

HERE = Path(__file__).resolve().parent

# Where `AppHarness.screenshot` leaves its images. Under the repo's own scratch
# directory so they are ignored by git and survive the container exiting.
SHOTS = HERE.parents[2] / ".local" / "shots"

# `localhost` is a secure context without a certificate, so `getUserMedia` and
# `sessionStorage` behave as they do in production. Nothing listens on it — the
# route below answers every request — but the origin has to be trustworthy or
# `navigator.mediaDevices` is simply absent and `connect()` fails on a browser
# rule rather than on anything this suite is testing.
ORIGIN = "http://localhost/"

# Pins the AudioWorklet capture producer, as an init script before the client
# loads (`app.js` reads it once). Only for tests about that mechanism: every
# other test runs Chromium's default, the track-processor producer.
PIN_WORKLET_CAPTURE = "window.__therapyCaptureBackend = 'worklet';"

CAPTURE_KINDS = ("mstp", "worklet")

MSTP_WITH_WORKLET_TWIN = pytest.mark.mstp(worklet_twin=True)
CAPTURE_KIND_PARAMS = (pytest.param("mstp", marks=MSTP_WITH_WORKLET_TWIN), "worklet")
# The producer of the lane being run, for a node whose behaviour is the same on both.
LANE_CAPTURE_KIND = "worklet" if os.getenv("THERAPY_DOM_CAPTURE_WORKLET") else "mstp"
WORKLET_ONLY = pytest.mark.skipif(
    LANE_CAPTURE_KIND != "worklet", reason="requires the render worklet pin (THERAPY_DOM_CAPTURE_WORKLET=1)"
)


# A few turns of the page's real event loop: a message channel is not one of the
# timers a fake clock holds.
_REAL_TURNS = """async () => {
    for (let turn = 0; turn < 4; turn += 1) {
        await new Promise((resolve) => {
            const { port1, port2 } = new MessageChannel();
            port1.onmessage = () => { port1.close(); resolve(); };
            port2.postMessage(0);
        });
    }
}"""
_RECOVERY = """() => ({
    state: Transport.state, facts: Transport.facts, attempts: Reconnect.attempts,
    recovering: Reconnect.recovering, attempt: connectionAttempt?.stage ?? null,
})"""


def registered_here(target: Page | BrowserContext, account_id: str = "") -> None:
    """A device that already unlocks with its own fingerprint or face registration."""
    target.add_init_script(
        "try { localStorage.setItem('therapy.lock.device.' + "
        + json.dumps(account_id) + ", 'cmVnaXN0ZXJlZC1oZXJl'); } catch (_) { /* no storage here */ }"
    )


def as_replayed(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    """A turn sent again once its recording is over: only its begin's `live` differs."""
    return [{**m, "live": False} if m.get("phase") == "begin" else m for m in messages]


def use_capture_kind(app: AppHarness, kind: str) -> None:
    """Reopen the client on the named capture producer, then prove it is in use."""
    if kind == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
        app.reopen()
    assert app.page.evaluate("() => window.__therapyCaptureKind") == kind


# What each endpoint returns unless a test says otherwise. These are the
# smallest responses that let the client reach a live conversation: no resumable
# session, no TURN relay, an answer with no history.
DEFAULT_API: dict[str, dict[str, object]] = {
    "/api/resumable": {"session_id": None},
    "/api/ice-config": {"port": 3478, "username": "test", "credential": "test"},
    "/api/offer": {
        "pc_id": "test-pc",
        "sdp": "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=-\r\n",
        "type": "answer",
        # The real answer always names the conversation it opened, and the
        # client uses that name to tell a reconnection apart from a switch to a
        # different conversation. Leaving it out made every reconnect look like
        # a switch, which blanks the transcript.
        "session_id": "test-session",
        "turns": [],
        "resumed": False,
    },
    "/api/timezone": {"timezone": "UTC", "suggested": None},
    # Someone who has answered, so the questions of the first opening stay away.
    "/api/profile": {
        "name": "Ana", "birthday": "1990-05-17", "celebrate": True, "timezone": "UTC", "birthday_week": None,
    },
    "/api/proactivity/topics/suppressed": {"topics": []},
    "/api/telemetry/client": {"accepted": 0},
}


def wait_for_client(page: Page) -> None:
    """Wait until `app.js` has finished its top-level run.

    It binds its listeners at the end of a long one, so a test that starts
    before `startConversation` exists fails on the wrong thing entirely.
    """
    page.wait_for_function("() => typeof startConversation === 'function'")


# The known crash signature, seen at page load rather than deep in a journey.
# Measured in the OrbStack container over ~200 loads of the full client: ~15% of
# them died during `goto`, scattered rather than clustered, with the browser's
# own stderr reporting `Network service crashed or was terminated, restarting
# service.` It was not `/dev/shm` (4 GiB there, and `--disable-dev-shm-usage`
# changed nothing), not memory (105 MiB idle, no upward drift across runs), not
# the sandbox, not service workers, and not route interception — a plain HTTP
# server serving the same bytes crashed at the same rate. A page with no
# subresources never crashed once.
#
# This lane left that container on 2026-08-07 (`84bb404`, `6677b73`) and has
# measured 0 crashed loads in 672 host loads since. The signature is still
# matched, because matching it is what lets a crash be *named* rather than
# reported as an opaque Playwright error — but on the host it names a client
# defect, not the weather, and everything below is arranged around that.
_CRASH_SIGNATURES = ("page crashed", "target crashed", "net::err_aborted")

#: How many times an ordinary page open may be attempted. One: no tolerance.
#:
#: This was 4, and the arithmetic that justified 4 was entirely about the
#: container — at a 13% per-open rate, two attempts leave 1.7% of opens crashed
#: and four leave 0.03%. Both numbers are statements about an environment this
#: lane no longer runs in. What survived the move was the mechanism: a renderer
#: could die three times per load and the run would still be green, with a
#: warning.
#:
#: That inverts the risk it was built for. In the container the tolerance hid an
#: *environment* fault, which is what tolerance is for. On the host, where 672
#: ordinary loads produced 0 crashes, a dead renderer is evidence of a client
#: defect — a worklet, an OOM, a GC bug — and it is exactly the *intermittent*
#: kind of defect that a retry is best at hiding and that is most expensive to
#: find late. So an ordinary open gets one attempt and a crash is the answer.
#:
#: The counters below stay. They are now a tripwire rather than a budget: put a
#: browser back in that container and this lane reds at once, at ~7-15%, instead
#: of drifting back into absorbing it.
_OPEN_ATTEMPTS = 1

#: How many attempts a load whose crash this suite caused on purpose may take.
#:
#: Two, and the two are not interchangeable: the first is expected to die,
#: because the caller has just killed the renderer, and the second is the
#: recovery under test — `AppHarness.reopen`'s replacement page inside the
#: surviving context. Measured on the host, this is exactly what it spends,
#: 2 attempts across 2 loads, both recovered.
#:
#: This is the one place a retry still buys anything, and it buys coverage
#: rather than tolerance: without a second attempt there is nothing to assert
#: recovery against. See `test_a_crashed_renderer_is_reopened_not_reported.py`.
_RECOVERY_ATTEMPTS = 2

#: The call site for a load whose crash this suite caused on purpose.
#:
#: The gate below is a statement about the *environment*, and a test that kills
#: a renderer to prove the recovery works is not the environment. Counted with
#: the rest, deliberate coverage would read as a renderer dying on the host —
#: which is the one reading this gate exists to make — and it would fire on
#: every run that exercised the recovery at all.
#:
#: So it gets its own site: still reported, never gated, and named in the report
#: so nobody has to work out why the totals do not add up to the rows.
ON_PURPOSE = "crashed on purpose"

#: How long `renderer_is_dead` waits for a live renderer to say it is alive.
#:
#: A ceiling on a question, not a wait for an event. A live page answers in
#: milliseconds and a page already known to be crashed raises immediately, so
#: this only bounds the gap in between — the moment after the process is gone
#: and before the browser has told Playwright about it, where the question can
#: neither be answered nor refused. Kept short because `crash_the_renderer`
#: spends it repeatedly while waiting for exactly that gap to close.
_CRASH_WITNESS_TIMEOUT_MS = 1_000

#: How long a killed renderer has to be reported as crashed before we give up.
#:
#: Death is not instantaneous from Playwright's side: the process goes at once,
#: but the page keeps answering until the browser notices and marks the target
#: crashed. Measured 2026-08-05, asking immediately is too early — the first
#: run of these tests failed their own precondition at zero wait, which is the
#: precondition doing its job.
_CRASH_REGISTERS_WITHIN_S = 15.0

#: The argv fragment Chromium gives every renderer child, on every platform.
_RENDERER_ARGV = "--type=renderer"


@dataclass
class _CrashCount:
    """What one call site's page opens did, counted so the rate can be read.

    Counting is not bookkeeping here: absorbing a crash silently is how a rising
    rate would stop being visible, and the rate is the only signal that the
    environment has changed.

    **Why four numbers rather than the two this started with.** The first run
    under the retry reported `87/405 (21.5%)` against a band of 7-15%, and that
    single pair could not say whether anything had changed, because it conflated
    two questions that have different answers:

    1. **Per LOAD or per ATTEMPT?** `attempted` counts every try including
       retries; `loads` counts each open once. The band is per load, so
       `crashed_loads / loads` is the only one of the two that may be compared
       with it. A load retried three times contributes 4 to `attempted` and 1 to
       `loads`, which is enough on its own to move 13% to 21%.
    2. **Which call site?** The fixture path builds a **new context and page**
       per attempt, so its retries are independent draws. `AppHarness.reopen()`
       retries `page.goto` on the **same page object**, and a renderer that has
       died may never come back there — in which case its extra attempts are not
       tolerance at all, they are three guaranteed crashes inflating numerator
       and denominator together. Split by site, the two are told apart by
       reading `attempted / loads` against `crashed / crashed_loads`: retries
       that recover leave the second ratio well below the first.

    `escaped` is the number of loads that used every attempt and crashed anyway.
    At an ordinary site, where `_OPEN_ATTEMPTS` is 1, it necessarily equals
    `crashed_loads` — kept because it stops meaning that at `ON_PURPOSE`, where
    a load is *supposed* to crash once and recover, and where a non-zero
    `escaped` means the recovery under test stopped working.
    """

    loads: int = 0
    crashed_loads: int = 0
    attempted: int = 0
    crashed: int = 0
    escaped: int = 0

    def line(self, site: str) -> str:
        """One row of the end-of-session report, safe on an unused site."""
        if not self.loads:
            return f"  {site}: no page opens"
        per_load = self.crashed_loads / self.loads
        per_attempt = self.crashed / self.attempted
        return (
            f"  {site}: {self.crashed_loads}/{self.loads} loads crashed "
            f"({per_load:.1%} — the gated metric); "
            f"{self.crashed}/{self.attempted} attempts ({per_attempt:.1%}); "
            f"{self.escaped} escaped every attempt"
        )


class CrashLedger:
    """What every page open this session did, per call site, in one object.

    Per call site because the two sites recover differently. See `_CrashCount`.

    **Why this is not a module global.** It began as the fix for a double import:
    `conftest.py` was loaded twice, once as the anonymous plugin and once as
    `tests.suites.dom.conftest` for the test files importing from it, so a
    module-global ledger was *two* ledgers and the session gate could only read
    the copy it was compiled against — a crash counted into the other one left
    the gate reading empty and passing a run in which a renderer died
    unattributed, the exact false green the gate exists to prevent. Splitting
    this module out of the conftest removed that duplication at the root.

    It stays a fixture anyway, because the reason outlived the bug: one instance
    handed out at session scope is singular by construction rather than by luck,
    which is also the right ownership under `-n 4 --dist loadfile`, where each
    worker is its own process and must count into its own ledger.
    """

    def __init__(self) -> None:
        self._sites: dict[str, _CrashCount] = {}

    @property
    def sites(self) -> Mapping[str, _CrashCount]:
        """Every site opened so far, for reading; count through `at`."""
        return self._sites

    def at(self, site: str) -> _CrashCount:
        """The counter for `site`, opened on first use there."""
        return self._sites.setdefault(site, _CrashCount())


def through_a_crashing_renderer[T](
    ledger: CrashLedger,
    site: str,
    what: str,
    attempt: Callable[[], T],
    after_a_crash: Callable[[], T] | None = None,
    attempts: int = _OPEN_ATTEMPTS,
) -> T:
    """Do something that navigates, counting any crashed renderer, out loud.

    Every navigation in this lane goes through here so that a crash is counted
    at the site that caused it — counting is the whole point now that the
    default budget is one attempt, because `ledger` is what the session gate
    reads and what would say, immediately, that a browser had been put back
    somewhere that kills renderers.

    Only the crash signature is treated as a crash: a client that throws and a
    selector that never appears raise straight out, because neither is what this
    is measuring.

    **`attempts` is per site, and only `ON_PURPOSE` passes more than one.** An
    ordinary open gets `_OPEN_ATTEMPTS` — one — so a dead renderer reddens the
    test that met it, at the moment it met it. A load whose crash the suite
    caused itself gets `_RECOVERY_ATTEMPTS`, because there the second attempt is
    not tolerance for a failure, it is the recovery being tested.

    **`after_a_crash` is what makes that second attempt mean anything.** A
    retry is only a real second draw if it does not touch the page that just
    died: a crashed renderer does not come back, so calling `goto` on it again
    only confirms the crash. Measured, back when every site retried four times:
    `reopen` crashed on **44 of 72 attempts across 11 loads** — 11 x 4, every
    attempt of every crashed load — and escaped all 11 times, while the fixture
    path, which rebuilds, recovered 40 of its 41. So pass `after_a_crash`
    whenever a repeat of `attempt` would touch the dead page; it is used for
    every attempt after the first.

    `ledger` is the session's one crash ledger, passed rather than reached for
    at module scope so ownership stays with the session fixture (see
    `CrashLedger`); `site` names the
    caller so the counts stay separable; `what` is the phrase the warning reads
    with.
    """
    count_ = ledger.at(site)
    count_.loads += 1
    crashed_here = False
    for remaining in range(attempts - 1, -1, -1):
        count_.attempted += 1
        try:
            return attempt() if not crashed_here else (after_a_crash or attempt)()
        except PlaywrightError as crash:
            if not any(sign in str(crash).lower() for sign in _CRASH_SIGNATURES):
                raise
            count_.crashed += 1
            if not crashed_here:
                count_.crashed_loads += 1
                crashed_here = True
            if not remaining:
                count_.escaped += 1
                raise
            warnings.warn(
                f"the renderer crashed {what}; {remaining} attempt(s) left ({crash})",
                stacklevel=2,
            )
    raise AssertionError("unreachable")  # pragma: no cover


def _process_table() -> dict[int, tuple[int, str]]:
    """`pid -> (ppid, argv)` for every process this test can see.

    Read from `/proc` where there is one and from `ps` where there is not. The
    fallback is not defensive breadth: the lane moved from the container to the
    macOS host on 2026-08-07, and a kill helper that only worked where `/proc`
    exists would have been the thing blocking that move. It kept working across
    it, which is the argument for keeping both paths.
    """
    proc = Path("/proc")
    table: dict[int, tuple[int, str]] = {}
    if not proc.is_dir():
        listing = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,command="],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for line in listing.splitlines():
            fields = line.split(maxsplit=2)
            if len(fields) == 3 and fields[0].isdigit() and fields[1].isdigit():
                table[int(fields[0])] = (int(fields[1]), fields[2])
        return table
    for entry in proc.glob("[0-9]*"):
        try:
            argv = (
                (entry / "cmdline")
                .read_bytes()
                .replace(b"\0", b" ")
                .decode("utf-8", "replace")
            )
            ppid = int((entry / "status").read_text().split("PPid:")[1].split()[0])
        except (OSError, IndexError, ValueError):
            # A process that exited between the glob and the read. Nothing to
            # say about it, and it cannot be the one we are looking for.
            continue
        table[int(entry.name)] = (ppid, argv)
    return table


def _renderer_pids() -> set[int]:
    """Every Chromium renderer **this test started**, and nothing else.

    Descent from our own pid is the point of the filter, not tidiness. In a
    container the browser is the only one there and a bare argv match would do;
    this lane now runs on the developer's own machine, where the same match also
    names the Chrome they have open, and SIGKILLing somebody's browser tabs is
    not something a test suite gets to do. So a renderer qualifies on argv
    **and** ancestry.
    """
    table = _process_table()
    ours = os.getpid()

    def started_by_us(pid: int) -> bool:
        seen: set[int] = set()
        while pid not in seen:
            if pid == ours:
                return True
            seen.add(pid)
            parent = table.get(pid)
            if parent is None:
                return False
            pid = parent[0]
        return False

    return {
        pid
        for pid, (_, argv) in table.items()
        if _RENDERER_ARGV in argv and started_by_us(pid)
    }


def crash_the_renderer(page: Page) -> None:
    """Kill this page's renderer the way the container used to: SIGKILL.

    **Two gentler triggers were tried first and neither reproduces the fault.**
    `chrome://crash` aborts the navigation (`net::ERR_ABORTED`) and leaves the
    renderer in a state Playwright never learns about, so the next `evaluate`
    blocks forever rather than raising. CDP `Page.crash` never answers, so the
    `send` that issues it hangs instead of returning. Killing the process is
    what produces the signatures this lane actually sees — `Target crashed` and
    `Page crashed` — which is the only reason to prefer it.

    This works because the `dom` lane runs pytest and the browser **in the same
    process tree**, so the renderer is a process this test can see and signal.
    Where that tree lives — the macOS host since 2026-08-07, the container
    before it — `_process_table` settles; nothing here depends on it.

    **Every renderer this test started goes, not a chosen one.** Chromium keeps
    a spare renderer ready for the next navigation, so "the page's process" is
    not identifiable from the process table alone — and killing a spare costs
    nothing, because it is by definition holding no page. The lane runs one
    browser with one page open at a time, so the set is small and the page's own
    process is certainly in it. Renderers this test did not start are excluded
    by `_renderer_pids`, which is what keeps this from reaching a developer's
    own browser.

    **The postcondition is enforced here rather than left to the caller.** The
    process dies at once but the page keeps answering until the browser notices
    and marks the target crashed; asking immediately is too early. So this waits
    for the page to report itself dead and fails if it never does — which tells
    a wrong-process kill apart from a slow one instead of leaving a later
    assertion to fail for an unrelated-looking reason.

    `page.on("crash")` is NOT a usable witness here — measured 2026-08-05, it did
    not fire for a SIGKILLed renderer. `renderer_is_dead` asks the renderer a
    question only a live one can answer, which does work.
    """
    doomed = _renderer_pids()
    assert doomed, (
        "found no Chromium renderer descended from this pytest process, so "
        "either the browser is not running in this process tree or the process "
        "table this platform gave us does not name it the way we expect"
    )
    for pid in doomed:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + _CRASH_REGISTERS_WITHIN_S
    while not renderer_is_dead(page):
        assert time.monotonic() < deadline, (
            f"killed every renderer ({sorted(doomed)}) and the page went on "
            f"answering for {_CRASH_REGISTERS_WITHIN_S:g}s, so the crash this "
            f"test needs never happened — nothing after this would be about "
            f"recovery"
        )


def _close_quietly(page: Page) -> None:
    """Detach a page we are finished with, whatever state it is in.

    Closing a crashed page works — measured — but it is not what the caller is
    trying to achieve, so a failure here must not replace the crash being
    recovered from with a different error.
    """
    with suppress(PlaywrightError):
        page.close()


def renderer_is_dead(page: Page) -> bool:
    """Whether this page's renderer is gone, asked of the renderer itself.

    A crashed page still answers for its URL and its title out of the browser
    process, so only something that has to *run* in the renderer can tell the
    difference. `wait_for_function` rather than `evaluate` because it takes a
    timeout: a live page answers it at once, and a page that is neither alive
    nor reporting itself crashed times out instead of hanging the suite.
    """
    try:
        page.wait_for_function("() => true", timeout=_CRASH_WITNESS_TIMEOUT_MS)
    except PlaywrightError as answer:
        return any(sign in str(answer).lower() for sign in _CRASH_SIGNATURES)
    return False


class AppHarness:
    """The whole client, loaded from disk, with the peer under test control.

    `load_ui` puts one module in a blank page, which is right for a module that
    owns its own behaviour. The connection findings are not like that: the stuck
    offline banner is an
    asymmetry *between* `app.js` and `companion.js`, so a test that stubs either
    side cannot observe it. This loads the real `index.html` with the real
    script tags in the real order, which is also what keeps it honest — the
    script list lives in `index.html`, not here, so a module added to the page
    is a module these tests load.
    """

    def __init__(
        self,
        page: Page,
        api: dict[str, dict[str, object]],
        hung: set[str],
        held: dict[str, list[Route]],
        broken: dict[str, int],
        offers: list[str],
        offer_bodies: list[str],
        telemetry_bodies: list[str],
        first_answers: dict[str, dict[str, object]],
        candidate_bodies: list[str],
        replacement_page: Callable[[], Page],
        crash_ledger: CrashLedger,
        console_messages: list[dict[str, object]],
    ) -> None:
        self.page = page
        self.console_messages = console_messages
        self._crash_ledger = crash_ledger
        """The session's one crash ledger, so `reopen` counts where the gate reads.

        Held rather than reached for at module scope so the session fixture stays
        its single owner. See `CrashLedger`.
        """
        self._replacement_page = replacement_page
        """Build a fresh, instrumented, not-yet-navigated page in the same context.

        Only `reopen` needs it, and only when the renderer has died under it. The
        fixture owns page construction — viewport, route handler, init scripts,
        the `pageerror` listener and the `fake_clock` install all have to be in
        place before the first navigation — so this is a callable from there
        rather than a second copy of that knowledge living in the harness.
        """
        self.api = api
        """Per-endpoint response overrides; mutate before an action to steer it."""
        self.first_answers = first_answers
        """One-shot response overrides, consumed on use — see `answer_once`."""
        self.hung = hung
        """Endpoints that are never answered at all — see `hang`."""
        self.held = held
        """Requests taken but not yet answered, by endpoint — see `answer_held`."""
        self.broken = broken
        """Endpoints answered with a failure status — see `break_endpoint`."""
        self.offers = offers
        """Every offer URL the client has posted, in order.

        The query string is where the client says which conversation it wants,
        and that is not observable from anything it renders.
        """
        self._offer_bodies = offer_bodies
        self._telemetry_bodies = telemetry_bodies
        self._candidate_bodies = candidate_bodies

    @property
    def offer_sdps(self) -> list[str]:
        """The SDP of every offer the client has posted, in order.

        Non-trickle: this is the one description the server receives, so the
        candidates in it are exactly the ones that reached the peer — the only
        place a late relay's absence or presence can be observed.
        """
        sdps: list[str] = []
        for body in self._offer_bodies:
            if not body:
                continue
            parsed = cast("dict[str, object]", json.loads(body))
            sdps.append(str(parsed.get("sdp", "")))
        return sdps

    @property
    def trickled_candidates(self) -> list[dict[str, object]]:
        """Every ICE candidate the client trickled to `/api/voice/candidate`.

        Under trickle the relay no longer rides inside the posted offer SDP — it
        arrives on this wire instead — so the one-sided-TURN reachability these
        tests used to read from `offer_sdps` is read from here.
        """
        candidates: list[dict[str, object]] = []
        for body in self._candidate_bodies:
            if not body:
                continue
            parsed = cast("dict[str, object]", json.loads(body))
            candidates.append(parsed)
        return candidates

    @property
    def trickled_relay_candidates(self) -> list[dict[str, object]]:
        """The trickled candidates that name a relay (``typ relay``)."""
        return [
            c
            for c in self.trickled_candidates
            if isinstance(c.get("candidate"), str)
            and "typ relay" in str(c["candidate"])
        ]

    @property
    def telemetry_events(self) -> list[dict[str, object]]:
        """Every finite client telemetry event posted by the page."""
        events: list[dict[str, object]] = []
        for body in self._telemetry_bodies:
            parsed_value = cast(object, json.loads(body))
            if not isinstance(parsed_value, dict):
                continue
            parsed_raw = cast(dict[object, object], parsed_value)
            if not all(isinstance(key, str) for key in parsed_raw):
                continue
            parsed = cast(dict[str, object], parsed_raw)
            raw_events = parsed.get("events")
            if not isinstance(raw_events, list):
                continue
            for event_value in cast(list[object], raw_events):
                if not isinstance(event_value, dict):
                    continue
                event_raw = cast(dict[object, object], event_value)
                if all(isinstance(key, str) for key in event_raw):
                    events.append(cast(dict[str, object], event_raw))
        return events

    def break_endpoint(self, endpoint: str, status: int = 503) -> None:
        """Answer this endpoint with a failure, as an unreachable server does.

        Distinct from `hang`: this one answers, so the client learns straight
        away that the request will not be served. That is our server being down
        rather than the network between us being gone, and the two have
        different things to say to the owner.
        """
        self.broken[endpoint] = status

    def repair_endpoint(self, endpoint: str) -> None:
        """Serve this endpoint properly again, as a server coming back does."""
        self.broken.pop(endpoint, None)

    def answer_once(self, endpoint: str, body: dict[str, object]) -> None:
        """Answer the very next request here with this, then go back to normal.

        A request that succeeds and answers badly is its own kind of failure, and
        the only way to tell a client that retries from one that gives up is to
        let the second try find something different from the first.
        """
        self.first_answers[endpoint] = body

    def refuse_microphone(self, name: str) -> None:
        """Fail the next capture the way a browser refusing one does.

        The name carries the whole difference: `NotAllowedError` is a permission
        the owner has to grant, `NotReadableError` is a device something else is
        already holding, and those are two different remedies.
        """
        self.page.evaluate("(name) => { window.__micRefusal = name; }", name)

    def allow_microphone(self) -> None:
        """Stop refusing, as granting the permission would."""
        self.page.evaluate("() => { window.__micRefusal = null; }")

    def show_debug_notices(self) -> None:
        """Turn Debug notices on, so voice notices are drawn in words, not as a cue on the mic."""
        self.page.evaluate("() => setVoiceDebugNotices(true)")

    def type_message(self, text: str) -> None:
        """Say something the way the owner does: open the field, type, send.

        Through the dock rather than by dispatching its event, because whether
        the composer is reachable at all is part of what these tests assert.
        """
        self.page.locator("#text-toggle").click()
        self.page.locator("#text").fill(text)
        self.page.locator("#text").press("Enter")

    def hang(self, endpoint: str) -> None:
        """Accept the request and never answer it.

        A hung endpoint is the input for every "how long does the client wait"
        test, and it is none of the other failures: nothing arrives, nothing
        raises, and only the client's own budget can end it.
        """
        self.hung.add(endpoint)

    def answer_held(self, endpoint: str, body: dict[str, object]) -> None:
        """Answer a request `hang` is holding, as a slow server eventually does.

        The other half of `hang`, and the only way to say *when* an answer
        lands. A request that is merely slow arrives in the middle of whatever
        the owner did while they were waiting, and a client that assumed
        nothing happened in between is wrong in ways no test with an immediate
        server can see — it renders the answer to a question the owner has
        already moved on from.
        """
        waiting = self.held.pop(endpoint, [])
        assert waiting, f"nothing was waiting on an answer from {endpoint}"
        # Not hung any more: what comes after this is a server behaving.
        self.hung.discard(endpoint)
        for route in waiting:
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(body),
            )

    def fast_forward(self, seconds: float) -> None:
        """Advance the page's clock, firing whatever was due in between.

        Only meaningful under `@pytest.mark.fake_clock`; without it the page
        keeps real time and this is a no-op wait that would make a test both
        slow and flaky.
        """
        self.page.clock.fast_forward(int(seconds * 1000))

    def screenshot(self, name: str, selector: str | None = None) -> Path:
        """Photograph the app as it stands, for looking at rather than asserting on.

        Assertions say a value was wrong; they cannot say the banner covered the
        composer or that the copy overflowed its box. This is how a failure gets
        looked at instead of only being read about.

        The workspace scrolls inside its own box (``.workspace`` is the scroller,
        the body is not), so a full-page shot reaches only the first screenful:
        a below-the-fold card is photographed as if it were not there. Pass
        ``selector`` to scroll that element into view and frame it, so the shot
        shows the feature under test rather than the top of the panel above it.
        The selector should name one card or block: an element taller than the
        viewport cannot be captured whole while a scrolling ancestor clips it, so
        frame the specific feature, not the whole scrolling panel.
        """
        shot = SHOTS / f"{os.getpid()}-{name}.png"
        shot.parent.mkdir(parents=True, exist_ok=True)
        if selector is None:
            self.page.screenshot(path=str(shot), full_page=True)
        else:
            target = self.page.locator(selector)
            target.scroll_into_view_if_needed()
            target.screenshot(path=str(shot))
        return shot

    def restore_environment(self) -> None:
        """Undo every injected failure, so the next one is the only one in play.

        The injections live in this fixture rather than in the page, so a reopen
        leaves them standing: a server broken to produce one failure is still
        broken for the next, which then reproduces the first failure under the
        second one's name.
        """
        self.broken.clear()
        self.hung.clear()
        self.first_answers.clear()
        self.allow_microphone()
        self.go_offline(False)

    def let_attempts_run(self, seconds: float) -> None:
        """Let `seconds` of trying pass, a second at a time.

        Stepped rather than jumped, and that is load-bearing: one leap fires a
        pause's end and the deadline of the attempt it starts together, so the app
        under test never tries at all. Between steps an attempt gets real time for
        what is not a timer: its offer, its peer.
        """
        for _ in range(int(seconds)):
            self.fast_forward(1)
            self.page.evaluate(_REAL_TURNS)

    def exhaust_recovery(self) -> None:
        """Let every attempt fail until the app speaks of the outage.

        It goes on trying after that; what this reaches is the banner.
        """
        repair = self.page.evaluate("() => window.Reconnect.SERVER_REPAIR_MS") / 1000
        for _ in range(2 * int(repair)):
            if self.transport == "failed":
                return
            self.let_attempts_run(1)
        raise AssertionError(f"the outage was never told: {self.page.evaluate(_RECOVERY)}")

    def let_the_tries_run_out(self, *, within: int = 400) -> int:
        """Let a waiting voice message's tries fail until its owner is told; the seconds it took.

        A connection the app makes for it comes up, and is as silent about it as the last.
        """
        peers = self.page.evaluate("() => window.__rtc.peers.length")
        for passed in range(within):
            if self.page.locator(
                "#chat [data-voice-retryable] button, #chat [data-voice-undelivered] button"
            ).count():
                return passed
            self.let_attempts_run(1)
            if self.page.evaluate("() => window.__rtc.peers.length") > peers:
                self.await_connection_attempt()
                self.open_channel()
                self.drive("connected")
                peers = self.page.evaluate("() => window.__rtc.peers.length")
        raise AssertionError(f"nobody was told in {within} s: {self.page.locator('#chat').inner_text()}")

    def start_conversation(self, *, microphone_delivers: bool = True) -> None:
        """Take the client from idle to a live conversation, and wait for it.

        Returning before `connect()` resolves would leave the peer half-built,
        and the first `drive()` would then race the code that assigns the
        handlers it fires.
        """
        self.page.evaluate("async () => { await startConversation(); await startVoiceInput(); }")
        self.page.wait_for_function("() => window.__rtc.latest() !== null")
        self.page.wait_for_function(
            "() => document.getElementById('controls').hidden === false",
        )
        # A press before the microphone's first sound waits for it and owns nothing said meanwhile,
        # so a test that presses next would pass or fail by the speed of the machine. A test that
        # starves the microphone goes on without it.
        if not microphone_delivers:
            return
        with suppress(PlaywrightTimeoutError):
            self.page.wait_for_function(
                "() => typeof voiceCaptureWasLive === 'undefined' || voiceCaptureWasLive || !micTrack",
                timeout=2_000,
            )

    def begin_conversation(self) -> None:
        """Start connecting and return, without waiting for it to succeed.

        `start_conversation` waits for a live conversation, which a test about
        failing to reach one never gets. The rejection handler is the one every
        real call site attaches, so an attempt that fails is reported rather
        than surfacing as an unhandled rejection.
        """
        self.page.evaluate(
            "() => { startConversation().catch(observeConnectionRejection); }",
        )
        self.page.wait_for_function("() => window.__rtc.latest() !== null")

    def attempt_conversation(self) -> None:
        """Try to start one, and wait for the attempt to end however it ends.

        `begin_conversation` waits for a peer, which a failure earlier than the
        peer never produces — a refused microphone is exactly that failure, and
        waiting for a peer that is never built would fail on the clock instead
        of on the finding.
        """
        self.page.evaluate(
            """() => {
                window.__attemptSettled = false;
                startConversation()
                    .catch(observeConnectionRejection)
                    .finally(() => { window.__attemptSettled = true; });
            }""",
        )
        self.page.wait_for_function("() => window.__attemptSettled === true")

    def drive(self, state: str) -> None:
        """Move the newest peer to `state` and let the handler's work settle."""
        self.page.evaluate("(state) => window.__rtc.drive(state)", state)

    def go_offline(self, offline: bool = True) -> None:
        """The browser's own connectivity signal, which is not the peer's."""
        self.page.evaluate(
            """(offline) => {
                Object.defineProperty(navigator, "onLine", {
                    configurable: true, value: !offline,
                });
                window.dispatchEvent(new Event(offline ? "offline" : "online"));
            }""",
            offline,
        )

    def await_connection_attempt(self) -> None:
        """Wait until the client has settled on the connection it is building.

        Saying something while disconnected starts an attempt, and a second
        message can supersede it with another. Reaching for "the channel" before
        the last of them has built one addresses a peer the client has already
        replaced, and nothing sent on it arrives anywhere.
        """
        self.page.wait_for_function(
            "() => connectionAttempt === null && window.__rtc.channel() !== null",
            timeout=8000,
        )

    def open_channel(self) -> None:
        """Let the data channel finish opening, as a live peer's would."""
        self.page.evaluate("() => window.__rtc.openChannel()")

    def close_channel(self) -> None:
        """Drop the data channel while leaving the peer alone.

        The two fail independently: a peer can stay `connected` with a dead
        channel, which is the shape of an outage the transport has to notice.
        """
        self.page.evaluate("() => window.__rtc.closeChannel()")

    def reopen(self, *, after_a_deliberate_crash: bool = False) -> None:
        """Come back to the app the way returning to it actually does.

        A reload keeps `sessionStorage`; a genuine reopen — new tab, relaunched
        PWA, next morning — does not. That distinction is the whole defect, so
        the harness has to reproduce it rather than paper over it.

        This navigates, so it can meet the renderer crash exactly as the first
        open can, and for a long time it did not say so: the guard was on the
        fixture only, and a test that reopened had a bare `goto` that reported
        an environment crash as its own verdict. Two of the 2026-08-05 failures
        were that and nothing else.

        **Recovering here means a new page, not another `goto`.** Guarding it
        was not enough: the first guard retried `goto` on the same page object,
        and a renderer that has died stays dead, so all four attempts raised the
        same crash — measured at 44 crashed attempts across 11 crashed loads,
        exactly 4 each, escaping every time. The context is what carries
        everything a reopen must preserve (the route handler, the init scripts,
        and the stored conversation the test is checking survives), so a fresh
        page inside it loses nothing the test depends on.

        It also happens to be the more faithful reopen of the two. A new page is
        a new tab, and a new tab has no `sessionStorage` — which is the very
        thing the primary path has to clear by hand to imitate. The primary path
        keeps that `clear()` because it is the shape these tests have always
        passed under; the recovery path does not need it.

        **Recovery is the only thing that still gets a second attempt**, and
        only when the caller says it killed the renderer itself. A reopen that
        meets a crash nobody asked for now fails on the spot, like any other
        navigation in this lane.

        **The dead page has to go before the replacement is built**, and that is
        not tidiness. `page.clock` is the *context's* clock — `Page.clock`
        returns `self._browser_context.clock`, and `Clock.install` sends
        `clockInstall` on the context channel — so it is applied to every page
        the context still holds, the corpse included. Leave the corpse attached
        and a `fake_clock` test's replacement page dies at `Clock.install:
        Target crashed` before it has navigated anywhere, on every attempt,
        which is this docstring's own "not an independent draw" failure one
        level up: the retry stopped touching the dead page and the *context*
        went on doing it. Closing it costs nothing the test depends on, because
        the context — routes, init scripts, stored conversation — is untouched.

        Measured rather than argued (`.e2e-tmp/crash-probe4.txt`): with the
        corpse attached `clock.install` raises `Target crashed` while
        `context.new_page()` succeeds; close the corpse and the identical
        `clock.install` succeeds. So the crash takes one renderer, not the
        context, and rebuilding the context — which would hand a reopen test an
        empty app — was never the only way out.

        Pass `after_a_deliberate_crash` when the caller killed the renderer
        itself, so the session's crash band does not count coverage as weather.
        """

        def open_again() -> None:
            self.page.evaluate("() => sessionStorage.clear()")
            self.page.goto(ORIGIN)
            wait_for_client(self.page)

        def open_a_new_one() -> None:
            _close_quietly(self.page)
            self.page = self._replacement_page()
            self.page.goto(ORIGIN)
            wait_for_client(self.page)

        through_a_crashing_renderer(
            self._crash_ledger,
            ON_PURPOSE if after_a_deliberate_crash else "reopen",
            "reopening the client",
            open_again,
            after_a_crash=open_a_new_one,
            attempts=_RECOVERY_ATTEMPTS if after_a_deliberate_crash else _OPEN_ATTEMPTS,
        )

    def hear_reply(self, turn_id: int, session_id: str = "test-session") -> None:
        """The server names the reply its voice is saying, and says that it speaks."""
        self.receive({
            "type": "reply_speaking", "phase": "sounding", "session_id": session_id,
            "id": turn_id, "execution_id": f"reply-{turn_id}",
        })
        self.receive({"type": "presence", "state": "speaking"})

    def receive(self, message: dict[str, object]) -> None:
        """Say something to the client as the server would."""
        self.page.evaluate("(message) => window.__rtc.deliver(message)", message)

    def peer_id(self) -> str:
        """The identifier the client is currently conversing under."""
        return self.page.evaluate("() => peerConnectionId")

    def sent(self) -> list[dict[str, object]]:
        """Every message the client has put on the data channel, parsed.

        The CURRENT channel, which is the current peer's. A test that causes the
        client to reconnect is asking about the wire, not about one peer, and
        wants `sent_on_every_peer` instead — see the note there.
        """
        return self.page.evaluate(
            "() => (window.__rtc.channel()?.sent || []).map((raw) => JSON.parse(raw))",
        )

    def sent_on_every_peer(self) -> list[dict[str, object]]:
        """Every message on every channel of every peer, oldest peer first.

        `sent` reads `peers[peers.length - 1]`, so it moves the moment the client
        builds a new peer, and a closed peer's history stops being visible even
        though it is exactly what happened. Any test that backgrounds the page,
        drops the connection, or otherwise makes the client reconnect is racing
        that reconnect if it reads `sent`: measured on 2026-08-05, the phase list
        for a backgrounded hold read `["begin"]` at the moment the draft rendered
        and `[]` about 100ms later, when the reconnect landed, with no client
        behaviour in between.

        This is also the stronger reading for what such tests assert. A partial
        that is re-sent after reconnecting goes out on the NEW channel, and `sent`
        sees that only if it is called late enough — the same coin flip. Here it
        is always in the list.
        """
        return self.page.evaluate(
            """() => window.__rtc.peers.flatMap(
                (peer) => peer.channels.flatMap((channel) => channel.sent),
            ).map((raw) => JSON.parse(raw))""",
        )

    def write_status(self, text: str, state: str = "") -> None:
        """Put arbitrary copy in the status element, as a translation would.

        The element is a live region for a screen reader. Nothing is allowed to
        read state back out of it, and this is how a test says so.
        """
        self.page.evaluate(
            """([text, state]) => {
                const status = document.getElementById("status");
                status.textContent = text;
                if (state) status.dataset.state = state;
            }""",
            [text, state],
        )

    @property
    def announced(self) -> dict[str, str]:
        """What the live region is telling a screen reader right now.

        Sighted owners read the banner and the presence label; this element is
        the whole of what anyone else is told, so it is worth being able to ask
        what it currently says.
        """
        return self.page.evaluate(
            """() => {
                const status = document.getElementById("status");
                return {
                    text: status.textContent ?? "",
                    state: status.dataset.state ?? "",
                };
            }""",
        )

    @property
    def banner_visible(self) -> bool:
        return not self.page.evaluate(
            "() => document.getElementById('network-banner').hidden",
        )

    @property
    def mic_disabled(self) -> bool:
        return self.page.evaluate("() => document.getElementById('mic').disabled")

    @property
    def microphone_requests(self) -> int:
        """How many times the client has asked the browser to capture audio."""
        return self.page.evaluate("() => window.__micAsks ?? 0")

    @property
    def banner(self) -> dict[str, str] | None:
        """What the outage says it is, or `None` while it is silent."""
        return self.page.evaluate(
            """() => {
                const banner = document.getElementById("network-banner");
                if (banner.hidden) return null;
                return {
                    cause: banner.dataset.cause || "",
                    text: document.getElementById("network-banner-text").textContent,
                };
            }""",
        )

    @property
    def microphone_notice(self) -> dict[str, str] | None:
        """What the card above the mic says, or `None` while the microphone is fine."""
        return self.page.evaluate(
            """() => {
                const cause = document.getElementById("microphone-notice").dataset.cause;
                return cause ? {
                    cause,
                    text: document.getElementById("microphone-notice-text").textContent,
                } : null;
            }""",
        )

    @property
    def banner_actions(self) -> list[str]:
        """The controls the outage is offering, in document order.

        Read beside the copy because for a connection failure the two are one
        answer: naming the cause and offering nothing to do about it is the dead
        end the cause table exists to end.
        """
        return self.page.evaluate(
            """() => [...document.querySelectorAll("#network-banner button")]
                .filter((button) => !button.hidden)
                .map((button) => button.id)""",
        )

    @property
    def transport(self) -> str:
        """The transport machine's current state, named rather than inferred."""
        return self.page.evaluate("() => window.Transport?.state ?? null")

    @property
    def transport_cause(self) -> str | None:
        """Why the transport is where it is, when where it is has a reason."""
        return self.page.evaluate("() => window.Transport?.cause ?? null")

    @property
    def turn(self) -> dict[str, object]:
        """Where the turn in flight has got to, and why if it stopped."""
        return self.page.evaluate(
            """() => window.Turn
                ? { state: window.Turn.state, reason: window.Turn.reason }
                : null""",
        )

    @property
    def presence(self) -> str:
        return self.page.evaluate(
            "() => document.getElementById('presence')?.dataset.presence ?? null",
        )

    @property
    def rendering(self) -> dict[str, object]:
        """Everything the transport is allowed to show, in one snapshot."""
        return self.page.evaluate(
            """() => ({
                banner: document.getElementById("network-banner").hidden
                    ? null
                    : document.getElementById("network-banner-text").textContent,
                presence: document.getElementById("presence")?.dataset.presence ?? null,
                label: document.getElementById("presence-label")?.textContent ?? null,
                mic: document.getElementById("mic").disabled,
                retry: document.getElementById("transport-retry")?.hidden === false,
            })""",
        )
