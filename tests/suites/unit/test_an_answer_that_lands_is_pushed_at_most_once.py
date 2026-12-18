"""An answer that lands gets at most one push attempt, decided by main (C2 §5.4).

The ledger is main's. A conversation reports its landings and its departures, and
main tells it who attends each landing's session. Several triggers can cover one
landing: nobody attending it as it lands, a page shown it that never acks within
T_show, and the backstop when the owner leaves or the peer ends within 30 s of it.
The landing is marked before its send is awaited, so they make one attempt, and a
failed attempt stays the only one (LD18). While an answer is in flight, what the
backstop owes is held, never dropped (R30 A). Asserted on the formatted log line
where the event is the claim.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
import uuid
import zlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import cast

import pytest

from therapy.voice.push import (
    HELD_PUSH_DEADLINE_S,
    NOBODY,
    RECENT_LANDING_PUSH_S,
    T_SHOW_S,
    Attendance,
    Landing,
    PushLedger,
)

_SLOT = "peer-a:0f1e"
_SESSION = uuid.uuid4().hex
_TURN = str(uuid.uuid4())


def _written_by(slot: str, sequence: int) -> int:
    """The stored assistant turn a landing writes unless a test names it: one per
    distinct `(slot, sequence)`, the same for a repeat, as stored turn ids are. On
    `_SLOT`, sequence n writes turn 6 + n (the first, 7)."""
    if slot == _SLOT:
        return 6 + sequence
    return 1_000 + zlib.crc32(f"{slot}:{sequence}".encode())


def _landing(
    slot: str = _SLOT,
    *,
    sequence: int = 1,
    assistant: tuple[int, ...] | None = None,
    turns: tuple[str, ...] = (_TURN,),
    provisional: bool = False,
) -> Landing:
    if assistant is None:
        assistant = (_written_by(slot, sequence),)
    return Landing(
        slot=slot,
        sequence=sequence,
        session_id=_SESSION,
        assistant_turn_ids=assistant,
        turn_ids=turns,
        provisional=provisional,
    )


def _pushes(stream: io.StringIO) -> list[dict[str, object]]:
    records = [
        cast("dict[str, object]", json.loads(line))
        for line in stream.getvalue().splitlines()
    ]
    return [r for r in records if r.get("event.name") == "voice.answer_push"]


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def test_a_landing_hit_by_both_triggers_gets_one_attempt() -> None:
    sends: list[str] = []
    sending = threading.Event()
    release = threading.Event()

    def notify(session_id: str) -> int:
        sends.append(session_id)
        sending.set()
        release.wait(5.0)
        return 1

    async def scenario() -> None:
        ledger = PushLedger(notify)
        # The hidden page's departure is waiting when the answer lands.
        ledger.departing(_SLOT, quiet=False)
        ledger.landed(_landing())
        assert await asyncio.to_thread(sending.wait, 5.0)
        ledger.departed(_SLOT)
        # The peer then closes inside the recent-landing window, mid-send.
        ledger.departing(_SLOT, quiet=True)
        ledger.departed(_SLOT)
        release.set()
        await asyncio.wait_for(ledger.settled(_SLOT), timeout=5.0)

    try:
        asyncio.run(scenario())
    finally:
        release.set()

    print(f"[both-triggers] sends={sends}")
    assert sends == [_SESSION]


def test_a_failed_attempt_is_not_retried_by_a_later_trigger(
    broad_log: io.StringIO,
) -> None:
    sends: list[str] = []

    def notify(session_id: str) -> int:
        sends.append(session_id)
        raise ConnectionError("push service unreachable")

    async def scenario() -> None:
        ledger = PushLedger(notify)
        ledger.departing(_SLOT, quiet=False)
        ledger.landed(_landing())
        ledger.departed(_SLOT)
        await asyncio.wait_for(ledger.settled(_SLOT), timeout=5.0)
        ledger.departing(_SLOT, quiet=True)
        ledger.departed(_SLOT)
        await asyncio.wait_for(ledger.settled(_SLOT), timeout=5.0)

    asyncio.run(scenario())

    outcomes = [(r.get("outcome"), r.get("error.type")) for r in _pushes(broad_log)]
    print(f"[failed-attempt] sends={sends} outcomes={outcomes}")
    assert sends == [_SESSION]
    assert outcomes == [("error", "ConnectionError")]


@pytest.mark.parametrize(
    ("age_s", "quiet", "attempts"),
    [
        pytest.param(RECENT_LANDING_PUSH_S - 1, True, 1, id="recent"),
        pytest.param(RECENT_LANDING_PUSH_S + 1, True, 0, id="stale"),
        # R30 A: held behind the answer in flight, then pushed once the slot goes
        # quiet with that answer never landed (was 0 under R3's quiet guard).
        pytest.param(RECENT_LANDING_PUSH_S - 1, False, 1, id="another_in_flight"),
    ],
)
def test_a_departure_soon_after_a_landing_pushes_it_once(
    age_s: float, quiet: bool, attempts: int
) -> None:
    clock = _Clock()
    sends: list[str] = []

    def notify(session_id: str) -> int:
        sends.append(session_id)
        return 1

    async def scenario() -> None:
        ledger = PushLedger(notify, clock=clock)
        # Landed while the owner watched it arrive: nothing to push yet.
        ledger.landed(_landing())
        await ledger.settled(_SLOT)
        assert sends == []
        clock.now += age_s
        for _trigger in ("owner_left", "peer_closed"):
            ledger.departing(_SLOT, quiet=quiet)
            ledger.departed(_SLOT)
            await asyncio.wait_for(ledger.settled(_SLOT), timeout=5.0)

    asyncio.run(scenario())

    print(f"[backstop] age_s={age_s} quiet={quiet} sends={sends}")
    assert len(sends) == attempts


def test_an_answer_push_names_its_landing_and_its_turns(
    broad_log: io.StringIO,
) -> None:
    covering = (str(uuid.uuid4()), str(uuid.uuid4()))

    async def scenario() -> None:
        ledger = PushLedger(lambda _session_id: 1)
        for landing in (
            _landing("peer-one:aa", assistant=(7,)),
            _landing("peer-two:bb", assistant=(8, 9), turns=covering),
        ):
            ledger.departing(landing.slot, quiet=False)
            ledger.landed(landing)
            ledger.departed(landing.slot)
            await asyncio.wait_for(ledger.settled(landing.slot), timeout=5.0)

    asyncio.run(scenario())

    named = [
        (
            record.get("operation"),
            record.get("outcome"),
            record.get("session_id"),
            record.get("landing_id"),
            record.get("assistant_turn_ids"),
            record.get("turn_ids"),
            record.get("turn_id"),
        )
        for record in _pushes(broad_log)
    ]
    print(f"[push-fields] {named}")
    assert named == [
        ("disconnect", "success", _SESSION, "peer-one:aa:1", "7", _TURN, _TURN),
        (
            "disconnect",
            "success",
            _SESSION,
            "peer-two:bb:1",
            "8,9",
            ",".join(covering),
            None,
        ),
    ]


def test_a_landing_reported_again_takes_nothing_back(broad_log: io.StringIO) -> None:
    """Dedup: an older sequence moves neither the latest landing nor its recency."""
    clock = _Clock()

    async def scenario() -> None:
        ledger = PushLedger(lambda _session_id: 1, clock=clock)
        ledger.landed(_landing(sequence=1))
        ledger.landed(_landing(sequence=2))
        clock.now += RECENT_LANDING_PUSH_S + 1
        ledger.landed(_landing(sequence=2))
        ledger.landed(_landing(sequence=1))
        ledger.departing(_SLOT, quiet=True)
        ledger.departed(_SLOT)
        await asyncio.wait_for(ledger.settled(_SLOT), timeout=5.0)

    asyncio.run(scenario())

    pushed = [record.get("landing_id") for record in _pushes(broad_log)]
    print(f"[dedup] pushed={pushed}")
    assert pushed == [], "a repeat renewed a landing older than the window"


@pytest.mark.parametrize("first", ["event", "scan"])
def test_event_and_scan_cover_each_canonical_answer_once(first: str) -> None:
    """C3 R4 §1: report and durable scan share canonical assistant identity.

    Observation window: both landings and every attempt they start settle within five
    seconds. Whichever source wins, assistant 7 causes one session push, not one per
    source-specific landing id.
    """
    sends: list[str] = []
    event = Landing(
        _SLOT,
        1,
        _SESSION,
        assistant_turn_ids=(7,),
        turn_ids=(_TURN,),
        minted_id="worker:event:1",
    )
    scan = Landing(
        "publication-scan",
        7,
        _SESSION,
        assistant_turn_ids=(7,),
        turn_ids=(_TURN,),
        minted_id="publication:7",
    )

    async def scenario() -> None:
        ledger = PushLedger(lambda session_id: sends.append(session_id) or 1)
        by_name = {"event": event, "scan": scan}
        second = "scan" if first == "event" else "event"
        assert ledger.land(by_name[first], NOBODY)
        assert not ledger.land(by_name[second], NOBODY)
        await asyncio.wait_for(
            asyncio.gather(ledger.settled(event.slot), ledger.settled(scan.slot)),
            timeout=5.0,
        )

    asyncio.run(scenario())

    print(f"[event-scan canonical] first={first} sends={sends}")
    assert sends == [_SESSION]


@pytest.mark.parametrize("outcome", ["success", "failure", "uncertain"])
def test_worker_death_does_not_cancel_or_rearm_a_marked_push(outcome: str) -> None:
    """C3 R4 §2: a main-owned attempt survives its worker and stays final.

    Observation window: the notifier's start is observed within five seconds; worker
    death and repeated scan/report landings happen while it is held; after release all
    ledger tasks settle within five seconds. Success, failure and timeout each make one
    notifier call and no replay makes another.
    """
    sends: list[str] = []
    sending = threading.Event()
    release = threading.Event()
    event = Landing(
        _SLOT,
        1,
        _SESSION,
        assistant_turn_ids=(7,),
        turn_ids=(_TURN,),
        minted_id="worker:event:1",
    )
    scan = Landing(
        "publication-scan",
        7,
        _SESSION,
        assistant_turn_ids=(7,),
        turn_ids=(_TURN,),
        minted_id="publication:7",
    )

    def notify(session_id: str) -> int:
        sends.append(session_id)
        sending.set()
        if not release.wait(5.0):
            raise TimeoutError("test notifier was never released")
        if outcome == "failure":
            raise ConnectionError("push service refused the send")
        if outcome == "uncertain":
            raise TimeoutError("push service outcome is unknown")
        return 1

    async def scenario() -> None:
        ledger = PushLedger(notify)
        assert ledger.land(event, NOBODY)
        assert await asyncio.to_thread(sending.wait, 5.0)
        ledger.peer_terminal(event.slot)
        for _replay in range(3):
            assert not ledger.land(scan, NOBODY)
            assert not ledger.land(event, NOBODY)
        release.set()
        await asyncio.wait_for(
            asyncio.gather(ledger.settled(event.slot), ledger.settled(scan.slot)),
            timeout=5.0,
        )
        for _replay in range(3):
            assert not ledger.land(scan, NOBODY)

    try:
        asyncio.run(scenario())
    finally:
        release.set()

    print(f"[post-dispatch death] outcome={outcome} sends={sends}")
    assert sends == [_SESSION]


_SCAN_SLOT = "publication-scan"


def _scanned(assistant: int, *, turns: tuple[str, ...] = (_TURN,)) -> Landing:
    """Main's own find of stored assistant turn `assistant` (C3 R4 §1)."""
    return Landing(
        _SCAN_SLOT,
        assistant,
        _SESSION,
        assistant_turn_ids=(assistant,),
        turn_ids=turns,
        minted_id=f"{_SCAN_SLOT}:{assistant}",
    )


def test_a_report_after_its_scan_is_acked_through_the_scan_landing(
    broad_log: io.StringIO,
) -> None:
    """C3 R4 §1: the scan landed assistant 7 first and showed it to the page; the
    worker's report of the same answer arrives after, under its own wire id, which is
    the id the page acks. The ack reaches the one landing of 7: nothing is pushed, by
    the show deadline or the backstop, and the report lands nothing of its own.

    Observation window: one loop; the show deadline and a departure run by hand, then
    every attempt settles within five seconds. Reddening value: the report landing
    again (a second record), or the ack `unexpected` and 7 pushed at its deadline."""
    timers = _Timers()
    sends: list[str] = []
    report = _landing(assistant=(7,))

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        assert ledger.land(_scanned(7), _shown_to(_PAGE))
        assert not ledger.land(report, _shown_to(_PAGE))
        ledger.shown(report.landing_id, by=_PAGE)
        timers.advance(T_SHOW_S)
        ledger.departing(_PAGE, quiet=True)
        ledger.departed(_PAGE)
        await _sent(ledger, _SCAN_SLOT, _PAGE)

    asyncio.run(scenario())

    shown = [r.get("outcome") for r in _events(broad_log, "voice.answer_shown")]
    landed = [r.get("landing_id") for r in _events(broad_log, "voice.answer_landed")]
    print(f"[report after scan] sends={sends} shown={shown} landed={landed}")
    assert landed == [f"{_SCAN_SLOT}:7"]
    assert shown == ["shown"]
    assert sends == []


def test_a_scan_landing_keeps_its_persisted_age(broad_log: io.StringIO) -> None:
    """C3 R4 §1: scan discovery never renews a landing's age. Main finds assistant 7
    29 s after it was published, a page watching (legacy, no ack). The page leaves 2 s
    later: the answer landed 31 s ago, past LD6's recent window, so the backstop owes
    it nothing; a fresh age would push it.

    Observation window: a scripted clock; every attempt settles within five seconds.
    Reddening value: 7 pushed at the departure (its age taken from its discovery)."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        assert ledger.land(
            _scanned(7),
            Attendance(legacy=(_PAGE,)),
            age_s=RECENT_LANDING_PUSH_S - 1.0,
        )
        timers.advance(2.0)
        ledger.departing(_PAGE, quiet=True)
        ledger.departed(_PAGE)
        await _sent(ledger, _SCAN_SLOT, _PAGE)

    asyncio.run(scenario())

    print(f"[scan age] sends={sends}")
    assert sends == [], "the scan renewed the landing's age"


def test_t_show_spends_only_the_stored_landings_remaining_age() -> None:
    """A four-second-old landing gets only its remaining one-second show window.

    Observation window: a scripted clock advances 0.9 seconds and then 0.2 seconds;
    the ledger settles after the second advance.
    """
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = PushLedger(
            lambda session_id: sends.append(session_id) or 1,
            clock=timers,
            schedule=timers.schedule,
            show_within_s=5.0,
        )
        landing = _scanned(7)
        assert ledger.land(
            landing,
            Attendance(showing=(_PAGE,)),
            age_s=4.0,
        )
        timers.advance(0.9)
        assert sends == []
        timers.advance(0.2)
        await ledger.settled(landing.slot)

    asyncio.run(scenario())
    print(f"[remaining T_show] sends={sends}")
    assert sends == [_SESSION]


def test_a_negative_stored_age_does_not_extend_t_show() -> None:
    """A clock step ahead of main starts a full T_show window, never a longer one.

    Observation window: the scripted timer advances exactly five seconds, then the
    ledger settles. Reddening value: no send because raw age -2 schedules seven.
    """
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = PushLedger(
            lambda session_id: sends.append(session_id) or 1,
            clock=timers,
            schedule=timers.schedule,
            show_within_s=5.0,
        )
        landing = _scanned(7)
        assert ledger.land(landing, Attendance(showing=(_PAGE,)), age_s=-2.0)
        timers.advance(5.0)
        await ledger.settled(landing.slot)

    asyncio.run(scenario())
    print(f"[negative T_show age] sends={sends}")
    assert sends == [_SESSION], "a negative age extended T_show"


def test_close_waits_for_an_attempt_queued_in_the_same_tick() -> None:
    """Close yields to a queued attempt before collecting and awaiting its task.

    Observation window: one close call with a non-blocking notifier. Reddening value:
    close returns before the notifier is called.
    """
    sends: list[str] = []

    async def scenario() -> None:
        ledger = PushLedger(lambda session_id: sends.append(session_id) or 1)
        assert ledger.land(_landing(), NOBODY)
        await ledger.close(1.0)

    asyncio.run(scenario())
    print(f"[close queued attempt] sends={sends}")
    assert sends == [_SESSION], "close returned before the queued attempt ran"


def test_grouped_turns_split_across_scan_and_report_push_once_per_batch(
    broad_log: io.StringIO,
) -> None:
    """C3 R4 §1: one report groups assistant turns 7 and 8; the scan found 7 first and
    pushed it, nobody attending. The report lands only 8, which owes its own attempt:
    one attempt per qualifying batch, 7 never pushed twice. Overlapping scan pages
    replaying 7 and 8 land nothing more.

    Observation window: one loop; every attempt settles within five seconds.
    Reddening value: an attempt naming 7 twice, or a third attempt from a replay."""
    sends: list[str] = []
    grouped = _landing(assistant=(7, 8), turns=(_TURN, str(uuid.uuid4())))

    async def scenario() -> None:
        ledger = PushLedger(lambda session_id: sends.append(session_id) or 1)
        assert ledger.land(_scanned(7), NOBODY)
        await _sent(ledger, _SCAN_SLOT)
        assert ledger.land(grouped, NOBODY)
        for replay in (_scanned(7), _scanned(8), _scanned(7), grouped):
            assert not ledger.land(replay, NOBODY)
        await _sent(ledger, _SCAN_SLOT, _SLOT)

    asyncio.run(scenario())

    named = [r.get("assistant_turn_ids") for r in _pushes(broad_log)]
    print(f"[grouped across scan and report] sends={sends} named={named}")
    assert named == ["7", "8"]
    assert sends == [_SESSION, _SESSION]


def test_a_repeat_does_not_replace_the_landing_a_departure_pushes(
    broad_log: io.StringIO,
) -> None:
    async def scenario() -> None:
        ledger = PushLedger(lambda _session_id: 1)
        ledger.landed(_landing(sequence=2))
        ledger.landed(_landing(sequence=1))
        ledger.departing(_SLOT, quiet=True)
        ledger.departed(_SLOT)
        await asyncio.wait_for(ledger.settled(_SLOT), timeout=5.0)

    asyncio.run(scenario())

    pushed = [record.get("landing_id") for record in _pushes(broad_log)]
    print(f"[latest] pushed={pushed}")
    assert pushed == [f"{_SLOT}:2"]


def test_one_attempt_covers_every_earlier_landing_of_its_slot(
    broad_log: io.StringIO,
) -> None:
    """The push names the conversation, so an earlier landing owes no second one."""

    async def scenario() -> None:
        ledger = PushLedger(lambda _session_id: 1)
        ledger.landed(_landing(sequence=1))
        ledger.landed(_landing(sequence=2))
        ledger.departing(_SLOT, quiet=True)
        await asyncio.wait_for(ledger.settled(_SLOT), timeout=5.0)
        ledger.landed(_landing(sequence=1))
        ledger.departing(_SLOT, quiet=True)
        ledger.departed(_SLOT)
        ledger.departed(_SLOT)
        await asyncio.wait_for(ledger.settled(_SLOT), timeout=5.0)

    asyncio.run(scenario())

    pushed = [record.get("landing_id") for record in _pushes(broad_log)]
    print(f"[covers] pushed={pushed}")
    assert pushed == [f"{_SLOT}:2"]


def test_a_landing_past_the_attempt_gets_its_own(broad_log: io.StringIO) -> None:
    """Covered means earlier: the guard must not swallow what lands afterwards."""

    async def scenario() -> None:
        ledger = PushLedger(lambda _session_id: 1)
        ledger.departing(_SLOT, quiet=False)
        ledger.landed(_landing(sequence=1))
        await asyncio.wait_for(ledger.settled(_SLOT), timeout=5.0)
        ledger.landed(_landing(sequence=2))
        ledger.departed(_SLOT)
        await asyncio.wait_for(ledger.settled(_SLOT), timeout=5.0)

    asyncio.run(scenario())

    pushed = [record.get("landing_id") for record in _pushes(broad_log)]
    assert pushed == [f"{_SLOT}:1", f"{_SLOT}:2"]


# The attendance rule (S10, §5.4, R30), on a clock and timers run by hand.


@dataclass(eq=False)
class _Handle:
    cancelled: bool = False

    def cancel(self) -> None:
        self.cancelled = True


class _Timers:
    """The ledger's clock and its timers, which run only when a test moves time."""

    def __init__(self) -> None:
        self.now = 1_000.0
        self._due: list[tuple[float, int, Callable[[], None], _Handle]] = []
        self._order = 0

    def __call__(self) -> float:
        return self.now

    def schedule(self, delay_s: float, callback: Callable[[], None]) -> _Handle:
        handle = _Handle()
        self._order += 1
        self._due.append((self.now + delay_s, self._order, callback, handle))
        return handle

    def advance(self, seconds: float) -> None:
        self.now += seconds
        while due := sorted(
            (entry for entry in self._due if entry[0] <= self.now), key=lambda e: e[:2]
        ):
            entry = due[0]
            self._due.remove(entry)
            if not entry[3].cancelled:
                entry[2]()


_PAGE = "page-b"


def _attended_ledger(
    timers: _Timers, sends: list[str], *, fail: bool = False
) -> PushLedger:
    def notify(session_id: str) -> int:
        sends.append(session_id)
        if fail:
            raise ConnectionError("push service unreachable")
        return 1

    return PushLedger(notify, clock=timers, schedule=timers.schedule)


def _shown_to(*slots: str) -> Attendance:
    return Attendance(showing=slots)


async def _sent(ledger: PushLedger, *slots: str) -> None:
    for slot in slots or (_SLOT,):
        await asyncio.wait_for(ledger.settled(slot), timeout=5.0)


def _attendance(kind: str, slot: str) -> Attendance:
    if kind == "legacy":
        return Attendance(legacy=(slot,))
    if kind == "showing":
        return Attendance(showing=(slot,))
    return NOBODY


@pytest.mark.parametrize("binding", ["showing", "legacy"])
def test_the_original_scan_page_can_ack_after_binding_to_its_replacement(
    binding: str,
) -> None:
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), _shown_to("page-a"))
        timers.advance(1.0)
        scan = _scanned(7)
        assert ledger.land(scan, _shown_to("page-a"))
        await _sent(ledger, _SCAN_SLOT)
        timers.advance(0.2)
        assert ledger.land(_landing(), _attendance(binding, "page-b"))
        timers.advance(0.1)
        ledger.shown(scan.landing_id, by="page-a")
        assert any(record.acked for record in ledger.landings(_SLOT))
        ledger.departing("page-a", quiet=True)
        ledger.departing("page-b", quiet=True)
        timers.advance(30.0)
        await _sent(ledger, _SLOT, _SCAN_SLOT, "page-a", "page-b")
        assert sends == [], "a valid ack from the retiring scan page was lost"

    asyncio.run(scenario())


@pytest.mark.parametrize("age_s", [0.0, 20.0], ids=["late-bind", "aged-scan"])
@pytest.mark.parametrize("past_deadline", [False, True])
def test_a_bind_cannot_extend_the_durable_answers_send_budget(
    age_s: float, past_deadline: bool,
) -> None:
    """Binding runs before overdue timer callbacks, as it can on a busy loop."""
    timers = _Timers()
    pushes: list[float] = []

    def notify(_session: str) -> int:
        pushes.append(timers.now)
        return 1

    async def scenario() -> None:
        ledger = PushLedger(
            notify, clock=timers, schedule=timers.schedule, show_within_s=30.0,
        )
        ledger.land(_landing(assistant=(), provisional=True), _shown_to(_PAGE))
        ledger.land(_scanned(7), _shown_to("scan-page"), age_s=age_s)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert pushes == [], "the scan must still be pending before binding"
        durable_at = timers.now - age_s
        timers.now = durable_at + (25.1 if past_deadline else 24.9)
        ledger.land(_landing(), _shown_to("bind-page"))
        timers.advance(0.0 if past_deadline else 0.1)
        await _sent(ledger, _SLOT, _SCAN_SLOT, "scan-page", "bind-page")
        assert pushes == [timers.now], "binding erased the durable send deadline"
        if not past_deadline:
            assert pushes[0] <= durable_at + 25.0
        timers.advance(10.0)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert len(pushes) == 1

    asyncio.run(scenario())


def test_a_long_show_window_at_landing_is_capped_by_the_durable_budget() -> None:
    timers = _Timers()
    pushes: list[float] = []

    def notify(_session: str) -> int:
        pushes.append(timers.now)
        return 1

    async def scenario() -> None:
        ledger = PushLedger(notify, clock=timers, schedule=timers.schedule, show_within_s=30.0)
        durable_at = timers.now - 20.0
        ledger.land(_scanned(7), _shown_to(_PAGE), age_s=20.0)
        timers.advance(4.99)
        await _sent(ledger, _SCAN_SLOT)
        assert pushes == []
        timers.advance(0.01)
        await _sent(ledger, _SCAN_SLOT)
        assert pushes == [durable_at + 25.0]

    asyncio.run(scenario())


@pytest.mark.parametrize("scan", ["nobody", "legacy", "showing"])
@pytest.mark.parametrize("departure", ["none", "owner_left", "quiet", "terminal", "report"])
def test_an_unrelated_parked_note_does_not_defer_a_scans_decision(
    scan: str, departure: str,
) -> None:
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), _shown_to(_PAGE))
        assert ledger.land(_scanned(8), _attendance(scan, "scan-page"))
        await _sent(ledger, _SCAN_SLOT)
        assert sends == ([_SESSION] if scan == "nobody" else [])
        timers.advance(1.0)
        if departure == "report":
            report = _landing("ordinary-worker", assistant=(8,))
            assert not ledger.land(report, _attendance(scan, "scan-page"))
            if scan == "showing":
                ledger.shown(report.landing_id, by="scan-page")
        elif departure == "owner_left":
            ledger.owner_left("scan-page")
            ledger.reported("scan-page", quiet=True)
        elif departure == "quiet":
            ledger.departing("scan-page", quiet=True)
        elif departure == "terminal":
            ledger.peer_terminal("scan-page")
        await _sent(ledger, _SCAN_SLOT, "scan-page")
        if scan != "nobody" and departure in {"owner_left", "quiet", "terminal"}:
            assert sends == [_SESSION], "the scan attendee's departure was lost"
        timers.advance(2.0)
        await _sent(ledger, _SCAN_SLOT, "scan-page")
        expected = scan == "nobody" or departure in {"owner_left", "quiet", "terminal"} or (scan == "showing" and departure != "report")
        assert sends == ([_SESSION] if expected else [])

    asyncio.run(scenario())


@pytest.mark.parametrize("context", ["base", "publisher", "second-note", "cross-session", "scan-departure", "covering-report"])
def test_parked_binding_is_independent_of_scan_order(
    monkeypatch: pytest.MonkeyPatch,
    context: str,
) -> None:
    """Compare verdicts, not identical show delivery, for both landing orders.

    A scan with nobody attending or an expired unacknowledged show is final
    before binding, even if the parked note was watched. Those are different
    histories, not a promise that an already-decided canonical can be reopened.
    """
    from therapy.voice import push

    cases: list[tuple[float, float, str, str, str, bool, bool, bool]] = [
        (bound_at, scan_lead, presentation, departure, binding, scan_nobody, ack, prune)
        for bound_at in (10.0, 33.0)
        for scan_lead in (0.0, 2.0, 4.0)
        for presentation in ("nobody", "legacy", "showing")
        for departure in ("none", "early", "late")
        for binding in ("nobody", "legacy", "showing")
        for scan_nobody in (False, True)
        for ack in (False, True)
        for prune in (False, True)
    ]
    assert len(cases) == 1296
    page = "scan-page" if context == "scan-departure" else "bind-page"

    async def run_all() -> int:
        executed = 0
        for (
            bound_at,
            scan_lead,
            presentation,
            departure,
            binding,
            scan_nobody,
            ack,
            prune,
        ) in cases:
            case = (
                context,
                bound_at,
                scan_lead,
                presentation,
                departure,
                binding,
                scan_nobody,
                ack,
                prune,
            )
            scan_kind = "nobody" if scan_nobody else ("showing" if binding == "nobody" else binding)

            def expected(
                scan_first: bool,
                *,
                bound_at: float = bound_at,
                scan_lead: float = scan_lead,
                presentation: str = presentation,
                departure: str = departure,
                binding: str = binding,
                scan_nobody: bool = scan_nobody,
                ack: bool = ack,
                scan_kind: str = scan_kind,
            ) -> tuple[list[float], bool, bool]:
                # Independent policy oracle, with no ledger flags or timer inspection.
                scanned_at = bound_at - scan_lead
                if scan_first and scan_nobody:
                    return [scanned_at], False, False
                if scan_first and scan_kind == "showing" and scan_lead >= T_SHOW_S:
                    return [scanned_at + T_SHOW_S], False, False
                debt = presentation == "nobody" or departure == "early"
                show = not debt and binding == "showing"
                acknowledged = ack and show
                if debt or (binding == "nobody" and bound_at < 30.0):
                    return [bound_at], False, False
                if context == "scan-departure" and binding != "nobody" and bound_at + 1.0 < 30.0 and not acknowledged:
                    return [bound_at + 1.0], show, acknowledged
                if show and presentation != "legacy" and not acknowledged:
                    return [bound_at + 3.0], show, acknowledged
                return [], show, acknowledged

            async def scenario(
                scan_first: bool,
                *,
                bound_at: float = bound_at,
                scan_lead: float = scan_lead,
                presentation: str = presentation,
                departure: str = departure,
                binding: str = binding,
                ack: bool = ack,
                prune: bool = prune,
                scan_kind: str = scan_kind,
            ) -> tuple[list[float], bool, bool]:
                timers = _Timers()
                pushes: list[float] = []
                bind_shown = False

                def notify(_session: str) -> int:
                    pushes.append(timers.now - 1000.0)
                    return 1

                ledger = PushLedger(notify, clock=timers, schedule=timers.schedule)
                scan = replace(_scanned(7), slot=_SLOT) if context == "publisher" else _scanned(7)
                scan_attendance = _attendance(scan_kind, page if context == "scan-departure" else "scan-page")
                bind_attendance = _attendance(binding, page)
                ledger.land(_landing(assistant=(), provisional=True), _attendance(presentation, "presentation-page"))
                if context in {"second-note", "cross-session", "covering-report"}:
                    note = _landing("unrelated-note", assistant=(), provisional=True)
                    if context == "cross-session":
                        note = replace(note, session_id="other-session")
                    ledger.land(note, _shown_to("unrelated-page"))
                leaving = _SLOT if presentation == "nobody" else "presentation-page"

                async def at(second: float) -> None:
                    timers.advance(second - (timers.now - 1000.0))
                    await _sent(ledger, _SLOT, scan.slot, page, "scan-page", "presentation-page")

                await at(1.0)
                if departure == "early":
                    ledger.departing(leaving, quiet=True)
                scanned_at = bound_at - scan_lead
                ticks = {bound_at}
                if bound_at > 31.0:
                    ticks.add(31.0)
                if scan_first:
                    ticks.add(scanned_at)
                    if scan_kind == "showing" and scan_lead >= T_SHOW_S:
                        ticks.add(scanned_at + T_SHOW_S)
                for tick in sorted(ticks):
                    await at(tick)
                    if tick == 31.0 and departure == "late":
                        ledger.departing(leaving, quiet=True)
                    if scan_first and tick == scanned_at:
                        assert ledger.land(scan, scan_attendance)
                        await _sent(ledger, scan.slot, "scan-page")
                        if context == "covering-report":
                            assert not ledger.land(_landing("ordinary-report", assistant=(7,)), scan_attendance)
                bind_allowed = ledger.land(_landing(), bind_attendance)
                bind_shown = bind_allowed and binding == "showing"
                if not scan_first:
                    assert not ledger.land(scan, scan_attendance)
                    if context == "covering-report":
                        assert not ledger.land(_landing("ordinary-report", assistant=(7,)), scan_attendance)
                await _sent(ledger, _SLOT, scan.slot)
                await at(bound_at + 0.5)
                ledger.shown(_landing().landing_id, by="intruder")
                if ack and bind_shown:
                    ledger.shown(_landing().landing_id, by=page)
                records = {
                    s.landing.landing_id: s
                    for slot in (_SLOT, scan.slot)
                    for s in ledger.landings(slot)
                    if 7 in s.landing.assistant_turn_ids
                }
                assert len(records) <= 1
                acknowledged = any(record.acked for record in records.values())
                await at(bound_at + 1.0)
                if context == "scan-departure":
                    ledger.departing("scan-page", quiet=True)
                    await _sent(ledger, _SLOT, scan.slot, "scan-page")
                await at(bound_at + 3.0)
                if bound_at < 31.0 and departure == "late":
                    await at(31.0)
                    ledger.departing(leaving, quiet=True)
                    await _sent(ledger, _SLOT, scan.slot, leaving)
                durable_at = scanned_at if scan_first else bound_at
                await at(durable_at + 25.0)
                assert all(second <= durable_at + 25.0 for second in pushes), "AC-8b notifier deadline"
                await at(bound_at + 35.0)
                if prune:
                    for sequence in (2, 3):
                        ledger.land(_landing(f"pressure-{sequence}", assistant=(), provisional=True), NOBODY, age_s=100.0)
                    assert not any(7 in s.landing.assistant_turn_ids for slot in (_SLOT, scan.slot) for s in ledger.landings(slot))
                before_replays = list(pushes)
                for repeat in (_landing(), scan, _landing()):
                    assert not ledger.land(repeat, _shown_to("intruder"))
                ledger.departing(leaving, quiet=True)
                await ledger.close(1.0)
                await _sent(ledger, _SLOT, scan.slot)
                assert pushes == before_replays, "a retained canonical decision reopened"
                assert len(pushes) <= 1
                assert all(second <= durable_at + 25.0 for second in pushes)
                return pushes, bind_shown, acknowledged

            with monkeypatch.context() as patch:
                patch.setattr(push, "_LANDINGS_KEPT", 1 if prune else 1024)
                try:
                    first = await scenario(True)
                    second = await scenario(False)
                    assert first == expected(True)
                    assert second == expected(False)
                    if not scan_nobody and not (scan_kind == "showing" and scan_lead >= T_SHOW_S):
                        assert first == second, "attended scan changed the binding verdict"
                    elif scan_nobody:
                        assert first == ([bound_at - scan_lead], False, False), "nobody-at-scan residual must push"
                except AssertionError as exc:
                    raise AssertionError(f"failed for tuple {case!r}: {exc}") from exc
            executed += 1
        return executed

    assert asyncio.run(run_all()) == 1296


def test_an_aged_unrelated_scan_reaches_the_notifier_by_its_held_deadline() -> None:
    """An unattended age-20 scan is decided now, not after a binding wait."""
    timers = _Timers()
    pushes: list[float] = []

    def notify(_session: str) -> int:
        pushes.append(timers.now - 1000.0)
        return 1

    async def scenario() -> None:
        ledger = PushLedger(notify, clock=timers, schedule=timers.schedule)
        ledger.land(_landing(assistant=(), provisional=True), NOBODY)
        timers.advance(1.0)
        stored_at = timers.now - 20.0
        assert ledger.land(_scanned(8), NOBODY, age_s=20.0)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert pushes == [1.0]
        timers.advance(4.99)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert pushes == [1.0]
        timers.advance(0.01)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert pushes == [1.0], "the decided scan was pushed twice"
        assert pushes[0] + 1000.0 <= stored_at + 25.0
        timers.advance(54.0)
        assert not ledger.land(_scanned(8), NOBODY, age_s=79.0)
        await ledger.close(1.0)
        assert pushes == [1.0]

    asyncio.run(scenario())


def test_a_scan_first_bind_rebases_the_held_deadline() -> None:
    """The held deadline is presentation+25, not scan+25, with no quiet report."""
    async def scenario(scan_first: bool) -> list[float]:
        timers = _Timers()
        pushes: list[float] = []

        async def mark(_landing: Landing) -> None:
            pushes.append(timers.now - 1000.0)

        ledger = PushLedger(lambda _session: 1, clock=timers, schedule=timers.schedule, before_send=mark)
        ledger.land(_landing(assistant=(), provisional=True), _shown_to(_PAGE))
        timers.advance(1.0)
        ledger.owner_left(_SLOT)
        timers.advance(9.0)
        if scan_first:
            ledger.land(replace(_scanned(7), slot=_SLOT), NOBODY)
        timers.advance(1.0)
        ledger.land(_landing(), NOBODY)
        if not scan_first:
            ledger.land(replace(_scanned(7), slot=_SLOT), NOBODY)
        timers.advance(13.99)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert pushes == []
        timers.advance(0.01)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        return pushes

    assert asyncio.run(scenario(True)) == asyncio.run(scenario(False)) == [25.0]


@pytest.mark.parametrize("scan_first", [False, True])
def test_a_scan_publisher_is_not_an_extra_departure_holder(scan_first: bool) -> None:
    """A publication's source is not an attendee of the unresolved presentation."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), Attendance(legacy=(_PAGE,)))
        scan = replace(_scanned(7), slot="non-watching-publisher")
        timers.advance(1.0)
        if scan_first:
            ledger.land(scan, Attendance(legacy=(_PAGE,)))
        timers.advance(1.0)
        ledger.land(_landing(), Attendance(legacy=("bind-page",)))
        if not scan_first:
            ledger.land(scan, Attendance(legacy=(_PAGE,)))
        timers.advance(1.0)
        ledger.departing("non-watching-publisher", quiet=True)
        await _sent(ledger, _SLOT, _PAGE, "non-watching-publisher")
        assert sends == [], "scan-first registered a non-attendee's departure"
        ledger.departing(_PAGE, quiet=True)
        await _sent(ledger, _SLOT, _PAGE)
        assert sends == [_SESSION], "the genuine presentation holder was lost"

    asyncio.run(scenario())


@pytest.mark.parametrize("inferred", [False, True], ids=["full-bind-window", "inferred-shown"])
def test_a_scan_first_binding_uses_the_presentations_show_policy(inferred: bool) -> None:
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), _attendance("legacy" if inferred else "showing", _PAGE))
        timers.advance(31.0 if inferred else 1.0)
        if inferred:
            ledger.departing(_PAGE, quiet=True)
        ledger.land(_scanned(7), _shown_to("scan-page"), age_s=2.9)
        ledger.land(_landing(), _shown_to("bind-page"))
        timers.advance(T_SHOW_S - 0.01)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert sends == [], "scan's short timer bypassed the binding policy"
        timers.advance(0.01)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert sends == ([] if inferred else [_SESSION])

    asyncio.run(scenario())


@pytest.mark.parametrize("terminal", ["pushed", "acked"])
def test_a_pruned_terminal_canonical_is_not_reopened_by_a_parked_binding(
    monkeypatch: pytest.MonkeyPatch, terminal: str
) -> None:
    from therapy.voice import push

    monkeypatch.setattr(push, "_LANDINGS_KEPT", 1)
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_scanned(7), NOBODY if terminal == "pushed" else _shown_to(_PAGE))
        if terminal == "acked":
            ledger.shown(_scanned(7).landing_id, by=_PAGE)
        await _sent(ledger, _SCAN_SLOT)
        ledger.land(_landing(assistant=(), provisional=True), NOBODY)
        assert ledger.landings(_SCAN_SLOT) == (), "canonical must really be pruned"
        ledger.land(_landing(), NOBODY)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert sends == ([_SESSION] if terminal == "pushed" else [])

    asyncio.run(scenario())


@pytest.mark.parametrize("presentation_age", [0.0, 50.0])
@pytest.mark.parametrize("scan", ["nobody", "legacy", "showing"])
def test_an_unbound_or_unrelated_scan_is_decided_at_landing(
    presentation_age: float, scan: str,
) -> None:
    """An unresolved note is not proof that an unrelated stored answer was seen."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), _shown_to(_PAGE),
                    age_s=presentation_age)
        assert ledger.land(_scanned(8), _attendance(scan, "scan-page"))
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert sends == ([_SESSION] if scan == "nobody" else [])
        if scan == "showing":
            ledger.shown(_scanned(8).landing_id, by="intruder")
            assert not ledger.landings(_SCAN_SLOT)[0].acked
        timers.advance(T_SHOW_S)
        await _sent(ledger, _SCAN_SLOT)
        assert sends == ([] if scan == "legacy" else [_SESSION])
        await ledger.close(1.0)
        assert sends == ([] if scan == "legacy" else [_SESSION])

    asyncio.run(scenario())


def _events(stream: io.StringIO, name: str) -> list[dict[str, object]]:
    records = [
        cast("dict[str, object]", json.loads(line))
        for line in stream.getvalue().splitlines()
    ]
    return [r for r in records if r.get("event.name") == name]


def test_a_non_provisional_landing_without_assistant_turn_ids_is_pushed_once() -> None:
    """Stored turn IDs are optional, not evidence that an answer is provisional."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        landing = Landing(slot=_SLOT, sequence=1, session_id=_SESSION)
        ledger.land(landing, NOBODY)
        await _sent(ledger)
        assert sends == [_SESSION], "a real landing without stored IDs was not pushed"
        assert not ledger.land(landing, NOBODY)
        ledger.departing(_SLOT, quiet=True)
        ledger.departed(_SLOT)
        timers.advance(HELD_PUSH_DEADLINE_S + 1)
        await _sent(ledger)
        await ledger.close(1.0)
        assert sends == [_SESSION]

    asyncio.run(scenario())


@pytest.mark.parametrize("age_s", [1.0, RECENT_LANDING_PUSH_S, 31.0])
@pytest.mark.parametrize("quiet", [False, True])
def test_a_provisional_note_keeps_its_departure_debt_until_binding(
    age_s: float, quiet: bool
) -> None:
    """Settle at presentation, departure and binding, advancing only ledger time."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        assert not ledger.land(
            _landing(assistant=(), provisional=True), _shown_to(_PAGE)
        )
        timers.advance(age_s)
        ledger.departing(_PAGE, quiet=quiet)
        await _sent(ledger, _SLOT, _PAGE)
        assert sends == [], "a provisional note cannot push without a stored id"
        ledger.land(_landing(), NOBODY)
        await _sent(ledger, _SLOT, _PAGE)
        assert sends == ([_SESSION] if age_s < RECENT_LANDING_PUSH_S else [])
        assert not ledger.land(_landing(), NOBODY)
        ledger.departed(_PAGE)
        await _sent(ledger, _SLOT, _PAGE)

    asyncio.run(scenario())


@pytest.mark.parametrize("bound_at", [0.0, 2.0, T_SHOW_S + 1, 24.9, 60.0])
@pytest.mark.parametrize("ack", [False, True])
def test_a_bound_parked_note_gets_a_full_show_window_at_binding(
    bound_at: float, ack: bool,
) -> None:
    """The page can first ack at binding, so its full show window starts there."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        assert not ledger.land(
            _landing(assistant=(), provisional=True), _shown_to(_PAGE)
        )
        timers.advance(bound_at)
        assert sends == []
        assert ledger.land(_landing(), _shown_to(_PAGE))
        assert not ledger.land(_landing(), _shown_to(_PAGE))
        timers.advance(T_SHOW_S - 0.01)
        await _sent(ledger, _SLOT, _PAGE)
        assert sends == [], "the page lost part of its bind-time ack window"
        if ack:
            ledger.shown(_landing().landing_id, by=_PAGE)
        timers.advance(0.01)
        await _sent(ledger, _SLOT, _PAGE)
        assert sends == ([] if ack else [_SESSION])

    asyncio.run(scenario())


def test_an_id_free_note_cannot_show_ack_or_join_another_answers_push(
    broad_log: io.StringIO,
) -> None:
    """All triggers and an unrelated same-session push settle before binding."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        note = _landing(assistant=(), provisional=True)
        assert not ledger.land(note, _shown_to(_PAGE))
        (standing,) = ledger.landings(_SLOT)
        assert not standing.showing
        ledger.shown(note.landing_id, by=_PAGE)
        ledger.shown(note.landing_id)
        ledger.owner_left(_PAGE)
        ledger.reported(_PAGE, quiet=True)
        ledger.land(_landing("other-slot", assistant=(8,)), NOBODY)
        await _sent(ledger, _SLOT, _PAGE, "other-slot")
        (standing,) = ledger.landings(_SLOT)
        assert not standing.acked
        assert not standing.pushed
        assert not standing.held
        assert sends == [_SESSION]
        timers.advance(HELD_PUSH_DEADLINE_S + 1)
        assert not ledger.land(note, NOBODY), "repeat presentation renewed the note"
        ledger.land(_landing(), NOBODY)
        await _sent(ledger)
        assert sends == [_SESSION, _SESSION]

    asyncio.run(scenario())
    attempts = _events(broad_log, "voice.answer_push_attempt")
    assert [event.get("assistant_turn_ids") for event in attempts] == ["8", "7"]


@pytest.mark.parametrize("attended", [False, True])
def test_a_never_bound_note_is_pruned_after_its_binding_horizon(
    monkeypatch: pytest.MonkeyPatch, attended: bool
) -> None:
    """Unresolved notes expire after recency plus one held-push binding window."""
    from therapy.voice import push

    monkeypatch.setattr(push, "_LANDINGS_KEPT", 2)
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        note = _landing(assistant=(), provisional=True)
        ledger.land(note, _shown_to(_PAGE) if attended else NOBODY)
        assert len(ledger.landings(_SLOT)) == 1
        ledger.departing(_PAGE, quiet=False)
        timers.advance(RECENT_LANDING_PUSH_S + HELD_PUSH_DEADLINE_S + 1)
        for sequence in (2, 3):
            ledger.land(
                _landing(sequence=sequence, assistant=(), provisional=True), NOBODY
            )
        assert [s.landing.sequence for s in ledger.landings(_SLOT)] == [2, 3]
        await ledger.close(1.0)
        assert sends == []

    asyncio.run(scenario())


@pytest.mark.parametrize("owed", [False, True])
def test_a_provisional_note_survives_overflow_past_recency_until_binding(
    monkeypatch: pytest.MonkeyPatch, owed: bool
) -> None:
    """Overflow cannot erase early debt or make a late departure newly recent."""
    from therapy.voice import push

    monkeypatch.setattr(push, "_LANDINGS_KEPT", 2)
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), _shown_to(_PAGE))
        timers.advance(1.0 if owed else RECENT_LANDING_PUSH_S + 1)
        ledger.departing(_PAGE, quiet=True)
        if owed:
            timers.advance(RECENT_LANDING_PUSH_S)
        for sequence in (2, 3):
            ledger.land(
                _landing(sequence=sequence, assistant=(), provisional=True), NOBODY
            )
        ledger.land(_landing(), Attendance(legacy=(_PAGE,)) if owed else NOBODY)
        await _sent(ledger)
        assert sends == ([_SESSION] if owed else []), "overflow lost presentation state"
        assert not ledger.land(_landing(), NOBODY)
        await _sent(ledger)
        assert sends == ([_SESSION] if owed else [])
        await ledger.close(1.0)

    asyncio.run(scenario())


def test_a_provisional_note_held_by_mains_silence_pushes_when_released() -> None:
    """Early departure, late binding, then a quiet report within the held deadline."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), _shown_to(_PAGE))
        timers.advance(1.0)
        ledger.owner_left(_SLOT)
        timers.advance(2.0)
        ledger.land(_landing(), NOBODY)
        await _sent(ledger)
        assert sends == []
        (standing,) = ledger.landings(_SLOT)
        assert standing.held
        ledger.reported(_SLOT, quiet=True)
        await _sent(ledger)
        assert sends == [_SESSION]

    asyncio.run(scenario())


@pytest.mark.parametrize("first", ["scan", "binding"])
def test_a_parked_binding_and_its_scan_cover_one_canonical_answer(first: str) -> None:
    """The provisional departure debt survives binding, but never duplicates a scan."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), _shown_to(_PAGE))
        timers.advance(1.0)
        ledger.departing(_PAGE, quiet=True)
        for landing in (
            (_scanned(7), _landing()) if first == "scan" else (_landing(), _scanned(7))
        ):
            ledger.land(landing, Attendance(legacy=("legacy-page",)))
            await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert sends == [_SESSION]
        if first == "scan":
            assert all(not s.landing.provisional for s in ledger.landings(_SLOT))

    asyncio.run(scenario())


@pytest.mark.parametrize("scan_age_s", [0.0, 40.0])
@pytest.mark.parametrize("depart_at", [11.0, 31.0])
def test_a_scan_first_binding_merges_presentation_age_and_attendance(
    scan_age_s: float, depart_at: float
) -> None:
    """A canonical scan keeps the older clock and every presentation attendee."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), _shown_to(_PAGE))
        timers.advance(10.0)
        ledger.land(_scanned(7), Attendance(legacy=("legacy-page",)), age_s=scan_age_s)
        ledger.land(_landing(), Attendance(legacy=("legacy-page",)))
        timers.advance(depart_at - 10.0)
        ledger.departing(_PAGE, quiet=True)
        await _sent(ledger, _SCAN_SLOT, _PAGE)
        assert sends == ([_SESSION] if depart_at < 30 and scan_age_s == 0 else [])
        assert ledger.landings(_SLOT) == () or all(
            not s.landing.provisional for s in ledger.landings(_SLOT)
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("first", ["scan", "binding"])
def test_a_merged_provisional_debt_releases_when_its_own_slot_reports_quiet(
    first: str,
) -> None:
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), _shown_to(_PAGE))
        timers.advance(1.0)
        ledger.owner_left(_SLOT)
        for landing in (
            (_scanned(7), _landing()) if first == "scan" else (_landing(), _scanned(7))
        ):
            ledger.land(landing, Attendance(legacy=("legacy-page",)))
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert sends == []
        ledger.reported(_SLOT, quiet=True)
        await _sent(ledger, _SLOT, _SCAN_SLOT)
        assert sends == [_SESSION], "the canonical debt lost its releasing slot"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("binding", "age_s", "leave", "outcome"),
    [
        (NOBODY, 31.0, True, "not_owed"),
        (_shown_to(_PAGE), 1.0, True, "push"),
        (_shown_to(_PAGE), 2.0, False, "show"),
        (Attendance(legacy=(_PAGE,)), 2.0, False, "inferred_shown"),
    ],
)
def test_a_provisional_notes_log_reports_its_actual_binding_outcome(
    broad_log: io.StringIO, binding: Attendance, age_s: float, leave: bool, outcome: str
) -> None:
    """Read formatted provisional/binding events after one settled canonical report."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(assistant=(), provisional=True), _shown_to(_PAGE))
        timers.advance(age_s)
        if leave:
            ledger.departing(_PAGE, quiet=True)
        show = ledger.land(_landing(), binding)
        assert show is (outcome in {"show", "inferred_shown"})
        await _sent(ledger, _SLOT, _PAGE)
        assert sends == ([_SESSION] if outcome == "push" else [])

    asyncio.run(scenario())
    events = _events(broad_log, "voice.answer_landed")
    assert [event.get("outcome") for event in events] == ["provisional", outcome]
    assert [event.get("count") for event in events] == [0, int(outcome == "show")]


@pytest.mark.parametrize("first", ["show_deadline", "backstop"])
def test_the_show_deadline_and_the_backstop_on_one_landing_make_one_attempt(
    first: str, broad_log: io.StringIO
) -> None:
    """LD18 with S10's triggers: a page sent `show` never acks, and its peer ends inside
    the recent window too. Whichever comes first marks the landing; the other finds it
    taken. Mutation: mark after the send is awaited -> two attempts -> RED."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        assert ledger.land(_landing(), _shown_to(_PAGE))
        for trigger in (first, *({"show_deadline", "backstop"} - {first})):
            if trigger == "show_deadline":
                timers.advance(T_SHOW_S)
            else:
                ledger.departing(_SLOT, quiet=True)
                ledger.departed(_SLOT)
            await _sent(ledger)

    asyncio.run(scenario())

    pushed = [r.get("landing_id") for r in _events(broad_log, "voice.answer_push")]
    print(f"[deadline+backstop] first={first} sends={sends} pushed={pushed}")
    assert sends == [_SESSION]
    assert pushed == [f"{_SLOT}:1"]


def test_a_page_that_acks_in_time_is_pushed_nothing_not_even_by_the_backstop(
    broad_log: io.StringIO,
) -> None:
    """LD3: an ack within T_show spares the landing its push, and the backstop too
    (§5.4: neither pushed nor acked). A second landing nobody acks is pushed at its
    deadline in the same window: the positive witness that the deadline ran.
    Mutation: an ack spares only the deadline -> the backstop pushes landing 1 -> RED."""
    timers = _Timers()
    sends: list[str] = []
    second = (str(uuid.uuid4()),)

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(), _shown_to(_PAGE))
        ledger.shown(f"{_SLOT}:1", by=_PAGE)
        ledger.land(_landing(sequence=2, turns=second), _shown_to(_PAGE))
        timers.advance(T_SHOW_S)
        await _sent(ledger)
        ledger.departing(_SLOT, quiet=True)
        ledger.departed(_SLOT)
        await _sent(ledger)
        standing = {s.landing.sequence: s for s in ledger.landings(_SLOT)}
        assert (standing[1].acked, standing[1].pushed) == (True, False)
        assert (standing[2].acked, standing[2].pushed) == (False, True)

    asyncio.run(scenario())

    pushed = [
        (r.get("landing_id"), r.get("turn_ids"))
        for r in _events(broad_log, "voice.answer_push")
    ]
    shown = [r.get("outcome") for r in _events(broad_log, "voice.answer_shown")]
    print(f"[acked] sends={sends} pushed={pushed} shown={shown}")
    assert pushed == [(f"{_SLOT}:2", second[0])]
    assert shown == ["shown"]


def test_an_ack_from_a_page_never_shown_the_landing_spares_nothing(
    broad_log: io.StringIO,
) -> None:
    """§5.4: only a recipient's ack counts. Mutation: take any slot's ack -> RED."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(), _shown_to(_PAGE))
        ledger.shown(f"{_SLOT}:1", by="page-c")
        timers.advance(T_SHOW_S)
        await _sent(ledger)

    asyncio.run(scenario())

    shown = [r.get("outcome") for r in _events(broad_log, "voice.answer_shown")]
    print(f"[stranger-ack] sends={sends} shown={shown}")
    assert sends == [_SESSION]
    assert shown == ["unexpected"]


def test_an_ack_after_the_push_is_counted_late_and_changes_nothing(
    broad_log: io.StringIO,
) -> None:
    """§5.4: a late ack is noise, counted, never a second attempt or a lost one."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(), _shown_to(_PAGE))
        timers.advance(T_SHOW_S)
        await _sent(ledger)
        ledger.shown(f"{_SLOT}:1", by=_PAGE)
        ledger.departing(_SLOT, quiet=True)
        ledger.departed(_SLOT)
        await _sent(ledger)
        (standing,) = ledger.landings(_SLOT)
        assert (standing.pushed, standing.acked) == (True, True)

    asyncio.run(scenario())

    shown = [r.get("outcome") for r in _events(broad_log, "voice.answer_shown")]
    print(f"[late-ack] sends={sends} shown={shown}")
    assert sends == [_SESSION]
    assert shown == ["late_shown"]


def test_a_page_that_never_acks_infers_it_shown_and_the_backstop_still_pushes(
    broad_log: io.StringIO,
) -> None:
    """LD4 and LD6: a legacy page watching is no push, at landing or at any deadline;
    `inferred_shown` does not spare the landing the backstop. Mutation: inferred blocks
    the backstop -> RED; inferred pushes at a deadline -> RED."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(), Attendance(legacy=(_SLOT,)))
        timers.advance(HELD_PUSH_DEADLINE_S + 1)
        await _sent(ledger)
        assert sends == [], "a watched answer was pushed"
        ledger.departing(_SLOT, quiet=True)
        ledger.departed(_SLOT)
        await _sent(ledger)

    asyncio.run(scenario())

    decided = [r.get("outcome") for r in _events(broad_log, "voice.answer_landed")]
    print(f"[legacy] sends={sends} decided={decided}")
    assert decided == ["inferred_shown"]
    assert sends == [_SESSION]


def test_a_landing_held_behind_an_answer_in_flight_is_pushed_by_its_deadline() -> None:
    """R30 A: the departure says an answer is in flight, and that answer never lands.
    The older landing is held, never dropped, and pushed 25 s after it landed.
    Mutation: held without a deadline -> no push -> RED."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.landed(_landing())
        ledger.departing(_SLOT, quiet=False)
        timers.advance(HELD_PUSH_DEADLINE_S - 0.001)
        await _sent(ledger)
        assert sends == [], "the held landing was pushed before its deadline"
        (standing,) = ledger.landings(_SLOT)
        assert standing.held
        timers.advance(0.001)
        await _sent(ledger)

    asyncio.run(scenario())

    print(f"[held-deadline] sends={sends}")
    assert sends == [_SESSION]


def test_one_sweep_page_coalesces_overdue_held_landings_by_session() -> None:
    """Overdue landings held for an unreported slot flush in one loop batch.

    Observation window: three sequential land calls from one sweep page, followed by
    the ledger's same-tick settlement. Reddening value: three sends, one per landing.
    """
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.owner_left(_SLOT)
        for sequence in range(1, 4):
            assert ledger.land(
                _landing(
                    sequence=sequence,
                    turns=(str(uuid.uuid4()),),
                ),
                NOBODY,
                age_s=HELD_PUSH_DEADLINE_S,
            )
        await ledger.settled(_SLOT)

    asyncio.run(scenario())
    print(f"[overdue page coalesced] sends={sends}")
    assert sends == [_SESSION], f"overdue landings made {len(sends)} attempts"


def test_overdue_queued_attempts_survive_pruning_at_the_landing_limit() -> None:
    """G4: pruning cannot lose a queued push or the just-arriving overdue landing.

    Observation window: limit-1 recent records then overdue A/B in the same loop
    tick; both attempts settle within five seconds. Replay cannot repair a lost
    record because its canonical coverage already exists.
    """
    from therapy.voice.push import _LANDINGS_KEPT  # pyright: ignore[reportPrivateUsage]

    timers = _Timers()
    sends: list[str] = []
    overdue = tuple(
        Landing(
            slot=f"overdue-{name}",
            sequence=1,
            session_id=f"session-{name}",
            assistant_turn_ids=(_LANDINGS_KEPT + index,),
        )
        for index, name in enumerate(("A", "B"), start=100)
    )

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        for sequence in range(1, _LANDINGS_KEPT):
            assert ledger.land(_landing(sequence=sequence), Attendance(legacy=(_SLOT,)))
        for landing in overdue:
            ledger.owner_left(landing.slot)
            assert ledger.land(landing, NOBODY, age_s=RECENT_LANDING_PUSH_S + 1)
        await _sent(ledger, *(landing.slot for landing in overdue))
        for landing in overdue:
            assert not ledger.land(landing, NOBODY, age_s=RECENT_LANDING_PUSH_S + 1)
        await _sent(ledger, *(landing.slot for landing in overdue))

    asyncio.run(scenario())
    print(f"[G4 pruning] limit={_LANDINGS_KEPT} sends={sends}")
    assert sorted(sends) == ["session-A", "session-B"], (
        "pruning lost an overdue attempt"
    )
    print("GATE_ASSERTION G4: both overdue sessions pushed once at landing limit")


def test_the_answer_in_flight_landing_covers_the_one_held_for_it(
    broad_log: io.StringIO,
) -> None:
    """R3 kept under R30: one attempt, named for the newer landing and carrying both
    landings' turns; the held one's deadline then finds nothing. Mutation: the
    attempt covers its own landing alone -> two attempts -> RED."""
    timers = _Timers()
    sends: list[str] = []
    newer = (str(uuid.uuid4()),)

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.landed(_landing())
        ledger.departing(_SLOT, quiet=False)
        ledger.landed(_landing(sequence=2, assistant=(8,), turns=newer))
        await _sent(ledger)
        timers.advance(HELD_PUSH_DEADLINE_S)
        ledger.departed(_SLOT)
        await _sent(ledger)

    asyncio.run(scenario())

    pushed = [
        (r.get("landing_id"), r.get("assistant_turn_ids"), r.get("turn_ids"))
        for r in _events(broad_log, "voice.answer_push")
    ]
    print(f"[covers-held] sends={sends} pushed={pushed}")
    assert pushed == [(f"{_SLOT}:2", "7,8", f"{_TURN},{newer[0]}")]


def test_mains_own_owner_left_holds_what_it_owes_until_the_slot_says_what_is_in_flight(
    broad_log: io.StringIO,
) -> None:
    """R30 A: main's resolution runs the backstop at once, without the worker's word,
    and what it owes waits only for that word. A landing heard in between is held the
    same way, then covered by the answer in flight. Mutation: push at the resolution
    -> the older answer pushed with a newer one coming -> two attempts -> RED."""
    timers = _Timers()
    sends: list[str] = []
    later = (str(uuid.uuid4()),)

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(), Attendance(legacy=(_SLOT,)))
        ledger.owner_left(_SLOT)
        ledger.land(_landing(sequence=2, turns=later), NOBODY)
        await _sent(ledger)
        assert sends == [], (
            "pushed before the slot said whether an answer was in flight"
        )
        ledger.departing(_SLOT, quiet=False)
        await _sent(ledger)
        assert sends == [], "an older answer was pushed with a newer one in flight"
        ledger.land(_landing(sequence=3, turns=()), NOBODY)
        await _sent(ledger)

    asyncio.run(scenario())

    pushed = [r.get("landing_id") for r in _events(broad_log, "voice.answer_push")]
    print(f"[resolution] sends={sends} pushed={pushed}")
    assert sends == [_SESSION]
    assert pushed == [f"{_SLOT}:3"]


def test_a_quiet_word_after_mains_owner_left_pushes_what_was_held_at_once() -> None:
    """R30 A: the slot says nothing is in flight, so what the resolution owed goes now,
    long before its deadline. Mutation: `reported` ignores quiet -> RED."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(), Attendance(legacy=(_SLOT,)))
        ledger.owner_left(_SLOT)
        await _sent(ledger)
        assert sends == []
        ledger.reported(_SLOT, quiet=True)
        await _sent(ledger)

    asyncio.run(scenario())

    print(f"[quiet-word] sends={sends}")
    assert sends == [_SESSION]


def test_one_attempt_covers_what_its_session_owes_across_its_slots(
    broad_log: io.StringIO,
) -> None:
    """R30 B: a session's landings owed at one moment share one attempt, whichever
    slot each landed on; a landing owed later gets its own. Mutation: coalesce by slot
    -> RED."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.landed(_landing("peer-a:1"))
        ledger.departing("peer-a:1", quiet=False)
        ledger.land(_landing("peer-b:2"), NOBODY)
        await _sent(ledger, "peer-a:1", "peer-b:2")
        ledger.land(_landing("peer-b:2", sequence=2), NOBODY)
        await _sent(ledger, "peer-b:2")

    asyncio.run(scenario())

    pushed = [r.get("landing_id") for r in _events(broad_log, "voice.answer_push")]
    print(f"[session-wide] sends={sends} pushed={pushed}")
    assert pushed == ["peer-b:2:1", "peer-b:2:2"]
    assert sends == [_SESSION, _SESSION]


def test_a_page_that_watched_another_slots_answer_land_then_left_gets_it_pushed() -> (
    None
):
    """LD6 across slots: A departs, and B, a page of the same session that never acks,
    watches A's answer land, then leaves within 30 s. The backstop answers to B's
    leaving, so A's landing is owed, held until B says nothing is in flight there,
    then pushed. Mutation: backstop only a slot's own landings -> no push -> RED."""
    timers = _Timers()
    sends: list[str] = []

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing("peer-a:1"), Attendance(legacy=(_PAGE,)))
        await _sent(ledger, "peer-a:1")
        assert sends == [], "a watched answer was pushed"
        ledger.owner_left(_PAGE)
        await _sent(ledger, _PAGE)
        assert sends == [], "pushed before B said whether an answer was in flight"
        ledger.departing(_PAGE, quiet=True)
        ledger.departed(_PAGE)
        await _sent(ledger, _PAGE)

    asyncio.run(scenario())

    print(f"[watched-elsewhere] sends={sends}")
    assert sends == [_SESSION]


def test_a_burst_of_slots_forgets_no_landing_the_backstop_can_still_push() -> None:
    """LD6 under load: the ledger stays bounded by forgetting only what nothing can
    still push. Landings on more slots, and more landings, than it keeps, all inside
    30 s; the first slot's owner then leaving still pushes the first one.
    Mutation: forget the oldest whatever it owes -> no push -> RED."""
    timers = _Timers()
    sends: list[str] = []
    slots = [f"peer-{index}:1" for index in range(300)]

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        for slot in slots:
            for sequence in range(1, 5):
                ledger.land(
                    _landing(slot, sequence=sequence), Attendance(legacy=(slot,))
                )
        ledger.departing(slots[0], quiet=True)
        ledger.departed(slots[0])
        await _sent(ledger, slots[0])

    asyncio.run(scenario())

    print(f"[burst] sends={len(sends)}")
    assert sends == [_SESSION]


def test_a_closing_main_pushes_what_still_waits_on_a_deadline_and_waits_for_it() -> (
    None
):
    """LD18 at shutdown: a landing whose `show` is still unanswered, or held behind an
    answer in flight, is pushed now and its attempt awaited, never dropped with the
    loop. A watched one with no deadline is left alone. Mutation: close only cancels
    the timers -> no push -> RED."""
    timers = _Timers()
    sends: list[str] = []
    other = "peer-b:2"

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(), _shown_to(_PAGE))
        ledger.land(_landing(other), Attendance(legacy=(other,)))
        await ledger.close(5.0)
        standing = {s.landing.slot: s.pushed for s in ledger.landings(_SLOT)}
        assert standing == {_SLOT: True}
        assert [s.pushed for s in ledger.landings(other)] == [False]

    asyncio.run(scenario())

    print(f"[close] sends={sends}")
    assert sends == [_SESSION]


def test_a_peer_ending_with_its_worker_pushes_held_and_watched_landings_at_once(
    broad_log: io.StringIO,
) -> None:
    """LD6 on `peer_terminal` with nobody left to report it (T14): one landing held
    behind an answer in flight, and a later one a legacy page watched land, both
    recent. The worker dies: no answer will land, so the backstop owes the watched
    one, and one attempt covers both (R30 B). Reddening value: no attempt for the
    watched landing (`7` alone), or two attempts (held released first, then the
    backstop's own)."""
    timers = _Timers()
    sends: list[str] = []
    watched = (str(uuid.uuid4()),)

    async def scenario() -> None:
        ledger = _attended_ledger(timers, sends)
        ledger.land(_landing(), Attendance(legacy=(_SLOT,)))
        ledger.departing(_SLOT, quiet=False)
        ledger.land(
            _landing(sequence=2, assistant=(8,), turns=watched),
            Attendance(legacy=(_SLOT,)),
        )
        await _sent(ledger)
        assert sends == [], "pushed while an answer was still in flight"
        ledger.peer_terminal(_SLOT)
        await _sent(ledger)
        timers.advance(HELD_PUSH_DEADLINE_S)
        await _sent(ledger)

    asyncio.run(scenario())

    pushed = [
        (r.get("assistant_turn_ids"), r.get("turn_ids"))
        for r in _events(broad_log, "voice.answer_push")
    ]
    print(f"[peer-terminal] sends={sends} pushed={pushed}")
    assert sends == [_SESSION]
    assert pushed == [("7,8", f"{_TURN},{watched[0]}")]
