"""What a dead worker sent before it died changes nothing in main after T14 (C3 Part 1).

A worker is dead once its process has ended (LD10), and main then takes its slots,
routes and lanes (T14). Frames it wrote before it died can still be in main's buffer
for its stream: main reads every frame already buffered without yielding, so the
supervisor's word and that last read can land in either order. Each such frame is
about a process that is gone, and must leave nothing behind it: no route or answered
offer, no bound-session cache, no push, no arbitration job.

The real dispatcher, control streams and hosts over real sockets (`hosted_workers`).
The rig's dead worker keeps running, so it can still write on its stream, and main's
close of that stream is held open, so whatever it writes reaches main's reader after
`worker_gone`, as a buffered frame would. The same four frames from the living worker
are the positive control: each makes the effect this test says a dead one may not.

**Observation window (G-17).** From `worker_gone` until main has handled each dead
frame, one way or the other: its drop (`voice.dispatch operation=ingress
outcome=stale`) or its effect (the effect named per frame below), bounded by `until`.
Each effect is then read once, beside the living worker's same effect.

**Reddening values.** `ephemeral_session` of the dead frame's new session not None;
its session in `pushed`; an `admission outcome=asked` record naming the dead
incarnation; the held offer answered (`WebRTCAnswer`) instead of refused.

**Mutation (C3 Part 1).** `worker_gone` no longer ends the incarnation's stream
(`WorkerControl.end`) -> every frame is applied -> RED on each.
"""

from __future__ import annotations

import asyncio
import io
import json
import uuid
from pathlib import Path
from typing import Final, cast

import pytest

from tests.utils.hosted_workers import (
    ACCOUNT_B,
    Conversation,
    HostedWorker,
    Rig,
    hosted_workers,
    signalling_held,
    until,
)
from therapy.voice.contracts import (
    EphemeralSession,
    OfferOrderingToken,
    SessionTarget,
    VoiceUnavailable,
    WebRTCAnswer,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.push import Landing
from therapy.voice.workers.dispatch_state import AccountId, PcId, SlotId, WorkerIndex

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]

#: The four frames: a cache entry, a push, an arbitration job, an answered offer.
_FRAMES: Final = ("session_bound", "answer_landed", "admission_request", "answer")


def _records(stream: io.StringIO) -> list[dict[str, object]]:
    return [
        cast("dict[str, object]", json.loads(line))
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]


def _stale_drops(stream: io.StringIO) -> list[object]:
    """The frame types main dropped as read after their incarnation's end."""
    return [
        record.get("artifact")
        for record in _records(stream)
        if record.get("event.name") == "voice.dispatch"
        and record.get("operation") == "ingress"
        and record.get("outcome") == "stale"
    ]


def _admissions_asked(stream: io.StringIO, incarnation: str) -> int:
    return sum(
        record.get("event.name") == "voice.arbitration"
        and record.get("operation") == "admission"
        and record.get("outcome") == "asked"
        and record.get("incarnation") == incarnation
        for record in _records(stream)
    )


def _slot(rig: Rig, conversation: Conversation, account: str) -> SlotId:
    state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
    route = state.route(AccountId(account), PcId(conversation.connection.pc_id))
    assert route is not None
    return route.slot


def _say_the_three(
    rig: Rig,
    worker: HostedWorker,
    conversation: Conversation,
    *,
    account: str,
    slot: SlotId,
    session: str,
) -> None:
    """A new session bound, an answer landed and housekeeping asked for, as a
    conversation's own work reports each (`ConversationReports`, `admission_request`)."""
    with rig.inside(worker.index):
        conversation.reports.session_bound(session, persisted=False, persona=None)
        conversation.reports.landed(
            Landing(
                slot="the-pipelines-own-name",
                sequence=1,
                session_id=conversation.session_id,
                assistant_turn_ids=(7,),
                turn_ids=(str(uuid.uuid4()),),
            )
        )
        worker.service.executor.emit(
            "admission_request",
            account_id=account,
            body={
                "slot": str(slot),
                "v": 1,
                "job_id": uuid.uuid4().hex,
                "kind": "summarize",
            },
        )


def test_frames_a_dead_worker_wrote_before_it_died_change_nothing_in_main(
    data_dir: Path, broad_log: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario(rig: Rig) -> dict[str, object]:
        dying = await rig.live("dying")
        # Another account's, so its commit preempts nothing of the first (I5, I6).
        living = await rig.live("living", page="other-page", account=ACCOUNT_B)
        dead = rig.hosting(dying.connection.pc_id)
        survivor = rig.hosting(living.connection.pc_id)
        assert dead is not survivor, "both conversations landed in one worker"
        dead_incarnation = dead.incarnation
        dying_slot = _slot(rig, dying, DEFAULT_ACCOUNT_ID)
        living_slot = _slot(rig, living, ACCOUNT_B)
        # Its close held open: what it writes from here reaches main's reader late.
        workers = rig.dispatcher._workers  # pyright: ignore[reportPrivateUsage]
        control = workers[WorkerIndex(dead.index)].control
        let_close = asyncio.Event()
        close = control.close

        async def held_close() -> None:
            await let_close.wait()
            await close()

        monkeypatch.setattr(control, "close", held_close)
        outcome: dict[str, object] = {}
        try:
            requests = dead.handler.requests
            offered_before = len(requests)
            with signalling_held(dead) as answer_it:
                # An offer for the dying conversation's session lands beside it (rule 2).
                offer: asyncio.Task[WebRTCAnswer] = asyncio.create_task(
                    rig.dispatcher.negotiate(
                        WebRTCOffer(sdp="in-flight", type="offer"),
                        SessionTarget(
                            session_id=dying.session_id,
                            new_session=False,
                            persona=None,
                            account_id=DEFAULT_ACCOUNT_ID,
                        ),
                        OfferOrderingToken("page", 2),
                    )
                )
                await until(
                    lambda: len(requests) > offered_before,
                    "the dying worker had the offer",
                )
                rig.dispatcher.worker_gone(dead.index, dead_incarnation)
                dead_session, living_session = uuid.uuid4().hex, uuid.uuid4().hex
                _say_the_three(
                    rig,
                    dead,
                    dying,
                    account=DEFAULT_ACCOUNT_ID,
                    slot=dying_slot,
                    session=dead_session,
                )
                _say_the_three(
                    rig,
                    survivor,
                    living,
                    account=ACCOUNT_B,
                    slot=living_slot,
                    session=living_session,
                )
                answer_it.set()
                await asyncio.wait({offer}, timeout=5.0)

                def handled(frame: str, applied: bool) -> bool:
                    return frame in _stale_drops(broad_log) or applied

                effects = {
                    "session_bound": lambda: (
                        rig.dispatcher.ephemeral_session(dead_session) is not None
                    ),
                    "answer_landed": lambda: dying.session_id in rig.pushed,
                    "admission_request": lambda: (
                        _admissions_asked(broad_log, dead_incarnation) > 0
                    ),
                    "answer": lambda: (
                        offer.done()
                        and not offer.cancelled()
                        and offer.exception() is None
                    ),
                }
                try:
                    await until(
                        lambda: all(
                            handled(frame, effects[frame]()) for frame in _FRAMES
                        ),
                        "main handle every frame the dead worker wrote",
                    )
                except AssertionError:
                    unhandled = {
                        frame: {
                            "dropped": frame in _stale_drops(broad_log),
                            "applied": effects[frame](),
                        }
                        for frame in _FRAMES
                    }
                    raise AssertionError(
                        f"main never handled every dead frame: {unhandled!r}, "
                        f"offer={offer!r}, pushed={rig.pushed!r}"
                    ) from None
                await until(
                    lambda: (
                        rig.dispatcher.ephemeral_session(
                            living_session, account_id=ACCOUNT_B
                        )
                        is not None
                        and living.session_id in rig.pushed
                        and _admissions_asked(broad_log, survivor.incarnation) > 0
                    ),
                    "the living worker's same frames take effect",
                )
                answered = offer.result() if offer.exception() is None else None
                outcome = {
                    "dropped": _stale_drops(broad_log),
                    "dead_session_bound": rig.dispatcher.ephemeral_session(
                        dead_session
                    ),
                    "living_session_bound": rig.dispatcher.ephemeral_session(
                        living_session, account_id=ACCOUNT_B
                    ),
                    "pushed": list(rig.pushed),
                    "dying_session": dying.session_id,
                    "living_session": living.session_id,
                    "dead_admissions_asked": _admissions_asked(
                        broad_log, dead_incarnation
                    ),
                    "living_admissions_asked": _admissions_asked(
                        broad_log, survivor.incarnation
                    ),
                    "offer": None if answered is None else answered.pc_id,
                    "offer_failure": None
                    if answered is not None
                    else repr(offer.exception()),
                    "offer_refused_as_unavailable": isinstance(
                        offer.exception(), VoiceUnavailable
                    ),
                }
        finally:
            let_close.set()
        return outcome

    async def run() -> dict[str, object]:
        async with hosted_workers(data_dir, count=2) as rig:
            return await scenario(rig)

    outcome = asyncio.run(run())
    print("[stale-ingress] " + json.dumps(outcome, default=str), flush=True)
    # Positive controls: each effect is visible when a living incarnation says it.
    assert outcome["living_session_bound"] == EphemeralSession(None)
    assert outcome["living_session"] in cast("list[str]", outcome["pushed"])
    assert cast(int, outcome["living_admissions_asked"]) > 0
    # Each, one by one, for the dead incarnation: nothing it said took effect.
    assert outcome["dead_session_bound"] is None, (
        f"a dead worker's frame bound a session in main's cache: {outcome!r}"
    )
    assert outcome["dying_session"] not in cast("list[str]", outcome["pushed"]), (
        f"a dead worker's frame was pushed: {outcome!r}"
    )
    assert outcome["dead_admissions_asked"] == 0, (
        f"a dead worker's frame asked main's arbiter for a job: {outcome!r}"
    )
    assert outcome["offer"] is None, (
        f"a dead worker's answer completed an offer to a peer that is gone: {outcome!r}"
    )
    assert outcome["offer_refused_as_unavailable"], (
        f"the offer to the dead worker did not fail explicitly: {outcome!r}"
    )
