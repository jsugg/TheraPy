"""Main, reduced to a script: real metadata decisions over one raw control stream.

The decisions are `DispatchState`'s own, so a worker that numbers its versions
differently from main fails here. What the dispatcher (S7f) will do between them
is spelled out step by step, so a test can stop at any transition.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

from therapy.inference.protocol import Frame
from therapy.voice.contracts import OfferOrderingToken
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.workers.dispatch_state import (
    AccountId,
    Cancel,
    ClosePeer,
    Commit,
    DispatchState,
    Effect,
    Incarnation,
    Negotiate,
    Offer,
    PcId,
    PromoteGrant,
    Reserved,
    SessionId,
    SlotId,
    WorkerIndex,
)
from therapy.voice.workers.protocol import ControlEnvelope, encode_frame, read_frame

ACCOUNT: Final = DEFAULT_ACCOUNT_ID
_WORKER: Final = WorkerIndex(1)
_DEADLINE_MS: Final = 10_000


def body_of(frame: Frame) -> Mapping[str, object]:
    return cast(Mapping[str, object], frame.header["body"])


@dataclass(frozen=True, slots=True)
class Attempt:
    """One conversation as main knows it, past its answer."""

    slot: SlotId
    pc_id: str
    sdp: str

    @property
    def wire(self) -> str:
        """Slot ids are numbers in main and strings on the wire."""
        return str(self.slot)


@dataclass(slots=True)
class ScriptedMain:
    """One incarnation's control stream, and what main decides about it."""

    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    envelope: ControlEnvelope
    within_s: float
    #: Ack every obligation as it is read, as main does (LD21); off to withhold them.
    acks: bool = True
    state: DispatchState = field(
        default_factory=lambda: DispatchState(worker_count=1, resume_grace_s=5.0)
    )
    #: Every command that left, as a test reads what main actually said.
    sent: list[tuple[str, Mapping[str, object]]] = field(
        default_factory=list[tuple[str, Mapping[str, object]]]
    )
    _received: list[Frame] = field(default_factory=list[Frame])

    def __post_init__(self) -> None:
        self.state.worker_warm(_WORKER, Incarnation(self.envelope.incarnation))

    def send(self, message_type: str, **body: object) -> str:
        """One command on the wire; its `request_id`."""
        self.sent.append((message_type, body))
        request_id = f"request-{len(self.sent)}"
        self.writer.write(
            encode_frame(
                self.envelope.stamped(
                    message_type,
                    account_id=ACCOUNT,
                    body=body,
                    request_id=request_id,
                    deadline_ms=_DEADLINE_MS,
                    trace=None,
                ),
                worker_count=1,
            )
        )
        return request_id

    async def receive(self, *message_types: str, slot: SlotId | None = None) -> Frame:
        """The oldest frame of one of these types, whatever else arrived first.

        With `slot`, another slot's frame stays for whoever asks for it: replies to
        different slots' commands have no order between them.
        """
        while True:
            for frame in self._received:
                if frame.header["type"] in message_types and (
                    slot is None or body_of(frame).get("slot") in (None, str(slot))
                ):
                    self._received.remove(frame)
                    return frame
            frame = await asyncio.wait_for(
                read_frame(self.reader, worker_count=1), self.within_s
            )
            if self.acks and "event_id" in frame.header:
                self.ack(frame)
            self._received.append(frame)

    def ack(self, frame: Frame) -> None:
        """Main's ack of one obligation, by its `event_id`."""
        self.writer.write(
            encode_frame(
                self.envelope.stamped(
                    "ack",
                    account_id=None,
                    body={"event_ids": [frame.header["event_id"]]},
                ),
                worker_count=1,
            )
        )

    def _perform(self, effects: tuple[Effect, ...]) -> None:
        """What the dispatcher does with `answered`'s effects: put them on the wire."""
        for effect in effects:
            if isinstance(effect, Cancel):
                self.send(
                    "cancel", slot=str(effect.to.slot), expect_state="non_terminal"
                )
            elif isinstance(effect, ClosePeer):
                slot = self.state.slot(effect.to.slot)
                assert slot is not None
                self.send("close_peer", slot=str(slot.id), expect_v=slot.v)
            else:
                raise AssertionError(f"not scripted: {effect}")

    def offered(
        self,
        sdp: str,
        *,
        page: str,
        session: str | None = None,
        sequence: int = 1,
        grant: str | None = None,
    ) -> SlotId:
        """T1: the slot main reserved, with its `negotiate` sent as main decided it."""
        outcome = self.state.offer(
            Offer(
                account=AccountId(ACCOUNT),
                session=None if session is None else SessionId(session),
                pc_id=None,
                ordering=OfferOrderingToken(page, sequence),
                shows_ack=False,
                now=0.0,
            )
        )
        assert isinstance(outcome, Reserved), outcome
        (negotiate,) = [
            effect for effect in outcome.effects if isinstance(effect, Negotiate)
        ]
        self.send(
            "negotiate",
            slot=str(outcome.slot),
            expect_v=0,
            offer={"sdp": sdp, "type": "offer"},
            target={
                "session_id": session,
                "new_session": session is None,
                "persona": None,
                "materialization_grant": grant,
                "session_personas": {},
            },
            supersedes=[str(slot) for slot in negotiate.supersedes],
            page={"client_id": page, "seq": sequence, "shows_ack": False},
        )
        return outcome.slot

    async def answer_taken(self, slot: SlotId) -> Attempt:
        """T2, and whatever a superseded slot's answer owes (§5.3)."""
        answer = await self.receive("answer", "error", "stale", slot=slot)
        assert answer.header["type"] == "answer", answer.header
        body = body_of(answer)
        assert body["slot"] == str(slot)
        pc_id = cast(str, body["pc_id"])
        self._perform(self.state.answered(slot, PcId(pc_id), cast(int, body["v"])))
        return Attempt(slot, pc_id, cast(str, body["sdp"]))

    async def answered(
        self,
        sdp: str,
        *,
        page: str,
        session: str | None = None,
        sequence: int = 1,
        grant: str | None = None,
    ) -> Attempt:
        """T1 and T2."""
        slot = self.offered(
            sdp, page=page, session=session, sequence=sequence, grant=grant
        )
        return await self.answer_taken(slot)

    async def granted(self, attempt: Attempt) -> None:
        """T4, from `peer_connected` to the grant's prefix ack."""
        connected = body_of(await self.receive("peer_connected"))
        assert connected["slot"] == attempt.wire
        assert connected["pc_id"] == attempt.pc_id
        (grant,) = self.state.peer_connected(attempt.slot, cast(int, connected["v"]))
        assert isinstance(grant, PromoteGrant), grant
        self.send(
            "promote_grant", slot=attempt.wire, expect_v=grant.expect_v, g=grant.g
        )
        await self.receive("accepted")

    async def commit_sent(self, attempt: Attempt, lease_g: int) -> tuple[Commit, str]:
        """T5a: `built`, then the `commit` it earns; the command and its request id."""
        built = await self.receive("built")
        report = body_of(built)
        assert report["slot"] == attempt.wire
        (commit,) = self.state.built(
            attempt.slot,
            g=cast(int, report["g"]),
            v=cast(int, report["v"]),
            lease_g=lease_g,
        )
        assert isinstance(commit, Commit), commit
        request_id = self.send(
            "commit",
            slot=attempt.wire,
            expect_v=commit.expect_v,
            g=commit.g,
            lease_g=commit.lease_g,
        )
        return commit, request_id

    async def committed(self, attempt: Attempt, request_id: str) -> tuple[Effect, ...]:
        """T5b: what main does about `committed`, as data."""
        reply = await self.receive("committed", "promote_failed", "error", "stale")
        assert reply.header["request_id"] == request_id
        assert reply.header["type"] == "committed", reply.header
        return self.state.committed(attempt.slot, cast(int, body_of(reply)["v"]))

    async def live(self, attempt: Attempt, lease_g: int) -> tuple[Effect, ...]:
        """T4 through T5b."""
        await self.granted(attempt)
        _, request_id = await self.commit_sent(attempt, lease_g)
        return await self.committed(attempt, request_id)

    async def state_of(self, attempt: Attempt) -> str:
        """What the worker says of a slot (`slot_status`)."""
        self.send("slot_status", slot=attempt.wire)
        return cast(str, body_of(await self.receive("slot_state"))["state"])


@asynccontextmanager
async def scripted_main(
    socket_path: Path,
    envelope: ControlEnvelope,
    *,
    within_s: float,
    acks: bool = True,
) -> AsyncGenerator[ScriptedMain, None]:
    """Main's stream to the worker on `socket_path`, closed on the way out."""
    reader, writer = await asyncio.open_unix_connection(socket_path)
    try:
        yield ScriptedMain(reader, writer, envelope, within_s, acks)
    finally:
        writer.close()
