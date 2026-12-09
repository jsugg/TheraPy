"""Test-only routes that arm and release lifecycle seams (spec C2 §8 H6).

The lifecycle carriers fail, hold and release one page's connection attempts
through `therapy.voice.lifecycle_seams`; these routes are how a carrier on the
host reaches that registry. Main's copy is the record of what is armed. The hooks
run where conversations do, so every warm worker is told as well, over `test_seam`:
whom a seam will hit is not known when it is armed (R19).

The routes exist only when `THERAPY_E2E_LIFECYCLE_FAULT=1`; otherwise `install`
registers nothing, as `stall_fault` does, so no shipped server can be asked to
fail a conversation. The switch is env-only and so is honoured in production
mode, which is why a server that carries it says so with a WARNING
`test_seam.enabled` as it starts. Both happen in the serving lifespan, never at
import: conversation workers import the app module too. The switch is read
again on every request, so one removed after startup refuses every seam
(`403 seam_disabled`) except letting one go. At shutdown `uninstall` takes the
routes down and lets go of every seam.

One route reads instead of driving: the answers the store holds as published for a
conversation (C3 Part 7), which a worker-death carrier asserts on through the app,
never by opening the live database itself.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Callable
from typing import Final, Literal, Protocol, Self, runtime_checkable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from therapy.observability.logging import emit_event
from therapy.server.fault_routes import ahead_of_the_app, withdraw
from therapy.voice import lifecycle_seams
from therapy.voice.contracts import MAX_OFFER_CLIENT_ID_CHARS, OFFER_CLIENT_ID_PATTERN
from therapy.voice.lifecycle_seams import (
    ENABLED_EVENT,
    LIFECYCLE_FAULT_ENV,
    SEAM_DEADLINES_S,
    AttemptSeamName,
    SeamAlreadyArmed,
    SeamDisabled,
    SeamKey,
    switched_on,
)

__all__ = [
    "LIFECYCLE_FAULT_ENV",
    "LIFECYCLE_SEAMS_PATH",
    "LIFECYCLE_SEAM_PATH",
    "SeamRequest",
    "VOICE_PUBLICATIONS_PATH",
    "WORKER_DIGESTS_PATH",
    "WORKER_MODULES_PATH",
    "WorkerSeams",
    "install",
    "uninstall",
]

LIFECYCLE_SEAM_PATH: Final = "/api/testing/lifecycle-seam"
LIFECYCLE_SEAMS_PATH: Final = "/api/testing/lifecycle-seams"
WORKER_MODULES_PATH: Final = "/api/testing/worker-modules"
WORKER_DIGESTS_PATH: Final = "/api/testing/worker-digests"
VOICE_PUBLICATIONS_PATH: Final = "/api/testing/voice-publications/{session_id}"
#: Session ids are 32 hex digits; the bound only keeps a request finite.
_MAX_SESSION_ID_CHARS: Final = 64


@runtime_checkable
class WorkerSeams(Protocol):
    """How a seam reaches the processes its hooks run in (`test_seam`)."""

    async def drive_seam(
        self,
        name: str,
        op: str,
        *,
        client_id: str | None,
        session_id: str | None,
        deadline_s: float | None,
    ) -> tuple[str, ...]: ...

    async def module_report(self, module: str) -> list[dict[str, object]]: ...

    async def digest_report(self, value: str) -> list[dict[str, object]]: ...


def _no_workers() -> WorkerSeams | None:
    return None


#: Who carries a seam to the workers; set by `install`, read per request.
_workers: Callable[[], WorkerSeams | None] = _no_workers

#: One conversation's published answers, as rows (blocking); set by `install`.
type PublicationReader = Callable[[str], list[dict[str, object]]]
_publications: PublicationReader | None = None


class SeamRequest(BaseModel):
    """Arm or release one seam for one page or one session (IPC `test_seam`).

    Only the attempt seams: `drop_frame` is keyed by a frame type, and only a test
    driving the dispatcher arms it.
    """

    name: AttemptSeamName
    op: Literal["arm", "release"]
    client_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_OFFER_CLIENT_ID_CHARS,
        pattern=OFFER_CLIENT_ID_PATTERN,
    )
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=_MAX_SESSION_ID_CHARS,
        pattern=OFFER_CLIENT_ID_PATTERN,
    )
    deadline_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _one_key_and_a_bounded_deadline(self) -> Self:
        if (self.client_id is None) == (self.session_id is None):
            raise ValueError("name exactly one of client_id or session_id")
        if self.deadline_s is not None:
            if self.op != "arm":
                raise ValueError("only arm takes a deadline")
            if self.deadline_s > SEAM_DEADLINES_S[self.name]:
                raise ValueError(
                    f"{self.name} takes at most {SEAM_DEADLINES_S[self.name]:g} s"
                )
        return self

    def key(self) -> SeamKey:
        return SeamKey(client_id=self.client_id, session_id=self.session_id)


async def _in_the_workers(body: SeamRequest) -> tuple[str, ...]:
    """What `body` did where the hooks run; a server with no workers has no more."""
    workers = _workers()
    if workers is None:
        return ()
    return await workers.drive_seam(
        body.name,
        body.op,
        client_id=body.client_id,
        session_id=body.session_id,
        deadline_s=body.deadline_s,
    )


async def drive_seam(body: SeamRequest) -> dict[str, object]:
    """Arm or release a seam; a release answers with the attempts it let go."""
    seams = lifecycle_seams.SEAMS
    try:
        if body.op == "arm":
            deadline_s = seams.arm(body.name, body.key(), body.deadline_s)
            await _in_the_workers(body)
            return {
                "name": body.name,
                "op": body.op,
                "outcome": "armed",
                "deadline_s": deadline_s,
                "held": [],
            }
        held = seams.release(body.name, body.key())
        held_in_workers = await _in_the_workers(body)
    except SeamDisabled as exc:
        raise HTTPException(403, {"reason": "seam_disabled"}) from exc
    except SeamAlreadyArmed as exc:
        raise HTTPException(409, {"reason": "already_armed"}) from exc
    return {
        "name": body.name,
        "op": body.op,
        "outcome": "not_armed" if held is None else "released",
        "held": [*(held or ()), *held_in_workers],
    }


async def armed_seams() -> dict[str, object]:
    """Every seam armed in main now: its key, the time it has left, whom it holds."""
    if not switched_on():
        raise HTTPException(403, {"reason": "seam_disabled"})
    return {
        "armed": [
            {
                "name": seam.name,
                "client_id": seam.key.client_id,
                "session_id": seam.key.session_id,
                "remaining_s": seam.remaining_s,
                "held": list(seam.held),
            }
            for seam in lifecycle_seams.SEAMS.armed()
        ]
    }


async def worker_modules(module: str) -> dict[str, object]:
    """Whether main and each warm worker have imported `module` (LD17, G12)."""
    workers = _workers()
    if not switched_on() or workers is None:
        raise HTTPException(403, {"reason": "seam_disabled"})
    try:
        return {
            "main": module in sys.modules,
            "workers": await workers.module_report(module),
        }
    except SeamDisabled as exc:
        raise HTTPException(403, {"reason": "seam_disabled"}) from exc


async def worker_digests(value: str) -> list[dict[str, object]]:
    """`value` under each warm worker's tombstone key, by its own word (LD14)."""
    workers = _workers()
    if not switched_on() or workers is None:
        raise HTTPException(403, {"reason": "seam_disabled"})
    try:
        return await workers.digest_report(value)
    except SeamDisabled as exc:
        raise HTTPException(403, {"reason": "seam_disabled"}) from exc


async def voice_publications(session_id: str) -> list[dict[str, object]]:
    """The answers the store holds as published for one conversation, read off the
    loop; a server installed without a reader has none to give."""
    reader = _publications
    if not switched_on() or reader is None:
        raise HTTPException(403, {"reason": "seam_disabled"})
    if len(session_id) > _MAX_SESSION_ID_CHARS:
        raise HTTPException(404, {"reason": "unknown_session"})
    return await asyncio.to_thread(reader, session_id)


def install(
    app: FastAPI,
    workers: Callable[[], WorkerSeams | None] = _no_workers,
    publications: PublicationReader | None = None,
) -> bool:
    """Register the seam routes, and say so, only when this process carries the switch.

    Called by the serving lifespan; an import of the app module installs nothing.
    `workers` is asked per request: the gateway is built after this. `publications`
    reads the store for the publication route.
    """
    global _workers, _publications
    if not switched_on():
        return False
    _workers = workers
    _publications = publications
    with ahead_of_the_app(app):
        app.add_api_route(LIFECYCLE_SEAM_PATH, drive_seam, methods=["POST"])
        app.add_api_route(LIFECYCLE_SEAMS_PATH, armed_seams, methods=["GET"])
        app.add_api_route(WORKER_MODULES_PATH, worker_modules, methods=["GET"])
        app.add_api_route(WORKER_DIGESTS_PATH, worker_digests, methods=["GET"])
        app.add_api_route(VOICE_PUBLICATIONS_PATH, voice_publications, methods=["GET"])
    emit_event(
        ENABLED_EVENT,
        severity=logging.WARNING,
        component="server",
        operation="lifecycle",
        outcome="enabled",
    )
    return True


def uninstall(app: FastAPI) -> None:
    """Take the seam routes down and let go of every seam: the server is stopping."""
    global _workers, _publications
    _workers = _no_workers
    _publications = None
    withdraw(
        app,
        {
            LIFECYCLE_SEAM_PATH,
            LIFECYCLE_SEAMS_PATH,
            WORKER_MODULES_PATH,
            WORKER_DIGESTS_PATH,
            VOICE_PUBLICATIONS_PATH,
        },
    )
    lifecycle_seams.SEAMS.close()
