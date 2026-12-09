"""The real `run_bot`, a process away from main: what it reports, and what it reads.

C2 G3, R19, spec:424. A conversation's reports used to be spoken by the tests that
needed them, so nothing proved `run_bot` says them, or that `session_personas` reaches
the one line that reads it. Test mode's real pipeline with recording reports, driven
through its data channel, as `test_voice_turn_pipeline.py` does.

Each test names the mutation that reds it.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import pytest

from tests.suites.integration.test_voice_turn_pipeline import (
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _await_acks,  # pyright: ignore[reportPrivateUsage]
    _deliver_audio_turn,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _simulate_stt_on_release,  # pyright: ignore[reportPrivateUsage]
)
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore
from therapy.voice.promotion import Promotion, promoting
from therapy.voice.push import ConversationReports, Landing

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]

_FOREIGN_SESSION = "fedcba9876543210fedcba9876543210"
_FOREIGN_PERSONA = "alder"


@dataclass
class _Reports:
    """All a conversation says; `session_persisted` comes from a store thread."""

    bound: list[tuple[str, bool, str | None]] = field(
        default_factory=list[tuple[str, bool, str | None]]
    )
    persisted: list[int] = field(default_factory=list[int])
    foreign: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    closings: list[str] = field(default_factory=list[str])
    acks: list[str] = field(default_factory=list[str])
    dispatched: list[tuple[str, tuple[str, ...]]] = field(
        default_factory=list[tuple[str, tuple[str, ...]]]
    )

    def landed(self, landing: Landing) -> None:
        del landing

    def departing(self, slot: str, *, quiet: bool) -> None:
        del slot, quiet

    def departed(self, slot: str) -> None:
        del slot

    def shown(self, landing_id: str) -> None:
        self.acks.append(landing_id)

    async def settled(self, slot: str) -> None:
        del slot

    def session_bound(
        self, session_id: str, *, persisted: bool, persona: str | None
    ) -> None:
        self.bound.append((session_id, persisted, persona))

    def session_persisted(self) -> None:
        self.persisted.append(threading.get_ident())

    def intake_foreign(self, owner_session_id: str, turn_id: str) -> None:
        self.foreign.append((owner_session_id, turn_id))

    def intake_dispatched(self, session_id: str, turn_ids: tuple[str, ...]) -> None:
        self.dispatched.append((session_id, turn_ids))

    def finalize_request(self, session_id: str) -> None:
        self.closings.append(session_id)


def _hosted_promotion(reports: ConversationReports) -> Promotion:
    """As `WorkerHost` builds one, with main's commit already given."""
    promotion = Promotion(reports)
    promotion.commit()
    return promotion


def test_a_new_conversation_says_it_is_bound_and_then_that_it_is_stored(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """G3: main's table is all a resume has of an unstored session. Mutation: drop
    `reports.session_bound` -> RED; drop `reports.session_persisted` -> a stored
    session stays ephemeral in main -> RED."""
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    _simulate_stt_on_release(monkeypatch, "I am the first thing said here.")
    reports = _Reports()

    async def deliver(handler: object, transport: object) -> None:
        await _deliver_audio_turn(handler, transport, "turn-first")  # type: ignore[arg-type]
        assert await _await_acks(1) == 1

    with promoting(_hosted_promotion(reports)):
        _run_bot_with_delivery(monkeypatch, deliver, persona="alder")

    print(f"[reports] bound={reports.bound} persisted={reports.persisted}")
    ((session, stored, persona),) = reports.bound
    assert (stored, persona) == (False, "alder")
    assert MemoryStore().has_session(session)
    assert len(reports.persisted) == 1, "main was never told the row exists"
    assert reports.foreign == []


def test_a_turn_its_scheduler_takes_is_reported_its_own_once(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """C2 §5.5, I3: the turn this conversation's intake scheduler claims to answer is
    reported dispatched, once, naming its session: main's OWNED. Observation window:
    from the turn's ack until its report, bounded at 4 s. Mutation: drop
    `reports.intake_dispatched` -> no report -> RED."""
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    _simulate_stt_on_release(monkeypatch, "This one is mine to answer.")
    reports = _Reports()

    async def deliver(handler: object, transport: object) -> None:
        await _deliver_audio_turn(handler, transport, "turn-taken")  # type: ignore[arg-type]
        assert await _await_acks(1) == 1
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 4.0
        while not reports.dispatched:
            assert loop.time() < deadline, "the claimed turn was never reported"
            await asyncio.sleep(0.01)

    with promoting(_hosted_promotion(reports)):
        _run_bot_with_delivery(monkeypatch, deliver)

    print(f"[dispatched] {reports.dispatched} bound={reports.bound}")
    ((session, _, _),) = reports.bound
    assert reports.dispatched == [(session, ("turn-taken",))]


def test_a_turn_for_a_session_in_another_worker_keeps_its_persona_and_wakes_its_owner(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """R19, spec:424: a resent turn stores a session no `live` here has heard of, and
    only main can reach its owner. Mutation: don't read `session_personas` -> the
    default persona -> RED; drop `reports.intake_foreign` -> the owner sleeps -> RED."""
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    store = MemoryStore()
    carrier = store.create_session()
    reports = _Reports()

    async def deliver(handler: object, transport: object) -> None:
        await _deliver_audio_turn(
            handler,  # type: ignore[arg-type]
            transport,
            "turn-for-another-session",
            session_id=_FOREIGN_SESSION,
        )
        assert await _await_acks(1) == 1

    with promoting(_hosted_promotion(reports)):
        _run_bot_with_delivery(
            monkeypatch,
            deliver,
            new_session=False,
            resume_session_id=carrier,
            resume_session_resolved=True,
            session_personas={_FOREIGN_SESSION: _FOREIGN_PERSONA},
        )

    stored = MemoryStore().session(_FOREIGN_SESSION)
    print(f"[foreign] stored={stored} foreign={reports.foreign}")
    assert stored is not None
    assert stored["persona"] == _FOREIGN_PERSONA
    assert reports.foreign == [(_FOREIGN_SESSION, "turn-for-another-session")]


def test_a_page_hears_each_landing_main_shows_it_and_its_ack_reaches_main(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """C2 §5.4, §7 item 4, on the real `run_bot`: main's `show` reaches the page as
    `answer_landed`, past any decode; the page's `answer_shown` reaches the reports,
    and one naming no landing does not. Mutation: drop the `answer_shown` branch, or
    register no shower -> RED."""
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    reports = _Reports()
    landing = "b" * 32 + ":incarnation:3:1"
    shown: dict[str, object] = {
        "type": "answer_landed",
        "landing_id": landing,
        "session_id": "a" * 32,
        "client_turn_ids": ["turn-1"],
        "assistant_turn_ids": [7],
    }
    handed_on: list[bool] = []

    async def deliver(handler: object, transport: object) -> None:
        recording = cast(_RecordingTransport, transport)
        handed_on.append(pipeline.show_landing(recording.webrtc_connection, shown))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 4.0
        while shown not in recording.output_processor.messages:
            assert loop.time() < deadline, "the page never heard the landing"
            await asyncio.sleep(0.01)
        app_message = cast(_AppMessageHandler, handler)
        await app_message(
            recording, {"type": "answer_shown", "landing_id": "x" * 257}, "page"
        )
        await app_message(
            recording, {"type": "answer_shown", "landing_id": landing}, "page"
        )

    with promoting(_hosted_promotion(reports)):
        _run_bot_with_delivery(monkeypatch, deliver)

    print(f"[show/ack] handed_on={handed_on} acks={reports.acks}")
    assert handed_on == [True]
    assert reports.acks == [landing]
