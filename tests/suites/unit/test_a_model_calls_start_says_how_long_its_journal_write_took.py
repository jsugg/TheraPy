"""A model call's start says how long its durable journal write took (C2 S7i, R27).

Every attempt is journaled before the provider is called, and the journal has one
writer that every process's attempts contend for. `llm.attempt_started` is emitted
once that write is durable; it carries the write's own `duration_ms`, so writer
contention is measured from the log rather than seen only once a write fails
(`capture_degraded`). The writer here is a stand-in that takes a known time; the
capture policy and its event are the production code's.
"""

from __future__ import annotations

import asyncio
from typing import Final, cast

import pytest

from therapy.observability import capture as capture_module
from therapy.observability.capture import CaptureService
from therapy.observability.interactions import InteractionRecord, InteractionRequest
from therapy.observability.journal import AsyncJournalWriter
from therapy.observability.model import CaptureMode, InteractionOperation, Provider

type _Events = list[tuple[str, dict[str, object]]]

_WRITE_S: Final = 0.25
#: `asyncio.sleep` may wake a hair early against `time.monotonic`.
_EARLY_WAKE_S: Final = 0.005


class _TimedWriter:
    """A journal writer whose durable `start_attempt` takes `write_s`."""

    def __init__(self, write_s: float) -> None:
        self.write_s = write_s
        self.written: list[str] = []

    async def start_attempt(self, record: InteractionRecord) -> None:
        await asyncio.sleep(self.write_s)
        self.written.append(record.interaction_id)


def _start_one_attempt(
    writer: _TimedWriter, monkeypatch: pytest.MonkeyPatch
) -> _Events:
    events: _Events = []

    def record(name: str, **fields: object) -> None:
        events.append((name, fields))

    monkeypatch.setattr(capture_module, "emit_event", record)
    service = CaptureService(
        cast("AsyncJournalWriter", writer), mode=CaptureMode.RUNTIME
    )

    async def scenario() -> None:
        await service.start_attempt(
            operation=InteractionOperation.REPLY,
            provider=Provider.OLLAMA,
            requested_model="m",
            request=InteractionRequest(system_instructions="", messages=()),
            provider_request={},
            client_turn_id="37a669fe-75ef-4983-8f96-304a5163875b",
            pc_id="pc-1",
        )

    asyncio.run(scenario())
    return events


def test_the_attempts_start_carries_its_journal_writes_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = _TimedWriter(_WRITE_S)

    events = _start_one_attempt(writer, monkeypatch)

    started = [fields for name, fields in events if name == "llm.attempt_started"]
    assert len(writer.written) == 1, writer.written
    assert len(started) == 1, events
    duration_ms = started[0].get("duration_ms")
    assert isinstance(duration_ms, float), started
    assert duration_ms >= (_WRITE_S - _EARLY_WAKE_S) * 1000, started
