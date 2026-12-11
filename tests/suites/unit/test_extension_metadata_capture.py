from __future__ import annotations

import asyncio
import json
import logging
from unittest.mock import AsyncMock, Mock

import pytest

from therapy.extensions import CapturePolicy
from therapy.observability.capture import CaptureService
from therapy.observability.capture_policy import capture_scope
from therapy.observability.interactions import (
    InteractionError,
    InteractionRequest,
    Message,
)
from therapy.observability.logging import BroadJsonFormatter
from therapy.observability.model import (
    CaptureMode,
    InteractionEventKind,
    InteractionOperation,
    Provider,
)


def test_capture_service_keeps_metadata_only_requests_out_of_replay(caplog: pytest.LogCaptureFixture) -> None:
    writer = Mock()
    writer.start_attempt = AsyncMock()
    writer.append_stream_event = AsyncMock()
    writer.finish_error = AsyncMock()
    canary = "synthetic body canary"

    async def attempt() -> None:
        service = CaptureService(writer, mode=CaptureMode.RUNTIME)
        with capture_scope(CapturePolicy(metadata_only=True, template_id="synthetic"), "r7"):
            handle = await service.start_attempt(
                operation=InteractionOperation.REPLY,
                provider=Provider.OLLAMA,
                requested_model="approved",
                request=InteractionRequest(canary, (Message(role="user", content=canary),)),
                provider_request={"text": canary},
            )
            await handle.record_event(InteractionEventKind.STREAM_DELTA, {"delta": canary})
            await handle.fail(InteractionError(500, None, None, canary, 0, None))

    with caplog.at_level(logging.INFO, logger="therapy.capture.metadata"):
        asyncio.run(attempt())

    writer.start_attempt.assert_not_called()
    writer.append_stream_event.assert_not_called()
    writer.finish_error.assert_not_called()
    [record] = [record for record in caplog.records if record.name == "therapy.capture.metadata"]
    assert json.loads(record.message) == {
        "template_id": "synthetic",
        "schema_version": 1,
        "policy_revision": "r7",
        "outcome": "error",
        "timing_ms": json.loads(record.message)["timing_ms"],
    }
    assert canary not in caplog.text
    formatter = BroadJsonFormatter(service_version="test", environment="test")
    assert json.loads(formatter.format(record)) == json.loads(record.message)
