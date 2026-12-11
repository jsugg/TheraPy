"""Dispatch account-scoped client presentation and capture clock evidence."""

from __future__ import annotations

import math
import re
import time
from typing import TYPE_CHECKING, Literal

from fastapi import HTTPException, Response
from pydantic import BaseModel, Field

from therapy import extensions
from therapy.extensions import CaptureOnset, PresentationReceipt
from therapy.lifecycle import account_for_root

if TYPE_CHECKING:
    from therapy.memory import MemoryStore

CLIENT_EPOCH_PATTERN = r"^[A-Za-z0-9:_-]{1,128}$"
MAX_CLOCK_MS = 2**53 - 1


class PresentationReceiptBody(BaseModel):
    kind: Literal["text_displayed", "audio_completed"]
    session_id: str = Field(min_length=1, max_length=64)
    answer_turn_id: int = Field(strict=True, gt=0, le=2**63 - 1)
    client_session_epoch_id: str = Field(pattern=CLIENT_EPOCH_PATTERN)
    event_mono_ms: float = Field(strict=True, ge=0, le=MAX_CLOCK_MS, allow_inf_nan=False)
    generation: str | None = Field(default=None, pattern=r"^(original|[0-9a-f]{32})$")


def submit_presentation_receipt(store: MemoryStore, body: PresentationReceiptBody) -> Response:
    received_ms = time.time_ns() // 1_000_000
    hooks = tuple(
        ext.on_presentation_receipt
        for ext in extensions.get_extensions()
        if ext.on_presentation_receipt is not None
    )
    if not hooks:
        return Response(status_code=204)
    generation = store.presentation_generation(body.session_id, body.answer_turn_id)
    if generation is None or generation != (body.generation or "original"):
        raise HTTPException(status_code=404, detail="Answer not found")
    receipt = PresentationReceipt(
        account_id=account_for_root(store.data_dir),
        generation=generation,
        session_id=body.session_id,
        answer_turn_id=body.answer_turn_id,
        kind=body.kind,
        client_session_epoch_id=body.client_session_epoch_id,
        event_mono_ms=body.event_mono_ms,
        server_received_at_ms=received_ms,
    )
    for hook in hooks:
        hook(receipt)
    return Response(status_code=204)


def record_capture_onset(
    store: MemoryStore,
    session_id: str,
    client_turn_id: str,
    client_session_epoch_id: str | None,
    onset_mono_ms: float | None,
) -> str | None:
    """Dispatch the clock pair before voice work and return its generation fence.

    An upload or reconnect can present the same onset again. Extensions that
    persist these observations should keep the first admission for that turn.
    """
    if client_session_epoch_id is None and onset_mono_ms is None:
        return None
    if (
        client_session_epoch_id is None
        or re.fullmatch(CLIENT_EPOCH_PATTERN, client_session_epoch_id) is None
        or onset_mono_ms is None
        or not math.isfinite(onset_mono_ms)
        or not 0 <= onset_mono_ms <= MAX_CLOCK_MS
        or re.fullmatch(r"[0-9a-f]{32}", session_id) is None
        or not 1 <= len(client_turn_id) <= 256
    ):
        raise ValueError("Invalid capture onset")
    received_ms = time.time_ns() // 1_000_000
    hooks = tuple(
        ext.on_capture_onset
        for ext in extensions.worker_policies()
        if ext.on_capture_onset is not None
    )
    if not hooks:
        return None
    generation = store.transcript_generation()
    if not store.session_deleted(session_id):
        onset = CaptureOnset(
            account_id=account_for_root(store.data_dir),
            generation=generation,
            session_id=session_id,
            client_turn_id=client_turn_id,
            client_session_epoch_id=client_session_epoch_id,
            onset_mono_ms=onset_mono_ms,
            server_received_at_ms=received_ms,
        )
        for hook in hooks:
            hook(onset)
    return generation
