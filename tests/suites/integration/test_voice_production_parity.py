"""Production-equivalent voice ingress, admission-ordering and transport parity gates.

Every case runs with `THERAPY_AUTH=required` (installing `peer_admission`) across both
production's buffered mode (`THERAPY_VOICE_STREAM_V2=0`) and streaming mode (`=1`),
dispatching `on_app_message` tasks concurrently via `asyncio.create_task` the way
Pipecat's `SmallWebRTCTransport` dispatches live DataChannel messages.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import sqlite3
import struct
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import EndFrame, Frame
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from starlette.websockets import WebSocketDisconnect

from tests.utils.pipecat_frames_harness import (
    _AppMessageHandler,
    _FakeConnection,
    _FakeTransport,
)
from tests.utils.type_contracts import HttpTestClient
from tests.utils.voice_pipeline_scenario import finalizing_runner
from tests.utils.voice_stream_client import CAPTURE as _WS_CAPTURE
from tests.utils.voice_stream_client import frames as _ws_frames
from tests.utils.voice_stream_client import speech as _ws_speech
from therapy.accounts.catalog import catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.database import database_path
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore
from therapy.server import app as app_mod
from therapy.voice import peer_admission, stream_ingest
from therapy.voice.stream_wire import (
    CAPABILITY,
    META_CAPABILITY,
    BinaryFrame,
    encode_binary,
)

pytestmark = pytest.mark.integration

_PCM_A = b"\xe8\x03\x18\xfc" * 800
_PCM_B = b"\xd0\x07\x30\xf8" * 800
assert len(_PCM_A) == len(_PCM_B)
assert _PCM_A != _PCM_B


async def _assert_queued(task: asyncio.Task[None], admit: Callable[[str], bool]) -> None:
    # Give the new handler its first loop turn. Even a slow admission can hide an overtaking begin.
    with patch.object(pipeline, "run_in_thread", wraps=pipeline.run_in_thread) as submitted:
        await asyncio.sleep(0)
    assert not task.done(), "a follower finished while the preceding message was blocked"
    assert not any(call.args[1] is admit for call in submitted.call_args_list), (
        "a follower submitted admission while the preceding message was blocked"
    )


def _audio_message(
    turn_id: str,
    phase: str,
    *,
    pcm: bytes | None = None,
    onset: tuple[str, float] | None = None,
) -> dict[str, object]:
    seq = ["begin", "chunk", "end"].index(phase)
    message: dict[str, object] = {
        "type": "audio_turn",
        "phase": phase,
        "turn_id": turn_id,
        "rate": 16_000,
        "seq": seq,
    }
    if phase == "begin":
        message["live"] = False
        if onset is not None:
            message["client_session_epoch_id"], message["onset_mono_ms"] = onset
    if phase == "chunk":
        assert pcm is not None
        message["pcm"] = base64.b64encode(pcm).decode("ascii")
    return message


def test_held_turn_buffer_rejects_mismatched_turn_id_and_preserves_legacy_chunks() -> None:
    """Mismatched turn_ids on chunk or end refuse the turn; ID-less legacy chunks still work."""
    buf = pipeline.HeldTurnBuffer()

    # Foreign chunk turn_id refuses as incomplete rather than splicing PCM.
    buf.begin(16_000, 0, turn_id="turn-a")
    buf.add_chunk(_PCM_A, 1, turn_id="turn-b")
    buf.note_end_seq(2, turn_id="turn-a")
    done = buf.detach()
    assert done.refused == "incomplete"
    assert done.pcm == b""

    # Foreign end turn_id refuses even after valid chunks.
    buf.begin(16_000, 0, turn_id="turn-a")
    buf.add_chunk(_PCM_A, 1, turn_id="turn-a")
    buf.note_end_seq(2, turn_id="turn-b")
    done = buf.detach()
    assert done.refused == "incomplete"
    assert done.pcm == b""

    # Legacy clients omit turn_id on chunks; exact PCM still completes cleanly.
    buf.begin(16_000, 0, turn_id="turn-legacy")
    buf.add_chunk(_PCM_A, 1)
    buf.note_end_seq(2, turn_id="turn-legacy")
    done = buf.detach()
    assert done.refused is None
    assert done.pcm == _PCM_A

    # Next good turn after detach starts completely clean.
    buf.begin(16_000, 0, turn_id="turn-next")
    buf.add_chunk(_PCM_B, 1, turn_id="turn-next")
    buf.note_end_seq(2, turn_id="turn-next")
    done = buf.detach()
    assert done.refused is None
    assert done.pcm == _PCM_B


@pytest.mark.parametrize("stream", ["0", "1"])
@pytest.mark.parametrize(
    "case",
    ["serial", "begin", "end_before_chunk", "end_after_chunk", "onset"],
)
def test_concurrent_audio_turn_ingress_preserves_exact_pcm_and_ack_order(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    stream: str,
    case: str,
) -> None:
    """Concurrent DataChannel `on_app_message` tasks must keep exact per-turn PCM and ACK order."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_AUTH", "required")
    monkeypatch.setenv("THERAPY_VOICE_STREAM_V2", stream)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)

    pcm_by_key = {"A": _PCM_A, "B": _PCM_B}
    turns = {key: f"parity-{stream}-{case}-{key}" for key in pcm_by_key}
    gate = threading.Event()
    entered = threading.Event()
    admit_calls: list[str] = []
    acks: list[list[object]] = []
    stored_source: dict[str, str | None] = {}

    def admit(pc_id: str) -> bool:
        assert pc_id == "test-pc"
        admit_calls.append(pc_id)
        if len(admit_calls) == {
            "begin": 2,
            "end_before_chunk": 3,
            "end_after_chunk": 3,
        }.get(case):
            entered.set()
            assert gate.wait(8.0)
        return True

    if case == "onset":
        from therapy import presentation

        real_record_onset = presentation.record_capture_onset
        onset_gated = False

        def gated_record_onset(
            store: MemoryStore,
            session_id: str,
            turn_id: str,
            epoch_id: str,
            onset_mono_ms: float,
        ) -> str | None:
            nonlocal onset_gated
            if not onset_gated and turn_id == turns["A"]:
                onset_gated = True
                entered.set()
                assert gate.wait(8.0)
                return "stale-transcript-generation"
            return real_record_onset(store, session_id, turn_id, epoch_id, onset_mono_ms)

        monkeypatch.setattr(presentation, "record_capture_onset", gated_record_onset)

    real_runner = WorkerRunner

    class _ConcurrentRunner:
        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            transport = _FakeTransport.current
            assert worker is not None
            assert transport is not None
            handle = cast(_AppMessageHandler, transport.handlers["on_app_message"])
            real_queue = worker.queue_frames

            async def queue(frames: list[Frame], *args: object, **kwargs: object) -> None:
                batch = list(frames)
                await real_queue(batch, *args, **kwargs)  # pyright: ignore[reportArgumentType]
                for frame in batch:
                    msg = getattr(frame, "message", None)
                    if isinstance(msg, dict):
                        payload = cast("dict[str, object]", msg)
                        if payload.get("type") == "audio_turn_ack":
                            acks.append([
                                str(payload["turn_id"]),
                                payload["status"],
                                payload.get("reason") or payload.get("acceptance"),
                            ])

            monkeypatch.setattr(worker, "queue_frames", queue)
            await handle(
                transport,
                {"type": "client_ready", "capabilities": ["durable_voice_acceptance_v1"]},
                "test-client",
            )

            async def send(key: str, phase: str) -> None:
                onset = ("epoch-parity", 42.0) if (case == "onset" and key == "A" and phase == "begin") else None
                await handle(
                    transport,
                    _audio_message(
                        turns[key],
                        phase,
                        pcm=pcm_by_key[key] if phase == "chunk" else None,
                        onset=onset,
                    ),
                    "test-client",
                )

            async def overlap(first_phase: str, followers: list[tuple[str, str]]) -> None:
                leader = asyncio.create_task(send("A", first_phase))
                pending = [leader]
                try:
                    assert await asyncio.to_thread(entered.wait, 3.0)
                    for key, phase in followers:
                        follower = asyncio.create_task(send(key, phase))
                        pending.append(follower)
                        await _assert_queued(follower, admit)
                finally:
                    gate.set()
                    await asyncio.wait_for(asyncio.gather(*pending), 5.0)

            if case == "begin":
                await overlap("begin", [("A", "chunk")])
            elif case == "onset":
                await overlap("begin", [("A", "chunk"), ("A", "end")])
            else:
                await send("A", "begin")
                await send("A", "chunk")

            if case == "end_before_chunk":
                await overlap("end", [("B", "begin")])
            elif case == "end_after_chunk":
                await overlap("end", [("B", "begin"), ("B", "chunk")])
            elif case == "onset":
                await send("B", "begin")
            else:
                await send("A", "end")
                await send("B", "begin")

            if case != "end_after_chunk":
                await send("B", "chunk")
            await send("B", "end")

            store = MemoryStore(data_dir)
            for key, turn_id in turns.items():
                row = store.voice_intake(turn_id)
                if row is None or row.pcm is None:
                    stored_source[key] = None
                else:
                    assert row.sha256 == hashlib.sha256(row.pcm).hexdigest()
                    stored_source[key] = next(
                        (src for src, raw in pcm_by_key.items() if raw == row.pcm),
                        "unexpected",
                    )

            await worker.queue_frames([EndFrame()])
            await self._runner.run()

    monkeypatch.setattr(pipeline, "WorkerRunner", _ConcurrentRunner)
    restore = peer_admission.install(admit)
    try:
        with finalizing_runner(5.0) as runner:
            runner.run(pipeline.run_bot(cast(SmallWebRTCConnection, _FakeConnection()), new_session=True))
    finally:
        restore()

    assert len(admit_calls) == 5
    if case == "onset":
        # Stale onset rejection during begin must beat concurrent chunk+end so A is refused invalid_session.
        assert stored_source == {"A": None, "B": "B"}, (case, stream, stored_source, acks)
        assert acks == [
            [turns["A"], "rejected", "invalid_session"],
            [turns["B"], "accepted", "durable_audio"],
        ], (case, stream, acks)
    else:
        assert stored_source == {"A": "A", "B": "B"}, (case, stream, stored_source, acks)
        # Require original arrival ACK order with full turn IDs, never sorted(acks).
        assert acks == [
            [turns["A"], "accepted", "durable_audio"],
            [turns["B"], "accepted", "durable_audio"],
        ], (case, stream, acks)


@pytest.mark.parametrize("stream", ["0", "1"])
def test_client_ready_negotiation_orders_ahead_of_concurrent_audio_turn(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    stream: str,
) -> None:
    """`audio_turn` arriving while `client_ready` awaits admission must see negotiated capabilities."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_AUTH", "required")
    monkeypatch.setenv("THERAPY_VOICE_STREAM_V2", stream)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)

    turn_a = f"parity-ready-{stream}-A"
    gate = threading.Event()
    entered = threading.Event()
    calls = 0
    acks: list[list[object]] = []

    def admit(pc_id: str) -> bool:
        nonlocal calls
        assert pc_id == "test-pc"
        calls += 1
        if calls == 1:
            entered.set()
            assert gate.wait(8.0)
        return True

    real_runner = WorkerRunner

    class _Runner:
        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            transport = _FakeTransport.current
            assert worker is not None
            assert transport is not None
            handle = cast(_AppMessageHandler, transport.handlers["on_app_message"])
            real_queue = worker.queue_frames

            async def queue(frames: list[Frame], *args: object, **kwargs: object) -> None:
                batch = list(frames)
                await real_queue(batch, *args, **kwargs)  # pyright: ignore[reportArgumentType]
                for frame in batch:
                    msg = getattr(frame, "message", None)
                    if isinstance(msg, dict):
                        payload = cast("dict[str, object]", msg)
                        if payload.get("type") == "audio_turn_ack":
                            acks.append([
                                str(payload["turn_id"]),
                                payload["status"],
                                payload.get("reason") or payload.get("acceptance"),
                            ])

            monkeypatch.setattr(worker, "queue_frames", queue)
            ready_task = asyncio.create_task(
                handle(
                    transport,
                    {"type": "client_ready", "capabilities": ["durable_voice_acceptance_v1"]},
                    "test-client",
                )
            )
            pending = [ready_task]
            try:
                assert await asyncio.to_thread(entered.wait, 3.0)
                for phase in ("begin", "chunk", "end"):
                    t = asyncio.create_task(
                        handle(
                            transport,
                            _audio_message(turn_a, phase, pcm=_PCM_A if phase == "chunk" else None),
                            "test-client",
                        )
                    )
                    pending.append(t)
                    await _assert_queued(t, admit)
            finally:
                gate.set()
                await asyncio.wait_for(asyncio.gather(*pending), 5.0)

            await worker.queue_frames([EndFrame()])
            await self._runner.run()

    monkeypatch.setattr(pipeline, "WorkerRunner", _Runner)
    restore = peer_admission.install(admit)
    try:
        with finalizing_runner(5.0) as runner:
            runner.run(pipeline.run_bot(cast(SmallWebRTCConnection, _FakeConnection()), new_session=True))
    finally:
        restore()

    row = MemoryStore(data_dir).voice_intake(turn_a)
    assert row is not None
    assert row.pcm == _PCM_A
    assert acks == [[turn_a, "accepted", "durable_audio"]], acks


def test_post_detach_suspension_never_deadlocks_next_turn_under_auth_admission(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """Ingress lock must release right after detach so post-detach DB waits never block turn B."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_AUTH", "required")
    monkeypatch.setenv("THERAPY_VOICE_STREAM_V2", "0")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _FakeTransport)

    turn_a = "parity-post-detach-A"
    turn_b = "parity-post-detach-B"
    lookup_started = asyncio.Event()
    release_lookup = asyncio.Event()
    real_run_in_thread = pipeline.run_in_thread
    gated = False

    async def gated_run_in_thread[**P, R](
        workload_class: pipeline.WorkloadClass,
        func: Callable[P, R],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        nonlocal gated
        if (
            not gated
            and getattr(func, "__qualname__", "") == "MemoryStore.voice_intake"
            and args == (turn_a,)
        ):
            gated = True
            lookup_started.set()
            await release_lookup.wait()
        return await real_run_in_thread(workload_class, func, *args, **kwargs)

    monkeypatch.setattr(pipeline, "run_in_thread", gated_run_in_thread)
    acks: list[list[object]] = []
    real_runner = WorkerRunner

    class _Runner:
        def __init__(self, *, handle_sigint: bool) -> None:
            self._runner = real_runner(handle_sigint=handle_sigint)
            self._worker: PipelineWorker | None = None

        async def add_workers(self, worker: PipelineWorker) -> None:
            self._worker = worker
            await self._runner.add_workers(worker)

        async def run(self) -> None:
            worker = self._worker
            transport = _FakeTransport.current
            assert worker is not None
            assert transport is not None
            handle = cast(_AppMessageHandler, transport.handlers["on_app_message"])
            real_queue = worker.queue_frames

            async def queue(frames: list[Frame], *args: object, **kwargs: object) -> None:
                batch = list(frames)
                await real_queue(batch, *args, **kwargs)  # pyright: ignore[reportArgumentType]
                for frame in batch:
                    msg = getattr(frame, "message", None)
                    if isinstance(msg, dict):
                        payload = cast("dict[str, object]", msg)
                        if payload.get("type") == "audio_turn_ack":
                            acks.append([
                                str(payload["turn_id"]),
                                payload["status"],
                                payload.get("reason") or payload.get("acceptance"),
                            ])

            monkeypatch.setattr(worker, "queue_frames", queue)
            await handle(
                transport,
                {"type": "client_ready", "capabilities": ["durable_voice_acceptance_v1"]},
                "test-client",
            )
            await handle(transport, _audio_message(turn_a, "begin"), "test-client")
            await handle(transport, _audio_message(turn_a, "chunk", pcm=_PCM_A), "test-client")
            end_a = asyncio.create_task(handle(transport, _audio_message(turn_a, "end"), "test-client"))
            try:
                await asyncio.wait_for(lookup_started.wait(), timeout=2.0)
                await asyncio.wait_for(
                    handle(transport, _audio_message(turn_b, "begin"), "test-client"),
                    timeout=2.0,
                )
                await asyncio.wait_for(
                    handle(transport, _audio_message(turn_b, "chunk", pcm=_PCM_B), "test-client"),
                    timeout=2.0,
                )
            finally:
                release_lookup.set()
            await asyncio.wait_for(end_a, timeout=3.0)
            await asyncio.wait_for(
                handle(transport, _audio_message(turn_b, "end"), "test-client"),
                timeout=3.0,
            )
            await worker.queue_frames([EndFrame()])
            await self._runner.run()

    monkeypatch.setattr(pipeline, "WorkerRunner", _Runner)
    restore = peer_admission.install(lambda pc_id: pc_id == "test-pc")
    try:
        with finalizing_runner(5.0) as runner:
            runner.run(pipeline.run_bot(cast(SmallWebRTCConnection, _FakeConnection()), new_session=True))
    finally:
        restore()

    store = MemoryStore(data_dir)
    row_a = store.voice_intake(turn_a)
    row_b = store.voice_intake(turn_b)
    assert row_a is not None
    assert row_a.pcm == _PCM_A
    assert row_b is not None
    assert row_b.pcm == _PCM_B
    assert acks == [
        [turn_a, "accepted", "durable_audio"],
        [turn_b, "accepted", "durable_audio"],
    ], acks


@pytest.mark.parametrize("stream", ["0", "1"])
def test_authenticated_buffered_voice_intake_and_stream_v2_flag_parity(
    clean_app_singletons: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stream: str,
) -> None:
    """Verify `THERAPY_AUTH=required` + `THERAPY_VOICE_STREAM_V2=0/1` HTTP upload & WS gate parity."""
    del clean_app_singletons
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_AUTH", "required")
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setenv("THERAPY_VOICE_WORKERS", "1")
    monkeypatch.setenv("THERAPY_VOICE_STREAM_V2", stream)

    if stream == "0":
        assert "voice_stream_v2" not in stream_ingest.advertised()
    else:
        assert "voice_stream_v2" in stream_ingest.advertised()

    with TestClient(app_mod.app) as raw_client:
        client = cast(HttpTestClient, raw_client)
        cat = catalog_for(tmp_path)
        inv1, _ = cat.create_invitation(ttl_seconds=3600, owner=True)
        acct1 = cat.sign_in_with_provider("parity", "sub-1", "p1@example.test", invitation=inv1)
        inv2, _ = cat.create_invitation(ttl_seconds=3600, owner=False)
        acct2 = cat.sign_in_with_provider("parity", "sub-2", "p2@example.test", invitation=inv2)
        c1 = {"Cookie": f"{SESSION_COOKIE}={cat.issue_session(acct1, method='parity')}"}
        c2 = {"Cookie": f"{SESSION_COOKIE}={cat.issue_session(acct2, method='parity')}"}

        acct1_root = cat.active_account_root(acct1) or tmp_path
        stored_sid = MemoryStore(acct1_root).create_session(persona="luna")
        unstored_sid = uuid.uuid4().hex

        pcm_a = struct.pack("<8000h", *([1200] * 8000))
        pcm_b = struct.pack("<8000h", *([2400] * 8000))
        pcm_bad = struct.pack("<8000h", *([-900] * 8000))
        pcm_ws = _ws_speech(4000, seed=7)
        hdr = {"Content-Type": "application/octet-stream", "X-Therapy-Sample-Rate": "16000"}

        if stream == "0":
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with raw_client.websocket_connect("/api/voice/stream", headers=c1):
                    pass
            assert exc_info.value.code == 1008
        else:
            with raw_client.websocket_connect("/api/voice/stream", headers=c1) as ws:
                ws.send_json({
                    "type": "hello",
                    "version": 1,
                    "capabilities": [CAPABILITY, META_CAPABILITY],
                })
                hello = ws.receive_json()
                assert hello["type"] == "hello"
                assert hello["version"] == 1
                assert CAPABILITY in hello.get("capabilities", [])
                assert META_CAPABILITY in hello.get("capabilities", [])
                ws.send_json({
                    "type": "turn_begin",
                    "turn_id": "t-ws",
                    "session_id": stored_sid,
                    "slot": 0,
                    "rate": 16_000,
                    "live": False,
                    "capture": _WS_CAPTURE,
                    "capture_mode": "manual",
                })
                progress = ws.receive_json()
                assert progress["type"] == "turn_progress"
                assert progress["turn_id"] == "t-ws"
                assert "refused" not in progress
                assert progress["acked_samples"] == 0
                for start, chunk in _ws_frames(pcm_ws):
                    ws.send_bytes(encode_binary(BinaryFrame(slot=0, first_sample=start, pcm=chunk)))
                ws.send_json({
                    "type": "turn_end",
                    "turn_id": "t-ws",
                    "first_sample": 0,
                    "end_sample": 4000,
                    "sha256": hashlib.sha256(pcm_ws).hexdigest(),
                })
                ack: dict[str, object] | None = None
                for _ in range(16):
                    msg = ws.receive_json()
                    if msg.get("type") == "turn_progress":
                        assert msg.get("turn_id") == "t-ws"
                        assert "refused" not in msg
                        continue
                    ack = msg
                    break
                assert ack is not None
                assert ack["type"] == "audio_turn_ack"
                assert ack["turn_id"] == "t-ws"
                assert ack["session_id"] == stored_sid
                assert ack["status"] == "accepted"
                assert ack["acceptance"] == "durable_audio"

        # Unstored session with existing=1 returns 404 (forces same-opening DataChannel fallback).
        r_unstored = client.post(
            f"/api/sessions/{unstored_sid}/voice-turns/t-unstored?existing=1",
            content=pcm_a,
            headers={**c1, **hdr},
        )
        assert r_unstored.status_code == 404, (r_unstored.status_code, r_unstored.text)

        # Stored session: 202 initial, 202 lost-ACK idempotent retry, 409 conflict, 202 B, 403 cross-account.
        r_a1 = client.post(
            f"/api/sessions/{stored_sid}/voice-turns/t-a?existing=1",
            content=pcm_a,
            headers={**c1, **hdr},
        )
        assert r_a1.status_code == 202, (r_a1.status_code, r_a1.text)
        r_a2 = client.post(
            f"/api/sessions/{stored_sid}/voice-turns/t-a?existing=1",
            content=pcm_a,
            headers={**c1, **hdr},
        )
        assert r_a2.status_code == 202, (r_a2.status_code, r_a2.text)
        r_conflict = client.post(
            f"/api/sessions/{stored_sid}/voice-turns/t-a?existing=1",
            content=pcm_bad,
            headers={**c1, **hdr},
        )
        assert r_conflict.status_code == 409, (r_conflict.status_code, r_conflict.text)
        r_b = client.post(
            f"/api/sessions/{stored_sid}/voice-turns/t-b?existing=1",
            content=pcm_b,
            headers={**c1, **hdr},
        )
        assert r_b.status_code == 202, (r_b.status_code, r_b.text)
        r_cross = client.post(
            f"/api/sessions/{stored_sid}/voice-turns/t-c?existing=1",
            content=pcm_b,
            headers={**c2, **hdr, "X-Therapy-Account": acct1},
        )
        assert r_cross.status_code == 403, (r_cross.status_code, r_cross.text)

        expected_rows = (
            [("t-ws", pcm_ws, 16_000, 1), ("t-a", pcm_a, 16_000, 2), ("t-b", pcm_b, 16_000, 3)]
            if stream == "1"
            else [("t-a", pcm_a, 16_000, 1), ("t-b", pcm_b, 16_000, 2)]
        )
        with sqlite3.connect(database_path(acct1_root)) as conn:
            rows = conn.execute(
                "SELECT client_turn_id, pcm, sample_rate, session_ordinal "
                "FROM voice_intake ORDER BY session_ordinal"
            ).fetchall()
        assert rows == expected_rows, rows
