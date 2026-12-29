"""Exercise the local deploy control and the client paths that remain live during a swap."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from tests.utils.type_contracts import HttpTestClient
from tests.utils.voice_stream_client import CAPTURE
from therapy.extensions import Extension
from therapy.server import app as server
from therapy.server.supervision import SUPERVISION
from therapy.voice.stream_wire import CAPABILITY

CONTROL = "/_deploy/drain"


@pytest.fixture
def running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[HttpTestClient]:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setenv("THERAPY_VOICE_WORKERS", "1")
    monkeypatch.setenv("THERAPY_OTEL_ENABLED", "0")
    monkeypatch.delenv("THERAPY_AUTH", raising=False)
    SUPERVISION.reset()
    token = Path(f"/tmp/therapy-drain-{os.getpid()}.token")
    try:
        with TestClient(server.app, client=("127.0.0.1", 12345)) as client:
            yield cast(HttpTestClient, client)
        assert not token.exists()
    finally:
        SUPERVISION.reset()


def authorize(client: HttpTestClient) -> None:
    token = Path(f"/tmp/therapy-drain-{os.getpid()}.token")
    assert token.is_file()
    assert token.stat().st_mode & 0o777 == 0o600
    client.headers["Authorization"] = f"Bearer {token.read_text()}"


def test_only_local_control_can_freeze_mutations(running: HttpTestClient) -> None:
    assert running.post(CONTROL).status_code == 403
    authorize(running)
    for header in ("Forwarded", "X-Forwarded-For"):
        assert running.post(CONTROL, headers={header: "127.0.0.1"}).status_code == 403
    remote = cast(HttpTestClient, TestClient(server.app, client=("192.0.2.3", 1)))
    assert remote.post(CONTROL, headers=running.headers).status_code == 403
    assert running.get(CONTROL).json()["inflight_http"] == 0
    assert running.post(CONTROL).json()["draining"]
    assert running.put(CONTROL).json()["draining"]
    assert running.get("/ready").json()["checks"]["scheduler"] == "draining"
    assert (
        running.get("/api/data/destructive-readiness").json()["code"]
        == "drain_in_progress"
    )
    destructive = running.request("DELETE", "/api/data", json={"confirmation": "DELETE EVERYTHING"})
    assert destructive.status_code == 409
    assert destructive.json()["code"] == "drain_in_progress"
    for method, path in (
        ("POST", "/api/offer"),
        ("POST", "/api/turn"),
        ("POST", "/api/sessions/s/voice-turns/t"),
        ("POST", "/api/proactivity/jobs/job/discuss"),
        ("POST", "/api/insights/insight/discuss"),
        ("PATCH", "/api/profile"),
    ):
        response = running.request(method, path)
        assert response.status_code == 503, path
        assert response.headers["retry-after"] == "5"
        assert response.json() == {"detail": {"reason": "warming"}}
    for path in (
        "/api/auth/presence",
        "/api/session/bootstrap",
        "/_shell/test",
        "/health",
        "/ready",
    ):
        assert running.post(path).status_code != 503
    assert running.get("/health").status_code == 200
    assert not running.delete(CONTROL).json()["draining"]
    assert running.get("/api/data/destructive-readiness").status_code == 200
    assert running.put(CONTROL).status_code == 409


def test_expiry_resumes_maintenance_erases_and_extensions(
    running: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    authorize(running)
    handles = server._serving_handles  # pyright: ignore[reportPrivateUsage]
    assert handles
    assert handles.capture_runtime
    capture = handles.capture_runtime
    monitor, writer, watch = capture.monitor, capture.writer, capture.stall_watch
    assert monitor is not None
    monkeypatch.setattr(server, "_DRAIN_TTL_S", 0.25)
    monkeypatch.setattr(server, "auth_required", lambda: True)
    erases = threading.Event()

    async def recover() -> None:
        erases.set()

    monkeypatch.setattr(server, "_finish_interrupted_erases", recover)
    prepare, resume = AsyncMock(), AsyncMock()
    ext = Extension(
        prepare_drain=prepare, resume_active=resume, is_quiescent=lambda: False
    )
    monkeypatch.setattr(server, "get_extensions", lambda: (ext,))
    status = running.post(CONTROL).json()
    assert status["draining"]
    assert not status["is_quiescent"]
    prepare.assert_awaited_once()
    assert monitor.done()
    assert capture.monitor is None
    assert handles.scheduler is None
    assert erases.wait(5)
    assert not running.get(CONTROL).json()["draining"]
    resume.assert_awaited_once()
    assert handles.scheduler is not None
    assert capture.monitor is not None
    assert capture.monitor is not monitor
    assert not capture.monitor.done()
    assert capture.writer is writer
    assert capture.stall_watch is watch
    assert server.voice_stream_hub.accepting_new_turns


def test_claimed_check_in_blocks_drain_without_a_second_scheduler(
    running: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    authorize(running)
    from therapy.dialogue.outreach import ProactivityScheduler

    claimed, finish, resumed = threading.Event(), threading.Event(), threading.Event()

    class CheckIn:
        def tick(self) -> int:
            claimed.set()
            finish.wait(10)
            return 1

    async def start_claim() -> None:
        handles = server._serving_handles  # pyright: ignore[reportPrivateUsage]
        assert handles
        assert handles.scheduler
        assert await handles.scheduler.stop_and_join(handles.scheduler_task)
        handles.scheduler = ProactivityScheduler(CheckIn())
        handles.scheduler_task = asyncio.create_task(handles.scheduler.run())

    portal = cast(TestClient, running).portal
    assert portal
    portal.call(start_claim)
    assert claimed.wait(3)
    monkeypatch.setattr(server, "_DRAIN_JOIN_S", 0.05)

    def next_tick(_service: object) -> int:
        resumed.set()
        return 0

    monkeypatch.setattr(server._EveryAccountsOutreach, "tick", next_tick)  # pyright: ignore[reportPrivateUsage]
    try:
        assert running.post(CONTROL).status_code == 409
        assert not running.get(CONTROL).json()["draining"]
        assert not resumed.wait(0.1)
    finally:
        finish.set()
    assert resumed.wait(5)


def test_drain_keeps_an_open_voice_stream_and_refuses_a_new_turn(
    running: HttpTestClient,
) -> None:
    authorize(running)
    with cast(TestClient, running).websocket_connect("/api/voice/stream") as ws:
        ws.send_json({"type": "hello", "version": 1, "capabilities": [CAPABILITY]})
        assert ws.receive_json()["type"] == "hello"
        begin = {
            "type": "turn_begin",
            "turn_id": "active",
            "session_id": "a" * 32,
            "slot": 0,
            "rate": 16000,
            "live": True,
            "capture": CAPTURE,
        }
        ws.send_json(begin)
        assert ws.receive_json()["acked_samples"] == 0
        status = running.post(CONTROL).json()
        assert status["open_stream_turns"] > 0
        assert not status["is_quiescent"]
        ws.send_json(dict(begin, turn_id="late", slot=1))
        assert ws.receive_json()["refused"] == "warming"
        assert not running.delete(CONTROL).json()["draining"]
        ws.send_json(dict(begin, turn_id="retry", slot=2))
        assert ws.receive_json()["acked_samples"] == 0
    portal = cast(TestClient, running).portal
    assert portal
    for turn_id in ("active", "retry"):
        portal.call(server.voice_stream_hub.discard, "a" * 32, turn_id)


def test_main_closes_both_provider_pools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    close_llm, close_tts = AsyncMock(), AsyncMock()
    monkeypatch.setattr("therapy.dialogue.llm_transport.close_llm_clients", close_llm)
    monkeypatch.setattr(
        "therapy.speech.providers.close_elevenlabs_transports", close_tts
    )
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setenv("THERAPY_VOICE_WORKERS", "1")
    with TestClient(server.app) as client:
        assert cast(HttpTestClient, client).get("/health").status_code == 200
    close_llm.assert_awaited_once()
    close_tts.assert_awaited_once()


def test_interrupted_upload_is_counted_until_disconnect(
    running: HttpTestClient,
) -> None:
    from starlette.requests import ClientDisconnect
    from starlette.types import Message, Scope

    authorize(running)
    started = threading.Event()
    disconnect = asyncio.Event()

    async def upload() -> None:
        scope: Scope = {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "query_string": b"",
            "path": "/api/sessions/" + "a" * 32 + "/voice-turns/upload",
            "headers": [(b"content-type", b"application/octet-stream")],
        }

        async def receive() -> Message:
            if not started.is_set():
                started.set()
                return {"type": "http.request", "body": b"partial", "more_body": True}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        await server.app(scope, receive, AsyncMock())

    portal = cast(TestClient, running).portal
    assert portal
    task = portal.start_task_soon(upload)
    try:
        assert started.wait(3)
        status = running.post(CONTROL).json()
        assert not status["is_quiescent"]
        assert status["inflight_http"] == 1
    finally:
        portal.call(disconnect.set)
    with pytest.raises(ClientDisconnect):
        task.result(5)
    assert running.get(CONTROL).json()["inflight_http"] == 0
    assert not running.delete(CONTROL).json()["draining"]


def test_explicit_abort_restarts_export_on_the_existing_journal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setenv("THERAPY_VOICE_WORKERS", "1")
    monkeypatch.setenv("THERAPY_INTERACTION_BACKEND", "phoenix")
    monkeypatch.setenv("THERAPY_OTLP_RESTRICTED_ENDPOINT", "http://127.0.0.1:1")
    from therapy.observability import telemetry
    from therapy.observability.config import ObservabilityConfig

    shutdowns: list[Mock] = []
    make_exporter = telemetry.make_interaction_exporter

    def track(config: ObservabilityConfig) -> telemetry.PhoenixInteractionExporter:
        exporter = make_exporter(config)
        assert exporter
        for resource in (exporter._provider, exporter._exporter):  # pyright: ignore[reportPrivateUsage]
            shutdown = Mock(wraps=resource.shutdown)
            monkeypatch.setattr(resource, "shutdown", shutdown)
            shutdowns.append(shutdown)
        return exporter

    monkeypatch.setattr(telemetry, "make_interaction_exporter", track)
    with TestClient(server.app, client=("::1", 8000)) as raw:
        client = cast(HttpTestClient, raw)
        authorize(client)
        handles = server._serving_handles  # pyright: ignore[reportPrivateUsage]
        assert handles
        capture = handles.capture_runtime
        assert capture
        worker, store = capture.worker, capture.store
        assert worker
        assert store
        assert client.post(CONTROL).json()["draining"]
        assert capture.worker is None
        assert [stop.call_count for stop in shutdowns] == [1, 1]
        assert not client.delete(CONTROL).json()["draining"]
        assert capture.worker is not None
        assert capture.worker is not worker
        assert capture.store is store
    assert [stop.call_count for stop in shutdowns] == [1, 1, 1, 1]


def test_drain_forwards_owner_departure_and_pending_replies(
    running: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.suites.integration.test_offer_api import FakeVoiceGateway

    gateway = FakeVoiceGateway()
    monkeypatch.setitem(server.app.dependency_overrides, server.get_voice_gateway, lambda: gateway)
    authorize(running)
    assert running.post(CONTROL).json()["draining"]
    response = running.post(
        "/api/voice/disconnect?owner_left=true&pc_id=peer&pending_turn=one&pending_turn=two"
    )
    assert response.json() == {"disconnected": True}
    assert gateway.disconnected == ["peer"]
    assert gateway.owner_left == [True]
    assert gateway.pending_turn_ids == [("one", "two")]


@pytest.mark.parametrize("case", ["signed_out", "cross_site", "owner", "member", "remove", "restore", "delete"])
def test_drain_preserves_account_and_destructive_responses(
    running: HttpTestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
) -> None:
    from tests.suites.integration.test_accounts_api import (
        _accounts,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.accounts_mode import accounts_required

    with accounts_required(monkeypatch):
        accounts = _accounts(tmp_path, running)
        authorize(running)
        assert running.post(CONTROL).json()["draining"]
        if case == "signed_out":
            response = accounts.anonymous.post("/api/turn")
            assert response.status_code == 401
            assert response.json()["detail"] == "signed_out"
        elif case == "cross_site":
            response = accounts.owner.post("/api/turn", headers={"Sec-Fetch-Site": "cross-site"})
            assert response.status_code == 403
            assert response.json()["detail"] == "cross_site"
        elif case == "owner":
            response = accounts.owner.post("/api/turn")
            assert response.status_code == 503
            assert response.json() == {"detail": {"reason": "warming"}}
        else:
            if case == "restore":
                response = accounts.owner.post("/api/data/restore")
            elif case == "member":
                response = accounts.member.request(
                    "DELETE", "/api/auth/account", json={"confirmation": "DELETE MY ACCOUNT"}
                )
            else:
                path = "/api/data" if case == "delete" else f"/api/auth/accounts/{accounts.member_root.name}"
                response = accounts.owner.request("DELETE", path, json={"confirmation": "DELETE EVERYTHING"})
            assert response.status_code == 409, response.text
            assert response.json()["code"] == "drain_in_progress"
        assert not running.delete(CONTROL).json()["draining"]


def test_timed_out_archive_scan_is_replaced_on_abort(
    running: HttpTestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, wait_until: Callable[..., None]
) -> None:
    import sqlite3
    from contextlib import closing

    from therapy.memory import MemoryStore
    from therapy.observability import audio_quality

    authorize(running)
    handles = server._serving_handles  # pyright: ignore[reportPrivateUsage]
    assert handles
    original = handles.archive_quality
    assert original
    blocked, release, replacement, retired = (threading.Event() for _ in range(4))
    close = original.close_descriptors

    def closed() -> None:
        close()
        retired.set()

    def hold_before_commit(*_args: object) -> None:
        blocked.set()
        release.wait(15)

    def replacement_scan(*_args: object) -> None:
        replacement.set()

    store = MemoryStore(tmp_path)

    def state() -> str:
        with closing(sqlite3.connect(store.db_path)) as db:
            return db.execute("SELECT state FROM archived_audio_quality WHERE turn_id=?", (turn,)).fetchone()[0]

    monkeypatch.setattr(original, "close_descriptors", closed)
    monkeypatch.setattr(audio_quality, "_publish_measurement", hold_before_commit)
    monkeypatch.setattr(server, "_DRAIN_JOIN_S", 0.1)
    turn = store.add_turn(store.create_session(), "user", "voice", "en", "held", audio=b"\x90\x01" * 800)
    try:
        assert blocked.wait(3)
        # Only the retired observer may finish this row.
        monkeypatch.setattr(audio_quality.ArchiveQualityService, "_scan", replacement_scan)
        assert running.post(CONTROL).status_code == 409
        assert not running.get(CONTROL).json()["draining"]
        assert replacement.wait(3)
        assert handles.archive_quality is not original
        retry = running.post(CONTROL)
        assert state() == "pending"
        assert retry.status_code == 409, retry.text
        status = running.get(CONTROL).json()
        assert status["pending_closings"] == 1
        assert not status["is_quiescent"]
    finally:
        release.set()
    assert retired.wait(3)
    wait_until(lambda: original.is_stopped)
    assert state() == "analyzed"
    status = running.post(CONTROL).json()
    assert status["draining"]
    assert status["pending_closings"] == 0
    assert status["is_quiescent"], str(status)
