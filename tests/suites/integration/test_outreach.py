"""Persistent proactivity delivery, restart, safety, and channel integration."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import secrets
import sqlite3
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from tests.utils.type_contracts import MetricCall
from therapy.dialogue.outreach import (
    OutreachJob,
    ProactivityScheduler,
    ProactivityService,
    VapidKeys,
    WebPushSender,
    answer_payload,
)
from therapy.knowledge.insight import InsightService
from therapy.knowledge.research import ReadingSuggestion, ResearchKB
from therapy.knowledge.user_model import UserModel


def _discard_push(
    subscription: dict[str, object], payload: str, *, urgency: str = "normal", ttl: int = 0
) -> None:
    del subscription, payload, urgency


def _settings(
    service: ProactivityService,
    channel: Literal["push", "greeting", "check_in", "digest"],
    *,
    enabled: bool = True,
    timezone: str = "UTC",
    quiet_start: str = "22:00",
    quiet_end: str = "08:00",
    schedule_time: str = "18:00",
    schedule_day: int = 6,
    frequency: Literal["daily", "weekly"] = "weekly",
    topic: str | None = None,
) -> None:
    service.update_settings(
        channel,
        enabled=enabled,
        timezone=timezone,
        quiet_start=quiet_start,
        quiet_end=quiet_end,
        schedule_time=schedule_time,
        schedule_day=schedule_day,
        frequency=frequency,
        topic=topic,
    )


def _proposal(model: UserModel, statement: str = "Late meetings drain energy.") -> int:
    claim_id: int | None = None
    for index in range(3):
        claim_id = model.upsert_node(
            "pattern",
            statement,
            session_id=f"session-{index}",
            evidence_key=f"evidence-{index}",
        )
    assert claim_id is not None
    assert model.propose(claim_id)
    return claim_id


def test_channels_default_off_and_settings_validate_iana_zone(tmp_path: Path) -> None:
    service = ProactivityService(tmp_path, push_sender=_discard_push)

    assert [item["enabled"] for item in service.settings()] == [False] * 4

    with pytest.raises(ValueError, match="IANA timezone"):
        _settings(service, "check_in", timezone="Not/AZone")


def test_scheduler_survives_restart_and_period_job_is_idempotent(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    first = ProactivityService(tmp_path, push_sender=_discard_push)
    _settings(
        first,
        "check_in",
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time="19:00",
        frequency="daily",
        topic="weekly planning",
    )

    assert first.ensure_scheduled(now) == 1
    assert first.ensure_scheduled(now) == 0

    restarted = ProactivityService(tmp_path, push_sender=_discard_push)
    assert restarted.ensure_scheduled(now) == 0
    assert len(restarted.jobs()) == 1
    assert restarted.tick(now=now) == 1
    assert restarted.jobs()[0]["state"] == "delivered"
    assert restarted.in_app_messages()[0]["channel"] == "check_in"


def test_scheduler_loop_survives_repeated_tick_failures_and_stops_cleanly(
    tmp_path: Path, metric_calls: list[MetricCall], monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.observability.logging import BroadJsonFormatter

    service = ProactivityService(tmp_path, push_sender=_discard_push)
    tick_calls = 0

    def fail_tick() -> int:
        nonlocal tick_calls
        tick_calls += 1
        raise RuntimeError("private-scheduler-failure-canary")

    monkeypatch.setattr(service, "tick", fail_tick)

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(
        BroadJsonFormatter(service_version="0.1.0", environment="test")
    )
    logger = logging.getLogger("therapy.broad")
    previous_handlers = logger.handlers
    previous_level = logger.level
    previous_propagate = logger.propagate
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False

    async def scenario() -> None:
        scheduler = ProactivityScheduler(service)
        scheduler.interval_seconds = 0.01
        task = asyncio.create_task(scheduler.run())
        deadline = asyncio.get_running_loop().time() + 1.0
        while tick_calls < 3 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert tick_calls >= 3
        assert not task.done()
        scheduler.stop()
        await asyncio.wait_for(task, timeout=0.5)

    try:
        asyncio.run(scenario())
    finally:
        logger.handlers = previous_handlers
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate

    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    failures = [
        event for event in events if event["event.name"] == "scheduler.tick_failed"
    ]
    assert len(failures) == tick_calls
    assert all(event["outcome"] == "error" for event in failures)
    assert all(event["error.type"] == "RuntimeError" for event in failures)
    assert (
        sum(
            1
            for name, value, attrs in metric_calls
            if name == "therapy_proactivity_ticks_total"
            and value == 1
            and attrs == {"outcome": "error"}
        )
        == tick_calls
    )
    broad_payload = stream.getvalue()
    assert "private-scheduler-failure-canary" not in broad_payload
    assert "/Users/" not in broad_payload


def test_scheduler_hanging_tick_respects_bounded_task_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def hang_tick() -> int:
        started.set()
        try:
            release.wait()
        finally:
            finished.set()
        return 0

    monkeypatch.setattr(service, "tick", hang_tick)

    async def scenario() -> None:
        scheduler = ProactivityScheduler(service)
        task = asyncio.create_task(scheduler.run())
        try:
            assert await asyncio.to_thread(started.wait, 1.0)
            scheduler.stop()
            before = asyncio.get_running_loop().time()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(task, timeout=0.05)
            assert asyncio.get_running_loop().time() - before < 0.5
            assert task.cancelled()
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 1.0)
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_delivery_rechecks_never_initiate_immediately_before_send(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _settings(
        service,
        "check_in",
        quiet_start="00:00",
        quiet_end="00:00",
        topic="family conflict",
    )
    job_id = service.enqueue(
        "check_in",
        datetime.now(UTC),
        idempotency_key="guarded",
        topic="family conflict",
    )
    model.add_boundary("never_initiate", "family")

    job = service.deliver(job_id)

    assert job["state"] == "suppressed"
    assert job["result"] == {"reason": "never_initiate"}
    assert service.in_app_messages() == []


def test_overnight_quiet_hours_postpone_across_dst_zone(tmp_path: Path) -> None:
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _settings(
        service,
        "check_in",
        timezone="America/New_York",
        quiet_start="22:00",
        quiet_end="08:00",
        topic="planning",
    )
    # 01:30 local on the 2026 fall-back date is quiet regardless of fold.
    now = datetime(2026, 11, 1, 5, 30, tzinfo=UTC)
    job_id = service.enqueue("check_in", now, idempotency_key="dst", topic="planning")

    job = service.deliver(job_id, now=now)

    assert job["state"] == "retry"
    assert job["attempt_count"] == 0
    next_attempt_at = job["next_attempt_at"]
    assert isinstance(next_attempt_at, str)
    assert datetime.fromisoformat(next_attempt_at) > now


def test_push_is_encrypted_adapter_payload_without_sensitive_statement(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    statement = "A private but allowed recurring pattern."
    _proposal(model, statement)
    deliveries: list[tuple[dict[str, object], str]] = []
    service = ProactivityService(
        tmp_path,
        model=model,
        push_sender=lambda subscription, payload, *, urgency="normal", ttl=0: deliveries.append(
            (subscription, payload)
        ),
    )
    _settings(service, "push", quiet_start="00:00", quiet_end="00:00")
    service.subscribe("https://push.example/owner", "p256dh", "auth")
    job_id = service.enqueue("push", datetime.now(UTC), idempotency_key="push-one")

    assert service.deliver(job_id)["state"] == "delivered"
    assert len(deliveries) == 1
    assert statement not in deliveries[0][1]
    assert "reflection_available" in deliveries[0][1]


def test_greeting_and_digest_surface_pending_insight_locally(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    statement = "Transitions go better after a written checklist."
    _proposal(model, statement)
    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _settings(service, "greeting", quiet_start="00:00", quiet_end="00:00")
    _settings(service, "digest", quiet_start="00:00", quiet_end="00:00")
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)

    greeting_id = service.queue_greeting(now)
    assert greeting_id is not None
    assert service.deliver(greeting_id, now=now)["state"] == "delivered"
    digest_id = service.enqueue(
        "digest",
        now,
        idempotency_key="digest-one",
        payload={"period": "2026-W29"},
    )
    assert service.deliver(digest_id, now=now)["state"] == "delivered"

    messages = service.in_app_messages()
    assert any(statement in str(item["message"]) for item in messages)
    digest_content = service.digests()[0]["content"]
    assert isinstance(digest_content, str)
    assert statement in digest_content
    assert len(service.in_app_messages(consume=True)) == 2
    assert service.in_app_messages() == []


@pytest.mark.parametrize("channel", ["greeting", "digest", "push"])
@pytest.mark.parametrize(
    "withdrawal",
    [
        "snooze",
        "private",
        "edited",
        "rejected",
        "expired",
        "stale",
        "boundary",
        "muted",
    ],
)
def test_withdrawn_reflections_cannot_trigger_outreach(
    tmp_path: Path, channel: Literal["greeting", "digest", "push"], withdrawal: str
) -> None:
    sent: list[str] = []
    service = ProactivityService(
        tmp_path,
        push_sender=lambda sub, payload, *, urgency="normal", ttl=0: sent.append(payload),
    )
    _settings(service, channel, quiet_start="00:00", quiet_end="00:00")
    service.subscribe("https://push.example/owner", "key", "auth")
    model = service.model
    claim = _proposal(model, "Café breaks help.")
    insights = InsightService(model)
    assert insights.sync_proposals() == 1
    now = datetime.now(UTC)
    job = service.enqueue(channel, now, idempotency_key="withdrawn")

    if withdrawal == "snooze":
        assert insights.snooze(insights.list()[0]["id"])
    elif withdrawal == "private":
        assert model.edit_node(claim, never_initiate=True)
    elif withdrawal == "edited":
        assert model.edit_node(claim, statement="Walks help.")
    elif withdrawal == "rejected":
        assert model.reject_node(claim)
    elif withdrawal == "expired":
        with sqlite3.connect(service.db_path) as db:
            db.execute("UPDATE nodes SET revalidation_due_at = ?", (now.isoformat(),))
    elif withdrawal == "stale":
        with sqlite3.connect(service.db_path) as db:
            db.execute(
                "UPDATE pending_insights SET statement_snapshot = 'Older wording.'"
            )
    elif withdrawal == "boundary":
        model.add_boundary("never_initiate", "cafe-breaks")
    else:
        service.suppress_topic("Café breaks")

    outcome = service.deliver(job, now=now)
    assert service.in_app_messages() == []
    assert service.digests() == []
    assert sent == []
    assert outcome["state"] == "suppressed"
    if withdrawal == "snooze":
        later = now + timedelta(days=8)
        retry = service.enqueue(channel, later, idempotency_key="after-snooze")
        assert service.deliver(retry, now=later)["state"] == "delivered"
        if channel == "push":
            assert len(sent) == 1
        elif channel == "digest":
            assert "Café breaks help." in str(service.digests()[0]["content"])
        else:
            assert "Café breaks help." in str(service.in_app_messages()[0]["message"])


@pytest.mark.parametrize("withdrawal", ["snooze", "channel"])
def test_digest_rechecks_reflection_after_reading_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, withdrawal: str
) -> None:
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _settings(service, "digest", quiet_start="00:00", quiet_end="00:00")
    _proposal(service.model)
    insights = InsightService(service.model)
    assert insights.sync_proposals() == 1

    def withdraw(_research: ResearchKB, _model: UserModel) -> list[ReadingSuggestion]:
        if withdrawal == "snooze":
            assert insights.snooze(insights.list()[0]["id"])
        else:
            _settings(service, "digest", enabled=False)
        return []

    monkeypatch.setattr(ResearchKB, "suggest_readings", withdraw)
    job = service.enqueue("digest", datetime.now(UTC), idempotency_key="race")
    result = service.deliver(job)
    if withdrawal == "snooze":
        assert insights.list()[0]["state"] == "snoozed"
    else:
        assert not service.channel_settings("digest")["enabled"]
    assert service.digests() == []
    assert service.in_app_messages() == []
    assert result["state"] == "suppressed"


def test_private_edge_endpoint_blocks_outreach(tmp_path: Path) -> None:
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _settings(service, "greeting", quiet_start="00:00", quiet_end="00:00")
    model = service.model
    src = model.add_user_statement("goal", "Rest after work.")
    dst = model.add_user_statement("strategy", "Walk outside.")
    assert src is not None
    assert dst is not None
    edge = None
    for index in range(3):
        edge = model.upsert_edge(
            src, dst, "supports", statement="Walking helps.", session_id=str(index)
        )
    assert edge is not None
    assert model.propose_edge(edge)
    allowed = service.enqueue("greeting", datetime.now(UTC), idempotency_key="allowed")
    assert service.deliver(allowed)["state"] == "delivered"
    assert "Walking helps." in str(service.in_app_messages(consume=True)[0]["message"])
    assert model.edit_node(dst, never_initiate=True)
    job = service.enqueue("greeting", datetime.now(UTC), idempotency_key="edge")
    result = service.deliver(job)
    assert service.in_app_messages() == []
    assert result["state"] == "suppressed"


@pytest.mark.parametrize("channel", ["push", "digest"])
@pytest.mark.parametrize("withdrawal", ["private", "unsubscribe"])
def test_push_rechecks_permission_before_each_device(
    tmp_path: Path, channel: Literal["push", "digest"], withdrawal: str
) -> None:
    model = UserModel(tmp_path)
    claim = _proposal(model)
    sent: list[str] = []

    def send(sub: dict[str, object], payload: str, *, urgency: str = "normal", ttl: int = 0) -> None:
        sent.append(payload)
        if withdrawal == "private":
            assert model.edit_node(claim, never_initiate=True)
        else:
            for device in devices:
                service.unsubscribe(device)

    service = ProactivityService(tmp_path, model=model, push_sender=send)
    devices = [
        service.subscribe(f"https://push.example/{name}", "key", "auth")
        for name in ("phone", "tablet")
    ]
    _settings(service, "push", quiet_start="00:00", quiet_end="00:00")
    _settings(service, "digest", quiet_start="00:00", quiet_end="00:00")
    job = service.enqueue(channel, datetime.now(UTC), idempotency_key="devices")
    result = service.deliver(job)
    assert len(sent) == 1
    assert result["state"] == "delivered"
    assert result["result"] is not None
    assert result["result"]["push_subscriptions"] == 1


def test_push_topic_alone_cannot_announce_a_snoozed_reflection(tmp_path: Path) -> None:
    sent: list[str] = []
    service = ProactivityService(
        tmp_path,
        push_sender=lambda sub, payload, *, urgency="normal", ttl=0: sent.append(payload),
    )
    _proposal(service.model)
    insights = InsightService(service.model)
    assert insights.sync_proposals() == 1
    assert insights.snooze(insights.list()[0]["id"])
    _settings(service, "push", quiet_start="00:00", quiet_end="00:00")
    service.subscribe("https://push.example/owner", "key", "auth")
    job = service.enqueue(
        "push", datetime.now(UTC), idempotency_key="topic", topic="meetings"
    )
    outcome = service.deliver(job)
    assert sent == []
    assert outcome["state"] == "suppressed"


def test_external_delivery_retries_are_bounded_and_idempotent(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    _proposal(model)

    def fail(
        _subscription: dict[str, object],
        _payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        del urgency
        raise TimeoutError("push timed out")

    service = ProactivityService(tmp_path, model=model, push_sender=fail)
    _settings(service, "push", quiet_start="00:00", quiet_end="00:00")
    service.subscribe("https://push.example/retry", "p256dh", "auth")
    start = datetime(2026, 7, 15, 20, tzinfo=UTC)
    job_id = service.enqueue("push", start, idempotency_key="retry-one")

    job = service.deliver(job_id, now=start)
    for _ in range(2):
        assert job["next_attempt_at"] is not None
        retry = datetime.fromisoformat(job["next_attempt_at"]) + timedelta(seconds=1)
        job = service.deliver(job_id, now=retry)

    assert job["state"] == "failed"
    assert job["attempt_count"] == 3
    assert len(service.jobs()) == 1


def test_proactivity_job_and_subscription_metrics_cover_lifecycle(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _settings(service, "check_in", quiet_start="00:00", quiet_end="00:00", topic="planning")
    now = datetime(2026, 7, 17, 12, tzinfo=UTC)
    service.enqueue(
        "check_in", now - timedelta(seconds=5), idempotency_key="metric", topic="planning"
    )

    assert service.tick(now=now) >= 1
    _settings(service, "check_in", enabled=False)
    service.enqueue(
        "check_in", now - timedelta(seconds=1), idempotency_key="metric-suppressed"
    )
    assert service.tick(now=now) >= 1
    subscription_id = service.subscribe("https://push.example/metric", "key", "auth")
    service.subscribe("https://push.example/metric", "key-2", "auth-2")
    assert service.unsubscribe(subscription_id) is True

    jobs = [
        attrs
        for name, value, attrs in metric_calls
        if name == "therapy_proactivity_jobs_total" and value == 1
    ]
    assert {item["stage"] for item in jobs} >= {
        "due",
        "claimed",
        "delivered",
        "suppressed",
        "finalized",
    }
    assert all(item["channel"] == "check_in" for item in jobs)
    assert any(
        name == "therapy_proactivity_oldest_due_age_seconds" and value >= 5
        for name, value, _ in metric_calls
    )
    queue_series = {
        (attrs["state"], attrs["channel"])
        for name, _, attrs in metric_calls
        if name == "therapy_proactivity_queue_jobs"
    }
    assert queue_series == {
        (state, channel)
        for state in {"pending", "retry", "processing"}
        for channel in {"push", "greeting", "check_in", "digest"}
    }
    assert (
        "therapy_proactivity_suppressions_total",
        1,
        {"reason": "channel_disabled", "channel": "check_in"},
    ) in metric_calls
    subscription_events = [
        attrs["event"]
        for name, _, attrs in metric_calls
        if name == "therapy_webpush_subscription_events_total"
    ]
    assert subscription_events == ["created", "refreshed", "invalidated"]
    active_counts = [
        value
        for name, value, _ in metric_calls
        if name == "therapy_webpush_active_subscriptions"
    ]
    assert active_counts[-3:] == [1, 1, 0]
    assert "push.example" not in repr(metric_calls)


def test_webpush_adapter_records_bounded_status_without_exception_payload(
    tmp_path: Path, metric_calls: list[MetricCall], monkeypatch: pytest.MonkeyPatch
) -> None:
    import pywebpush

    keys = VapidKeys(tmp_path)
    monkeypatch.setattr(keys, "ensure", lambda: None)
    sender = WebPushSender(keys)

    def successful_webpush(**_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(status_code=201)

    monkeypatch.setattr(pywebpush, "webpush", successful_webpush)
    subscription: dict[str, object] = {
        "endpoint": "private-endpoint-canary",
        "keys": {"auth": "private-auth-canary", "p256dh": "private-key-canary"},
    }
    sender(subscription, "private-payload-canary")

    class RejectedPush(RuntimeError):
        response = SimpleNamespace(status_code=410)

    def reject(**_kwargs: object) -> None:
        raise RejectedPush("private-provider-body-canary")

    monkeypatch.setattr(pywebpush, "webpush", reject)
    with pytest.raises(RejectedPush, match="private-provider-body"):
        sender(subscription, "private-payload-canary")

    statuses = [
        attrs["status_class"]
        for name, _, attrs in metric_calls
        if name == "therapy_webpush_deliveries_total"
    ]
    assert statuses == ["2xx", "4xx"]
    ttl_values = [
        value
        for name, value, _ in metric_calls
        if name == "therapy_webpush_ttl_seconds"
    ]
    assert ttl_values == [3_600, 3_600]
    assert "private-" not in repr(metric_calls)


def test_an_answer_push_send_sets_urgency_high_and_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-8 (C3 R4 §2): the send main makes for an answer carries `Urgency: high` and
    a one-hour TTL, as read off the Web Push call itself, not the sender's defaults.
    Only the network call is a double. Observation window: one synchronous send.
    Reddening value: either header missing or changed on the call."""
    import pywebpush

    calls: list[dict[str, object]] = []

    def captured_webpush(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(status_code=201)

    monkeypatch.setattr(pywebpush, "webpush", captured_webpush)
    service = ProactivityService(tmp_path)
    monkeypatch.setattr(service.vapid, "ensure", lambda: None)
    service.subscribe("https://push.example/phone", "p256dh-1", "auth-1")

    assert service.notify_answer_ready("session-42") == 1

    sent = [(call.get("ttl"), call.get("headers")) for call in calls]
    print(f"[answer push headers] {sent}")
    assert sent == [(3_600, {"Urgency": "high"})]


#: Past the 10 s cut-off that misreported real field deliveries, inside AC-8's 30 s.
_LATE_ACCEPTANCE_S = 12.0


@dataclass(frozen=True)
class _SlowPushService:
    endpoint: str
    content_encodings: list[str]


@pytest.fixture
def slow_push_service() -> Iterator[_SlowPushService]:
    """A push service that accepts a message, but only answers after 12 s."""
    content_encodings: list[str] = []
    release = threading.Event()

    class _AcceptLate(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            content_encodings.append(self.headers.get("Content-Encoding", ""))
            release.wait(timeout=_LATE_ACCEPTANCE_S)
            self.send_response(201)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _AcceptLate)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _SlowPushService(
            f"http://127.0.0.1:{server.server_port}/push/owner", content_encodings
        )
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _browser_subscription_keys() -> dict[str, str]:
    """A real P-256 receiver key and auth secret, as a browser would publish them."""
    receiver = ec.generate_private_key(ec.SECP256R1()).public_key()
    point = receiver.public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint
    )
    return {
        "p256dh": base64.urlsafe_b64encode(point).rstrip(b"=").decode("ascii"),
        "auth": base64.urlsafe_b64encode(secrets.token_bytes(16))
        .rstrip(b"=")
        .decode("ascii"),
    }


def test_a_push_the_service_accepts_late_is_recorded_as_delivered(
    tmp_path: Path,
    metric_calls: list[MetricCall],
    slow_push_service: _SlowPushService,
) -> None:
    """A slow 201 is a delivery, not a timeout, and it is sent exactly once.

    The field's push services answered in ~1 s typically, yet ~1.3% took over
    10 s and delivered anyway; within AC-8's budget that must count as sent.
    """
    sender = WebPushSender(VapidKeys(tmp_path))
    subscription: dict[str, object] = {
        "endpoint": slow_push_service.endpoint,
        "keys": _browser_subscription_keys(),
    }

    sender(subscription, answer_payload("session-late"), urgency="high")

    statuses = [
        attrs["status_class"]
        for name, _, attrs in metric_calls
        if name == "therapy_webpush_deliveries_total"
    ]
    assert statuses == ["2xx"]
    assert slow_push_service.content_encodings == ["aes128gcm"]


def test_a_skipped_upcoming_job_is_suppressed_and_never_delivered(
    tmp_path: Path,
) -> None:
    """`Skip this one` retires the next job by hand, once and for good."""
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _settings(
        service,
        "check_in",
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time="19:00",
        frequency="daily",
        topic="weekly planning",
    )
    assert service.ensure_scheduled(now) == 1
    job_id = service.jobs()[0]["id"]

    skipped = service.suppress_job(job_id)
    assert skipped is not None
    assert skipped["state"] == "suppressed"

    assert service.tick(now=now) == 0
    assert service.jobs()[0]["state"] == "suppressed"
    assert service.in_app_messages() == []


def test_only_an_upcoming_job_can_be_skipped(tmp_path: Path) -> None:
    """A missing or already-delivered job has nothing left to skip."""
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    assert service.suppress_job("does-not-exist") is None

    _settings(
        service,
        "check_in",
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time="19:00",
        frequency="daily",
        topic="planning",
    )
    assert service.ensure_scheduled(now) == 1
    job_id = service.jobs()[0]["id"]
    assert service.tick(now=now) == 1
    assert service.jobs()[0]["state"] == "delivered"

    assert service.suppress_job(job_id) is None
    assert service.jobs()[0]["state"] == "delivered"


def test_muting_a_topic_retires_its_jobs_and_blocks_new_ones(tmp_path: Path) -> None:
    """`Not this topic` cancels the pending job and stops the topic recurring."""
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _settings(
        service,
        "check_in",
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time="19:00",
        frequency="daily",
        topic="weekly planning",
    )
    assert service.ensure_scheduled(now) == 1

    cancelled = service.suppress_topic("weekly planning")
    assert cancelled == 1
    assert "weekly planning" in service.suppressed_topics()
    assert service.jobs()[0]["state"] == "suppressed"

    next_day = now + timedelta(days=1)
    assert service.ensure_scheduled(next_day) == 0
    assert service.tick(now=next_day) == 0


def test_a_muted_topic_is_refused_at_delivery_on_any_channel(tmp_path: Path) -> None:
    """A job created after the mute is still stopped at the delivery choke point."""
    now = datetime(2026, 7, 15, 14, tzinfo=UTC)
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _settings(
        service,
        "greeting",
        quiet_start="00:00",
        quiet_end="00:00",
        topic="grief",
    )
    service.suppress_topic("grief")

    job_id = service.queue_greeting(now)
    assert job_id is not None
    delivered = service.deliver(job_id, now=now)
    assert delivered["state"] == "suppressed"
    assert delivered["result"] == {"reason": "topic_suppressed"}
    assert service.in_app_messages() == []


def test_a_delivered_check_in_records_when_it_was_opened(tmp_path: Path) -> None:
    """An open is a real signal the job carries, not a guessed `seen`."""
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _settings(
        service,
        "check_in",
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time="19:00",
        frequency="daily",
        topic="planning",
    )
    assert service.ensure_scheduled(now) == 1
    assert service.tick(now=now) == 1
    job_id = service.jobs()[0]["id"]
    assert service.jobs()[0]["opened_at"] is None

    opened = service.mark_opened(job_id, now=now)
    assert opened is not None
    assert opened["opened_at"] is not None
    assert service.jobs()[0]["opened_at"] == opened["opened_at"]


def test_opening_keeps_the_first_time_it_was_seen(tmp_path: Path) -> None:
    """A second tap never rewrites when the contact was first opened."""
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _settings(
        service,
        "check_in",
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time="19:00",
        frequency="daily",
        topic="planning",
    )
    assert service.ensure_scheduled(now) == 1
    assert service.tick(now=now) == 1
    job_id = service.jobs()[0]["id"]

    first = service.mark_opened(job_id, now=now)
    assert first is not None
    later = service.mark_opened(job_id, now=now + timedelta(hours=2))
    assert later is not None
    assert later["opened_at"] == first["opened_at"]


def test_only_a_delivered_contact_can_be_opened(tmp_path: Path) -> None:
    """Opening is meaningless for a job that never went out."""
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    assert service.mark_opened("does-not-exist") is None

    _settings(
        service,
        "check_in",
        quiet_start="00:00",
        quiet_end="00:00",
        schedule_time="19:00",
        frequency="daily",
        topic="planning",
    )
    assert service.ensure_scheduled(now) == 1
    job_id = service.jobs()[0]["id"]
    assert service.mark_opened(job_id, now=now) is None
    assert service.jobs()[0]["opened_at"] is None


def test_a_delivered_push_names_its_job_for_the_open_signal(tmp_path: Path) -> None:
    """The push must carry its job id so a tap can report the open honestly."""
    model = UserModel(tmp_path)
    _proposal(model, "A private but allowed recurring pattern.")
    deliveries: list[tuple[dict[str, object], str]] = []
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    service = ProactivityService(
        tmp_path,
        model=model,
        push_sender=lambda subscription, payload, *, urgency="normal", ttl=0: deliveries.append(
            (subscription, payload)
        ),
    )
    _settings(service, "push", quiet_start="00:00", quiet_end="00:00")
    service.subscribe("https://push.example/owner", "p256dh", "auth")
    job_id = service.enqueue("push", now, idempotency_key="push-open")

    assert service.deliver(job_id, now=now)["state"] == "delivered"
    assert len(deliveries) == 1
    assert job_id in deliveries[0][1]


def test_an_answer_push_reaches_every_subscribed_device_at_high_urgency(
    tmp_path: Path,
) -> None:
    """The one push the owner is actually waiting on cannot be batched.

    Urgency is not decoration. Left at the default a push service may hold the
    message behind its own power saving, and the minutes that buys are
    indistinguishable, from the owner's side, from the app never having sent
    anything — which is the field defect this whole path exists to answer.
    """
    sent: list[tuple[str, str]] = []
    service = ProactivityService(
        tmp_path,
        push_sender=lambda subscription, payload, *, urgency="normal", ttl=0: sent.append(
            (payload, urgency)
        ),
    )
    service.subscribe("https://push.example/phone", "p256dh-1", "auth-1")
    service.subscribe("https://push.example/tablet", "p256dh-2", "auth-2")

    assert service.notify_answer_ready("session-42") == 2
    assert [urgency for _, urgency in sent] == ["high", "high"]
    assert all("session-42" in payload for payload, _ in sent)


def test_an_answer_push_says_nothing_about_the_answer(tmp_path: Path) -> None:
    sent: list[str] = []
    service = ProactivityService(
        tmp_path,
        push_sender=lambda subscription, payload, *, urgency="normal", ttl=0: sent.append(
            payload
        ),
    )
    service.subscribe("https://push.example/phone", "p256dh", "auth")

    service.notify_answer_ready("session-42")
    delivered = json.loads(sent[0])
    assert set(delivered) == {"title", "type", "url", "session_id"}
    assert delivered["type"] == "answer_available"


def test_an_owner_with_no_subscription_is_not_an_error(tmp_path: Path) -> None:
    """No device to reach is not a misconfiguration, unlike a scheduled digest.

    A digest that fires with nothing to send it to means the owner enabled a
    channel that cannot work, and saying so loudly is right. An answer is not a
    channel the owner scheduled — it is the reply to something they asked
    seconds ago, and it is already stored. Raising here would turn "we could not
    interrupt you" into a failure in the middle of a pipeline teardown.
    """
    service = ProactivityService(tmp_path, push_sender=_discard_push)

    assert service.notify_answer_ready("session-42") == 0


def test_a_scheduled_digest_still_refuses_to_run_without_a_device(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    _proposal(model)
    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _settings(service, "push", quiet_start="00:00", quiet_end="00:00")
    job_id = service.enqueue("push", datetime.now(UTC), idempotency_key="push-none")

    assert service.deliver(job_id)["state"] != "delivered"


def test_a_device_that_has_gone_away_is_dropped_when_the_answer_is_pushed(
    tmp_path: Path,
) -> None:
    """A 410 is the push service saying that subscription is dead for good."""

    class _Gone(Exception):
        def __init__(self) -> None:
            super().__init__("gone")
            self.response = SimpleNamespace(status_code=410)

    def refuse(
        _subscription: dict[str, object],
        _payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        del urgency
        raise _Gone

    service = ProactivityService(tmp_path, push_sender=refuse)
    service.subscribe("https://push.example/retired", "p256dh", "auth")

    with pytest.raises(_Gone):
        service.notify_answer_ready("session-42")
    assert service.notify_answer_ready("session-42") == 0


def test_one_dead_device_does_not_silence_the_others(tmp_path: Path) -> None:
    """A retired subscription must not take the owner's live phone down with it.

    The delivery loop used to re-raise where it stood, so the first endpoint the
    push service had given up on ended the whole send — every device after it in
    the list was never tried. On the digest path a retry hid that. The answer
    path has no retry by design, because the answer is already durable and a
    failed push is not worth failing a teardown for, so there the owner simply
    was never told.

    The order matters and is fixed on purpose: subscriptions come back oldest
    first, and the retired laptop is the older row. A test that put the live
    phone first would pass against the broken loop.
    """

    class _Gone(Exception):
        def __init__(self) -> None:
            super().__init__("gone")
            self.response = SimpleNamespace(status_code=410)

    reached: list[str] = []

    def refuse_the_retired_one(
        subscription: dict[str, object],
        _payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        del urgency
        endpoint = str(subscription.get("endpoint", ""))
        if endpoint.endswith("/retired"):
            raise _Gone
        reached.append(endpoint)

    service = ProactivityService(tmp_path, push_sender=refuse_the_retired_one)
    service.subscribe("https://push.example/retired", "p256dh-1", "auth-1")
    service.subscribe("https://push.example/phone", "p256dh-2", "auth-2")

    assert service.notify_answer_ready("session-42") == 1
    assert reached == ["https://push.example/phone"]
    # And the dead one is gone, so the next answer does not pay for it again.
    assert service.notify_answer_ready("session-43") == 1
    assert reached == ["https://push.example/phone"] * 2


@pytest.mark.parametrize("channel", ["greeting", "push", "digest", "check_in"])
def test_withdrawing_topic_after_claim_blocks_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    channel: Literal["greeting", "push", "digest", "check_in"],
) -> None:
    sent: list[str] = []
    service = ProactivityService(
        tmp_path, push_sender=lambda subscription, payload, *, urgency="normal", ttl=0: sent.append(payload),
    )
    _proposal(service.model, "Planning on Sundays helps.")
    service.subscribe("https://push.example/owner", "p256dh", "auth")
    _settings(service, channel, topic="Planning")
    now = datetime(2026, 7, 15, 12, tzinfo=UTC)
    job_id = service.enqueue(channel, now, idempotency_key="permission", topic="Planning")
    deliver = service._deliver_content  # pyright: ignore[reportPrivateUsage]

    def after_claim(job: OutreachJob, at: datetime) -> dict[str, object]:
        _settings(service, channel, topic="Music")
        return deliver(job, at)

    monkeypatch.setattr(service, "_deliver_content", after_claim)
    assert service.deliver(job_id, now=now)["state"] == "suppressed"
    assert not sent
    assert not service.in_app_messages()
    assert not service.digests()


def test_only_selected_topic_enters_digest(tmp_path: Path) -> None:
    service = ProactivityService(tmp_path, push_sender=_discard_push)
    _proposal(service.model, "Planning on Sundays helps.")
    _proposal(service.model, "Playing piano helps.")
    _settings(service, "digest", topic="Planning")
    now = datetime(2026, 7, 15, 12, tzinfo=UTC)
    job = service.enqueue("digest", now, idempotency_key="topics", topic="Planning")
    assert service.deliver(job, now=now)["state"] == "delivered"
    content = str(service.digests()[0]["content"])
    assert "Planning" in content
    assert "piano" not in content
