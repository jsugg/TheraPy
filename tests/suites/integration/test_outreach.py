"""Persistent proactivity delivery, restart, safety, and channel integration."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import sqlite3
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest

from therapy.dialogue.outreach import (
    ProactivityScheduler,
    ProactivityService,
    VapidKeys,
    WebPushSender,
)
from therapy.knowledge.user_model import GraphQuote, UserModel

type MetricCall = tuple[str, float, dict[str, str]]


def _discard_push(subscription: dict[str, object], payload: str) -> None:
    del subscription, payload


def _metric_recorder(
    calls: list[MetricCall],
) -> Callable[[str, float, dict[str, str] | None], None]:
    """Build one fully typed metric recorder test double."""

    def record(
        name: str, value: float, attrs: dict[str, str] | None = None
    ) -> None:
        calls.append((name, value, attrs or {}))

    return record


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


def test_scheduler_survives_restart_and_period_job_is_idempotent(tmp_path: Path) -> None:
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.observability import telemetry
    from therapy.observability.logging import BroadJsonFormatter

    service = ProactivityService(tmp_path, push_sender=_discard_push)
    tick_calls = 0

    def fail_tick() -> int:
        nonlocal tick_calls
        tick_calls += 1
        raise RuntimeError("private-scheduler-failure-canary")

    monkeypatch.setattr(service, "tick", fail_tick)
    metric_calls: list[tuple[str, float, dict[str, str]]] = []
    monkeypatch.setattr(telemetry, "record_metric", _metric_recorder(metric_calls))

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
    assert sum(
        1
        for name, value, attrs in metric_calls
        if name == "therapy_proactivity_ticks_total"
        and value == 1
        and attrs == {"outcome": "error"}
    ) == tick_calls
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


def test_delivery_rechecks_never_initiate_immediately_before_send(tmp_path: Path) -> None:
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
        "check_in", datetime.now(UTC), idempotency_key="guarded", topic="family conflict"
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
        push_sender=lambda subscription, payload: deliveries.append(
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


def _deliver_greeting_and_digest(service: ProactivityService) -> None:
    _settings(service, "greeting", quiet_start="00:00", quiet_end="00:00")
    _settings(service, "digest", quiet_start="00:00", quiet_end="00:00")
    now = datetime(2026, 7, 15, 20, tzinfo=UTC)
    greeting_id = service.queue_greeting(now)
    assert greeting_id is not None
    assert service.deliver(greeting_id, now=now)["state"] == "delivered"
    digest_id = service.enqueue(
        "digest", now, idempotency_key="digest-one", payload={"period": "2026-W29"}
    )
    assert service.deliver(digest_id, now=now)["state"] == "delivered"


def _outreach_text(service: ProactivityService) -> str:
    messages = [str(item["message"]) for item in service.in_app_messages()]
    digests = [str(item["content"]) for item in service.digests()]
    return "\n".join(messages + digests)


@pytest.mark.parametrize("erase", ["delete_node", "delete_sessions", "never_store"])
def test_removing_a_claim_removes_the_outreach_text_that_quoted_it(
    tmp_path: Path, erase: str
) -> None:
    model = UserModel(tmp_path)
    removed = "Hides the Porto debt from family."
    kept = "Walks before breakfast."
    removed_id = _proposal(model, removed)
    _proposal(model, kept)
    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _deliver_greeting_and_digest(service)
    assert removed in _outreach_text(service)

    if erase == "delete_node":
        assert model.delete_node(removed_id)
    elif erase == "delete_sessions":
        for index in range(3):
            model.delete_session_evidence(f"session-{index}", remove_derived=True)
    else:
        model.add_boundary("never_store", "Porto")

    assert model.get_node(removed_id) is None
    assert removed not in _outreach_text(service)
    if erase != "delete_sessions":
        assert kept in str(service.digests()[0]["content"])


def test_deleting_an_edge_removes_the_outreach_text_that_quoted_it(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    source = model.add_user_statement("pattern", "Late coffee.")
    target = model.add_user_statement("pattern", "Poor sleep.")
    assert source is not None
    assert target is not None
    removed = "Late coffee ruins the Porto nights."
    edge: int | None = None
    for index in range(3):
        edge = model.upsert_edge(
            source,
            target,
            "causes",
            statement=removed,
            session_id=f"session-{index}",
            evidence_key=f"evidence-{index}",
        )
    assert edge is not None
    assert model.propose_edge(edge)
    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _deliver_greeting_and_digest(service)
    assert removed in _outreach_text(service)

    assert model.delete_edge(edge)

    assert removed not in _outreach_text(service)


GREETING_PREFIX = "One observation is waiting for your take: "
DAY_ONE = datetime(2026, 7, 15, 20, tzinfo=UTC)
DAY_TWO = datetime(2026, 7, 16, 20, tzinfo=UTC)


def _claim(
    model: UserModel,
    statement: str,
    prefix: str,
    *,
    propose: bool = True,
    quotes: list[GraphQuote] | None = None,
) -> int:
    claim_id: int | None = None
    for index in range(3):
        claim_id = model.upsert_node(
            "pattern",
            statement,
            quotes=quotes,
            session_id=f"{prefix}-{index}",
            evidence_key=f"{prefix}-evidence-{index}",
        )
    assert claim_id is not None
    if propose:
        assert model.propose(claim_id)
    return claim_id


def _link(model: UserModel, src: int, dst: int, statement: str, prefix: str) -> int:
    edge: int | None = None
    for index in range(3):
        edge = model.upsert_edge(
            src,
            dst,
            "causes",
            statement=statement,
            session_id=f"{prefix}-{index}",
            evidence_key=f"{prefix}-evidence-{index}",
        )
    assert edge is not None
    assert model.propose_edge(edge)
    return edge


def _outreach_service(tmp_path: Path, model: UserModel) -> ProactivityService:
    service = ProactivityService(tmp_path, model=model, push_sender=_discard_push)
    _settings(service, "greeting", quiet_start="00:00", quiet_end="00:00")
    _settings(service, "digest", quiet_start="00:00", quiet_end="00:00")
    return service


def _greet(service: ProactivityService, now: datetime = DAY_ONE) -> str:
    job = service.queue_greeting(now)
    assert job is not None
    assert service.deliver(job, now=now)["state"] == "delivered"
    return job


def _send_digest(service: ProactivityService, key: str = "digest-one") -> None:
    job = service.enqueue(
        "digest", DAY_ONE, idempotency_key=key, payload={"period": "2026-W29"}
    )
    assert service.deliver(job, now=DAY_ONE)["state"] == "delivered"


def _stored(service: ProactivityService, sql: str) -> list[str]:
    with sqlite3.connect(service.db_path) as connection:
        return [str(row[0]) for row in connection.execute(sql)]


def _stored_messages(service: ProactivityService) -> list[str]:
    return _stored(service, "SELECT message FROM in_app_messages")


def _stored_digest_items(service: ProactivityService) -> list[list[str]]:
    return [
        content.split("\n• ")[1:]
        for content in _stored(service, "SELECT content FROM digests")
    ]


def _all_stored_text(service: ProactivityService) -> str:
    return "\n".join(
        _stored_messages(service) + _stored(service, "SELECT content FROM digests")
    )


def _forget_quote_identity(service: ProactivityService) -> None:
    """Make delivered rows look like rows delivered before quotes were recorded."""
    with sqlite3.connect(service.db_path) as connection:
        if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'outreach_quotes'"
        ).fetchone():
            connection.execute("DELETE FROM outreach_quotes")


@pytest.mark.parametrize("erase", ["delete_node", "delete_sessions"])
def test_deleting_a_claim_keeps_outreach_quoting_a_longer_kept_claim(
    tmp_path: Path, erase: str
) -> None:
    model = UserModel(tmp_path)
    kept = "Skips lunch when busy at work."
    removed = "Skips lunch"
    _claim(model, kept, "kept")
    service = _outreach_service(tmp_path, model)
    _greet(service)
    removed_id = _claim(model, removed, "gone")
    _send_digest(service)
    assert sorted(_stored_digest_items(service)[0]) == sorted([kept, removed])

    if erase == "delete_node":
        assert model.delete_node(removed_id)
    else:
        for index in range(3):
            model.delete_session_evidence(f"gone-{index}", remove_derived=True)

    assert model.get_node(removed_id) is None
    assert GREETING_PREFIX + kept in _stored_messages(service)
    assert _stored_digest_items(service) == [[kept]]


def test_rows_delivered_before_quote_identity_match_only_the_whole_statement(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    kept = "Skips lunch when busy at work."
    removed = "Skips lunch"
    _claim(model, kept, "kept")
    service = _outreach_service(tmp_path, model)
    _greet(service, DAY_ONE)
    removed_id = _claim(model, removed, "gone")
    _send_digest(service)
    day_two = _greet(service, DAY_TWO)
    _forget_quote_identity(service)
    with sqlite3.connect(service.db_path) as connection:
        connection.execute(
            "UPDATE in_app_messages SET message = ? WHERE job_id = ?",
            (GREETING_PREFIX + removed, day_two),
        )

    assert model.delete_node(removed_id)

    messages = _stored_messages(service)
    assert GREETING_PREFIX + kept in messages
    assert GREETING_PREFIX + removed not in messages
    assert _stored_digest_items(service) == [[kept]]


@pytest.mark.parametrize("route", ["alias", "quote", "link"])
def test_never_store_removes_outreach_of_every_claim_it_purges(
    tmp_path: Path, route: str
) -> None:
    model = UserModel(tmp_path)
    if route == "link":
        named = _claim(model, "Avoids QUOKKA phone calls.", "named", propose=False)
        other = _claim(model, "Walks before breakfast.", "other", propose=False)
        removed = "Walking helps before the dreaded calls."
        _link(model, other, named, removed, "link")
    else:
        removed = "Dreads the Monday calls."
        quotes: list[GraphQuote] | None = (
            [{"text": "the quokka calls again", "language": "en"}]
            if route == "quote"
            else None
        )
        claim = _claim(model, removed, "named", quotes=quotes)
        if route == "alias":
            with sqlite3.connect(tmp_path / "therapy.db") as connection:
                connection.execute(
                    "INSERT INTO node_aliases (node_id, alias, alias_key, language, "
                    "created_at) VALUES (?, 'quokka calls', 'quokka calls', 'en', "
                    "'2026-07-01T00:00:00+00:00')",
                    (claim,),
                )
    kept = "Reads before sleep."
    _claim(model, kept, "kept")
    service = _outreach_service(tmp_path, model)
    _greet(service)
    _send_digest(service)
    assert removed in _all_stored_text(service)

    assert model.add_boundary("never_store", "quokka")["graph_claims_removed"] >= 1

    assert removed not in _all_stored_text(service)
    assert "quokka" not in _all_stored_text(service).casefold()
    assert _stored_digest_items(service) == [[kept]]


def test_never_store_matches_outreach_text_regardless_of_case(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    service = _outreach_service(tmp_path, model)
    _settings(service, "check_in", quiet_start="00:00", quiet_end="00:00")
    job = service.enqueue(
        "check_in", DAY_ONE, idempotency_key="porto", topic="the Porto trip"
    )
    assert service.deliver(job, now=DAY_ONE)["state"] == "delivered"
    assert "Porto" in _all_stored_text(service)

    model.add_boundary("never_store", "pORTO")

    assert "porto" not in _all_stored_text(service).casefold()


@pytest.mark.parametrize("separator", ["\n", "\n• "], ids=["newline", "digest-bullet"])
def test_deleting_a_claim_with_a_line_break_removes_it_from_the_digest(
    tmp_path: Path, separator: str,
) -> None:
    model = UserModel(tmp_path)
    removed = f"Sleeps badly{separator}after late calls."
    removed_id = _claim(model, removed, "gone")
    kept = "Reads before sleep."
    _claim(model, kept, "kept")
    service = _outreach_service(tmp_path, model)
    _send_digest(service)
    assert removed in _all_stored_text(service)

    assert model.delete_node(removed_id)

    assert "Sleeps badly" not in _all_stored_text(service)
    assert "after late calls" not in _all_stored_text(service)
    assert _stored_digest_items(service) == [[kept]]


def test_deleting_the_only_quoted_claim_removes_the_digest_and_its_notice(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    removed_id = _claim(model, "Hides the Porto debt from family.", "gone")
    service = _outreach_service(tmp_path, model)
    _greet(service)
    _send_digest(service)
    assert len(_stored_messages(service)) == 2

    assert model.delete_node(removed_id)

    assert _stored(service, "SELECT content FROM digests") == []
    assert _stored_messages(service) == []


@pytest.mark.parametrize("erase", ["delete_node", "delete_sessions"])
def test_deleting_a_node_removes_the_outreach_of_its_incident_links(
    tmp_path: Path, erase: str
) -> None:
    model = UserModel(tmp_path)
    named = _claim(model, "Bank calls.", "named", propose=False)
    other = _claim(model, "Spoiled dinners.", "other", propose=False)
    removed = "Calls with the bank spoil the evening."
    _link(model, named, other, removed, "link")
    service = _outreach_service(tmp_path, model)
    _greet(service)
    _send_digest(service)
    assert removed in _all_stored_text(service)

    if erase == "delete_node":
        assert model.delete_node(named)
    else:
        for index in range(3):
            model.delete_session_evidence(f"named-{index}", remove_derived=True)

    assert model.get_node(named) is None
    assert removed not in _all_stored_text(service)


def test_deleting_an_edited_claim_removes_outreach_quoting_its_old_wording(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    old = "Hides the Porto debt from family."
    claim = _claim(model, old, "named")
    service = _outreach_service(tmp_path, model)
    _greet(service)
    assert model.edit_node(claim, statement="Keeps a debt private.")

    assert model.delete_node(claim)

    assert old not in _all_stored_text(service)


def test_a_greeting_delivered_before_quote_identity_with_old_wording_is_removed(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    old = "Hides the Porto debt from family."
    claim = _claim(model, old, "named")
    service = _outreach_service(tmp_path, model)
    _greet(service)
    _forget_quote_identity(service)
    assert model.edit_node(claim, statement="Keeps a debt private.")

    assert model.delete_node(claim)

    assert old not in _all_stored_text(service)


def test_a_greeting_quoting_a_kept_claim_survives_a_deleted_claim_of_the_same_words(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    words = "Dreads the dentist."
    _claim(model, words, "kept")
    src = _claim(model, "Books checkups.", "src", propose=False)
    dst = _claim(model, "Skips checkups.", "dst", propose=False)
    edge = _link(model, src, dst, words, "gone")
    service = _outreach_service(tmp_path, model)
    _greet(service)

    assert model.delete_edge(edge)

    assert GREETING_PREFIX + words in _stored_messages(service)


@pytest.mark.parametrize("legacy", ["untracked", "restored"])
@pytest.mark.parametrize("kept_wording", ["current", "proposal"])
def test_deleting_one_claim_keeps_ambiguous_legacy_outreach(
    tmp_path: Path, legacy: str, kept_wording: str
) -> None:
    from therapy.data import DataSovereignty

    model = UserModel(tmp_path)
    words = "Dreads the dentist."
    kept = _claim(model, words, "kept")
    src = _claim(model, "Books checkups.", "src", propose=False)
    dst = _claim(model, "Skips checkups.", "dst", propose=False)
    edge = _link(model, src, dst, words, "gone")
    service = _outreach_service(tmp_path, model)
    _greet(service)
    _send_digest(service)
    if kept_wording == "proposal":
        assert model.edit_node(kept, statement="Dreads one particular clinic.")
    if legacy == "restored":
        owner_data = DataSovereignty(tmp_path)
        owner_data.restore_snapshot(owner_data.export_snapshot())
    else:
        _forget_quote_identity(service)

    assert _stored(service, "SELECT id FROM outreach_quotes") == []
    assert model.delete_edge(edge)
    assert model.get_node(kept) is not None
    assert GREETING_PREFIX + words in _stored_messages(service)
    assert _stored_digest_items(service) == [[words, words]]
    assert model.delete_node(kept)
    assert _stored_messages(service) == []
    assert _stored_digest_items(service) == []


def test_deleting_a_claim_keeps_the_other_tracked_greeting(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    kept = "Dreads the dentist."
    deleted = "Dislikes loud calls."
    _claim(model, kept, "kept")
    service = _outreach_service(tmp_path, model)
    _greet(service)
    removed = _claim(model, deleted, "gone")
    with sqlite3.connect(service.db_path) as connection:
        connection.execute(
            "UPDATE pending_insights SET state = 'dismissed' WHERE statement_snapshot = ?",
            (kept,),
        )
    _greet(service, DAY_TWO)
    assert sorted(_stored_messages(service)) == sorted(
        [GREETING_PREFIX + kept, GREETING_PREFIX + deleted]
    )

    assert model.delete_node(removed)

    assert _stored_messages(service) == [GREETING_PREFIX + kept]


def test_purge_checks_every_legacy_digest_for_the_boundary(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    removed = "Dreads the dentist."
    kept = "Reads before sleep."
    _claim(model, removed, "gone")
    _claim(model, kept, "kept")
    service = _outreach_service(tmp_path, model)
    _send_digest(service, "first")
    _send_digest(service, "second")
    _forget_quote_identity(service)
    # An old digest can quote wording that has no remaining claim or proposal.
    with sqlite3.connect(service.db_path) as connection:
        connection.execute(
            "UPDATE digests SET content = content || ?",
            ("\n• The owL flies at night.",),
        )

    model.add_boundary("never_store", "owl")

    assert [sorted(items) for items in _stored_digest_items(service)] == [
        sorted([removed, kept]),
        sorted([removed, kept]),
    ]


def test_a_digest_delivered_before_quote_identity_drops_a_claim_with_a_line_break(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    removed = "Sleeps badly\nafter late calls."
    removed_id = _claim(model, removed, "gone")
    kept = "Reads before sleep."
    _claim(model, kept, "kept")
    service = _outreach_service(tmp_path, model)
    _send_digest(service)
    _forget_quote_identity(service)

    assert model.delete_node(removed_id)

    assert "after late calls" not in _all_stored_text(service)
    assert _stored_digest_items(service) == [[kept]]


@pytest.mark.parametrize("channel", ["greeting", "digest"])
def test_a_delete_committing_between_the_recheck_and_the_write_is_not_written_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, channel: Literal["greeting", "digest"]
) -> None:
    from therapy.knowledge import outreach_quotes

    model = UserModel(tmp_path)
    removed = "Dreads the dentist."
    claim = _claim(model, removed, "gone")
    service = _outreach_service(tmp_path, model)
    still_due = outreach_quotes.still_due
    deletes: list[threading.Thread] = []

    def recheck_then_delete(*args: object) -> object:
        due = still_due(*args)  # type: ignore[arg-type]
        if not deletes:
            thread = threading.Thread(target=model.delete_node, args=(claim,))
            deletes.append(thread)
            thread.start()
            thread.join(timeout=1.0)
        return due

    monkeypatch.setattr(outreach_quotes, "still_due", recheck_then_delete)
    job = service.enqueue(channel, DAY_ONE, idempotency_key="concurrent-delivery")
    service.deliver(job, now=DAY_ONE)
    assert deletes
    deletes[0].join(timeout=30.0)

    assert not deletes[0].is_alive()
    assert model.get_node(claim) is None
    assert removed not in _all_stored_text(service)


@pytest.mark.parametrize("change", ["delete-claim", "change-statement", "change-state"])
def test_outreach_rechecks_the_claim_and_proposal_before_delivering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    model = UserModel(tmp_path)
    removed = "Dreads the dentist."
    claim = _claim(model, removed, "gone")
    service = _outreach_service(tmp_path, model)
    read = service._pending_statements  # pyright: ignore[reportPrivateUsage]

    def change_after_read(boundaries: list[str]) -> object:
        statements = read(boundaries)
        assert len(statements) == 1
        with sqlite3.connect(service.db_path) as connection:
            if change == "delete-claim":
                connection.execute("DELETE FROM nodes WHERE id = ?", (claim,))
            elif change == "change-statement":
                connection.execute("UPDATE pending_insights SET statement_snapshot = 'New words'")
            else:
                connection.execute("UPDATE pending_insights SET state = 'dismissed'")
        return statements

    monkeypatch.setattr(service, "_pending_statements", change_after_read)
    job = service.queue_greeting(DAY_ONE)
    assert job is not None

    assert service.deliver(job, now=DAY_ONE)["state"] == "suppressed"
    assert _stored_messages(service) == []


def test_a_delete_committing_after_delivery_reads_is_not_written_back(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    removed = "Dreads the dentist."
    claim = _claim(model, removed, "gone")
    service = _outreach_service(tmp_path, model)
    read = service._pending_statements  # pyright: ignore[reportPrivateUsage]

    def read_then_delete(boundaries: list[str]) -> object:
        statements = read(boundaries)
        assert model.delete_node(claim)
        return statements

    service._pending_statements = read_then_delete  # type: ignore[method-assign]
    job = service.queue_greeting(DAY_ONE)
    assert job is not None
    service.deliver(job, now=DAY_ONE)

    assert model.get_node(claim) is None
    assert removed not in _all_stored_text(service)


@pytest.mark.parametrize("route", ["node", "session", "never_store"])
def test_a_delete_holds_the_write_lock_before_it_looks_for_outreach(
    tmp_path: Path, route: str
) -> None:
    model = UserModel(tmp_path)
    removed = "Dreads the dentist."
    claim = _claim(model, removed, "gone")
    service = _outreach_service(tmp_path, model)
    job = service.queue_greeting(DAY_ONE)
    assert job is not None
    claim_texts = model._claim_texts  # pyright: ignore[reportPrivateUsage]
    delivery: list[threading.Thread] = []

    def deliver_while_the_delete_reads(*args: object) -> set[str]:
        if not delivery:
            thread = threading.Thread(
                target=service.deliver, args=(job,), kwargs={"now": DAY_ONE}
            )
            delivery.append(thread)
            thread.start()
            thread.join(timeout=1.0)
            assert thread.is_alive(), "the delivery ran inside the delete"
        return claim_texts(*args)  # type: ignore[arg-type]

    model._claim_texts = deliver_while_the_delete_reads  # type: ignore[method-assign]
    if route == "node":
        assert model.delete_node(claim)
    elif route == "session":
        for index in range(3):
            model.delete_session_evidence(f"gone-{index}", remove_derived=True)
    else:
        model.add_boundary("never_store", "dentist")
    assert delivery
    delivery[0].join(timeout=30.0)

    assert not delivery[0].is_alive()
    assert model.get_node(claim) is None
    assert removed not in _all_stored_text(service)


def test_session_delete_locks_before_reading_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = UserModel(tmp_path)
    _claim(model, "Dreads the dentist.", "gone")
    connect = model._connect  # pyright: ignore[reportPrivateUsage]
    statements: list[str] = []

    @contextmanager
    def trace() -> Generator[sqlite3.Connection, None, None]:
        with connect() as connection:
            connection.set_trace_callback(statements.append)
            try:
                yield connection
            finally:
                connection.set_trace_callback(None)

    monkeypatch.setattr(model, "_connect", trace)
    model.delete_session_evidence("gone-0", remove_derived=True)

    provenance = next(
        i for i, sql in enumerate(statements) if "SELECT id, claim_kind, claim_id" in sql
    )
    assert "BEGIN IMMEDIATE" in statements[:provenance]


def test_a_delivery_during_a_delete_waits_for_it_and_writes_nothing_deleted(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    removed = "Dreads the dentist."
    claim = _claim(model, removed, "gone")
    service = _outreach_service(tmp_path, model)
    job = service.queue_greeting(DAY_ONE)
    assert job is not None
    tombstone = model._tombstone  # pyright: ignore[reportPrivateUsage]
    delivery: list[threading.Thread] = []

    def deliver_inside_the_delete(*args: object, **kwargs: object) -> object:
        if not delivery:
            thread = threading.Thread(
                target=service.deliver, args=(job,), kwargs={"now": DAY_ONE}
            )
            delivery.append(thread)
            thread.start()
            thread.join(timeout=1.0)
        return tombstone(*args, **kwargs)  # type: ignore[arg-type]

    model._tombstone = deliver_inside_the_delete  # type: ignore[method-assign]
    assert model.delete_node(claim)
    delivery[0].join(timeout=30.0)

    assert not delivery[0].is_alive()
    assert removed not in _all_stored_text(service)


def test_external_delivery_retries_are_bounded_and_idempotent(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    _proposal(model)

    def fail(_subscription: dict[str, object], _payload: str) -> None:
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.observability import telemetry

    service = ProactivityService(tmp_path, push_sender=_discard_push)
    calls: list[tuple[str, float, dict[str, str]]] = []
    monkeypatch.setattr(telemetry, "record_metric", _metric_recorder(calls))
    _settings(service, "check_in", quiet_start="00:00", quiet_end="00:00")
    now = datetime(2026, 7, 17, 12, tzinfo=UTC)
    service.enqueue("check_in", now - timedelta(seconds=5), idempotency_key="metric")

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
        for name, value, attrs in calls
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
        for name, value, _ in calls
    )
    queue_series = {
        (attrs["state"], attrs["channel"])
        for name, _, attrs in calls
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
    ) in calls
    subscription_events = [
        attrs["event"]
        for name, _, attrs in calls
        if name == "therapy_webpush_subscription_events_total"
    ]
    assert subscription_events == ["created", "refreshed", "invalidated"]
    active_counts = [
        value
        for name, value, _ in calls
        if name == "therapy_webpush_active_subscriptions"
    ]
    assert active_counts[-3:] == [1, 1, 0]
    assert "push.example" not in repr(calls)


def test_webpush_adapter_records_bounded_status_without_exception_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pywebpush

    from therapy.observability import telemetry

    keys = VapidKeys(tmp_path)
    monkeypatch.setattr(keys, "ensure", lambda: None)
    calls: list[tuple[str, float, dict[str, str]]] = []
    monkeypatch.setattr(telemetry, "record_metric", _metric_recorder(calls))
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
        for name, _, attrs in calls
        if name == "therapy_webpush_deliveries_total"
    ]
    assert statuses == ["2xx", "4xx"]
    ttl_values = [
        value for name, value, _ in calls if name == "therapy_webpush_ttl_seconds"
    ]
    assert ttl_values == [3_600, 3_600]
    assert "private-" not in repr(calls)
