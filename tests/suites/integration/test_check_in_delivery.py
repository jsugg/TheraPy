"""A check-in counts as sent only when it reached the person."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from tests.utils.type_contracts import HttpTestClient
from therapy.dialogue.outreach import Channel, ProactivityService
from therapy.knowledge.user_model import UserModel

DUE = datetime(2026, 7, 15, 18, tzinfo=UTC)
TOPIC = "the move to Lisbon"


class _Refused(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"push service answered {status}")
        self.response = SimpleNamespace(status_code=status)


class _PushService:
    """Stands in for the network: records what it accepts, refuses on request."""

    def __init__(self) -> None:
        self.status = 201
        self.attempts = 0
        self.accepted: list[tuple[str, str]] = []

    def __call__(
        self,
        subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
    ) -> None:
        del urgency
        self.attempts += 1
        if self.status >= 400:
            raise _Refused(self.status)
        self.accepted.append((str(subscription["endpoint"]), payload))


@pytest.fixture
def push() -> _PushService:
    return _PushService()


@pytest.fixture
def service(tmp_path: Path, push: _PushService) -> ProactivityService:
    service = ProactivityService(tmp_path, push_sender=push)
    _configure(service)
    return service


def _configure(
    service: ProactivityService,
    channel: Channel = "check_in",
    *,
    enabled: bool = True,
    topic: str | None = None,
    quiet: tuple[str, str] = ("00:00", "00:00"),
    at: str = "18:00",
    timezone: str = "UTC",
) -> None:
    service.update_settings(
        channel,
        enabled=enabled,
        timezone=timezone,
        quiet_start=quiet[0],
        quiet_end=quiet[1],
        schedule_time=at,
        schedule_day=2,
        frequency="daily",
        topic=topic,
    )


def _allow(service: ProactivityService, device: str = "phone") -> str:
    return service.subscribe(f"https://push.example/{device}", "p256dh", "auth")


def _old_check_in(service: ProactivityService, due: datetime, topic: str) -> None:
    """The rows the previous version left for one check-in nobody was sent."""
    stamp = due.isoformat(timespec="microseconds")
    period = due.date().isoformat()
    with sqlite3.connect(service.db_path) as db:
        db.execute(
            """
            INSERT INTO proactivity_jobs (id, channel, due_at, idempotency_key, topic,
                payload_json, state, attempt_count, result_json, created_at, updated_at,
                delivered_at)
            VALUES (?, 'check_in', ?, ?, ?, '{}', 'delivered', 1, '{"in_app": 1}', ?, ?, ?)
            """,
            (f"job-{period}", stamp, f"schedule:check_in:daily:{period}", topic,
             stamp, stamp, stamp),
        )
        db.execute(
            "INSERT INTO in_app_messages VALUES (?, ?, 'check_in', ?, 'queued', ?, NULL)",
            (f"message-{period}", f"job-{period}",
             f"A gentle check-in about {topic} is here whenever useful.", stamp),
        )


def test_a_due_check_in_reaches_the_allowed_device_at_its_time(
    service: ProactivityService, push: _PushService
) -> None:
    _configure(service, topic=TOPIC)
    _allow(service)

    service.tick(now=DUE - timedelta(minutes=1))
    before = [entry for entry in push.accepted]
    service.tick(now=DUE + timedelta(seconds=20))

    today = service.jobs()[-1]
    assert before == [], "yesterday's time is not the time the person chose"
    assert [endpoint for endpoint, _ in push.accepted] == ["https://push.example/phone"]
    payload = json.loads(push.accepted[0][1])
    assert payload["channel"] == "check_in"
    assert payload["job_id"] == today["id"]
    assert payload["url"] == "/#check-ins"
    assert "Lisbon" not in push.accepted[0][1], "the topic left the server"
    assert today["reach"] == "sent"

    opened = service.mark_opened(today["id"])
    assert opened is not None
    assert opened["reach"] == "opened"


def test_without_an_allowed_device_it_waits_and_is_not_sent(
    service: ProactivityService, push: _PushService
) -> None:
    _allow(service, "retired")
    service.unsubscribe(_allow(service, "retired"))

    service.tick(now=DUE)

    job = service.jobs()[0]
    assert push.attempts == 0
    assert job["state"] == "delivered"
    assert job["reach"] == "app_only"
    message = service.in_app_messages()[0]
    assert message["notified"] is False
    assert service.device_count() == 0

    assert service.mark_seen(str(message["id"]))
    assert service.jobs()[0]["reach"] == "seen"
    assert service.in_app_messages() == []


@pytest.mark.parametrize("status", [404, 410])
def test_a_dead_subscription_leaves_it_waiting_in_the_app(
    service: ProactivityService, push: _PushService, status: int
) -> None:
    push.status = status
    _allow(service)

    service.tick(now=DUE)
    assert service.jobs()[0]["reach"] is None
    service.tick(now=DUE + timedelta(minutes=5))

    job = service.jobs()[0]
    assert push.attempts == 1
    assert service.device_count() == 0
    assert (job["state"], job["reach"]) == ("delivered", "app_only")
    assert [m["notified"] for m in service.in_app_messages()] == [False]


def test_a_failing_push_service_is_retried_and_never_called_sent(
    service: ProactivityService, push: _PushService
) -> None:
    push.status = 500
    _allow(service)
    for minutes in range(0, 60, 5):
        service.tick(now=DUE + timedelta(minutes=minutes))

    job = service.jobs()[0]
    assert push.attempts == 3
    assert (job["state"], job["reach"]) == ("failed", "app_only")
    messages = service.in_app_messages()
    assert len(messages) == 1
    assert messages[0]["notified"] is False


def test_a_push_service_that_recovers_sends_it_once(
    service: ProactivityService, push: _PushService
) -> None:
    push.status = 500
    _allow(service)
    service.tick(now=DUE)
    push.status = 201
    for minutes in (5, 10, 15):
        service.tick(now=DUE + timedelta(minutes=minutes))

    assert len(push.accepted) == 1
    assert service.jobs()[0]["reach"] == "sent"
    assert len(service.in_app_messages()) == 1


def test_a_check_in_already_seen_is_not_notified_by_a_retry(
    service: ProactivityService, push: _PushService
) -> None:
    push.status = 500
    _allow(service)
    service.tick(now=DUE)
    assert service.mark_seen(str(service.in_app_messages()[0]["id"]))
    push.status = 201
    service.tick(now=DUE + timedelta(minutes=5))

    assert push.accepted == []
    assert service.jobs()[0]["reach"] == "seen"


@pytest.mark.parametrize("devices", [0, 1])
def test_two_days_leave_one_waiting_card(
    service: ProactivityService, push: _PushService, devices: int
) -> None:
    for number in range(devices):
        _allow(service, f"device-{number}")
    for day in range(2):
        service.tick(now=DUE + timedelta(days=day))

    waiting = service.in_app_messages()
    assert len(push.accepted) == 2 * devices
    assert len(service.jobs()) == 2
    assert [m["job_id"] for m in waiting] == [service.jobs()[-1]["id"]]

    assert service.mark_seen(str(waiting[0]["id"]))
    assert service.in_app_messages() == [], "the replaced card came back"


def test_different_topics_keep_their_own_card(service: ProactivityService) -> None:
    for day, topic in enumerate(["Sleep", "work", "sleep"]):
        _configure(service, topic=topic)
        service.tick(now=DUE + timedelta(days=day))

    assert [m["about"] for m in service.in_app_messages()] == ["work", "sleep"]


@pytest.mark.parametrize("off", ["device", "check_in", "skipped", "boundary", "muted"])
def test_nobody_who_turned_it_off_is_notified(
    service: ProactivityService, push: _PushService, off: str
) -> None:
    _configure(service, topic="Sleep")
    device = _allow(service)
    service.ensure_scheduled(DUE)
    if off == "device":
        service.unsubscribe(device)
    elif off == "check_in":
        _configure(service, topic="Sleep", enabled=False)
    elif off == "skipped":
        service.suppress_job(service.jobs()[0]["id"])
    elif off == "boundary":
        service.model.add_boundary("never_initiate", "sleep")
    else:
        service.suppress_topic("sleep")

    service.tick(now=DUE)

    assert push.attempts == 0


def test_the_push_channels_own_limits_still_hold(
    service: ProactivityService, push: _PushService
) -> None:
    _allow(service)
    _configure(service, "push", quiet=("17:00", "19:00"))
    service.tick(now=DUE)
    _configure(service, "push", topic="Sleep")
    service.tick(now=DUE + timedelta(days=1))

    assert push.attempts == 0
    assert [job["reach"] for job in service.jobs() if job["channel"] == "check_in"] == [
        "app_only", "app_only",
    ]


def test_quiet_hours_move_the_notification_to_their_end(
    service: ProactivityService, push: _PushService
) -> None:
    _configure(service, quiet=("17:00", "20:00"))
    _allow(service)
    service.tick(now=DUE)
    assert push.attempts == 0
    assert service.in_app_messages() == []

    service.tick(now=DUE + timedelta(hours=2, minutes=1))
    assert len(push.accepted) == 1


def test_a_check_in_hours_late_waits_in_the_app(
    service: ProactivityService, push: _PushService
) -> None:
    _allow(service)
    service.tick(now=DUE + timedelta(hours=5))

    assert push.attempts == 0
    assert len(service.in_app_messages()) == 1


def test_a_later_time_chosen_the_same_day_is_kept(
    service: ProactivityService, push: _PushService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Moving it to a time still to come must not wait until tomorrow."""
    clock = DUE
    monkeypatch.setattr("therapy.dialogue.outreach._utc_now", lambda: clock)
    _allow(service)
    _old_check_in(service, DUE, "Acompanhamento")
    clock = DUE + timedelta(minutes=40)
    _configure(service, at="19:00")
    service.tick(now=clock)
    assert push.attempts == 0

    for minutes in (60, 61, 90):
        service.tick(now=DUE + timedelta(minutes=minutes))
    assert len(push.accepted) == 1

    clock = DUE + timedelta(minutes=95)
    _configure(service, at="19:30")
    service.tick(now=clock)
    assert len(push.accepted) == 1, "a time already past was sent on the spot"


def test_turning_check_ins_on_leaves_no_card_for_an_earlier_time(
    service: ProactivityService, push: _PushService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "therapy.dialogue.outreach._utc_now", lambda: DUE + timedelta(minutes=30)
    )
    _allow(service)
    _configure(service)
    service.tick(now=DUE + timedelta(minutes=31))
    assert (push.attempts, service.jobs()) == (0, [])

    service.tick(now=DUE + timedelta(days=1))
    assert len(push.accepted) == 1


def test_a_new_time_zone_does_not_repeat_todays_check_in(
    service: ProactivityService, push: _PushService, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = DUE
    monkeypatch.setattr("therapy.dialogue.outreach._utc_now", lambda: clock)
    _allow(service)
    service.tick(now=clock)
    clock = DUE + timedelta(hours=1)
    _configure(service, timezone="America/Sao_Paulo")
    service.tick(now=DUE + timedelta(hours=3, minutes=1))

    assert len(push.accepted) == 1
    assert len(service.jobs()) == 1


def test_old_rows_are_neither_sent_nor_called_sent(
    tmp_path: Path, push: _PushService
) -> None:
    before = ProactivityService(tmp_path, push_sender=push)
    _configure(before, topic="Acompanhamento")
    _allow(before)
    for days in range(12, 0, -1):
        _old_check_in(before, DUE - timedelta(days=days), "Acompanhamento")
    with sqlite3.connect(before.db_path) as db:
        # The old page marked everything seen as soon as any tab loaded.
        db.execute(
            "UPDATE in_app_messages SET state = 'seen', seen_at = created_at "
            "WHERE id < 'message-2026-07-13'"
        )

    updated = ProactivityService(tmp_path, push_sender=push)
    updated.tick(now=DUE - timedelta(hours=6))

    assert push.attempts == 0, "an old check-in went out after the update"
    assert {job["reach"] for job in updated.jobs()} == {"app_only"}
    assert len(updated.in_app_messages()) == 1
    exported = updated.export_all()
    assert len(cast(list[object], exported["in_app_messages"])) == 12

    updated.tick(now=DUE)
    assert len(push.accepted) == 1
    assert len(updated.in_app_messages()) == 1


@pytest.mark.parametrize(
    ("topic", "about"),
    [
        (None, None),
        ("Acompanhamento", None),
        (" seguimiento. ", None),
        ("Check-in", None),
        ("check-ins", None),
        ("Sono", "Sono"),
        ("Acompanhamento do sono", "Acompanhamento do sono"),
    ],
)
def test_a_topic_that_only_names_the_feature_is_left_out(
    service: ProactivityService, topic: str | None, about: str | None
) -> None:
    _configure(service, topic=topic)
    service.tick(now=DUE)

    message = service.in_app_messages()[0]
    assert service.jobs()[0]["about"] == about
    assert message["about"] == about
    if about is None:
        assert "about" not in str(message["message"])


def test_a_greeting_and_a_digest_without_a_device_are_not_called_sent(
    service: ProactivityService,
) -> None:
    model: UserModel = service.model
    claim = None
    for index in range(3):
        claim = model.upsert_node(
            "pattern", "Late meetings drain energy.",
            session_id=f"s{index}", evidence_key=f"e{index}",
        )
    assert claim is not None
    assert model.propose(claim)
    _configure(service, enabled=False)
    _configure(service, "greeting")
    _configure(service, "digest")
    for day in range(2):
        greeting = service.queue_greeting(DUE + timedelta(days=day))
        assert greeting is not None
        service.tick(now=DUE + timedelta(days=day))

    assert {job["reach"] for job in service.jobs()} == {"app_only"}
    waiting = service.in_app_messages()
    assert sorted(str(m["channel"]) for m in waiting) == ["digest", "greeting"]
    statements = {m["channel"]: m["statement"] for m in waiting}
    assert statements == {"greeting": "Late meetings drain energy.", "digest": None}


def test_the_api_tells_waiting_from_seen(
    client: HttpTestClient, data_dir: Path
) -> None:
    service = ProactivityService(data_dir)
    _old_check_in(service, DUE - timedelta(days=1), "Acompanhamento")
    _old_check_in(service, DUE, "Acompanhamento")

    waiting = cast(dict[str, object], client.get("/api/proactivity/in-app?consume=false").json())
    messages = cast(list[dict[str, object]], waiting["messages"])
    assert waiting["devices"] == 0
    assert [(m["job_id"], m["about"], m["notified"]) for m in messages] == [
        ("job-2026-07-15", None, False)
    ]

    def reaches() -> list[object]:
        body = cast(dict[str, object], client.get("/api/proactivity/jobs").json())
        return [job["reach"] for job in cast(list[dict[str, object]], body["jobs"])]

    assert reaches() == ["app_only", "app_only"]
    seen = client.post(f"/api/proactivity/in-app/{messages[0]['id']}/seen")
    assert seen.status_code == 200, seen.text
    assert reaches() == ["app_only", "seen"]
    assert client.post("/api/proactivity/in-app/unknown/seen").status_code == 404
