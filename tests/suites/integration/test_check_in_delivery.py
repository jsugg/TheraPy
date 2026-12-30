"""A check-in counts as sent only when it reached the person."""

from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from zoneinfo import ZoneInfo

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


class _Killed(BaseException):
    """The server stopped here."""


class _PushService:
    """Stands in for the network: records what it accepts, refuses on request."""

    def __init__(self) -> None:
        self.status = 201
        self.refusing: dict[str, int] = {}
        self.attempts = 0
        self.accepted: list[tuple[str, str]] = []
        self.asked: list[tuple[str, int]] = []

    def __call__(
        self,
        subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 0,
    ) -> None:
        self.asked.append((urgency, ttl))
        self.attempts += 1
        endpoint = str(subscription["endpoint"])
        status = self.refusing.get(endpoint.rsplit("/", 1)[-1], self.status)
        if status >= 400:
            raise _Refused(status)
        self.accepted.append((endpoint, payload))

    def devices(self) -> list[str]:
        return [endpoint.rsplit("/", 1)[-1] for endpoint, _ in self.accepted]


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
    topic: str | None = TOPIC,
    quiet: tuple[str, str] = ("00:00", "00:00"),
    at: str = "18:00",
    timezone: str = "UTC",
    weekly: bool = False,
) -> None:
    service.update_settings(
        channel,
        enabled=enabled,
        timezone=timezone,
        quiet_start=quiet[0],
        quiet_end=quiet[1],
        schedule_time=at,
        schedule_day=2,
        frequency="weekly" if weekly else "daily",
        topic=topic,
    )


def _allow(service: ProactivityService, device: str = "phone") -> str:
    return service.subscribe(f"https://push.example/{device}", "p256dh", "auth")


def _withdraw(service: ProactivityService, how: str) -> None:
    """Take back a check-in about Sleep that is still to be sent."""
    if how == "check_in":
        _configure(service, topic="Sleep", enabled=False)
    elif how == "skipped":
        service.suppress_job(service.jobs()[0]["id"])
    elif how == "boundary":
        service.model.add_boundary("never_initiate", "sleep")
    else:
        service.suppress_topic("sleep")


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
            "INSERT INTO in_app_messages (id, job_id, channel, message, state, created_at, seen_at) "
            "VALUES (?, ?, 'check_in', ?, 'queued', ?, NULL)",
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
    [reopened] = service.in_app_messages()
    assert (reopened["id"], reopened["state"], reopened["disposition"]) == (message["id"], "seen", None)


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
    assert [m["job_id"] for m in service.in_app_messages()] == [waiting[0]["job_id"]]
    assert service.in_app_messages()[0]["state"] == "seen"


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
    else:
        _withdraw(service, off)

    service.tick(now=DUE)

    assert push.attempts == 0


def _seed_waiting_reflection(service: ProactivityService, statement: str = "Unstructured rest helps me recharge.") -> None:
    claim = None
    for idx in range(3):
        claim = service.model.upsert_node(
            "pattern",
            statement,
            session_id=f"seed-s{idx}",
            evidence_key=f"seed-e{idx}",
        )
    assert claim is not None
    assert service.model.propose(claim)


@pytest.mark.parametrize("topic", [None, TOPIC])
@pytest.mark.parametrize(
    "push_option",
    [
        {"enabled": False},
        {"enabled": True},
        {"enabled": True, "topic": "Sleep"},
        {"enabled": True, "quiet": ("17:00", "19:00")},
        {"enabled": False, "topic": "Sleep", "quiet": ("17:00", "19:00")},
    ],
    ids=["off", "on", "on-about-sleep", "on-but-quiet-then", "off-with-both"],
)
def test_the_push_option_has_no_say_in_check_ins(
    service: ProactivityService,
    push: _PushService,
    push_option: dict[str, object],
    topic: str | None,
) -> None:
    for device in ("phone", "laptop"):
        _allow(service, device)
    if topic is None:
        _seed_waiting_reflection(service)
    _configure(service, topic=topic)
    _configure(service, "push", **push_option)  # pyright: ignore[reportArgumentType]

    for day in range(3):
        service.tick(now=DUE + timedelta(days=day))

    assert push.devices() == ["phone", "laptop"] * 3
    assert [j["reach"] for j in service.jobs() if j["channel"] == "check_in"] == ["sent"] * 3


def test_the_push_option_still_decides_about_its_own_messages(
    service: ProactivityService, push: _PushService
) -> None:
    claim = None
    for index in range(3):
        claim = service.model.upsert_node(
            "pattern", "Late meetings drain energy.",
            session_id=f"s{index}", evidence_key=f"e{index}",
        )
    assert claim is not None
    assert service.model.propose(claim)
    _configure(service, enabled=False)
    _allow(service)

    _configure(service, "push", enabled=False)
    service.tick(now=DUE)
    _configure(service, "push", topic="piano")
    service.tick(now=DUE + timedelta(days=1))
    _configure(service, "push", topic="meetings", quiet=("17:00", "19:00"))
    service.tick(now=DUE + timedelta(days=2))
    assert push.attempts == 0

    service.tick(now=DUE + timedelta(days=2, hours=1, minutes=1))
    assert [json.loads(payload).get("channel") for _, payload in push.accepted] == [None]

    _configure(service, "push", topic="piano")
    _configure(service, "digest", topic=None)
    service.tick(now=DUE + timedelta(days=3))
    assert len(service.digests()) == 1
    assert push.attempts == 1, "a digest about everything was announced as one about piano"


@pytest.mark.parametrize("trouble", [429, 500, 503])
def test_a_device_that_fails_once_gets_its_own_retry(
    service: ProactivityService, push: _PushService, trouble: int
) -> None:
    for device in ("phone", "retired", "laptop"):
        _allow(service, device)
    push.refusing = {"laptop": trouble, "retired": 410}

    service.tick(now=DUE)
    job = service.jobs()[0]
    assert push.devices() == ["phone"]
    assert job["reach"] == "sent", "the phone has it"
    assert job["delivered_at"] is not None

    push.refusing = {}
    for minutes in (5, 10, 15):
        service.tick(now=DUE + timedelta(minutes=minutes))
    assert push.devices() == ["phone", "laptop"]
    job = service.jobs()[0]
    assert (job["state"], job["reach"]) == ("delivered", "sent")
    assert len(service.in_app_messages()) == 1


def test_a_device_that_keeps_failing_does_not_undo_the_one_that_has_it(
    service: ProactivityService, push: _PushService
) -> None:
    for device in ("phone", "laptop"):
        _allow(service, device)
    push.refusing = {"laptop": 500}
    for minutes in range(0, 60, 5):
        service.tick(now=DUE + timedelta(minutes=minutes))

    assert push.devices() == ["phone"]
    assert push.attempts == 4
    job = service.jobs()[0]
    assert (job["state"], job["reach"]) == ("delivered", "sent")
    assert service.in_app_messages()[0]["notified"] is True


def test_opening_it_on_one_device_ends_the_retries_for_the_other(
    service: ProactivityService, push: _PushService
) -> None:
    for device in ("phone", "laptop"):
        _allow(service, device)
    push.refusing = {"laptop": 500}
    service.tick(now=DUE)
    assert service.mark_opened(service.jobs()[0]["id"]) is not None

    push.refusing = {}
    service.tick(now=DUE + timedelta(minutes=5))
    assert push.devices() == ["phone"]
    assert service.jobs()[0]["reach"] == "opened"


def test_a_restart_between_two_devices_repeats_neither(
    service: ProactivityService, push: _PushService, tmp_path: Path
) -> None:
    for device in ("phone", "laptop"):
        _allow(service, device)

    def killed(
        subscription: dict[str, object], payload: str, *, urgency: str = "normal", ttl: int = 0
    ) -> None:
        if push.accepted:
            raise _Killed
        push(subscription, payload, urgency=urgency, ttl=ttl)

    service.push_sender = killed
    with pytest.raises(_Killed):
        service.tick(now=DUE)

    restarted = ProactivityService(tmp_path, push_sender=push)
    restarted.tick(now=DUE + timedelta(minutes=1))
    assert push.devices() == ["phone", "laptop"]


@pytest.mark.parametrize(
    ("back_after", "expected"),
    [(timedelta(minutes=10), ["phone"]), (timedelta(hours=5), [])],
)
def test_a_server_that_stopped_while_sending_does_not_notify_hours_late(
    service: ProactivityService,
    push: _PushService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    back_after: timedelta,
    expected: list[str],
) -> None:
    def killed(
        subscription: dict[str, object], payload: str, *, urgency: str = "normal", ttl: int = 0
    ) -> None:
        del subscription, payload, urgency, ttl
        raise _Killed

    _allow(service)
    service.push_sender = killed
    with pytest.raises(_Killed):
        service.tick(now=DUE)

    monkeypatch.setattr("therapy.dialogue.outreach._utc_now", lambda: DUE + back_after)
    ProactivityService(tmp_path, push_sender=push).tick(now=DUE + back_after)
    assert push.devices() == expected
    assert len(service.in_app_messages()) == 1


def test_a_retry_that_meets_quiet_hours_repeats_no_device(
    service: ProactivityService, push: _PushService
) -> None:
    evening = datetime(2026, 7, 15, 21, 58, tzinfo=UTC)
    _configure(service, at="21:58", quiet=("22:00", "07:00"))
    for device in ("phone", "laptop"):
        _allow(service, device)
    push.refusing = {"laptop": 503}
    for minutes in range(10):
        service.tick(now=evening + timedelta(minutes=minutes))
    assert push.devices() == ["phone"]

    push.refusing = {}
    for minutes in range(10):
        service.tick(now=evening + timedelta(hours=9, minutes=minutes))
    assert push.devices() == ["phone", "laptop"]
    [job] = service.jobs()
    assert (job["state"], job["reach"]) == ("delivered", "sent")
    assert datetime.fromisoformat(str(job["delivered_at"])) == evening


@pytest.mark.parametrize("how", ["check_in", "skipped", "boundary", "muted"])
def test_a_check_in_the_phone_has_stays_in_the_list_when_the_rest_is_called_off(
    service: ProactivityService, push: _PushService, how: str
) -> None:
    _configure(service, topic="Sleep")
    for device in ("phone", "laptop"):
        _allow(service, device)
    push.refusing = {"laptop": 503}
    service.tick(now=DUE)

    push.refusing = {}
    _withdraw(service, how)
    service.tick(now=DUE + timedelta(minutes=5))
    assert push.devices() == ["phone"]
    [job] = service.jobs()
    assert (job["state"], job["reach"]) == ("suppressed", "sent")
    assert datetime.fromisoformat(str(job["delivered_at"])) == DUE
    assert [m["notified"] for m in service.in_app_messages()] == [True]
    opened = service.mark_opened(job["id"])
    assert opened is not None
    assert opened["reach"] == "opened"


def test_a_new_topic_does_not_cost_the_check_in_waiting_for_quiet_hours(
    service: ProactivityService, push: _PushService
) -> None:
    _configure(service, topic="Sleep", quiet=("17:00", "20:00"))
    _allow(service)
    service.tick(now=DUE)
    _configure(service, topic=TOPIC, quiet=("17:00", "20:00"))
    service.tick(now=DUE + timedelta(hours=2, minutes=1))

    assert push.devices() == ["phone"]
    assert [m["about"] for m in service.in_app_messages()] == [TOPIC]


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


@pytest.mark.parametrize(
    ("quiet", "zone", "hours"),
    [
        (("00:00", "00:00"), "UTC", 12),
        (("22:00", "08:00"), "UTC", 4),
        (("07:00", "08:00"), "UTC", 12),
        (("22:00", "08:00"), "Europe/Lisbon", 4),
    ],
)
def test_a_sleeping_phone_is_woken_and_one_that_is_off_gets_it_before_quiet_hours(
    service: ProactivityService,
    push: _PushService,
    quiet: tuple[str, str],
    zone: str,
    hours: int,
) -> None:
    _configure(service, quiet=quiet, timezone=zone)
    _allow(service)
    service.tick(now=datetime(2026, 7, 15, 18, tzinfo=ZoneInfo(zone)))
    assert push.asked == [("high", hours * 3600)]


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
    _configure(service, enabled=False)
    _configure(service)
    service.tick(now=DUE + timedelta(minutes=31))
    assert (push.attempts, service.jobs()) == (0, [])

    service.tick(now=DUE + timedelta(days=1))
    assert len(push.accepted) == 1


def test_real_clock_tick_overlapping_opt_in_does_not_deliver_passed_check_in(
    tmp_path: Path, push: _PushService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live scheduler tick that enters before opt-in commits must not deliver yesterday's slot."""
    service = ProactivityService(tmp_path, push_sender=push)
    _allow(service)
    past = (datetime.now(UTC) - timedelta(hours=3)).strftime("%H:%M")

    tick_entered = threading.Event()
    opt_in_committed = threading.Event()
    tick_started_at: list[datetime] = []
    tick_result: list[int] = []
    tick_error: list[BaseException] = []
    original_ensure = service.ensure_scheduled

    def paused_ensure(now: datetime | None = None) -> int:
        tick_started_at.append(datetime.now(UTC))
        tick_entered.set()
        assert opt_in_committed.wait(5), "opt-in did not commit in time"
        return original_ensure(now)

    monkeypatch.setattr(service, "ensure_scheduled", paused_ensure)

    def run_tick() -> None:
        try:
            tick_result.append(service.tick())
        except BaseException as exc:  # pragma: no cover - surfaced below
            tick_error.append(exc)

    worker = threading.Thread(target=run_tick)
    worker.start()
    try:
        assert tick_entered.wait(5), "scheduler tick did not reach ensure_scheduled"
        while datetime.now(UTC) <= tick_started_at[0]:
            time.sleep(0.001)
        _configure(service, enabled=True, at=past, topic="planning")
    finally:
        opt_in_committed.set()
        worker.join(timeout=5)

    assert not worker.is_alive()
    assert tick_error == []
    assert tick_result == [0]
    assert push.attempts == 0
    assert service.jobs() == []
    assert service.in_app_messages() == []


def test_real_clock_tick_under_backward_clock_skew_does_not_deliver_passed_slot(
    service: ProactivityService, push: _PushService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backward wall-clock step after opt-in must not collapse updated_at to datetime.min."""
    clock = DUE + timedelta(minutes=30)
    monkeypatch.setattr("therapy.dialogue.outreach._utc_now", lambda: clock)
    _allow(service)
    _configure(service, enabled=False)
    _configure(service)

    clock = DUE + timedelta(minutes=29, seconds=58)
    assert service.ensure_scheduled() == 0
    assert service.tick() == 0
    assert (push.attempts, service.jobs(), service.in_app_messages()) == (0, [], [])

    clock = DUE + timedelta(days=1)
    assert service.tick() == 1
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


class _Trip:
    """A person who travels while the scheduler ticks and the phone listens."""

    def __init__(
        self, service: ProactivityService, push: _PushService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.service, self.push = service, push
        self.now = DUE
        self.received: list[datetime] = []
        monkeypatch.setattr("therapy.dialogue.outreach._utc_now", lambda: self.now)

    def begin(self, start: str, zone: str, at: str, *, weekly: bool = False) -> None:
        self.now = datetime.fromisoformat(start).replace(tzinfo=UTC)
        _configure(self.service, enabled=False)
        _configure(self.service, timezone=zone, at=at, weekly=weekly)
        _allow(self.service)

    def move(self, zone: str, how: str = "accepted") -> None:
        if how == "typed":
            row = self.service.channel_settings("check_in")
            _configure(
                self.service, timezone=zone, at=row["schedule_time"],
                topic=row["topic"], weekly=row["frequency"] == "weekly",
            )
        elif how == "accepted":
            self.service.accept_timezone(zone)
        else:
            with sqlite3.connect(self.service.db_path) as db:
                db.execute("UPDATE proactivity_settings SET timezone_source = 'auto'")
            assert self.service.detected_timezone(zone)["timezone"] == zone

    def live(
        self,
        hours: float,
        moves: Mapping[str, str] | None = None,
        how: str = "auto",
        every: int = 30,
    ) -> None:
        due = {
            datetime.fromisoformat(at).replace(tzinfo=UTC): zone
            for at, zone in (moves or {}).items()
        }
        end = self.now + timedelta(hours=hours)
        while self.now < end:
            if self.now in due:
                self.move(due.pop(self.now), how)
            had = len(self.push.accepted)
            self.service.tick(now=self.now)
            self.received += [self.now] * (len(self.push.accepted) - had)
            self.now += timedelta(minutes=every)
        assert not due, "the trip ended before a move"

    def utc(self) -> list[str]:
        return [moment.strftime("%d %H:%M") for moment in self.received]


@pytest.fixture
def trip(
    service: ProactivityService, push: _PushService, monkeypatch: pytest.MonkeyPatch
) -> _Trip:
    return _Trip(service, push, monkeypatch)


# 18:00 is 18:00 UTC in Lisbon, 21:00 in Sao Paulo, 14:00 in Dubai, 09:00 in Tokyo,
# 02:00 the next day in Los Angeles, 05:00 in Auckland and 04:00 the next day in Honolulu.
@pytest.mark.parametrize("how", ["auto", "accepted", "typed"])
@pytest.mark.parametrize(
    ("home", "moves", "expected"),
    [
        ("Europe/Lisbon", {}, ["12 18:00", "13 18:00", "14 18:00"]),
        ("Europe/Lisbon", {"2026-01-13T17:00": "America/Sao_Paulo"},
         ["12 18:00", "13 21:00", "14 21:00"]),
        ("Europe/Lisbon", {"2026-01-13T19:00": "America/Sao_Paulo"},
         ["12 18:00", "13 18:00", "14 21:00"]),
        ("Europe/Lisbon", {"2026-01-13T10:00": "Asia/Dubai"},
         ["12 18:00", "13 14:00", "14 14:00"]),
        ("Europe/Lisbon", {"2026-01-13T17:00": "Asia/Dubai"},
         ["12 18:00", "13 17:00", "14 14:00"]),
        ("Europe/Lisbon", {"2026-01-13T19:00": "Asia/Dubai"},
         ["12 18:00", "13 18:00", "14 14:00"]),
        # West over the date line lives the same date twice, with an evening in each.
        ("Asia/Tokyo", {"2026-01-13T20:00": "America/Los_Angeles"},
         ["12 09:00", "13 09:00", "14 02:00"]),
        ("Pacific/Auckland", {"2026-01-13T14:00": "Pacific/Honolulu"},
         ["12 05:00", "13 05:00", "14 04:00"]),
        # East over it skips a date, and nobody was there for its evening.
        ("Pacific/Honolulu", {"2026-01-13T20:00": "Pacific/Auckland"},
         ["12 04:00", "13 04:00", "14 05:00"]),
        ("America/Los_Angeles", {"2026-01-13T10:00": "Asia/Tokyo"},
         ["12 02:00", "13 02:00", "14 09:00"]),
        # A laptop at home and a phone abroad take turns in reporting.
        ("Europe/Lisbon", {
            "2026-01-13T09:00": "Asia/Dubai", "2026-01-13T13:00": "Europe/Lisbon",
            "2026-01-13T16:00": "Asia/Dubai", "2026-01-13T17:00": "Europe/Lisbon",
            "2026-01-13T17:30": "Asia/Dubai", "2026-01-13T19:00": "Europe/Lisbon",
         }, ["12 18:00", "13 16:00", "14 18:00"]),
    ],
    ids=[
        "stay", "west-before", "west-after", "east-before", "east-over", "east-after",
        "tokyo-los-angeles", "auckland-honolulu", "honolulu-auckland", "los-angeles-tokyo",
        "two-devices",
    ],
)
def test_travel_neither_repeats_nor_drops_a_check_in(
    trip: _Trip, home: str, moves: dict[str, str], expected: list[str], how: str
) -> None:
    trip.begin("2026-01-12T00:00", home, "18:00")
    trip.live(72, moves, how)

    assert trip.utc() == expected
    cards = [m for m in trip.service.in_app_messages() if not m["notified"]]
    assert cards == [], "a time nobody lived through left a card"


@pytest.mark.parametrize("how", ["auto", "accepted", "typed"])
def test_arriving_on_the_first_day_keeps_the_first_check_in(trip: _Trip, how: str) -> None:
    trip.begin("2026-01-12T15:00", "Europe/Lisbon", "18:00")
    trip.live(48, {"2026-01-12T17:00": "Asia/Dubai"}, how)
    assert trip.utc() == ["12 17:00", "13 14:00", "14 14:00"]


@pytest.mark.parametrize("zone", ["Europe/Madrid", "America/Sao_Paulo", "Asia/Tokyo"])
def test_a_time_that_had_passed_is_not_made_up_for_by_travel(trip: _Trip, zone: str) -> None:
    """Chosen at 19:00 for 18:00, the first one is tomorrow's."""
    trip.begin("2026-01-12T19:00", "Europe/Lisbon", "18:00")
    trip.live(6, {"2026-01-12T19:30": zone})
    late = {"America/Sao_Paulo": ["12 21:00"]}
    assert trip.utc() == late.get(zone, [])


def test_a_new_time_and_a_new_zone_saved_together_wait_for_that_time(trip: _Trip) -> None:
    trip.begin("2026-01-12T00:00", "Europe/Lisbon", "18:00")
    trip.live(41)
    _configure(trip.service, timezone="Asia/Dubai", at="14:00")
    trip.live(24)
    assert trip.utc() == ["12 18:00", "14 10:00"]


@pytest.mark.parametrize("how", ["auto", "accepted", "typed", "before-the-update"])
def test_travel_on_the_day_of_the_update_does_not_repeat_it(trip: _Trip, how: str) -> None:
    """The rows of the version before say neither the zone nor the time chosen."""
    trip.begin("2026-01-10T00:00", "Europe/Lisbon", "18:00")
    _old_check_in(trip.service, datetime(2026, 1, 12, 18, tzinfo=UTC), "Sono")
    trip.now = datetime(2026, 1, 12, 19, tzinfo=UTC)
    if how == "before-the-update":
        with sqlite3.connect(trip.service.db_path) as db:
            db.execute(
                "UPDATE proactivity_settings SET timezone = 'America/Sao_Paulo', updated_at = ?",
                (trip.now.isoformat(timespec="microseconds"),),
            )
    else:
        trip.move("America/Sao_Paulo", how)
    trip.live(30)
    assert trip.utc() == ["13 21:00"]


@pytest.mark.parametrize(
    ("zone", "at", "start", "expected"),
    [
        ("Europe/Lisbon", "18:00", "2026-03-27T20:00", ["28 18:00", "29 17:00", "30 17:00"]),
        ("Europe/Lisbon", "18:00", "2026-10-23T20:00", ["24 17:00", "25 18:00", "26 18:00"]),
        # 01:30 does not exist on the first of these nights and comes twice on the second.
        ("Europe/Lisbon", "01:30", "2026-03-27T20:00", ["28 01:30", "29 01:30", "30 00:30"]),
        ("Europe/Lisbon", "01:30", "2026-10-23T20:00", ["24 00:30", "25 00:30", "26 01:30"]),
        ("America/New_York", "18:00", "2026-03-06T23:30", ["07 23:00", "08 22:00", "09 22:00"]),
        ("America/New_York", "01:30", "2026-10-31T00:00", ["31 05:30", "01 05:30", "02 06:30"]),
    ],
)
def test_daylight_saving_keeps_one_a_day_at_the_same_local_time(
    trip: _Trip, zone: str, at: str, start: str, expected: list[str]
) -> None:
    trip.begin(start, zone, at)
    trip.live(72)
    assert trip.utc() == expected


@pytest.mark.parametrize(
    ("start", "down_until", "expected"),
    [
        ("2026-03-28T23:00", None, ["29 01:30"]),
        ("2026-10-24T23:00", None, ["25 00:30"]),
        # A restart across the first 01:30 must not wait for the second one.
        ("2026-10-24T23:00", "2026-10-25T01:00", ["25 01:00"]),
    ],
)
def test_the_night_the_clocks_change_brings_one(
    trip: _Trip, start: str, down_until: str | None, expected: list[str]
) -> None:
    trip.begin(start, "Europe/Lisbon", "01:30")
    if down_until:
        trip.now = datetime.fromisoformat(down_until).replace(tzinfo=UTC)
    trip.live(6, every=5)
    assert trip.utc() == expected
    assert len(trip.service.jobs()) == 1


def test_weekly_check_ins_survive_travel(trip: _Trip) -> None:
    trip.begin("2026-01-12T00:00", "Europe/Lisbon", "18:00", weekly=True)
    trip.live(24 * 24, {
        "2026-01-14T19:00": "America/Sao_Paulo",
        "2026-01-21T20:00": "Europe/Lisbon",
        "2026-01-28T17:00": "Asia/Dubai",
    })
    assert trip.utc() == ["14 18:00", "21 20:00", "28 17:00", "04 14:00"]


ZONES = [
    "Pacific/Kiritimati", "Pacific/Auckland", "Asia/Tokyo", "Asia/Kolkata", "Asia/Dubai",
    "Europe/Lisbon", "America/Sao_Paulo", "America/New_York", "America/Los_Angeles",
    "Pacific/Honolulu", "Pacific/Pago_Pago",
]


@pytest.mark.parametrize("seed", range(6))
def test_no_route_brings_two_close_together_or_leaves_a_day_out(trip: _Trip, seed: int) -> None:
    route = random.Random(seed)
    trip.begin(
        route.choice(["2026-03-24T00:00", "2026-10-22T00:00"]), route.choice(ZONES),
        route.choice(["00:30", "07:00", "12:00", "18:00", "23:30"]),
    )
    start = trip.now
    for _ in range(25):
        trip.live(route.choice([0.5, 3, 7, 12, 20]))
        trip.move(route.choice(ZONES), route.choice(["auto", "accepted", "typed"]))
    trip.live(1)

    stops = [start, *trip.received, trip.now]
    gaps = [after - before for before, after in zip(stops, stops[1:], strict=False)]
    assert min(gaps[1:-1]) >= timedelta(hours=12), sorted(gaps)
    assert max(gaps) <= timedelta(hours=37), sorted(gaps)


def test_a_check_in_arrives_at_the_local_time_after_landing(trip: _Trip) -> None:
    trip.begin("2026-01-12T00:00", "Europe/Lisbon", "18:00")
    trip.live(96, {"2026-01-13T10:00": "America/New_York", "2026-01-14T15:00": "Asia/Tokyo"})
    tokyo = ZoneInfo("Asia/Tokyo")
    assert trip.received[-1].astimezone(tokyo).strftime("%H:%M") == "18:00"


def test_old_rows_are_neither_sent_nor_called_sent(
    tmp_path: Path, push: _PushService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("therapy.dialogue.outreach._utc_now", lambda: DUE)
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
    # Legacy bulk-marked in_app_messages.seen_at rows stay 'app_only' (never claimed 'seen' or 'opened').
    assert {job["reach"] for job in updated.jobs()} == {"app_only"}
    assert len(updated.in_app_messages()) == 1
    exported = updated.export_all()
    assert len(cast(list[object], exported["in_app_messages"])) == 12

    _configure(updated, topic="Sleep")
    updated.tick(now=DUE)
    assert len(push.accepted) == 1
    assert len(updated.in_app_messages()) == 2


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

    assert service.jobs()[0]["about"] == about
    message = service.in_app_messages()[0]
    assert message["about"] == about
    assert service.jobs()[0]["state"] == "delivered"
    if about is None:
        assert service.jobs()[0]["message"] is None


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
    _configure(service, "greeting", topic=None)
    _configure(service, "digest", topic=None)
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
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("therapy.dialogue.outreach._utc_now", lambda: DUE)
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


def test_seeing_a_notified_check_in_in_app_marks_seen_not_opened_and_exposes_topic(
    service: ProactivityService, push: _PushService
) -> None:
    """Viewing a check-in card in the app never falsely labels a pushed check-in as Opened."""
    _configure(service, topic=TOPIC)
    _allow(service)
    service.tick(now=DUE)

    job = service.jobs()[0]
    assert job["reach"] == "sent"
    assert job["opened_at"] is None
    assert job["about"] == TOPIC
    assert job["message"] is None, "redundant boilerplate for explicit topic should stay hidden"

    msg_id = str(service.in_app_messages()[0]["id"])
    assert service.mark_seen(msg_id)
    after_seen = service.jobs()[0]
    assert after_seen["opened_at"] is None, "mark_seen falsely stamped opened_at"
    assert after_seen["seen_at"] is not None
    assert after_seen["reach"] == "seen"
    assert after_seen["about"] == TOPIC

    opened = service.mark_opened(job["id"])
    assert opened is not None
    assert opened["opened_at"] is not None
    assert opened["reach"] == "opened"


def test_daily_check_in_without_topic_grounds_in_recent_session_and_rotates(
    service: ProactivityService, push: _PushService
) -> None:
    """Enabled topicless daily check-ins ground in recent sessions, respect boundaries, and rotate."""
    from therapy.memory.store import MemoryStore

    store = MemoryStore(service.data_dir)

    def summarized(summary: str, title: str) -> str:
        sid = store.create_session(persona="nico")
        for text in ("Aconteceu uma coisa", "Vou explicar", "Quero tentar de novo"):
            store.add_turn(sid, "user", "voice", "pt", text)
        store.end_session(sid, summary=summary)
        store.set_auto_title(sid, title)
        return sid

    summarized("Discussed workplace conflict.", "Conflito no trabalho")
    summarized("Talked about heat and tomorrow's presentation.", "Calor e apresentação de amanhã")
    summarized("Missed going out for a run and doing sports.", "Saudade de voltar ao esporte")
    s_deleted = summarized("Deleted conversation.", "Conversa apagada")
    store.delete_session(s_deleted)
    s_greeting = store.create_session(persona="nico")
    store.set_auto_title(s_greeting, "Hola, Nico. ¿Cómo estás?")

    service.model.add_boundary("never_initiate", "trabalho")
    _configure(service, topic=None)
    _allow(service)

    service.tick(now=DUE)
    assert len(push.accepted) == 1
    assert "esporte" not in push.accepted[0][1]
    job1 = service.jobs()[-1]
    assert job1["state"] == "delivered"
    assert job1["reach"] == "sent"
    assert job1["about"] is None
    assert job1["message"] == "Saudade de voltar ao esporte"
    waiting1 = service.in_app_messages()
    assert len(waiting1) == 1
    assert waiting1[0]["context"] == "Saudade de voltar ao esporte"

    # Next day rotates to the next eligible summarized session (never blocked/deleted/greeting-only).
    service.tick(now=DUE + timedelta(days=1))
    assert len(push.accepted) == 2
    job2 = service.jobs()[-1]
    assert job2["state"] == "delivered"
    assert job2["message"] == "Calor e apresentação de amanhã"
    assert "trabalho" not in str(job2["message"]).lower()
    assert "apagada" not in str(job2["message"]).lower()


def test_daily_check_in_without_topic_prefers_reflection_then_memory_then_warm_fallback(
    service: ProactivityService, push: _PushService
) -> None:
    """Priority order: waiting reflection -> eligible memory node -> warm fallback (never silent skip)."""
    _configure(service, topic=None)
    _allow(service)

    # 1. Empty memory & sessions: still fires on schedule with no English boilerplate snippet.
    service.tick(now=DUE)
    assert len(push.accepted) == 1
    empty_job = service.jobs()[-1]
    assert empty_job["state"] == "delivered"
    assert empty_job["reach"] == "sent"
    assert empty_job["message"] is None
    waiting_empty = service.in_app_messages()
    assert len(waiting_empty) == 1
    assert waiting_empty[0]["context"] is None

    # 2. Eligible memory node (with blocked node skipped) grounds the check-in cleanly.
    service.model.add_boundary("never_initiate", "finances")
    service.model.upsert_node(
        "goal",
        "The user worries about personal finances.",
        session_id="s-fin",
        evidence_key="e-fin",
    )
    service.model.upsert_node(
        "goal",
        "The user wants to get back into exercising, especially running.",
        session_id="s-run",
        evidence_key="e-run",
    )
    service.tick(now=DUE + timedelta(days=1))
    assert len(push.accepted) == 2
    assert "running" not in push.accepted[1][1]
    mem_job = service.jobs()[-1]
    assert mem_job["state"] == "delivered"
    assert mem_job["message"] is not None
    assert "running" in str(mem_job["message"]).lower()
    assert not str(mem_job["message"]).lower().startswith("the user ")
    assert "finances" not in str(mem_job["message"]).lower()

    # 3. Once a reflection is waiting, check_in prioritizes it with insight_id and delivers once-only.
    claim = None
    for idx in range(3):
        claim = service.model.upsert_node(
            "pattern",
            "Unstructured weekends with guitar help me recharge.",
            session_id=f"s{idx}",
            evidence_key=f"e{idx}",
        )
    assert claim is not None
    assert service.model.propose(claim)

    service.tick(now=DUE + timedelta(days=2))
    assert len(push.accepted) == 3
    assert "guitar" not in push.accepted[2][1]
    waiting = service.in_app_messages()
    assert any(m.get("insight_id") is not None for m in waiting)
    ref_job = service.jobs()[-1]
    assert ref_job["state"] == "delivered"
    assert "guitar" in str(ref_job["message"]).lower()


def test_legacy_history_housekeeping_repairs_false_opened_and_hides_boilerplate(
    tmp_path: Path, push: _PushService
) -> None:
    """Startup housekeeping repairs pre-fix opened_at==seen_at rows while preserving genuine opens."""
    service = ProactivityService(tmp_path, push_sender=push)
    _configure(service, topic=None)
    delivered_ts = "2026-12-27T11:30:05.515631+00:00"
    false_open_ts = "2026-12-27T17:45:38.420220+00:00"
    real_open_ts = "2026-12-26T12:00:00.000000+00:00"
    later_seen_ts = "2026-12-26T16:17:18.054175+00:00"
    push_result = json.dumps({"push_subscriptions": 1, "devices": ["d1"], "in_app": 1})

    with sqlite3.connect(service.db_path) as db:
        # 1. Pre-fix bug: mark_seen stamped identical opened_at == seen_at + boilerplate text.
        db.execute(
            "INSERT INTO proactivity_jobs (id, channel, due_at, idempotency_key, topic, "
            "payload_json, state, attempt_count, result_json, created_at, updated_at, delivered_at, opened_at) "
            "VALUES ('job-false', 'check_in', ?, 'k-false', NULL, '{}', 'delivered', 1, ?, ?, ?, ?, ?)",
            (delivered_ts, push_result, delivered_ts, false_open_ts, delivered_ts, false_open_ts),
        )
        db.execute(
            "INSERT INTO in_app_messages (id, job_id, channel, message, state, created_at, seen_at) "
            "VALUES ('msg-false', 'job-false', 'check_in', "
            "'A gentle check-in is here whenever it would be useful.', 'seen', ?, ?)",
            (delivered_ts, false_open_ts),
        )
        # 2. Genuine push open (opened_at != seen_at).
        db.execute(
            "INSERT INTO proactivity_jobs (id, channel, due_at, idempotency_key, topic, "
            "payload_json, state, attempt_count, result_json, created_at, updated_at, delivered_at, opened_at) "
            "VALUES ('job-real', 'check_in', ?, 'k-real', 'Sleep', '{}', 'delivered', 1, ?, ?, ?, ?, ?)",
            (delivered_ts, push_result, delivered_ts, real_open_ts, delivered_ts, real_open_ts),
        )
        db.execute(
            "INSERT INTO in_app_messages (id, job_id, channel, message, state, created_at, seen_at) "
            "VALUES ('msg-real', 'job-real', 'check_in', "
            "'A gentle check-in about Sleep is here whenever useful.', 'seen', ?, ?)",
            (delivered_ts, later_seen_ts),
        )
        # 3. Genuine push open with no seen_at.
        db.execute(
            "INSERT INTO proactivity_jobs (id, channel, due_at, idempotency_key, topic, "
            "payload_json, state, attempt_count, result_json, created_at, updated_at, delivered_at, opened_at) "
            "VALUES ('job-push-only', 'check_in', ?, 'k-push', 'Sleep', '{}', 'delivered', 1, ?, ?, ?, ?, ?)",
            (delivered_ts, push_result, delivered_ts, real_open_ts, delivered_ts, real_open_ts),
        )

    restarted = ProactivityService(tmp_path, push_sender=push)
    by_id = {job["id"]: job for job in restarted.jobs()}

    assert by_id["job-false"]["opened_at"] is None
    assert by_id["job-false"]["seen_at"] is None
    assert by_id["job-false"]["reach"] == "sent"
    assert by_id["job-false"]["message"] is None

    assert by_id["job-real"]["opened_at"] == real_open_ts
    assert by_id["job-real"]["reach"] == "opened"
    assert by_id["job-real"]["about"] == "Sleep"
    assert by_id["job-real"]["message"] is None

    assert by_id["job-push-only"]["opened_at"] == real_open_ts
    assert by_id["job-push-only"]["reach"] == "opened"

    # Idempotent on subsequent restarts.
    assert restarted.repair_legacy_outreach_history() == 0


def test_next_scheduled_reports_upcoming_window_for_enabled_channels(
    client: HttpTestClient, data_dir: Path
) -> None:
    """GET /api/proactivity/jobs returns the next scheduled window even with no pending row."""
    service = ProactivityService(data_dir)
    assert service.next_scheduled(now=DUE) is None
    initial = cast(dict[str, object], client.get("/api/proactivity/jobs").json())
    assert initial["upcoming"] is None

    # Enable push at 08:00 and check_in at 08:30 in America/Sao_Paulo.
    _configure(service, "push", enabled=True, topic=None, at="08:00", timezone="America/Sao_Paulo")
    _configure(service, "check_in", enabled=True, topic=None, at="08:30", timezone="America/Sao_Paulo")
    _configure(service, "digest", enabled=True, topic=None, at="10:00", timezone="America/Sao_Paulo")

    now_brt = datetime(2026, 12, 28, 13, 14, tzinfo=UTC)  # 10:14 AM BRT
    upcoming = service.next_scheduled(now=now_brt)
    assert upcoming is not None
    # With 0 waiting reflections, guaranteed check_in (08:30 BRT = 11:30 UTC next day) is preferred over content-gated push.
    assert upcoming["channel"] == "check_in"
    assert datetime.fromisoformat(str(upcoming["due_at"])) == datetime(
        2026, 12, 29, 11, 30, tzinfo=UTC
    )
    assert upcoming["scheduled"] is True

    # API exposes the additive upcoming object.
    api_body = cast(dict[str, object], client.get("/api/proactivity/jobs").json())
    assert api_body["upcoming"] is not None
    api_upcoming = cast(dict[str, object], api_body["upcoming"])
    assert api_upcoming["channel"] == "check_in"

    # Respect quiet hours: schedule inside quiet hours shifts to quiet_end.
    _configure(
        service,
        "check_in",
        enabled=True,
        topic="Morning walks",
        at="07:00",
        quiet=("22:00", "08:00"),
        timezone="UTC",
    )
    shifted = service.next_scheduled(now=datetime(2026, 7, 15, 12, 0, tzinfo=UTC))
    assert shifted is not None
    assert datetime.fromisoformat(str(shifted["due_at"])) == datetime(
        2026, 7, 16, 8, 0, tzinfo=UTC
    )
    assert shifted["about"] == "Morning walks"


def _personal_payload(service: ProactivityService) -> str:
    service.model.upsert_node("goal", "Saudade de voltar ao esporte", session_id="sport")
    service.tick(now=DUE)
    with sqlite3.connect(service.db_path) as db:
        [payload] = db.execute("SELECT payload_json FROM proactivity_jobs").fetchone()
        db.execute("DELETE FROM in_app_messages")
        db.execute("DELETE FROM proactivity_jobs")
    return payload


def _reflection_source(db: sqlite3.Connection, node: int, statement: str, state: str) -> None:
    db.execute(
        "INSERT INTO nodes(id,type,statement,statement_key,status,first_seen,last_seen) "
        "VALUES (?,'pattern',?,?,?,datetime('now'),datetime('now'))",
        (node, statement, statement.casefold(), "confirmed" if state == "confirmed" else "proposed"),
    )


def test_discuss_proactivity_job_starts_localized_conversation_including_open_check_ins(
    client: HttpTestClient, data_dir: Path, push: _PushService
) -> None:
    """POST /api/proactivity/jobs/{id}/discuss starts a grounded session and marks opened."""
    service = ProactivityService(data_dir, push_sender=push)
    _configure(service, topic=None)
    personal_payload = _personal_payload(service)
    delivered_ts = "2026-12-27T11:30:05.000000+00:00"
    push_result = json.dumps({"push_subscriptions": 1, "devices": ["d1"], "in_app": 1})

    with sqlite3.connect(service.db_path) as db:
        db.execute(
            "INSERT INTO proactivity_jobs (id, channel, due_at, idempotency_key, topic, "
            "payload_json, state, attempt_count, result_json, created_at, updated_at, delivered_at, opened_at) "
            "VALUES ('job-grounded', 'check_in', ?, 'k-grounded', NULL, ?, 'delivered', 1, ?, ?, ?, ?, NULL)",
            (
                delivered_ts,
                personal_payload,
                push_result,
                delivered_ts,
                delivered_ts,
                delivered_ts,
            ),
        )
        db.execute(
            "INSERT INTO proactivity_jobs (id, channel, due_at, idempotency_key, topic, "
            "payload_json, state, attempt_count, result_json, created_at, updated_at, delivered_at, opened_at) "
            "VALUES ('job-empty', 'check_in', ?, 'k-empty', NULL, '{}', 'delivered', 1, ?, ?, ?, ?, NULL)",
            (delivered_ts, push_result, delivered_ts, delivered_ts, delivered_ts),
        )

        db.execute(
            "INSERT INTO in_app_messages (id, job_id, channel, message, created_at) "
            "SELECT id, id, channel, '', created_at FROM proactivity_jobs"
        )

    assert client.post("/api/proactivity/jobs/missing/discuss").status_code == 404
    empty = client.post("/api/proactivity/jobs/job-empty/discuss", json={"language": "pt"})
    assert empty.status_code == 200
    assert "como você está" in empty.text.lower()

    # Grounded check-in opens a session in the requested persona/language and marks opened.
    resp = client.post(
        "/api/proactivity/jobs/job-grounded/discuss",
        json={"persona": "nico", "language": "pt"},
    )
    assert resp.status_code == 200
    body = cast(dict[str, object], resp.json())
    session_id = str(body["session_id"])
    opening = cast(dict[str, object], body["opening_turn"])
    assert opening["language"] == "pt"
    assert "Saudade de voltar ao esporte" in str(opening["text"])

    session_resp = client.get(f"/api/sessions/{session_id}")
    assert session_resp.status_code == 200
    session_body = cast(dict[str, object], session_resp.json())
    session_meta = cast(dict[str, object], session_body["session"])
    assert session_meta["persona"] == "nico"
    updated = service.get_job("job-grounded")
    assert updated is not None
    assert updated["reach"] == "opened"


def test_proactivity_jobs_includes_offered_reflections_and_links_insight_id(
    client: HttpTestClient, data_dir: Path, push: _PushService
) -> None:
    """GET /api/proactivity/jobs returns offered non-muted reflections and links job insight_id."""
    from therapy.knowledge.insight import InsightService
    from therapy.knowledge.user_model import UserModel

    model = UserModel(data_dir)
    insights = InsightService(model)
    service = ProactivityService(data_dir, model=model, push_sender=push)
    _configure(service, topic=None)

    def _insert_insight(
        insight_id: str,
        node_id: int,
        statement: str,
        state: str,
        delivered_at: str | None,
    ) -> None:
        now_ts = "2026-12-26T03:56:50.000000+00:00"
        payload = json.dumps(
            {
                "version": 1,
                "claim_kind": "node",
                "claim_id": node_id,
                "claim_ids": [node_id],
                "evidence_ids": [],
                "language": "es",
                "persona": "luna",
                "priority_kind": "struggle",
                "segments": [{"kind": "text", "text": f"Reflexión sobre {statement}"}],
                "opening_question": f"¿Cómo ves hoy lo de {statement}?",
                "quotes": [],
                "related_edge_type": None,
                "related_claim_id": None,
                "rationale": statement,
            },
            ensure_ascii=False,
        )
        with sqlite3.connect(service.db_path) as db:
            _reflection_source(db, node_id, statement, state)
            db.execute(
                "INSERT INTO pending_insights ("
                "id, claim_kind, claim_id, proposal_event_id, statement_snapshot, "
                "evidence_snapshot_json, proposed_at, state, delivery_token, "
                "delivery_session_id, delivery_turn_id, delivered_at, snoozed_until, "
                "snooze_count, resolved_at, note_payload_json, created_at, updated_at"
                ") VALUES (?, 'node', ?, ?, ?, '{}', ?, ?, NULL, NULL, NULL, ?, NULL, 0, ?, ?, ?, ?)",
                (
                    insight_id,
                    node_id,
                    node_id,
                    statement,
                    now_ts,
                    state,
                    delivered_at,
                    now_ts if state in {"confirmed", "rejected", "dismissed"} else None,
                    payload,
                    now_ts,
                    now_ts,
                ),
            )

    _insert_insight("ins-confirmed", 101, "descansar con la guitarra", "confirmed", "2026-12-26T03:56:50+00:00")
    _insert_insight("ins-shown", 102, "volver al deporte", "shown", "2026-12-27T11:30:05+00:00")
    _insert_insight("ins-snoozed", 103, "dormir mejor", "snoozed", "2026-12-27T15:00:00+00:00")
    _insert_insight("ins-queued", 104, "no ofrecida aún", "queued", None)
    _insert_insight("ins-dismissed", 105, "tema silenciado", "dismissed", "2026-12-25T10:00:00+00:00")
    _insert_insight("ins-rejected", 106, "tema rechazado", "rejected", "2026-12-25T09:00:00+00:00")

    delivered_ts = "2026-12-27T11:30:05.000000+00:00"
    push_result = json.dumps({"push_subscriptions": 1, "devices": ["d1"], "in_app": 1})
    with sqlite3.connect(service.db_path) as db:
        db.execute(
            "INSERT INTO proactivity_jobs (id, channel, due_at, idempotency_key, topic, "
            "payload_json, state, attempt_count, result_json, created_at, updated_at, delivered_at, opened_at) "
            "VALUES ('job-linked', 'check_in', ?, 'k-linked', NULL, '{}', 'delivered', 1, ?, ?, ?, ?, NULL)",
            (delivered_ts, push_result, delivered_ts, delivered_ts, delivered_ts),
        )
        db.execute(
            "INSERT INTO in_app_messages (id, job_id, channel, message, state, created_at, seen_at, insight_id) "
            "VALUES ('msg-linked', 'job-linked', 'check_in', 'Reflexión sobre volver al deporte', "
            "'seen', ?, ?, 'ins-shown')",
            (delivered_ts, delivered_ts),
        )

    resp = client.get("/api/proactivity/jobs")
    assert resp.status_code == 200
    body = cast(dict[str, object], resp.json())
    assert "reflections" in body, body
    reflections = cast(list[dict[str, object]], body["reflections"])
    by_id = {str(r["id"]): r for r in reflections}
    assert set(by_id) == {"ins-confirmed", "ins-shown", "ins-snoozed"}, by_id
    assert by_id["ins-confirmed"]["state"] == "confirmed"
    assert "descansar con la guitarra" in str(by_id["ins-confirmed"]["rendered_text"])

    jobs = cast(list[dict[str, object]], body["jobs"])
    linked = next(j for j in jobs if j["id"] == "job-linked")
    assert linked["insight_id"] == "ins-shown"

    # Tapping a confirmed reflection opens a discussion and keeps state == confirmed.
    discuss = client.post("/api/insights/ins-confirmed/discuss")
    assert discuss.status_code == 200
    discuss_body = cast(dict[str, object], discuss.json())
    assert "descansar con la guitarra" in str(
        cast(dict[str, object], discuss_body["opening_turn"])["text"]
    )
    after = insights.get("ins-confirmed")
    assert after is not None
    assert after["state"] == "confirmed"


def test_proactivity_jobs_enriches_in_conversation_reflection_with_delivery_turn_and_persona(
    client: HttpTestClient, data_dir: Path, push: _PushService
) -> None:
    """In-conversation reflections expose delivery_session_id, delivery_turn_id, persona, and spoken turn text."""
    from therapy.knowledge.user_model import UserModel
    from therapy.memory.store import MemoryStore

    store = MemoryStore(data_dir)
    UserModel(data_dir)
    service = ProactivityService(data_dir, push_sender=push)
    _configure(service, topic=None)

    sid = store.create_session(persona="nico")
    spoken_text = (
        "Un día entero, entonces. Estos días ha salido varias veces: descansar, "
        "dormir y tocar la guitarra sin plan."
    )
    turn_id = store.add_turn(sid, "assistant", "voice", "es", spoken_text)
    now_ts = "2026-12-26T03:56:50.000000+00:00"
    legacy_payload = json.dumps(
        {
            "version": 1,
            "claim_kind": "node",
            "claim_id": 4,
            "claim_ids": [4],
            "evidence_ids": [],
            "language": "es",
            "persona": "luna",
            "priority_kind": "struggle",
            "segments": [
                {
                    "kind": "text",
                    "text": 'Hace 4 días dijiste "me time". Eso me recordó dos momentos anteriores.',
                }
            ],
            "opening_question": 'Dijiste "me time", y antes "descansar". Cuando miras esas dos cosas juntas, ¿qué notas?',
            "quotes": [],
        },
        ensure_ascii=False,
    )
    with sqlite3.connect(service.db_path) as db:
        _reflection_source(db, 4, "unstructured rest and guitar", "confirmed")
        _reflection_source(db, 5, "morning walks", "confirmed")
        db.execute(
            "INSERT INTO pending_insights ("
            "id, claim_kind, claim_id, proposal_event_id, statement_snapshot, "
            "evidence_snapshot_json, proposed_at, state, delivery_token, "
            "delivery_session_id, delivery_turn_id, delivered_at, snoozed_until, "
            "snooze_count, resolved_at, note_payload_json, created_at, updated_at"
            ") VALUES (?, 'node', 4, 4, 'unstructured rest and guitar', '{}', ?, 'confirmed', "
            "NULL, ?, ?, ?, NULL, 0, ?, ?, ?, ?)",
            ("ins-in-chat", now_ts, sid, turn_id, now_ts, now_ts, legacy_payload, now_ts, now_ts),
        )
        db.execute(
            "INSERT INTO pending_insights ("
            "id, claim_kind, claim_id, proposal_event_id, statement_snapshot, "
            "evidence_snapshot_json, proposed_at, state, delivery_token, "
            "delivery_session_id, delivery_turn_id, delivered_at, snoozed_until, "
            "snooze_count, resolved_at, note_payload_json, created_at, updated_at"
            ") VALUES (?, 'node', 5, 5, 'morning walks', '{}', ?, 'confirmed', "
            "NULL, 'deleted-session-id', 999, ?, NULL, 0, ?, ?, ?, ?)",
            ("ins-orphan-sess", now_ts, now_ts, now_ts, legacy_payload, now_ts, now_ts),
        )

    resp = client.get("/api/proactivity/jobs")
    assert resp.status_code == 200
    reflections = cast(list[dict[str, object]], cast(dict[str, object], resp.json())["reflections"])
    by_id = {str(r["id"]): r for r in reflections}

    in_chat = by_id["ins-in-chat"]
    assert in_chat["delivery_session_id"] == sid
    assert in_chat["delivery_turn_id"] == turn_id
    assert in_chat["delivery_persona"] == "nico"
    assert in_chat["delivery_text"] == spoken_text

    # Deleted session falls back cleanly so the client starts a new voice conversation instead of 404ing.
    orphan = by_id["ins-orphan-sess"]
    assert orphan["delivery_session_id"] is None
    assert orphan["delivery_turn_id"] is None


def test_discuss_endpoints_start_voice_conversation_with_natural_opening_and_audio(
    client: HttpTestClient, data_dir: Path, push: _PushService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both /discuss endpoints store modality='voice', synthesize WAV audio, and never emit mechanical glued quotes."""
    from therapy.knowledge.reflection_writer import build_deterministic_reflection
    from therapy.knowledge.user_model import UserModel
    from therapy.server import app as app_mod

    UserModel(data_dir)
    service = ProactivityService(data_dir, push_sender=push)
    _configure(service, topic=None)
    personal_payload = _personal_payload(service)
    delivered_ts = "2026-12-27T11:30:05.000000+00:00"
    push_result = json.dumps({"push_subscriptions": 1, "devices": ["d1"], "in_app": 1})

    # Verify build_deterministic_reflection never emits the old glued-quotes mechanical question.
    sample_evidence = [
        {"id": "e1", "quote_text": "I miss playing guitar on weekends.", "language": "en", "observed_at": "2026-12-25T10:00:00+00:00"},
        {"id": "e2", "quote_text": "I just want a quiet day alone.", "language": "en", "observed_at": "2026-12-24T10:00:00+00:00"},
    ]
    for lang in ("en", "es", "pt"):
        built = build_deterministic_reflection(
            claim_kind="node",
            claim_id=10,
            node_type="preference",
            evidence=sample_evidence,
            language=lang,
            persona="luna",
            rationale="wanting a quiet weekend to rest and play guitar",
        )
        assert built is not None
        oq = built["opening_question"]
        assert "Cuando miras esas dos cosas juntas" not in oq
        assert "When you look at those two together" not in oq
        assert "Quando você olha para essas duas coisas juntas" not in oq
        assert '", y antes "' not in oq
        assert '", and earlier "' not in oq
        assert '", e antes "' not in oq

    legacy_mechanical_payload = json.dumps(
        {
            "version": 1,
            "claim_kind": "node",
            "claim_id": 4,
            "claim_ids": [4],
            "evidence_ids": [],
            "language": "es",
            "persona": "luna",
            "priority_kind": "struggle",
            "segments": [{"kind": "text", "text": "Descansar y tocar la guitarra."}],
            "opening_question": 'Dijiste "I miss guitar", y antes "descansar". Cuando miras esas dos cosas juntas, ¿qué notas?',
            "quotes": [{"evidence_id": "e1", "text": "I miss guitar", "language": "en", "observed_at": delivered_ts}],
            "rationale": "necesitar un fin de semana tranquilo para descansar y tocar la guitarra",
        },
        ensure_ascii=False,
    )
    with sqlite3.connect(service.db_path) as db:
        _reflection_source(db, 4, "unstructured rest and guitar", "shown")
        db.execute(
            "INSERT INTO proactivity_jobs (id, channel, due_at, idempotency_key, topic, "
            "payload_json, state, attempt_count, result_json, created_at, updated_at, delivered_at, opened_at) "
            "VALUES ('job-voice-1', 'check_in', ?, 'k-voice-1', NULL, ?, 'delivered', 1, ?, ?, ?, ?, NULL)",
            (
                delivered_ts,
                personal_payload,
                push_result,
                delivered_ts,
                delivered_ts,
                delivered_ts,
            ),
        )
        db.execute(
            "INSERT INTO pending_insights ("
            "id, claim_kind, claim_id, proposal_event_id, statement_snapshot, "
            "evidence_snapshot_json, proposed_at, state, delivery_token, "
            "delivery_session_id, delivery_turn_id, delivered_at, snoozed_until, "
            "snooze_count, resolved_at, note_payload_json, created_at, updated_at"
            ") VALUES ('ins-voice-1', 'node', 4, 4, 'unstructured rest and guitar', '{}', ?, 'shown', "
            "NULL, NULL, NULL, ?, NULL, 0, NULL, ?, ?, ?)",
            (delivered_ts, delivered_ts, legacy_mechanical_payload, delivered_ts, delivered_ts),
        )

        db.execute(
            "INSERT INTO in_app_messages (id, job_id, channel, message, created_at) "
            "VALUES ('m-voice-1', 'job-voice-1', 'check_in', '', ?)", (delivered_ts,)
        )

    # Stub TTS synthesis helper with 0.25s of 24 kHz PCM so we prove real WAV archiving without network.
    fake_pcm = b"\x10\x00\x20\x00" * 3000

    async def _fake_synth(
        text: str, *, persona: str, language: str, account_id: str, data_dir: Path,
        before_dispatch: Callable[[], None],
    ) -> tuple[bytes, int]:
        before_dispatch()
        assert text.strip()
        return fake_pcm, 24000

    monkeypatch.setattr(app_mod, "_synthesize_opening_pcm", _fake_synth)

    # 1. Check-in discuss starts a voice turn with archived WAV audio.
    r_job = client.post("/api/proactivity/jobs/job-voice-1/discuss", json={"persona": "nico", "language": "pt"})
    assert r_job.status_code == 200
    jbody = cast(dict[str, object], r_job.json())
    jturn = cast(dict[str, object], jbody["opening_turn"])
    assert jturn["modality"] == "voice"
    assert jturn["has_audio"] is True
    jaudio = client.get(f"/api/sessions/{jbody['session_id']}/turns/{jturn['id']}/audio")
    assert jaudio.status_code == 200
    assert jaudio.content[:4] == b"RIFF"

    # 2. Standalone reflection discuss starts a voice turn, archives WAV audio, and strips legacy mechanical opener.
    r_ins = client.post("/api/insights/ins-voice-1/discuss", json={"persona": "luna", "language": "es"})
    assert r_ins.status_code == 200
    ibody = cast(dict[str, object], r_ins.json())
    iturn = cast(dict[str, object], ibody["opening_turn"])
    assert iturn["modality"] == "voice"
    assert iturn["has_audio"] is True
    assert "Cuando miras esas dos cosas juntas" not in str(iturn["text"])
    assert '", y antes "' not in str(iturn["text"])
    iaudio = client.get(f"/api/sessions/{ibody['session_id']}/turns/{iturn['id']}/audio")
    assert iaudio.status_code == 200
    assert iaudio.content[:4] == b"RIFF"


def test_check_in_upgrade_preserves_legacy_rows_and_seen_constraint(
    service: ProactivityService,
) -> None:
    from therapy.knowledge.schema import migrate_database

    _old_check_in(service, DUE, TOPIC)
    additions = {"disposition", "snoozed_until", "discussed_session_id"}
    with sqlite3.connect(service.db_path) as db:
        for column in additions & {r[1] for r in db.execute("PRAGMA table_info(in_app_messages)")}:
            db.execute(f"ALTER TABLE in_app_messages DROP COLUMN {column}")
    for _ in range(2):
        migrate_database(service.db_path)
    with sqlite3.connect(service.db_path) as db:
        columns = {r[1] for r in db.execute("PRAGMA table_info(in_app_messages)")}
        assert additions <= columns
        assert db.execute(
            "SELECT state, disposition, snoozed_until, discussed_session_id FROM in_app_messages"
        ).fetchall() == [("queued", None, None, None)]
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE in_app_messages SET state = 'snoozed'")


def test_seen_check_in_remains_actionable_until_snoozed_dismissed_or_expired(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.dialogue import outreach

    now = DUE
    monkeypatch.setattr(outreach, "_utc_now", lambda: now)
    service = ProactivityService(data_dir)
    _old_check_in(service, DUE, TOPIC)
    path = "/api/proactivity/in-app/message-2026-07-15"
    exact = "/api/proactivity/jobs/job-2026-07-15/message"
    assert client.get("/api/proactivity/in-app?consume=true").status_code == 200
    assert client.post(path + "/seen").status_code == 200
    assert [m["state"] for m in service.in_app_messages()] == ["seen"]
    assert client.post(path + "/snooze").status_code == 200
    assert client.post(path + "/seen").status_code == 200
    assert not service.in_app_messages(consume=True)
    now += timedelta(hours=23, minutes=59)
    assert not service.in_app_messages()
    response = client.get(exact)
    assert response.status_code == 200
    assert cast(dict[str, object], response.json())["disposition"] == "snoozed"
    now += timedelta(minutes=1)
    assert [m["job_id"] for m in service.in_app_messages()] == ["job-2026-07-15"]
    now += timedelta(hours=49)
    assert not service.in_app_messages()
    assert client.get(exact).status_code == 200
    _old_check_in(service, now, TOPIC)
    assert len(service.in_app_messages()) == 1
    latest = "/api/proactivity/in-app/message-2026-07-18"
    assert client.post(latest + "/dismiss").status_code == 200
    assert client.post(latest + "/seen").status_code == 200
    assert not service.in_app_messages()
    assert client.get("/api/proactivity/jobs/job-2026-07-18/message").status_code == 404
    assert client.post("/api/proactivity/jobs/job-2026-07-18/discuss").status_code == 404


def test_snooze_stops_push_retry_before_seen(
    client: HttpTestClient, data_dir: Path, push: _PushService,
) -> None:
    service = ProactivityService(data_dir, push_sender=push)
    _configure(service)
    _allow(service)
    push.status = 500
    service.tick(now=DUE)
    msg = service.in_app_messages()[0]
    assert client.post(f"/api/proactivity/in-app/{msg['id']}/snooze").status_code == 200
    push.status = 201
    service.tick(now=DUE + timedelta(minutes=5))
    assert push.attempts == 1
    assert not push.accepted


def test_open_check_in_commits_once_before_audio_and_survives_repeated_taps(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as app_mod

    service = ProactivityService(data_dir)
    _configure(service, topic=None)
    service.tick(now=DUE)
    job = service.jobs()[0]
    assert job["reach"] == "app_only"
    path = f"/api/proactivity/jobs/{job['id']}/discuss"
    calls: list[str] = []

    async def synth(text: str, **kwargs: object) -> tuple[bytes, int]:
        with sqlite3.connect(service.db_path) as db:
            assert db.execute(
                "SELECT m.disposition, t.text FROM in_app_messages m "
                "JOIN sessions s ON s.id = m.discussed_session_id "
                "JOIN turns t ON t.session_id = s.id"
            ).fetchall() == [("acted", text)]
        calls.append(text)
        assert len(calls) == 1
        return bytes(4800), 24000

    monkeypatch.setattr(app_mod, "_synthesize_opening_pcm", synth)
    first = client.post(path, json={"language": "es"})
    assert first.status_code == 200, first.text
    second = client.post(path, json={"language": "pt"})
    assert second.status_code == 200
    assert second.json() == first.json()
    assert cast(dict[str, dict[str, object]], first.json())["opening_turn"]["has_audio"] is True
    assert len(calls) == 1
    assert "cómo estás" in calls[0].lower()
    assert service.in_app_messages() == []
    with sqlite3.connect(service.db_path) as db:
        assert db.execute("SELECT count(*) FROM sessions").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM turns").fetchone() == (1,)
        db.execute("DELETE FROM in_app_messages")
    assert client.post(path).status_code == 404
    assert client.get(f"/api/proactivity/jobs/{job['id']}/message").status_code == 404


@pytest.mark.parametrize(("title", "count", "age"), [
    ("Hola, Nico. ¿Cómo estás? Bien", 3, 0),
    ("Hello Luna", 3, 0),
    ("How this app works", 4, 0),
    ("Você consegue me ouvir", 3, 0),
    ("Hola, soy Nico", 3, 0),
    ("Teste de microfone", 4, 0),
    ("Testing the app", 3, 0),
    ("I started running", 3, 0),
    ("Running with friends", 2, 0),
    ("Running with friends", 3, 8),
])
def test_no_junk_grounding(service: ProactivityService, title: str, count: int, age: int) -> None:
    from therapy.memory.store import MemoryStore

    store = MemoryStore(service.data_dir)
    sid = store.create_session()
    for text in ("I started running outdoors", "I enjoy the quiet", "Friends joined", "Great")[:count]:
        store.add_turn(sid, "user", "voice", "en", text)
    store.set_auto_title(sid, title)
    store.end_session(sid, summary="Discussed running.")
    _configure(service, topic=None)
    service.tick(now=datetime.now(UTC).replace(hour=18, minute=1) + timedelta(days=age))
    assert service.jobs()[-1]["message"] is None


def test_recent_memory_beats_substantive_session_and_expires(service: ProactivityService) -> None:
    from therapy.memory.store import MemoryStore

    store = MemoryStore(service.data_dir)
    sid = store.create_session()
    for text in ("I started running outdoors", "I enjoy the quiet", "Friends joined"):
        store.add_turn(sid, "user", "voice", "en", text)
    store.set_auto_title(sid, "Running with friends")
    store.end_session(sid, summary="Discussed running.")
    service.model.upsert_node("goal", "Return to painting", session_id=sid, evidence_key="paint")
    _configure(service, topic=None)
    now = datetime.now(UTC).replace(hour=18, minute=1)
    service.tick(now=now)
    assert service.jobs()[-1]["message"] == "Return to painting"
    service.tick(now=now + timedelta(days=16))
    assert service.jobs()[-1]["message"] is None


@pytest.mark.parametrize("legacy", [False, True])
def test_check_in_snapshot_round_trip(tmp_path: Path, legacy: bool) -> None:
    from therapy.data import DataSovereignty

    source = DataSovereignty(tmp_path / "source")
    service = ProactivityService(tmp_path / "source")
    _old_check_in(service, DUE, TOPIC)
    snapshot = source.export_snapshot()
    tables = cast(dict[str, list[dict[str, object]]], snapshot["tables"])
    row = tables["in_app_messages"][0]
    extra = {"disposition": "snoozed", "snoozed_until": DUE.isoformat(), "discussed_session_id": None}
    assert extra.keys() <= row.keys()
    if legacy:
        for key in extra:
            del row[key]
    else:
        row.update(extra)
    target = DataSovereignty(tmp_path / "target")
    target.restore_snapshot(snapshot)
    restored = cast(dict[str, list[dict[str, object]]], target.export_snapshot()["tables"])
    assert restored["in_app_messages"] == [{**dict.fromkeys(extra), **row}]


def test_grounded_check_in_mute_prevents_repeat(service: ProactivityService) -> None:
    _configure(service, topic=None)
    service.model.upsert_node(
        "goal", "The user wants to return to painting.", session_id="s", evidence_key="paint"
    )
    service.tick(now=DUE)
    assert service.jobs()[-1]["message"] == "Return to painting"
    service.suppress_topic("Return to painting")
    service.tick(now=DUE + timedelta(days=1))
    assert service.jobs()[-1]["message"] is None


@pytest.mark.parametrize("channel", ["push", "digest"])
def test_no_anchor_no_unsolicited_contact(
    service: ProactivityService, push: _PushService, channel: Channel,
) -> None:
    _configure(service, channel, topic=None)
    _allow(service)
    job_id = service.enqueue(channel, DUE, idempotency_key="empty")
    job = service.deliver(job_id, now=DUE)
    assert job["state"] == "suppressed"
    assert (job["result"] or {})["reason"] == "nothing_due"
    assert push.attempts == 0
    assert not service.digests()


def test_check_in_already_waiting_during_push_retry_can_be_discussed(
    client: HttpTestClient, data_dir: Path, push: _PushService,
) -> None:
    service = ProactivityService(data_dir, push_sender=push)
    _configure(service)
    _allow(service)
    push.status = 500
    service.tick(now=DUE)
    job = service.jobs()[0]
    assert job["state"] == "retry"
    assert service.in_app_messages()[0]["job_id"] == job["id"]
    response = client.post(f"/api/proactivity/jobs/{job['id']}/discuss")
    assert response.status_code == 200
    service.tick(now=DUE + timedelta(minutes=5))
    assert push.attempts == 1


def test_muted_grounding_cannot_replace_a_snoozed_message_on_push_retry(
    service: ProactivityService, push: _PushService,
) -> None:
    _configure(service, topic=None)
    _allow(service)
    service.model.upsert_node(
        "goal", "The user wants to return to painting.", session_id="s", evidence_key="paint",
    )
    push.status = 500
    service.tick(now=DUE)
    [msg] = service.in_app_messages()
    assert msg["context"] == "Return to painting"
    assert service.defer_check_in(str(msg["id"]), dismiss=False)
    service.suppress_topic("Return to painting", now=DUE)
    push.status = 201
    service.tick(now=DUE + timedelta(minutes=5))
    assert push.attempts == 1
    assert service.in_app_messages() == []
    with sqlite3.connect(service.db_path) as db:
        assert db.execute("SELECT id, disposition FROM in_app_messages").fetchall() == [(msg["id"], "snoozed")]


def test_withdrawal_while_authoring_does_not_commit_a_stale_opening(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as app_mod

    service = ProactivityService(data_dir)
    _configure(service, topic="Painting")
    service.tick(now=DUE)
    [job] = service.jobs()

    async def withdraw(theme: str, **kwargs: object) -> str:
        service.suppress_topic(theme)
        return "How is painting going?"

    monkeypatch.setattr(app_mod, "_author_spoken_opening", withdraw)
    assert client.post(f"/api/proactivity/jobs/{job['id']}/discuss").status_code == 404
    with sqlite3.connect(service.db_path) as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone() == (0,)


def test_interrupted_opening_audio_retries_the_saved_voice_once(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as app_mod

    service = ProactivityService(data_dir)
    _configure(service, topic=None)
    service.tick(now=DUE)
    path = f"/api/proactivity/jobs/{service.jobs()[0]['id']}/discuss"
    calls: list[tuple[str, str, str]] = []

    async def synth(text: str, *, persona: str, language: str, **kwargs: object) -> tuple[bytes, int] | None:
        calls.append((text, persona, language))
        return None if len(calls) == 1 else (bytes(4800), 24000)

    monkeypatch.setattr(app_mod, "_synthesize_opening_pcm", synth)
    first = cast(dict[str, object], client.post(path, json={"persona": "nico", "language": "es"}).json())
    opening = cast(dict[str, object], first["opening_turn"])
    assert opening["has_audio"] is False
    retry = cast(dict[str, object], client.post(path, json={"persona": "luna", "language": "pt"}).json())
    turn = cast(dict[str, object], retry["opening_turn"])
    assert retry["session_id"] == first["session_id"]
    assert turn["id"] == opening["id"]
    assert turn["has_audio"] is True
    assert client.get(f"/api/sessions/{retry['session_id']}/turns/{turn['id']}/audio").content[:4] == b"RIFF"
    assert client.post(path).json() == retry
    assert calls == [(opening["text"], "nico", "es")] * 2


@pytest.mark.parametrize("edit", [False, True])
def test_overlapping_discussions_share_one_opening_even_on_topic_edit_during_retry(
    client: HttpTestClient, data_dir: Path, push: _PushService, monkeypatch: pytest.MonkeyPatch, edit: bool,
) -> None:
    from therapy.server import app as app_mod

    service = ProactivityService(data_dir, push_sender=push)
    _configure(service, topic=None)
    _allow(service)
    push.status = 500
    service.tick(now=DUE)
    [msg] = service.in_app_messages()
    job_id = str(msg["job_id"])
    overlap: list[dict[str, object]] = []
    calls = 0

    async def synth(text: str, **kwargs: object) -> tuple[bytes, int]:
        nonlocal calls
        calls += 1
        if calls == 1:
            if edit:
                _configure(service, topic="Evening walks")
                push.status = 201
                service.tick(now=DUE + timedelta(minutes=5))
            overlap.append(await app_mod.discuss_proactivity_job(job_id))
        return bytes(4800), 24000

    monkeypatch.setattr(app_mod, "_synthesize_opening_pcm", synth)
    first = cast(dict[str, object], client.post(f"/api/proactivity/jobs/{job_id}/discuss").json())
    assert overlap[0]["session_id"] == first["session_id"]
    assert cast(dict[str, object], overlap[0]["opening_turn"])["id"] == cast(dict[str, object], first["opening_turn"])["id"]
    assert push.attempts == 1
    with sqlite3.connect(service.db_path) as db:
        assert db.execute("SELECT id, disposition, discussed_session_id FROM in_app_messages").fetchall() == [
            (msg["id"], "acted", first["session_id"])
        ]
        assert db.execute("SELECT count(*) FROM sessions").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM turns").fetchone() == (1,)


@pytest.mark.parametrize("dismiss", [False, True])
def test_topic_edit_during_retry_respects_card_action(
    service: ProactivityService, push: _PushService, dismiss: bool,
) -> None:
    _allow(service)
    push.status = 500
    service.tick(now=DUE)
    [msg] = service.in_app_messages()
    assert service.defer_check_in(str(msg["id"]), dismiss=dismiss)
    _configure(service, topic="Evening walks")
    push.status = 201
    service.tick(now=DUE + timedelta(minutes=5))
    assert push.attempts == 1
    with sqlite3.connect(service.db_path) as db:
        assert db.execute(
            "SELECT m.id, m.disposition, j.topic FROM in_app_messages m JOIN proactivity_jobs j ON m.job_id=j.id"
        ).fetchall() == [(msg["id"], "dismissed" if dismiss else "snoozed", TOPIC)]


@pytest.mark.parametrize("action", ["snooze", "dismiss"])
def test_withdrawn_card_action_is_rejected(client: HttpTestClient, data_dir: Path, action: str) -> None:
    service = ProactivityService(data_dir)
    _configure(service, topic="Painting")
    service.tick(now=DUE)
    [msg] = service.in_app_messages()
    service.model.add_boundary("never_store", "Painting")
    assert client.get(f"/api/proactivity/jobs/{msg['job_id']}/message").status_code == 404
    assert client.post(f"/api/proactivity/in-app/{msg['id']}/{action}").status_code == 404
    with sqlite3.connect(service.db_path) as db:
        assert db.execute("SELECT disposition, snoozed_until FROM in_app_messages").fetchall() == [(None, None)]


@pytest.mark.parametrize("change", ["withdraw", "replace"])
def test_discuss_rechecks_at_claim(client: HttpTestClient, data_dir: Path, change: str) -> None:
    from unittest.mock import patch

    from therapy.memory.store import MemoryStore

    service = ProactivityService(data_dir)
    _configure(service, topic="Painting")
    service.tick(now=DUE)
    [msg] = service.in_app_messages()
    original = MemoryStore.open_check_in

    def interleave(
        store: MemoryStore, job_id: str, persona: str, language: str, text: str,
        *, allowed: Callable[[sqlite3.Connection], bool],
    ) -> object:
        if change == "withdraw":
            service.model.add_boundary("never_store", "Painting")
        else:
            with sqlite3.connect(service.db_path) as db:
                db.execute("UPDATE in_app_messages SET id = 'replacement'")
        return original(store, job_id, persona, language, text, allowed=allowed)

    with patch.object(MemoryStore, "open_check_in", autospec=True, side_effect=interleave):
        assert client.post(f"/api/proactivity/jobs/{msg['job_id']}/discuss").status_code == 404
    with sqlite3.connect(service.db_path) as db:
        assert db.execute("SELECT disposition FROM in_app_messages").fetchall() == [(None,)]
        assert db.execute("SELECT count(*) FROM sessions").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM turns").fetchone() == (0,)


def test_discuss_uses_the_replacement_card(
    client: HttpTestClient, data_dir: Path, push: _PushService, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as app_mod

    service = ProactivityService(data_dir, push_sender=push)
    _configure(service, topic="Painting")
    _allow(service)
    push.status = 500
    service.tick(now=DUE)
    [old] = service.in_app_messages()
    read = app_mod.check_in_message

    def replace_before_read(job_id: str) -> dict[str, object]:
        _configure(service, topic="Evening walks")
        push.status = 201
        service.tick(now=DUE + timedelta(minutes=5))
        current = read(job_id)
        assert current["id"] != old["id"]
        return current

    monkeypatch.setattr(app_mod, "check_in_message", replace_before_read)
    result = client.post(f"/api/proactivity/jobs/{old['job_id']}/discuss")
    assert result.status_code == 200
    with sqlite3.connect(service.db_path) as db:
        [(text,)] = db.execute(
            "SELECT t.text FROM in_app_messages m JOIN turns t ON t.session_id = m.discussed_session_id "
            "WHERE m.disposition = 'acted'"
        ).fetchall()
    assert "Evening walks" in text
    assert "Painting" not in text


@pytest.mark.parametrize("decision", ["dismiss", "snooze"])
def test_paused_pattern_cannot_supply_a_fallback(service: ProactivityService, decision: str) -> None:
    from therapy.knowledge.insight import InsightService

    _configure(service, topic=None)
    _seed_waiting_reflection(service)
    insights = InsightService(service.model)
    insights.sync_proposals()
    [item] = insights.list()
    assert getattr(insights, decision)(item["id"])
    service.tick(now=DUE)
    [job] = service.jobs()
    assert job["message"] is None
    assert service.in_app_messages()[0]["context"] is None


@pytest.mark.parametrize("decision", ["forget", "edit", "mute", "decline"])
def test_withdrawn_personal_card_is_unavailable(service: ProactivityService, decision: str) -> None:
    _configure(service, topic=None)
    statement = "Return to painting"
    node = service.model.upsert_node("goal", statement, session_id="s", evidence_key="paint")
    assert node
    service.tick(now=DUE)
    [job] = service.jobs()
    assert job["message"] == statement
    if decision == "forget":
        service.model.delete_node(node)
    elif decision == "edit":
        service.model.edit_node(node, statement="Read more")
    elif decision == "mute":
        service.model.edit_node(node, never_initiate=True)
    else:
        assert service.model.review_observation("node", node, "rejected", statement)
    assert not service.in_app_messages(job_id=job["id"])
    [hidden] = service.jobs()
    assert hidden.get("message_id") is None
    assert hidden["reach"] is None
    assert statement not in str(hidden)
    assert service.mark_opened(job["id"]) is None
    assert service.jobs()[0]["opened_at"] is None


def test_blocked_schedule_never_becomes_a_topic_free_send(service: ProactivityService) -> None:
    _configure(service, topic="Painting")
    service.model.add_boundary("never_store", "Painting")
    settings = service.channel_settings("check_in")
    assert not settings["enabled"]
    assert settings["topic"] is None
    service.tick(now=DUE)
    assert not service.jobs()


def test_dismissed_reflection_discussion_does_not_start(client: HttpTestClient, data_dir: Path) -> None:
    from therapy.knowledge.insight import InsightService

    service = ProactivityService(data_dir)
    _seed_waiting_reflection(service)
    insights = InsightService(service.model)
    insights.sync_proposals()
    [item] = insights.list()
    assert insights.dismiss(item["id"])
    assert client.post(f"/api/insights/{item['id']}/discuss").status_code == 404
    with sqlite3.connect(service.db_path) as db:
        assert not db.execute("SELECT 1 FROM sessions").fetchall()


def test_title_of_never_raise_source_cannot_be_used(service: ProactivityService) -> None:
    from therapy.memory.store import MemoryStore

    store = MemoryStore(service.data_dir)
    sid = store.create_session()
    for text in ("I am worried", "My weekend is busy", "I feel stretched"):
        store.add_turn(sid, "user", "voice", "en", text)
    store.set_auto_title(sid, "Weekend pressure")
    store.end_session(sid, summary="Work schedule.")
    node = service.model.upsert_node("pattern", "Working weekends is stressful", session_id=sid)
    assert node
    assert service.model.edit_node(node, never_initiate=True)
    _configure(service, topic=None)
    service.tick(now=DUE)
    assert service.jobs()[0]["message"] is None


@pytest.mark.parametrize("tagged", [True, False])
def test_unbound_personal_card_cannot_be_reassociated(service: ProactivityService, tagged: bool) -> None:
    _configure(service, topic=None)
    service.model.upsert_node("goal", "The user enjoys weekend work.", session_id="s")
    service.tick(now=DUE)
    [job] = service.jobs()
    with sqlite3.connect(service.db_path) as db:
        db.execute("UPDATE proactivity_jobs SET payload_json=?",
                   (json.dumps({"grounding": "Weekend work"} if tagged else {}),))
        db.execute("UPDATE in_app_messages SET message='Weekend work'")
    assert service.in_app_messages(job_id=job["id"]) == []
    assert "Weekend work" not in str(service.jobs())


def test_unmute_does_not_restore_an_old_personal_card(service: ProactivityService) -> None:
    _configure(service, topic=None)
    service.model.upsert_node("goal", "Return to painting", session_id="s")
    service.tick(now=DUE)
    [job] = service.jobs()
    service.suppress_topic("painting")
    assert service.unsuppress_topic("painting")
    assert not service.in_app_messages(job_id=job["id"])
    service.tick(now=DUE + timedelta(days=1))
    assert service.jobs()[-1]["message"] == "Return to painting"


def test_withdrawal_during_reflection_authoring_cancels_opening(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.knowledge.insight import InsightService
    from therapy.server import app as app_mod

    service = ProactivityService(data_dir)
    _seed_waiting_reflection(service)
    insights = InsightService(service.model)
    insights.sync_proposals()
    [item] = insights.list()

    async def withdraw(theme: str, **kwargs: object) -> str:
        assert insights.dismiss(item["id"])
        return "Shall we talk?"

    monkeypatch.setattr(app_mod, "_author_spoken_opening", withdraw)
    assert client.post(f"/api/insights/{item['id']}/discuss").status_code == 404
    with sqlite3.connect(service.db_path) as db:
        assert db.execute("SELECT count(*) FROM sessions").fetchone() == (0,)


def test_withdrawn_card_is_not_reactivated_by_archive(service: ProactivityService) -> None:
    from therapy.data import DataSovereignty

    _configure(service, topic=None)
    service.model.upsert_node("goal", "Return to painting", session_id="s")
    service.tick(now=DUE)
    data = DataSovereignty(service.data_dir, model=service.model, proactivity=service)
    archive = data.export_snapshot()
    service.suppress_topic("painting")
    data.restore_snapshot(archive)
    assert service.unsuppress_topic("painting")
    assert not service.in_app_messages()
    assert service.jobs()[0]["message"] is None


def test_unbound_wording_is_not_exported(service: ProactivityService) -> None:
    from therapy.data import DataSovereignty

    _configure(service, topic=None)
    service.tick(now=DUE)
    data = DataSovereignty(service.data_dir, model=service.model, proactivity=service)
    with sqlite3.connect(service.db_path) as db:
        db.execute("UPDATE proactivity_jobs SET payload_json=?", (json.dumps({"grounding": "Old phrase"}),))
        db.execute("UPDATE in_app_messages SET message='Old phrase'")
    assert "Old phrase" not in str(data.export_snapshot())
    with sqlite3.connect(service.db_path) as db:
        assert db.execute("SELECT message FROM in_app_messages").fetchone() == ("Old phrase",)


def test_cannot_reenable_blocked_topic(service: ProactivityService) -> None:
    _configure(service, topic="Painting")
    service.model.add_boundary("never_store", "painting")
    with pytest.raises(ValueError, match="Never Remember"):
        _configure(service, topic="Return to painting")
    assert not service.channel_settings("check_in")["enabled"]


def test_secondary_source_withdrawal_retires_the_card_and_discussion(service: ProactivityService) -> None:
    from therapy.knowledge.insight import InsightService

    model = service.model
    node = None
    for i in range(3):
        node = model.upsert_node("pattern", "Rest helps", session_id=f"s{i}",
                                 quotes=[{"text": f"Break {i}", "language": "en"}])
    assert node
    assert model.propose(node)
    goal = model.upsert_node("goal", "Improve my painting", session_id="art",
                             quotes=[{"text": "A creative habit", "language": "en"}])
    assert goal
    edge = model.upsert_edge(node, goal, "supports", statement="Rest supports creativity", session_id="art")
    assert edge
    insights = InsightService(model)
    insights.sync_proposals()
    insights.ensure_reflection_payloads()
    [item] = insights.list()
    payload = item.get("note_payload")
    assert payload
    assert payload.get("related_claim_id") == goal
    _configure(service, topic=None)
    service.tick(now=DUE)
    [job] = service.jobs()
    assert job["insight_id"] == item["id"]
    insights.record_discussion_started(item["id"], "abc")
    assert insights.discussion_context("abc")
    service.suppress_topic("painting")
    assert not service.in_app_messages(job_id=job["id"])
    assert not insights.discussion_context("abc")
    assert service.unsuppress_topic("painting")
    assert not service.in_app_messages(job_id=job["id"])


def test_paused_edge_cannot_reach_check_in_through_an_endpoint(service: ProactivityService) -> None:
    from therapy.knowledge.insight import InsightService

    model = service.model
    node = model.upsert_node("goal", "Return to painting", session_id="a")
    other = model.upsert_node("value", "Time alone", session_id="b")
    assert node
    assert other
    edge = None
    for i in range(3):
        edge = model.upsert_edge(node, other, "supports", statement="Painting helps me recharge", session_id=f"s{i}")
    assert edge
    assert model.propose_edge(edge)
    insights = InsightService(model)
    insights.sync_proposals()
    [item] = insights.list()
    assert insights.dismiss(item["id"])
    _configure(service, topic=None)
    service.tick(now=DUE)
    assert service.jobs()[0]["message"] is None
