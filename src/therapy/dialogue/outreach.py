"""Persistent, restart-safe delivery for the four opt-in proactivity channels."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import sqlite3
import time as time_module
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Literal, NotRequired, Protocol, TypedDict, cast
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from therapy.control_format import check_compatibility
from therapy.database import open_database_path, owner_key_directory, sqlite_timeout
from therapy.dialogue.proactive import CHANNELS, CHECK_IN, DIGEST, GREETING, PUSH
from therapy.knowledge import derived
from therapy.knowledge.research import ReadingSuggestion, ResearchKB
from therapy.knowledge.schema import migrate_database
from therapy.knowledge.user_model import UserModel, boundary_matches
from therapy.observability.logging import emit_event
from therapy.observability.telemetry import SpanLike
from therapy.server.data_marker import confined_data_path, confined_sqlite_path

type Channel = Literal["push", "greeting", "check_in", "digest"]
type JobState = Literal[
    "pending", "processing", "retry", "delivered", "suppressed", "failed"
]


class PushSender(Protocol):
    """Anything that can put one encrypted payload on one subscription.

    `urgency` is part of the contract rather than the adapter's private business
    because the caller is the only one who knows whether the owner is waiting:
    a digest can be batched behind a push service's power saving, an answer
    cannot. It carries a default so a caller with no opinion stays a two-argument
    call. `ttl` is how long the push service keeps it for a device it cannot reach.
    """

    def __call__(
        self,
        subscription: dict[str, object],
        payload: str,
        /,
        *,
        urgency: str = "normal",
        ttl: int = 3_600,
    ) -> None: ...


_DEFAULT_DATA_DIR = Path.home() / ".local" / "share" / "therapy"
_MAX_ATTEMPTS = 3
# AC-8 allows 30 s from completion to receipt; push services answer in ~1 s (max 3.6 s
# measured) but ~1.3% exceed 10 s and still deliver, so 10 s misreported real sends.
_WEBPUSH_TIMEOUT_SECONDS = 25
_WEBPUSH_TTL_SECONDS = 3_600
_GREETING_LEAD = "One observation is waiting for your take: "
_DIGEST_LINE_BREAK_RE = re.compile(r"[\r\n\v\f\x1c-\x1e\u0085\u2028\u2029]+")
_ADMISSION_CLOCK: ContextVar[Callable[[], datetime] | None] = ContextVar(
    "proactivity_admission_clock", default=None
)


def _single_digest_line(text: str) -> str:
    return _DIGEST_LINE_BREAK_RE.sub(" ", text).strip()
# The channel names the page shows in its three languages. As a topic they say nothing.
_FEATURE_NAMES = frozenset(
    "check-in check-ins checkin checkins seguimiento seguimientos acompanhamento "
    "acompanhamentos push greeting saludo saudação digest resumen resumo".split()
    + ["check in", "check ins"]
)

logger = logging.getLogger(__name__)


def _content_free(**fields: str) -> str:
    """Serialize one push that says where to go and nothing about what is there.

    A payload crosses a third party's push service, so whatever it carries is
    what leaks: these carry navigation and opaque ids only, never a line of what
    was written.
    """
    return json.dumps({"title": "TheraPy", **fields}, separators=(",", ":"))


def digest_payload(job_id: str) -> str:
    """A content-free push that names its job so a tap can report the open.

    Only navigation and the delivering job's opaque id reach the device, never
    any reflection text; the service worker echoes the id back on a tap so the
    check-ins ledger can mark that contact opened without ever guessing.
    """
    return _content_free(type="reflection_available", url="/#model", job_id=job_id)


def check_in_payload(job_id: str) -> str:
    """A content-free push for a scheduled check-in; its topic never leaves the server.

    It keeps the type older service workers know: they drop an unknown one without
    showing anything, and Safari revokes a subscription for that.
    """
    return _content_free(
        type="reflection_available",
        channel=CHECK_IN,
        url="/#check-ins",
        job_id=job_id,
    )


def push_test_payload() -> str:
    """A content-free test push to confirm notifications arrive on one device.

    Keeps type ``reflection_available`` so older service workers still display a
    notification instead of dropping an unknown type.
    """
    return _content_free(
        type="reflection_available",
        channel="push_test",
        url="/#check-ins",
    )


def answer_payload(session_id: str) -> str:
    """A content-free push that an answer is waiting, and which one holds it.

    The owner backgrounded the app with a question in flight; the answer landed
    without them. The conversation's own id travels so the tap can open the
    conversation the answer is in rather than the workspace, which is what makes
    the notification worth the interruption.
    """
    return _content_free(
        type="answer_available",
        url=f"/#session/{session_id}",
        session_id=session_id,
    )


class ChannelSettings(TypedDict):
    """Persisted owner controls for one channel."""

    channel: Channel
    enabled: bool
    timezone: str
    timezone_source: Literal["auto", "user"]
    timezone_declined: str | None
    quiet_start: str
    quiet_end: str
    schedule_time: str
    schedule_day: int
    frequency: Literal["daily", "weekly"]
    topic: str | None
    updated_at: str


class TimezoneState(TypedDict):
    """What the clock is set to, who set it, and what we would offer instead."""

    timezone: str
    source: Literal["auto", "user"]
    #: Populated only when the owner set the zone by hand and detection now
    #: disagrees. The client offers it once; the server never applies it.
    suggested: str | None


class OutreachJob(TypedDict):
    """Decoded persistent job ledger record."""

    id: str
    channel: Channel
    due_at: str
    idempotency_key: str
    topic: str | None
    payload: dict[str, object]
    state: JobState
    attempt_count: int
    next_attempt_at: str | None
    result: dict[str, object] | None
    created_at: str
    updated_at: str
    delivered_at: str | None
    opened_at: str | None
    #: When the in-app card for this contact was actually viewed on screen.
    seen_at: str | None
    message_id: NotRequired[str | None]
    disposition: NotRequired[str | None]
    #: The delivered message snippet (from in_app_messages / digest), if any.
    message: str | None
    #: Linked pending_insights ID when this job delivered a reflection, if any.
    insight_id: str | None
    #: The topic worth naming, or None when it only repeats the channel's name.
    about: str | None
    #: How it reached the person. "app_only" never left the server.
    reach: Literal["opened", "sent", "seen", "app_only"] | None


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return (
        parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    )


def _parse_clock(value: str) -> time:
    try:
        parsed = time.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("time must use HH:MM") from exc
    if parsed.second or parsed.microsecond:
        raise ValueError("time must use HH:MM")
    return parsed


def _timezone(value: str) -> ZoneInfo:
    try:
        return ZoneInfo(value)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown IANA timezone: {value!r}") from exc


def _paused(db: sqlite3.Connection, kind: str, key: int, now: datetime) -> bool:
    row = db.execute(
        "SELECT state,snoozed_until FROM pending_insights WHERE claim_kind=? AND claim_id=? "
        "ORDER BY proposal_event_id DESC LIMIT 1", (kind, key),
    ).fetchone()
    return bool(row and (row[0] in ("dismissed", "rejected") or
                         (row[0] == "snoozed" and (not row[1] or row[1] > _iso(now)))))


def _matches(topic: str, boundaries: Sequence[str]) -> bool:
    folded = topic.casefold()
    return any(
        boundary.casefold() in folded or boundary_matches(boundary, topic)
        for boundary in boundaries
    )


_LEGACY_CHECK_IN_BOILERPLATE = "A gentle check-in is here whenever it would be useful."
_LEGACY_CHECK_IN_ABOUT_RE = re.compile(
    r"^A gentle check-in about .+ is here whenever useful\.$"
)
_THIRD_PERSON_LEAD_RE = re.compile(
    r"^(?:the\s+user|user)(?:'s)?\s+"
    r"(?:wants\s+to\s+|needs\s+to\s+|misses\s+and\s+wants\s+|misses\s+|enjoys\s+|"
    r"craves\s+|is\s+suffering\s+from\s+|is\s+|feels\s+|finds\s+|worries\s+about\s+|"
    r"struggles\s+with\s+)?",
    re.IGNORECASE,
)


def _about(topic: str | None) -> str | None:
    named = (topic or "").strip()
    return None if named.strip(" .:!").casefold() in _FEATURE_NAMES else named or None


def _clip_phrase(text: str, *, limit: int = 140) -> str:
    collapsed = " ".join(text.split()).strip()
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip(" ,;:-") + "…"


def _format_memory_phrase(statement: str) -> str | None:
    """Turn a canonical third-person memory node statement into a clean check-in phrase."""
    cleaned = " ".join(statement.split()).strip()
    if not cleaned:
        return None
    stripped = _THIRD_PERSON_LEAD_RE.sub("", cleaned).strip()
    candidate = stripped if len(stripped) >= 8 else cleaned
    candidate = candidate.rstrip(".")
    if not candidate:
        return None
    return _clip_phrase(candidate[0].upper() + candidate[1:])


def _extract_grounding(raw_payload: object) -> str | None:
    """Read a non-empty `grounding` string from a JSON string or decoded dict."""
    loaded: object = raw_payload
    if isinstance(raw_payload, str):
        if not raw_payload.strip():
            return None
        try:
            loaded = cast(object, json.loads(raw_payload))
        except json.JSONDecodeError:
            return None
    if not isinstance(loaded, dict):
        return None
    val = cast(dict[object, object], loaded).get("grounding")
    if isinstance(val, str):
        stripped = val.strip()
        if stripped:
            return stripped
    return None


def clean_job_message(
    raw: object,
    *,
    about: str | None = None,
    grounding: object = None,
) -> str | None:
    """Return a concise non-boilerplate 1-line phrase for 'What's been sent', or None."""
    if isinstance(grounding, str) and grounding.strip():
        return _clip_phrase(grounding)
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or text == _LEGACY_CHECK_IN_BOILERPLATE:
        return None
    if about and _LEGACY_CHECK_IN_ABOUT_RE.match(text):
        return None
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if not first_line or first_line == _LEGACY_CHECK_IN_BOILERPLATE:
        return None
    return _clip_phrase(first_line, limit=160)


def _unbound_personal(topic: str | None, message: object, payload: Mapping[str, object]) -> bool:
    if _extract_grounding(payload):
        return True
    if _about(topic) or not clean_job_message(message):
        return False
    return not (topic and message == f"A gentle check-in about {topic} is here whenever useful.")


def _waiting_message(item: dict[str, object], now: datetime) -> bool:
    if item["channel"] != CHECK_IN or item.get("insight_id"):
        return item["state"] == "queued"
    if _parse_datetime(str(item["created_at"])) < now - timedelta(hours=72):
        return False
    until = item["snoozed_until"]
    return item["disposition"] is None or (
        item["disposition"] == "snoozed" and isinstance(until, str)
        and _parse_datetime(until) <= now
    )


def _notified(result: object) -> bool:
    """Whether a push service accepted this contact for at least one device."""
    accepted = (
        cast(dict[object, object], result).get("push_subscriptions")
        if isinstance(result, dict)
        else None
    )
    return isinstance(accepted, int) and accepted > 0


def _outcome(result: Mapping[str, object]) -> str:
    """The patch that stores a result: who already has the contact stays on record."""
    return json.dumps(
        {"error": None, "reason": None, **result}, ensure_ascii=False, sort_keys=True
    )


def _in_app_seen_at(result: object) -> str | None:
    if not isinstance(result, dict):
        return None
    val = cast(dict[object, object], result).get("in_app_seen_at")
    return val.strip() if isinstance(val, str) and val.strip() else None


def _reach(job: OutreachJob) -> Literal["opened", "sent", "seen", "app_only"] | None:
    result = job["result"]
    if job["opened_at"]:
        return "opened" if _notified(result) else "seen"
    if _in_app_seen_at(result):
        return "seen"
    if _notified(result):
        return "sent"
    kept = job["state"] == "delivered" or (
        job["state"] == "failed" and job["channel"] != PUSH
    )
    return "app_only" if kept else None


def _bounded_channel(channel: object) -> str:
    """Normalize persisted channel data before it becomes a metric label."""
    return str(channel) if channel in CHANNELS else "unknown"


def _record_job(stage: str, channel: object) -> None:
    """Record one content-free proactivity job event."""
    from therapy.observability.telemetry import record_metric

    record_metric(
        "therapy_proactivity_jobs_total",
        1,
        {"stage": stage, "channel": _bounded_channel(channel)},
    )


def _record_webpush(status_class: str, ttl: int) -> None:
    """Record one bounded Web Push delivery outcome."""
    from therapy.observability.telemetry import record_metric

    record_metric("therapy_webpush_deliveries_total", 1, {"status_class": status_class})
    record_metric("therapy_webpush_ttl_seconds", ttl)


def _record_active_subscriptions(count: int) -> None:
    """Publish the current active Web Push subscription count."""
    from therapy.observability.telemetry import record_metric

    record_metric("therapy_webpush_active_subscriptions", count)


def _record_suppression(reason: object, channel: object) -> None:
    """Record a finite proactivity suppression without its topic or content."""
    from therapy.observability.telemetry import record_metric

    finite_reason = (
        str(reason)
        if reason
        in {
            "channel_disabled",
            "never_initiate",
            "nothing_due",
            "skipped",
            "topic_suppressed",
        }
        else "unknown"
    )
    record_metric(
        "therapy_proactivity_suppressions_total",
        1,
        {"reason": finite_reason, "channel": _bounded_channel(channel)},
    )


@contextmanager
def _proactivity_span(stage: str) -> Generator[object | None, None, None]:
    """Create one bounded child span in the non-empty scheduler batch."""
    from therapy.observability.telemetry import broad_span

    with broad_span(
        f"proactivity.{stage}", component="proactivity", operation=stage
    ) as span:
        yield span


@contextmanager
def _proactivity_batch_span() -> Generator[SpanLike | None, None, None]:
    """Create the detached root used only by non-empty or failed batches."""
    from therapy.observability.context import current_trace_context
    from therapy.observability.telemetry import link_root

    parent = current_trace_context()
    with link_root(
        "proactivity.batch",
        component="scheduler",
        operation="tick",
        parent_trace_id=parent.trace_id,
        parent_span_id=parent.span_id,
    ) as span:
        yield span


def _half_period(settings: ChannelSettings) -> timedelta:
    return timedelta(days=1 if settings["frequency"] == "daily" else 7) / 2


def _chosen_at(
    settings: ChannelSettings,
    channels: list[ChannelSettings],
    now: datetime,
    *,
    allow_future: bool = True,
) -> datetime:
    """When the person chose this time, or the beginning of time if nobody knows.

    Until 2026-12-22 a new time zone stamped all four channels alike, so a stamp
    they share is no choice. An explicit synthetic `now` in the past
    (`allow_future=True`) falls back to the beginning of time; a live real-clock
    tick (`allow_future=False`) keeps `chosen` so an overlapping opt-in or
    backward clock step never treats an already-passed slot as missed.
    """
    chosen = _parse_datetime(settings["updated_at"])
    shared = [item["updated_at"] for item in channels].count(settings["updated_at"]) > 1
    if shared or (allow_future and chosen > now):
        return datetime.min.replace(tzinfo=UTC)
    return chosen


def _quiet(settings: ChannelSettings, now: datetime) -> tuple[bool, datetime | None]:
    zone = _timezone(settings["timezone"])
    local = now.astimezone(zone)
    start = _parse_clock(settings["quiet_start"])
    end = _parse_clock(settings["quiet_end"])
    start_minutes = start.hour * 60 + start.minute
    end_minutes = end.hour * 60 + end.minute
    current_minutes = local.hour * 60 + local.minute
    if start_minutes == end_minutes:
        return False, None
    inside = (
        start_minutes <= current_minutes < end_minutes
        if start_minutes < end_minutes
        else current_minutes >= start_minutes or current_minutes < end_minutes
    )
    if not inside:
        return False, None
    end_date = local.date()
    if start_minutes > end_minutes and current_minutes >= start_minutes:
        end_date += timedelta(days=1)
    local_end = datetime.combine(end_date, end, tzinfo=zone)
    return True, local_end.astimezone(UTC)


def _check_in_ttl(settings: ChannelSettings, now: datetime) -> int:
    """How long a phone that is off may take to receive it: never into quiet hours.

    Half a day at most, the least there can be between two check-ins.
    """
    longest = timedelta(hours=12)
    start, end = settings["quiet_start"], settings["quiet_end"]
    if _parse_clock(start) != _parse_clock(end):
        zone = _timezone(settings["timezone"])
        today = now.astimezone(zone).date()
        for date in (today, today + timedelta(days=1)):
            quiet = datetime.combine(date, _parse_clock(start), tzinfo=zone)
            if quiet.astimezone(UTC) > now:
                longest = min(longest, quiet.astimezone(UTC) - now)
    return int(longest.total_seconds())


class VapidKeys:
    """Local VAPID key provisioner with a mode-0600 private key."""

    def __init__(self, data_dir: Path) -> None:
        check_compatibility(data_dir)
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return owner_key_directory(self.data_dir) / "vapid-private.pem"

    def ensure(self) -> Path:
        """Create the P-256 key once atomically, entirely on the owner host."""
        path = self.path
        if path.exists():
            os.chmod(path, 0o600)
            return path
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        key = ec.generate_private_key(ec.SECP256R1())
        payload = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        target = confined_data_path(path)
        staging = confined_data_path(path.with_name(f".{path.name}.{uuid4().hex}.tmp"))
        created = False
        try:
            descriptor = os.open(
                staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(staging, target)
                created = True
            except FileExistsError:
                os.chmod(target, 0o600)
        finally:
            staging.unlink(missing_ok=True)
        if created:
            from therapy.observability.telemetry import record_metric

            record_metric(
                "therapy_webpush_subscription_events_total",
                1,
                {"event": "key_created"},
            )
        return path

    def public_key(self) -> str:
        """Return URL-safe uncompressed P-256 application-server key."""
        from cryptography.hazmat.primitives import serialization

        path = self.ensure()
        private = serialization.load_pem_private_key(
            confined_data_path(path).read_bytes(), password=None
        )
        public = private.public_key().public_bytes(
            serialization.Encoding.X962,
            serialization.PublicFormat.UncompressedPoint,
        )
        return base64.urlsafe_b64encode(public).rstrip(b"=").decode("ascii")


class WebPushSender:
    """Encrypted Web Push adapter; imported lazily outside domain tests."""

    def __init__(self, keys: VapidKeys) -> None:
        self.keys = keys

    def __call__(
        self,
        subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = _WEBPUSH_TTL_SECONDS,
        topic: str | None = None,
    ) -> None:
        """Send one minimal encrypted notification with a bounded timeout.

        `urgency` is the Web Push `Urgency` header. Left unset, push services are
        free to batch a message behind their own power-saving heuristics, and the
        delay that buys is measured in minutes -- indistinguishable, from the
        outside, from the app simply not having sent anything. A scheduled digest
        can afford that and says so by defaulting to `normal`; an answer the owner
        is waiting on cannot, and asks for `high`.
        """
        from pywebpush import webpush

        endpoint = subscription.get("endpoint")
        keys = subscription.get("keys")
        if not isinstance(endpoint, str) or not isinstance(keys, dict):
            raise ValueError("push subscription has an invalid shape")
        raw_keys = cast(dict[object, object], keys)
        if not all(isinstance(key, str) for key in raw_keys):
            raise ValueError("push subscription key names must be strings")
        subscription_keys = cast(dict[str, object], raw_keys)
        auth = subscription_keys.get("auth")
        p256dh = subscription_keys.get("p256dh")
        if not isinstance(auth, str) or not isinstance(p256dh, str):
            raise ValueError("push subscription keys have an invalid shape")
        subscription_info: dict[str, str | bytes | dict[str, str | bytes]] = {
            "endpoint": endpoint,
            "keys": {"auth": auth, "p256dh": p256dh},
        }
        headers = {"Urgency": urgency}
        if topic is not None:
            if re.fullmatch(r"[A-Za-z0-9_-]{1,32}", topic) is None:
                raise ValueError("push topic must be 1-32 URL-safe characters")
            headers["Topic"] = topic
        path = self.keys.ensure()
        try:
            response = webpush(
                subscription_info=subscription_info,
                data=payload,
                vapid_private_key=str(confined_data_path(path)),
                vapid_claims={
                    "sub": os.getenv(
                        "THERAPY_VAPID_SUBJECT", "mailto:therapy@localhost"
                    )
                },
                ttl=ttl,
                timeout=_WEBPUSH_TIMEOUT_SECONDS,
                headers=headers,
            )
        except Exception as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if "timeout" in type(exc).__name__.casefold():
                status_class = "timeout"
            elif isinstance(status_code, int) and 400 <= status_code < 500:
                status_class = "4xx"
            elif isinstance(status_code, int) and 500 <= status_code < 600:
                status_class = "5xx"
            else:
                status_class = "invalid"
            _record_webpush(status_class, ttl)
            raise
        status_code = getattr(response, "status_code", 201)
        _record_webpush(
            "2xx"
            if isinstance(status_code, int) and 200 <= status_code < 300
            else "invalid",
            ttl,
        )


class ProactivityService:
    """Own settings, job creation, guarded delivery, retries, and owner inboxes."""

    def __init__(
        self,
        data_dir: Path | None = None,
        *,
        model: UserModel | None = None,
        push_sender: PushSender | None = None,
        standby: bool = False,
    ) -> None:
        self.data_dir = Path(
            data_dir or os.getenv("THERAPY_DATA_DIR", str(_DEFAULT_DATA_DIR))
        )
        self._delivery_enabled = not standby
        self.db_path = open_database_path(self.data_dir)
        if not standby:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            migrate_database(self.db_path)
        self.model = model or UserModel(self.data_dir)
        self.vapid = VapidKeys(self.data_dir)
        self.push_sender = push_sender or WebPushSender(self.vapid)
        if not standby:
            self.recover_interrupted_jobs()
            self.repair_legacy_outreach_history()

    @property
    def delivery_enabled(self) -> bool:
        return self._delivery_enabled

    def set_delivery_enabled(self, enabled: bool) -> None:
        """Gate scheduler ticks and request-triggered outreach delivery."""
        self._delivery_enabled = enabled

    def recover_interrupted_jobs(self) -> int:
        """Return interrupted `processing` jobs to `retry` once any prior owner stopped.

        They keep the time they were due, which says whether it is too late to notify.
        """
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE proactivity_jobs SET state = 'retry', updated_at = ?
                    WHERE state = 'processing'
                    """,
                    (_iso(_utc_now()),),
                )
        return int(cursor.rowcount)

    def repair_legacy_outreach_history(self) -> int:
        """Clear `opened_at` on historical rows falsely stamped by old `mark_seen()`.

        Pre-fix `mark_seen()` wrote the exact same microsecond timestamp into both
        `in_app_messages.seen_at` and `proactivity_jobs.opened_at` in one SQLite
        transaction. Genuine notification taps call `mark_opened()` independently,
        so rows with `opened_at != seen_at` or `seen_at IS NULL` stay untouched.
        """
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE proactivity_jobs
                    SET opened_at = NULL
                    WHERE opened_at IS NOT NULL
                      AND EXISTS (
                          SELECT 1
                          FROM in_app_messages m
                          WHERE m.job_id = proactivity_jobs.id
                            AND m.seen_at IS NOT NULL
                            AND m.seen_at = proactivity_jobs.opened_at
                      )
                    """
                )
        return int(cursor.rowcount)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(confined_sqlite_path(self.db_path), timeout=sqlite_timeout(30.0))
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _settings(row: sqlite3.Row) -> ChannelSettings:
        item = dict(row)
        item["enabled"] = bool(item["enabled"])
        return cast(ChannelSettings, item)

    @staticmethod
    def _job(row: sqlite3.Row | Mapping[str, object]) -> OutreachJob:
        item = dict(row)
        payload = json.loads(str(item.pop("payload_json")))
        item["payload"] = payload
        result = item.pop("result_json")
        decoded_result = json.loads(str(result)) if result else None
        item["result"] = decoded_result
        item["seen_at"] = _in_app_seen_at(decoded_result)
        raw_message = item.get("message")
        item["insight_id"] = item.get("insight_id")
        job = cast(OutreachJob, item)
        job["about"] = _about(job["topic"])
        job["message"] = clean_job_message(
            raw_message, about=job["about"], grounding=_extract_grounding(payload)
        )
        job["reach"] = _reach(job)
        return job

    def settings(self) -> list[ChannelSettings]:
        """Return all four channel settings in canonical order."""
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM proactivity_settings").fetchall()
        by_channel = {row["channel"]: self._settings(row) for row in rows}
        return [by_channel[channel] for channel in CHANNELS]

    def channel_settings(self, channel: Channel) -> ChannelSettings:
        """Return one channel's settings."""
        if channel not in CHANNELS:
            raise ValueError(f"Unknown channel: {channel!r}")
        return next(item for item in self.settings() if item["channel"] == channel)

    def detected_timezone(self, zone: str) -> TimezoneState:
        """Reconcile a browser-reported IANA zone with the stored one.

        Called on every launch, because the browser's answer follows the OS and
        therefore follows the person when they travel. What happens next is
        decided entirely by who set the current value:

        - **auto** — apply it silently. Nobody chose the old value, so there is
          nothing to overrule and nothing worth interrupting anyone about.
        - **user** — never apply it. Return it as a *suggestion* for the client
          to offer once, unless this is the same zone they already declined.

        The zone is validated before it is stored: an unparseable value would
        otherwise sit in the row until the scheduler tried to use it and every
        check-in silently stopped firing.
        """
        _timezone(zone)
        current = self.channel_settings("check_in")
        stored = str(current["timezone"])
        source = str(current["timezone_source"])
        if source == "user":
            agrees = stored == zone
            declined = current["timezone_declined"]
            return TimezoneState(
                timezone=stored,
                source="user",
                suggested=None if agrees or declined == zone else zone,
            )
        if stored != zone:
            self._write_timezone(zone, source="auto")
        return TimezoneState(timezone=zone, source="auto", suggested=None)

    def accept_timezone(self, zone: str) -> TimezoneState:
        """Adopt a suggested zone as the owner's deliberate choice."""
        _timezone(zone)
        self._write_timezone(zone, source="user", declined=None)
        return TimezoneState(timezone=zone, source="user", suggested=None)

    def decline_timezone(self, zone: str) -> TimezoneState:
        """Remember a refusal so the same suggestion is not offered twice.

        Without this, a laptop that keeps reporting Madrid would keep asking
        about Madrid on every launch — which is how a well-meant prompt turns
        into the thing people disable the app over.
        """
        _timezone(zone)
        current = self.channel_settings("check_in")
        self._write_timezone(str(current["timezone"]), source="user", declined=zone)
        return TimezoneState(
            timezone=str(current["timezone"]), source="user", suggested=None
        )

    def _write_timezone(
        self,
        zone: str,
        *,
        source: Literal["auto", "user"],
        declined: str | None = None,
    ) -> None:
        """One zone across all four channels — a person has one clock.

        The column is per-channel because the table is, not because the
        product ever wanted four different timezones. `updated_at` stays: it
        says when the person chose their time, and travelling chooses nothing.
        """
        with self._moving_check_ins(zone), self._connect() as connection:
            with connection:
                connection.execute(
                    """
                    UPDATE proactivity_settings
                    SET timezone = ?, timezone_source = ?, timezone_declined = ?
                    """,
                    (zone, source, declined),
                )

    @contextmanager
    def _moving_check_ins(self, zone: str) -> Generator[None, None, None]:
        """Send today's check-in now when the new zone is already past its time.

        Flying east can jump over the chosen time: it had not come at home and
        is over on arrival.
        """
        before = self.channel_settings(CHECK_IN)
        moving = (
            self._delivery_enabled and before["enabled"] and before["timezone"] != zone
        )
        if moving:
            self.ensure_scheduled()
        yield
        if not moving:
            return
        channels = self.settings()
        now = _utc_now()
        after = next(item for item in channels if item["channel"] == CHECK_IN)
        if not after["enabled"] or after["updated_at"] != before["updated_at"]:
            return
        passed, period = self._scheduled_due(after, now)
        # Nothing is owed when it had passed at home too before the person chose it.
        if passed < _chosen_at(after, channels, now, allow_future=False) and (
            passed - self._scheduled_due(before, now)[0] < _half_period(after)
        ):
            return
        self._schedule_check_in(
            after, passed, period, now, channels, due_at=now, allow_future=False
        )

    def update_settings(
        self,
        channel: Channel,
        *,
        enabled: bool,
        timezone: str,
        quiet_start: str,
        quiet_end: str,
        schedule_time: str,
        schedule_day: int,
        frequency: Literal["daily", "weekly"],
        topic: str | None,
    ) -> ChannelSettings:
        """Validate and persist one opt-in channel contract."""
        if channel not in CHANNELS:
            raise ValueError(f"Unknown channel: {channel!r}")
        _timezone(timezone)
        _parse_clock(quiet_start)
        _parse_clock(quiet_end)
        _parse_clock(schedule_time)
        if not 0 <= schedule_day <= 6:
            raise ValueError("schedule_day must be between 0 and 6")
        normalized_topic = (topic or "").strip() or None
        if normalized_topic and len(normalized_topic) > 500:
            raise ValueError("topic exceeds 500 characters")
        now = _iso(_utc_now())
        moving = (
            self._moving_check_ins(timezone) if channel == CHECK_IN else nullcontext()
        )
        with moving, self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if normalized_topic and any(
                    boundary_matches(term, normalized_topic) for term in self._never_store_terms(connection)
                ):
                    raise ValueError("This topic matches a Never Remember rule")
                # An explicit PUT is a person choosing, so it latches the
                # source and detection stops overriding it from here on.
                # `updated_at` moves only when they chose another time.
                connection.execute(
                    """
                    UPDATE proactivity_settings SET enabled = ?, timezone = ?,
                        timezone_source = 'user', timezone_declined = NULL,
                        quiet_start = ?, quiet_end = ?, schedule_time = ?,
                        schedule_day = ?, frequency = ?, topic = ?,
                        updated_at = CASE WHEN enabled = ? AND schedule_time = ?
                            AND frequency = ? AND (frequency = 'daily' OR schedule_day = ?)
                            THEN updated_at ELSE ? END
                    WHERE channel = ?
                    """,
                    (
                        int(enabled),
                        timezone,
                        quiet_start,
                        quiet_end,
                        schedule_time,
                        schedule_day,
                        frequency,
                        normalized_topic,
                        int(enabled),
                        schedule_time,
                        frequency,
                        schedule_day,
                        now,
                        channel,
                    ),
                )
        return self.channel_settings(channel)

    def enqueue(
        self,
        channel: Channel,
        due_at: datetime,
        *,
        idempotency_key: str,
        topic: str | None = None,
        payload: Mapping[str, object] | None = None,
    ) -> str:
        """Idempotently append one bounded outreach job."""
        if channel not in CHANNELS:
            raise ValueError(f"Unknown channel: {channel!r}")
        if len(idempotency_key) > 300:
            raise ValueError("idempotency key is too long")
        with self._connect() as connection:
            with connection:
                self._insert_job(
                    connection, channel, due_at, idempotency_key, topic, payload
                )
                row = connection.execute(
                    "SELECT id FROM proactivity_jobs WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
        return str(row["id"])

    @staticmethod
    def _insert_job(
        connection: sqlite3.Connection,
        channel: Channel,
        due_at: datetime,
        idempotency_key: str,
        topic: str | None,
        payload: Mapping[str, object] | None,
    ) -> int:
        now = _iso(_utc_now())
        return connection.execute(
            """
            INSERT OR IGNORE INTO proactivity_jobs (
                id, channel, due_at, idempotency_key, topic, payload_json,
                state, attempt_count, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)
            """,
            (
                uuid4().hex,
                channel,
                _iso(due_at),
                idempotency_key,
                topic,
                json.dumps(payload or {}, ensure_ascii=False, sort_keys=True),
                now,
                now,
            ),
        ).rowcount

    @staticmethod
    def _scheduled_due(
        settings: ChannelSettings, now: datetime
    ) -> tuple[datetime, str]:
        zone = _timezone(settings["timezone"])
        local_now = now.astimezone(zone)
        clock = _parse_clock(settings["schedule_time"])
        if settings["frequency"] == "daily":
            local_due = datetime.combine(local_now.date(), clock, tzinfo=zone)
            # Compared in UTC: on a daylight saving night a wall clock misleads.
            if local_due.astimezone(UTC) > now:
                local_due -= timedelta(days=1)
            period = local_due.date().isoformat()
        else:
            days_since = (local_now.weekday() - settings["schedule_day"]) % 7
            due_date = local_now.date() - timedelta(days=days_since)
            local_due = datetime.combine(due_date, clock, tzinfo=zone)
            if local_due.astimezone(UTC) > now:
                local_due -= timedelta(days=7)
            year, week, _ = local_due.isocalendar()
            period = f"{year}-W{week:02d}"
        return local_due.astimezone(UTC), period

    def ensure_scheduled(self, now: datetime | None = None) -> int:
        """Materialize the latest due period; uniqueness makes restarts safe."""
        created = 0
        # Read settings before sampling real wall time so a concurrent opt-in
        # observed here cannot carry an `updated_at` newer than `current`.
        channels = self.settings()
        current = (now or _utc_now()).astimezone(UTC)
        allow_future = now is not None
        for settings in channels:
            if not settings["enabled"] or settings["channel"] == GREETING:
                continue
            if self._is_topic_suppressed(settings["topic"]):
                continue
            due_at, period = self._scheduled_due(settings, current)
            if settings["channel"] == CHECK_IN:
                # A time that had passed when the person chose it was not missed.
                if due_at >= _chosen_at(
                    settings, channels, current, allow_future=allow_future
                ):
                    created += self._schedule_check_in(
                        settings,
                        due_at,
                        period,
                        current,
                        channels,
                        allow_future=allow_future,
                    )
                continue
            before = len(self.jobs())
            self.enqueue(
                settings["channel"],
                due_at,
                idempotency_key=f"schedule:{settings['channel']}:{settings['frequency']}:{period}",
                topic=settings["topic"],
                payload={"period": period},
            )
            created += int(len(self.jobs()) > before)
        return created

    def _schedule_check_in(
        self,
        settings: ChannelSettings,
        slot: datetime,
        period: str,
        now: datetime,
        channels: list[ChannelSettings],
        *,
        due_at: datetime | None = None,
        allow_future: bool = True,
    ) -> int:
        """Create the check-in of the chosen time `slot` unless its day had one.

        A date cannot tell: flying west repeats it and flying east skips it. So
        two are at least half a period apart, and no route leaves a gap of more
        than one and a half. Only a time chosen since then asks for another.
        """
        chosen = _chosen_at(settings, channels, now, allow_future=allow_future)
        since = max(
            slot - _half_period(settings),
            chosen if chosen <= now else datetime.min.replace(tzinfo=UTC),
        )
        key = f"schedule:{CHECK_IN}:{settings['frequency']}:{period}"
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM proactivity_jobs WHERE channel = ? "
                "AND idempotency_key LIKE 'schedule:%' AND due_at BETWEEN ? AND ?",
                (CHECK_IN, _iso(since), _iso(now)),
            ).fetchone():
                return 0
            if connection.execute(
                "SELECT 1 FROM proactivity_jobs WHERE idempotency_key = ?", (key,)
            ).fetchone():
                key = f"{key}:{_iso(slot)}"
            return self._insert_job(
                connection, CHECK_IN, due_at or slot, key, settings["topic"], {"period": period}
            )

    def deliver_caring_followup_if_due(
        self,
        *,
        now: datetime | None = None,
        language: str = "en",
        account_id: str | None = None,
    ) -> str | None:
        """Send one vetted 24h caring check-in if a person has not returned after a crisis."""
        from therapy.knowledge.crisis import (
            CRISIS_HOLD_HOURS,
            active_account_id,
            caring_followup_copy,
            latest_confirmed_crisis,
        )
        from therapy.memory.store import MemoryStore

        current = (now or _utc_now()).astimezone(UTC)
        resolved_account = (
            account_id if account_id is not None else active_account_id(self.data_dir)
        )
        latest = latest_confirmed_crisis(
            self.model, account_id=resolved_account, now=current
        )
        if latest is None:
            return None
        crisis_sid = str(latest.get("session_id") or "")
        if not crisis_sid or latest.get("caring_followup_sent_at"):
            return None
        recorded = _parse_datetime(str(latest.get("recorded_at") or ""))
        if current - recorded < timedelta(hours=CRISIS_HOLD_HOURS):
            return None
        # Only send if the person has NOT returned since the crisis conversation.
        store = MemoryStore(self.data_dir)
        with store._connect() as db:  # pyright: ignore[reportPrivateUsage]
            later_visit = db.execute(
                """
                SELECT 1 FROM sessions s
                WHERE s.id != ?
                  AND s.id NOT IN (SELECT id FROM session_deletions)
                  AND s.started_at > ?
                  AND EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id AND t.role = 'user')
                LIMIT 1
                """,
                (crisis_sid, str(latest.get("recorded_at") or "")),
            ).fetchone()
        if later_visit is not None:
            return None
        if not self.model.mark_caring_followup_sent(crisis_sid, sent_at=_iso(current)):
            return None
        message = caring_followup_copy(language)
        msg_id = uuid4().hex
        job_id = uuid4().hex
        stamp = _iso(current)
        with self._connect() as connection, connection:
            connection.execute(
                """
                INSERT INTO proactivity_jobs (
                    id, channel, due_at, idempotency_key, topic, payload_json,
                    state, attempt_count, result_json, created_at, updated_at, delivered_at
                ) VALUES (?, 'check_in', ?, ?, NULL, '{"caring_followup":true}',
                          'delivered', 1, '{"in_app":1}', ?, ?, ?)
                """,
                (job_id, stamp, f"caring-followup:{crisis_sid}", stamp, stamp, stamp),
            )
            connection.execute(
                """
                INSERT INTO in_app_messages (
                    id, job_id, channel, message, state, created_at
                ) VALUES (?, ?, 'check_in', ?, 'queued', ?)
                """,
                (msg_id, job_id, message, stamp),
            )
        # Respect opt-in push promise: push ONLY if the person turned push on,
        # re-checking subscription and push consent before each device.
        if self.channel_settings(PUSH)["enabled"] and self._subscriptions():
            def caring_admitted(subscription_id: str | None) -> bool:
                if not self._delivery_enabled:
                    return False
                with self._connect() as connection, connection:
                    connection.execute("BEGIN")
                    if not self._subscribed(connection, subscription_id):
                        return False
                    push_row = connection.execute(
                        "SELECT enabled FROM proactivity_settings WHERE channel = 'push'"
                    ).fetchone()
                    return bool(push_row and push_row["enabled"])

            self._deliver_to_devices(
                json.dumps(
                    {
                        "type": "reflection_available",
                        "title": "TheraPy",
                        "body": "A message is waiting whenever you want it.",
                    }
                ),
                urgency="normal",
                admitted=caring_admitted,
            )
        return msg_id

    def queue_greeting(self, now: datetime | None = None) -> str | None:
        """Queue at most one opted-in in-app reflection per local day."""
        if not self._delivery_enabled:
            return None
        settings = self.channel_settings(GREETING)
        if not settings["enabled"]:
            return None
        current = (now or _utc_now()).astimezone(UTC)
        local_date = current.astimezone(_timezone(settings["timezone"])).date()
        return self.enqueue(
            GREETING,
            current,
            idempotency_key=f"open:greeting:{local_date.isoformat()}",
            topic=settings["topic"],
        )

    @contextmanager
    def _using_admission_clock(
        self, explicit_now: datetime | None
    ) -> Generator[None, None, None]:
        def _clock() -> datetime:
            if explicit_now is not None:
                return explicit_now.astimezone(UTC)
            return _utc_now().astimezone(UTC)

        token = _ADMISSION_CLOCK.set(_clock)
        try:
            yield
        finally:
            _ADMISSION_CLOCK.reset(token)

    @staticmethod
    def _current_admission_now(fallback: datetime) -> datetime:
        clock = _ADMISSION_CLOCK.get()
        return clock() if clock is not None else fallback

    @staticmethod
    def _parse_insight_ids(raw: object) -> list[str]:
        if not isinstance(raw, str) or not raw.strip():
            return []
        try:
            loaded = cast(object, json.loads(raw))
        except json.JSONDecodeError:
            return []
        if not isinstance(loaded, list):
            return []
        return [str(item) for item in cast(list[object], loaded) if item]

    @staticmethod
    def _reading_bullet_sets(
        connection: sqlite3.Connection, blocked: Sequence[str]
    ) -> tuple[set[str], set[str]]:
        """Return `(live_bullets, known_bullets)` for `Suggested reading` lines."""
        from therapy.knowledge.research import (
            _citation,  # pyright: ignore[reportPrivateUsage]
        )

        try:
            rows = connection.execute(
                """
                SELECT d.corpus_state, d.source_title, d.source_ref,
                       b.text, b.page, b.heading, b.anchor, b.needs_review
                FROM research_documents AS d
                JOIN research_blocks AS b ON b.doc_id = d.id
                """
            ).fetchall()
        except sqlite3.OperationalError:
            return set(), set()
        live: set[str] = set()
        known: set[str] = set()
        for row in rows:
            title = str(row["source_title"] or "")
            source_ref = str(row["source_ref"] or "")
            heading = str(row["heading"]) if row["heading"] is not None else None
            page = int(row["page"]) if isinstance(row["page"], int) else None
            anchor = str(row["anchor"] or "")
            text = str(row["text"] or "")
            citation = _citation(title, page, heading, anchor)
            bullet = f"• {_single_digest_line(f'{citation}, {source_ref}')}"
            known.add(bullet)
            if str(row["corpus_state"] or "") != "active" or int(row["needs_review"] or 0) != 0:
                continue
            if any(
                _matches(part, blocked)
                for part in (title, source_ref, heading or "", text)
                if part
            ):
                continue
            if not _matches(bullet.removeprefix("• "), blocked):
                live.add(bullet)
        return live, known

    def _live_digest_content(
        self,
        connection: sqlite3.Connection,
        *,
        content: str,
        insight_ids_json: object,
        topic: str | None,
        blocked: Sequence[str],
        now: datetime,
        created_at: object = None,
    ) -> tuple[str | None, list[str]]:
        """Filter stored digest prose against live permissions and boundaries."""
        if topic and _matches(topic, blocked):
            return None, []
        lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        live_readings, known_readings = self._reading_bullet_sets(connection, blocked)
        reading_idx: int | None = None
        reading_bullets: list[str] = []
        for idx in range(len(lines) - 1, 0, -1):
            if lines[idx] != "Suggested reading" or lines[idx - 1] != "":
                continue
            tail = lines[idx + 1 :]
            if tail and all(line in known_readings for line in tail):
                reading_idx = idx - 1
                reading_bullets = [line for line in tail if line in live_readings]
                break
        reflection_lines = lines[:reading_idx] if reading_idx is not None else lines
        insight_ids = self._parse_insight_ids(insight_ids_json)
        kept_reflections: list[str] = []
        kept_insight_ids: list[str] = []
        if insight_ids:
            live_map, _ = self._live_insights(
                connection,
                blocked=blocked,
                topic=topic,
                now=now,
                include_shown_ids=insight_ids,
                only_insight_ids=insight_ids,
                include_confirmed=True,
                limit=None,
            )
            for iid in insight_ids:
                if iid not in live_map:
                    continue
                rendered = _single_digest_line(live_map[iid])
                if rendered and not _matches(rendered, blocked):
                    kept_reflections.append(f"• {rendered}")
                    kept_insight_ids.append(iid)
        else:
            reflection_entries: list[str] = []
            for line in reflection_lines:
                if line == "Reflection digest" and not reflection_entries:
                    continue
                if line.startswith("• "):
                    reflection_entries.append(line.removeprefix("• "))
                elif reflection_entries:
                    reflection_entries[-1] = f"{reflection_entries[-1]}\n{line}"
            if reflection_entries:
                created_dt: datetime | None = None
                if isinstance(created_at, str) and created_at.strip():
                    try:
                        created_dt = _parse_datetime(created_at)
                    except ValueError:
                        created_dt = None
                live_map, _, live_snapshots, live_at_created = self._live_insights_with_snapshots(
                    connection,
                    blocked=blocked,
                    topic=topic,
                    now=now,
                    render_at=created_dt,
                    include_all_shown=True,
                    include_confirmed=True,
                    limit=None,
                )
                authorized_texts: set[str] = set()
                for iid, text in live_map.items():
                    authorized_texts.add(text)
                    authorized_texts.add(_single_digest_line(text))
                    snap = live_snapshots.get(iid)
                    if snap:
                        authorized_texts.add(snap)
                        authorized_texts.add(_single_digest_line(snap))
                    rendered_orig = live_at_created.get(iid)
                    if rendered_orig:
                        authorized_texts.add(rendered_orig)
                        authorized_texts.add(_single_digest_line(rendered_orig))
                for entry in reflection_entries:
                    cleaned = entry.strip()
                    flat = _single_digest_line(cleaned)
                    if (
                        flat
                        and (cleaned in authorized_texts or flat in authorized_texts)
                        and not _matches(cleaned, blocked)
                        and not _matches(flat, blocked)
                    ):
                        kept_reflections.append(f"• {flat}")
        if not kept_reflections and not reading_bullets:
            return None, []
        out_lines = ["Reflection digest", *kept_reflections]
        if reading_bullets:
            out_lines += ["", "Suggested reading", *reading_bullets]
        return "\n".join(out_lines), kept_insight_ids

    def _sanitize_job(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        blocked: Sequence[str],
        never_store: Sequence[str],
        now: datetime,
    ) -> OutreachJob:
        item = dict(row)
        msg_text = item.pop("msg_text", None)
        msg_insight_id = item.pop("msg_insight_id", None)
        digest_content = item.pop("digest_content", None)
        digest_insight_ids = item.pop("digest_insight_ids", None)
        digest_created_at = item.pop("digest_created_at", None)
        item["insight_id"] = msg_insight_id
        item["message"] = msg_text if msg_text is not None else digest_content
        job = self._job(item)
        notified = _notified(job["result"])
        raw_topic = job["topic"]
        grounding = self._bound_phrase(self.data_dir, connection, job["payload"], blocked, now)
        bound = job["payload"].pop("source", None)
        unbound = _unbound_personal(raw_topic, msg_text, job["payload"])
        job["payload"].pop("grounding", None)
        job["payload"].pop("grounding_source", None)

        def _clear_grounding() -> None:
            job["message_id"] = None
            job["about"] = job["topic"] = job["insight_id"] = None
            if job["reach"] == "app_only":
                job["reach"] = None
            job["payload"].pop("grounding", None)
            job["payload"].pop("grounding_source", None)

        if (job["payload"].pop("revoked", False) or (raw_topic and _matches(raw_topic, never_store))
                or (job["channel"] == CHECK_IN and not msg_insight_id and (bound or unbound) and not grounding)):
            job["message"] = None
            _clear_grounding()
            return job
        if grounding:
            job["message"] = grounding
            job["payload"]["grounding"] = grounding

        if job["channel"] == DIGEST or (digest_content is not None and msg_insight_id is None):
            if digest_content is not None:
                filtered_digest, _ = self._live_digest_content(
                    connection,
                    content=str(digest_content),
                    insight_ids_json=digest_insight_ids,
                    topic=raw_topic,
                    blocked=blocked,
                    now=now,
                    created_at=digest_created_at,
                )
                job["message"] = filtered_digest
            else:
                job["message"] = None
            return job

        if msg_insight_id is not None:
            allowed = self._in_app_message_allowed(
                connection,
                channel=job["channel"],
                job_id=job["id"],
                insight_id=str(msg_insight_id),
                topic=raw_topic,
                grounding=grounding,
                message=str(msg_text or ""),
                blocked=blocked,
                never_store=never_store,
                notified=notified,
                include_confirmed=True,
                now=now,
            )
            if not allowed:
                job["message"] = None
                _clear_grounding()
            return job

        if grounding is not None:
            if _matches(grounding, blocked) or (
                job["message"] and _matches(job["message"], blocked)
            ):
                job["message"] = None
                _clear_grounding()
            return job

        active_terms = never_store if notified else blocked
        if (raw_topic and _matches(raw_topic, active_terms)) or (
            job["message"] and _matches(job["message"], active_terms)
        ):
            job["message"] = None
            job["message_id"] = None
        return job

    def get_job(self, job_id: str, *, now: datetime | None = None) -> OutreachJob | None:
        """Return one observable job ledger record by ID, or None if missing."""
        current = (now or _utc_now()).astimezone(UTC)
        with self._connect() as connection:
            connection.execute("BEGIN")
            return self.job_in_transaction(connection, job_id, current)

    def job_in_transaction(
        self, connection: sqlite3.Connection, job_id: str, current: datetime,
    ) -> OutreachJob | None:
        query = """
            SELECT j.*,
                   (SELECT m.id FROM in_app_messages m WHERE m.job_id = j.id) AS message_id,
                   (SELECT m.disposition FROM in_app_messages m WHERE m.job_id = j.id) AS disposition,
                   (SELECT m.seen_at FROM in_app_messages m
                    WHERE m.job_id = j.id AND m.seen_at IS NOT NULL
                    ORDER BY m.rowid DESC LIMIT 1) AS seen_at,
                   (SELECT m.insight_id FROM in_app_messages m
                    WHERE m.job_id = j.id AND m.insight_id IS NOT NULL
                    ORDER BY m.rowid DESC LIMIT 1) AS msg_insight_id,
                   (SELECT m.message FROM in_app_messages m
                    WHERE m.job_id = j.id
                    ORDER BY m.rowid DESC LIMIT 1) AS msg_text,
                   (SELECT d.content FROM digests d
                    WHERE d.job_id = j.id
                    ORDER BY d.rowid DESC LIMIT 1) AS digest_content,
                   (SELECT d.insight_ids_json FROM digests d
                    WHERE d.job_id = j.id
                    ORDER BY d.rowid DESC LIMIT 1) AS digest_insight_ids,
                   (SELECT d.created_at FROM digests d
                    WHERE d.job_id = j.id
                    ORDER BY d.rowid DESC LIMIT 1) AS digest_created_at
            FROM proactivity_jobs j
            WHERE j.id = ?
        """
        row = connection.execute(query, (job_id,)).fetchone()
        if row is None:
            return None
        blocked = self._blocked_terms(connection)
        never_store = self._never_store_terms(connection)
        return self._sanitize_job(
            connection, row, blocked=blocked, never_store=never_store, now=current
        )

    def jobs(
        self, *, state: JobState | None = None, now: datetime | None = None
    ) -> list[OutreachJob]:
        """Return observable job ledger records."""
        current = (now or _utc_now()).astimezone(UTC)
        query = """
            SELECT j.*,
                   (SELECT m.id FROM in_app_messages m WHERE m.job_id = j.id) AS message_id,
                   (SELECT m.disposition FROM in_app_messages m WHERE m.job_id = j.id) AS disposition,
                   (SELECT m.seen_at FROM in_app_messages m
                    WHERE m.job_id = j.id AND m.seen_at IS NOT NULL
                    ORDER BY m.rowid DESC LIMIT 1) AS seen_at,
                   (SELECT m.insight_id FROM in_app_messages m
                    WHERE m.job_id = j.id AND m.insight_id IS NOT NULL
                    ORDER BY m.rowid DESC LIMIT 1) AS msg_insight_id,
                   (SELECT m.message FROM in_app_messages m
                    WHERE m.job_id = j.id
                    ORDER BY m.rowid DESC LIMIT 1) AS msg_text,
                   (SELECT d.content FROM digests d
                    WHERE d.job_id = j.id
                    ORDER BY d.rowid DESC LIMIT 1) AS digest_content,
                   (SELECT d.insight_ids_json FROM digests d
                    WHERE d.job_id = j.id
                    ORDER BY d.rowid DESC LIMIT 1) AS digest_insight_ids,
                   (SELECT d.created_at FROM digests d
                    WHERE d.job_id = j.id
                    ORDER BY d.rowid DESC LIMIT 1) AS digest_created_at
            FROM proactivity_jobs j
        """
        params: tuple[str, ...] = ()
        if state is not None:
            query += " WHERE j.state = ?"
            params = (state,)
        query += " ORDER BY j.due_at, j.id"
        with self._connect() as connection:
            connection.execute("BEGIN")
            rows = connection.execute(query, params).fetchall()
            blocked = self._blocked_terms(connection)
            never_store = self._never_store_terms(connection)
            return [
                self._sanitize_job(
                    connection, row, blocked=blocked, never_store=never_store, now=current
                )
                for row in rows
            ]

    @staticmethod
    def _next_scheduled_due(settings: ChannelSettings, now: datetime) -> datetime:
        """Return the earliest future scheduled delivery instant strictly after `now`."""
        zone = _timezone(settings["timezone"])
        local_now = now.astimezone(zone)
        clock = _parse_clock(settings["schedule_time"])
        if settings["frequency"] == "daily":
            local_due = datetime.combine(local_now.date(), clock, tzinfo=zone)
            if local_due.astimezone(UTC) <= now:
                local_due += timedelta(days=1)
        else:
            days_until = (settings["schedule_day"] - local_now.weekday()) % 7
            due_date = local_now.date() + timedelta(days=days_until)
            local_due = datetime.combine(due_date, clock, tzinfo=zone)
            if local_due.astimezone(UTC) <= now:
                local_due += timedelta(days=7)
        candidate = local_due.astimezone(UTC)
        in_quiet, allowed_at = _quiet(settings, candidate)
        if in_quiet and allowed_at is not None:
            return allowed_at
        return candidate

    def next_scheduled(self, now: datetime | None = None) -> dict[str, object] | None:
        """Return the next upcoming scheduled outreach window from enabled channel settings.

        Prefers channels guaranteed to deliver (enabled `check_in`, plus enabled
        `push`/`digest` whenever a waiting reflection exists) over content-gated
        channels that would suppress with `nothing_due`.
        """
        current = (now or _utc_now()).astimezone(UTC)
        channels = self.settings()
        with self._connect() as connection:
            blocked = self._blocked_terms(connection)
            guaranteed: list[tuple[datetime, int, dict[str, object]]] = []
            fallback: list[tuple[datetime, int, dict[str, object]]] = []
            for settings in channels:
                channel = settings["channel"]
                if not settings["enabled"] or channel == GREETING:
                    continue
                topic = settings["topic"]
                if topic and _matches(topic, blocked):
                    continue
                due = self._next_scheduled_due(settings, current)
                if channel == CHECK_IN:
                    half = _half_period(settings)
                    existing = connection.execute(
                        "SELECT 1 FROM proactivity_jobs WHERE channel = ? "
                        "AND idempotency_key LIKE 'schedule:%' AND due_at BETWEEN ? AND ? LIMIT 1",
                        (CHECK_IN, _iso(due - half), _iso(due)),
                    ).fetchone()
                    if existing is not None:
                        step = timedelta(days=1 if settings["frequency"] == "daily" else 7)
                        due = self._next_scheduled_due(settings, due + timedelta(seconds=1))
                        if due <= current:
                            due = due + step
                entry: dict[str, object] = {
                    "channel": channel,
                    "due_at": _iso(due),
                    "topic": topic,
                    "about": _about(topic),
                    "scheduled": True,
                }
                priority = 0 if channel == CHECK_IN else 1
                if channel == CHECK_IN:
                    guaranteed.append((due, priority, entry))
                else:
                    live_statements, _ = self._live_insights(
                        connection,
                        blocked=blocked,
                        topic=topic,
                        now=current,
                        limit=1,
                    )
                    if live_statements:
                        guaranteed.append((due, priority, entry))
                    else:
                        fallback.append((due, priority, entry))
        pool = guaranteed or fallback
        if not pool:
            return None
        pool.sort(key=lambda item: (item[0], item[1]))
        return pool[0][2]

    def suppress_job(
        self, job_id: str, *, now: datetime | None = None
    ) -> OutreachJob | None:
        """Skip one upcoming job at the owner's request: pending/retry to suppressed.

        Atomic like `deliver`'s claim so a hand skip can never race the scheduler
        into cancelling an in-flight delivery. Returns `None` when the job is gone
        or already past skipping.
        """
        current = (now or _utc_now()).astimezone(UTC)
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE proactivity_jobs SET state = 'suppressed',
                        result_json = json_patch(COALESCE(result_json, '{}'), ?),
                        next_attempt_at = NULL, updated_at = ?
                    WHERE id = ? AND state IN ('pending','retry')
                    """,
                    (
                        _outcome({"reason": "skipped"}),
                        _iso(current),
                        job_id,
                    ),
                )
                if not cursor.rowcount:
                    return None
                finished = self.job_in_transaction(connection, job_id, current)
                assert finished is not None
        _record_job("suppressed", finished["channel"])
        _record_suppression("skipped", finished["channel"])
        _record_job("finalized", finished["channel"])
        return finished

    def suppressed_topics(self) -> list[str]:
        """Return topics the owner has muted from proactive outreach."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT topic FROM outreach_topic_suppressions ORDER BY topic"
            ).fetchall()
        return [str(row["topic"]) for row in rows]

    def _is_topic_suppressed(self, topic: str | None) -> bool:
        """Report whether this topic is muted from proactive outreach."""
        if not topic:
            return False
        return _matches(topic, self.suppressed_topics())

    def suppress_topic(self, topic: str, *, now: datetime | None = None) -> int:
        """Mute a proactive topic and retire its upcoming jobs.

        Records the topic so future scheduling skips it, cancels any pending or
        retrying job about it, and returns how many jobs the mute retired.
        """
        normalized = topic.strip()
        if not normalized:
            raise ValueError("topic is empty")
        current = (now or _utc_now()).astimezone(UTC)
        with self._connect() as connection:
            with connection:
                connection.execute(
                    "INSERT OR IGNORE INTO outreach_topic_suppressions "
                    "(topic, created_at) VALUES (?, ?)",
                    (normalized, _iso(current)),
                )
                derived.withdraw(connection, topic=normalized)
                pending_rows = connection.execute(
                    """
                    SELECT id, channel, topic FROM proactivity_jobs
                    WHERE state IN ('pending','retry') AND topic IS NOT NULL
                    """
                ).fetchall()
                cancelled = [
                    row
                    for row in pending_rows
                    if _matches(str(row["topic"]), [normalized])
                ]
                if cancelled:
                    cancelled_ids = [str(row["id"]) for row in cancelled]
                    placeholders = ",".join("?" for _ in cancelled_ids)
                    connection.execute(
                        f"""
                        UPDATE proactivity_jobs SET state = 'suppressed',
                            result_json = json_patch(COALESCE(result_json, '{{}}'), ?),
                            next_attempt_at = NULL, updated_at = ?
                        WHERE id IN ({placeholders})
                        """,
                        (
                            _outcome({"reason": "topic_suppressed"}),
                            _iso(current),
                            *cancelled_ids,
                        ),
                    )
        for row in cancelled:
            _record_job("suppressed", row["channel"])
            _record_suppression("topic_suppressed", row["channel"])
            _record_job("finalized", row["channel"])
        return len(cancelled)

    def unsuppress_topic(self, topic: str) -> bool:
        """Allow proactive outreach about a previously muted topic again.

        Removes any matching normalized entry from ``outreach_topic_suppressions``
        and returns whether at least one stored suppression was removed.
        """
        normalized = topic.strip()
        if not normalized:
            raise ValueError("topic is empty")
        target = normalized.casefold()
        with self._connect() as connection:
            with connection:
                rows = connection.execute(
                    "SELECT topic FROM outreach_topic_suppressions"
                ).fetchall()
                matched = [
                    str(row["topic"])
                    for row in rows
                    if str(row["topic"]).strip().casefold() == target
                ]
                if not matched:
                    return False
                placeholders = ",".join("?" for _ in matched)
                cursor = connection.execute(
                    f"DELETE FROM outreach_topic_suppressions WHERE topic IN ({placeholders})",
                    matched,
                )
                return cursor.rowcount > 0

    def mark_opened(
        self, job_id: str, *, now: datetime | None = None,
        allowed: Callable[[sqlite3.Connection], bool] | None = None,
    ) -> OutreachJob | None:
        """Record the first time a delivered contact was opened.

        The open signal is real: the service worker pings this when the owner
        taps the notification the push raised. A job that never went out has
        nothing to open (returns ``None``); a second tap keeps the first
        moment, so the ledger says when the contact first landed rather than
        overwriting it with the latest glance.
        """
        current = (now or _utc_now()).astimezone(UTC)
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if allowed and not allowed(connection):
                    return None
                row = connection.execute(
                    "SELECT * FROM proactivity_jobs WHERE id = ?", (job_id,)
                ).fetchone()
                if row is None:
                    return None
                job = self._job(row)
                if job["payload"].get("revoked"):
                    return None
                if job["channel"] == CHECK_IN and not self.in_app_messages(
                    job_id=job_id, transaction=connection, now=current,
                ):
                    return None
                # One device can have it while another is still retried.
                if job["state"] != "delivered" and not _notified(job["result"]):
                    return None
                cursor = connection.execute(
                    """
                    UPDATE proactivity_jobs SET opened_at = ?, updated_at = ?
                    WHERE id = ? AND opened_at IS NULL
                    """,
                    (_iso(current), _iso(current), job_id),
                )
                first_open = cursor.rowcount > 0
                opened = self.job_in_transaction(connection, job_id, current)
                assert opened is not None
        if first_open:
            _record_job("opened", opened["channel"])
        return opened

    @staticmethod
    def _blocked_terms(connection: sqlite3.Connection) -> list[str]:
        return [
            str(row[0])
            for row in connection.execute(
                "SELECT value FROM boundaries UNION SELECT topic FROM outreach_topic_suppressions"
            )
        ]

    def _authorized_topic(
        self, connection: sqlite3.Connection, job: OutreachJob, now: datetime,
    ) -> list[str] | None:
        settings = connection.execute(
            "SELECT * FROM proactivity_settings WHERE channel = ?", (job["channel"],)
        ).fetchone()
        if (
            not self._delivery_enabled
            or not settings["enabled"]
            or settings["topic"] != job["topic"]
            or _quiet(self._settings(settings), now)[0]
        ):
            return None
        blocked = self._blocked_terms(connection)
        return None if job["topic"] and _matches(job["topic"], blocked) else blocked

    def _live_insights(
        self,
        connection: sqlite3.Connection,
        *,
        blocked: Sequence[str],
        topic: str | None,
        now: datetime,
        include_shown_ids: Collection[str] = (),
        include_all_shown: bool = False,
        only_insight_ids: Collection[str] | None = None,
        include_confirmed: bool = False,
        limit: int | None = 5,
    ) -> tuple[dict[str, str], set[str]]:
        statements, rendered_ids, _, _ = self._live_insights_with_snapshots(
            connection,
            blocked=blocked,
            topic=topic,
            now=now,
            include_shown_ids=include_shown_ids,
            include_all_shown=include_all_shown,
            only_insight_ids=only_insight_ids,
            include_confirmed=include_confirmed,
            limit=limit,
        )
        return statements, rendered_ids

    @classmethod
    def reflection_allowed(
        cls, db: sqlite3.Connection, insight_id: str, *, delivery_text: str = "",
    ) -> bool:
        blocked = cls._blocked_terms(db)
        if delivery_text and _matches(delivery_text, blocked):
            return False
        live, _, _, _ = cls._live_insights_with_snapshots(
            db, blocked=blocked, topic=None, now=_utc_now(), include_all_shown=True,
            only_insight_ids=[insight_id], include_confirmed=True, manual=True,
        )
        return insight_id in live

    @staticmethod
    def _related_allowed(
        db: sqlite3.Connection, primary: int, note: Mapping[str, object], blocked: Sequence[str], now: datetime,
    ) -> bool:
        other = note.get("related_claim_id")
        if not isinstance(other, int):
            return True
        rows = db.execute(
            """SELECT n.statement, e.id, e.statement FROM nodes n JOIN edges e
               ON ((e.src=? AND e.dst=n.id) OR (e.dst=? AND e.src=n.id))
               WHERE n.id=? AND e.type=? AND n.never_initiate=0 AND coalesce(n.sensitivity,'normal')!='crisis'
                 AND n.status IN ('observation','proposed','confirmed')
                 AND e.status IN ('observation','proposed','confirmed')
                 AND (n.revalidation_due_at IS NULL OR n.revalidation_due_at>?)
                 AND (e.revalidation_due_at IS NULL OR e.revalidation_due_at>?)""",
            (primary, primary, other, note.get("related_edge_type"), _iso(now), _iso(now)),
        ).fetchall()
        if note.get("related_edge_id") is not None:
            rows = [r for r in rows if r[1] == note["related_edge_id"]]
        if not rows or _paused(db, "node", other, now):
            return False
        if any(_matches(r[0], blocked) for r in db.execute("SELECT alias FROM node_aliases WHERE node_id=?", (other,))):
            return False
        return all(not _paused(db, "edge", r[1], now) and not _matches(r[0], blocked)
                   and not _matches(r[2], blocked) for r in rows)

    @classmethod
    def _live_insights_with_snapshots(
        cls,
        connection: sqlite3.Connection,
        *,
        blocked: Sequence[str],
        topic: str | None,
        now: datetime,
        render_at: datetime | None = None,
        include_shown_ids: Collection[str] = (),
        include_all_shown: bool = False,
        only_insight_ids: Collection[str] | None = None,
        include_confirmed: bool = False,
        manual: bool = False,
        limit: int | None = 5,
    ) -> tuple[dict[str, str], set[str], dict[str, str], dict[str, str]]:
        """Return live, permission-authorized reflections from the current SQLite snapshot."""
        from therapy.knowledge.reflection_writer import (
            ReflectionPayload,
            is_positive_reflection,
            render_reflection,
        )

        if only_insight_ids is not None and not only_insight_ids:
            return {}, set(), {}, {}
        now_iso = _iso(now)
        state_clauses = [
            "p.state IN ('queued', 'delivered')",
            "(p.state = 'snoozed' AND p.snoozed_until <= ?)",
        ]
        params: list[object] = [now_iso]
        if manual:
            state_clauses.append("p.state='snoozed'")
        if include_all_shown:
            allowed_shown = "('shown', 'confirmed')" if include_confirmed else "('shown')"
            state_clauses.append(f"p.state IN {allowed_shown}")
        else:
            shown_list = sorted({str(iid) for iid in include_shown_ids if iid})
            if shown_list:
                placeholders = ",".join("?" for _ in shown_list)
                allowed_shown = "('shown', 'confirmed')" if include_confirmed else "('shown')"
                state_clauses.append(f"(p.state IN {allowed_shown} AND p.id IN ({placeholders}))")
                params.extend(shown_list)
        id_clause = ""
        if only_insight_ids is not None:
            only_list = sorted({str(iid) for iid in only_insight_ids if iid})
            if not only_list:
                return {}, set(), {}, {}
            placeholders = ",".join("?" for _ in only_list)
            id_clause = f"AND p.id IN ({placeholders})"
            params.extend(only_list)
        claim_statuses = "('proposed', 'confirmed')" if include_confirmed else "('proposed')"
        params.extend([now_iso, now_iso, now_iso, now_iso])
        rows = connection.execute(
            f"""
            SELECT p.id, p.statement_snapshot, p.note_payload_json, p.claim_kind,
                   n.id AS node_id, n.type AS node_type, e.type AS edge_type,
                   src.id AS src_id, src.statement AS src,
                   dst.id AS dst_id, dst.statement AS dst
            FROM pending_insights p
            LEFT JOIN nodes n ON p.claim_kind = 'node' AND n.id = p.claim_id
            LEFT JOIN edges e ON p.claim_kind = 'edge' AND e.id = p.claim_id
            LEFT JOIN nodes src ON src.id = e.src
            LEFT JOIN nodes dst ON dst.id = e.dst
            WHERE ({' OR '.join(state_clauses)})
              {id_clause}
              AND NOT EXISTS (SELECT 1 FROM pending_insights newer WHERE newer.claim_kind=p.claim_kind
                  AND newer.claim_id=p.claim_id AND newer.proposal_event_id>p.proposal_event_id)
              AND (
                (n.status IN {claim_statuses} AND n.never_initiate = 0
                 AND COALESCE(n.sensitivity, 'normal') != 'crisis'
                 AND n.statement = p.statement_snapshot
                 AND (n.revalidation_due_at IS NULL OR n.revalidation_due_at > ?))
                OR
                (e.status IN {claim_statuses} AND e.statement = p.statement_snapshot
                 AND (e.revalidation_due_at IS NULL OR e.revalidation_due_at > ?)
                 AND src.status IN ('observation','proposed','confirmed')
                 AND dst.status IN ('observation','proposed','confirmed')
                 AND src.never_initiate = 0 AND dst.never_initiate = 0
                 AND COALESCE(src.sensitivity, 'normal') != 'crisis'
                 AND COALESCE(dst.sensitivity, 'normal') != 'crisis'
                 AND (src.revalidation_due_at IS NULL OR src.revalidation_due_at > ?)
                 AND (dst.revalidation_due_at IS NULL OR dst.revalidation_due_at > ?))
              )
            ORDER BY p.proposed_at, p.id
            """,
            tuple(params),
        ).fetchall()

        aliases_by_node: dict[int, list[str]] = {}
        if blocked and rows:
            candidate_node_ids = sorted(
                {
                    int(row[col])
                    for row in rows
                    for col in ("node_id", "src_id", "dst_id")
                    if row[col] is not None
                }
            )
            if candidate_node_ids:
                placeholders = ",".join("?" for _ in candidate_node_ids)
                for alias_row in connection.execute(
                    f"SELECT node_id, alias FROM node_aliases WHERE node_id IN ({placeholders})",
                    tuple(candidate_node_ids),
                ).fetchall():
                    aliases_by_node.setdefault(int(alias_row["node_id"]), []).append(
                        str(alias_row["alias"])
                    )

        def _row_priority(row: sqlite3.Row) -> int:
            raw_payload = row["note_payload_json"]
            if isinstance(raw_payload, str) and raw_payload.strip():
                try:
                    loaded = cast(object, json.loads(raw_payload))
                    if isinstance(loaded, dict) and cast(dict[str, object], loaded).get("priority_kind") == "positive":
                        return 0
                except json.JSONDecodeError:
                    pass
            if row["claim_kind"] == "node" and is_positive_reflection(str(row["node_type"] or "")):
                return 0
            if row["claim_kind"] == "edge" and is_positive_reflection("", str(row["edge_type"] or "")):
                return 0
            return 1

        ordered_rows = sorted(rows, key=_row_priority)
        statements: dict[str, str] = {}
        rendered_ids: set[str] = set()
        snapshots: dict[str, str] = {}
        rendered_at_time: dict[str, str] = {}
        for row in ordered_rows:
            if any(_paused(connection, "node", row[col], now)
                   for col in ("src_id", "dst_id") if row[col] is not None):
                continue
            check_texts: list[object] = [row["statement_snapshot"], row["src"], row["dst"]]
            for col in ("node_id", "src_id", "dst_id"):
                if row[col] is not None:
                    check_texts.extend(aliases_by_node.get(int(row[col]), ()))
            if any(_matches(str(text), blocked) for text in check_texts if text):
                continue
            if topic and not boundary_matches(topic, str(row["statement_snapshot"])):
                continue
            raw_payload = row["note_payload_json"]
            rendered: str | None = None
            rendered_orig: str | None = None
            if isinstance(raw_payload, str) and raw_payload.strip():
                try:
                    loaded = json.loads(raw_payload)
                    if isinstance(loaded, dict):
                        payload_obj = cast(ReflectionPayload, loaded)
                        if any(_matches(part, blocked) for part in derived.strings(payload_obj)):
                            continue
                        if row["node_id"] and not cls._related_allowed(
                            connection, row["node_id"], payload_obj, blocked, now,
                        ):
                            continue
                        rendered = render_reflection(payload_obj, now=now)
                        if render_at is not None:
                            rendered_orig = render_reflection(payload_obj, now=render_at)
                except json.JSONDecodeError:
                    rendered = None
                    rendered_orig = None
            iid = str(row["id"])
            snap = str(row["statement_snapshot"])
            if rendered:
                if _matches(rendered, blocked):
                    continue
                if rendered_orig and _matches(rendered_orig, blocked):
                    continue
                statements[iid] = rendered
                rendered_ids.add(iid)
                snapshots[iid] = snap
                if rendered_orig:
                    rendered_at_time[iid] = rendered_orig
            else:
                statements[iid] = snap
                snapshots[iid] = snap
            if limit is not None and (topic or len(statements) == limit):
                break
        return statements, rendered_ids, snapshots, rendered_at_time

    def _live_content(
        self,
        connection: sqlite3.Connection,
        job: OutreachJob,
        now: datetime,
        readings: list[ReadingSuggestion],
        *,
        include_shown_ids: Collection[str] = (),
        only_insight_ids: Collection[str] | None = None,
    ) -> tuple[dict[str, str], list[ReadingSuggestion], set[str]]:
        """Read permissions and content from the same snapshot as the local write or push admission."""
        blocked = self._authorized_topic(connection, job, now)
        if blocked is None:
            return {}, [], set()
        topic = job["topic"]
        statements, rendered_ids = self._live_insights(
            connection,
            blocked=blocked,
            topic=topic,
            now=now,
            include_shown_ids=include_shown_ids,
            only_insight_ids=only_insight_ids,
            limit=None if only_insight_ids is not None else 5,
        )
        current = (
            [
                reading
                for reading in ResearchKB.current_readings(connection, readings)
                if not any(
                    _matches(text, blocked)
                    for text in (
                        reading["pattern_statement"],
                        reading["text"],
                        reading["citation"],
                        reading["source_ref"],
                    )
                )
            ]
            if readings and not topic
            else []
        )
        return statements, current, rendered_ids

    @staticmethod
    def _never_store_terms(connection: sqlite3.Connection) -> list[str]:
        return [
            str(row[0])
            for row in connection.execute(
                "SELECT value FROM boundaries WHERE kind = 'never_store'"
            )
        ]

    def _in_app_message_allowed(
        self,
        connection: sqlite3.Connection,
        *,
        channel: str | None = None,
        job_id: str | None = None,
        insight_id: str | None,
        topic: str | None,
        grounding: str | None,
        message: str,
        blocked: Sequence[str],
        never_store: Sequence[str],
        notified: bool,
        include_confirmed: bool = False,
        now: datetime,
    ) -> bool:
        """Check whether a queued in-app outreach card still respects live permissions and boundaries."""
        if job_id:
            job = connection.execute("SELECT payload_json FROM proactivity_jobs WHERE id=?", (job_id,)).fetchone()
            if not job:
                return False
            stored = json.loads(job[0])
            if stored.get("revoked"):
                return False
            if channel == CHECK_IN and not insight_id and not _about(topic):
                if "source" in stored:
                    return self._bound_phrase(self.data_dir, connection, stored, blocked, now) is not None
                if _unbound_personal(topic, message, stored):
                    return False
        if insight_id:
            if topic and _matches(topic, blocked):
                return False
            live, _ = self._live_insights(
                connection,
                blocked=blocked,
                topic=topic,
                now=now,
                include_shown_ids=(insight_id,),
                only_insight_ids=(insight_id,),
                include_confirmed=include_confirmed,
                limit=None,
            )
            return insight_id in live
        if channel == DIGEST and job_id is not None:
            digest_row = connection.execute(
                "SELECT content, insight_ids_json, created_at FROM digests WHERE job_id = ? ORDER BY rowid DESC LIMIT 1",
                (job_id,),
            ).fetchone()
            if digest_row is None:
                return False
            filtered_content, _ = self._live_digest_content(
                connection,
                content=str(digest_row["content"] or ""),
                insight_ids_json=digest_row["insight_ids_json"],
                topic=topic,
                blocked=blocked,
                now=now,
                created_at=digest_row["created_at"],
            )
            return filtered_content is not None
        # Memory/session-grounded check-ins are NEVER exempted from topic mutes or boundaries.
        if grounding:
            if topic and _matches(topic, blocked):
                return False
            if _matches(grounding, blocked):
                return False
            if message and _matches(message, blocked):
                return False
            return True
        active_terms = never_store if notified else blocked
        if topic and _matches(topic, active_terms):
            return False
        if message and _matches(message, active_terms):
            return False
        return True

    def _subscriptions(self) -> list[tuple[str, dict[str, object]]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, endpoint, p256dh, auth FROM push_subscriptions WHERE active = 1"
            ).fetchall()
        return [
            (
                str(row["id"]),
                {
                    "endpoint": row["endpoint"],
                    "keys": {"p256dh": row["p256dh"], "auth": row["auth"]},
                },
            )
            for row in rows
        ]

    def subscribe(self, endpoint: str, p256dh: str, auth: str) -> str:
        """Upsert one browser subscription without logging its secret values."""
        subscription_id = hashlib.sha256(endpoint.encode()).hexdigest()
        now = _iso(_utc_now())
        with self._connect() as connection:
            with connection:
                existed = connection.execute(
                    "SELECT 1 FROM push_subscriptions WHERE endpoint = ?", (endpoint,)
                ).fetchone()
                connection.execute(
                    """
                    INSERT INTO push_subscriptions (
                        id, endpoint, p256dh, auth, active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(endpoint) DO UPDATE SET p256dh = excluded.p256dh,
                        auth = excluded.auth, active = 1, updated_at = excluded.updated_at
                    """,
                    (subscription_id, endpoint, p256dh, auth, now, now),
                )
        from therapy.observability.telemetry import record_metric

        record_metric(
            "therapy_webpush_subscription_events_total",
            1,
            {"event": "refreshed" if existed is not None else "created"},
        )
        _record_active_subscriptions(len(self._subscriptions()))
        return subscription_id

    def unsubscribe(self, subscription_id: str) -> bool:
        """Deactivate a local browser push subscription."""
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    "UPDATE push_subscriptions SET active = 0, updated_at = ? WHERE id = ?",
                    (_iso(_utc_now()), subscription_id),
                )
        deactivated = cursor.rowcount > 0
        if deactivated:
            from therapy.observability.telemetry import record_metric

            record_metric(
                "therapy_webpush_subscription_events_total",
                1,
                {"event": "invalidated"},
            )
            _record_active_subscriptions(len(self._subscriptions()))
        return deactivated

    def send_test_push(
        self, subscription_id: str
    ) -> Literal["sent", "not_found", "expired"]:
        """Send one high-urgency content-free test push to one active subscription.

        Prunes the subscription and returns ``"expired"`` when the push service
        rejects it with 404 or 410. Re-raises transient delivery failures so the
        caller can report 502 without deactivating a healthy subscription.
        """
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT endpoint, p256dh, auth
                FROM push_subscriptions
                WHERE id = ? AND active = 1
                """,
                (subscription_id,),
            ).fetchone()
        if row is None:
            return "not_found"
        subscription: dict[str, object] = {
            "endpoint": row["endpoint"],
            "keys": {"p256dh": row["p256dh"], "auth": row["auth"]},
        }
        try:
            self.push_sender(
                subscription,
                push_test_payload(),
                urgency="high",
                ttl=120,
            )
        except Exception as exc:
            response = getattr(exc, "response", None)
            if response is not None and getattr(response, "status_code", None) in {
                404,
                410,
            }:
                self.unsubscribe(subscription_id)
                return "expired"
            raise
        return "sent"

    def notify_answer_ready(self, session_id: str) -> int:
        """Tell the owner an answer they are not present for is now waiting.

        Unlike a scheduled job this is not a contact the owner opted into on a
        timetable — it is the reply to something they asked seconds ago, so a
        device with no subscription is an owner who cannot be reached rather
        than a misconfiguration worth raising: the answer is already stored and
        will be there when they open the app. `high` urgency because they are
        waiting; the default would let a push service batch this behind its own
        power saving, and minutes of that is the field symptom itself.
        """
        return self._deliver_to_devices(answer_payload(session_id), urgency="high")

    def _send_push(
        self,
        job: OutreachJob,
        now: datetime,
        *,
        digest: dict[str, str] | None = None,
        readings: list[ReadingSuggestion] | None = None,
    ) -> int:
        def admitted(subscription_id: str | None) -> bool:
            check_at = self._current_admission_now(now)
            with self._connect() as connection, connection:
                connection.execute("BEGIN")
                if not self._subscribed(connection, subscription_id):
                    return False
                settings = self._settings(
                    connection.execute(
                        "SELECT * FROM proactivity_settings WHERE channel = 'push'"
                    ).fetchone()
                )
                if (
                    not settings["enabled"]
                    or (settings["topic"] and settings["topic"] != job["topic"])
                    or _quiet(settings, check_at)[0]
                ):
                    return False
                if digest is not None:
                    statements, current, _ = self._live_content(
                        connection,
                        job,
                        check_at,
                        readings or [],
                        include_shown_ids=tuple(digest),
                        only_insight_ids=tuple(digest),
                    )
                    return bool(current or (statements.items() & digest.items()))
                statements, _, _ = self._live_content(
                    connection, job, check_at, readings or []
                )
                return bool(statements)

        return self._deliver_to_devices(digest_payload(job["id"]), admitted=admitted)

    @staticmethod
    def _subscribed(connection: sqlite3.Connection, subscription_id: str | None) -> bool:
        return (
            subscription_id is None
            or connection.execute(
                "SELECT 1 FROM push_subscriptions WHERE id = ? AND active = 1",
                (subscription_id,),
            ).fetchone()
            is not None
        )

    def _send_check_in(self, job: OutreachJob, now: datetime, reached: list[str]) -> None:
        """Notify every device not yet in `reached`, adding each one that accepts.

        The consent is the check-in card plus the device's own permission. The
        push channel is another card and has no say here.
        """

        def admitted(subscription_id: str | None) -> bool:
            if subscription_id in reached:
                return False
            check_at = self._current_admission_now(now)
            with self._connect() as connection, connection:
                connection.execute("BEGIN")
                return (
                    self._subscribed(connection, subscription_id)
                    and self._authorized_topic(connection, job, check_at) is not None
                    and bool(self.in_app_messages(job_id=job["id"], transaction=connection, now=check_at))
                    and connection.execute(
                        "SELECT 1 FROM in_app_messages WHERE job_id = ? "
                        "AND seen_at IS NULL AND disposition IS NULL", (job["id"],),
                    ).fetchone() is not None
                )

        def accepted(subscription_id: str) -> None:
            reached.append(subscription_id)
            with self._connect() as connection, connection:
                connection.execute(
                    "UPDATE proactivity_jobs SET result_json = ?, "
                    "delivered_at = COALESCE(delivered_at, ?) WHERE id = ?",
                    (
                        json.dumps({"push_subscriptions": len(reached), "devices": reached}),
                        _iso(now),
                        job["id"],
                    ),
                )

        self._deliver_to_devices(
            check_in_payload(job["id"]),
            # The person chose this minute; `normal` lets a sleeping phone sit on it.
            urgency="high",
            ttl=_check_in_ttl(self.channel_settings(CHECK_IN), now),
            admitted=admitted,
            accepted=accepted,
        )

    def _deliver_to_devices(
        self,
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = _WEBPUSH_TTL_SECONDS,
        admitted: Callable[[str | None], bool] | None = None,
        accepted: Callable[[str], None] | None = None,
    ) -> int:
        """Put one payload on every active subscription, pruning dead endpoints.

        Every device is tried even after one refuses. Failing where the first
        refusal happened meant a subscription the push service had given up on —
        a retired laptop, an uninstalled app — silenced every device listed after
        it, and subscriptions come back oldest first, which is exactly where a
        retired one sits. The failure is still reported, but only when nothing
        landed anywhere: a send that reached the owner's phone did reach the
        owner, and re-running it would duplicate the notification on the device
        that already has it. A caller that records who `accepted` can skip those
        next time, so it also hears of a device still worth retrying.
        """
        subscriptions = self._subscriptions()
        sent = 0
        unsettled = False
        refusal: Exception | None = None
        if not subscriptions and admitted is not None and admitted(None):
            raise RuntimeError(
                "push enabled but no browser subscription could be reached"
            )
        for subscription_id, subscription in subscriptions:
            if admitted is not None and not admitted(subscription_id):
                continue
            try:
                self.push_sender(subscription, payload, urgency=urgency, ttl=ttl)
                sent += 1
            except Exception as exc:
                response = getattr(exc, "response", None)
                if response is not None and getattr(response, "status_code", None) in {
                    404,
                    410,
                }:
                    self.unsubscribe(subscription_id)
                else:
                    unsettled = accepted is not None
                if refusal is None:
                    refusal = exc
                continue
            if accepted is not None:
                accepted(subscription_id)
        if refusal is not None and (sent == 0 or unsettled):
            raise refusal
        return sent

    @staticmethod
    def _local_message(
        connection: sqlite3.Connection,
        job: OutreachJob,
        message: str,
        *,
        insight_id: str | None = None,
    ) -> None:
        connection.execute(
            """
            INSERT OR IGNORE INTO in_app_messages (
                id, job_id, channel, message, state, created_at, insight_id
            ) VALUES (?, ?, ?, ?, 'queued', ?, ?)
            """,
            (uuid4().hex, job["id"], job["channel"], message, _iso(_utc_now()), insight_id),
        )

    @staticmethod
    def _digest(
        connection: sqlite3.Connection,
        job: OutreachJob,
        statements: list[str],
        now: datetime,
        readings: list[ReadingSuggestion],
        *,
        insight_ids: tuple[str, ...] | list[str] = (),
    ) -> None:
        period_end = now.date()
        period = str(job["payload"].get("period", ""))
        days = 1 if period.count("-") == 2 else 7
        period_start = period_end - timedelta(days=days)
        lines = ["Reflection digest"] + [
            f"• {_single_digest_line(statement)}" for statement in statements
        ]
        if readings:
            lines += ["", "Suggested reading"]
            lines += [
                f"• {_single_digest_line(f'{reading['citation']}, {reading['source_ref']}')}"
                for reading in readings
            ]
        content = "\n".join(lines)
        connection.execute(
            """
            INSERT OR IGNORE INTO digests (
                id, job_id, period_start, period_end, content, state, created_at, insight_ids_json
            ) VALUES (?, ?, ?, ?, ?, 'unread', ?, ?)
            """,
            (
                uuid4().hex,
                job["id"],
                period_start.isoformat(),
                period_end.isoformat(),
                content,
                _iso(now),
                json.dumps(list(insight_ids), separators=(",", ":")) if insight_ids else None,
            ),
        )

    @staticmethod
    def _source(
        data_dir: Path, db: sqlite3.Connection, kind: str, key: object, blocked: Sequence[str], now: datetime,
        *, tombstone_key: bytes | None = None,
    ) -> tuple[str, dict[str, object]] | None:
        """Resolve original source values on this snapshot. Rotation and recency apply at selection only."""
        if kind == "memory" and isinstance(key, int):
            row = db.execute(
                """SELECT statement, first_seen, type FROM nodes n WHERE id=?
                   AND status IN ('observation','confirmed') AND never_initiate=0
                   AND coalesce(sensitivity,'normal')!='crisis'
                   AND (revalidation_due_at IS NULL OR revalidation_due_at>?)""", (key, _iso(now)),
            ).fetchone()
            if not row or _paused(db, "node", key, now):
                return None
            if any(status == "rejected" or _paused(db, "edge", edge_id, now)
                   for edge_id, status in db.execute("SELECT id,status FROM edges WHERE src=? OR dst=?", (key, key))):
                return None
            aliases = [r[0] for r in db.execute("SELECT alias FROM node_aliases WHERE node_id=?", (key,))]
            evidence = db.execute(
                "SELECT id,source_session_id FROM claim_evidence WHERE claim_kind='node' "
                "AND claim_id=? AND source_state='active' ORDER BY id", (key,),
            ).fetchall()
            if not evidence or any(_matches(alias, blocked) for alias in aliases):
                return None
            phrase = _format_memory_phrase(row["statement"])
            identity = [*row, *(tuple(e) for e in evidence)]
        elif kind == "session" and isinstance(key, str):
            row = db.execute(
                """SELECT title, started_at, recap, summary FROM sessions s WHERE id=?
                   AND title_source='auto' AND summary IS NOT NULL AND trim(title)!=''
                   AND NOT EXISTS (SELECT 1 FROM session_deletions WHERE id=s.id)
                   AND NOT EXISTS (SELECT 1 FROM crisis_arcs WHERE session_id=s.id)""", (key,),
            ).fetchone()
            if not row or key in UserModel.withdrawn_sources(
                data_dir, db, _iso(now), outreach=True, key=tombstone_key,
            )[1]:
                return None
            if any(_matches(str(part), blocked) for part in row[2:] if part):
                return None
            if blocked and any(_matches(r[0], blocked) for r in db.execute(
                """SELECT n.statement FROM claim_evidence c JOIN nodes n ON c.claim_kind='node' AND c.claim_id=n.id
                   WHERE c.source_session_id=?
                   UNION SELECT a.alias FROM claim_evidence c JOIN node_aliases a
                       ON c.claim_kind='node' AND c.claim_id=a.node_id WHERE c.source_session_id=?
                   UNION SELECT e.statement FROM claim_evidence c JOIN edges e
                       ON c.claim_kind='edge' AND c.claim_id=e.id WHERE c.source_session_id=?""", (key, key, key),
            )):
                return None
            phrase = _clip_phrase(row["title"], limit=120)
            identity = list(row)
        else:
            return None
        if not phrase or _matches(phrase, blocked) or _matches(row[0], blocked):
            return None
        version = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
        return phrase, {"kind": kind, "id": key, "version": version}

    @classmethod
    def _bound_phrase(
        cls, data_dir: Path, db: sqlite3.Connection, payload: Mapping[str, object], blocked: Sequence[str], now: datetime,
        *, tombstone_key: bytes | None = None,
    ) -> str | None:
        binding = payload.get("source")
        if not isinstance(binding, dict):
            return None
        source = cast(dict[str, object], binding)
        resolved = cls._source(
            data_dir, db, str(source.get("kind")), source.get("id"), blocked, now, tombstone_key=tombstone_key,
        )
        return resolved[0] if resolved and resolved[1] == source else None

    def _grounded_check_in_context(
        self,
        connection: sqlite3.Connection,
        blocked: list[str],
        now: datetime,
    ) -> tuple[str, dict[str, object]] | None:
        """Rotate within the strongest available source, preferring active memory."""
        from therapy.knowledge.crisis import active_account_id, recent_crisis_moments

        recent_rows = connection.execute(
            """
            SELECT j.payload_json,
                   (SELECT m.message FROM in_app_messages m
                    WHERE m.job_id = j.id ORDER BY m.rowid DESC LIMIT 1) AS msg
            FROM proactivity_jobs j
            WHERE j.channel = ? AND j.state = 'delivered'
            ORDER BY j.delivered_at DESC, j.rowid DESC
            LIMIT 5
            """,
            (CHECK_IN,),
        ).fetchall()
        recent_phrases: set[str] = set()
        for r in recent_rows:
            g = _extract_grounding(r["payload_json"])
            if g is not None:
                recent_phrases.add(g.casefold())
            raw_msg = r["msg"]
            if isinstance(raw_msg, str) and raw_msg.strip():
                recent_phrases.add(raw_msg.strip().casefold())

        # Exclude crisis sessions from routine check-in grounding.
        crisis_sessions: set[str] = set()
        since_iso = (now - timedelta(days=365)).isoformat()
        try:
            for arc in self.model.recent_crisis_arcs(since_iso=since_iso):
                sid = str(arc.get("session_id") or "")
                if sid:
                    crisis_sessions.add(sid)
        except Exception:
            pass
        try:
            acct = active_account_id(self.data_dir)
            for moment in recent_crisis_moments(acct, since_iso):
                if moment.session_id:
                    crisis_sessions.add(str(moment.session_id))
        except Exception:
            pass

        node_rows = connection.execute(
            """
            SELECT id, statement, status, type
            FROM nodes
            WHERE status IN ('confirmed', 'observation')
              AND type IN ('goal', 'thread', 'pattern')
              AND last_seen >= :cutoff
              AND never_initiate = 0
              AND COALESCE(sensitivity, 'normal') != 'crisis'
              AND (revalidation_due_at IS NULL OR revalidation_due_at > :now)
            ORDER BY
              CASE status WHEN 'confirmed' THEN 0 ELSE 1 END,
              CASE type
                WHEN 'goal' THEN 0
                WHEN 'thread' THEN 1
                WHEN 'pattern' THEN 2
                ELSE 5
              END,
              last_seen DESC, id DESC
            LIMIT 25
            """,
            {"now": _iso(now), "cutoff": _iso(now - timedelta(days=14))},
        ).fetchall()
        node_candidates: list[tuple[str, dict[str, object]]] = []
        seen_node_phrases: set[str] = set()
        for row in node_rows:
            raw_stmt = str(row["statement"] or "")
            if not raw_stmt.strip() or _matches(raw_stmt, blocked):
                continue
            phrase = _format_memory_phrase(raw_stmt)
            if not phrase or _matches(phrase, blocked):
                continue
            key = phrase.casefold()
            if key in seen_node_phrases:
                continue
            seen_node_phrases.add(key)
            candidate = self._source(self.data_dir, connection, "memory", row["id"], blocked, now)
            if candidate:
                node_candidates.append(candidate)

        for phrase, binding in node_candidates:
            if phrase.casefold() not in recent_phrases:
                return phrase, binding
        if node_candidates:
            return node_candidates[0]

        session_candidates: list[tuple[str, dict[str, object]]] = []
        seen_session_phrases: set[str] = set()
        try:
            session_rows = connection.execute(
                """
                SELECT s.id, s.title, s.recap, s.summary,
                       (SELECT t.text FROM turns t WHERE t.session_id = s.id AND t.role = 'user'
                        ORDER BY t.id LIMIT 1) AS first_text
                FROM sessions s
                WHERE s.id NOT IN (SELECT id FROM session_deletions)
                  AND s.summary IS NOT NULL AND s.title_source = 'auto'
                  AND COALESCE(s.ended_at, s.started_at) >= ?
                  AND (SELECT COUNT(*) FROM turns t
                       WHERE t.session_id = s.id AND t.role = 'user') >= 3
                  AND trim(COALESCE(s.title, '')) != ''
                ORDER BY COALESCE(s.ended_at, s.started_at) DESC, s.rowid DESC
                LIMIT 20
                """, (_iso(now - timedelta(days=7)),)
            ).fetchall()
        except sqlite3.OperationalError:
            session_rows = []

        for row in session_rows:
            if str(row["id"]) in crisis_sessions:
                continue
            raw = " ".join(str(row["title"]).split())
            opening = " ".join(str(row["first_text"]).split()).casefold()
            if (
                not _about(raw) or "?" in raw or "¿" in raw
                or opening.startswith(raw.casefold().rstrip(".…"))
                or re.search(
                    r"^(?:hey|hi|hello|hola|olá|oi|buen[ao]s?|bom dia|boa (?:tarde|noite))\b"
                    r"|\b(?:tests?|testing|testes?|testando|prueba[s]?|probando|"
                    r"microphone|micrófono|microfone|thera[ -]?py app|voice check|audio check|"
                    r"how (?:this|the) app works|c[oó]mo funciona (?:la|o|el) (?:app|aplicaci[oó]n|aplicativo)|"
                    r"can you hear me|me (?:escuchas|oyes)|consegue me ouvir)\b",
                    raw, re.IGNORECASE,
                )
            ):
                continue
            title = _clip_phrase(raw, limit=120)
            if not title:
                continue
            check_texts = [title, row["recap"], row["summary"]]
            if any(_matches(str(text), blocked) for text in check_texts if text):
                continue
            key = title.casefold()
            if key in seen_session_phrases:
                continue
            seen_session_phrases.add(key)
            candidate = self._source(self.data_dir, connection, "session", row["id"], blocked, now)
            if candidate:
                session_candidates.append(candidate)

        for phrase, binding in session_candidates:
            if phrase.casefold() not in recent_phrases:
                return phrase, binding
        if session_candidates:
            return session_candidates[0]

        return None

    def _deliver_content(self, job: OutreachJob, now: datetime) -> dict[str, object]:
        from therapy.knowledge.crisis import active_account_id, reflections_on_hold
        from therapy.knowledge.insight import InsightService
        from therapy.memory.store import MemoryStore

        if job["channel"] == CHECK_IN:
            insight_id: str | None = None
            if job["about"]:
                message = f"A gentle check-in about {job['about']} is here whenever useful."
                with self._connect() as connection, connection:
                    connection.execute("BEGIN IMMEDIATE")
                    if self._authorized_topic(connection, job, now) is None:
                        return {"suppressed": "nothing_due"}
                    connection.execute(
                        "UPDATE in_app_messages SET message = ?, insight_id = NULL "
                        "WHERE job_id = ? AND state = 'queued' AND disposition IS NULL",
                        (message, job["id"]),
                    )
                    self._local_message(connection, job, message)
            else:
                if reflections_on_hold(
                    self.model,
                    MemoryStore(self.data_dir),
                    account_id=active_account_id(self.data_dir),
                    now=now,
                ):
                    return {"suppressed": "crisis_hold"}
                insight_service = InsightService(self.model)
                insight_service.sync_proposals()
                insight_service.ensure_reflection_payloads()
                with self._connect() as connection, connection:
                    connection.execute("BEGIN IMMEDIATE")
                    blocked = self._authorized_topic(connection, job, now)
                    if blocked is None:
                        return {"suppressed": "nothing_due"}
                    existing_msg = connection.execute(
                        "SELECT id, message, state, insight_id, disposition FROM in_app_messages "
                        "WHERE job_id = ? ORDER BY rowid DESC LIMIT 1",
                        (job["id"],),
                    ).fetchone()
                    if (existing_msg is not None and existing_msg["state"] == "queued"
                            and existing_msg["disposition"] is None):
                        still_live = self._in_app_message_allowed(
                            connection,
                            channel=job["channel"],
                            job_id=job["id"],
                            insight_id=str(existing_msg["insight_id"]) if existing_msg["insight_id"] else None,
                            topic=job["topic"],
                            grounding=_extract_grounding(job["payload"]),
                            message=str(existing_msg["message"] or ""),
                            blocked=blocked,
                            never_store=self._never_store_terms(connection),
                            notified=_notified(job["result"]),
                            now=now,
                        )
                        if not still_live:
                            if _notified(job["result"]) or job["opened_at"]:
                                return {"suppressed": "source_withdrawn"}
                            connection.execute(
                                "DELETE FROM in_app_messages WHERE id = ?",
                                (existing_msg["id"],),
                            )
                            connection.execute(
                                "UPDATE proactivity_jobs "
                                "SET payload_json = json_remove(COALESCE(payload_json, '{}'), '$.grounding', '$.grounding_source', '$.source', '$.revoked') "
                                "WHERE id = ?",
                                (job["id"],),
                            )
                            existing_msg = None
                    if existing_msg is None:
                        statements, _, _ = self._live_content(
                            connection, job, now, []
                        )
                        if statements:
                            insight_id, first_text = next(iter(statements.items()))
                            self._local_message(
                                connection,
                                job,
                                first_text,
                                insight_id=insight_id,
                            )
                            stamp = _iso(now)
                            connection.execute(
                                """
                                UPDATE pending_insights
                                SET state = 'shown',
                                    delivered_at = COALESCE(delivered_at, ?),
                                    snoozed_until = NULL,
                                    updated_at = ?
                                WHERE id = ? AND state IN ('queued', 'delivered', 'snoozed')
                                """,
                                (stamp, stamp, insight_id),
                            )
                        else:
                            grounded = self._grounded_check_in_context(
                                connection, blocked, now
                            )
                            if grounded is not None:
                                phrase, source = grounded
                                self._local_message(connection, job, phrase)
                                patch = json.dumps(
                                    {"source": source},
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                )
                                connection.execute(
                                    "UPDATE proactivity_jobs "
                                    "SET payload_json = json_patch(COALESCE(payload_json, '{}'), ?) "
                                    "WHERE id = ?",
                                    (patch, job["id"]),
                                )
                            else:
                                # Empty memory / all blocked: still deliver warm fallback without boilerplate.
                                self._local_message(connection, job, "")
            # An hour after it was due, the server's own delay has cost the moment.
            ready_at = _parse_datetime(job["next_attempt_at"] or job["due_at"])
            on_time = now - ready_at <= timedelta(seconds=_WEBPUSH_TTL_SECONDS)
            devices = (job["result"] or {}).get("devices")
            reached = cast(list[str], devices) if isinstance(devices, list) else []
            with self._connect() as connection:
                seen_row = connection.execute(
                    "SELECT 1 FROM in_app_messages WHERE job_id = ? AND (seen_at IS NOT NULL OR disposition IS NOT NULL) LIMIT 1",
                    (job["id"],),
                ).fetchone()
            already_seen = seen_row is not None
            if on_time and not job["opened_at"] and not already_seen and self._subscriptions():
                self._send_check_in(job, now, reached)
            return {"in_app": 1, "push_subscriptions": len(reached), "devices": reached}

        if reflections_on_hold(
            self.model,
            MemoryStore(self.data_dir),
            account_id=active_account_id(self.data_dir),
            now=now,
        ):
            return {"suppressed": "crisis_hold"}
        insight_service = InsightService(self.model)
        insight_service.sync_proposals()
        insight_service.ensure_reflection_payloads()
        if job["channel"] == PUSH:
            sent = self._send_push(job, now)
            return (
                {"push_subscriptions": sent} if sent else {"suppressed": "nothing_due"}
            )

        readings: list[ReadingSuggestion] = []
        if (
            job["channel"] != GREETING
            and not job["topic"]
            and str(job["payload"].get("period", "")).count("-") != 2
        ):
            try:
                readings = ResearchKB(self.data_dir).suggest_readings(self.model)
            except Exception as exc:
                emit_event(
                    "proactivity.readings_failed",
                    severity=logging.WARNING,
                    component="proactivity",
                    operation="digest",
                    outcome="error",
                    error_type=type(exc).__name__,
                )
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            statements, readings, rendered_ids = self._live_content(connection, job, now, readings)
            if not statements and not readings:
                return {"suppressed": "nothing_due"}
            if job["channel"] == GREETING:
                first_id, first_text = next(iter(statements.items()))
                is_rendered = first_id in rendered_ids
                self._local_message(
                    connection,
                    job,
                    first_text if is_rendered else f"{_GREETING_LEAD}{first_text}",
                    insight_id=first_id,
                )
                if is_rendered:
                    stamp = _iso(now)
                    connection.execute(
                        """
                        UPDATE pending_insights
                        SET state = 'shown',
                            delivered_at = COALESCE(delivered_at, ?),
                            snoozed_until = NULL,
                            updated_at = ?
                        WHERE id = ? AND state IN ('queued', 'delivered', 'snoozed')
                        """,
                        (stamp, stamp, first_id),
                    )
                else:
                    # Wake an expired snooze that just became eligible so subsequent
                    # live reads do not re-hide it under an earlier wall clock while
                    # still honoring any new snooze applied after delivery.
                    stamp = _iso(now)
                    connection.execute(
                        """
                        UPDATE pending_insights
                        SET state = 'delivered',
                            delivered_at = COALESCE(delivered_at, ?),
                            snoozed_until = NULL,
                            updated_at = ?
                        WHERE id = ? AND state = 'snoozed' AND snoozed_until <= ?
                        """,
                        (stamp, stamp, first_id, stamp),
                    )
                return {"in_app": 1}

            self._digest(
                connection,
                job,
                list(statements.values()),
                now,
                readings,
                insight_ids=list(statements.keys()),
            )
            shown_ids = [iid for iid in statements if iid in rendered_ids]
            woken_ids = [iid for iid in statements if iid not in rendered_ids]
            if shown_ids or woken_ids:
                stamp = _iso(now)
                if shown_ids:
                    connection.executemany(
                        """
                        UPDATE pending_insights
                        SET state = 'shown',
                            delivered_at = COALESCE(delivered_at, ?),
                            snoozed_until = NULL,
                            updated_at = ?
                        WHERE id = ? AND state IN ('queued', 'delivered', 'snoozed')
                        """,
                        [(stamp, stamp, iid) for iid in shown_ids],
                    )
                if woken_ids:
                    connection.executemany(
                        """
                        UPDATE pending_insights
                        SET state = 'delivered',
                            delivered_at = COALESCE(delivered_at, ?),
                            snoozed_until = NULL,
                            updated_at = ?
                        WHERE id = ? AND state = 'snoozed' AND snoozed_until <= ?
                        """,
                        [(stamp, stamp, iid, stamp) for iid in woken_ids],
                    )
            self._local_message(
                connection,
                job,
                "A written reflection digest is ready when you want it.",
            )
        push_sent = 0
        if self.channel_settings(PUSH)["enabled"] and self._subscriptions():
            push_sent = self._send_push(job, now, digest=statements, readings=readings)
        return {"digest": 1, "push_subscriptions": push_sent}

    def deliver(self, job_id: str, *, now: datetime | None = None) -> OutreachJob:
        """Claim and deliver one job after re-fetching every safety guard."""
        current = (now or _utc_now()).astimezone(UTC)
        with _proactivity_span("claim"):
            with self._connect() as connection:
                with connection:
                    row = connection.execute(
                        "SELECT * FROM proactivity_jobs WHERE id = ?", (job_id,)
                    ).fetchone()
                    if row is None:
                        raise KeyError(job_id)
                    job = self._job(row)
                    if not self._delivery_enabled:
                        return job
                    ready_at = job["next_attempt_at"] or job["due_at"]
                    if (
                        job["state"] not in {"pending", "retry"}
                        or _parse_datetime(ready_at) > current
                    ):
                        return job
                    cursor = connection.execute(
                        """
                        UPDATE proactivity_jobs SET state = 'processing',
                            attempt_count = attempt_count + 1, updated_at = ?
                        WHERE id = ? AND state IN ('pending','retry')
                        """,
                        (_iso(current), job_id),
                    )
                    if not cursor.rowcount:
                        return job
        _record_job("claimed", job["channel"])
        with _proactivity_span("guards"):
            settings = self.channel_settings(job["channel"])
            if job["channel"] == CHECK_IN and settings["topic"] != job["topic"]:
                # Waiting out quiet hours or retrying after a topic change: adopt
                # the live topic and retire any stale queued card/grounding from
                # the previous topic before recreating the card.
                with self._connect() as connection, connection:
                    changed = connection.execute(
                        "UPDATE proactivity_jobs SET topic = ?, "
                        "payload_json = json_remove(COALESCE(payload_json, '{}'), '$.grounding', '$.grounding_source', '$.source', '$.revoked') "
                        "WHERE id = ? AND NOT EXISTS (SELECT 1 FROM in_app_messages "
                        "WHERE job_id = proactivity_jobs.id AND disposition IS NOT NULL)",
                        (settings["topic"], job_id),
                    ).rowcount
                    if changed:
                        connection.execute(
                            "DELETE FROM in_app_messages WHERE job_id = ? AND state = 'queued' AND disposition IS NULL",
                            (job_id,),
                        )
                if not changed:
                    return self._finish(job_id, "delivered", {"in_app": 1}, current)
                job["topic"] = settings["topic"]
                job["about"] = _about(job["topic"])
                job["payload"].pop("grounding", None)
                job["payload"].pop("grounding_source", None)
            boundaries = (
                self.model.never_initiate_topics() + self.model.never_store_topics()
            )
            quiet, allowed_at = _quiet(settings, current)
            if not settings["enabled"]:
                return self._finish(
                    job_id, "suppressed", {"reason": "channel_disabled"}, current
                )
            if job["topic"] and _matches(job["topic"], boundaries):
                return self._finish(
                    job_id, "suppressed", {"reason": "never_initiate"}, current
                )
            if job["topic"] and self._is_topic_suppressed(job["topic"]):
                return self._finish(
                    job_id, "suppressed", {"reason": "topic_suppressed"}, current
                )
            if quiet and allowed_at is not None:
                return self._postpone(job_id, allowed_at, current)
        try:
            with _proactivity_span("delivery"), self._using_admission_clock(now):
                result = self._deliver_content(job, current)
            if "suppressed" in result:
                return self._finish(
                    job_id, "suppressed", {"reason": result["suppressed"]}, current
                )
            return self._finish(job_id, "delivered", result, current)
        except Exception as exc:
            emit_event(
                "proactivity.delivery_failed",
                severity=logging.WARNING,
                component="proactivity",
                operation=str(job["channel"]),
                outcome="error",
                error_type=type(exc).__name__,
            )
            return self._retry_or_fail(job_id, str(exc), current)

    def _finish(
        self,
        job_id: str,
        state: Literal["delivered", "suppressed"],
        result: Mapping[str, object],
        now: datetime,
    ) -> OutreachJob:
        with _proactivity_span("persist"):
            with self._connect() as connection:
                with connection:
                    connection.execute(
                        """
                        UPDATE proactivity_jobs SET state = ?,
                            result_json = json_patch(COALESCE(result_json, '{}'), ?),
                            next_attempt_at = NULL,
                            delivered_at = COALESCE(delivered_at, ?), updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            state,
                            _outcome(result),
                            _iso(now) if state == "delivered" else None,
                            _iso(now),
                            job_id,
                        ),
                    )
                    row = connection.execute(
                        "SELECT * FROM proactivity_jobs WHERE id = ?", (job_id,)
                    ).fetchone()
        finished = self._job(row)
        _record_job(state, finished["channel"])
        if state == "suppressed":
            _record_suppression(result.get("reason"), finished["channel"])
        _record_job("finalized", finished["channel"])
        return finished

    def _postpone(
        self, job_id: str, allowed_at: datetime, now: datetime
    ) -> OutreachJob:
        with _proactivity_span("persist"):
            with self._connect() as connection:
                with connection:
                    connection.execute(
                        """
                        UPDATE proactivity_jobs SET state = 'retry', attempt_count = 0,
                            next_attempt_at = ?, updated_at = ?,
                            result_json = json_patch(COALESCE(result_json, '{}'), ?)
                        WHERE id = ?
                        """,
                        (
                            _iso(allowed_at),
                            _iso(now),
                            _outcome({"reason": "quiet_hours"}),
                            job_id,
                        ),
                    )
                    row = connection.execute(
                        "SELECT * FROM proactivity_jobs WHERE id = ?", (job_id,)
                    ).fetchone()
        postponed = self._job(row)
        _record_job("retry", postponed["channel"])
        return postponed

    def _retry_or_fail(self, job_id: str, error: str, now: datetime) -> OutreachJob:
        with _proactivity_span("persist"):
            with self._connect() as connection:
                with connection:
                    row = connection.execute(
                        "SELECT attempt_count, channel, result_json "
                        "FROM proactivity_jobs WHERE id = ?",
                        (job_id,),
                    ).fetchone()
                    attempts = int(row["attempt_count"])
                    result = json.loads(row["result_json"] or "{}")
                    if not _notified(result):
                        result = {}
                    if attempts >= _MAX_ATTEMPTS:
                        state: JobState = "delivered" if result else "failed"
                        retry_at = None
                    else:
                        state = "retry"
                        digest = hashlib.sha256(
                            f"{job_id}:{attempts}".encode()
                        ).digest()
                        jitter = digest[0] % 31
                        retry_at = _iso(
                            now + timedelta(seconds=(2**attempts) * 30 + jitter)
                        )
                    connection.execute(
                        """
                        UPDATE proactivity_jobs SET state = ?, next_attempt_at = ?,
                            result_json = ?, updated_at = ? WHERE id = ?
                        """,
                        (
                            state,
                            retry_at,
                            json.dumps({**result, "error": error[:500]}),
                            _iso(now),
                            job_id,
                        ),
                    )
                    updated = connection.execute(
                        "SELECT * FROM proactivity_jobs WHERE id = ?", (job_id,)
                    ).fetchone()
        finished = self._job(updated)
        _record_job("retry" if state == "retry" else "finalized", finished["channel"])
        return finished

    def tick(self, *, now: datetime | None = None, limit: int = 10) -> int:
        """Schedule and deliver a bounded due batch."""
        if not self._delivery_enabled:
            return 0
        try:
            self.ensure_scheduled(now)
            current = (now or _utc_now()).astimezone(UTC)
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT id, channel, COALESCE(next_attempt_at, due_at) AS ready_at
                    FROM proactivity_jobs
                    WHERE state IN ('pending','retry')
                      AND COALESCE(next_attempt_at, due_at) <= ?
                    ORDER BY COALESCE(next_attempt_at, due_at), id LIMIT ?
                    """,
                    (_iso(current), max(1, min(limit, 100))),
                ).fetchall()
                queue_rows = connection.execute(
                    """
                    SELECT state, channel, COUNT(*) AS count
                    FROM proactivity_jobs
                    WHERE state IN ('pending','retry','processing')
                    GROUP BY state, channel
                    """
                ).fetchall()
            from therapy.observability.telemetry import record_metric

            queue_counts = {
                (str(row["state"]), str(row["channel"])): int(row["count"])
                for row in queue_rows
            }
            for state in ("pending", "retry", "processing"):
                for channel in CHANNELS:
                    record_metric(
                        "therapy_proactivity_queue_jobs",
                        queue_counts.get((state, channel), 0),
                        {"state": state, "channel": channel},
                    )
            _record_active_subscriptions(len(self._subscriptions()))
            oldest_age = 0.0
            for row in rows:
                _record_job("due", row["channel"])
                oldest_age = max(
                    oldest_age,
                    max(
                        0.0,
                        (
                            current - _parse_datetime(str(row["ready_at"]))
                        ).total_seconds(),
                    ),
                )
            record_metric("therapy_proactivity_oldest_due_age_seconds", oldest_age)
        except Exception as exc:
            with _proactivity_batch_span() as span:
                if span is not None:
                    span.set_attribute("outcome", "error")
                    span.set_attribute("error.type", type(exc).__name__)
            raise
        if not rows:
            return 0
        with _proactivity_batch_span() as span:
            if span is not None:
                span.set_attribute("count", len(rows))
            for row in rows:
                self.deliver(str(row["id"]), now=now)
        return len(rows)

    def in_app_messages(
        self, *, consume: bool = False, now: datetime | None = None, job_id: str | None = None,
        transaction: sqlite3.Connection | None = None,
    ) -> list[dict[str, object]]:
        """Return what waits in the app: the newest per channel and topic.

        `consume` serves pages opened before `mark_seen` existed. They ask for it
        while the messages may still be off screen, so it never counts as an open.
        """
        from therapy.knowledge.reflection_writer import (
            ReflectionPayload,
            render_reflection,
        )

        now_dt = (now or _utc_now()).astimezone(UTC)
        with (self._connect() if transaction is None else nullcontext(transaction)) as connection:
            with connection if transaction is None else nullcontext():
                if transaction is None:
                    connection.execute("BEGIN IMMEDIATE" if consume else "BEGIN")
                blocked = self._blocked_terms(connection)
                never_store = self._never_store_terms(connection)
                rows = connection.execute(
                    """
                    SELECT m.*, j.topic, j.payload_json, j.result_json,
                           p.claim_kind, p.claim_id, p.note_payload_json, p.state AS insight_state
                    FROM in_app_messages m
                    JOIN proactivity_jobs j ON j.id = m.job_id
                    LEFT JOIN pending_insights p ON p.id = m.insight_id
                    WHERE :job IS NULL OR (m.job_id = :job AND m.channel = 'check_in'
                                          AND m.disposition IS NOT 'dismissed')
                    ORDER BY m.created_at, m.rowid
                    """, {"job": job_id},
                ).fetchall()
                newest: dict[tuple[str, str], tuple[dict[str, object], str | None]] = {}
                for row in rows:
                    item = dict(row)
                    raw_topic_val = item.pop("topic")
                    raw_topic = str(raw_topic_val) if raw_topic_val else None
                    about = _about(raw_topic)
                    raw_job_payload = item.pop("payload_json", None)
                    result = item.pop("result_json")
                    raw_payload = item.pop("note_payload_json", None)
                    claim_kind = item.pop("claim_kind", None)
                    claim_id = item.pop("claim_id", None)
                    insight_state = item.pop("insight_state", None)
                    text = str(item["message"])
                    quotes: list[str] = []
                    if isinstance(raw_payload, str) and raw_payload.strip():
                        try:
                            loaded = json.loads(raw_payload)
                            if isinstance(loaded, dict):
                                payload = cast(ReflectionPayload, loaded)
                                text = render_reflection(payload, now=now_dt)
                                item["message"] = text
                                quotes = [str(q["text"]) for q in payload.get("quotes", []) if q.get("text")]
                        except json.JSONDecodeError:
                            pass
                    item["about"] = about
                    stored = json.loads(raw_job_payload or "{}")
                    if stored.get("revoked"):
                        continue
                    item["context"] = self._bound_phrase(self.data_dir, connection, stored, blocked, now_dt)
                    if item["context"]:
                        item["message"] = item["context"]
                    item["notified"] = _notified(json.loads(result) if result else None)
                    item["statement"] = (
                        text.removeprefix(_GREETING_LEAD)
                        if item["channel"] == GREETING
                        else None
                    )
                    if item.get("insight_id"):
                        item["rendered_text"] = text
                        item["claim_kind"] = claim_kind
                        item["claim_id"] = claim_id
                        item["quotes"] = quotes
                        item["insight_state"] = insight_state
                    key = (str(item["channel"]), (about or "").casefold())
                    newest.pop(key, None)
                    newest[key] = (item, raw_topic)
                waiting = [
                    item
                    for item, raw_topic in newest.values()
                    if (job_id is not None or _waiting_message(item, now_dt))
                    and self._in_app_message_allowed(
                        connection,
                        channel=str(item["channel"]),
                        job_id=str(item["job_id"]),
                        insight_id=str(item["insight_id"]) if item.get("insight_id") else None,
                        topic=raw_topic,
                        grounding=str(item["context"]) if item.get("context") else None,
                        message=str(item["message"] or ""),
                        blocked=blocked,
                        never_store=never_store,
                        notified=bool(item.get("notified")),
                        now=now_dt,
                    )
                ]
                if consume:
                    connection.executemany(
                        "UPDATE in_app_messages SET state = 'seen', seen_at = COALESCE(seen_at, ?) "
                        "WHERE id = ?",
                        [(_iso(_utc_now()), item["id"]) for item in waiting],
                    )
        return waiting

    def defer_check_in(self, message_id: str, *, dismiss: bool) -> bool:
        until = None if dismiss else _iso(_utc_now() + timedelta(hours=24))
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT job_id FROM in_app_messages WHERE id = ?", (message_id,)).fetchone()
            if row is None or not self.in_app_messages(job_id=row["job_id"], transaction=connection):
                return False
            changed = connection.execute(
                "UPDATE in_app_messages SET disposition = ?, snoozed_until = ? "
                "WHERE id = ? AND channel = 'check_in' AND insight_id IS NULL "
                "AND (disposition IS NULL OR disposition = 'snoozed')",
                ("dismissed" if dismiss else "snoozed", until, message_id),
            )
            return changed.rowcount == 1

    def mark_seen(self, message_id: str, *, now: datetime | None = None) -> bool:
        """Record that a waiting message was genuinely viewed on the person's screen."""
        current = _iso((now or _utc_now()).astimezone(UTC))
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT job_id,channel,disposition FROM in_app_messages WHERE id = ?", (message_id,)
                ).fetchone()
                if row and row["disposition"] == "dismissed":
                    return True
                if row is None or (row["channel"] == CHECK_IN and not self.in_app_messages(
                    job_id=row["job_id"], transaction=connection, now=now,
                )):
                    return False
                connection.execute(
                    "UPDATE in_app_messages SET state = 'seen', "
                    "seen_at = COALESCE(seen_at, ?) WHERE id = ?",
                    (current, message_id),
                )
                seen_patch = json.dumps(
                    {"in_app_seen_at": current}, ensure_ascii=False, separators=(",", ":")
                )
                connection.execute(
                    "UPDATE proactivity_jobs "
                    "SET result_json = json_patch(COALESCE(result_json, '{}'), ?), "
                    "updated_at = ? WHERE id = ?",
                    (seen_patch, current, row["job_id"]),
                )
        return True

    def device_count(self) -> int:
        """Return how many devices currently accept notifications."""
        return len(self._subscriptions())

    def digests(self, *, now: datetime | None = None) -> list[dict[str, object]]:
        """Return owner-local written digests filtered by live permissions, newest first."""
        current = (now or _utc_now()).astimezone(UTC)
        with self._connect() as connection:
            connection.execute("BEGIN")
            blocked = self._blocked_terms(connection)
            rows = connection.execute(
                """
                SELECT d.*, j.topic AS job_topic
                FROM digests d
                LEFT JOIN proactivity_jobs j ON j.id = d.job_id
                ORDER BY d.created_at DESC
                """
            ).fetchall()
            visible: list[dict[str, object]] = []
            for row in rows:
                item = dict(row)
                raw_topic_val = item.pop("job_topic", None)
                raw_topic = str(raw_topic_val) if raw_topic_val else None
                filtered_content, kept_ids = self._live_digest_content(
                    connection,
                    content=str(item.get("content") or ""),
                    insight_ids_json=item.get("insight_ids_json"),
                    topic=raw_topic,
                    blocked=blocked,
                    now=current,
                    created_at=item.get("created_at"),
                )
                if filtered_content is None:
                    continue
                item["content"] = filtered_content
                if item.get("insight_ids_json") is not None:
                    item["insight_ids_json"] = (
                        json.dumps(kept_ids, separators=(",", ":")) if kept_ids else None
                    )
                visible.append(item)
        return visible

    @classmethod
    def project_check_ins(
        cls, data_dir: Path, db: sqlite3.Connection, *,
        archive: derived.Tables | None = None, tombstone_key: bytes | None = None,
    ) -> None:
        """Validate against the same snapshot being exported or installed."""
        now = _utc_now()
        blocked = cls._blocked_terms(db)
        hidden: set[str] = set()
        for job, topic, raw, insight, message in db.execute(
            """SELECT j.id, j.topic, j.payload_json, m.insight_id, m.message
               FROM proactivity_jobs j LEFT JOIN in_app_messages m ON m.job_id=j.id
               WHERE j.channel='check_in'"""
        ):
            payload = json.loads(raw)
            if insight:
                if not cls.reflection_allowed(db, insight, delivery_text=message):
                    hidden.add(job)
            elif "source" in payload:
                phrase = cls._bound_phrase(data_dir, db, payload, blocked, now, tombstone_key=tombstone_key)
                if not phrase or phrase != message:
                    hidden.add(job)
            elif _unbound_personal(topic, message, payload):
                hidden.add(job)
        if archive is None:
            for job in hidden:
                derived.retire(db, job)
        else:
            for row in archive["proactivity_jobs"]:
                if row["id"] in hidden:
                    row["payload_json"] = '{"revoked":true}'
            for row in archive["in_app_messages"]:
                if row["job_id"] in hidden:
                    row["message"] = ""

    def export_all(self) -> dict[str, object]:
        """Export settings, ledger, subscriptions, messages, and digests."""
        tables = (
            "proactivity_settings",
            "proactivity_jobs",
            "push_subscriptions",
            "in_app_messages",
            "digests",
        )
        with self._connect() as connection:
            connection.execute("BEGIN")
            archive: derived.Tables = {
                table: [dict(row) for row in connection.execute(f"SELECT * FROM {table}")]
                for table in tables
            }
            self.project_check_ins(self.data_dir, connection, archive=archive)
            return dict(archive)

    def delete_all(self) -> None:
        """Delete all proactivity data and rotate VAPID identity."""
        with self._connect() as connection:
            with connection:
                for table in (
                    "in_app_messages",
                    "digests",
                    "push_subscriptions",
                    "outreach_topic_suppressions",
                    "proactivity_jobs",
                ):
                    connection.execute(f"DELETE FROM {table}")
                connection.execute("UPDATE proactivity_settings SET enabled = 0, topic = NULL")
        self.vapid.path.unlink(missing_ok=True)


_scheduler_heartbeat: dict[str, float | None] = {"last_tick": None}


def last_scheduler_tick() -> float | None:
    """Unix time of the last completed scheduler tick in this process.

    Feeds the `/ready` scheduler check without reaching into
    the scheduler instance owned by the application lifespan.
    """
    return _scheduler_heartbeat["last_tick"]


class Ticks(Protocol):
    def tick(self) -> int: ...


class ProactivityScheduler:
    """Bounded in-process scheduler whose durable state lives in SQLite."""

    def __init__(self, service: Ticks, *, interval_seconds: float = 30.0) -> None:
        self.service = service
        self.interval_seconds = max(1.0, interval_seconds)
        self._stop = asyncio.Event()

    async def run(self) -> None:
        """Tick until application shutdown without blocking the event loop."""
        from therapy.observability.model import WorkloadClass
        from therapy.observability.telemetry import run_in_thread

        while not self._stop.is_set():
            tick_started = time_module.monotonic()
            try:
                processed = await run_in_thread(
                    WorkloadClass.BACKGROUND, self.service.tick
                )
                from therapy.observability.telemetry import record_metric

                _scheduler_heartbeat["last_tick"] = time_module.time()
                record_metric(
                    "therapy_proactivity_scheduler_last_tick_unixtime",
                    time_module.time(),
                )
                record_metric(
                    "therapy_proactivity_ticks_total", 1, {"outcome": "success"}
                )
                record_metric(
                    "therapy_proactivity_tick_seconds",
                    time_module.monotonic() - tick_started,
                    {"outcome": "success"},
                )
                del processed  # non-empty roots and children are owned by tick().
            except Exception as exc:
                from therapy.observability.telemetry import record_metric

                record_metric(
                    "therapy_proactivity_ticks_total", 1, {"outcome": "error"}
                )
                record_metric(
                    "therapy_proactivity_tick_seconds",
                    time_module.monotonic() - tick_started,
                    {"outcome": "error"},
                )
                emit_event(
                    "scheduler.tick_failed",
                    severity=logging.ERROR,
                    component="scheduler",
                    operation="tick",
                    outcome="error",
                    error_type=type(exc).__name__,
                    exc=exc,
                    owned_failure=True,
                )
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_seconds)
            except TimeoutError:
                pass

    def stop(self) -> None:
        """Request prompt scheduler shutdown."""
        self._stop.set()

    async def stop_and_join(
        self,
        task: asyncio.Task[None] | None,
        *,
        timeout: float | None = None,
    ) -> bool:
        """Stop the scheduler and await completion of any active tick without cancelling it."""
        self.stop()
        if task is None or task.done():
            return True
        if timeout is None:
            await asyncio.shield(task)
            return task.done()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except TimeoutError:
            return False
        return task.done()


__all__ = [
    "ChannelSettings",
    "OutreachJob",
    "ProactivityScheduler",
    "ProactivityService",
    "VapidKeys",
]
