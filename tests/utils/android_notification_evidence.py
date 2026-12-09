"""Identify and time a Chrome answer in the Android notification shade."""

import re
from dataclasses import dataclass
from urllib.parse import urlsplit
from xml.etree import ElementTree

from tests.utils.evidence_clock import ClockOffset

_ACTIVE = re.compile(r"^  Notification List:[ \t]*\n(.*?)(?=^ {0,2}\S|\Z)", re.M | re.S)
_RECORD = re.compile(r"^ {4}NotificationRecord\(", re.M)
_TAG = re.compile(r"\btag=p#(https?://[^/\s]+)/(?:#1therapy-answer-available) ")
_KEY = re.compile(r"\bkey=(\S+): ")
_POST_TIME = re.compile(r"^ +mUpdateTimeMs=(\d+)$", re.M)
_CREATED_TIME = re.compile(r"^ +mCreationTimeMs=(\d+)$", re.M)
_BOUNDS = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")

_EVENT_TIMESTAMP = re.compile(r"^ *[0-9]+[.][0-9]{6} +")
_EVENT = re.compile(
    r"^ *(\d+)\.(\d{6}) +.*? +(notification_enqueue|notification_clicked): *\[(.*)\]$"
)


@dataclass(frozen=True)
class AnswerPost:
    origin: str
    key: str
    posted_ms: int
    created_ms: int | None = None


def active_answer_posts(dump: str, answer_body: str) -> tuple[AnswerPost, ...]:
    """Read the Chromium origin, OS key and update time from each active record."""
    section = _ACTIVE.search(dump)
    if section is None:
        return ()
    posts: list[AnswerPost] = []
    for record in _RECORD.split(section[1])[1:]:
        header = record.splitlines()[0]
        if "pkg=com.android.chrome " not in header:
            continue
        tag, key = _TAG.search(header), _KEY.search(header)
        if tag is None or key is None:
            continue
        if not any(
            line.strip().startswith("android.text=")
            and line.rstrip().endswith(f"({answer_body})")
            for line in record.splitlines()
        ):
            continue
        # Creation time survives replacements of the same tag.
        if (post := _POST_TIME.search(record)) is not None:
            created = _CREATED_TIME.search(record)
            posts.append(
                AnswerPost(
                    tag[1], key[1], int(post[1]), int(created[1]) if created else None
                )
            )
    return tuple(posts)


def new_answer_post(
    posts: tuple[AnswerPost, ...], baseline: set[AnswerPost], origin: str
) -> AnswerPost | None:
    """Select by origin and baseline OS identity before considering the budget."""
    candidates = [
        post for post in posts if post.origin == origin and post not in baseline
    ]
    if len(candidates) > 1:
        raise AssertionError(
            f"more than one fresh answer post for {origin}: {candidates}"
        )
    return candidates[0] if candidates else None


def answer_delivery_ms(
    posted_ms: int, send_ns: int, *, device: ClockOffset, server: ClockOffset
) -> tuple[float, float]:
    posted_low, posted_high = device.host_interval(posted_ms * 1_000_000, 1_000_000)
    send_low, send_high = server.host_interval(send_ns)
    return (posted_low - send_high) / 1e6, (posted_high - send_low) / 1e6


def delivery_in_window(elapsed: tuple[float, float], budget_ms: float) -> bool | None:
    """Classify a bounded delivery interval, including uncertainty at either edge."""
    earliest, latest = elapsed
    if 0 <= earliest and latest <= budget_ms:
        return True
    if latest < 0 or earliest > budget_ms:
        return False
    return None


class NotificationTapUnresolved(AssertionError):
    """Android did not identify a click on the measured OS update."""


@dataclass(frozen=True)
class NotificationEvent:
    kind: str
    epoch_us: int
    payload: str


def notification_log_checkpoint(events: str) -> str | None:
    """Retain the last timestamped event before starting the delivery."""
    return next(
        (
            line
            for line in reversed(events.splitlines())
            if _EVENT_TIMESTAMP.match(line)
        ),
        None,
    )


def notification_history(
    events: str, post: AnswerPost, checkpoint: str
) -> tuple[NotificationEvent, ...]:
    """Read this key's events after a retained pre-delivery checkpoint."""
    lines = events.splitlines()
    if lines.count(checkpoint) != 1:
        raise NotificationTapUnresolved(
            "Android notification history lost the pre-delivery checkpoint"
        )
    parts = post.key.split("|")
    if len(parts) != 5:
        raise NotificationTapUnresolved(f"unrecognized Android key: {post.key!r}")
    user, package, identifier, tag, uid = parts
    history: list[NotificationEvent] = []
    for line in lines[lines.index(checkpoint) + 1 :]:
        if (match := _EVENT.fullmatch(line)) is None:
            continue
        seconds, micros, kind, payload = match.groups()
        epoch_us = int(seconds) * 1_000_000 + int(micros)
        fields = [field.strip() for field in payload.split(",", 6)]
        if kind == "notification_enqueue":
            if len(fields) < 7 or [fields[i] for i in (0, 2, 3, 4, 5)] != [
                uid,
                package,
                identifier,
                tag,
                user,
            ]:
                continue
        elif fields[0] != post.key:
            continue
        history.append(NotificationEvent(kind, epoch_us, payload))
    return tuple(history)


def measured_answer_enqueue(
    post: AnswerPost, events: tuple[NotificationEvent, ...], first_read_ns: int
) -> NotificationEvent:
    """Require the sole enqueue to match the OS update at its recorded precision."""
    if len(events) == 1:
        enqueue = events[0]
        if (
            enqueue.kind == "notification_enqueue"
            and enqueue.epoch_us // 1000 == post.posted_ms
            and enqueue.epoch_us <= first_read_ns // 1000
        ):
            return enqueue
    raise NotificationTapUnresolved(
        "Android notification history did not identify the measured enqueue"
    )


def observed_answer_click(
    post: AnswerPost, enqueue: NotificationEvent, after: tuple[NotificationEvent, ...]
) -> int | None:
    """Confirm the clicked OS record has the measured creation and update ages."""
    if after.count(enqueue) != 1:
        raise NotificationTapUnresolved(
            "Android notification history lost the measured enqueue"
        )
    for event in after[after.index(enqueue) + 1 :]:
        if event.kind == "notification_enqueue":
            raise NotificationTapUnresolved(
                "a notification replacement was enqueued before the OS click"
            )
        if event.kind == "notification_clicked":
            fields = event.payload.split(",")
            ages = fields[1:3]
            if (
                post.created_ms is None
                or len(ages) != 2
                or not all(age.strip().isdecimal() for age in ages)
            ):
                raise NotificationTapUnresolved(
                    "Android did not record both click ages"
                )
            lifetime_ms, update_age_ms = map(int, ages)
            # Android computes both ages from the same click-time sample.
            # That sample falls after the enqueue and before the click log write.
            click_ms = post.posted_ms + update_age_ms
            if (
                lifetime_ms - update_age_ms != post.posted_ms - post.created_ms
                or not enqueue.epoch_us // 1000 <= click_ms <= event.epoch_us // 1000
            ):
                raise NotificationTapUnresolved(
                    "Android clicked a different update from the measured post"
                )
            return event.epoch_us
    return None


def answer_row_center(xml: str, post: AnswerPost, body: str) -> tuple[int, int]:
    """Find the unique clickable shade row that displays this origin and body."""
    root = ElementTree.fromstring(xml)  # noqa: S314 - local emulator's UI dump
    site = urlsplit(post.origin).netloc
    candidates: list[ElementTree.Element] = []
    for row in root.iter("node"):
        if row.get("clickable") != "true":
            continue
        text = {
            child.get(attribute, "").strip()
            for child in row.iter("node")
            for attribute in ("text", "content-desc")
        }
        if body in text and (site in text or post.origin in text):
            candidates.append(row)
    rows = [
        row
        for row in candidates
        if not any(
            child in candidates for child in row.iter("node") if child is not row
        )
    ]
    if len(rows) != 1 or (box := _BOUNDS.fullmatch(rows[0].get("bounds", ""))) is None:
        raise AssertionError(f"no unique shade row for {post}")
    left, top, right, bottom = map(int, box.groups())
    if left >= right or top >= bottom:
        raise AssertionError(f"empty notification bounds for {post}")
    return (left + right) // 2, (top + bottom) // 2
