from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from therapy.dialogue.outreach import VapidKeys, WebPushSender


def test_webpush_sender_forwards_ttl_urgency_topic_and_vapid_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pywebpush

    calls: list[dict[str, object]] = []

    def capture_webpush(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(status_code=201)

    keys = VapidKeys(tmp_path)
    monkeypatch.setattr(keys, "ensure", lambda: tmp_path / "private.pem")
    monkeypatch.setenv("THERAPY_VAPID_SUBJECT", "mailto:owner@example.test")
    monkeypatch.setattr(pywebpush, "webpush", capture_webpush)
    sender = WebPushSender(keys)

    sender(
        {
            "endpoint": "https://push.example/subscription",
            "keys": {"auth": "auth", "p256dh": "public"},
        },
        '{"title":"Answer ready"}',
        urgency="high",
        topic="session-42",
    )

    assert len(calls) == 1
    sent = calls[0]
    assert sent["ttl"] == 3_600
    assert sent["headers"] == {"Urgency": "high", "Topic": "session-42"}
    assert sent["vapid_claims"] == {"sub": "mailto:owner@example.test"}
    assert sent["vapid_private_key"] == str(tmp_path / "private.pem")


def test_webpush_sender_defaults_to_normal_urgency_without_topic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pywebpush

    calls: list[dict[str, object]] = []

    def capture_webpush(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(status_code=201)

    keys = VapidKeys(tmp_path)
    monkeypatch.setattr(keys, "ensure", lambda: tmp_path / "private.pem")
    monkeypatch.setattr(pywebpush, "webpush", capture_webpush)
    sender = WebPushSender(keys)

    sender(
        {
            "endpoint": "https://push.example/subscription",
            "keys": {"auth": "auth", "p256dh": "public"},
        },
        '{"title":"Digest ready"}',
        ttl=14_400,
    )

    assert len(calls) == 1
    assert calls[0]["ttl"] == 14_400
    assert calls[0]["headers"] == {"Urgency": "normal"}


@pytest.mark.parametrize("bad_topic", ["", "has space", "bad/slash", "a" * 33])
def test_webpush_sender_rejects_invalid_topic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_topic: str
) -> None:
    keys = VapidKeys(tmp_path)
    monkeypatch.setattr(keys, "ensure", lambda: tmp_path / "private.pem")
    sender = WebPushSender(keys)

    with pytest.raises(ValueError, match="1-32 URL-safe characters"):
        sender(
            {
                "endpoint": "https://push.example/subscription",
                "keys": {"auth": "auth", "p256dh": "public"},
            },
            '{"title":"Answer ready"}',
            topic=bad_topic,
        )
