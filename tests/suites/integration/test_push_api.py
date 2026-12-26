"""The web-push subscription API — the endpoints the PWA calls so proactive
outreach can reach a closed tab — kept honest at the HTTP layer.

Three routes ship the whole feature: the PWA reads the VAPID application-server
key, registers its browser subscription, and drops it on unsubscribe. None had a
test, so a key that quietly stopped being served, a subscription accepted but
never stored, or an unsubscribe that always claimed success would each pass a
green suite. These drive the real service — `VapidKeys` self-provisions its P-256
key under the isolated data dir, and subscriptions land in the real sqlite store —
and hold each route to exactly what the client depends on.
"""

from __future__ import annotations

import base64

import pytest

from tests.utils.type_contracts import HttpTestClient

pytestmark = pytest.mark.integration


def _subscription(**overrides: object) -> dict[str, object]:
    """A browser push subscription in the shape `PushSubscriptionRequest` validates."""
    body: dict[str, object] = {
        "endpoint": "https://push.example.com/sub/abc123",
        "p256dh": "BExampleUncompressedPointKeyMaterialForTheBrowser",
        "auth": "authSecretToken",
    }
    body.update(overrides)
    return body


def test_the_public_key_is_a_real_p256_application_server_key(
    client: HttpTestClient,
) -> None:
    """The PWA cannot subscribe without the server's VAPID public key, so the
    route has to return one — self-provisioned on first read, never blank, and a
    real uncompressed P-256 point rather than whatever string happened to be lying
    around. A blank or malformed key fails the browser's `applicationServerKey`
    silently, which is the shape of "notifications just never arrive"."""
    response = client.get("/api/push/public-key")

    assert response.status_code == 200, response.text
    key = response.json()["public_key"]
    assert key, "the VAPID public key came back empty"
    # URL-safe base64 (padding stripped) of an uncompressed P-256 point: 65 bytes,
    # leading 0x04. Re-pad before decoding so the check is on the bytes, not the text.
    decoded = base64.urlsafe_b64decode(key + "=" * (-len(key) % 4))
    assert len(decoded) == 65, (
        f"VAPID key is not a 65-byte P-256 point ({len(decoded)} bytes): {key!r}"
    )
    assert decoded[0] == 0x04, (
        f"VAPID key is not an uncompressed point (missing 0x04 prefix): {key!r}"
    )


def test_a_subscription_is_persisted_and_can_be_dropped(client: HttpTestClient) -> None:
    """The round trip that proves the endpoint stores what it accepts.

    There is no "list subscriptions" route to read back, so persistence is proven
    by the drop: a subscription that unsubscribes cleanly (200, naming the same id)
    was really kept, not acknowledged into the void. Accepting a POST and storing
    nothing would pass a status-only check and still never receive a push.
    """
    created = client.post("/api/push/subscriptions", json=_subscription())
    assert created.status_code == 200, created.text
    subscription_id = created.json()["subscription_id"]
    assert subscription_id, "subscribing returned no id to unsubscribe by"

    dropped = client.delete(f"/api/push/subscriptions/{subscription_id}")
    assert dropped.status_code == 200, dropped.text
    assert dropped.json()["deleted"] == subscription_id, dropped.text


def test_dropping_a_subscription_that_never_existed_is_a_404(
    client: HttpTestClient,
) -> None:
    """Unsubscribe must check the subscription is there, not always claim success.

    A no-op that returned 200 for any id would tell the owner a stale device was
    removed when nothing was — and mask a client sending the wrong id entirely. An
    id that was never subscribed has no row to deactivate, so it is a 404.
    """
    response = client.delete("/api/push/subscriptions/never-subscribed-id")

    assert response.status_code == 404, response.text


def test_a_subscription_needs_its_endpoint_and_both_keys(
    client: HttpTestClient,
) -> None:
    """A push send needs the endpoint and both keys; a subscription missing any of
    them is not one, and the schema must reject it (422) rather than store a
    half-subscription that can never be delivered to."""
    for missing in ("endpoint", "p256dh", "auth"):
        body = _subscription()
        del body[missing]
        response = client.post("/api/push/subscriptions", json=body)
        assert response.status_code == 422, (
            f"a subscription missing {missing} was accepted: {response.text}"
        )
    # A present-but-empty endpoint is the same non-subscription; the min_length
    # guard has to reject it rather than store a blank the sender can never match.
    blank = client.post("/api/push/subscriptions", json=_subscription(endpoint=""))
    assert blank.status_code == 422, blank.text


def test_push_test_delivers_content_free_payload_only_to_targeted_subscription(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/push/test sends one high-urgency content-free test push only to
    the requested subscription so a user can verify delivery on that specific device.
    """
    import json

    from therapy.server import app as server_app

    sent: list[dict[str, object]] = []

    def fake_sender(
        subscription: dict[str, object],
        payload: str,
        *,
        urgency: str = "normal",
        ttl: int = 86_400,
    ) -> None:
        sent.append(
            {
                "subscription": subscription,
                "payload": json.loads(payload),
                "urgency": urgency,
                "ttl": ttl,
            }
        )

    sub_a = client.post(
        "/api/push/subscriptions",
        json=_subscription(endpoint="https://push.example.com/sub/device-a"),
    )
    sub_b = client.post(
        "/api/push/subscriptions",
        json=_subscription(endpoint="https://push.example.com/sub/device-b"),
    )
    assert sub_a.status_code == 200
    assert sub_b.status_code == 200
    sub_a_id = sub_a.json()["subscription_id"]

    service = server_app.proactivity_service()
    monkeypatch.setattr(service, "push_sender", fake_sender)

    response = client.post("/api/push/test", json={"subscription_id": sub_a_id})

    assert response.status_code == 200, response.text
    assert response.json() == {"sent": True, "subscription_id": sub_a_id}
    assert len(sent) == 1
    assert sent[0]["subscription"] == {
        "endpoint": "https://push.example.com/sub/device-a",
        "keys": {
            "p256dh": "BExampleUncompressedPointKeyMaterialForTheBrowser",
            "auth": "authSecretToken",
        },
    }
    assert sent[0]["urgency"] == "high"
    assert sent[0]["ttl"] == 120
    assert sent[0]["payload"] == {
        "title": "TheraPy",
        "type": "reflection_available",
        "channel": "push_test",
        "url": "/#check-ins",
    }


def test_push_test_returns_404_for_unknown_or_dropped_subscription(
    client: HttpTestClient,
) -> None:
    """Testing an unknown or deactivated subscription reports 404 honestly."""
    missing = client.post("/api/push/test", json={"subscription_id": "a" * 64})
    assert missing.status_code == 404, missing.text

    created = client.post("/api/push/subscriptions", json=_subscription())
    sub_id = created.json()["subscription_id"]
    assert client.delete(f"/api/push/subscriptions/{sub_id}").status_code == 200

    dropped = client.post("/api/push/test", json={"subscription_id": sub_id})
    assert dropped.status_code == 404, dropped.text


@pytest.mark.parametrize("gone_status", [404, 410])
def test_push_test_deactivates_subscription_and_returns_410_when_provider_rejects_gone(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, gone_status: int
) -> None:
    """When the push service says 404/410, POST /api/push/test prunes the dead
    row and returns 410 so the client knows its browser registration expired.
    """
    from types import SimpleNamespace

    from therapy.server import app as server_app

    class GoneError(RuntimeError):
        def __init__(self, status_code: int) -> None:
            super().__init__(f"HTTP {status_code}")
            self.response = SimpleNamespace(status_code=status_code)

    created = client.post(
        "/api/push/subscriptions",
        json=_subscription(endpoint=f"https://push.example.com/sub/gone-{gone_status}"),
    )
    sub_id = created.json()["subscription_id"]

    service = server_app.proactivity_service()

    def reject_gone(*_args: object, **_kwargs: object) -> None:
        raise GoneError(gone_status)

    monkeypatch.setattr(service, "push_sender", reject_gone)

    response = client.post("/api/push/test", json={"subscription_id": sub_id})
    assert response.status_code == 410, response.text
    # Subscription row is now deactivated so it is no longer an active device
    # and a follow-up test reports 404.
    assert service.device_count() == 0
    assert client.post("/api/push/test", json={"subscription_id": sub_id}).status_code == 404


def test_push_test_returns_502_and_keeps_subscription_active_on_transient_failure(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient push-service errors must return 502 without pruning a healthy row."""
    from therapy.server import app as server_app

    created = client.post(
        "/api/push/subscriptions",
        json=_subscription(endpoint="https://push.example.com/sub/transient"),
    )
    sub_id = created.json()["subscription_id"]
    service = server_app.proactivity_service()

    def fail_transient(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("push gateway timeout")

    monkeypatch.setattr(service, "push_sender", fail_transient)

    response = client.post("/api/push/test", json={"subscription_id": sub_id})
    assert response.status_code == 502, response.text
    # Row stays active.
    assert service.device_count() == 1
    assert client.delete(f"/api/push/subscriptions/{sub_id}").status_code == 200


def test_push_test_rejects_malformed_subscription_id(client: HttpTestClient) -> None:
    """Only canonical 64-character lowercase hex subscription IDs are accepted."""
    for bad in ("", "not-hex", "a" * 63, "A" * 64, "g" * 64):
        response = client.post("/api/push/test", json={"subscription_id": bad})
        assert response.status_code == 422, f"{bad!r}: {response.status_code} {response.text}"
