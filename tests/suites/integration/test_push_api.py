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
