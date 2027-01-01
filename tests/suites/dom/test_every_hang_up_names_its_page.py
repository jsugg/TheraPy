"""Every hang-up names the page it comes from (C2 §7 client items 1-2).

Main can only tell one device's leaving from another's by the page that says so
(§5.1): `client_id` is minted once per page load and already rides every offer,
with `seq`, the attempt it belongs to. The owner-left POST carries both, the
sequence as it stands when the page hides, so main resolves it to this page's
conversations and no others (§5.2). A plain hang-up names its peer already and
carries `client_id` as a cross-check: a page cannot end a peer another page
offered.
"""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_every_disconnect_names_the_unacknowledged_turns import (
    _send_an_unacknowledged_turn,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]

_DISCONNECT = "/api/voice/disconnect"


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlparse(url).query)


def _hide(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, value: true});
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "hidden",
            });
            document.dispatchEvent(new Event("visibilitychange"));
            window.dispatchEvent(new Event("pagehide"));
        }"""
    )


def _live(app: AppHarness) -> dict[str, list[str]]:
    """A live conversation, and the page identity its offer carried."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    offer = _query(app.offers[-1])
    assert offer.get("client_id"), app.offers
    assert offer.get("seq"), app.offers
    return offer


def test_the_owner_left_post_names_the_page_and_how_far_it_got(
    app: AppHarness,
) -> None:
    """Observation window: the first owner-left POST after the page goes hidden."""
    offer = _live(app)

    with app.page.expect_request(
        lambda request: (
            _DISCONNECT in request.url
            and _query(request.url).get("owner_left") == ["true"]
        ),
        timeout=8000,
    ) as left:
        _hide(app)

    query = _query(left.value.url)
    assert query.get("client_id") == offer["client_id"], (
        f"the owner-left POST does not name the page that offered: {left.value.url}"
    )
    assert query.get("seq") == offer["seq"], (
        f"the owner-left POST does not name the page's latest attempt: "
        f"{left.value.url} after {app.offers}"
    )


def test_a_page_that_never_connected_still_names_itself_when_it_leaves(
    app: AppHarness,
) -> None:
    """A page that only read a conversation leaves as itself, at attempt 0."""
    with app.page.expect_request(
        lambda request: (
            _DISCONNECT in request.url
            and _query(request.url).get("owner_left") == ["true"]
        ),
        timeout=8000,
    ) as left:
        _hide(app)

    query = _query(left.value.url)
    assert query.get("client_id"), f"no page id: {left.value.url}"
    assert query.get("seq") == ["0"], f"not attempt 0: {left.value.url}"


def test_ending_the_conversation_names_the_page(app: AppHarness) -> None:
    """Observation window: the hang-up POST the owner's switch sends."""
    offer = _live(app)

    with app.page.expect_request(
        lambda request: _DISCONNECT in request.url, timeout=8000
    ) as hang_up:
        app.page.evaluate(
            "() => document.dispatchEvent(new Event('therapy:session-new'))"
        )

    query = _query(hang_up.value.url)
    assert "owner_left" not in query, hang_up.value.url
    assert query.get("client_id") == offer["client_id"], (
        f"the hang-up does not name the page that offered: {hang_up.value.url}"
    )
    assert "seq" not in query, hang_up.value.url


def test_the_hidden_page_teardown_names_the_page(app: AppHarness) -> None:
    """Observation window: the teardown POST once the hidden page's ACK wait ends."""
    _send_an_unacknowledged_turn(app)
    offer = _query(app.offers[-1])
    _hide(app)

    with app.page.expect_request(
        lambda request: _DISCONNECT in request.url and "owner_left" not in request.url,
        timeout=8000,
    ) as teardown:
        app.close_channel()

    query = _query(teardown.value.url)
    assert query.get("client_id") == offer["client_id"], (
        f"the teardown does not name the page that offered: {teardown.value.url}"
    )
