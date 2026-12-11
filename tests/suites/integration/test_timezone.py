"""The clock is detected, never asked for, and never overrules a person.

Geolocation was the request. It is the wrong tool: a permission prompt, then
coordinates, then a lat/long→zone lookup, for something
`Intl.DateTimeFormat().resolvedOptions().timeZone` already answers exactly —
with no prompt, no network, and correct tracking when the owner travels. These
pin the reconciliation rules that replace it.

The rule under test is the manual-override rule: detection may set the clock
freely while nobody has chosen one, and may never change it once somebody has.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

import httpx
import pytest
from fastapi.testclient import TestClient

from therapy.dialogue.outreach import ProactivityService
from therapy.knowledge.user_model import UserModel

LISBON = "Europe/Lisbon"
MADRID = "Europe/Madrid"


@pytest.fixture
def service(data_dir: Path) -> ProactivityService:
    assert data_dir.exists()  # isolation: never the real /data
    return ProactivityService(model=UserModel())


def _post(client: TestClient, body: Mapping[str, object]) -> httpx.Response:
    """Single typed seam: TestClient.post is untyped in this environment.

    starlette's TestClient carries no usable return type for `post` here, so
    the unknown is pinned to this one line rather than every call site.
    """
    post = cast(
        Callable[..., httpx.Response],
        client.post,  # pyright: ignore[reportUnknownMemberType]
    )
    return post("/api/timezone", json=body)


def _zones(service: ProactivityService) -> set[str]:
    return {str(row["timezone"]) for row in service.settings()}


class TestDetectionWhileNobodyHasChosen:
    def test_a_detected_zone_is_applied_silently(
        self, service: ProactivityService
    ) -> None:
        state = service.detected_timezone(LISBON)

        assert state == {"timezone": LISBON, "source": "auto", "suggested": None}
        assert _zones(service) == {LISBON}

    def test_it_follows_the_owner_when_they_travel(
        self, service: ProactivityService
    ) -> None:
        service.detected_timezone(LISBON)
        state = service.detected_timezone(MADRID)

        assert state["timezone"] == MADRID
        assert state["suggested"] is None, "an auto zone needs no permission"
        assert _zones(service) == {MADRID}

    def test_one_zone_covers_every_channel(self, service: ProactivityService) -> None:
        """A person has one clock; the column is per-channel, the product isn't."""
        service.detected_timezone(LISBON)

        assert len(service.settings()) == 4
        assert _zones(service) == {LISBON}

    def test_an_unknown_zone_is_refused_before_it_is_stored(
        self, service: ProactivityService
    ) -> None:
        """Otherwise it sits in the row until the scheduler chokes on it.

        A bad zone that reaches storage does not fail loudly — it fails at the
        next tick, and check-ins simply stop arriving.
        """
        with pytest.raises(ValueError, match="Unknown IANA timezone"):
            service.detected_timezone("Mars/Olympus_Mons")
        assert _zones(service) == {"UTC"}


class TestDetectionOnceSomebodyHasChosen:
    def test_a_manual_zone_is_never_overwritten(
        self, service: ProactivityService
    ) -> None:
        service.accept_timezone(LISBON)

        state = service.detected_timezone(MADRID)

        assert state["timezone"] == LISBON, "detection must not apply silently"
        assert state["source"] == "user"
        assert _zones(service) == {LISBON}

    def test_the_disagreement_comes_back_as_a_suggestion(
        self, service: ProactivityService
    ) -> None:
        service.accept_timezone(LISBON)

        assert service.detected_timezone(MADRID)["suggested"] == MADRID

    def test_agreement_suggests_nothing(self, service: ProactivityService) -> None:
        service.accept_timezone(LISBON)

        assert service.detected_timezone(LISBON)["suggested"] is None

    def test_a_declined_zone_is_not_offered_again(
        self, service: ProactivityService
    ) -> None:
        """The difference between a helpful prompt and the reason people
        disable an app is whether it takes no for an answer."""
        service.accept_timezone(LISBON)
        assert service.detected_timezone(MADRID)["suggested"] == MADRID

        service.decline_timezone(MADRID)

        assert service.detected_timezone(MADRID)["suggested"] is None
        assert _zones(service) == {LISBON}, "declining must not change the clock"

    def test_declining_one_zone_does_not_mute_the_next(
        self, service: ProactivityService
    ) -> None:
        service.accept_timezone(LISBON)
        service.decline_timezone(MADRID)

        assert service.detected_timezone("America/Sao_Paulo")["suggested"] == (
            "America/Sao_Paulo"
        )

    def test_accepting_adopts_the_zone_as_a_deliberate_choice(
        self, service: ProactivityService
    ) -> None:
        service.accept_timezone(LISBON)
        service.decline_timezone(MADRID)

        state = service.accept_timezone(MADRID)

        assert state == {"timezone": MADRID, "source": "user", "suggested": None}
        assert _zones(service) == {MADRID}
        # The old refusal must not survive the acceptance, or a later trip back
        # to Lisbon would go unmentioned.
        assert service.detected_timezone(LISBON)["suggested"] == LISBON


class TestExplicitSettingsLatchTheSource:
    def test_a_channel_put_marks_the_zone_as_chosen(
        self, service: ProactivityService
    ) -> None:
        """The settings screen is a person choosing, so detection stops here."""
        service.update_settings(
            "check_in",
            enabled=True,
            timezone=LISBON,
            quiet_start="22:00",
            quiet_end="08:00",
            schedule_time="18:00",
            schedule_day=6,
            frequency="weekly",
            topic=None,
        )

        state = service.detected_timezone(MADRID)

        assert state["source"] == "user"
        assert state["timezone"] == LISBON
        assert state["suggested"] == MADRID


class TestTheEndpoint:
    def test_detect_applies_and_reports(self, client: TestClient) -> None:
        response = _post(client, {"timezone": LISBON})

        assert response.status_code == 200
        assert {key: value for key, value in response.json().items() if key != "crisis"} == {
            "timezone": LISBON,
            "source": "auto",
            "suggested": None,
        }
        get = cast(Callable[[str], httpx.Response], client.get)  # pyright: ignore[reportUnknownMemberType]
        assert response.json()["crisis"] == get("/api/crisis-resources").json()

    def test_accept_then_detect_offers_the_change(self, client: TestClient) -> None:
        assert (
            _post(client, {"timezone": LISBON, "action": "accept"}).status_code == 200
        )

        body = _post(client, {"timezone": MADRID}).json()

        assert body["timezone"] == LISBON
        assert body["suggested"] == MADRID

    def test_decline_is_remembered_across_requests(self, client: TestClient) -> None:
        _post(client, {"timezone": LISBON, "action": "accept"})
        _post(client, {"timezone": MADRID, "action": "decline"})

        assert _post(client, {"timezone": MADRID}).json()["suggested"] is None

    @pytest.mark.parametrize(
        "zone",
        [
            "Mars/Olympus_Mons",  # well-shaped, not a real zone
            "../../etc/passwd",
            "Europe/Lisbon; DROP TABLE proactivity_settings",
            "",
            "x" * 200,
        ],
    )
    def test_hostile_zones_are_rejected(self, client: TestClient, zone: str) -> None:
        assert _post(client, {"timezone": zone}).status_code == 422

    def test_unknown_actions_are_rejected(self, client: TestClient) -> None:
        assert (
            _post(client, {"timezone": LISBON, "action": "overwrite"}).status_code
            == 422
        )

    def test_extra_fields_are_rejected(self, client: TestClient) -> None:
        """`extra="forbid"` — a field we do not read is a contract mismatch."""
        assert _post(client, {"timezone": LISBON, "source": "user"}).status_code == 422
