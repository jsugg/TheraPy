import re

import pytest

from tests.utils.type_contracts import HttpTestClient
from therapy.dialogue.responder import Message, system_text
from therapy.dialogue.styles import ConversationStyle
from therapy.knowledge.context import TurnContext
from therapy.server import app as app_module


@pytest.fixture(autouse=True)
def clear_deployment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("THERAPY_CRISIS_CONTACTS", raising=False)
    monkeypatch.delenv("THERAPY_CRISIS_RESOURCES", raising=False)


@pytest.fixture
def test_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")


def test_crisis_country_follows_detection_even_with_a_manual_check_in_clock(
    client: HttpTestClient,
) -> None:
    initial = client.get("/api/crisis-resources").json()
    assert not re.search(r"\d", initial["resources"])
    assert (
        client.post(
            "/api/timezone", json={"timezone": "Europe/Lisbon", "action": "accept"}
        ).status_code
        == 200
    )
    report = client.post("/api/timezone", json={"timezone": "America/Manaus"})
    assert report.json()["timezone"] == "Europe/Lisbon"
    payload = client.get("/api/crisis-resources").json()
    assert payload["country"] == "BR"
    assert {entry["value"] for entry in payload["contacts"]} == {"188", "192"}

    assert client.post("/api/timezone", json={"timezone": "UTC"}).status_code == 200
    payload = client.get("/api/crisis-resources").json()
    assert payload["country"] is None
    assert "https://findahelpline.com/" in payload["resources"]
    assert not re.search(r"\d", payload["resources"])


def test_manual_crisis_country_overrides_detection_until_reset(
    client: HttpTestClient,
) -> None:
    assert (
        client.post("/api/timezone", json={"timezone": "America/Sao_Paulo"}).status_code
        == 200
    )
    assert (
        client.put("/api/crisis-resources", json={"country": "GB"}).status_code == 200
    )
    assert (
        client.post("/api/timezone", json={"timezone": "America/Lima"}).status_code
        == 200
    )
    payload = client.get("/api/crisis-resources").json()
    assert payload["country"] == "GB"
    assert {entry["value"] for entry in payload["contacts"]} == {"116 123", "999"}

    assert (
        client.put("/api/crisis-resources", json={"country": None}).status_code == 200
    )
    assert client.get("/api/crisis-resources").json()["country"] == "PE"


def test_invalid_deployment_config_returns_safe_contacts_with_the_error(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_CRISIS_CONTACTS", "not-json")
    assert (
        client.post("/api/timezone", json={"timezone": "America/Manaus"}).status_code
        == 200
    )
    response = client.get("/api/crisis-resources")
    assert response.status_code == 503
    assert {entry["value"] for entry in response.json()["contacts"]} == {"188", "192"}


def test_active_country_does_not_leak_to_a_browser_without_a_report(
    client: HttpTestClient,
) -> None:
    assert (
        client.post("/api/timezone", json={"timezone": "America/Sao_Paulo"}).status_code
        == 200
    )
    assert client.get("/api/crisis-resources").json()["contacts"]
    assert (
        client.get("/api/crisis-resources", headers={"cookie": ""}).json()["contacts"]
        == []
    )


def test_unrecognized_timezone_clears_the_previously_detected_country(
    client: HttpTestClient,
) -> None:
    assert (
        client.post("/api/timezone", json={"timezone": "America/Manaus"}).status_code
        == 200
    )
    assert (
        client.post("/api/timezone", json={"timezone": "Mars/Olympus_Mons"}).status_code
        == 422
    )
    assert client.get("/api/crisis-resources").json()["contacts"] == []


@pytest.mark.usefixtures("test_mode")
def test_the_text_provider_uses_the_country_of_this_request(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts: list[str] = []

    class RecordingResponder:
        async def respond(
            self,
            text: str,
            context: TurnContext,
            *,
            history: list[Message],
            language: str,
            persona: str | None = None,
            style: ConversationStyle = "standard",
        ) -> str:
            prompts.append(system_text(context, persona, language=language, style=style))
            return "I am here with you."

    service = app_module._text_turn_service()  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(service, "responder", RecordingResponder())
    assert (
        client.post("/api/timezone", json={"timezone": "America/Manaus"}).status_code
        == 200
    )
    assert (
        client.post("/api/turn", json={"text": "Hello", "language": "en"}).status_code
        == 200
    )
    assert "CVV crisis support: 188" in prompts[-1]
    assert (
        client.post(
            "/api/turn",
            json={"text": "Hello", "language": "en"},
            headers={"cookie": ""},
        ).status_code
        == 200
    )
    assert "your local emergency number" in prompts[-1]
    assert "188" not in prompts[-1]


@pytest.mark.parametrize(
    "zone",
    [
        "America/Iqaluit",
        "America/Pangnirtung",
        "America/Coral_Harbour",
        "America/Atikokan",
        "America/Rankin_Inlet",
        "America/Cambridge_Bay",
        "America/Resolute",
    ],
)
def test_nunavut_uses_the_national_crisis_line_and_local_emergency_guidance(
    client: HttpTestClient, zone: str,
) -> None:
    report = client.post("/api/timezone", json={"timezone": zone})
    assert report.status_code == 200
    data = client.get("/api/crisis-resources").json()
    assert data["country"] == "CA"
    assert {row["value"] for row in data["contacts"]} == {"988"}
    assert "emergency numbers differ by community" in data["resources"].lower()
    assert "call your local emergency number" in data["resources"].lower()
    assert "911" not in data["resources"]

    # Confirming Canada in settings must preserve the known regional restriction.
    confirmed = client.put("/api/crisis-resources", json={"country": "CA"}).json()
    assert confirmed["contacts"] == data["contacts"]
    assert confirmed["resources"] == data["resources"]


def test_vancouver_keeps_911(client: HttpTestClient) -> None:
    assert client.post("/api/timezone", json={"timezone": "America/Vancouver"}).status_code == 200
    data = client.get("/api/crisis-resources").json()
    assert {row["value"] for row in data["contacts"]} == {"988", "911"}


_VETTED_CONTACTS = {
    "AR": ["0800-999-0091", "911"], "AU": ["13 11 14", "000"], "BR": ["188", "192"],
    "CA": ["988", "911"], "CL": ["*4141", "131"], "CO": ["106", "123"],
    "DE": ["116 123", "112"], "ES": ["024", "112"], "FR": ["3114", "112"],
    "GB": ["116 123", "999"], "IE": ["116 123", "112"], "IN": ["14416", "112"],
    "IT": ["02 2327 2327", "112"], "JP": ["0120-061-338", "119"],
    "MX": ["800-911-2000", "911"], "NL": ["113", "112"],
    "NZ": ["0508 828 865", "1737", "111"], "PE": ["113", "106", "116"],
    "PT": ["1411", "112"], "US": ["988", "911"], "UY": ["0800 0767", "*0767", "911"],
}


@pytest.mark.parametrize("country", _VETTED_CONTACTS)
def test_crisis_snapshot_translates_every_vetted_contact(
    client: HttpTestClient, country: str,
) -> None:
    response = client.put("/api/crisis-resources", json={"country": country})
    assert response.status_code == 200
    snapshot = response.json()
    assert client.get("/api/crisis-resources").json() == snapshot
    assert [row["value"] for row in snapshot["contacts"]] == _VETTED_CONTACTS[country]
    english = {row["value"]: row["label"] for row in snapshot["contacts"]}
    assert all(label.strip() and "—" not in label for label in english.values())
    assert snapshot["emergency_guidance"] is None
    for locale in ("es", "pt"):
        translation = snapshot["translations"][locale]
        assert set(translation["labels"]) == set(english)
        assert translation["emergency_guidance"] is None
        for number, label in translation["labels"].items():
            assert label.strip()
            assert label != english[number]
            assert not re.search(r"crisis support|emergency ambulance|—", label, re.I)


def test_crisis_snapshot_translates_nunavut_emergency_guidance(client: HttpTestClient) -> None:
    report = client.post("/api/timezone", json={"timezone": "America/Iqaluit"})
    assert report.status_code == 200
    snapshot = report.json()["crisis"]
    assert snapshot == client.get("/api/crisis-resources").json()
    assert snapshot["emergency_guidance"] == (
        "Emergency numbers differ by community. Call your local emergency number."
    )
    assert set(snapshot["contacts"][0]) == {"label", "value"}
    for locale, guidance in (
        ("es", "Los números de emergencia varían según la comunidad. Llama al número de emergencias local."),
        ("pt", "Os números de emergência variam de acordo com a comunidade. Ligue para o número de emergência local."),
    ):
        translation = snapshot["translations"][locale]
        assert translation["emergency_guidance"] == guidance
        assert set(translation["labels"]) == {"988"}
        assert "911" not in guidance
        assert "—" not in guidance


def test_timezone_returns_the_same_crisis_snapshot_as_get_even_on_clear(client: HttpTestClient) -> None:
    for zone, status in (
        ("America/Manaus", 200), ("America/Iqaluit", 200), ("Mars/Unknown", 422),
    ):
        report = client.post("/api/timezone", json={"timezone": zone})
        assert report.status_code == status
        assert report.json()["crisis"] == client.get("/api/crisis-resources").json()


@pytest.mark.usefixtures("test_mode")
def test_text_turn_header_wins_over_the_cookie_and_is_catalog_validated(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts: list[str] = []

    class RecordingResponder:
        async def respond(
            self, text: str, context: TurnContext, *, history: list[Message],
            language: str, persona: str | None = None, style: ConversationStyle = "standard",
        ) -> str:
            prompts.append(system_text(context, persona, language=language, style=style))
            return "I am here with you."

    monkeypatch.setattr(app_module._text_turn_service(), "responder", RecordingResponder())  # pyright: ignore[reportPrivateUsage]
    assert client.post("/api/timezone", json={"timezone": "America/Manaus"}).status_code == 200
    for country, expected in (
        ("GB", "116 123"), ("CA-NU", "emergency numbers differ by community"),
        ("unknown", "your local emergency number"), ("CH", "your local emergency number"),
        ("not a country 999999", "your local emergency number"),
    ):
        response = client.post(
            "/api/turn", json={"text": "Hello", "language": "en"},
            headers={"X-Therapy-Confirmed-Crisis-Country": country},
        )
        assert response.status_code == 200
        assert expected in prompts[-1].lower()
        assert "CVV crisis support: 188" not in prompts[-1]
        assert "999999" not in prompts[-1]
    assert client.post("/api/turn", json={"text": "Hello"}).status_code == 200
    assert "CVV crisis support: 188" in prompts[-1]
