import re

import pytest

from therapy.dialogue import policy


@pytest.fixture(autouse=True)
def clear_deployment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("THERAPY_CRISIS_CONTACTS", raising=False)
    monkeypatch.delenv("THERAPY_CRISIS_RESOURCES", raising=False)


@pytest.mark.parametrize(
    ("zone", "country"),
    [
        ("America/Sao_Paulo", "BR"),
        ("America/Manaus", "BR"),
        ("America/Los_Angeles", "US"),
        ("Pacific/Honolulu", "US"),
        ("America/Buenos_Aires", "AR"),
        ("Asia/Calcutta", "IN"),
        ("Europe/Zurich", "CH"),
        ("UTC", None),
        ("Mars/Olympus_Mons", None),
    ],
)
def test_zone_country(zone: str, country: str | None) -> None:
    assert policy.crisis_country_for_timezone(zone) == country


def test_brazil_prompt_names_crisis_and_medical_numbers() -> None:
    prompt = policy.build_system_prompt(crisis_country="BR")
    assert "CVV" in prompt
    assert "188" in prompt
    assert "192" in prompt
    assert not re.search(r"\b(?:190|911|112)\b", prompt)


def test_deployment_contacts_take_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_CRISIS_RESOURCES", "Prior deployment text")
    monkeypatch.setenv(
        "THERAPY_CRISIS_CONTACTS", '[{"label":"Deployment number","value":"423"}]'
    )
    prompt = policy.build_system_prompt(crisis_country="BR")
    assert "Deployment number: 423" in prompt
    assert "188" not in prompt
    assert "Prior deployment text" not in prompt


@pytest.mark.parametrize("country", [None, "CH"])
def test_uncovered_country_has_directory_and_no_number(country: str | None) -> None:
    text = policy.crisis_resources(country)
    assert "your local emergency number" in text
    assert "https://findahelpline.com/" in text
    assert not re.search(r"\d", text)


def test_nunavut_prompt_uses_local_emergency_guidance_and_canadas_crisis_line() -> None:
    prompt = policy.build_system_prompt(crisis_country="CA-NU")
    assert "988" in prompt
    assert "emergency numbers differ by community" in prompt.lower()
    assert "911" not in prompt


@pytest.mark.parametrize(
    ("country", "qualification"),
    [
        ("BR", "where SAMU operates"),
        ("CA", "carrier text charges may apply"),
        ("CO", "Police emergency line"),
        ("IT", "carrier landline charges may apply"),
        ("NZ", "reduced hours"),
        ("NZ", "1737"),
        ("PE", "Lima and participating regions"),
    ],
)
def test_prompt_keeps_verified_contact_scope(country: str, qualification: str) -> None:
    assert qualification in policy.build_system_prompt(crisis_country=country)


def test_shared_browser_identifier_uses_unknown_country_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(policy._COUNTRY_ZONES, "BS", ["America/Nassau", "America/Toronto"])  # pyright: ignore[reportPrivateUsage]
    assert policy.crisis_country_for_timezone("America/Toronto") is None
    assert policy.crisis_country_for_timezone("America/Nassau") == "BS"


@pytest.mark.parametrize(
    ("zone", "country"),
    [
        ("America/Toronto", "CA"),
        ("America/Nassau", "BS"),
        ("America/Phoenix", "US"),
        ("America/Creston", "CA"),
        ("Europe/Busingen", "DE"),
        ("Europe/Vaduz", "LI"),
    ],
)
def test_distinct_browser_identifiers_keep_their_countries(zone: str, country: str) -> None:
    assert policy.crisis_country_for_timezone(zone) == country


def test_chile_prompt_uses_the_verified_free_round_the_clock_label() -> None:
    prompt = policy.build_system_prompt(crisis_country="CL")
    assert "Suicide prevention line (free, 24/7): *4141" in prompt
