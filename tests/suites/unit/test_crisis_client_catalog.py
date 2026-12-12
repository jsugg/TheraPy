import json
import re
from pathlib import Path

from therapy.dialogue.policy import NUNAVUT_CRISIS_LOCATION
from therapy.server.crisis_bundle import render_crisis_bundle

SRC = Path(__file__).resolve().parents[3] / "src" / "therapy"
CLIENT = SRC / "server" / "static" / "ui" / "crisis-resources.js"
DIALOGUE = SRC / "dialogue"


def _bundled_codes(name: str) -> set[str]:
    match = re.search(rf"const {name} = new Set\(`([A-Z0-9\s-]+)`", CLIENT.read_text())
    assert match is not None, f"{name} is missing from the crisis helper"
    return set(match[1].split())


def _bundled_numbers() -> dict[str, list[str]]:
    bundle = CLIENT.with_name("crisis-contacts-bundle.js").read_text(encoding="utf-8")
    assert bundle == render_crisis_bundle()
    match = re.search(r"^window\.CrisisContactsBundle = (.+);$", bundle, re.MULTILINE)
    assert match is not None, "the offline browser bundle does not publish the crisis catalog"
    return {
        code: [entry["value"] for entry in entries]
        for code, entries in json.loads(match[1])["contacts"].items()
    }


def test_browser_location_codes_match_the_server_timezone_catalog() -> None:
    countries = json.loads((DIALOGUE / "crisis_timezones.json").read_text())["countries"]
    assert _bundled_codes("locationCodes") == {*countries, NUNAVUT_CRISIS_LOCATION}


def test_browser_dial_codes_match_the_server_contact_catalog() -> None:
    contacts = json.loads((DIALOGUE / "crisis_contacts.json").read_text())
    expected = {code: [entry["value"] for entry in entries] for code, entries in contacts.items()}
    expected[NUNAVUT_CRISIS_LOCATION] = [
        entry["value"] for entry in contacts["CA"] if entry["kind"] == "crisis"
    ]
    assert _bundled_numbers() == expected
