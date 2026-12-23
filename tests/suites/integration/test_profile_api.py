"""Name and birthday over HTTP, and the typed turn that reads them."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from tests.fixtures.metrics import MetricCall
from tests.suites.integration.test_accounts_api import (
    Accounts,
    _accounts,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_conversation_style_api import (
    _Recorder,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_conversation_style_api import recorder as recorder
from tests.utils.accounts_mode import accounts_required
from tests.utils.type_contracts import HttpTestClient
from therapy.accounts.policy import access_for

pytestmark = pytest.mark.integration

ANSWERS = {"name": "Ana", "birthday": "1990-05-17"}


def _not_today() -> date:
    return (datetime.now(UTC) - timedelta(days=100)).date().replace(year=1991, day=9)


def test_nobody_has_answered_at_first(client: HttpTestClient) -> None:
    assert client.get("/api/profile").json() == {
        "name": None, "birthday": None, "celebrate": True, "timezone": "UTC", "birthday_week": None,
    }


def test_the_answers_are_saved_and_come_back_with_the_birthday_week(client: HttpTestClient) -> None:
    client.post("/api/timezone", json={"timezone": "America/Sao_Paulo"})
    saved = client.patch("/api/profile", json={"name": "  Ana  ", "birthday": "1990-05-17"})
    assert saved.status_code == 200, saved.text
    body = client.get("/api/profile").json()
    assert body == saved.json()
    assert (body["name"], body["birthday"], body["celebrate"]) == ("Ana", "1990-05-17", True)
    assert body["timezone"] == "America/Sao_Paulo"
    start, end = (datetime.fromisoformat(moment) for moment in body["birthday_week"])
    assert end - start == timedelta(days=7)
    local = start.astimezone(ZoneInfo("America/Sao_Paulo"))
    assert (local.month, local.day, local.hour) == (5, 14, 0)


def test_with_the_celebration_off_there_is_no_week(client: HttpTestClient) -> None:
    client.patch("/api/profile", json=ANSWERS)
    body = client.patch("/api/profile", json={"celebrate": False}).json()
    assert (body["name"], body["birthday"], body["celebrate"]) == ("Ana", "1990-05-17", False)
    assert body["birthday_week"] is None


@pytest.mark.parametrize("body", [
    {"name": ""}, {"name": "   "}, {"name": "x" * 41}, {"name": 3},
    {"birthday": "2990-05-17"}, {"birthday": "1890-05-17"}, {"birthday": "1990-02-30"}, {"birthday": 0},
    {"celebrate": "no"}, {"nickname": "Ana"},
])
def test_an_impossible_answer_is_refused(client: HttpTestClient, body: object) -> None:
    client.patch("/api/profile", json=ANSWERS)
    before = client.get("/api/profile").json()
    assert client.patch("/api/profile", json=body).status_code == 422
    assert client.get("/api/profile").json() == before


def test_the_routes_are_open_to_every_account() -> None:
    for method in ("GET", "PATCH"):
        assert access_for(method, "/api/profile") == "account"


def test_each_account_has_its_own_answers(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with accounts_required(monkeypatch):
        accounts: Accounts = _accounts(data_dir, client)
        assert accounts.member.patch("/api/profile", json=ANSWERS).status_code == 200
        assert accounts.owner.get("/api/profile").json()["name"] is None
        assert accounts.member.get("/api/profile").json()["name"] == "Ana"


def test_a_typed_turn_knows_the_name_age_and_date(client: HttpTestClient, recorder: _Recorder) -> None:
    client.post("/api/turn", json={"text": "Hi", "language": "en"})
    assert "The person you are talking with" not in recorder.prompts[-1]

    born = _not_today()
    client.patch("/api/profile", json={"name": "Ana", "birthday": born.isoformat()})
    client.post("/api/turn", json={"text": "Hi", "language": "en"})
    date_said = f"{born.day} {born:%B}"
    assert '"Ana"' in recorder.prompts[-1]
    assert "years old" in recorder.prompts[-1]
    assert date_said in recorder.prompts[-1]

    client.patch("/api/profile", json={"celebrate": False})
    client.post("/api/turn", json={"text": "Hi", "language": "en"})
    assert '"Ana"' in recorder.prompts[-1]
    assert date_said not in recorder.prompts[-1]


def test_neither_answer_reaches_a_log_or_a_metric(
    client: HttpTestClient, caplog: pytest.LogCaptureFixture, metric_calls: list[MetricCall],
) -> None:
    caplog.set_level(logging.DEBUG)
    born = datetime.now(UTC).date().replace(year=1932).isoformat()
    client.patch("/api/profile", json={"name": "Zuleikha", "birthday": born})
    client.patch("/api/profile", json={"name": "Zuleikha" * 9, "birthday": "1932-02-30"})
    client.get("/api/profile")
    client.post("/api/turn", json={"text": "Hi", "language": "en"})
    written = "\n".join(record.getMessage() + str(record.__dict__) for record in caplog.records) + repr(metric_calls)
    assert "Zuleikha" not in written
    assert born not in written
    assert "1932-02-30" not in written
