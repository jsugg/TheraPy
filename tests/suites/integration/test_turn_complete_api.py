"""`POST /api/voice/turn-complete`: one hands-free pause, judged by Smart Turn v3.2."""

from __future__ import annotations

import asyncio

import pytest

from tests.suites.integration import test_accounts_api
from tests.suites.integration.test_accounts_api import Accounts
from tests.suites.unit.test_smart_turn_endpoint import COMPLETE, INCOMPLETE
from tests.utils.type_contracts import HttpTestClient
from therapy.integrations.pipecat import pipeline

pytestmark = pytest.mark.integration

accounts = test_accounts_api.accounts
PATH = "/api/voice/turn-complete"
PCM = {"Content-Type": "application/octet-stream"}


def _ask(client: HttpTestClient, pcm: bytes, headers: dict[str, str] = PCM):
    return client.post(PATH, content=pcm, headers=headers)


def test_the_real_model_commits_a_finished_sentence_and_extends_a_cut_one(
    client: HttpTestClient,
) -> None:
    done = _ask(client, COMPLETE)
    cut = _ask(client, INCOMPLETE)

    assert done.status_code == 200, done.text
    assert cut.status_code == 200, cut.text
    assert done.json()["decision"] == "commit"
    assert cut.json()["decision"] == "extend"
    for answer in (done.json(), cut.json()):
        assert set(answer) == {"decision", "probability"}
        assert isinstance(answer["probability"], float)
        assert 0.0 <= answer["probability"] <= 1.0


@pytest.fixture
def scored(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """A deterministic verdict in place of the model, which records what it was asked."""
    asked: list[bytes] = []

    def predict(pcm: bytes) -> tuple[bool, float]:
        asked.append(pcm)
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        return (pcm[:2] != b"\1\0", 0.9 if pcm[:2] != b"\1\0" else 0.1)

    monkeypatch.setattr(pipeline, "predict_turn_completion", predict)
    return asked


def test_the_verdict_is_scored_off_the_event_loop(client: HttpTestClient, scored: list[bytes]) -> None:
    assert _ask(client, b"\0\0\0\0").json() == {"decision": "commit", "probability": 0.9}
    assert _ask(client, b"\1\0\0\0").json() == {"decision": "extend", "probability": 0.1}
    assert scored == [b"\0\0\0\0", b"\1\0\0\0"]


def test_eight_seconds_is_heard_and_more_is_refused_before_it_is_read(
    client: HttpTestClient, scored: list[bytes]
) -> None:
    assert _ask(client, bytes(8 * 16_000 * 2)).status_code == 200
    too_long = _ask(client, bytes(8 * 16_000 * 2 + 2))
    assert too_long.status_code == 413
    assert len(scored) == 1


@pytest.mark.parametrize(("pcm", "status"), [(b"", 400), (b"\0\0\0", 400)])
def test_a_body_that_is_not_pcm16_is_refused(
    client: HttpTestClient, scored: list[bytes], pcm: bytes, status: int
) -> None:
    assert _ask(client, pcm).status_code == status
    assert scored == []


def test_only_raw_pcm_is_accepted(client: HttpTestClient, scored: list[bytes]) -> None:
    assert _ask(client, b"\0\0", {"Content-Type": "application/json"}).status_code == 415
    assert scored == []


def test_a_model_that_fails_answers_503_for_the_page_to_fail_open(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_pcm: bytes) -> tuple[bool, float]:
        raise RuntimeError("onnx")

    monkeypatch.setattr(pipeline, "predict_turn_completion", broken)
    assert _ask(client, b"\0\0").status_code == 503


def test_with_accounts_only_a_signed_in_unlocked_account_is_answered(
    accounts: Accounts, scored: list[bytes]
) -> None:
    assert _ask(accounts.anonymous, b"\0\0").status_code == 401
    assert _ask(accounts.member, b"\0\0").status_code == 200
    assert accounts.owner.put("/api/auth/pin", json={"pin": "2468"}).status_code == 200
    assert accounts.owner.post("/api/auth/lock").status_code == 200
    assert _ask(accounts.owner, b"\0\0").status_code == 423
    assert scored == [b"\0\0"]
