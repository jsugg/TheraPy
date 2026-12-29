"""`POST /api/voice/turn-complete`: one hands-free pause, judged by Smart Turn v3.2."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from starlette.types import Message, Scope

from tests.suites.integration import test_accounts_api
from tests.suites.integration.test_accounts_api import Accounts
from tests.suites.unit.test_smart_turn_endpoint import COMPLETE, INCOMPLETE
from tests.utils.broad_log import capture_broad_log
from tests.utils.type_contracts import HttpTestClient
from therapy.integrations.pipecat import pipeline
from therapy.server.app import app

pytestmark = pytest.mark.integration

accounts = test_accounts_api.accounts
PATH = "/api/voice/turn-complete"
PCM = {"Content-Type": "application/octet-stream"}
PCMU = {"Content-Type": "audio/pcmu"}


@pytest.fixture(autouse=True)
def skip_startup_prewarm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")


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


def test_other_media_types_are_refused(client: HttpTestClient, scored: list[bytes]) -> None:
    assert _ask(client, b"\0\0", {"Content-Type": "application/json"}).status_code == 415
    assert scored == []


def test_mulaw_decodes_to_exact_pcm_and_limits_by_sample_count(
    client: HttpTestClient, scored: list[bytes]
) -> None:
    assert _ask(client, bytes.fromhex("ff7fce4e8000"), PCMU).status_code == 200
    assert np.frombuffer(scored[0], dtype="<i2").tolist() == [0, 0, 988, -988, 32124, -32124]
    assert _ask(client, b"\xff" * (8 * 16_000), PCMU).status_code == 200
    assert scored[1] == bytes(8 * 16_000 * 2)
    assert _ask(client, b"\xff" * (8 * 16_000 + 1), PCMU).status_code == 413
    assert _ask(client, b"", PCMU).status_code == 400
    assert len(scored) == 2


def _browser_mulaw(pcm: bytes) -> bytes:
    encoder = Path("src/therapy/server/static/capture-v62/capture-pcm.js").resolve().as_uri()
    return subprocess.run(
        ["node", "--input-type=module", "-e", f"""
        import {{readFileSync}} from 'node:fs';
        import {{encodeMuLaw}} from {encoder!r};
        const bytes = readFileSync(0);
        process.stdout.write(encodeMuLaw(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length)));
        """],
        input=pcm, capture_output=True, check=True,
    ).stdout


@pytest.mark.parametrize("pcm", [COMPLETE, INCOMPLETE], ids=["complete", "incomplete"])
def test_browser_mulaw_preserves_signal_and_real_model_decision(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, pcm: bytes
) -> None:
    heard: list[bytes] = []
    predict = pipeline.predict_turn_completion

    def score(audio: bytes) -> tuple[bool, float]:
        heard.append(audio)
        return predict(audio)

    monkeypatch.setattr(pipeline, "predict_turn_completion", score)
    wire = _browser_mulaw(pcm)
    assert len(wire) == len(pcm) // 2
    raw, encoded = _ask(client, pcm), _ask(client, wire, PCMU)
    assert raw.status_code == encoded.status_code == 200
    assert raw.json()["decision"] == encoded.json()["decision"]
    assert heard[0] == pcm
    signal, decoded = [np.frombuffer(audio, dtype="<i2").astype(float) for audio in heard]
    snr_db = 10 * np.log10(np.sum(signal**2) / np.sum((signal - decoded)**2))
    assert snr_db > 32, snr_db


def test_an_interrupted_upload_ends_quietly(client: HttpTestClient, scored: list[bytes]) -> None:
    del client  # Use the fixture's app state, with an ASGI transport that can disconnect.
    messages: list[Message] = [
        {"type": "http.request", "body": b"\0\0", "more_body": True},
        {"type": "http.disconnect"},
    ]
    sent: list[Message] = []
    scope: Scope = {
        "type": "http", "method": "POST", "path": PATH, "query_string": b"",
        "scheme": "http", "headers": [(b"content-type", b"application/octet-stream")],
    }

    async def receive() -> Message:
        return messages.pop(0)

    async def send(message: Message) -> None:
        sent.append(message)

    with capture_broad_log() as stream:
        asyncio.run(app(scope, receive, send))
    [row] = _timings(stream.getvalue())
    assert row["status"] == 499
    assert row["body_bytes"] == 2
    assert float(row["body_read_ms"]) >= 0
    assert row["infer_ms"] == 0
    assert [message["status"] for message in sent if message["type"] == "http.response.start"] == [499]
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


def _timings(lines: str) -> list[dict[str, str | float]]:
    return [row for line in lines.splitlines() if (row := json.loads(line))["event.name"] == "voice.turn_check"]


def test_turn_check_timing(client: HttpTestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def predict(pcm: bytes) -> tuple[bool, float]:
        if pcm == bytes(2):
            raise RuntimeError("onnx")
        return False, 0.1

    monkeypatch.setattr(pipeline, "predict_turn_completion", predict)
    with capture_broad_log() as stream:
        assert _ask(client, b"\x01\0").status_code == 200
        assert _ask(client, bytes(2)).status_code == 503
    rows = _timings(stream.getvalue())
    assert [(r["status"], r["decision"]) for r in rows] == [(200, "extend"), (503, "unavailable")]
    for row in rows:
        assert row["body_bytes"] == 2
        for field in ("body_read_ms", "queue_wait_ms", "voice_timing_read_ms", "infer_ms"):
            assert float(row[field]) > 0


def test_pause_worker_reads_each_accounts_current_timing(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch,
) -> None:
    heard: list[str] = []

    def predict(_pcm: bytes, *, timing: str = "normal") -> tuple[bool, float]:
        heard.append(timing)
        return True, 0.9

    monkeypatch.setattr(pipeline, "predict_turn_completion", predict)
    assert accounts.member.patch("/api/preferences", json={"voice_timing": "patient"}).status_code == 200
    assert _ask(accounts.member, bytes(2)).status_code == 200
    assert _ask(accounts.owner, bytes(2)).status_code == 200
    assert accounts.member.patch("/api/preferences", json={"voice_timing": "extra_patient"}).status_code == 200
    assert _ask(accounts.member, bytes(2)).status_code == 200
    assert heard == ["patient", "normal", "extra_patient"]
