"""Owner controls on the Check-ins Upcoming block: skip one, mute a topic."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from tests.utils.type_contracts import HttpTestClient
from therapy.dialogue.outreach import ProactivityService

# A far-future schedule keeps the seeded job pending under the real-clock
# background scheduler for the lifetime of a TestClient request.
_FUTURE = datetime(2036, 7, 15, 20, tzinfo=UTC)


def _seed_pending_check_in(
    client: HttpTestClient, data_dir: Path, *, topic: str
) -> str:
    """Enable check-ins and materialize exactly one far-future pending job."""
    settings = {
        "enabled": True,
        "timezone": "UTC",
        "quiet_start": "00:00",
        "quiet_end": "00:00",
        "schedule_time": "19:00",
        "schedule_day": 0,
        "frequency": "daily",
        "topic": topic,
    }
    assert client.put("/api/proactivity/check_in", json=settings).status_code == 200
    service = ProactivityService(data_dir)
    assert service.ensure_scheduled(_FUTURE) == 1
    return str(service.jobs()[0]["id"])


def test_skip_this_one_suppresses_the_next_job(
    client: HttpTestClient, data_dir: Path
) -> None:
    job_id = _seed_pending_check_in(client, data_dir, topic="planning")

    response = client.post(f"/api/proactivity/jobs/{job_id}/suppress")
    assert response.status_code == 200, response.text
    assert response.json()["job"]["state"] == "suppressed"

    jobs = client.get("/api/proactivity/jobs").json()["jobs"]
    states = [job["state"] for job in jobs if job["id"] == job_id]
    assert states == ["suppressed"]


def test_skipping_an_unknown_job_reports_nothing_to_skip(
    client: HttpTestClient,
) -> None:
    response = client.post("/api/proactivity/jobs/does-not-exist/suppress")
    assert response.status_code == 404


def test_not_this_topic_mutes_it_and_cancels_its_jobs(
    client: HttpTestClient, data_dir: Path
) -> None:
    job_id = _seed_pending_check_in(client, data_dir, topic="weekly planning")

    response = client.post(
        "/api/proactivity/topics/suppress", json={"topic": "weekly planning"}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["topic"] == "weekly planning"
    assert body["cancelled"] == 1

    jobs = client.get("/api/proactivity/jobs").json()["jobs"]
    states = [job["state"] for job in jobs if job["id"] == job_id]
    assert states == ["suppressed"]


def test_muting_an_empty_topic_is_rejected(client: HttpTestClient) -> None:
    response = client.post("/api/proactivity/topics/suppress", json={"topic": "   "})
    assert response.status_code == 422


def _seed_delivered_check_in(
    client: HttpTestClient, data_dir: Path, *, topic: str
) -> str:
    """Enable check-ins and deliver exactly one job, ready to be opened."""
    settings = {
        "enabled": True,
        "timezone": "UTC",
        "quiet_start": "00:00",
        "quiet_end": "00:00",
        "schedule_time": "19:00",
        "schedule_day": 0,
        "frequency": "daily",
        "topic": topic,
    }
    assert client.put("/api/proactivity/check_in", json=settings).status_code == 200
    service = ProactivityService(data_dir)
    job_id = service.enqueue("check_in", _FUTURE, idempotency_key="opened", topic=topic)
    assert service.deliver(job_id, now=_FUTURE)["state"] == "delivered"
    return job_id


def test_opening_a_past_check_in_records_when_it_was_seen(
    client: HttpTestClient, data_dir: Path
) -> None:
    job_id = _seed_delivered_check_in(client, data_dir, topic="planning")

    response = client.post(f"/api/proactivity/jobs/{job_id}/opened")
    assert response.status_code == 200, response.text
    assert response.json()["job"]["opened_at"] is not None

    jobs = client.get("/api/proactivity/jobs").json()["jobs"]
    opened = [job["opened_at"] for job in jobs if job["id"] == job_id]
    assert len(opened) == 1
    assert opened[0] is not None


def test_opening_an_unknown_job_reports_nothing_to_open(
    client: HttpTestClient,
) -> None:
    response = client.post("/api/proactivity/jobs/does-not-exist/opened")
    assert response.status_code == 404


def test_opening_a_job_that_never_went_out_is_refused(
    client: HttpTestClient, data_dir: Path
) -> None:
    job_id = _seed_pending_check_in(client, data_dir, topic="planning")
    response = client.post(f"/api/proactivity/jobs/{job_id}/opened")
    assert response.status_code == 404
