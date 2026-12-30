"""Owner controls on the Check-ins Upcoming block: skip one, mute a topic."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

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


def test_suppressed_topics_lists_muted_topics_and_starts_empty(
    client: HttpTestClient,
) -> None:
    empty = client.get("/api/proactivity/topics/suppressed")
    assert empty.status_code == 200, empty.text
    assert empty.json() == {"topics": []}

    assert client.post(
        "/api/proactivity/topics/suppress", json={"topic": "work stress"}
    ).status_code == 200
    assert client.post(
        "/api/proactivity/topics/suppress", json={"topic": "family"}
    ).status_code == 200

    listed = client.get("/api/proactivity/topics/suppressed")
    assert listed.status_code == 200, listed.text
    assert listed.json() == {"topics": ["family", "work stress"]}


def test_unsuppress_topic_removes_mute_and_allows_future_scheduling(
    client: HttpTestClient, data_dir: Path
) -> None:
    _seed_pending_check_in(client, data_dir, topic="weekly planning")
    assert client.post(
        "/api/proactivity/topics/suppress", json={"topic": "weekly planning"}
    ).status_code == 200

    service = ProactivityService(data_dir)
    next_day = _FUTURE + timedelta(days=1)
    assert service.ensure_scheduled(next_day) == 0

    removed = client.post(
        "/api/proactivity/topics/unsuppress", json={"topic": "weekly planning"}
    )
    assert removed.status_code == 200, removed.text
    assert removed.json() == {"topic": "weekly planning", "removed": True}
    assert client.get("/api/proactivity/topics/suppressed").json() == {"topics": []}

    # Repeat unsuppress is idempotent and reports nothing left to remove.
    repeat = client.post(
        "/api/proactivity/topics/unsuppress", json={"topic": "weekly planning"}
    )
    assert repeat.status_code == 200, repeat.text
    assert repeat.json() == {"topic": "weekly planning", "removed": False}

    # Future scheduling resumes once the topic is allowed again.
    assert service.ensure_scheduled(next_day) == 1


def test_unsuppress_topic_matches_case_without_overdeleting_similar_topics(
    client: HttpTestClient,
) -> None:
    assert client.post(
        "/api/proactivity/topics/suppress", json={"topic": "Work stress"}
    ).status_code == 200
    assert client.post(
        "/api/proactivity/topics/suppress", json={"topic": "work"}
    ).status_code == 200

    removed = client.post(
        "/api/proactivity/topics/unsuppress", json={"topic": "  WORK  "}
    )
    assert removed.status_code == 200, removed.text
    assert removed.json() == {"topic": "WORK", "removed": True}
    assert client.get("/api/proactivity/topics/suppressed").json() == {
        "topics": ["Work stress"]
    }


def test_unsuppressing_an_empty_topic_is_rejected(
    client: HttpTestClient, data_dir: Path
) -> None:
    response = client.post("/api/proactivity/topics/unsuppress", json={"topic": "   "})
    assert response.status_code == 422

    with pytest.raises(ValueError, match="topic is empty"):
        ProactivityService(data_dir).unsuppress_topic("   ")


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
