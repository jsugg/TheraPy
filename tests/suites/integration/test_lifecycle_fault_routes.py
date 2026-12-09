"""Main's lifecycle seam routes: absent without their switch, driving the registry.

Spec C2 §8 H6 and step S5: test-only routes in main under
`THERAPY_E2E_LIFECYCLE_FAULT=1`, on the pattern of `server/stall_fault.py` —
without the switch the routes are never registered, and the switch alone (env
only, honoured in production mode) turns them on. A switched-on server says so
once at startup with a WARNING `test_seam.enabled`.

Symbols this step adds are imported inside the tests that need them, so each
test reds on its own before the step instead of the module failing to collect.
"""

from __future__ import annotations

import io
import json
import time
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.utils.type_contracts import HttpTestClient

_ENV = "THERAPY_E2E_LIFECYCLE_FAULT"
_SEAM_PATH = "/api/testing/lifecycle-seam"
_STATE_PATH = "/api/testing/lifecycle-seams"


def _routes(app: FastAPI) -> set[str]:
    return {str(getattr(route, "path", "")) for route in app.routes}


def _records(stream: io.StringIO) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for line in stream.getvalue().splitlines():
        record: object = json.loads(line)
        if isinstance(record, dict):
            found.append(cast("dict[str, object]", record))
    return found


@pytest.fixture
def fresh_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    """A registry of this test's own: nothing armed leaks between tests."""
    from therapy.voice import lifecycle_seams

    monkeypatch.setattr(lifecycle_seams, "SEAMS", lifecycle_seams.LifecycleSeams())


def _switched_on_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from therapy.server import lifecycle_fault

    monkeypatch.setenv(_ENV, "1")
    app = FastAPI()
    assert lifecycle_fault.install(app) is True
    return TestClient(app)


def test_the_seam_routes_do_not_exist_without_their_switch(
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """Mutation: `install` registers regardless of the switch -> RED."""
    from therapy.server import lifecycle_fault

    monkeypatch.delenv(_ENV, raising=False)
    app = FastAPI()

    assert lifecycle_fault.install(app) is False
    assert {_SEAM_PATH, _STATE_PATH}.isdisjoint(_routes(app))
    assert not [
        record
        for record in _records(broad_log)
        if record.get("event.name") == "test_seam.enabled"
    ]

    from therapy.server.app import app as shipped

    assert {_SEAM_PATH, _STATE_PATH}.isdisjoint(_routes(shipped)), (
        "the shipped app carries the test-only lifecycle seam routes"
    )


def test_a_switched_on_server_warns_that_it_carries_seams(
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO, fresh_seams: None
) -> None:
    del fresh_seams
    with _switched_on_client(monkeypatch):
        pass

    enabled = [
        record
        for record in _records(broad_log)
        if record.get("event.name") == "test_seam.enabled"
    ]
    assert len(enabled) == 1
    assert enabled[0]["severity"] == "WARNING"


def test_a_seam_is_armed_listed_and_released_for_one_page(
    monkeypatch: pytest.MonkeyPatch, fresh_seams: None
) -> None:
    del fresh_seams
    with _switched_on_client(monkeypatch) as raw_client:
        client = cast("HttpTestClient", raw_client)
        armed = client.post(
            _SEAM_PATH,
            json={"name": "fail_promotion", "op": "arm", "client_id": "page-B"},
        )
        listed = client.get(_STATE_PATH)
        released = client.post(
            _SEAM_PATH,
            json={"name": "fail_promotion", "op": "release", "client_id": "page-B"},
        )
        again = client.post(
            _SEAM_PATH,
            json={"name": "fail_promotion", "op": "release", "client_id": "page-B"},
        )

    from therapy.voice.lifecycle_seams import FAIL_PROMOTION_CONTROL_ROOM_S
    from therapy.voice.recovery_policy import failed_return_observation_s

    assert armed.status_code == 200
    assert armed.json() == {
        "name": "fail_promotion",
        "op": "arm",
        "outcome": "armed",
        "deadline_s": failed_return_observation_s() + FAIL_PROMOTION_CONTROL_ROOM_S,
        "held": [],
    }
    assert armed.json()["deadline_s"] >= failed_return_observation_s()
    seams = listed.json()["armed"]
    assert [
        (seam["name"], seam["client_id"], seam["session_id"]) for seam in seams
    ] == [("fail_promotion", "page-B", None)]
    assert 0 < seams[0]["remaining_s"] <= armed.json()["deadline_s"]
    assert released.json()["outcome"] == "released"
    assert again.status_code == 200
    assert again.json()["outcome"] == "not_armed"


def test_a_seam_armed_through_the_route_expires_at_its_deadline(
    monkeypatch: pytest.MonkeyPatch, fresh_seams: None
) -> None:
    del fresh_seams
    with _switched_on_client(monkeypatch) as raw_client:
        client = cast("HttpTestClient", raw_client)
        armed = client.post(
            _SEAM_PATH,
            json={
                "name": "barrier",
                "op": "arm",
                "session_id": "0123456789abcdef0123456789abcdef",
                "deadline_s": 0.05,
            },
        )
        deadline = time.monotonic() + 2.0
        listed: list[object] = [None]
        while listed and time.monotonic() < deadline:
            listed = client.get(_STATE_PATH).json()["armed"]
            time.sleep(0.02)

    assert armed.json()["deadline_s"] == 0.05
    assert listed == []


def test_a_switch_removed_after_startup_refuses_every_seam(
    monkeypatch: pytest.MonkeyPatch, fresh_seams: None
) -> None:
    """The route defers to the registry, which reads this process's own env."""
    del fresh_seams
    with _switched_on_client(monkeypatch) as raw_client:
        client = cast("HttpTestClient", raw_client)
        monkeypatch.delenv(_ENV)
        refused = client.post(
            _SEAM_PATH,
            json={"name": "barrier", "op": "arm", "client_id": "page-B"},
        )

    assert refused.status_code == 403
    assert refused.json()["detail"] == {"reason": "seam_disabled"}


def test_one_page_cannot_arm_the_same_seam_twice(
    monkeypatch: pytest.MonkeyPatch, fresh_seams: None
) -> None:
    del fresh_seams
    body = {"name": "hold_departure_completion", "op": "arm", "client_id": "page-A"}
    with _switched_on_client(monkeypatch) as raw_client:
        client = cast("HttpTestClient", raw_client)
        first = client.post(_SEAM_PATH, json={**body, "deadline_s": 90})
        second = client.post(_SEAM_PATH, json=body)

    assert first.json()["deadline_s"] == 90.0
    assert second.status_code == 409
    assert second.json()["detail"] == {"reason": "already_armed"}


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"name": "barrier", "op": "arm"}, id="no-key"),
        pytest.param(
            {"name": "barrier", "op": "arm", "client_id": "p", "session_id": "s"},
            id="two-keys",
        ),
        pytest.param(
            {"name": "barrier", "op": "arm", "client_id": "p", "deadline_s": 31},
            id="past-the-ceiling",
        ),
        pytest.param(
            {"name": "barrier", "op": "release", "client_id": "p", "deadline_s": 1},
            id="deadline-on-release",
        ),
        pytest.param(
            {"name": "barrier", "op": "arm", "client_id": "not a page"}, id="bad-page"
        ),
        pytest.param({"name": "drop_frame", "op": "arm", "client_id": "p"}, id="name"),
    ],
)
def test_a_malformed_seam_request_is_rejected(
    monkeypatch: pytest.MonkeyPatch, fresh_seams: None, body: dict[str, object]
) -> None:
    del fresh_seams
    with _switched_on_client(monkeypatch) as raw_client:
        client = cast("HttpTestClient", raw_client)
        response = client.post(_SEAM_PATH, json=body)
        listed = client.get(_STATE_PATH).json()["armed"]

    assert response.status_code == 422
    assert listed == []


def test_the_listing_is_refused_once_the_switch_is_gone(
    monkeypatch: pytest.MonkeyPatch, fresh_seams: None
) -> None:
    """No seam route acts without its switch, reads included.

    Mutation: the listing skips the switch -> 200 with the armed keys -> RED.
    """
    del fresh_seams
    with _switched_on_client(monkeypatch) as raw_client:
        client = cast("HttpTestClient", raw_client)
        client.post(_SEAM_PATH, json={"name": "barrier", "op": "arm", "client_id": "p"})
        monkeypatch.delenv(_ENV)
        listed = client.get(_STATE_PATH)

    assert listed.status_code == 403
    assert listed.json()["detail"] == {"reason": "seam_disabled"}


@pytest.fixture
def lifecycle_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Switched on before the app below starts, as the lane's env would be."""
    monkeypatch.setenv(_ENV, "1")


def test_the_serving_app_carries_the_seams_only_while_it_serves(
    lifecycle_switch: None,
    fresh_seams: None,
    broad_log: io.StringIO,
    client: TestClient,
) -> None:
    """The lifespan installs and announces once, and takes both down at shutdown.

    Fixture order matters: the switch, the registry and the log capture are set
    up before `client`, whose lifespan reads all three. Mutation: skip the teardown at shutdown -> the routes and the armed seam
    outlive the app -> RED.
    """
    del lifecycle_switch, fresh_seams
    from therapy.server.app import app as shipped
    from therapy.voice import lifecycle_seams

    http = cast("HttpTestClient", client)
    armed = http.post(
        _SEAM_PATH, json={"name": "barrier", "op": "arm", "client_id": "page-B"}
    )
    serving_routes = _routes(shipped)
    client.__exit__(None, None, None)

    assert armed.status_code == 200
    assert {_SEAM_PATH, _STATE_PATH} <= serving_routes
    assert {_SEAM_PATH, _STATE_PATH}.isdisjoint(_routes(shipped))
    assert lifecycle_seams.SEAMS.armed() == []
    enabled = [
        record
        for record in _records(broad_log)
        if record.get("event.name") == "test_seam.enabled"
    ]
    assert [record.get("severity") for record in enabled] == ["WARNING"]


@pytest.fixture
def stall_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The AC-15 switch, on before the app below starts."""
    monkeypatch.setenv("THERAPY_E2E_STALL_FAULT", "1")


def test_the_serving_app_carries_the_stall_fault_routes_only_while_it_serves(
    stall_switch: None, client: TestClient
) -> None:
    """The lifespan installs AC-15's routes ahead of the static mount, and removes them."""
    del stall_switch
    from therapy.server.app import app as shipped
    from therapy.server.stall_fault import (
        INFERENCE_HELLO_PATH,
        INFERENCE_STALL_FAULT_PATH,
        INFERENCE_SYNTHESIS_STALL_PATH,
        STALL_FAULT_PATH,
    )

    paths = {
        STALL_FAULT_PATH,
        INFERENCE_STALL_FAULT_PATH,
        INFERENCE_HELLO_PATH,
        INFERENCE_SYNTHESIS_STALL_PATH,
    }
    http = cast("HttpTestClient", client)
    refused = http.post(STALL_FAULT_PATH, json={"arm": "python", "seconds": 999})
    serving_routes = _routes(shipped)
    client.__exit__(None, None, None)

    assert refused.status_code == 422, "the route was shadowed by the static mount"
    assert paths <= serving_routes
    assert paths.isdisjoint(_routes(shipped))
