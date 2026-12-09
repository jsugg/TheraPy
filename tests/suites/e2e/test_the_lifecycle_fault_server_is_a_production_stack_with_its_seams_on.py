"""The lifecycle fault server is a production stack with its seams switched on.

Spec C2 §8 H5 and H6, step S5. `lifecycle_fault_server` is where the lifecycle
carriers (S7 on) fail, hold and release one page's attempts, so before any of
them runs there it has to be what they assume: production mode with warm
models, the two conversation workers H4 gives that lane, the switch
`THERAPY_E2E_LIFECYCLE_FAULT=1` in main's own environment so its seam routes
exist, and a WARNING `test_seam.enabled` in its log saying so.

Real e2e: the production-mode server those carriers use, read from the host. No
browser, because nothing here is about a page.

**Observation window (G-17).** The server's log from its first byte to the
`/ready` request made after the seam round trip; every `worker.warm` and every
`test_seam.enabled` in it counts. The deciding values are printed before any
assertion.

RED at 9a246e1: no such fixture, so the node errors at setup.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Final, cast

import pytest

from tests.suites.e2e.inference_fault import records

pytestmark = pytest.mark.e2e

#: The contract under test, spelled here rather than imported from what it judges.
_SEAM_PATH: Final = "/api/testing/lifecycle-seam"
_STATE_PATH: Final = "/api/testing/lifecycle-seams"
_ENABLED_EVENT: Final = "test_seam.enabled"
#: Spec C2 §8 H4: the lifecycle lane runs two conversation workers.
_EXPECTED_WORKERS: Final = 2
_REQUEST_TIMEOUT_S: Final = 10.0


def _call(
    server: str, path: str, body: dict[str, object] | None = None
) -> tuple[int, Any]:
    request = urllib.request.Request(
        f"{server}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=_REQUEST_TIMEOUT_S) as response:
            return int(response.status), json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", errors="replace")


def test_the_lifecycle_fault_server_carries_its_seams_on_two_warm_workers(
    lifecycle_fault_server: str, lifecycle_fault_server_log_path: Path
) -> None:
    page = f"witness-{uuid.uuid4().hex[:12]}"
    seam = {"name": "fail_promotion", "client_id": page}
    armed = _call(lifecycle_fault_server, _SEAM_PATH, {**seam, "op": "arm"})
    listed = _call(lifecycle_fault_server, _STATE_PATH)
    released = _call(lifecycle_fault_server, _SEAM_PATH, {**seam, "op": "release"})
    ready_status, ready = _call(lifecycle_fault_server, "/ready")
    checks = (
        cast("dict[str, object]", ready.get("checks", {}))
        if ready_status == 200
        else {}
    )

    log = records(lifecycle_fault_server_log_path)
    warm = [record for record in log if record.get("event.name") == "worker.warm"]
    enabled = [record for record in log if record.get("event.name") == _ENABLED_EVENT]
    armed_seams = (
        cast("list[dict[str, object]]", listed[1].get("armed", []))
        if listed[0] == 200
        else []
    )
    deciding = {
        "arm": armed,
        "listed": listed,
        "release": released,
        "ready_status": ready_status,
        "models_readiness": checks.get("models"),
        "workers_readiness": checks.get("workers"),
        "worker_outcomes": [record.get("outcome") for record in warm],
        "worker_indexes": [record.get("index") for record in warm],
        "worker_instances": sorted(
            str(record.get("service.instance.id")) for record in warm
        ),
        "enabled": [(r.get("severity"), r.get("service.instance.id")) for r in enabled],
    }
    print("LIFECYCLE_FAULT_SERVER " + json.dumps(deciding, sort_keys=True), flush=True)

    assert armed[0] == 200, "the seam route is missing: the switch never reached main"
    assert armed[1]["outcome"] == "armed"
    assert [(s.get("name"), s.get("client_id")) for s in armed_seams] == [
        ("fail_promotion", page)
    ]
    assert released[0] == 200
    assert released[1]["outcome"] == "released"
    assert [record.get("severity") for record in enabled] == ["WARNING"], (
        "a server carrying test seams did not say so exactly once at startup"
    )
    assert ready_status == 200
    assert checks.get("models") == "ready", "the lane is not on real, warm models"
    assert checks.get("workers") == "ready"
    assert [record.get("outcome") for record in warm] == [
        "success"
    ] * _EXPECTED_WORKERS, "not one successful warm-up per configured worker"
    assert len({record.get("service.instance.id") for record in warm}) == (
        _EXPECTED_WORKERS
    ), "the lane's workers were not warmed in processes of their own"
