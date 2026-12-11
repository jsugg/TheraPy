"""Importing the server app installs no test-only fault route.

Conversation workers import `therapy.server.app` too (telemetry's FastAPI hook),
and they inherit the e2e lanes' switches. A route installed as an import side
effect therefore lands in every worker's copy of the app; test-only routes
belong to the serving process's lifespan alone.
"""

from __future__ import annotations

import json
import subprocess
import sys

_IMPORT_WITH_EVERY_SWITCH = """
import json, os
os.environ["THERAPY_E2E_STALL_FAULT"] = "1"
os.environ["THERAPY_E2E_LIFECYCLE_FAULT"] = "1"
import therapy.server.app as served
print(json.dumps(sorted(
    str(getattr(route, "path", ""))
    for route in served.app.routes
    if str(getattr(route, "path", "")).startswith("/api/testing/")
)))
"""


def test_importing_the_server_app_installs_no_stall_fault_route() -> None:
    """Mutation: install the stall-fault routes at import again -> RED."""
    done = subprocess.run(
        [sys.executable, "-c", _IMPORT_WITH_EVERY_SWITCH],
        check=True,
        capture_output=True,
        text=True,
    )
    installed = json.loads(done.stdout.strip().splitlines()[-1])

    assert [
        path for path in installed if "stall-fault" in path or "inference-" in path
    ] == []
