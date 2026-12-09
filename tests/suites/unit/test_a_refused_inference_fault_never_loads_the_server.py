"""Refusing a test-only fault costs the inference service no server import.

The service answers `hello` from its one loop. Its fault frames are refused unless
`THERAPY_E2E_STALL_FAULT=1`, and at e481663 the refusal itself imported
`therapy.server.stall_fault` (FastAPI and some two hundred modules, 0.57 s of CPU
on that loop) to read the switch's name.
"""

from __future__ import annotations

import json
import subprocess
import sys

_REFUSE_IN_A_FRESH_INTERPRETER = """
import json, os, sys
os.environ.pop("THERAPY_E2E_STALL_FAULT", None)
from therapy.inference import stall_fault
refused = [stall_fault.stall_faults_enabled(), stall_fault.hold_the_loop("sleeping", 0.01)]
print(json.dumps({
    "refused": refused,
    "server_modules": sorted(
        name for name in sys.modules
        if name == "fastapi" or name == "therapy.server" or name.startswith("therapy.server.")
    ),
}))
"""


def test_refusing_a_fault_frame_imports_nothing_of_the_server() -> None:
    """Window: one fresh interpreter, from import to both refusals.

    Reddening value: any `fastapi` / `therapy.server*` entry in `sys.modules`
    after the refusals (at e481663: both, with `therapy.server.stall_fault`).
    Mutation: read the switch's name from the server module again -> RED.
    """
    done = subprocess.run(
        [sys.executable, "-c", _REFUSE_IN_A_FRESH_INTERPRETER],
        check=True,
        capture_output=True,
        text=True,
    )
    seen = json.loads(done.stdout.strip().splitlines()[-1])

    assert seen["refused"] == [False, None], seen
    assert seen["server_modules"] == [], seen
