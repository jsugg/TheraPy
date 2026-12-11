"""The switch for the e2e lane's stall faults, where reading it costs nothing.

The server installs its fault routes under it and the inference service refuses
fault frames without it. A leaf, so that a refusal on the service's loop imports
neither the server module nor FastAPI with it.
"""

from __future__ import annotations

import os
from typing import Final

STALL_FAULT_ENV: Final = "THERAPY_E2E_STALL_FAULT"


def stall_faults_enabled() -> bool:
    """Whether the e2e lane switched this process's test-only stall faults on."""
    return os.environ.get(STALL_FAULT_ENV) == "1"
