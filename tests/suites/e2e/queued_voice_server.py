"""Regular support for the queued-voice production fixture, without plugin imports.

The fixture supplies `_production_env(...)` itself so its production-kind report
is still populated by the pytest plugin. This module owns only the bounded
launch shape shared with its unit contract.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

from tests.utils.isolated_server import _serve_isolated
from therapy.server.lifecycle_fault import LIFECYCLE_FAULT_ENV
from therapy.server.stall_fault import STALL_FAULT_ENV

QUEUED_VOICE_FAULT_ENV: Final[Mapping[str, str]] = {
    STALL_FAULT_ENV: "1",
    LIFECYCLE_FAULT_ENV: "1",
    # B's ~55 s held batch outlives the shipped45s setting; the carrier keeps
    # its established90s setting without changing the production default.
    "THERAPY_INFERENCE_HANG_SYNTHESIS_S": "90",
}


def serve_queued_voice_fault(
    data_dir: Path, log_path: Path, *, production_env: Mapping[str, str]
) -> Iterator[str]:
    """Launch real warmed supervised models using the fixture's accounted env."""
    yield from _serve_isolated(
        data_dir,
        test_mode=False,
        wait_for_warm_models=True,
        log_path=log_path,
        supervised=True,
        extra_env=production_env,
    )
