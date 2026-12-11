"""E2E resource-arm settings and opt-in fixture."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import pytest

RESOURCE_ARM_ENV = "THERAPY_E2E_RESOURCE_ARM"
SERVER_CPUS_ENV = "THERAPY_E2E_SERVER_CPUS"
MIN_RUNQUEUE_WAIT_ENV = "THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS"


@dataclass(frozen=True)
class ResourceArmSettings:
    arm_kind: str | None
    server_cpu_prefix: tuple[str, ...]
    minimum_runqueue_wait_ns: int | None


def settings(*, server_cpu_prefix: Sequence[str]) -> ResourceArmSettings:
    """Read and validate the environment variables for one experiment arm."""
    arm_kind = os.environ.get(RESOURCE_ARM_ENV)
    prefix = tuple(server_cpu_prefix)

    minimum: int | None = None
    if arm_kind is None:
        assert not prefix, f"{SERVER_CPUS_ENV} requires {RESOURCE_ARM_ENV}=loaded"
    elif arm_kind == "loaded":
        assert prefix, "the loaded resource arm requires pinned server CPUs"
        minimum_raw = os.environ.get(MIN_RUNQUEUE_WAIT_ENV)
        assert minimum_raw is not None, (
            "the loaded resource arm requires an in-flight runqueue threshold"
        )
        minimum = int(minimum_raw)
        assert minimum > 0
    else:
        assert arm_kind == "quiet", f"unknown resource arm {arm_kind!r}"
        assert not prefix, "the quiet resource arm must not pin server CPUs"
        assert MIN_RUNQUEUE_WAIT_ENV not in os.environ
    return ResourceArmSettings(arm_kind, prefix, minimum)


@pytest.fixture(autouse=True)
def resource_arm() -> None:
    """Validate opt-in E2E arm settings before a test uses an isolated server."""
    # The server launcher performs the container probe when it builds the command.
    # This fixture registers the arm behavior only in the E2E conftest plugin.
    arm_kind = os.environ.get(RESOURCE_ARM_ENV)
    assert arm_kind in {None, "loaded", "quiet"}, (
        f"unknown resource arm {arm_kind!r}"
    )
    return
