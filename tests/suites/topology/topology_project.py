"""Host-side lifecycle for the fixed, isolated topology Compose project."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
COMPOSE_FILE = REPO_ROOT / "tests" / "suites" /"topology" / "compose.yaml"
PROJECT_NAME = "therapy-turn-path"


@dataclass(frozen=True)
class ComposeProject:
    """Commands scoped to the non-product Compose project."""

    command: tuple[str, ...]

    def run(
        self,
        *arguments: str,
        timeout: float = 180.0,
    ) -> subprocess.CompletedProcess[str]:
        """Run one bounded Compose command and capture diagnostics."""
        return subprocess.run(
            [*self.command, *arguments],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def exec_command(
        self,
        service: str,
        *arguments: str,
    ) -> tuple[str, ...]:
        """Build an exec command that cannot escape this test project."""
        return (*self.command, "exec", "-T", service, *arguments)

    def networks(self, service: str) -> set[str]:
        """Return the running service container's attached Docker networks."""
        container = self.run("ps", "-q", service, timeout=15.0)
        if container.returncode != 0 or not container.stdout.strip():
            pytest.fail(
                f"cannot resolve {service} container:\n"
                f"{container.stdout}{container.stderr}"
            )
        inspected = subprocess.run(
            [
                "docker",
                "inspect",
                "--format",
                "{{json .NetworkSettings.Networks}}",
                container.stdout.strip(),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if inspected.returncode != 0:
            pytest.fail(
                f"cannot inspect {service} networks:\n"
                f"{inspected.stdout}{inspected.stderr}"
            )
        raw: object = json.loads(inspected.stdout)
        if not isinstance(raw, dict):
            pytest.fail(f"invalid docker network inspection for {service}: {raw!r}")
        network_map = cast(dict[object, object], raw)
        if not all(isinstance(name, str) for name in network_map):
            pytest.fail(f"invalid docker network inspection for {service}: {raw!r}")
        return set(cast(dict[str, object], network_map))


def _docker_unavailable_reason() -> str | None:
    """Return a clean skip reason when the Docker engine or Compose is absent."""
    if shutil.which("docker") is None:
        return "Docker CLI is unavailable"
    for command, label in (
        (("docker", "info"), "Docker engine"),
        (("docker", "compose", "version"), "Docker Compose"),
    ):
        try:
            result = subprocess.run(
                command,
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"{label} is unavailable: {exc}"
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            return f"{label} is unavailable: {detail}"
    return None


@pytest.fixture(scope="session")
def topology_project() -> Iterator[ComposeProject]:
    """Start and always destroy the isolated project and its signaling volume."""
    unavailable = _docker_unavailable_reason()
    if unavailable is not None:
        pytest.skip(unavailable)

    project = ComposeProject(
        (
            "docker",
            "compose",
            "-p",
            PROJECT_NAME,
            "-f",
            str(COMPOSE_FILE),
        )
    )
    project.run("down", "-v", "--remove-orphans", timeout=60.0)
    try:
        started = project.run(
            "up",
            "--build",
            "--detach",
            "--wait",
            "--wait-timeout",
            "180",
            timeout=300.0,
        )
        if started.returncode != 0:
            pytest.fail(
                "isolated topology project failed to start:\n"
                f"{started.stdout}{started.stderr}"
            )
        yield project
    finally:
        stopped = project.run(
            "down",
            "-v",
            "--remove-orphans",
            timeout=120.0,
        )
        if stopped.returncode != 0:
            pytest.fail(
                "isolated topology project failed to tear down:\n"
                f"{stopped.stdout}{stopped.stderr}"
            )
