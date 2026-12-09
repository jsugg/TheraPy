"""Private handoff from a pytest invocation to the parent that owns its cleanup."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

if __package__:
    from . import compose_test_env
else:
    import compose_test_env

STATE_ENV: Final = "THERAPY_E2E_PROCESS_STATE"
PHASE_DEADLINE_S: Final = 420.0
_REPO = Path(__file__).resolve().parents[2]
#: The scratch root, which `compose.yaml` mounts in the container as `/e2e-tmp`.
_SCRATCH = _REPO / ".e2e-tmp"
_SCRATCH_MOUNT: Final = "/e2e-tmp"
_REAPER = _REPO / "tests" / "utils" / "reap_e2e_server.py"


def publish_deadline(seconds: float, phase: str) -> None:
    """Publish the current phase's hard deadline on the shared host clock."""
    if state := os.environ.get(STATE_ENV):
        directory = Path(state)
        pending = directory / f"deadline-{os.getpid()}"
        pending.write_text(f"{time.monotonic() + seconds}\n{phase}", encoding="utf-8")
        pending.replace(directory / "deadline")


def published_deadline() -> tuple[float, str] | None:
    """The hard deadline published last, and its phase; None outside a supervised run."""
    if state := os.environ.get(STATE_ENV):
        try:
            due, _, phase = (Path(state) / "deadline").read_text(encoding="utf-8").partition("\n")
        except FileNotFoundError:
            return None
        return float(due), phase
    return None


def register_server(data_dir: Path) -> Path | None:
    """Record this server's exact marker before its container exec can start."""
    if state := os.environ.get(STATE_ENV):
        registration = Path(state) / "servers" / data_dir.name
        registration.write_text(str(data_dir), encoding="utf-8")
        return registration
    return None


def stage_helper(source: Path) -> str:
    """Copy a container helper under the scratch root, named by its bytes; its container path.

    The container's `/app/tests` is whichever tree its Compose project mounted,
    not necessarily this one; the scratch copy is this checkout's bytes.
    """
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    name = f"{source.stem}-{digest}.py"
    helpers = _SCRATCH / "helpers"
    helpers.mkdir(parents=True, exist_ok=True)
    staged = helpers / name
    try:
        current = staged.read_bytes()
    except FileNotFoundError:
        current = None
    if current != data:
        pending = helpers / f".{name}.{os.getpid()}.tmp"
        pending.write_bytes(data)
        pending.replace(staged)
        if staged.read_bytes() != data:
            raise RuntimeError(f"staged {name} does not hold the bytes it is named for")
    return f"{_SCRATCH_MOUNT}/helpers/{name}"


@dataclass(frozen=True)
class Reaped:
    """One container reap: the marker gone, a supervisor outliving its grace, the bytes that ran.

    The grace is None when the reap may have run without reporting it.
    """

    gone: bool
    supervisor_grace_expired: bool | None
    reaper_sha256: str | None


def reap_marker(marker: str) -> Reaped:
    """Reap one exact marker with this checkout's reaper, and what that reaper reported.

    A report that cannot be read names no reaper and leaves the grace unknown.
    """
    result = subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "therapy",
            "python",
            "-I",
            stage_helper(_REAPER),
            marker,
        ],
        cwd=_REPO,
        env=compose_test_env.test_compose_environment(cwd=_REPO),
        check=False,
        capture_output=True,
        timeout=30,
    )
    report: object = None
    lines = result.stdout.splitlines()
    if lines:
        try:
            report = json.loads(lines[-1])
        except ValueError:
            report = None
    sha: object = None
    expired: object = None
    if isinstance(report, dict):
        fields = cast(dict[str, object], report)
        sha = fields.get("reaper_sha256")
        expired = fields.get("supervisor_grace_expired")
    if not isinstance(sha, str) or not isinstance(expired, bool):
        sha, expired = None, None
    return Reaped(
        gone=result.returncode == 0,
        supervisor_grace_expired=expired,
        reaper_sha256=sha,
    )


def reap_server(marker: str) -> bool:
    """Return true only when the container confirms the server's marker is gone."""
    return reap_marker(marker).gone
