#!/usr/bin/env -S uv run python
"""Run calibrated, load-sensitive E2E experiments (spec G-2x)."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from types import FrameType
from typing import cast

# A sibling either way this file runs: as a script, or as `tests.scripts.loaded_arm`.
if __package__:
    from ..utils.marker_processes import primary_role
    from . import compose_test_env, e2e_disk_guard
    from .e2e_process_state import reap_marker
else:
    import compose_test_env
    import e2e_disk_guard
    from e2e_process_state import reap_marker

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
    primary_role = importlib.import_module("marker_processes").primary_role

REPO = Path(__file__).resolve().parents[2]
E2E_TMP = REPO / ".e2e-tmp"
RUN_ROOT = E2E_TMP / "loaded-arm"
MANIFEST_NAME = "manifest.json"
ARM_EVIDENCE_NAME = "resource-arm-server.json"
#: Handed to every server an iteration starts (`tests/utils/isolated_server.py`):
#: the iteration's identity, and the file each launch is appended to before it runs.
RUN_ID_ENV = "THERAPY_E2E_RUN_ID"
LAUNCH_RECORD_ENV = "THERAPY_E2E_LAUNCH_RECORD"
#: A supervised server's in-container samples of every main-process incarnation.
RESOURCE_WATCH_NAME = "resource-watch.jsonl"
#: Each interpreter's own record of importing `therapy` (`tests/utils/e2e_source_witness.py`),
#: and, under it, each main process's record of the startup attempt it announced.
SOURCE_IMPORTS = "source-imports"
INCARNATIONS = "incarnations"
#: Where a supervised server's watchdog (`scripts/watchdog.py`) logs each start it made.
SERVER_LOG_NAME = "server.log"
#: The helper, witness, inspector and reaper whose loaded bytes an official run must match.
LOADED_FILES = (
    "isolated_server",
    "e2e_source_witness",
    "marker_processes",
    "reap_e2e_server",
)
#: The fixture's record of a resource-arm server's reaps (`isolated_server.TEARDOWN_FILE`).
TEARDOWN_NAME = "teardown.json"
ASSERTION_PREFIX = "GATE_ASSERTION "
SCHEMA_VERSION = 2


class Mode(StrEnum):
    """Supported G-2x experiment modes."""

    CALIBRATE = "calibrate"
    CLASSIFY = "classify"
    CERTIFY = "certify"
    SWEEP = "sweep"
    MUTATE = "mutate"


class ArmKind(StrEnum):
    """Resource state for one experiment phase."""

    LOADED = "loaded"
    QUIET = "quiet"


class Outcome(StrEnum):
    """Admissibility and assertion result for a run."""

    PASS = "PASS"
    RED = "RED"
    HOLE = "HOLE"
    VOID = "VOID"
    VOID_SETUP = "VOID_SETUP"
    #: Every failure was a void the worker certified (`tests/utils/gate_void.py`).
    VOID_DECLARED = "VOID_DECLARED"


@dataclass(frozen=True)
class ArmDefinition:
    """A named, immutable hostile-arm definition."""

    arm_id: str
    server_cpus: str
    calibration_target: str
    minimum_runqueue_wait_ns: int


@dataclass(frozen=True)
class Phase:
    """One ordered arm phase and its fixed iteration count."""

    arm: ArmKind
    iterations: int


@dataclass(frozen=True)
class PytestCounts:
    """Terminal pytest outcome counts."""

    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    xfailed: int = 0
    xpassed: int = 0
    deselected: int = 0

    @property
    def executed(self) -> int:
        """Return collected items for which pytest emitted an outcome."""
        return (
            self.passed
            + self.failed
            + self.errors
            + self.skipped
            + self.xfailed
            + self.xpassed
        )


@dataclass(frozen=True)
class CommandResult:
    """Captured result from one child process."""

    returncode: int
    output: str


@dataclass(frozen=True)
class IterationResult:
    """Machine-readable facts for one pytest iteration."""

    arm: str
    iteration: int
    outcome: str
    reason: str
    returncode: int
    seconds: float
    collected: int
    executed: int
    passed: int
    failed: int
    errors: int
    skipped: int
    xfailed: int
    xpassed: int
    deselected: int
    assertion_evaluated: int
    assertion_passed: bool | None
    log_path: str
    log_sha256: str
    log_size_bytes: int
    artifact_dirs: list[str]
    arm_evidence: list[dict[str, object]]
    pruned_artifacts: list[dict[str, object]]
    argv: list[str]
    #: The certified voids of a VOID_DECLARED iteration: their nodes, kinds,
    #: classes and reasons name the hole a caller's re-run cap compares.
    void_signals: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    #: The parent's reap of every server this iteration launched, once its child returned.
    cleanup: dict[str, object] | None = None


ARM_DEFINITIONS = {
    "server-cpu-starved-v1": ArmDefinition(
        arm_id="server-cpu-starved-v1",
        server_cpus="0-1",
        calibration_target=(
            "tests/suites/e2e/"
            "test_a_new_conversation_is_warm_before_the_first_press.py::"
            "test_a_press_before_warm_loses_nothing_and_shows_no_waiting_state"
        ),
        minimum_runqueue_wait_ns=1_000_000,
    )
}
SAFE_ENV_KEYS = (
    "PLAYWRIGHT_BROWSERS_PATH",
    "PYTHONHASHSEED",
    "THERAPY_EXECUTOR",
    "THERAPY_LLM",
    "THERAPY_LLM_MODEL",
    "THERAPY_MODEL_WORKERS",
)
_SUMMARY_RE = re.compile(
    r"(?P<count>\d+) (?P<kind>passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b"
)
_TERMINAL_SUMMARY_RE = re.compile(
    r"^(?:(?:\d+) (?:passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?)"
    r"(?:,\s*|\s+))+in \d+(?:\.\d+)?s(?: \([^)]*\))?$"
)
_COLLECTED_RE = re.compile(r"(?P<count>\d+) tests? collected\b")
_ASSERTION_RE = re.compile(r"GATE_ASSERTION\s+(?P<body>\{[^\n]*\})")
#: The plugin's line per certified void, and pytest's exit for a session whose
#: only failures were certified voids (spec ruling 2026-11-08 (3)).
_GATE_VOID_RE = re.compile(r"^GATE_VOID (?P<body>\{.*\})$", re.MULTILINE)
#: The line each isolated server's teardown adds to pytest's terminal summary.
_SERVER_REPORT_RE = re.compile(
    r"^E2E artifacts: (?:trimmed|kept) (?P<path>.+?) freed=", re.MULTILINE
)
PYTEST_VOID_EXIT = 98
#: This runner's exit for a declared void: re-run it, or repair the setup first.
VOID_CLASS_EXIT: Mapping[str, int] = {"rerun": 98, "setup": 95}


class PreflightError(RuntimeError):
    """The requested experiment is inadmissible before the SUT starts."""


class EvidenceError(ValueError):
    """A resource-arm evidence record violates its correlation contract."""


class RetentionError(RuntimeError):
    """A generated artifact cannot be reduced without risking evidence."""


def _object_dict(value: object) -> dict[str, object] | None:
    """Validate a decoded JSON object before narrowing its key/value types."""
    if not isinstance(value, dict):
        return None
    raw = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in raw):
        return None
    return cast(dict[str, object], raw)


def _object_list(value: object) -> list[object] | None:
    """Validate a decoded JSON array before narrowing its element type."""
    if not isinstance(value, list):
        return None
    return cast(list[object], value)


def prune_artifact_payloads(artifact_dirs: Sequence[Path]) -> list[dict[str, object]]:
    """Delete regenerable model caches while preserving each run's evidence.

    Args:
        artifact_dirs: Data directories of the servers this iteration started.

    Returns:
        Records identifying each removed cache and its apparent byte count.

    Raises:
        RetentionError: An artifact cannot be proven safe to prune.
    """
    scratch = E2E_TMP.resolve()
    pruned: list[dict[str, object]] = []
    for artifact_dir in artifact_dirs:
        if artifact_dir.is_symlink():
            raise RetentionError(f"refusing to prune symlinked artifact: {artifact_dir}")
        try:
            artifact = artifact_dir.resolve()
        except OSError as exc:
            raise RetentionError(f"cannot resolve artifact directory: {artifact_dir}") from exc
        if artifact.parent != scratch:
            raise RetentionError(
                f"artifact directory is outside the E2E scratch root: {artifact_dir}"
            )
        models = artifact / "models"
        if models.is_symlink():
            raise RetentionError(f"refusing to prune symlinked model cache: {models}")
        if not models.exists():
            continue
        if not models.is_dir():
            raise RetentionError(f"model cache is not a directory: {models}")
        try:
            size = 0
            for entry in models.rglob("*"):
                if entry.is_symlink():
                    raise RetentionError(
                        f"refusing to prune model cache containing symlink: {entry}"
                    )
                if entry.is_file():
                    size += entry.stat().st_size
            shutil.rmtree(models)
        except OSError as exc:
            raise RetentionError(f"cannot prune model cache: {models}") from exc
        pruned.append({"apparent_bytes": size, "path": _display_path(models)})
    return pruned


def is_official(mode: Mode) -> bool:
    """Whether ``mode`` may be cited as evidence about committed source."""
    return mode is not Mode.MUTATE


def mode_plan(mode: Mode) -> tuple[Phase, ...]:
    """Return the fixed arm order and counts for ``mode``."""
    plans = {
        Mode.CALIBRATE: (Phase(ArmKind.LOADED, 3),),
        Mode.CLASSIFY: (Phase(ArmKind.LOADED, 3), Phase(ArmKind.QUIET, 3)),
        Mode.CERTIFY: (Phase(ArmKind.LOADED, 10), Phase(ArmKind.QUIET, 3)),
        Mode.SWEEP: (Phase(ArmKind.LOADED, 3),),
        Mode.MUTATE: (Phase(ArmKind.LOADED, 1),),
    }
    return plans[mode]


def parse_cpu_set(value: str) -> frozenset[int]:
    """Parse Linux CPU-list syntax into a validated set."""
    cpus: set[int] = set()
    if not value.strip():
        raise ValueError("CPU set must not be empty")
    for raw_part in value.split(","):
        part = raw_part.strip()
        if re.fullmatch(r"\d+", part):
            cpus.add(int(part))
            continue
        match = re.fullmatch(r"(\d+)-(\d+)", part)
        if match is None:
            raise ValueError(f"invalid CPU-list component: {part!r}")
        start, end = (int(group) for group in match.groups())
        if start > end:
            raise ValueError(f"descending CPU range: {part!r}")
        cpus.update(range(start, end + 1))
    return frozenset(cpus)


def parse_pytest_counts(output: str) -> PytestCounts | None:
    """Parse pytest's terminal summary, returning ``None`` if it is absent."""
    non_empty = [line.strip() for line in output.splitlines() if line.strip()]
    if not non_empty:
        return None
    summary = non_empty[-1].strip("=").strip()
    if _TERMINAL_SUMMARY_RE.fullmatch(summary) is None:
        return None
    matches = list(_SUMMARY_RE.finditer(summary))
    if not matches:
        return None
    values = {
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "xfailed": 0,
        "xpassed": 0,
        "deselected": 0,
    }
    for match in matches:
        kind = match.group("kind")
        key = "errors" if kind in {"error", "errors"} else kind
        values[key] = int(match.group("count"))
    return PytestCounts(**values)


def parse_assertion_markers(
    output: str, assertion_id: str
) -> tuple[int, bool | None, bool]:
    """Return matching count, pass fact, and malformed-marker presence.

    A node may emit several binding claims under one AC id (AC-4 emits 12); the
    AC reds when ANY of them fails, so the pass fact is all() over the set.
    """
    passed_values: list[bool] = []
    malformed = False
    for match in _ASSERTION_RE.finditer(output):
        try:
            decoded: object = json.loads(match.group("body"))
        except json.JSONDecodeError:
            malformed = True
            continue
        value = _object_dict(decoded)
        if value is None:
            malformed = True
            continue
        identity = value.get("ac", value.get("id"))
        if identity != assertion_id:
            continue
        passed = value.get("passed")
        if value.get("evaluated") is not True or not isinstance(passed, bool):
            malformed = True
            continue
        passed_values.append(passed)
    passed = all(passed_values) if passed_values else None
    return len(passed_values), passed, malformed


def parse_declared_voids(output: str) -> list[dict[str, object]] | None:
    """The certified voids an iteration printed; None when any line is unreadable."""
    signals: list[dict[str, object]] = []
    for match in _GATE_VOID_RE.finditer(output):
        try:
            decoded: object = json.loads(match.group("body"))
        except json.JSONDecodeError:
            return None
        signal = _object_dict(decoded)
        if signal is None or not all(
            isinstance(signal.get(key), str) for key in ("class", "kind", "node", "reason")
        ) or signal["class"] not in VOID_CLASS_EXIT:
            return None
        signals.append(signal)
    return signals


def _a_binding_marker_failed(output: str) -> bool:
    """N4 for a run without capture (`-s`): any evaluated marker that did not pass."""
    for match in _ASSERTION_RE.finditer(output):
        try:
            decoded: object = json.loads(match.group("body"))
        except json.JSONDecodeError:
            return True
        value = _object_dict(decoded)
        if value is None or (
            value.get("evaluated") is True and value.get("passed") is not True
        ):
            return True
    return False


def _declared_void(result: CommandResult, counts: PytestCounts) -> str | None:
    """Why every failure of this iteration is a certified void, or None.

    Read before HOLE/RED, and only on pytest's own 98 with one certified signal
    per failed or errored item. This runner passes `-s`, so the worker left N4
    to its reader: a binding marker that failed beside the void makes it a red.
    """
    if result.returncode != PYTEST_VOID_EXIT:
        return None
    signals = parse_declared_voids(result.output)
    if (
        not signals
        or len(signals) != counts.failed + counts.errors
        or _a_binding_marker_failed(result.output)
    ):
        return None
    return "; ".join(
        f"declared {signal['kind']} ({signal['class']}): {signal['node']}: "
        f"{signal['reason']}"
        for signal in signals
    )


def classify_iteration(
    *,
    result: CommandResult,
    collected: int,
    assertion_id: str | None,
    arm_evidence_valid: bool,
    arm_evidence_problem: str | None = None,
) -> tuple[Outcome, str, PytestCounts, int, bool | None]:
    """Classify one iteration without guessing an AC failure's mechanism."""
    counts = parse_pytest_counts(result.output)
    if counts is None:
        return Outcome.VOID, "pytest terminal summary missing", PytestCounts(), 0, None
    if counts.executed != collected:
        return (
            Outcome.VOID,
            f"collected {collected} but executed {counts.executed}",
            counts,
            0,
            None,
        )
    if counts.deselected or counts.skipped or counts.xfailed or counts.xpassed:
        return Outcome.VOID, "skip/xfail/deselection is inadmissible", counts, 0, None
    if not arm_evidence_valid:
        reason = "resource-arm evidence missing or mismatched"
        if arm_evidence_problem:
            reason = f"{reason}: {arm_evidence_problem}"
        return Outcome.VOID, reason, counts, 0, None
    if (declared := _declared_void(result, counts)) is not None:
        evaluated = (
            parse_assertion_markers(result.output, assertion_id)[0]
            if assertion_id is not None
            else 0
        )
        return Outcome.VOID_DECLARED, declared, counts, evaluated, None
    if assertion_id is None:
        if counts.errors:
            return Outcome.HOLE, "pytest reported an error", counts, 0, None
        if counts.failed or result.returncode != 0:
            return Outcome.RED, "pytest reported a failure", counts, 0, None
        if counts.passed != collected:
            return Outcome.VOID, "not every collected item passed", counts, 0, None
        return Outcome.PASS, "all collected items passed", counts, 0, None
    evaluated, assertion_passed, malformed = parse_assertion_markers(
        result.output, assertion_id
    )
    # A multi-claim node emits several markers per collected item; the only
    # reconciliation that matters is at least one marker per item.
    if malformed or evaluated < collected or assertion_passed is None:
        if counts.failed or counts.errors or result.returncode != 0:
            return Outcome.HOLE, "binding assertion marker missing or invalid", counts, evaluated, None
        return Outcome.VOID, "assertion marker reconciliation failed", counts, evaluated, None
    if counts.errors:
        return Outcome.HOLE, "pytest errored after assertion evaluation", counts, evaluated, assertion_passed
    if counts.failed or result.returncode != 0:
        if assertion_passed:
            return Outcome.HOLE, "failure was unrelated to the passing binding assertion", counts, evaluated, True
        return Outcome.RED, "binding assertion reported failed", counts, evaluated, False
    if not assertion_passed:
        return Outcome.VOID, "failed assertion marker contradicts pytest pass", counts, evaluated, False
    if counts.passed != collected:
        return Outcome.VOID, "not every collected item passed", counts, evaluated, True
    return Outcome.PASS, "binding assertion and pytest passed", counts, evaluated, True


def should_continue(mode: Mode, outcome: Outcome) -> bool:
    """Return whether another predeclared iteration may run."""
    if outcome in {Outcome.HOLE, Outcome.VOID, Outcome.VOID_SETUP, Outcome.VOID_DECLARED}:
        return False
    return mode is Mode.CLASSIFY or outcome is Outcome.PASS


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _display_path(path: Path) -> str:
    """Prefer repository-relative evidence paths without rejecting external paths."""
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def _compatibility_source(compatibility: Mapping[str, object]) -> object:
    values = _object_dict(compatibility.get("values"))
    if values is None or "source" not in values:
        raise PreflightError("compatibility source fingerprint is missing")
    return values["source"]


def _selected_source_tree() -> Path | None:
    """Return ``THERAPY_E2E_SOURCE_TREE`` when set, else ``None``."""
    selected = os.environ.get("THERAPY_E2E_SOURCE_TREE", "").strip()
    if not selected:
        return None
    root = Path(selected).resolve()
    if not root.is_dir():
        raise PreflightError(f"THERAPY_E2E_SOURCE_TREE is not a directory: {selected}")
    return root


def _run_capture(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> str:
    directory = REPO if cwd is None else cwd
    try:
        if tuple(argv[:3]) in {("docker", "compose", "exec"), ("docker", "compose", "ps")}:
            env = compose_test_env.test_compose_environment(environment=env, cwd=directory)
        result = subprocess.run(
            list(argv),
            cwd=directory,
            env=None if env is None else dict(env),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PreflightError(f"command failed to start or finish: {argv[0]}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise PreflightError(f"command failed ({result.returncode}): {' '.join(argv)}: {detail}")
    return result.stdout.strip()


def _tree_fingerprint(root: Path) -> dict[str, object]:
    """Fingerprint one git checkout's HEAD, status, and tracked+non-ignored files."""
    head = _run_capture(["git", "rev-parse", "HEAD"], cwd=root)
    status = _run_capture(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=root,
    )
    paths_raw = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if paths_raw.returncode != 0:
        raise PreflightError("could not enumerate source files")
    digest = hashlib.sha256()
    paths = sorted(filter(None, paths_raw.stdout.split(b"\0")))
    for raw_path in paths:
        path = root / os.fsdecode(raw_path)
        digest.update(raw_path)
        digest.update(b"\0")
        if path.is_symlink():
            digest.update(b"L")
            digest.update(os.fsencode(os.readlink(path)))
        elif path.is_file():
            digest.update(b"F")
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
        else:
            digest.update(b"MISSING")
        digest.update(b"\0")
    return {
        "head": head,
        "dirty": bool(status),
        "status_sha256": _sha256_bytes(status.encode()),
        "working_tree_sha256": digest.hexdigest(),
    }


def _source_state() -> dict[str, object]:
    """Fingerprint REPO, plus ``THERAPY_E2E_SOURCE_TREE`` under ``source_tree`` when set."""
    state = _tree_fingerprint(REPO)
    selected = _selected_source_tree()
    if selected is not None and selected != REPO.resolve():
        state["source_tree"] = _tree_fingerprint(selected)
    return state


def require_clean_source(source: Mapping[str, object], *, mode: Mode) -> None:
    """Official experiments require an immutable committed source state.

    A G-14 mutation run is deliberately dirty, so cleanliness cannot be its
    precondition. Provenance survives regardless: ``_source_state`` hashes every
    tracked and untracked non-ignored file, so a mutated tree is still named
    exactly in the manifest.
    """
    if not is_official(mode):
        return
    if source.get("dirty") is not False:
        raise PreflightError("official loaded-arm runs require a clean working tree")


def _browser_state() -> dict[str, object]:
    """Capture every Chromium identity the E2E harness can launch."""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            executable_path = playwright.chromium.executable_path
            versions: dict[str, str] = {}
            for identity, channel in (
                ("bundled", None),
                ("chromium_channel", "chromium"),
                ("chrome_channel", "chrome"),
            ):
                browser = playwright.chromium.launch(headless=True, channel=channel)
                try:
                    versions[identity] = browser.version
                finally:
                    browser.close()
    except Exception as exc:
        raise PreflightError("could not inspect every Playwright Chromium runtime") from exc
    if not executable_path or len(versions) != 3 or not all(versions.values()):
        raise PreflightError("Playwright Chromium identities are incomplete")
    return {
        "bundled": {
            "executable_path": executable_path,
            "version": versions["bundled"],
        },
        "channels": {
            "chromium": versions["chromium_channel"],
            "chrome": versions["chrome_channel"],
        },
    }


def _container_state() -> dict[str, object]:
    container_id = _run_capture(["docker", "compose", "ps", "-q", "therapy"])
    if not container_id:
        raise PreflightError("therapy container is not running")
    raw_inspect = _run_capture(["docker", "inspect", container_id])
    try:
        decoded: object = json.loads(raw_inspect)
    except json.JSONDecodeError as exc:
        raise PreflightError("docker inspect returned invalid JSON") from exc
    inspected = _object_list(decoded)
    if inspected is None or len(inspected) != 1:
        raise PreflightError("docker inspect did not return exactly one container")
    item = _object_dict(inspected[0])
    if item is None:
        raise PreflightError("docker inspect container record is invalid")
    config = _object_dict(item.get("Config"))
    host_config = _object_dict(item.get("HostConfig"))
    if config is None or host_config is None:
        raise PreflightError("docker inspect omitted container configuration")
    cgroup = _run_capture(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "therapy",
            "sh",
            "-c",
            "cat /sys/fs/cgroup/cpuset.cpus.effective; cat /sys/fs/cgroup/memory.max",
        ]
    ).splitlines()
    if len(cgroup) != 2:
        raise PreflightError("container cgroup evidence is incomplete")
    memory_text = cgroup[1].strip()
    memory_max = None if memory_text == "max" else int(memory_text)
    runtime = _run_capture(["docker", "version", "--format", "{{.Server.Version}}"])
    return {
        "container_id": container_id,
        "image_id": item.get("Image"),
        "image_name": config.get("Image"),
        "configured_memory_bytes": host_config.get("Memory"),
        "configured_cpuset": host_config.get("CpusetCpus"),
        "effective_cpus": cgroup[0].strip(),
        "memory_max_bytes": memory_max,
        "runtime_version": runtime,
    }


def _compatibility(arm: ArmDefinition, python: str, *, mode: Mode) -> dict[str, object]:
    source = _source_state()
    require_clean_source(source, mode=mode)
    container = _container_state()
    requested = parse_cpu_set(arm.server_cpus)
    effective_text = container["effective_cpus"]
    if not isinstance(effective_text, str):
        raise PreflightError("container effective CPU set is invalid")
    effective = parse_cpu_set(effective_text)
    if not requested < effective:
        raise PreflightError("loaded arm must be a non-empty strict subset of container CPUs")
    python_version = _run_capture(
        [python, "-c", "import platform; print(platform.python_version())"]
    )
    values: dict[str, object] = {
        "arm": {
            "id": arm.arm_id,
            "requested_server_cpus": arm.server_cpus,
            "minimum_runqueue_wait_ns": arm.minimum_runqueue_wait_ns,
            "calibration_target": arm.calibration_target,
        },
        "source": source,
        "host": {
            "node": platform.node(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "container": container,
        "runner_sha256": _sha256_file(Path(__file__)),
        "harness_sha256": _sha256_file(REPO / "tests/suites/e2e/conftest.py"),
        "isolated_server_sha256": _sha256_file(REPO / "tests/utils/isolated_server.py"),
        # Which keys every isolated server launch unsets comes from here.
        "gate_profile_sha256": _sha256_file(REPO / "tests/scripts/e2e_gate_profile.py"),
        "marker_processes_sha256": _sha256_file(REPO / "tests/utils/marker_processes.py"),
        "e2e_source_witness_sha256": _sha256_file(REPO / "tests/utils/e2e_source_witness.py"),
        "reap_e2e_server_sha256": _sha256_file(REPO / "tests/utils/reap_e2e_server.py"),
        "python": {"executable": python, "version": python_version},
        "chromium": _browser_state(),
        "environment": {key: os.environ[key] for key in SAFE_ENV_KEYS if key in os.environ},
    }
    return {"values": values, "sha256": _sha256_bytes(_json_bytes(values))}


def environment_sha256(compatibility: Mapping[str, object]) -> str:
    """Fingerprint only the conditions a baseline may pin, excluding source identity.

    Host, container, interpreter, browser, runner and harness all change timing.
    Source identity does not belong in that set: it is provenance, and folding it
    in makes every baseline stale the moment any file changes.
    """
    values = _object_dict(compatibility.get("values"))
    if values is None:
        raise PreflightError("compatibility values are missing")
    return _sha256_bytes(_json_bytes({k: v for k, v in values.items() if k != "source"}))


def _repo_contained_path(value: str, label: str) -> Path:
    """Resolve an evidence path while rejecting traversal and symlink escapes."""
    candidate = Path(value)
    resolved = (candidate if candidate.is_absolute() else REPO / candidate).resolve()
    selected = _selected_source_tree()
    allowed_roots = (REPO.resolve(),) if selected is None else (REPO.resolve(), selected)
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise PreflightError(f"baseline {label} escapes the repository")
    return resolved


def validate_baseline(
    baseline: object,
    *,
    arm: ArmDefinition,
    compatibility: Mapping[str, object],
    mode: Mode,
) -> None:
    """Reject any baseline that is not a matching green calibration."""
    manifest = _object_dict(baseline)
    if manifest is None:
        raise PreflightError("baseline manifest must be a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise PreflightError("baseline schema version is incompatible")
    if manifest.get("mode") != Mode.CALIBRATE.value or manifest.get("status") != Outcome.PASS.value:
        raise PreflightError("baseline is not a green calibration")
    if manifest.get("target") != arm.calibration_target:
        raise PreflightError("baseline used a non-canonical calibration target")
    if manifest.get("collected") != 1:
        raise PreflightError("baseline must collect exactly one node")
    node_ids = _object_list(manifest.get("node_ids"))
    if node_ids != [arm.calibration_target]:
        raise PreflightError("baseline node_ids do not match the canonical target")
    if manifest.get("assertion_id") is not None:
        raise PreflightError("calibration baseline must not name an AC assertion")
    plan = _object_list(manifest.get("plan"))
    expected_plan: list[object] = [{"arm": ArmKind.LOADED.value, "iterations": 3}]
    if plan != expected_plan:
        raise PreflightError("baseline plan is not loaded 3x")
    arm_value = _object_dict(manifest.get("arm"))
    expected_arm: dict[str, object] = {
        "id": arm.arm_id,
        "requested_server_cpus": arm.server_cpus,
        "minimum_runqueue_wait_ns": arm.minimum_runqueue_wait_ns,
        "calibration_target": arm.calibration_target,
    }
    if arm_value != expected_arm:
        raise PreflightError("baseline arm does not match")
    recorded_compatibility = _object_dict(manifest.get("compatibility"))
    if recorded_compatibility is None:
        raise PreflightError("baseline compatibility fingerprint is missing")
    if is_official(mode):
        if recorded_compatibility.get("sha256") != compatibility.get("sha256"):
            raise PreflightError("baseline compatibility fingerprint is stale")
        if recorded_compatibility != dict(compatibility):
            raise PreflightError("baseline compatibility body does not match fingerprint")
    elif environment_sha256(recorded_compatibility) != environment_sha256(compatibility):
        raise PreflightError("baseline environment fingerprint is stale")
    values = _object_dict(compatibility.get("values"))
    python_value = None if values is None else _object_dict(values.get("python"))
    python = None if python_value is None else python_value.get("executable")
    if not isinstance(python, str):
        raise PreflightError("compatibility Python executable is missing")
    expected_argv = _pytest_argv(python, arm.calibration_target)
    runs = _object_list(manifest.get("runs"))
    if runs is None or len(runs) != 3:
        raise PreflightError("baseline does not contain three calibration runs")
    for iteration, run in enumerate(runs, start=1):
        run_value = _object_dict(run)
        if run_value is None:
            raise PreflightError("baseline run is not an object")
        required = {
            "arm": ArmKind.LOADED.value,
            "iteration": iteration,
            "outcome": Outcome.PASS.value,
            "returncode": 0,
            "collected": 1,
            "executed": 1,
            "passed": 1,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "xfailed": 0,
            "xpassed": 0,
            "deselected": 0,
            "assertion_evaluated": 0,
            "assertion_passed": None,
        }
        if any(run_value.get(key) != expected for key, expected in required.items()):
            raise PreflightError(f"baseline run {iteration} is shallow or inconsistent")
        if run_value.get("argv") != expected_argv:
            raise PreflightError(f"baseline run {iteration} argv is not canonical")
        artifact_dirs = _object_list(run_value.get("artifact_dirs"))
        if artifact_dirs is None or len(artifact_dirs) != 1 or not isinstance(
            artifact_dirs[0], str
        ):
            raise PreflightError(f"baseline run {iteration} needs one artifact dir")
        artifact_dir = _repo_contained_path(artifact_dirs[0], "artifact dir")
        if (
            artifact_dir.parent != (REPO / ".e2e-tmp").resolve()
            or not artifact_dir.name.startswith("real-voice-")
        ):
            raise PreflightError(
                f"baseline run {iteration} artifact dir is not canonical"
            )
        inline_evidence = _object_list(run_value.get("arm_evidence"))
        if inline_evidence is None or len(inline_evidence) != 1:
            raise PreflightError(f"baseline run {iteration} resource evidence is missing")
        try:
            validate_resource_evidence(
                inline_evidence[0],
                artifact_dir=artifact_dir,
                arm=arm,
                arm_kind=ArmKind.LOADED,
                compatibility=compatibility,
            )
        except EvidenceError as exc:
            raise PreflightError(
                f"baseline run {iteration} resource evidence is invalid: {exc}"
            ) from exc
        if _object_list(run_value.get("pruned_artifacts")) is None:
            raise PreflightError(
                f"baseline run {iteration} retention evidence is missing"
            )
        if (artifact_dir / "models").exists():
            raise PreflightError(
                f"baseline run {iteration} retained a per-run model cache"
            )
        log_value = run_value.get("log_path")
        if not isinstance(log_value, str):
            raise PreflightError(f"baseline run {iteration} log path is missing")
        log_path = _repo_contained_path(log_value, "log")
        if not log_path.is_file():
            raise PreflightError(f"baseline run {iteration} log is missing")
        size = run_value.get("log_size_bytes")
        digest = run_value.get("log_sha256")
        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size != log_path.stat().st_size
            or not isinstance(digest, str)
            or digest != _sha256_file(log_path)
        ):
            raise PreflightError(f"baseline run {iteration} log integrity failed")


def _load_baseline(path: Path) -> tuple[object, str]:
    try:
        raw = path.read_bytes()
        decoded: object = json.loads(raw)
        return decoded, _sha256_bytes(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightError(f"baseline cannot be read: {path}") from exc


def _collect_target(python: str, target: str) -> tuple[int, list[str]]:
    argv = [
        python,
        "-m",
        "pytest",
        "-m",
        "e2e",
        "--collect-only",
        "-q",
        "-p",
        "no:randomly",
        target,
    ]
    output = _run_capture(argv)
    matches = list(_COLLECTED_RE.finditer(output))
    if not matches:
        raise PreflightError("pytest collection count is missing")
    count = int(matches[-1].group("count"))
    node_ids = [line.strip() for line in output.splitlines() if line.startswith("tests/") and "::" in line]
    if count != 1 or len(node_ids) != 1:
        raise PreflightError(f"loaded-arm target must collect exactly one node, got {count}")
    return count, node_ids


@dataclass(frozen=True)
class LaunchedServer:
    """A server this run's launch record lists: its data dir, and whether supervised."""

    path: Path
    supervised: bool


def _read_launches(
    launch_record: Path, run_id: str
) -> tuple[list[LaunchedServer], list[str]]:
    # Read once: what this text lists is the whole inventory. The run creates
    # the record before its child starts, so an unreadable one is a lost inventory.
    try:
        text = launch_record.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [], [f"launch record {launch_record.name} ({type(exc).__name__})"]
    scratch = E2E_TMP.resolve()
    launched: list[LaunchedServer] = []
    problems: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        try:
            entry = _object_dict(json.loads(line))
        except json.JSONDecodeError:
            entry = None
        if entry is None:
            problems.append(f"launch record line {number} is malformed")
            continue
        server_id = entry.get("server_id")
        data_dir = entry.get("data_dir")
        supervised = entry.get("supervised")
        if (
            entry.get("run_id") != run_id
            or not isinstance(server_id, str)
            or not isinstance(data_dir, str)
            or not isinstance(supervised, bool)
        ):
            problems.append(f"launch record line {number} is not this run's")
            continue
        path = Path(data_dir).resolve()
        if path.parent != scratch or path.name != server_id:
            problems.append(f"{server_id}: launched outside the E2E scratch root")
            continue
        if any(server.path == path for server in launched):
            problems.append(f"{server_id}: launched twice")
            continue
        launched.append(LaunchedServer(path, supervised))
    return launched, problems


def discover_servers(
    output: str,
    launch_record: Path,
    run_id: str,
    launched: tuple[list[LaunchedServer], list[str]] | None = None,
) -> tuple[list[LaunchedServer], list[str]]:
    """Every isolated server this iteration launched, and any it cannot account for.

    Ownership is the launch record alone: each server appends its data dir and
    `run_id` to it before it starts, so another run's server sharing the scratch
    root is never judged or cleaned here. Each launched server's teardown must
    also report its dir in pytest's summary (`E2E artifacts:`), and every
    reported dir must be launched; otherwise the run is not judged.
    """
    servers, read_problems = launched or _read_launches(launch_record, run_id)
    problems = list(read_problems)
    paths = {server.path for server in servers}
    reported: set[Path] = set()
    for match in _SERVER_REPORT_RE.finditer(output):
        path = Path(match.group("path")).resolve()
        reported.add(path)
        if path not in paths:
            problems.append(
                f"{path.name}: reported server is not in this run's launch record"
            )
    for server in servers:
        if server.path not in reported:
            problems.append(
                f"{server.path.name}: server started but its teardown was not reported"
            )
    return servers, problems


def _integer_field(raw: Mapping[str, object], name: str, *, minimum: int = 0) -> int:
    value = raw.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise EvidenceError(f"{name} must be an integer >= {minimum}")
    return value


def _positive_number_field(raw: Mapping[str, object], name: str) -> float:
    value = raw.get(name)
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise EvidenceError(f"{name} must be a positive finite number")
    return float(value)


def validate_resource_evidence(
    raw_value: object,
    *,
    artifact_dir: Path,
    arm: ArmDefinition,
    arm_kind: ArmKind,
    compatibility: Mapping[str, object],
    replaced_by: int | None = None,
) -> dict[str, object]:
    """Validate one complete, internally correlated resource-arm record.

    `replaced_by` is the last pid of a supervised server whose main process was
    replaced: its record's window is then the first incarnation's, from the
    harness's own first reading to that incarnation's last watched sample.
    """
    raw = _object_dict(raw_value)
    if raw is None:
        raise EvidenceError("resource evidence must be a JSON object")
    values = _object_dict(compatibility.get("values"))
    if values is None:
        raise EvidenceError("compatibility values are missing")
    container = _object_dict(values.get("container"))
    if container is None:
        raise EvidenceError("container compatibility is missing")
    effective_cpus = container.get("effective_cpus")
    observed_cpus = raw.get("observed_server_cpus")
    if not isinstance(effective_cpus, str) or not isinstance(observed_cpus, str):
        raise EvidenceError("CPU-set evidence is missing")
    try:
        observed_set = parse_cpu_set(observed_cpus)
        effective_set = parse_cpu_set(effective_cpus)
    except ValueError as exc:
        raise EvidenceError("CPU-set evidence is invalid") from exc
    if raw.get("schema_version") != 1:
        raise EvidenceError("resource evidence schema_version must be 1")
    if raw.get("server_id") != artifact_dir.name:
        raise EvidenceError("resource evidence server_id does not match artifact dir")
    _integer_field(raw, "pid", minimum=1)
    clock_ticks = _integer_field(raw, "clock_ticks_per_second", minimum=1)
    if raw.get("arm_kind") != arm_kind.value:
        raise EvidenceError("resource evidence arm_kind does not match phase")
    if raw.get("container_effective_cpus") != effective_cpus:
        raise EvidenceError("container effective CPU evidence does not match preflight")
    if raw.get("memory_max_bytes") != container.get("memory_max_bytes"):
        raise EvidenceError("memory limit evidence does not match preflight")
    memory_max = raw.get("memory_max_bytes")
    if memory_max is not None and (
        not isinstance(memory_max, int)
        or isinstance(memory_max, bool)
        or memory_max <= 0
    ):
        raise EvidenceError("memory_max_bytes must be null or positive")
    cpu_start = _integer_field(raw, "process_cpu_ticks_start")
    cpu_end = _integer_field(raw, "process_cpu_ticks_end")
    cpu_delta = _integer_field(raw, "process_cpu_ticks_delta", minimum=1)
    if cpu_end - cpu_start != cpu_delta:
        raise EvidenceError("CPU tick start/end/delta do not reconcile")
    cpu_seconds = _positive_number_field(raw, "process_cpu_seconds")
    if not math.isclose(
        cpu_seconds,
        round(cpu_delta / clock_ticks, 6),
        rel_tol=0.0,
        abs_tol=5.1e-7,
    ):
        raise EvidenceError("process_cpu_seconds does not match CPU ticks")
    runqueue_start = _integer_field(raw, "process_runqueue_wait_ns_start")
    runqueue_end = _integer_field(raw, "process_runqueue_wait_ns_end")
    runqueue_delta = _integer_field(raw, "process_runqueue_wait_ns_delta")
    if runqueue_end - runqueue_start != runqueue_delta:
        raise EvidenceError("runqueue start/end/delta do not reconcile")
    observation_seconds = _positive_number_field(raw, "observation_seconds")
    capacity_fraction = _positive_number_field(
        raw, "mean_pinned_cpu_capacity_fraction"
    )
    expected_fraction = (cpu_delta / clock_ticks) / (
        observation_seconds * len(observed_set)
    )
    if not math.isclose(
        capacity_fraction,
        round(expected_fraction, 6),
        rel_tol=1e-6,
        abs_tol=2e-6,
    ):
        raise EvidenceError("mean CPU capacity fraction does not reconcile")
    if arm_kind is ArmKind.LOADED:
        if raw.get("requested_server_cpus") != arm.server_cpus:
            raise EvidenceError("loaded requested CPU set does not match arm")
        if observed_set != parse_cpu_set(arm.server_cpus):
            raise EvidenceError("loaded observed CPU set does not match arm")
        if raw.get("minimum_runqueue_wait_ns") != arm.minimum_runqueue_wait_ns:
            raise EvidenceError("loaded runqueue threshold does not match arm")
        if runqueue_delta < arm.minimum_runqueue_wait_ns:
            raise EvidenceError("loaded runqueue threshold was not reached")
        if raw.get("in_flight_confirmed") is not True:
            raise EvidenceError("loaded in-flight witness is missing")
    else:
        if raw.get("requested_server_cpus") is not None:
            raise EvidenceError("quiet arm must not request a CPU set")
        if observed_set != effective_set:
            raise EvidenceError("quiet arm did not observe the effective CPU set")
        if raw.get("minimum_runqueue_wait_ns") is not None:
            raise EvidenceError("quiet arm must not set a runqueue threshold")
        if raw.get("in_flight_confirmed") is not False:
            raise EvidenceError("quiet arm in-flight witness must be false")
    if "roles" in raw:
        expected = parse_cpu_set(arm.server_cpus) if arm_kind is ArmKind.LOADED else effective_set
        validate_role_evidence(
            raw["roles"],
            server_pid=_integer_field(raw, "pid", minimum=1),
            expected_cpus=expected,
            server_end_pid=replaced_by,
        )
    return raw


def _pid_list(role: Mapping[str, object], name: str, key: str) -> list[int]:
    raw_pids = _object_list(role.get(key))
    if raw_pids is None or not all(
        isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 for pid in raw_pids
    ):
        raise EvidenceError(f"role {name} {key} must be a list of pids")
    return cast(list[int], raw_pids)


def validate_role_evidence(
    raw_roles: object,
    *,
    server_pid: int,
    expected_cpus: frozenset[int],
    server_end_pid: int | None = None,
) -> None:
    """Validate the per-role aggregate over every marked process (M2).

    Optional in a record, so evidence written before it stays readable. When
    present, each role reconciles the way the server's own fields do, the
    server role is exactly the server's pid, and every marked process ran on
    the arm's CPUs: the pin is inherited, so one off it means the arm did not run.
    """
    roles = _object_dict(raw_roles)
    if roles is None or "server" not in roles:
        raise EvidenceError("role evidence must include the server role")
    for name, raw_role in roles.items():
        role = _object_dict(raw_role)
        if role is None:
            raise EvidenceError(f"role {name} evidence must be an object")
        for prefix in ("process_cpu_ticks", "process_runqueue_wait_ns"):
            start = _integer_field(role, f"{prefix}_start")
            end = _integer_field(role, f"{prefix}_end")
            if end - start != _integer_field(role, f"{prefix}_delta"):
                raise EvidenceError(f"role {name} {prefix} start/end/delta do not reconcile")
        pids = _pid_list(role, name, "pids_start") + _pid_list(role, name, "pids_end")
        cpu_sets = _object_list(role.get("observed_cpus"))
        if not pids or not cpu_sets or not all(isinstance(cpus, str) for cpus in cpu_sets):
            raise EvidenceError(f"role {name} CPU-set evidence is missing")
        try:
            observed = {parse_cpu_set(cast(str, cpus)) for cpus in cpu_sets}
        except ValueError as exc:
            raise EvidenceError(f"role {name} CPU-set evidence is invalid") from exc
        if observed != {expected_cpus}:
            raise EvidenceError(f"role {name} ran outside the arm's CPU set")
    server = cast(dict[str, object], roles["server"])
    end_pid = server_pid if server_end_pid is None else server_end_pid
    if server.get("pids_start") != [server_pid] or server.get("pids_end") != [end_pid]:
        raise EvidenceError("server role evidence does not name the server pid alone")


def _command_line(record: Mapping[str, object] | None) -> list[str] | None:
    argv = None if record is None else _object_list(record.get("argv"))
    if not argv or not all(isinstance(item, str) for item in argv):
        return None
    return cast(list[str], argv)


def _main_records(path: Path) -> dict[str, list[dict[str, object]]]:
    """The attempt each main process recorded announcing, by attempt (`e2e_source_witness`).

    A process's role is its own command line, as it recorded it: every process
    that recorded itself as a main must have recorded its attempt, and only a
    main may have.
    """
    imports = path / SOURCE_IMPORTS
    if not imports.is_dir():
        raise EvidenceError(
            f"{SOURCE_IMPORTS} is missing: a supervised server's incarnations are "
            "recorded only on a named source tree"
        )
    mains: set[tuple[object, object]] = set()
    for record_path in sorted(imports.glob("*.json")):
        record = _object_dict(json.loads(record_path.read_text(encoding="utf-8")))
        argv = _command_line(record)
        if record is None or argv is None:
            raise EvidenceError(f"import record {record_path.stem} has no command line")
        if primary_role(argv) == "server":
            mains.add((record.get("pid"), record.get("starttime")))
    by_attempt: dict[str, list[dict[str, object]]] = {}
    failures: list[str] = []
    for record_path in sorted((imports / INCARNATIONS).glob("*.json")):
        record = _object_dict(json.loads(record_path.read_text(encoding="utf-8")))
        argv = _command_line(record)
        if record is None or argv is None or not isinstance(record.get("attempt"), str):
            raise EvidenceError(f"incarnation record {record_path.stem} is malformed")
        pid = _integer_field(record, "pid", minimum=1)
        _integer_field(record, "starttime")
        attempt = cast(str, record["attempt"])
        if primary_role(argv) != "server":
            failures.append(f"pid {pid} recorded attempt {attempt} but is not a main process")
            continue
        mains.discard((pid, record["starttime"]))
        by_attempt.setdefault(attempt, []).append(record)
    failures.extend(
        f"main pid {pid} never recorded a startup attempt"
        for pid, _ in sorted(mains, key=str)
    )
    if failures:
        raise EvidenceError("; ".join(failures))
    return by_attempt


def _watched(
    path: Path,
) -> tuple[dict[tuple[int, int], list[dict[str, object]]], str | None]:
    """The watcher's samples of each server process, by pid and start time, in time order.

    Also the hash of the inspector that wrote every row, which must be one.
    """
    by_process: dict[tuple[int, int], list[dict[str, object]]] = {}
    inspectors: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        sample = _object_dict(json.loads(line))
        if sample is None:
            raise EvidenceError(f"{RESOURCE_WATCH_NAME} has a malformed sample")
        identity = (
            _integer_field(sample, "pid", minimum=1),
            _integer_field(sample, "starttime"),
        )
        _integer_field(sample, "runqueue_wait_ns")
        inspector = sample.get("inspector_sha256")
        if (
            not isinstance(sample.get("monotonic"), (int, float))
            or not isinstance(sample.get("cpus"), str)
            or not isinstance(inspector, str)
        ):
            raise EvidenceError(f"{RESOURCE_WATCH_NAME} has a malformed sample")
        inspectors.add(inspector)
        by_process.setdefault(identity, []).append(sample)
    if len(inspectors) > 1:
        raise EvidenceError(
            f"{RESOURCE_WATCH_NAME} was sampled by more than one inspector"
        )
    for samples in by_process.values():
        samples.sort(key=lambda sample: cast(float, sample["monotonic"]))
    return by_process, next(iter(inspectors), None)


def _watchdog_starts(path: Path) -> int:
    """How many mains the server's watchdog started, from what it logged; read once it stopped.

    Each start is one `watchdog.child.start`; each after the first is followed
    by a `watchdog.child.restart` numbered from 1. Anything the log cannot
    account for this way is an EvidenceError.
    """
    try:
        lines = (path / SERVER_LOG_NAME).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise EvidenceError(f"the watchdog log is unreadable: {exc}") from exc
    events: list[dict[str, object]] = []
    for line in lines:
        if line.startswith("[watchdog] "):
            raise EvidenceError("the watchdog log has an unstructured watchdog line")
        if '"component": "watchdog"' not in line:
            continue
        try:
            event = _object_dict(json.loads(line))
        except json.JSONDecodeError:
            event = None
        if event is None:
            raise EvidenceError("the watchdog log has an unstructured watchdog line")
        if event.get("component") == "watchdog":
            events.append(event)
    if len({event.get("service.instance.id") for event in events}) > 1:
        raise EvidenceError("the watchdog log comes from more than one supervisor")
    names = [event.get("event.name") for event in events]
    if any(
        name in {"watchdog.child.start", "watchdog.child.restart"}
        and event.get("outcome") != "success"
        for name, event in zip(names, events, strict=True)
    ):
        raise EvidenceError("the watchdog log shows a failed start")
    if any(
        name == "watchdog.child.stop" and event.get("outcome") != "success"
        for name, event in zip(names, events, strict=True)
    ):
        # Its child outlived the stop's own bound: not a clean stop, however it ended.
        raise EvidenceError("the watchdog log shows an unclean stop")
    starts = [index for index, name in enumerate(names) if name == "watchdog.child.start"]
    if not starts:
        raise EvidenceError("the watchdog log shows no start")
    retries = [
        event.get("retry_count")
        for name, event in zip(names, events, strict=True)
        if name == "watchdog.child.restart"
    ]
    if retries != list(range(1, len(retries) + 1)):
        raise EvidenceError(
            f"the watchdog's restarts are not numbered 1 to {len(retries)}"
        )
    if len(starts) != len(retries) + 1:
        raise EvidenceError(
            f"the watchdog restarted its main {len(retries)} times "
            f"but logged {len(starts)} starts"
        )
    if "watchdog.child.stop" not in names[starts[-1] :]:
        raise EvidenceError(
            "the watchdog log does not show the supervisor stopped after its last start"
        )
    return len(starts)


def judge_incarnations(
    path: Path, *, arm: ArmDefinition, arm_kind: ArmKind, expected_cpus: frozenset[int]
) -> tuple[list[dict[str, object]], str | None]:
    """Judge every main-process incarnation a supervised server ran, in birth order.

    Each main records the startup attempt it announces, with its pid, start
    time, command line and CPU set; watcher samples are joined to it by pid and
    start time alone. Every start the watchdog logged must be one of these
    records, and every incarnation must have run on the arm's CPUs. Under the
    loaded arm the first is judged on the harness's record
    (`validate_resource_evidence`); each later one must show the runqueue
    threshold between its own first and last watched samples. Also returns the
    hash of the inspector that wrote the watch.
    """
    watch_path = path / RESOURCE_WATCH_NAME
    if not watch_path.exists():
        raise EvidenceError(f"{RESOURCE_WATCH_NAME} is missing")
    started = _watchdog_starts(path)
    try:
        recorded = _main_records(path)
        by_process, inspector = _watched(watch_path)
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"incarnation evidence is unreadable: {exc}") from exc
    failures: list[str] = []
    mains: list[dict[str, object]] = []
    for attempt, records in recorded.items():
        if len(records) > 1:
            pids = sorted(cast(int, main["pid"]) for main in records)
            failures.append(f"incarnation {attempt}: recorded by several mains {pids}")
        mains.extend(records)
    if started != len(mains):
        failures.append(
            f"the watchdog started {started} mains but {len(mains)} recorded themselves"
        )
    if failures:
        raise EvidenceError("; ".join(failures))
    mains.sort(key=lambda main: cast(int, main["starttime"]))
    incarnations: list[dict[str, object]] = []
    for index, main in enumerate(mains):
        attempt = cast(str, main["attempt"])
        pid, starttime = cast(int, main["pid"]), cast(int, main["starttime"])
        named = f"incarnation {attempt} (pid {pid})"
        samples = by_process.get((pid, starttime), [])
        cpu_sets = [main.get("cpus"), *(sample["cpus"] for sample in samples)]
        try:
            pinned = all(
                isinstance(cpus, str) and parse_cpu_set(cpus) == expected_cpus
                for cpus in cpu_sets
            )
        except ValueError:
            pinned = False
        if not pinned:
            failures.append(f"{named} ran outside the arm's CPU set")
            continue
        record: dict[str, object] = {
            "attempt": attempt,
            "pid": pid,
            "starttime": starttime,
            "watch_samples": len(samples),
        }
        if arm_kind is ArmKind.LOADED and index == 0:
            record["window"] = "harness record"
        elif arm_kind is ArmKind.LOADED:
            waited = (
                cast(int, samples[-1]["runqueue_wait_ns"])
                - cast(int, samples[0]["runqueue_wait_ns"])
                if len(samples) >= 2
                else 0
            )
            if waited < arm.minimum_runqueue_wait_ns:
                failures.append(
                    f"{named} did not reach the runqueue threshold in its own window"
                )
                continue
            record |= {
                "window": "own watch",
                "runqueue_wait_ns": waited,
                "observation_seconds": round(
                    cast(float, samples[-1]["monotonic"])
                    - cast(float, samples[0]["monotonic"]),
                    6,
                ),
            }
        incarnations.append(record | {"_last_sample": samples[-1] if samples else None})
    if failures:
        raise EvidenceError("; ".join(failures))
    return incarnations, inspector


def _teardown(path: Path) -> str:
    """The reaper hash of a teardown that confirmed the server gone in time; else EvidenceError."""
    try:
        raw = json.loads((path / TEARDOWN_NAME).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvidenceError("its teardown record is missing") from exc
    except (OSError, ValueError) as exc:
        raise EvidenceError(f"its teardown record is unreadable: {exc}") from exc
    record = _object_dict(raw)
    if record is None:
        raise EvidenceError("its teardown record is malformed")
    if record.get("reaped") is not True:
        raise EvidenceError("its teardown did not confirm it gone")
    if record.get("supervisor_grace_expired") is None:
        raise EvidenceError(
            "its teardown cannot tell whether its watchdog outlived its stop grace"
        )
    # Alive at the grace bound is not a clean stop, even if the drain then succeeded.
    if record.get("supervisor_grace_expired") is not False:
        raise EvidenceError("its watchdog was still alive when its stop grace expired")
    recorded = record.get("reaper_sha256")
    reapers = cast(list[object], recorded) if isinstance(recorded, list) else []
    if not reapers:
        raise EvidenceError("its teardown ran no reaper")
    if not all(isinstance(reaper, str) for reaper in reapers):
        raise EvidenceError("its teardown ran a reaper that did not report its bytes")
    if len(reapers) > 1:
        raise EvidenceError("its teardown ran more than one reaper")
    return cast(str, reapers[0])


def _attested(path: Path, witness: object) -> None:
    """Every import record must name the witness the evidence says the server loaded."""
    imports = path / SOURCE_IMPORTS
    for record_path in sorted(
        [*imports.glob("*.json"), *(imports / INCARNATIONS).glob("*.json")]
    ):
        try:
            record = _object_dict(json.loads(record_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            record = None
        if (
            not isinstance(witness, str)
            or record is None
            or record.get("witness_sha256") != witness
        ):
            raise EvidenceError(
                f"import record {record_path.stem} was not written by the witness "
                "the record names"
            )


def _judge_server(
    server: LaunchedServer,
    *,
    run_id: str,
    arm: ArmDefinition,
    arm_kind: ArmKind,
    compatibility: Mapping[str, object],
) -> dict[str, object]:
    decoded = _object_dict(
        json.loads((server.path / ARM_EVIDENCE_NAME).read_text(encoding="utf-8"))
    )
    if decoded is None:
        raise EvidenceError("resource evidence must be a JSON object")
    if decoded.get("run_id") != run_id:
        raise EvidenceError(f"evidence belongs to run {decoded.get('run_id')}")
    if decoded.get("supervised") is not server.supervised:
        raise EvidenceError("evidence disagrees with its launch on supervision")
    reaper = _teardown(server.path)
    loaded = _object_dict(decoded.get("loaded_sha256")) or {}
    _attested(server.path, loaded.get("e2e_source_witness"))
    loaded = loaded | {"reap_e2e_server": reaper}
    birth = (decoded.get("pid"), decoded.get("starttime"))
    end = (decoded.get("end_pid"), decoded.get("end_starttime"))
    if not server.supervised:
        if not isinstance(birth[1], int) or end != birth:
            raise EvidenceError("the server changed in flight")
        return validate_resource_evidence(
            decoded,
            artifact_dir=server.path,
            arm=arm,
            arm_kind=arm_kind,
            compatibility=compatibility,
        ) | {"loaded_sha256": loaded}
    values = _object_dict(compatibility.get("values")) or {}
    container = _object_dict(values.get("container")) or {}
    effective = container.get("effective_cpus")
    expected_text = arm.server_cpus if arm_kind is ArmKind.LOADED else effective
    if not isinstance(expected_text, str):
        raise EvidenceError("CPU-set evidence is missing")
    incarnations, inspector = judge_incarnations(
        server.path,
        arm=arm,
        arm_kind=arm_kind,
        expected_cpus=parse_cpu_set(expected_text),
    )
    first, last = incarnations[0], incarnations[-1]
    if (first["pid"], first["starttime"]) != birth:
        raise EvidenceError("first incarnation is not the server the record measured")
    if (last["pid"], last["starttime"]) != end:
        raise EvidenceError("last incarnation is not the server the record ended on")
    closing = cast(dict[str, object] | None, first["_last_sample"])
    if len(incarnations) > 1 and (
        closing is None
        or decoded.get("process_cpu_ticks_end") != closing.get("cpu_ticks")
        or decoded.get("process_runqueue_wait_ns_end") != closing.get("runqueue_wait_ns")
    ):
        raise EvidenceError(
            "the record's window does not end on the first incarnation's last watched sample"
        )
    for incarnation in incarnations:
        del incarnation["_last_sample"]
    last_pid = cast(int, last["pid"])
    record = validate_resource_evidence(
        decoded,
        artifact_dir=server.path,
        arm=arm,
        arm_kind=arm_kind,
        compatibility=compatibility,
        replaced_by=last_pid if len(incarnations) > 1 else None,
    )
    return record | {
        "incarnations": incarnations,
        "loaded_sha256": loaded | {"marker_processes_watch": inspector},
    }


def validate_arm_evidence(
    servers: Sequence[LaunchedServer],
    *,
    run_id: str,
    arm: ArmDefinition,
    arm_kind: ArmKind,
    compatibility: Mapping[str, object],
) -> tuple[bool, list[dict[str, object]], str | None]:
    """Load and validate the resource evidence of every server this run launched.

    A record must carry this run's id and agree with its launch on supervision;
    a supervised server's every main-process incarnation is judged too.
    Returns whether all of it is valid, the records, and what failed, by server.
    """
    if not servers:
        return False, [], "no isolated server was launched"
    records: list[dict[str, object]] = []
    problems: list[str] = []
    for server in servers:
        try:
            records.append(
                _judge_server(
                    server,
                    run_id=run_id,
                    arm=arm,
                    arm_kind=arm_kind,
                    compatibility=compatibility,
                )
            )
        except FileNotFoundError:
            problems.append(f"{server.path.name}: {ARM_EVIDENCE_NAME} is missing")
        except (OSError, json.JSONDecodeError, EvidenceError) as exc:
            problems.append(f"{server.path.name}: {exc}")
    if problems:
        return False, [], "; ".join(problems)
    return True, records, None


def unloaded_from_checkout(
    records: Sequence[Mapping[str, object]], compatibility: Mapping[str, object]
) -> str | None:
    """What an official run loaded other than the checkout's helper, witness, inspectors or reaper.

    Each inspector that supplied evidence counts: the one that started the
    record, the one that finished it, and a supervised server's watcher.
    """
    values = _object_dict(compatibility.get("values")) or {}
    problems: list[str] = []
    for record in records:
        loaded = _object_dict(record.get("loaded_sha256")) or {}
        names = [*LOADED_FILES, "marker_processes_start"]
        if record.get("supervised") is True:
            names.append("marker_processes_watch")
        for name in names:
            if name == "e2e_source_witness" and name in loaded and loaded[name] is None:
                continue
            checkout = values.get(
                f"{name.removesuffix('_start').removesuffix('_watch')}_sha256"
            )
            if loaded.get(name) is None or loaded.get(name) != checkout:
                problems.append(
                    f"{record.get('server_id')}: loaded {name} differs from the checkout's"
                )
    return "; ".join(problems) or None


def _pytest_argv(python: str, target: str) -> list[str]:
    return [
        python,
        "-m",
        "pytest",
        "-m",
        "e2e",
        target,
        "-q",
        "-s",
        "-p",
        "no:randomly",
    ]


def _run_logged(
    argv: Sequence[str], env: Mapping[str, str], log_path: Path
) -> CommandResult:
    """Run a child with merged, ordered output preserved and streamed live."""
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        proc = subprocess.Popen(
            list(argv),
            cwd=REPO,
            env=compose_test_env.test_compose_environment(environment=env, cwd=REPO),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        chunks: list[str] = []
        try:
            assert proc.stdout is not None
            for chunk in proc.stdout:
                chunks.append(chunk)
                log.write(chunk)
                print(chunk, end="", flush=True)
            returncode = proc.wait()
        except BaseException:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise
    return CommandResult(returncode=returncode, output="".join(chunks))


def atomic_write_manifest(path: Path, manifest: Mapping[str, object]) -> None:
    """Durably replace ``path`` with one complete JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    with temporary.open("w", encoding="utf-8") as target:
        target.write(data)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def _capture_active_log_integrity(manifest: dict[str, object]) -> None:
    """Attach recoverable facts for a partial iteration log, when one exists."""
    active = _object_dict(manifest.get("active_iteration"))
    if active is None:
        return
    raw_path = active.get("log_path")
    if not isinstance(raw_path, str):
        active["log_exists"] = False
        manifest["active_iteration"] = active
        return
    path = Path(raw_path)
    if not path.is_absolute():
        path = REPO / path
    try:
        active["log_exists"] = path.is_file()
        if path.is_file():
            active["log_size_bytes"] = path.stat().st_size
            active["log_sha256"] = _sha256_file(path)
    except OSError as exc:
        active["log_exists"] = False
        active["log_integrity_error"] = type(exc).__name__
    manifest["active_iteration"] = active


def _scan(body: str) -> list[str]:
    """Run `body` for each process `$d` (pid `$p`) in the container carrying any marker."""
    script = (
        "pids=''; for d in /proc/[0-9]*; do "
        "grep -qa 'THERAPY_E2E_SERVER_ID=' \"$d/environ\" 2>/dev/null || continue; "
        'p="${d##*/}"; '
        f"{body}"
    )
    return ["docker", "compose", "exec", "-T", "therapy", "sh", "-c", script]


def leaked_server_pids() -> list[str]:
    """Live processes carrying any E2E server marker, before a run starts its own."""
    output = _run_capture(_scan('echo "$p"; done; exit 0'))
    return output.splitlines() if output else []


def _reap_owned_servers(launches: Sequence[tuple[Path, str]]) -> dict[str, object]:
    """Reap each server this run's launch records list, by its exact marker, and say so.

    Each goes through the container's pidfd-verified reaper
    (`tests/utils/reap_e2e_server.py`), a supervised one's watcher too; nothing
    found by scanning is touched. A record the run cannot read in full leaves
    the inventory unknown, which fails the cleanup even if every server it did
    list is gone.
    """
    servers: list[LaunchedServer] = []
    unknown: list[str] = []
    for launch_record, run_id in launches:
        listed, problems = _read_launches(launch_record, run_id)
        servers.extend(listed)
        unknown.extend(problems)
    return _reap_launched(servers, unknown)


def _reap_launched(
    servers: Sequence[LaunchedServer], unknown: Sequence[str]
) -> dict[str, object]:
    """Reap each listed server, a supervised one's watcher too, and say what each reap found.

    A supervisor that outlived its grace, or a reaper that did not report its
    bytes, fails the cleanup like a marker left alive.
    """
    reaped: dict[str, bool] = {}
    expired: list[str] = []
    reapers: set[str | None] = set()
    for server in servers:
        markers = [server.path.name]
        if server.supervised:
            markers.append(f"{server.path.name}.watch")
        for marker in markers:
            try:
                report = reap_marker(marker)
            except (subprocess.SubprocessError, OSError, RuntimeError):
                reaped[marker] = False
                reapers.add(None)
                continue
            reaped[marker] = report.gone
            if report.supervisor_grace_expired is not False:
                expired.append(marker)
            reapers.add(report.reaper_sha256)
    inventory = "unknown: " + "; ".join(unknown) if unknown else "complete"
    return {
        "success": not unknown
        and all(reaped.values())
        and not expired
        and None not in reapers,
        "inventory": inventory,
        "reaped": reaped,
        "supervisor_grace_expired": expired,
        "reaper_sha256": sorted(reapers, key=str),
    }


def _cleanup_problem(cleanup: Mapping[str, object]) -> str | None:
    """Why an iteration's owned cleanup failed, by marker; None when it succeeded."""
    if cleanup.get("success") is True:
        return None
    found: list[str] = []
    inventory = cleanup.get("inventory")
    if inventory != "complete":
        found.append(f"inventory {inventory}")
    reaped = cast(dict[str, bool], cleanup.get("reaped") or {})
    found.extend(
        f"{marker} not confirmed gone" for marker, gone in reaped.items() if not gone
    )
    found.extend(
        f"{marker}'s supervisor outlived its grace"
        for marker in cast(list[str], cleanup.get("supervisor_grace_expired") or [])
    )
    if None in cast(list[object], cleanup.get("reaper_sha256") or []):
        found.append("a reaper did not report its bytes")
    return "owned cleanup failed: " + "; ".join(found)


@contextmanager
def _exclusive_lane() -> Generator[None]:
    E2E_TMP.mkdir(parents=True, exist_ok=True)
    lock_path = E2E_TMP / "loaded-arm.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PreflightError("another loaded-arm lane holds the lock") from exc
        yield


def _initial_manifest(
    *,
    mode: Mode,
    arm: ArmDefinition,
    target: str,
    assertion_id: str | None,
    compatibility: Mapping[str, object],
    baseline_path: Path | None,
    baseline_sha256: str | None,
) -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}",
        "mode": mode.value,
        "official": is_official(mode),
        "status": Outcome.VOID_SETUP.value,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arm": {
            "id": arm.arm_id,
            "requested_server_cpus": arm.server_cpus,
            "minimum_runqueue_wait_ns": arm.minimum_runqueue_wait_ns,
            "calibration_target": arm.calibration_target,
        },
        "target": target,
        "assertion_id": assertion_id,
        "plan": [asdict(phase) for phase in mode_plan(mode)],
        "compatibility": dict(compatibility),
        "baseline": None
        if baseline_path is None
        else {"path": str(baseline_path), "sha256": baseline_sha256},
        "runs": [],
    }


def _overall_outcome(runs: Sequence[IterationResult]) -> Outcome:
    outcomes = {Outcome(run.outcome) for run in runs}
    for outcome in (
        Outcome.VOID_SETUP,
        Outcome.VOID,
        Outcome.VOID_DECLARED,
        Outcome.HOLE,
        Outcome.RED,
    ):
        if outcome in outcomes:
            return outcome
    return Outcome.PASS


def _exit_status(overall: Outcome, runs: Sequence[IterationResult]) -> int:
    """0 PASS, 1 RED, the declared void's class exit (98/95), else 2."""
    if overall is Outcome.PASS:
        return 0
    if overall is Outcome.RED:
        return 1
    if overall is Outcome.VOID_DECLARED and runs:
        classes = {str(signal["class"]) for signal in runs[-1].void_signals}
        return VOID_CLASS_EXIT["setup" if "setup" in classes else "rerun"]
    return 2


def require_disk_room() -> None:
    """Refuse below the host disk floor: every iteration leaves a server's evidence."""
    try:
        shortfall = e2e_disk_guard.shortfall(REPO)
    except ValueError as exc:
        raise PreflightError(str(exc)) from exc
    if shortfall is not None:
        raise PreflightError(shortfall)


def run_experiment(
    *,
    mode: Mode,
    arm: ArmDefinition,
    target: str,
    assertion_id: str | None,
    baseline_path: Path | None,
    output_dir: Path,
    python: str,
    command_runner: Callable[[Sequence[str], Mapping[str, str], Path], CommandResult] = _run_logged,
) -> tuple[int, Path]:
    """Execute one policy-enforced experiment and return its status and manifest."""
    manifest_path = output_dir / MANIFEST_NAME
    output_dir.mkdir(parents=True, exist_ok=False)
    compatibility: dict[str, object] = {}
    sut_started = False
    launches: list[tuple[Path, str]] = []
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "mode": mode.value,
        "official": is_official(mode),
        "status": Outcome.VOID_SETUP.value,
        "target": target,
        "runs": [],
    }
    atomic_write_manifest(manifest_path, manifest)
    runs: list[IterationResult] = []
    try:
        with _exclusive_lane():
            if mode is Mode.CALIBRATE and target != arm.calibration_target:
                raise PreflightError("calibrate requires the arm's canonical target")
            require_disk_room()
            compatibility = _compatibility(arm, python, mode=mode)
            baseline_sha256: str | None = None
            if mode is not Mode.CALIBRATE:
                if baseline_path is None:
                    raise PreflightError("this mode requires --baseline")
                baseline, baseline_sha256 = _load_baseline(baseline_path)
                validate_baseline(
                    baseline, arm=arm, compatibility=compatibility, mode=mode
                )
            if leaked_server_pids():
                raise PreflightError("marked E2E servers are already running")
            collected, node_ids = _collect_target(python, target)
            manifest = _initial_manifest(
                mode=mode,
                arm=arm,
                target=target,
                assertion_id=assertion_id,
                compatibility=compatibility,
                baseline_path=baseline_path,
                baseline_sha256=baseline_sha256,
            )
            manifest["collected"] = collected
            manifest["node_ids"] = node_ids
            manifest["runs"] = []
            atomic_write_manifest(manifest_path, manifest)
            ordinal = 0
            stop = False
            for phase in mode_plan(mode):
                for phase_iteration in range(1, phase.iterations + 1):
                    ordinal += 1
                    if _source_state() != _compatibility_source(compatibility):
                        raise PreflightError("source fingerprint changed during experiment")
                    require_disk_room()
                    argv = _pytest_argv(python, target)
                    env = dict(os.environ)
                    if phase.arm is ArmKind.LOADED:
                        env["THERAPY_E2E_SERVER_CPUS"] = arm.server_cpus
                        env["THERAPY_E2E_RESOURCE_ARM"] = ArmKind.LOADED.value
                        env["THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS"] = str(
                            arm.minimum_runqueue_wait_ns
                        )
                    else:
                        env.pop("THERAPY_E2E_SERVER_CPUS", None)
                        env.pop("THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS", None)
                        env["THERAPY_E2E_RESOURCE_ARM"] = ArmKind.QUIET.value
                    run_id = uuid.uuid4().hex
                    launch_record = (
                        output_dir
                        / f"iteration-{ordinal:03d}-{phase.arm.value}.launches.jsonl"
                    )
                    env[RUN_ID_ENV] = run_id
                    env[LAUNCH_RECORD_ENV] = str(launch_record)
                    launches.append((launch_record, run_id))
                    # It exists from here on, so a missing one is a lost inventory.
                    launch_record.touch()
                    log_path = output_dir / f"iteration-{ordinal:03d}-{phase.arm.value}.log"
                    manifest["active_iteration"] = {
                        "arm": phase.arm.value,
                        "iteration": phase_iteration,
                        "argv": argv,
                        "log_path": _display_path(log_path),
                    }
                    atomic_write_manifest(manifest_path, manifest)
                    started = time.monotonic()
                    sut_started = True
                    command_result = command_runner(argv, env, log_path)
                    seconds = round(time.monotonic() - started, 3)
                    # However the child ended (its hard timeout skips every fixture
                    # teardown), what it launched is reaped here before it is judged.
                    launched = _read_launches(launch_record, run_id)
                    cleanup = _reap_launched(*launched)
                    servers, unaccounted = discover_servers(
                        command_result.output, launch_record, run_id, launched
                    )
                    arm_valid, arm_evidence, arm_problem = validate_arm_evidence(
                        servers,
                        run_id=run_id,
                        arm=arm,
                        arm_kind=phase.arm,
                        compatibility=compatibility,
                    )
                    if arm_valid and is_official(mode):
                        arm_problem = unloaded_from_checkout(arm_evidence, compatibility)
                        if arm_problem is not None:
                            arm_valid, arm_evidence = False, []
                    cleanup_problem = _cleanup_problem(cleanup)
                    checkout_reaper = (
                        _object_dict(compatibility.get("values")) or {}
                    ).get("reap_e2e_server_sha256")
                    if (
                        cleanup_problem is None
                        and is_official(mode)
                        and any(
                            reaper != checkout_reaper
                            for reaper in cast(list[object], cleanup["reaper_sha256"])
                        )
                    ):
                        cleanup_problem = (
                            "owned cleanup ran a reaper other than the checkout's"
                        )
                    if unaccounted or cleanup_problem is not None:
                        arm_valid, arm_evidence = False, []
                        arm_problem = "; ".join(
                            filter(None, [*unaccounted, arm_problem, cleanup_problem])
                        )
                    try:
                        pruned_artifacts = prune_artifact_payloads(
                            [server.path for server in servers]
                        )
                    except RetentionError as exc:
                        raise PreflightError(f"artifact retention failed: {exc}") from exc
                    outcome, reason, counts, evaluated, assertion_passed = classify_iteration(
                        result=command_result,
                        collected=collected,
                        assertion_id=assertion_id,
                        arm_evidence_valid=arm_valid,
                        arm_evidence_problem=arm_problem,
                    )
                    iteration = IterationResult(
                        arm=phase.arm.value,
                        iteration=phase_iteration,
                        outcome=outcome.value,
                        reason=reason,
                        returncode=command_result.returncode,
                        seconds=seconds,
                        collected=collected,
                        executed=counts.executed,
                        passed=counts.passed,
                        failed=counts.failed,
                        errors=counts.errors,
                        skipped=counts.skipped,
                        xfailed=counts.xfailed,
                        xpassed=counts.xpassed,
                        deselected=counts.deselected,
                        assertion_evaluated=evaluated,
                        assertion_passed=assertion_passed,
                        log_path=_display_path(log_path),
                        log_sha256=_sha256_file(log_path),
                        log_size_bytes=log_path.stat().st_size,
                        artifact_dirs=[_display_path(server.path) for server in servers],
                        arm_evidence=arm_evidence,
                        pruned_artifacts=pruned_artifacts,
                        argv=argv,
                        void_signals=(
                            parse_declared_voids(command_result.output) or []
                            if outcome is Outcome.VOID_DECLARED
                            else []
                        ),
                        cleanup=cleanup,
                    )
                    runs.append(iteration)
                    manifest["runs"] = [asdict(run) for run in runs]
                    manifest.pop("active_iteration", None)
                    manifest["status"] = _overall_outcome(runs).value
                    atomic_write_manifest(manifest_path, manifest)
                    print(
                        f"{mode.value} {phase.arm.value} {phase_iteration}/"
                        f"{phase.iterations}: {outcome.value} — {reason}",
                        flush=True,
                    )
                    if not should_continue(mode, outcome):
                        stop = True
                        break
                if stop:
                    break
            if _source_state() != _compatibility_source(compatibility):
                raise PreflightError("source fingerprint changed during experiment")
            overall = _overall_outcome(runs)
            manifest["status"] = overall.value
            manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            atomic_write_manifest(manifest_path, manifest)
            return _exit_status(overall, runs), manifest_path
    except KeyboardInterrupt:
        manifest["status"] = Outcome.VOID.value
        manifest["interrupted"] = True
        manifest["error"] = "experiment interrupted"
        _capture_active_log_integrity(manifest)
        if sut_started:
            manifest["interruption_cleanup"] = _reap_owned_servers(launches)
        atomic_write_manifest(manifest_path, manifest)
        return 3, manifest_path
    except PreflightError as exc:
        manifest["status"] = (
            Outcome.VOID.value if sut_started else Outcome.VOID_SETUP.value
        )
        manifest["error"] = str(exc)
        _capture_active_log_integrity(manifest)
        if sut_started:
            manifest["cleanup"] = _reap_owned_servers(launches)
        if compatibility:
            manifest["compatibility"] = compatibility
        atomic_write_manifest(manifest_path, manifest)
        return 2, manifest_path
    except Exception as exc:
        manifest["status"] = (
            Outcome.VOID.value if sut_started else Outcome.VOID_SETUP.value
        )
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["unexpected_exception"] = True
        _capture_active_log_integrity(manifest)
        if sut_started:
            manifest["cleanup"] = _reap_owned_servers(launches)
        if compatibility:
            manifest["compatibility"] = compatibility
        atomic_write_manifest(manifest_path, manifest)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", type=Mode, choices=list(Mode))
    parser.add_argument("target", help="one exact pytest E2E node id")
    parser.add_argument("--arm", choices=sorted(ARM_DEFINITIONS), required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--assertion-id", help="GATE_ASSERTION ac/id expected per run")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--python", default=sys.executable)
    return parser


def interrupt_on_sigterm(signum: int, frame: FrameType | None) -> None:
    """Route process termination through the interruption evidence path."""
    raise KeyboardInterrupt


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run one loaded-arm experiment."""
    args = _parser().parse_args(argv)
    mode = cast(Mode, args.mode)
    assertion_id = cast(str | None, args.assertion_id)
    if mode is Mode.CALIBRATE and assertion_id is not None:
        _parser().error("calibrate does not accept --assertion-id")
    if mode is not Mode.CALIBRATE and assertion_id is None:
        _parser().error(f"{mode.value} requires --assertion-id")
    if mode is Mode.CALIBRATE and args.baseline is not None:
        _parser().error("calibrate does not accept --baseline")
    run_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    output_dir = cast(Path | None, args.output_dir) or RUN_ROOT / run_id
    previous_sigterm = signal.signal(signal.SIGTERM, interrupt_on_sigterm)
    try:
        status, manifest_path = run_experiment(
            mode=mode,
            arm=ARM_DEFINITIONS[cast(str, args.arm)],
            target=cast(str, args.target),
            assertion_id=assertion_id,
            baseline_path=cast(Path | None, args.baseline),
            output_dir=output_dir,
            python=cast(str, args.python),
        )
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
    print(f"manifest: {manifest_path}", flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
