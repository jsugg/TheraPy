from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple, cast

import pytest

from tests.scripts import loaded_arm
from tests.scripts.loaded_arm import (
    ARM_DEFINITIONS,
    ArmDefinition,
    ArmKind,
    CommandResult,
    Mode,
    Outcome,
    Phase,
    PreflightError,
    RetentionError,
    atomic_write_manifest,
    classify_iteration,
    mode_plan,
    parse_cpu_set,
    parse_pytest_counts,
    prune_artifact_payloads,
    run_experiment,
    validate_baseline,
)
from tests.utils import reap_e2e_server

ARM = ARM_DEFINITIONS["server-cpu-starved-v1"]
REAL_LEAKED_SERVER_PIDS = loaded_arm.leaked_server_pids
TARGET = "tests/suites/e2e/test_gate.py::test_gate"
ASSERTION = "AC-3"
_GIB = 1 << 30


class _Usage(NamedTuple):
    total: int
    used: int
    free: int


class _Disk:
    """A `shutil.disk_usage` whose free space a test sets."""

    def __init__(self, free_gib: float) -> None:
        self.free_gib = free_gib

    def __call__(self, path: str | os.PathLike[str]) -> _Usage:
        return _Usage(total=4096 * _GIB, used=0, free=int(self.free_gib * _GIB))


@pytest.fixture(autouse=True)
def ample_host_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lane refuses a full host volume; no test here reads the real one."""
    monkeypatch.setattr(shutil, "disk_usage", _Disk(4096))
    monkeypatch.delenv("THERAPY_E2E_MIN_FREE_GB", raising=False)


def _compatibility() -> dict[str, object]:
    return {
        "sha256": "compat-sha",
        "values": {
            "source": {"head": "a" * 40, "working_tree_sha256": "tree"},
            "container": {
                "effective_cpus": "0-15",
                "memory_max_bytes": 5_368_709_120,
            },
            "python": {"executable": "python", "version": "3.12"},
            "isolated_server_sha256": "helper-sha",
            "e2e_source_witness_sha256": "witness-sha",
            "marker_processes_sha256": "inspector-sha",
            "reap_e2e_server_sha256": "reaper-sha",
        },
    }


#: The bytes the fixture, the witness and the inspector ran, as `_compatibility` hashes them.
_LOADED = {
    "isolated_server": "helper-sha",
    "e2e_source_witness": "witness-sha",
    "marker_processes": "inspector-sha",
    "marker_processes_start": "inspector-sha",
}
#: What the fixture's teardown records once its reaps confirmed the server gone.
_TEARDOWN = {
    "reaped": True,
    "supervisor_grace_expired": False,
    "reaper_sha256": ["reaper-sha"],
}


def _resource_evidence(
    server_id: str,
    arm_kind: ArmKind,
    *,
    run_id: str = "run-1",
    supervised: bool = False,
) -> dict[str, object]:
    loaded = arm_kind is ArmKind.LOADED
    observed = ARM.server_cpus if loaded else "0-15"
    cpu_count = 2 if loaded else 16
    runqueue_delta = ARM.minimum_runqueue_wait_ns if loaded else 0
    return {
        "schema_version": 1,
        "server_id": server_id,
        "pid": 123,
        "starttime": 1230,
        "end_pid": 123,
        "end_starttime": 1230,
        "clock_ticks_per_second": 100,
        "arm_kind": arm_kind.value,
        "requested_server_cpus": ARM.server_cpus if loaded else None,
        "observed_server_cpus": observed,
        "container_effective_cpus": "0-15",
        "memory_max_bytes": 5_368_709_120,
        "process_cpu_ticks_start": 100,
        "process_cpu_ticks_end": 104,
        "process_cpu_ticks_delta": 4,
        "process_cpu_seconds": 0.04,
        "process_runqueue_wait_ns_start": 50,
        "process_runqueue_wait_ns_end": 50 + runqueue_delta,
        "process_runqueue_wait_ns_delta": runqueue_delta,
        "minimum_runqueue_wait_ns": (
            ARM.minimum_runqueue_wait_ns if loaded else None
        ),
        "observation_seconds": 0.2,
        "mean_pinned_cpu_capacity_fraction": round(0.04 / (0.2 * cpu_count), 6),
        "in_flight_confirmed": loaded,
        "run_id": run_id,
        "supervised": supervised,
        "loaded_sha256": dict(_LOADED),
    }


def _baseline(root: Path) -> dict[str, object]:
    runs: list[dict[str, object]] = []
    for iteration in range(1, 4):
        artifact = Path(".e2e-tmp") / f"real-voice-baseline-{iteration}"
        log_path = Path("logs") / f"calibration-{iteration}.log"
        absolute_log = root / log_path
        absolute_log.parent.mkdir(parents=True, exist_ok=True)
        raw_log = b"1 passed in 0.01s\n"
        absolute_log.write_bytes(raw_log)
        runs.append(
            {
                "arm": "loaded",
                "iteration": iteration,
                "outcome": "PASS",
                "reason": "all collected items passed",
                "returncode": 0,
                "seconds": 0.01,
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
                "log_path": str(log_path),
                "log_sha256": hashlib.sha256(raw_log).hexdigest(),
                "log_size_bytes": len(raw_log),
                "artifact_dirs": [str(artifact)],
                "arm_evidence": [
                    _resource_evidence(artifact.name, ArmKind.LOADED)
                ],
                "pruned_artifacts": [],
                "argv": [
                    "python",
                    "-m",
                    "pytest",
                    "-m",
                    "e2e",
                    ARM.calibration_target,
                    "-q",
                    "-s",
                    "-p",
                    "no:randomly",
                ],
            }
        )
    return {
        "schema_version": loaded_arm.SCHEMA_VERSION,
        "mode": "calibrate",
        "status": "PASS",
        "target": ARM.calibration_target,
        "collected": 1,
        "node_ids": [ARM.calibration_target],
        "assertion_id": None,
        "plan": [{"arm": "loaded", "iterations": 3}],
        "arm": {
            "id": ARM.arm_id,
            "requested_server_cpus": ARM.server_cpus,
            "minimum_runqueue_wait_ns": ARM.minimum_runqueue_wait_ns,
            "calibration_target": ARM.calibration_target,
        },
        "compatibility": _compatibility(),
        "runs": runs,
    }


def _output(
    *, passed: bool, marker: bool = True, assertion_passed: bool | None = None
) -> str:
    marker_passed = passed if assertion_passed is None else assertion_passed
    assertion = (
        f'GATE_ASSERTION {{"ac":"{ASSERTION}","evaluated":true,'
        f'"passed":{str(marker_passed).lower()}}}\n'
        if marker
        else ""
    )
    summary = "1 passed in 0.01s" if passed else "1 failed in 0.01s"
    return f"{assertion}{summary}\n"


def _void(void_class: str = "rerun") -> str:
    """One certified void as the plugin prints it, and pytest's summary for it."""
    signal = {
        "class": void_class,
        "kind": "precondition" if void_class == "rerun" else "memory",
        "node": TARGET,
        "reason": "the seam let go",
        "v": 1,
    }
    return f"GATE_VOID {json.dumps(signal, sort_keys=True)}\n1 failed in 0.01s\n"


_PASSING_MARKER = f'GATE_ASSERTION {{"ac":"{ASSERTION}","evaluated":true,"passed":true}}\n'
_FAILING_MARKER = f'GATE_ASSERTION {{"ac":"{ASSERTION}","evaluated":true,"passed":false}}\n'


def _reaper(
    gone: Callable[[str], bool] = lambda marker: True,
    asked: list[str] | None = None,
    *,
    expired: bool = False,
    reaper: str | None = "reaper-sha",
) -> Callable[[str], object]:
    """The container reaper as the arm sees it: whether the marker is gone, and what ran."""

    def reap(marker: str) -> object:
        if asked is not None:
            asked.append(marker)
        return SimpleNamespace(
            gone=gone(marker),
            supervisor_grace_expired=expired,
            reaper_sha256=reaper,
        )

    return reap


def _patch_preflight(
    monkeypatch: pytest.MonkeyPatch,
    *,
    baseline_path: Path | None,
    real_evidence: bool = False,
) -> None:
    root = baseline_path.parent if baseline_path is not None else Path.cwd()
    monkeypatch.setattr(loaded_arm, "REPO", root)
    compatibility = _compatibility()
    source_state: dict[str, object] = {
        "head": "a" * 40,
        "working_tree_sha256": "tree",
    }

    def compatibility_stub(
        arm: ArmDefinition, python: str, *, mode: Mode
    ) -> dict[str, object]:
        return compatibility

    def source_stub() -> dict[str, object]:
        return source_state

    def no_leaks() -> list[str]:
        return []

    def collect_stub(python: str, target: str) -> tuple[int, list[str]]:
        return 1, [TARGET]

    def valid_evidence(
        servers: Sequence[loaded_arm.LaunchedServer],
        *,
        run_id: str,
        arm: ArmDefinition,
        arm_kind: ArmKind,
        compatibility: Mapping[str, object],
    ) -> tuple[bool, list[dict[str, object]], str | None]:
        return True, [], None

    monkeypatch.setattr(loaded_arm, "_compatibility", compatibility_stub)
    monkeypatch.setattr(loaded_arm, "_source_state", source_stub)
    monkeypatch.setattr(loaded_arm, "leaked_server_pids", no_leaks)
    monkeypatch.setattr(loaded_arm, "_collect_target", collect_stub)
    monkeypatch.setattr(loaded_arm, "reap_marker", _reaper(), raising=False)
    if real_evidence:
        monkeypatch.setattr(loaded_arm, "E2E_TMP", root / ".e2e-tmp")
    else:
        monkeypatch.setattr(loaded_arm, "validate_arm_evidence", valid_evidence)

    @contextmanager
    def unlocked() -> Generator[None]:
        yield

    monkeypatch.setattr(loaded_arm, "_exclusive_lane", unlocked)
    if baseline_path is not None:
        baseline_path.write_text(json.dumps(_baseline(root)), encoding="utf-8")


def test_mode_plans_are_policy_fixed() -> None:
    assert mode_plan(Mode.CALIBRATE) == (Phase(ArmKind.LOADED, 3),)
    assert mode_plan(Mode.CLASSIFY) == (
        Phase(ArmKind.LOADED, 3),
        Phase(ArmKind.QUIET, 3),
    )
    assert mode_plan(Mode.CERTIFY) == (
        Phase(ArmKind.LOADED, 10),
        Phase(ArmKind.QUIET, 3),
    )
    assert mode_plan(Mode.SWEEP) == (Phase(ArmKind.LOADED, 3),)


def test_cpu_sets_validate_linux_syntax_and_strict_ranges() -> None:
    assert parse_cpu_set("0-1,3,5-6") == frozenset({0, 1, 3, 5, 6})
    for invalid in ("", "1-0", "x", "0-"):
        with pytest.raises(ValueError, match="CPU|range|component"):
            parse_cpu_set(invalid)


def test_pytest_summary_reconciles_all_terminal_categories() -> None:
    counts = parse_pytest_counts(
        "2 passed, 1 failed, 3 errors, 1 skipped, 1 xfailed, 1 xpassed in 2s"
    )
    assert counts is not None
    assert counts.executed == 9
    assert counts.errors == 3


def test_pytest_counts_use_only_the_anchored_last_summary() -> None:
    output = "worker said 99 failed in an earlier diagnostic\n1 passed in 0.01s\n"
    counts = parse_pytest_counts(output)
    assert counts is not None
    assert counts.passed == 1
    assert counts.failed == 0

    decorated = "================== 1 failed, 2 warnings in 0.10s ==================\n"
    counts = parse_pytest_counts(decorated)
    assert counts is not None
    assert counts.failed == 1

    assert parse_pytest_counts("1 passed in 0.01s\ntrailing diagnostic\n") is None


@pytest.mark.parametrize(
    ("result", "collected", "marker", "arm_valid", "expected"),
    [
        (CommandResult(0, _output(passed=True)), 1, ASSERTION, True, Outcome.PASS),
        (CommandResult(1, _output(passed=False)), 1, ASSERTION, True, Outcome.RED),
        (
            CommandResult(1, _output(passed=False, assertion_passed=True)),
            1,
            ASSERTION,
            True,
            Outcome.HOLE,
        ),
        (CommandResult(1, _output(passed=False, marker=False)), 1, ASSERTION, True, Outcome.HOLE),
        (CommandResult(0, "1 skipped in 0.01s\n"), 1, ASSERTION, True, Outcome.VOID),
        (CommandResult(0, ""), 1, ASSERTION, True, Outcome.VOID),
        (CommandResult(0, _output(passed=True)), 2, ASSERTION, True, Outcome.VOID),
        (CommandResult(0, _output(passed=True)), 1, ASSERTION, False, Outcome.VOID),
        (CommandResult(98, _void()), 1, ASSERTION, True, Outcome.VOID_DECLARED),
        (
            CommandResult(98, _PASSING_MARKER + _void()),
            1,
            ASSERTION,
            True,
            Outcome.VOID_DECLARED,
        ),
        (CommandResult(98, _FAILING_MARKER + _void()), 1, ASSERTION, True, Outcome.RED),
        (CommandResult(1, _void()), 1, ASSERTION, True, Outcome.HOLE),
        (CommandResult(98, "1 failed in 0.01s\n"), 1, ASSERTION, True, Outcome.HOLE),
        (CommandResult(98, _void()), 1, None, True, Outcome.VOID_DECLARED),
    ],
)
def test_iteration_classification_distinguishes_red_hole_and_void(
    result: CommandResult,
    collected: int,
    marker: str,
    arm_valid: bool,
    expected: Outcome,
) -> None:
    outcome, _, _, _, _ = classify_iteration(
        result=result,
        collected=collected,
        assertion_id=marker,
        arm_evidence_valid=arm_valid,
    )
    assert outcome is expected


def test_calibration_does_not_require_an_assertion_marker() -> None:
    outcome, _, _, evaluated, assertion_passed = classify_iteration(
        result=CommandResult(0, _output(passed=True, marker=False)),
        collected=1,
        assertion_id=None,
        arm_evidence_valid=True,
    )
    assert outcome is Outcome.PASS
    assert evaluated == 0
    assert assertion_passed is None


def test_assertion_marker_requires_boolean_passed() -> None:
    malformed = f'GATE_ASSERTION {{"ac":"{ASSERTION}","evaluated":true}}\n1 passed in 0.01s\n'
    outcome, _, _, evaluated, assertion_passed = classify_iteration(
        result=CommandResult(0, malformed),
        collected=1,
        assertion_id=ASSERTION,
        arm_evidence_valid=True,
    )
    assert outcome is Outcome.VOID
    assert evaluated == 0
    assert assertion_passed is None


def _multi_marker_output(passed_values: list[bool], *, failed: bool = False) -> str:
    markers = "".join(
        f'GATE_ASSERTION {{"ac":"{ASSERTION}","evaluated":true,"passed":{str(p).lower()}}}\n'
        for p in passed_values
    )
    summary = "1 failed in 0.01s" if failed else "1 passed in 0.01s"
    return f"{markers}{summary}\n"


def test_multiple_binding_markers_pass_only_when_all_pass() -> None:
    outcome, _, _, evaluated, assertion_passed = classify_iteration(
        result=CommandResult(0, _multi_marker_output([True, True, True])),
        collected=1,
        assertion_id=ASSERTION,
        arm_evidence_valid=True,
    )
    assert outcome is Outcome.PASS
    assert evaluated == 3
    assert assertion_passed is True


def test_any_failing_marker_among_several_reds_the_iteration() -> None:
    outcome, _, _, evaluated, assertion_passed = classify_iteration(
        result=CommandResult(1, _multi_marker_output([True, False, True], failed=True)),
        collected=1,
        assertion_id=ASSERTION,
        arm_evidence_valid=True,
    )
    assert outcome is Outcome.RED
    assert evaluated == 3
    assert assertion_passed is False


def test_baseline_requires_deep_green_calibration_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loaded_arm, "REPO", tmp_path)
    baseline = _baseline(tmp_path)
    validate_baseline(baseline, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY)

    legacy = _baseline(tmp_path)
    legacy["schema_version"] = 1
    with pytest.raises(PreflightError, match="schema version is incompatible"):
        validate_baseline(legacy, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY)

    stale = _baseline(tmp_path)
    compatibility = stale["compatibility"]
    assert isinstance(compatibility, dict)
    compatibility["sha256"] = "old"
    with pytest.raises(PreflightError, match="stale"):
        validate_baseline(stale, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY)

    red = _baseline(tmp_path)
    runs = red["runs"]
    assert isinstance(runs, list)
    runs[1] = {"outcome": "RED"}
    with pytest.raises(PreflightError, match="shallow or inconsistent"):
        validate_baseline(red, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY)

    wrong_target = _baseline(tmp_path)
    wrong_target["target"] = TARGET
    with pytest.raises(PreflightError, match="non-canonical"):
        validate_baseline(wrong_target, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY)

    shallow = _baseline(tmp_path)
    shallow["runs"] = [{"outcome": "PASS"} for _ in range(3)]
    with pytest.raises(PreflightError, match="shallow or inconsistent"):
        validate_baseline(shallow, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY)

    bad_digest = _baseline(tmp_path)
    bad_digest_runs = bad_digest["runs"]
    assert isinstance(bad_digest_runs, list)
    assert isinstance(bad_digest_runs[0], dict)
    bad_digest_runs[0]["log_sha256"] = "0" * 64
    with pytest.raises(PreflightError, match="log integrity"):
        validate_baseline(bad_digest, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY)

    traversal = _baseline(tmp_path)
    traversal_runs = traversal["runs"]
    assert isinstance(traversal_runs, list)
    assert isinstance(traversal_runs[0], dict)
    traversal_runs[0]["log_path"] = "../escape.log"
    with pytest.raises(PreflightError, match="escapes the repository"):
        validate_baseline(traversal, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY)

    bad_evidence = _baseline(tmp_path)
    bad_evidence_runs = bad_evidence["runs"]
    assert isinstance(bad_evidence_runs, list)
    assert isinstance(bad_evidence_runs[0], dict)
    tampered = _resource_evidence("real-voice-baseline-1", ArmKind.LOADED)
    tampered["process_cpu_ticks_end"] = 999
    bad_evidence_runs[0]["arm_evidence"] = [tampered]
    with pytest.raises(PreflightError, match="resource evidence is invalid"):
        validate_baseline(bad_evidence, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY)

    missing_retention = _baseline(tmp_path)
    missing_retention_runs = missing_retention["runs"]
    assert isinstance(missing_retention_runs, list)
    assert isinstance(missing_retention_runs[0], dict)
    del missing_retention_runs[0]["pruned_artifacts"]
    with pytest.raises(PreflightError, match="retention evidence is missing"):
        validate_baseline(
            missing_retention,
            arm=ARM,
            compatibility=_compatibility(),
            mode=Mode.CERTIFY,
        )

    retained_models = _baseline(tmp_path)
    raw_retained_runs = retained_models["runs"]
    assert isinstance(raw_retained_runs, list)
    retained_runs = cast(list[object], raw_retained_runs)
    assert isinstance(retained_runs[0], dict)
    retained_run = cast(dict[str, object], retained_runs[0])
    raw_retained_artifacts = retained_run["artifact_dirs"]
    assert isinstance(raw_retained_artifacts, list)
    retained_artifacts = cast(list[object], raw_retained_artifacts)
    assert isinstance(retained_artifacts[0], str)
    retained_model_dir = tmp_path / retained_artifacts[0] / "models"
    retained_model_dir.mkdir(parents=True)
    with pytest.raises(PreflightError, match="retained a per-run model cache"):
        validate_baseline(
            retained_models,
            arm=ARM,
            compatibility=_compatibility(),
            mode=Mode.CERTIFY,
        )


def test_certification_runs_loaded_ten_then_quiet_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline_path = tmp_path / "baseline.json"
    _patch_preflight(monkeypatch, baseline_path=baseline_path)
    seen_arms: list[str] = []

    def runner(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        assert "-s" in argv
        seen_arms.append(
            "loaded" if "THERAPY_E2E_SERVER_CPUS" in env else "quiet"
        )
        expected_arm = seen_arms[-1]
        assert env["THERAPY_E2E_RESOURCE_ARM"] == expected_arm
        if expected_arm == "loaded":
            assert env["THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS"] == "1000000"
        else:
            assert "THERAPY_E2E_MIN_RUNQUEUE_WAIT_NS" not in env
            assert "THERAPY_E2E_SERVER_CPUS" not in env
        output = _output(passed=True)
        log_path.write_text(output, encoding="utf-8")
        return CommandResult(0, output)

    status, manifest_path = run_experiment(
        mode=Mode.CERTIFY,
        arm=ARM,
        target=TARGET,
        assertion_id=ASSERTION,
        baseline_path=baseline_path,
        output_dir=tmp_path / "run",
        python="python",
        command_runner=runner,
    )

    assert status == 0
    assert seen_arms == ["loaded"] * 10 + ["quiet"] * 3
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "PASS"
    assert len(manifest["runs"]) == 13
    assert all(run["log_sha256"] for run in manifest["runs"])


def test_certification_and_sweep_stop_at_first_red(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for mode in (Mode.CERTIFY, Mode.SWEEP):
        baseline_path = tmp_path / f"{mode.value}-baseline.json"
        _patch_preflight(monkeypatch, baseline_path=baseline_path)
        calls = 0

        def runner(
            argv: Sequence[str], env: Mapping[str, str], log_path: Path
        ) -> CommandResult:
            nonlocal calls
            calls += 1
            output = _output(passed=False)
            log_path.write_text(output, encoding="utf-8")
            return CommandResult(1, output)

        status, _ = run_experiment(
            mode=mode,
            arm=ARM,
            target=TARGET,
            assertion_id=ASSERTION,
            baseline_path=baseline_path,
            output_dir=tmp_path / f"{mode.value}-run",
            python="python",
            command_runner=runner,
        )
        assert status == 1
        assert calls == 1


def test_experiment_prunes_and_records_fresh_model_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline_path = tmp_path / "baseline.json"
    _patch_preflight(monkeypatch, baseline_path=baseline_path)
    scratch = tmp_path / ".e2e-tmp"
    artifact = scratch / "real-voice-new"
    monkeypatch.setattr(loaded_arm, "E2E_TMP", scratch)

    def runner(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        del argv
        artifact.mkdir(parents=True)
        _record_launch(env, artifact, supervised=False)
        model = artifact / "models" / "embeddings" / "weights.bin"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"weights")
        (artifact / "server.log").write_text("evidence\n", encoding="utf-8")
        output = f"E2E artifacts: kept {artifact} freed=0.00MB\n" + _output(
            passed=False
        )
        log_path.write_text(output, encoding="utf-8")
        return CommandResult(1, output)

    status, manifest_path = run_experiment(
        mode=Mode.SWEEP,
        arm=ARM,
        target=TARGET,
        assertion_id=ASSERTION,
        baseline_path=baseline_path,
        output_dir=tmp_path / "run",
        python="python",
        command_runner=runner,
    )

    assert status == 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["runs"][0]["pruned_artifacts"] == [
        {"apparent_bytes": 7, "path": ".e2e-tmp/real-voice-new/models"}
    ]
    assert not (artifact / "models").exists()
    assert (artifact / "server.log").is_file()


#: The scratch-dir kind of every isolated-server fixture (`_scratch_dir` in the e2e conftest).
_SERVER_KINDS = (
    "real-voice",
    "real-voice-cold",
    "exact-audio",
    "cold-start",
    "journey",
    "lifecycle-fault",
    "supervised-fault",
    "queued-voice-fault",
    "due-time-fault",
    "memory-workspace",
    "native-capture-diagnostic",
    "e2e-data",
    "e2e-fresh",
)
#: The kinds whose fixture starts `scripts/watchdog.py` (`supervised=True`).
_SUPERVISED_KINDS = frozenset({"supervised-fault", "queued-voice-fault", "due-time-fault"})

#: One supervised main-process incarnation: the startup attempt it announced,
#: its pid (None: it never recorded itself), the CPU set it recorded and was
#: watched on, and the runqueue wait its own watched window accrued. The first
#: one's window is the harness record's.
_Incarnation = tuple[str, int | None, str, int]
_STEADY: tuple[_Incarnation, ...] = (("a1", 123, ARM.server_cpus, ARM.minimum_runqueue_wait_ns),)
#: Each role's command line, as `marker_processes.primary_role` reads it.
_ARGV: dict[str, list[str]] = {
    "server": ["/app/.venv/bin/python", "-m", "therapy.server"],
    "inference": ["/app/.venv/bin/python", "-m", "therapy.inference"],
    "supervisor": ["/app/.venv/bin/python", "scripts/watchdog.py"],
    "supervisor.child": [
        "/app/.venv/bin/python",
        "-c",
        "from multiprocessing.resource_tracker import main;main(5)",
    ],
}


def _argv(role: str) -> list[str]:
    if role.startswith("worker-"):
        index = role.removeprefix("worker-")
        return ["/app/.venv/bin/python", "-m", "therapy.voice.workers", "--index", index]
    return _ARGV[role]


def _record_launch(
    env: Mapping[str, str], data_dir: Path, *, supervised: bool
) -> None:
    """Append the line `_serve_isolated` writes before it launches a server."""
    line = {
        "run_id": env[loaded_arm.RUN_ID_ENV],
        "server_id": data_dir.name,
        "data_dir": str(data_dir),
        "supervised": supervised,
    }
    with Path(env[loaded_arm.LAUNCH_RECORD_ENV]).open("a", encoding="utf-8") as record:
        record.write(json.dumps(line) + "\n")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _record_process(
    data_dir: Path,
    pid: int,
    starttime: int,
    role: str,
    *,
    attempt: str | None = None,
    cpus: str = ARM.server_cpus,
) -> None:
    """The import record `e2e_source_witness` writes for a process, and a main's attempt record."""
    imports = data_dir / loaded_arm.SOURCE_IMPORTS
    _write_json(
        imports / f"{pid}-{starttime}.json",
        {
            "pid": pid,
            "starttime": starttime,
            "origin": "/e2e-tmp/e2e-source/x/src/therapy/__init__.py",
            "argv": _argv(role),
            "witness_sha256": "witness-sha",
        },
    )
    if attempt is not None:
        _write_json(
            imports / loaded_arm.INCARNATIONS / f"{pid}-{starttime}.json",
            {
                "pid": pid,
                "starttime": starttime,
                "attempt": attempt,
                "argv": _argv(role),
                "cpus": cpus,
                "witness_sha256": "witness-sha",
            },
        )


def _watchdog_log(starts: int, *, instance: str = "watchdog-7") -> str:
    """What `scripts/watchdog.py` prints into server.log for `starts` starts, then a stop."""

    def line(event: str, operation: str, retry_count: int | None = None) -> str:
        record: dict[str, object] = {
            "component": "watchdog",
            "event.name": event,
            "operation": operation,
            "outcome": "success",
            "service.instance.id": instance,
        }
        if retry_count is not None:
            record["retry_count"] = retry_count
        return json.dumps(record, sort_keys=True) + "\n"

    lines = [line("watchdog.child.start", "start")]
    for retry in range(1, starts):
        lines += [
            line("watchdog.child.start", "start"),
            line("watchdog.child.restart", "restart", retry),
        ]
    lines += [line("watchdog.stop.requested", "stop"), line("watchdog.child.stop", "stop")]
    return "".join(lines)


def _start_server(
    env: Mapping[str, str],
    scratch: Path,
    name: str,
    *,
    supervised: bool = False,
    evidence: bool = True,
    evidence_run_id: str | None = None,
    incarnations: Sequence[_Incarnation] = _STEADY,
) -> Path:
    """Lay out one isolated server's data dir as the harness leaves it.

    The launch goes into the run's launch record; a supervised server's
    watchdog logs each start into server.log, each incarnation records itself
    through the source witness, and the in-container watcher samples it into
    `RESOURCE_WATCH_NAME`. The first incarnation's samples end where the
    harness record's window does.
    """
    data_dir = scratch / name
    (data_dir / "models").mkdir(parents=True)
    (data_dir / "models" / "weights.bin").write_bytes(b"weights")
    (data_dir / "server.log").write_text(
        _watchdog_log(len(incarnations)) if supervised else "", encoding="utf-8"
    )
    _record_launch(env, data_dir, supervised=supervised)
    watch: list[str] = []
    threshold = ARM.minimum_runqueue_wait_ns
    for index, (attempt, pid, cpus, wait) in enumerate(incarnations):
        if pid is None:
            continue
        born = 10.0 * index + 1
        if supervised:
            _record_process(data_dir, pid, pid * 10, "server", attempt=attempt, cpus=cpus)
            _record_process(data_dir, 9 * 10 + index, 1, "worker-1")
        window = (
            ((0.5, 100, 50), (1.5, 102, 50), (2.5, 104, 50 + threshold))
            if index == 0
            else ((0.5, 1, 7), (1.5, 2, 7), (2.5, 3, 7 + wait))
        )
        for offset, ticks, waited in window:
            sample = {
                "monotonic": born + offset,
                "pid": pid,
                "starttime": pid * 10,
                "cpu_ticks": ticks,
                "runqueue_wait_ns": waited,
                "cpus": cpus,
                "inspector_sha256": "inspector-sha",
            }
            watch.append(json.dumps(sample) + "\n")
    if supervised:
        (data_dir / loaded_arm.RESOURCE_WATCH_NAME).write_text(
            "".join(watch), encoding="utf-8"
        )
    if evidence:
        record = _resource_evidence(
            name,
            ArmKind.LOADED,
            run_id=evidence_run_id or env[loaded_arm.RUN_ID_ENV],
            supervised=supervised,
        )
        last = [pid for _, pid, _, _ in incarnations if pid is not None][-1]
        record |= {"end_pid": last, "end_starttime": last * 10}
        _write_json(data_dir / loaded_arm.ARM_EVIDENCE_NAME, record)
    _write_json(data_dir / "teardown.json", _TEARDOWN)
    return data_dir


def _reports(*data_dirs: Path) -> str:
    """The `E2E artifacts:` line each server's teardown adds to pytest's summary."""
    return "".join(
        f"E2E artifacts: trimmed {data_dir} freed=0.00MB\n" for data_dir in data_dirs
    )


_Start = Callable[[Mapping[str, str], Path, int], str]


def _sweep_runner(scratch: Path, start: _Start) -> Callable[..., CommandResult]:
    runs = iter(range(1, 100))

    def runner(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        del argv
        assert env["THERAPY_E2E_RESOURCE_ARM"] == ArmKind.LOADED.value
        output = start(env, scratch, next(runs)) + "1 passed in 0.01s\n"
        log_path.write_text(output, encoding="utf-8")
        return CommandResult(0, output)

    return runner


def _sweep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start: _Start,
    *,
    output_dir: str = "run",
    mode: Mode = Mode.SWEEP,
) -> dict[str, object]:
    """Sweep a node whose servers `start` lays out and reports, in a shared scratch root."""
    baseline_path = tmp_path / "baseline.json"
    if not baseline_path.exists():
        _patch_preflight(monkeypatch, baseline_path=baseline_path, real_evidence=True)
    _, manifest_path = run_experiment(
        mode=mode,
        arm=ARM,
        target=TARGET,
        assertion_id=None,
        baseline_path=baseline_path,
        output_dir=tmp_path / output_dir,
        python="python",
        command_runner=_sweep_runner(tmp_path / ".e2e-tmp", start),
    )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _runs(manifest: Mapping[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], manifest["runs"])


def _judged(run: Mapping[str, object]) -> list[str]:
    evidence = cast(list[dict[str, object]], run["arm_evidence"])
    return sorted(cast(str, record["server_id"]) for record in evidence)


def _foreign_env(tmp_path: Path) -> dict[str, str]:
    """What another run, sharing this scratch root, hands its own servers."""
    record = tmp_path / "elsewhere" / "launches.jsonl"
    record.parent.mkdir(exist_ok=True)
    return {
        loaded_arm.RUN_ID_ENV: "another-run",
        loaded_arm.LAUNCH_RECORD_ENV: str(record),
    }


@pytest.mark.parametrize("kind", _SERVER_KINDS)
def test_a_sweep_judges_the_server_of_every_fixture_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        name = f"{kind}-r{run}x"
        return _reports(
            _start_server(env, scratch, name, supervised=kind in _SUPERVISED_KINDS)
        )

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert manifest["status"] == Outcome.PASS.value
    runs = _runs(manifest)
    assert len(runs) == 3
    for number, run in enumerate(runs, start=1):
        assert run["artifact_dirs"] == [f".e2e-tmp/{kind}-r{number}x"]
        assert _judged(run) == [f"{kind}-r{number}x"]
        assert run["pruned_artifacts"] == [
            {"apparent_bytes": 7, "path": f".e2e-tmp/{kind}-r{number}x/models"}
        ]


def test_each_iteration_hands_its_servers_its_own_run_id_and_launch_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    handed: list[tuple[str, str]] = []

    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        handed.append((env[loaded_arm.RUN_ID_ENV], env[loaded_arm.LAUNCH_RECORD_ENV]))
        return _reports(_start_server(env, scratch, f"real-voice-r{run}x"))

    _sweep(tmp_path, monkeypatch, start)

    run_ids = [run_id for run_id, _ in handed]
    records = [Path(record) for _, record in handed]
    assert len(set(run_ids)) == len(run_ids) == 3
    assert len(set(records)) == 3
    assert all(record.parent == tmp_path / "run" for record in records)


def test_a_run_that_starts_two_servers_judges_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        return _reports(
            _start_server(env, scratch, f"lifecycle-fault-r{run}x"),
            _start_server(env, scratch, f"real-voice-r{run}x"),
        )

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert manifest["status"] == Outcome.PASS.value
    for number, run in enumerate(_runs(manifest), start=1):
        assert _judged(run) == [f"lifecycle-fault-r{number}x", f"real-voice-r{number}x"]


def test_a_missing_evidence_file_fails_the_run_and_names_its_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        return _reports(
            _start_server(env, scratch, f"real-voice-r{run}x"),
            _start_server(env, scratch, f"lifecycle-fault-r{run}x", evidence=False),
        )

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert manifest["status"] == Outcome.VOID.value
    run = _runs(manifest)[0]
    reason = cast(str, run["reason"])
    assert "lifecycle-fault-r1x" in reason
    assert loaded_arm.ARM_EVIDENCE_NAME in reason
    assert "real-voice-r1x" not in reason
    assert run["arm_evidence"] == []


def test_a_server_killed_before_its_shutdown_line_fails_the_run_and_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        killed = _start_server(env, scratch, f"exact-audio-r{run}x", evidence=False)
        del killed
        return _reports(_start_server(env, scratch, f"real-voice-r{run}x"))

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert manifest["status"] == Outcome.VOID.value
    run = _runs(manifest)[0]
    reason = cast(str, run["reason"])
    assert "exact-audio-r1x: server started but its teardown was not reported" in reason
    assert "real-voice-r1x" not in reason


def test_a_reported_server_this_run_did_not_launch_fails_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        unlaunched = scratch / f"exact-audio-r{run}x"
        unlaunched.mkdir(parents=True)
        return _reports(_start_server(env, scratch, f"real-voice-r{run}x"), unlaunched)

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert manifest["status"] == Outcome.VOID.value
    assert "exact-audio-r1x: reported server is not in this run's launch record" in cast(
        str, _runs(manifest)[0]["reason"]
    )


def test_evidence_another_run_wrote_is_not_this_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        name = f"real-voice-r{run}x"
        return _reports(_start_server(env, scratch, name, evidence_run_id="another-run"))

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert manifest["status"] == Outcome.VOID.value
    assert "real-voice-r1x: evidence belongs to run another-run" in cast(
        str, _runs(manifest)[0]["reason"]
    )


def test_a_foreign_fresh_server_is_neither_judged_nor_cleaned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another agent's server, started during this run in the same scratch root."""
    foreign: list[Path] = []

    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        own = _start_server(env, scratch, f"real-voice-r{run}x")
        foreign.append(
            _start_server(
                _foreign_env(tmp_path), scratch, f"exact-audio-foreign{run}", evidence=False
            )
        )
        return _reports(own)

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert manifest["status"] == Outcome.PASS.value
    for number, run in enumerate(_runs(manifest), start=1):
        assert run["artifact_dirs"] == [f".e2e-tmp/real-voice-r{number}x"]
        assert _judged(run) == [f"real-voice-r{number}x"]
    assert all((path / "models" / "weights.bin").is_file() for path in foreign)


def test_interleaved_runs_sharing_a_scratch_root_each_judge_and_clean_only_their_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run B starts and finishes inside run A's first iteration, between A's two servers."""
    started: dict[str, list[Path]] = {"a": [], "b": []}
    manifests: dict[str, dict[str, object]] = {}

    def start_b(env: Mapping[str, str], scratch: Path, run: int) -> str:
        server = _start_server(env, scratch, f"exact-audio-b{run}")
        started["b"].append(server)
        return _reports(server)

    def start_a(env: Mapping[str, str], scratch: Path, run: int) -> str:
        first = _start_server(env, scratch, f"real-voice-a{run}")
        if not manifests:
            manifests["b"] = _sweep(tmp_path, monkeypatch, start_b, output_dir="run-b")
            assert (first / "models" / "weights.bin").is_file()
        second = _start_server(
            env, scratch, f"supervised-fault-a{run}", supervised=True
        )
        started["a"] += [first, second]
        return _reports(first, second)

    manifests["a"] = _sweep(tmp_path, monkeypatch, start_a, output_dir="run-a")

    assert manifests["a"]["status"] == manifests["b"]["status"] == Outcome.PASS.value
    for number, run in enumerate(_runs(manifests["a"]), start=1):
        assert _judged(run) == [f"real-voice-a{number}", f"supervised-fault-a{number}"]
    for number, run in enumerate(_runs(manifests["b"]), start=1):
        assert _judged(run) == [f"exact-audio-b{number}"]
        assert run["artifact_dirs"] == [f".e2e-tmp/exact-audio-b{number}"]
    assert not any((path / "models").exists() for path in started["a"] + started["b"])


def _incarnation_records(run: Mapping[str, object]) -> list[dict[str, object]]:
    evidence = cast(list[dict[str, object]], run["arm_evidence"])
    return cast(list[dict[str, object]], evidence[0]["incarnations"])


def _supervised(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    incarnations: Sequence[_Incarnation] = _STEADY,
    alter: Callable[[Path], object] = lambda server: None,
) -> dict[str, object]:
    """Sweep a supervised server laid out from `incarnations`, then altered by `alter`."""

    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        server = _start_server(
            env,
            scratch,
            f"supervised-fault-r{run}x",
            supervised=True,
            incarnations=incarnations,
        )
        alter(server)
        return _reports(server)

    return _sweep(tmp_path, monkeypatch, start)


def _reason(manifest: Mapping[str, object]) -> str:
    assert manifest["status"] == Outcome.VOID.value
    return cast(str, _runs(manifest)[0]["reason"])


def test_every_supervised_incarnation_is_judged_and_reported_as_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pinned = ARM.server_cpus
    threshold = ARM.minimum_runqueue_wait_ns
    incarnations: tuple[_Incarnation, ...] = (
        ("a1", 123, pinned, threshold),
        ("a2", 124, pinned, threshold),
        ("a3", 125, pinned, threshold + 5),
    )

    manifest = _supervised(tmp_path, monkeypatch, incarnations)

    assert manifest["status"] == Outcome.PASS.value
    assert [
        (record["attempt"], record["pid"], record["window"], record.get("runqueue_wait_ns"))
        for record in _incarnation_records(_runs(manifest)[0])
    ] == [
        ("a1", 123, "harness record", None),
        ("a2", 124, "own watch", threshold),
        ("a3", 125, "own watch", threshold + 5),
    ]


_FAILED_INCARNATIONS: list[tuple[tuple[_Incarnation, ...], str]] = [
    (
        (("a2", None, ARM.server_cpus, 0),),
        "the watchdog started 2 mains but 1 recorded themselves",
    ),
    ((("a2", 124, "0-15", 0),), "incarnation a2 (pid 124) ran outside the arm's CPU set"),
    (
        (
            ("a2", 124, ARM.server_cpus, ARM.minimum_runqueue_wait_ns - 1),
            ("a3", 125, ARM.server_cpus, ARM.minimum_runqueue_wait_ns),
        ),
        "incarnation a2 (pid 124) did not reach the runqueue threshold in its own window",
    ),
    (
        (("a2", 124, ARM.server_cpus, ARM.minimum_runqueue_wait_ns - 1),),
        "incarnation a2 (pid 124) did not reach the runqueue threshold in its own window",
    ),
]


@pytest.mark.parametrize(
    ("replacements", "named"),
    _FAILED_INCARNATIONS,
    ids=["never-recorded", "unpinned", "middle-not-starved", "last-not-starved"],
)
def test_a_supervised_incarnation_that_fails_its_judgment_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacements: tuple[_Incarnation, ...],
    named: str,
) -> None:
    manifest = _supervised(tmp_path, monkeypatch, (*_STEADY, *replacements))

    assert f"supervised-fault-r1x: {named}" in _reason(manifest)


def test_a_later_incarnation_watched_once_cannot_show_the_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One sample is no window: the wait it carries was accrued before it was seen."""

    def watched_once(server: Path) -> None:
        watch = server / loaded_arm.RESOURCE_WATCH_NAME
        lines = watch.read_text(encoding="utf-8").splitlines(keepends=True)
        watch.write_text(
            "".join(line for line in lines if '"pid": 124' not in line)
            + json.dumps(
                {
                    "monotonic": 13.5,
                    "pid": 124,
                    "starttime": 1240,
                    "cpu_ticks": 3,
                    "runqueue_wait_ns": 10 * ARM.minimum_runqueue_wait_ns,
                    "cpus": ARM.server_cpus,
                    "inspector_sha256": "inspector-sha",
                }
            )
            + "\n",
            encoding="utf-8",
        )

    manifest = _supervised(tmp_path, monkeypatch, _REPLACED, watched_once)

    assert (
        "incarnation a2 (pid 124) did not reach the runqueue threshold in its own window"
        in _reason(manifest)
    )


def test_a_supervised_server_without_its_watch_record_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        server = _start_server(env, scratch, f"due-time-fault-r{run}x", supervised=True)
        (server / loaded_arm.RESOURCE_WATCH_NAME).unlink()
        return _reports(server)

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert (
        f"due-time-fault-r1x: {loaded_arm.RESOURCE_WATCH_NAME} is missing"
        in _reason(manifest)
    )


def test_evidence_must_say_whether_its_server_was_supervised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare server's record claiming a supervisor, or the reverse, is not its own."""

    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        server = _start_server(env, scratch, f"real-voice-r{run}x")
        evidence_path = server / loaded_arm.ARM_EVIDENCE_NAME
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        evidence["supervised"] = True
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
        return _reports(server)

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert "real-voice-r1x: evidence disagrees with its launch on supervision" in _reason(
        manifest
    )


def test_a_launch_line_this_run_did_not_write_fails_it_and_is_never_cleaned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lines in this run's record that are not its own: another id, or a dir outside scratch."""
    strays: list[Path] = []

    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        foreign = _start_server(_foreign_env(tmp_path), scratch, f"exact-audio-f{run}")
        into_ours = _foreign_env(tmp_path) | {
            loaded_arm.LAUNCH_RECORD_ENV: env[loaded_arm.LAUNCH_RECORD_ENV]
        }
        _record_launch(into_ours, foreign, supervised=False)
        outside = tmp_path / "outside" / f"journey-o{run}"
        (outside / "models").mkdir(parents=True)
        _record_launch(env, outside, supervised=False)
        strays.extend([foreign, outside])
        return _reports(_start_server(env, scratch, f"real-voice-r{run}x"))

    manifest = _sweep(tmp_path, monkeypatch, start)

    reason = _reason(manifest)
    assert "launch record line 1 is not this run's" in reason
    assert "journey-o1: launched outside the E2E scratch root" in reason
    assert _runs(manifest)[0]["artifact_dirs"] == [".e2e-tmp/real-voice-r1x"]
    assert all((stray / "models").exists() for stray in strays)


def test_a_server_launched_twice_in_one_record_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        server = _start_server(env, scratch, f"real-voice-r{run}x")
        _record_launch(env, server, supervised=False)
        return _reports(server)

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert "real-voice-r1x: launched twice" in _reason(manifest)


def _tamper(server: Path, **evidence: object) -> Path:
    """Append `watch` samples to the server's watch file; overwrite evidence fields."""
    watch = cast(Sequence[dict[str, object]], evidence.pop("watch", ()))
    if watch:
        with (server / loaded_arm.RESOURCE_WATCH_NAME).open("a", encoding="utf-8") as sink:
            sink.writelines(json.dumps(sample) + "\n" for sample in watch)
    path = server / loaded_arm.ARM_EVIDENCE_NAME
    path.write_text(
        json.dumps(json.loads(path.read_text(encoding="utf-8")) | evidence),
        encoding="utf-8",
    )
    return server


_REPLACED: tuple[_Incarnation, ...] = (
    *_STEADY,
    ("a2", 124, ARM.server_cpus, ARM.minimum_runqueue_wait_ns),
)
_PINNED = ARM.server_cpus


def _second_main(server: Path, *, attempt: str | None) -> None:
    _record_process(server, 126, 1260, "server", attempt=attempt)


def _unwatched_off_arm(server: Path) -> None:
    _tamper(
        server,
        watch=[
            {
                "monotonic": 11.6,
                "pid": 124,
                "starttime": 1240,
                "cpu_ticks": 2,
                "runqueue_wait_ns": 7,
                "cpus": "0-15",
                "inspector_sha256": "inspector-sha",
            }
        ],
    )


def _recorded_off_arm(server: Path) -> None:
    """Its own record says it ran off the arm; no sample happened to see it."""
    (record_path,) = (server / loaded_arm.SOURCE_IMPORTS / loaded_arm.INCARNATIONS).glob(
        "124-*.json"
    )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["cpus"] = "0-15"
    record_path.write_text(json.dumps(record), encoding="utf-8")


def _worker_records_an_attempt(server: Path) -> None:
    _record_process(server, 127, 1270, "worker-2", attempt="a2")


def _no_command_line(server: Path) -> None:
    for path in (server / loaded_arm.SOURCE_IMPORTS).glob("124-*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        del record["argv"]
        path.write_text(json.dumps(record), encoding="utf-8")


_UNACCOUNTED: list[tuple[Callable[[Path], object], str]] = [
    (
        lambda server: _second_main(server, attempt=None),
        "main pid 126 never recorded a startup attempt",
    ),
    (
        lambda server: _second_main(server, attempt="a2"),
        "incarnation a2: recorded by several mains [124, 126]",
    ),
    (_worker_records_an_attempt, "pid 127 recorded attempt a2 but is not a main process"),
    (_no_command_line, "import record 124-1240 has no command line"),
    (_unwatched_off_arm, "incarnation a2 (pid 124) ran outside the arm's CPU set"),
    (_recorded_off_arm, "incarnation a2 (pid 124) ran outside the arm's CPU set"),
    (
        lambda server: _tamper(server, pid=999),
        "first incarnation is not the server the record measured",
    ),
    (
        lambda server: _tamper(server, starttime=1),
        "first incarnation is not the server the record measured",
    ),
    (
        lambda server: _tamper(server, end_pid=999),
        "last incarnation is not the server the record ended on",
    ),
    (
        lambda server: _tamper(server, end_starttime=1),
        "last incarnation is not the server the record ended on",
    ),
    (
        # R8: the window closed on a later process's counters (B's, under A's pid).
        lambda server: _tamper(
            server,
            process_runqueue_wait_ns_end=50 + 2 * ARM.minimum_runqueue_wait_ns,
            process_runqueue_wait_ns_delta=2 * ARM.minimum_runqueue_wait_ns,
        ),
        "the record's window does not end on the first incarnation's last watched sample",
    ),
    (
        lambda server: _tamper(
            server,
            process_runqueue_wait_ns_start=51,
            process_runqueue_wait_ns_delta=ARM.minimum_runqueue_wait_ns - 1,
        ),
        "loaded runqueue threshold was not reached",
    ),
]


@pytest.mark.parametrize(
    ("alter", "named"),
    _UNACCOUNTED,
    ids=[
        "main-without-attempt",
        "two-mains-one-attempt",
        "worker-with-attempt",
        "record-without-argv",
        "watched-off-arm",
        "recorded-off-arm",
        "record-not-first",
        "record-not-first-by-birth",
        "record-not-last",
        "record-not-last-by-birth",
        "window-not-the-first-incarnations",
        "first-window-not-starved",
    ],
)
def test_supervised_evidence_must_account_for_every_main_and_its_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alter: Callable[[Path], object],
    named: str,
) -> None:
    manifest = _supervised(tmp_path, monkeypatch, _REPLACED, alter)

    assert f"supervised-fault-r1x: {named}" in _reason(manifest)


def test_a_process_sampled_with_mains_command_line_is_judged_by_its_own_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker forked from main, sampled before its exec, is still a worker."""

    def pre_exec_worker(server: Path) -> None:
        _record_process(server, 126, 1260, "worker-2")
        _tamper(
            server,
            watch=[
                {
                    "monotonic": 1.2,
                    "pid": 126,
                    "starttime": 1260,
                    "cpu_ticks": 0,
                    "runqueue_wait_ns": 3,
                    "cpus": _PINNED,
                    "inspector_sha256": "inspector-sha",
                }
            ],
        )

    manifest = _supervised(tmp_path, monkeypatch, _STEADY, pre_exec_worker)

    assert manifest["status"] == Outcome.PASS.value
    assert [record["pid"] for record in _incarnation_records(_runs(manifest)[0])] == [123]


def test_a_replaced_main_ends_its_server_role_on_the_last_incarnation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record's server role starts on the first pid and ends on the last; a bare
    server's must still be its one pid throughout."""
    roles = {"server": _role([123], _PINNED) | {"pids_end": [124]}}

    manifest = _supervised(
        tmp_path, monkeypatch, _REPLACED, lambda server: _tamper(server, roles=roles)
    )
    assert manifest["status"] == Outcome.PASS.value

    def bare(env: Mapping[str, str], scratch: Path, run: int) -> str:
        return _reports(_tamper(_start_server(env, scratch, f"real-voice-r{run}x"), roles=roles))

    manifest = _sweep(tmp_path, monkeypatch, bare, output_dir="bare")
    assert "real-voice-r1x: server role evidence does not name the server pid alone" in _reason(
        manifest
    )


@pytest.mark.parametrize(
    "changed", [{"end_starttime": 1}, {"end_pid": 124}, {"starttime": None}]
)
def test_a_bare_servers_record_must_end_on_the_process_it_began_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: dict[str, object]
) -> None:
    """Mutation: compare a bare server's ends by pid alone -> a reused pid passes -> RED."""

    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        return _reports(_tamper(_start_server(env, scratch, f"real-voice-r{run}x"), **changed))

    manifest = _sweep(tmp_path, monkeypatch, start)

    assert "real-voice-r1x: the server changed in flight" in _reason(manifest)


_FAKE_SUPERVISOR = """
import json, os, signal, subprocess, sys, threading, time

log_path = sys.argv[1]
lock = threading.Lock()


def log(name, operation):
    # The watchdog emits under a non-reentrant lock; the sleep widens that window.
    with lock:
        time.sleep(0.3)
        record = {"component": "watchdog", "event.name": name, "operation": operation,
                  "outcome": "success", "service.instance.id": f"watchdog-{os.getpid()}"}
        with open(log_path, "a", encoding="utf-8") as out:
            out.write(json.dumps(record, sort_keys=True) + "\\n")


stop = threading.Event()


def handle(signum, frame):
    log("watchdog.stop.requested", "stop")
    stop.set()


signal.signal(signal.SIGTERM, signal.SIG_IGN if os.environ.get("FAKE_DEAF") else handle)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
log("watchdog.child.start", "start")
print("watchdog.child.start", flush=True)
while not stop.wait(0.05):
    pass
child.terminate()
child.wait()
log("watchdog.child.stop", "stop")
"""

# Like `uv run`: forwards what it receives to the watchdog it started. The delay
# stands for the forwarding hop, so the copy lands while the watchdog is logging.
_FAKE_LAUNCHER = """
import signal, subprocess, sys, time
child = subprocess.Popen(sys.argv[1:])


def forward(received, frame):
    time.sleep(0.15)
    child.send_signal(received)


for signum in (signal.SIGTERM, signal.SIGINT):
    signal.signal(signum, forward)
sys.exit(child.wait())
"""


@contextmanager
def _supervised_tree(
    tmp_path: Path, *, deaf: bool = False
) -> Generator[tuple[str, Path]]:
    """A launcher, a watchdog and its main, all carrying one fresh server marker."""
    marker = f"g1c-reap-{uuid.uuid4().hex}"
    (tmp_path / "scripts").mkdir()
    supervisor = tmp_path / "scripts" / "watchdog.py"
    supervisor.write_text(_FAKE_SUPERVISOR, encoding="utf-8")
    log = tmp_path / loaded_arm.SERVER_LOG_NAME
    env = {**os.environ, "THERAPY_E2E_SERVER_ID": marker}
    if deaf:
        env["FAKE_DEAF"] = "1"
    launcher = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _FAKE_LAUNCHER,
            sys.executable,
            str(supervisor),
            str(log),
        ],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    ready_lines: queue.Queue[str] = queue.Queue()
    stdout = launcher.stdout
    assert stdout is not None
    threading.Thread(
        target=lambda: [ready_lines.put(line) for line in stdout],
        name="fake-watchdog-readiness",
        daemon=True,
    ).start()
    try:
        try:
            ready = ready_lines.get(timeout=10.0)
        except queue.Empty:
            raise AssertionError("fake watchdog never started its main") from None
        assert ready.strip() == "watchdog.child.start"
        yield marker, tmp_path
    finally:
        reap_e2e_server.reap(marker)
        launcher.kill()
        launcher.wait()


def test_the_reaper_lets_the_watchdog_log_its_own_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Signalled with its launcher and main, the watchdog takes a second SIGTERM mid-log,
    deadlocks on its own log lock and is killed with its stop unwritten -> VOID.

    Mutation: signal every leader at once -> the stop is lost -> RED. Mutation:
    pick the supervisor by `scripts/watchdog.py` in its command line, which also
    names its launcher -> RED.
    """
    monkeypatch.setattr(reap_e2e_server, "_DRAIN_S", 3, raising=False)
    with _supervised_tree(tmp_path) as (marker, server):
        assert reap_e2e_server.drain(marker) == (0, False)

    assert loaded_arm._watchdog_starts(server) == 1  # pyright: ignore[reportPrivateUsage]


def test_a_watchdog_that_outlives_its_bound_is_reaped_and_its_run_void(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drain still succeeds; the expiry is reported apart from it.

    Mutation: give up once the bound expires instead of reaping the rest -> RED.
    Mutation: report the grace as kept once the drain succeeds -> RED.
    """
    monkeypatch.setattr(reap_e2e_server, "_SUPERVISOR_GRACE_S", 0.5, raising=False)
    monkeypatch.setattr(reap_e2e_server, "_DRAIN_S", 2, raising=False)
    with _supervised_tree(tmp_path, deaf=True) as (marker, server):
        started = time.monotonic()
        assert reap_e2e_server.drain(marker) == (0, True)
        assert time.monotonic() - started >= 0.5
        survivors = reap_e2e_server._marked(  # pyright: ignore[reportPrivateUsage]
            os.fsencode(f"THERAPY_E2E_SERVER_ID={marker}")
        )
        assert not survivors

    with pytest.raises(
        loaded_arm.EvidenceError, match="does not show the supervisor stopped"
    ):
        loaded_arm._watchdog_starts(server)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("margin", "expired"), [(-0.01, False), (0.01, True)], ids=["before", "after"]
)
def test_the_watchdog_must_be_gone_by_its_grace_plus_one_poll(
    monkeypatch: pytest.MonkeyPatch, margin: float, expired: bool
) -> None:
    """Mutation: bound the wait by the grace alone -> RED."""
    exits_after = reap_e2e_server._SUPERVISOR_BOUND_S + margin  # pyright: ignore[reportPrivateUsage]
    clock = [0.0]
    watchdog = Path("/proc/7")

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    def alive(*_: object) -> bool:
        return clock[0] < exits_after

    def marked(marker: bytes) -> list[Path]:
        return [watchdog] if alive() else []

    def unsignalled(*_: object) -> None:
        return None

    monkeypatch.setattr(reap_e2e_server.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(reap_e2e_server.time, "sleep", sleep)
    monkeypatch.setattr(reap_e2e_server, "_marked", marked)
    monkeypatch.setattr(reap_e2e_server, "_has_marker", alive)
    monkeypatch.setattr(reap_e2e_server, "_supervisor", alive)
    monkeypatch.setattr(reap_e2e_server, "_signal_marked", unsignalled)

    assert reap_e2e_server.drain("supervised-fault-edge") == (0, expired)


def test_a_bound_that_passes_between_check_and_sleep_does_not_crash_the_reap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation: drop the floor on the last sleep -> a negative sleep raises -> RED."""
    bound = reap_e2e_server._SUPERVISOR_BOUND_S  # pyright: ignore[reportPrivateUsage]
    # Start, bound, the loop's check just inside it, then the sleep's read past it.
    readings = iter([0.0, 0.0, bound - 0.01])
    watchdog: list[list[Path]] = [[Path("/proc/7")]]

    def monotonic() -> float:
        return next(readings, bound + 0.01)

    def sleep(seconds: float) -> None:
        if seconds < 0:
            raise ValueError("sleep length must be non-negative")

    def marked(marker: bytes) -> list[Path]:
        return watchdog.pop() if watchdog else []

    def alive(*_: object) -> bool:
        return True

    def unsignalled(*_: object) -> None:
        return None

    monkeypatch.setattr(reap_e2e_server.time, "monotonic", monotonic)
    monkeypatch.setattr(reap_e2e_server.time, "sleep", sleep)
    monkeypatch.setattr(reap_e2e_server, "_marked", marked)
    monkeypatch.setattr(reap_e2e_server, "_has_marker", alive)
    monkeypatch.setattr(reap_e2e_server, "_supervisor", alive)
    monkeypatch.setattr(reap_e2e_server, "_signal_marked", unsignalled)

    assert reap_e2e_server.drain("supervised-fault-edge") == (0, True)


def test_the_reaper_reports_its_own_bytes_and_its_grace(tmp_path: Path) -> None:
    """Mutation: report the checkout's hash, not the running file's -> RED."""
    reaper = tmp_path / "reaper.py"
    reaper.write_bytes(Path(reap_e2e_server.__file__).read_bytes() + b"# copy\n")

    result = subprocess.run(
        [sys.executable, "-I", str(reaper), f"g1c-none-{uuid.uuid4().hex}"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 0
    assert json.loads(result.stdout.splitlines()[-1]) == {
        "reaper_sha256": hashlib.sha256(reaper.read_bytes()).hexdigest(),
        "supervisor_grace_expired": False,
    }


def _log(server: Path, text: str) -> None:
    (server / "server.log").write_text(text, encoding="utf-8")


def _drop_lines(server: Path, *needles: str) -> None:
    log = server / "server.log"
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
    _log(server, "".join(line for line in lines if not any(n in line for n in needles)))


def _renumber_restart(server: Path) -> None:
    log = server / "server.log"
    _log(server, log.read_text(encoding="utf-8").replace('"retry_count": 1', '"retry_count": 2'))


def _second_supervisor(server: Path) -> None:
    log = server / "server.log"
    text = log.read_text(encoding="utf-8")
    head, _, tail = text.partition("\n")
    _log(server, head + "\n" + tail.replace("watchdog-7", "watchdog-8"))


def _failed_restart(server: Path) -> None:
    log = server / "server.log"
    text = log.read_text(encoding="utf-8")
    _log(
        server,
        text.replace(
            '"outcome": "success", "retry_count": 1',
            '"outcome": "error", "retry_count": 1',
        ),
    )


def _server_log_gone(server: Path) -> None:
    (server / "server.log").unlink()


def _stop_timed_out(server: Path) -> None:
    """What `scripts/watchdog.py` logs when its main outlives the stop: a timeout, then a stop."""
    log = server / "server.log"
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
    timeout = lines[-1].replace('"outcome": "success"', '"outcome": "timeout"')
    _log(server, "".join([*lines[:-1], timeout, lines[-1]]))


_UNRECONCILED: list[tuple[Callable[[Path], object], str]] = [
    (
        lambda server: _drop_lines(server, "watchdog.child.restart"),
        "the watchdog restarted its main 0 times but logged 2 starts",
    ),
    (
        lambda server: _drop_lines(server, "watchdog.child.restart", "child.start"),
        "the watchdog log shows no start",
    ),
    (
        lambda server: _log(
            server,
            (server / "server.log").read_text(encoding="utf-8")
            + "[watchdog] watchdog.child.restart\n",
        ),
        "the watchdog log has an unstructured watchdog line",
    ),
    (
        lambda server: _log(
            server,
            (server / "server.log").read_text(encoding="utf-8")
            + '{"component": "watchdog", "event.name": "watchdog.chi\n',
        ),
        "the watchdog log has an unstructured watchdog line",
    ),
    (
        lambda server: _drop_lines(server, "watchdog.child.stop"),
        "the watchdog log does not show the supervisor stopped after its last start",
    ),
    (_renumber_restart, "the watchdog's restarts are not numbered 1 to 1"),
    (_second_supervisor, "the watchdog log comes from more than one supervisor"),
    (_failed_restart, "the watchdog log shows a failed start"),
    (_server_log_gone, "the watchdog log is unreadable"),
    (_stop_timed_out, "the watchdog log shows an unclean stop"),
]


@pytest.mark.parametrize(
    ("alter", "named"),
    _UNRECONCILED,
    ids=[
        "restart-unlogged",
        "no-start",
        "fallback-line",
        "torn-line",
        "no-stop",
        "restarts-misnumbered",
        "two-supervisors",
        "failed-restart",
        "log-gone",
        "stop-timed-out",
    ],
)
def test_every_watchdog_start_is_accounted_for_by_a_main_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alter: Callable[[Path], object],
    named: str,
) -> None:
    """1 + the restarts the watchdog logged must equal the mains that recorded themselves."""
    manifest = _supervised(tmp_path, monkeypatch, _REPLACED, alter)

    assert f"supervised-fault-r1x: {named}" in _reason(manifest)


def test_a_start_the_witness_never_saw_is_not_hidden_by_its_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A main that died before it recorded itself still has its start in the log."""

    def one_more_start(server: Path) -> None:
        _log(server, _watchdog_log(3))

    manifest = _supervised(tmp_path, monkeypatch, _REPLACED, one_more_start)

    assert "the watchdog started 3 mains but 2 recorded themselves" in _reason(manifest)


def _torn_down(server: Path, **fields: object) -> None:
    _write_json(server / "teardown.json", _TEARDOWN | fields)


_TORN_DOWN: list[tuple[Callable[[Path], object], str]] = [
    (
        lambda server: _torn_down(server, supervisor_grace_expired=True),
        "its watchdog was still alive when its stop grace expired",
    ),
    (
        lambda server: (server / "teardown.json").unlink(),
        "its teardown record is missing",
    ),
    (
        lambda server: _torn_down(
            server, supervisor_grace_expired=None, reaper_sha256=[None, "reaper-sha"]
        ),
        "its teardown cannot tell whether its watchdog outlived its stop grace",
    ),
    (
        lambda server: _torn_down(server, reaped=False),
        "its teardown did not confirm it gone",
    ),
    (
        lambda server: _torn_down(server, reaper_sha256=["reaper-sha", "other"]),
        "its teardown ran more than one reaper",
    ),
    (
        lambda server: _torn_down(server, reaper_sha256=[]),
        "its teardown ran no reaper",
    ),
]


@pytest.mark.parametrize(
    ("alter", "named"),
    _TORN_DOWN,
    ids=[
        "grace-expired",
        "no-record",
        "grace-unknown",
        "not-gone",
        "two-reapers",
        "no-reaper",
    ],
)
def test_a_server_whose_teardown_was_not_clean_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alter: Callable[[Path], object],
    named: str,
) -> None:
    """A watchdog alive at the grace bound is VOID however the drain ends.

    Mutation: drop the teardown check -> RED.
    """
    manifest = _supervised(tmp_path, monkeypatch, _REPLACED, alter)

    assert f"supervised-fault-r1x: {named}" in _reason(manifest)


_R5 = cast(
    dict[str, dict[str, object]],
    json.loads(
        (Path(__file__).parents[2] / "fixtures" / "loaded_arm_r5_supervised.json").read_text(
            encoding="utf-8"
        )
    )["servers"],
)


def _lay_out_r5(scratch: Path, name: str) -> tuple[loaded_arm.LaunchedServer, dict[str, object]]:
    """One of R5's real supervised data dirs, its records written as the processes now write them."""
    run = _R5[name]
    data_dir = scratch / name
    roles = cast(dict[str, str], run["roles"])
    announced = cast(dict[str, str], run["announced"])
    for pid, starttime in cast(list[list[int]], run["imports"]):
        _record_process(
            data_dir,
            pid,
            starttime,
            roles[str(pid)],
            attempt=announced.get(str(pid)),
            cpus="0-1",
        )
    (data_dir / loaded_arm.RESOURCE_WATCH_NAME).write_text(
        "".join(
            json.dumps(
                cast(dict[str, object], sample) | {"inspector_sha256": "inspector-sha"}
            )
            + "\n"
            for sample in cast(list[object], run["watch"])
        ),
        encoding="utf-8",
    )
    _write_json(data_dir / "teardown.json", _TEARDOWN)
    mains = sorted(
        (starttime, pid)
        for pid, starttime in cast(list[list[int]], run["imports"])
        if roles[str(pid)] == "server"
    )
    (data_dir / "server.log").write_text(_watchdog_log(len(mains)), encoding="utf-8")
    evidence = cast(dict[str, object], run["evidence"]) | {
        "loaded_sha256": _LOADED,
        "starttime": mains[0][0],
        "end_pid": mains[-1][1],
        "end_starttime": mains[-1][0],
    }
    _write_json(data_dir / loaded_arm.ARM_EVIDENCE_NAME, evidence)
    compatibility: dict[str, object] = {
        "values": {
            "container": {
                "effective_cpus": evidence["container_effective_cpus"],
                "memory_max_bytes": evidence["memory_max_bytes"],
            }
        }
    }
    return loaded_arm.LaunchedServer(data_dir, True), compatibility


@pytest.mark.parametrize(
    ("name", "judged"),
    [
        (
            "supervised-fault-zw55sl6s",
            [("91fca3d87d174e3586da27bf1487796b", 263418, "harness record")],
        ),
        (
            "supervised-fault-ecpwogpi",
            [
                ("8be85f8623ba472b88d3db175525ca7e", 264682, "harness record"),
                ("67c4d959e98541b89defe44987133d38", 264953, "own watch"),
            ],
        ),
    ],
    ids=["ac15-worker-sampled-before-exec", "main-replaced-after-the-test"],
)
def test_r5s_supervised_runs_judge_each_main_by_its_own_record(
    tmp_path: Path, name: str, judged: list[tuple[str, int, str]]
) -> None:
    """R5 voided both; each main was sampled before its bootstrap line, and a worker
    sampled between fork and exec still had main's command line."""
    server, compatibility = _lay_out_r5(tmp_path, name)
    run_id = cast(dict[str, object], _R5[name]["evidence"])["run_id"]

    valid, records, problem = loaded_arm.validate_arm_evidence(
        [server],
        run_id=cast(str, run_id),
        arm=ARM,
        arm_kind=ArmKind.LOADED,
        compatibility=compatibility,
    )

    assert (valid, problem) == (True, None)
    assert [
        (record["attempt"], record["pid"], record["window"])
        for record in cast(list[dict[str, object]], records[0]["incarnations"])
    ] == judged


def _loaded_elsewhere(env: Mapping[str, str], scratch: Path, run: int) -> str:
    server = _start_server(env, scratch, f"real-voice-r{run}x")
    _tamper(server, loaded_sha256=_LOADED | {"marker_processes": "override-sha"})
    return _reports(server)


def test_an_official_run_on_helpers_other_than_the_checkouts_is_void(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: skip the loaded-bytes check -> an override's run counts as official -> RED."""
    manifest = _sweep(tmp_path, monkeypatch, _loaded_elsewhere)

    assert "real-voice-r1x: loaded marker_processes differs from the checkout's" in _reason(
        manifest
    )


def test_an_official_run_without_loaded_hashes_is_void(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unrecorded(env: Mapping[str, str], scratch: Path, run: int) -> str:
        server = _start_server(env, scratch, f"real-voice-r{run}x")
        evidence_path = server / loaded_arm.ARM_EVIDENCE_NAME
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        del evidence["loaded_sha256"]
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
        return _reports(server)

    manifest = _sweep(tmp_path, monkeypatch, unrecorded)

    assert "real-voice-r1x: loaded isolated_server differs from the checkout's" in _reason(
        manifest
    )


def test_a_mutation_run_records_the_bytes_it_loaded_without_voiding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _sweep(tmp_path, monkeypatch, _loaded_elsewhere, mode=Mode.MUTATE)

    run = _runs(manifest)[0]
    assert run["outcome"] == Outcome.PASS.value
    evidence = cast(list[dict[str, object]], run["arm_evidence"])
    assert evidence[0]["loaded_sha256"] == _LOADED | {
        "marker_processes": "override-sha",
        "reap_e2e_server": "reaper-sha",
    }


def _watched_by(server: Path, inspector: str, *, from_row: int = 0) -> None:
    watch = server / loaded_arm.RESOURCE_WATCH_NAME
    rows = watch.read_text(encoding="utf-8").splitlines(keepends=True)
    rows[from_row:] = [
        row.replace("inspector-sha", inspector) for row in rows[from_row:]
    ]
    watch.write_text("".join(rows), encoding="utf-8")


def _recorded_by(server: Path, witness: str | None) -> None:
    """Rewrite a worker's import record as another witness, or none, would have written it."""
    record = server / loaded_arm.SOURCE_IMPORTS / "91-1.json"
    fields = json.loads(record.read_text(encoding="utf-8"))
    if witness is None:
        del fields["witness_sha256"]
    else:
        fields["witness_sha256"] = witness
    record.write_text(json.dumps(fields), encoding="utf-8")


_OTHER_BYTES: list[tuple[Callable[[Path], object], str]] = [
    (
        lambda server: _torn_down(server, reaper_sha256=["app-reaper"]),
        "loaded reap_e2e_server differs from the checkout's",
    ),
    (
        lambda server: _tamper(
            server, loaded_sha256=_LOADED | {"marker_processes_start": "x"}
        ),
        "loaded marker_processes_start differs from the checkout's",
    ),
    (
        lambda server: _watched_by(server, "override-sha"),
        "loaded marker_processes_watch differs from the checkout's",
    ),
]


@pytest.mark.parametrize(
    ("alter", "named"),
    _OTHER_BYTES,
    ids=["reaper", "start-inspector", "watch-inspector"],
)
def test_an_official_run_on_any_other_evidence_bytes_is_void(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alter: Callable[[Path], object],
    named: str,
) -> None:
    """Every inspector that supplied evidence, and the reaper that ran, is the checkout's.

    Mutation: compare the finishing inspector alone -> RED. Mutation: leave the
    reaper out of the official check -> RED.
    """
    manifest = _supervised(tmp_path, monkeypatch, _REPLACED, alter)

    assert f"supervised-fault-r1x: {named}" in _reason(manifest)


_DISAGREEING: list[tuple[Callable[[Path], object], str]] = [
    (
        lambda server: _watched_by(server, "second-inspector", from_row=1),
        "resource-watch.jsonl was sampled by more than one inspector",
    ),
    (
        lambda server: _recorded_by(server, "another-witness"),
        "import record 91-1 was not written by the witness the record names",
    ),
    (
        lambda server: _recorded_by(server, None),
        "import record 91-1 was not written by the witness the record names",
    ),
]


@pytest.mark.parametrize(
    ("alter", "named"),
    _DISAGREEING,
    ids=["two-watch-inspectors", "other-witness", "unattested-record"],
)
def test_evidence_whose_writers_disagree_fails_the_run_in_any_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alter: Callable[[Path], object],
    named: str,
) -> None:
    """The witness attests itself from the interpreter it runs in; the watcher on every row.

    Mutation: skip the witness's self-hash -> RED.
    """

    def start(env: Mapping[str, str], scratch: Path, run: int) -> str:
        server = _start_server(
            env,
            scratch,
            f"supervised-fault-r{run}x",
            supervised=True,
            incarnations=_REPLACED,
        )
        alter(server)
        return _reports(server)

    manifest = _sweep(tmp_path, monkeypatch, start, mode=Mode.MUTATE)

    assert f"supervised-fault-r1x: {named}" in _reason(manifest)


def test_classification_completes_predeclared_runs_after_red(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline_path = tmp_path / "baseline.json"
    _patch_preflight(monkeypatch, baseline_path=baseline_path)
    arms: list[str] = []

    def runner(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        loaded = "THERAPY_E2E_SERVER_CPUS" in env
        arms.append("loaded" if loaded else "quiet")
        output = _output(passed=not loaded)
        log_path.write_text(output, encoding="utf-8")
        return CommandResult(1 if loaded else 0, output)

    status, manifest_path = run_experiment(
        mode=Mode.CLASSIFY,
        arm=ARM,
        target=TARGET,
        assertion_id=ASSERTION,
        baseline_path=baseline_path,
        output_dir=tmp_path / "run",
        python="python",
        command_runner=runner,
    )

    assert status == 1
    assert arms == ["loaded"] * 3 + ["quiet"] * 3
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert [run["outcome"] for run in manifest["runs"]] == ["RED"] * 3 + [
        "PASS"
    ] * 3


def test_missing_baseline_refuses_before_collection_or_sut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_preflight(monkeypatch, baseline_path=None)

    def forbidden_collection(python: str, target: str) -> tuple[int, list[str]]:
        pytest.fail("collection must not start")

    monkeypatch.setattr(
        loaded_arm,
        "_collect_target",
        forbidden_collection,
    )

    status, manifest_path = run_experiment(
        mode=Mode.SWEEP,
        arm=ARM,
        target=TARGET,
        assertion_id=ASSERTION,
        baseline_path=None,
        output_dir=tmp_path / "run",
        python="python",
    )

    assert status == 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "VOID_SETUP"
    assert "requires --baseline" in manifest["error"]


def test_calibrate_rejects_noncanonical_target_before_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_preflight(monkeypatch, baseline_path=None)

    def forbidden_compatibility(
        arm: ArmDefinition, python: str
    ) -> dict[str, object]:
        pytest.fail("compatibility inspection must not start")

    monkeypatch.setattr(loaded_arm, "_compatibility", forbidden_compatibility)
    status, manifest_path = run_experiment(
        mode=Mode.CALIBRATE,
        arm=ARM,
        target=TARGET,
        assertion_id=None,
        baseline_path=None,
        output_dir=tmp_path / "run",
        python="python",
    )
    assert status == 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "VOID_SETUP"
    assert "canonical target" in manifest["error"]


def test_interruption_preserves_partial_manifest_and_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_preflight(monkeypatch, baseline_path=None)

    def interrupted(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        log_path.write_text("partial evidence\n", encoding="utf-8")
        raise KeyboardInterrupt

    cleanup: dict[str, object] = {
        "success": True,
        "pids_before": ["123"],
        "pids_after": [],
    }

    def cleanup_stub(launches: Sequence[tuple[Path, str]]) -> dict[str, object]:
        return cleanup

    monkeypatch.setattr(loaded_arm, "_reap_owned_servers", cleanup_stub)

    status, manifest_path = run_experiment(
        mode=Mode.CALIBRATE,
        arm=ARM,
        target=ARM.calibration_target,
        assertion_id=None,
        baseline_path=None,
        output_dir=tmp_path / "run",
        python="python",
        command_runner=interrupted,
    )

    assert status == 3
    assert (tmp_path / "run/iteration-001-loaded.log").read_text() == "partial evidence\n"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "VOID"
    assert manifest["interrupted"] is True
    assert manifest["interruption_cleanup"] == cleanup
    assert manifest["active_iteration"]["log_path"].endswith(
        "iteration-001-loaded.log"
    )
    assert manifest["active_iteration"]["log_exists"] is True
    assert manifest["active_iteration"]["log_size_bytes"] == len(
        "partial evidence\n"
    )
    assert manifest["active_iteration"]["log_sha256"] == hashlib.sha256(
        b"partial evidence\n"
    ).hexdigest()


def test_post_start_preflight_error_records_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_preflight(monkeypatch, baseline_path=None)
    cleanup: dict[str, object] = {
        "success": True,
        "pids_before": ["321"],
        "pids_after": [],
    }

    def cleanup_stub(launches: Sequence[tuple[Path, str]]) -> dict[str, object]:
        return cleanup

    def runner(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        log_path.write_text("preflight partial\n", encoding="utf-8")
        raise PreflightError("source moved")

    monkeypatch.setattr(loaded_arm, "_reap_owned_servers", cleanup_stub)
    status, manifest_path = run_experiment(
        mode=Mode.CALIBRATE,
        arm=ARM,
        target=ARM.calibration_target,
        assertion_id=None,
        baseline_path=None,
        output_dir=tmp_path / "run",
        python="python",
        command_runner=runner,
    )
    assert status == 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "VOID"
    assert manifest["cleanup"] == cleanup
    assert manifest["active_iteration"]["log_size_bytes"] == len(
        "preflight partial\n"
    )


def test_unexpected_post_start_exception_preserves_evidence_then_reraises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_preflight(monkeypatch, baseline_path=None)
    cleanup: dict[str, object] = {
        "success": True,
        "pids_before": ["654"],
        "pids_after": [],
    }

    def cleanup_stub(launches: Sequence[tuple[Path, str]]) -> dict[str, object]:
        return cleanup

    def runner(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        log_path.write_text("unexpected partial\n", encoding="utf-8")
        raise RuntimeError("runner broke")

    monkeypatch.setattr(loaded_arm, "_reap_owned_servers", cleanup_stub)
    with pytest.raises(RuntimeError, match="runner broke"):
        run_experiment(
            mode=Mode.CALIBRATE,
            arm=ARM,
            target=ARM.calibration_target,
            assertion_id=None,
            baseline_path=None,
            output_dir=tmp_path / "run",
            python="python",
            command_runner=runner,
        )
    manifest = json.loads(
        (tmp_path / "run/manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "VOID"
    assert manifest["unexpected_exception"] is True
    assert manifest["cleanup"] == cleanup
    assert manifest["active_iteration"]["arm"] == "loaded"
    assert manifest["active_iteration"]["log_sha256"] == hashlib.sha256(
        b"unexpected partial\n"
    ).hexdigest()


def test_sigterm_handler_uses_interrupt_evidence_path() -> None:
    with pytest.raises(KeyboardInterrupt):
        loaded_arm.interrupt_on_sigterm(15, None)


def test_loaded_evidence_requires_positive_in_flight_cpu_witness(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "real-voice-one"
    artifact.mkdir()
    evidence = _resource_evidence(artifact.name, ArmKind.LOADED)
    (artifact / loaded_arm.ARM_EVIDENCE_NAME).write_text(
        json.dumps(evidence), encoding="utf-8"
    )
    _write_json(artifact / "teardown.json", _TEARDOWN)
    valid, _, _ = loaded_arm.validate_arm_evidence(
        [loaded_arm.LaunchedServer(artifact, supervised=False)],
        run_id="run-1",
        arm=ARM,
        arm_kind=ArmKind.LOADED,
        compatibility=_compatibility(),
    )
    assert valid is True

    evidence["process_cpu_ticks_delta"] = 0
    (artifact / loaded_arm.ARM_EVIDENCE_NAME).write_text(
        json.dumps(evidence), encoding="utf-8"
    )
    valid, _, _ = loaded_arm.validate_arm_evidence(
        [loaded_arm.LaunchedServer(artifact, supervised=False)],
        run_id="run-1",
        arm=ARM,
        arm_kind=ArmKind.LOADED,
        compatibility=_compatibility(),
    )
    assert valid is False

    evidence = _resource_evidence(artifact.name, ArmKind.QUIET)
    (artifact / loaded_arm.ARM_EVIDENCE_NAME).write_text(
        json.dumps(evidence), encoding="utf-8"
    )
    valid, _, _ = loaded_arm.validate_arm_evidence(
        [loaded_arm.LaunchedServer(artifact, supervised=False)],
        run_id="run-1",
        arm=ARM,
        arm_kind=ArmKind.QUIET,
        compatibility=_compatibility(),
    )
    assert valid is True


def test_official_source_must_be_clean() -> None:
    loaded_arm.require_clean_source({"dirty": False}, mode=Mode.CERTIFY)
    with pytest.raises(PreflightError, match="clean working tree"):
        loaded_arm.require_clean_source({"dirty": True}, mode=Mode.CERTIFY)


def test_mutation_runs_accept_a_dirty_tree_but_are_never_official() -> None:
    loaded_arm.require_clean_source({"dirty": True}, mode=Mode.MUTATE)
    assert loaded_arm.is_official(Mode.MUTATE) is False
    assert all(loaded_arm.is_official(mode) for mode in Mode if mode is not Mode.MUTATE)
    assert loaded_arm.mode_plan(Mode.MUTATE) == (Phase(ArmKind.LOADED, 1),)


def test_mutation_baseline_ignores_source_identity_but_not_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loaded_arm, "REPO", tmp_path)
    baseline = _baseline(tmp_path)
    mutated = _compatibility()
    values = mutated["values"]
    assert isinstance(values, dict)
    values["source"] = {
        "head": "b" * 40,
        "dirty": True,
        "status_sha256": "changed",
        "working_tree_sha256": "changed",
    }
    with pytest.raises(PreflightError, match="baseline compatibility"):
        validate_baseline(baseline, arm=ARM, compatibility=mutated, mode=Mode.CERTIFY)
    validate_baseline(baseline, arm=ARM, compatibility=mutated, mode=Mode.MUTATE)

    off_host = _compatibility()
    off_host_values = off_host["values"]
    assert isinstance(off_host_values, dict)
    off_host_values["host"] = {"node": "a-different-machine"}
    with pytest.raises(PreflightError, match="environment fingerprint is stale"):
        validate_baseline(baseline, arm=ARM, compatibility=off_host, mode=Mode.MUTATE)


def test_no_leaked_servers_is_a_successful_empty_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[list[str]] = []

    def capture(argv: Sequence[str], *, env: Mapping[str, str] | None = None) -> str:
        del env
        captured.append(list(argv))
        return ""

    monkeypatch.setattr(loaded_arm, "_run_capture", capture)

    assert loaded_arm.leaked_server_pids() == []
    assert captured[0][7].endswith("done; exit 0")


def _interrupted_with(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    launch: Callable[[Mapping[str, str], Path], object],
    reaped: Callable[[str], bool] = lambda marker: True,
) -> tuple[dict[str, object], list[str]]:
    """Interrupt an iteration once `launch` has run; the markers the arm asked the reaper for."""
    _patch_preflight(monkeypatch, baseline_path=None, real_evidence=True)
    monkeypatch.setattr(loaded_arm, "E2E_TMP", tmp_path / ".e2e-tmp")
    asked: list[str] = []
    monkeypatch.setattr(
        loaded_arm, "reap_marker", _reaper(reaped, asked), raising=False
    )

    def interrupted(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        log_path.write_text("partial\n", encoding="utf-8")
        launch(env, Path(env[loaded_arm.LAUNCH_RECORD_ENV]))
        raise KeyboardInterrupt

    status, manifest_path = run_experiment(
        mode=Mode.CALIBRATE,
        arm=ARM,
        target=ARM.calibration_target,
        assertion_id=None,
        baseline_path=None,
        output_dir=tmp_path / "run",
        python="python",
        command_runner=interrupted,
    )
    assert status == 3
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return cast(dict[str, object], manifest["interruption_cleanup"]), asked


def test_an_interrupted_run_reaps_only_the_servers_in_its_own_launch_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another run's servers survive, even one whose id ours prefixes; each of ours is
    reaped by its exact marker, a supervised one's watcher too.

    Mutation: scan for marked processes and signal them -> another run's server
    is a candidate -> RED.
    """
    own = "supervised-fault-own1"

    def launch(env: Mapping[str, str], record: Path) -> None:
        scratch = tmp_path / ".e2e-tmp"
        _record_launch(env, scratch / own, supervised=True)
        _record_launch(env, scratch / "real-voice-own2", supervised=False)
        _record_launch(_foreign_env(tmp_path), scratch / f"{own}0", supervised=False)

    cleanup, asked = _interrupted_with(tmp_path, monkeypatch, launch)

    assert asked == [own, f"{own}.watch", "real-voice-own2"]
    assert cleanup == {
        "success": True,
        "inventory": "complete",
        "reaped": {own: True, f"{own}.watch": True, "real-voice-own2": True},
        "supervisor_grace_expired": [],
        "reaper_sha256": ["reaper-sha"],
    }


def test_a_server_the_reaper_cannot_confirm_gone_fails_the_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def launch(env: Mapping[str, str], record: Path) -> None:
        _record_launch(env, tmp_path / ".e2e-tmp" / "exact-audio-own1", supervised=False)

    cleanup, _ = _interrupted_with(
        tmp_path, monkeypatch, launch, reaped=lambda marker: False
    )

    assert cleanup["success"] is False
    assert cleanup["reaped"] == {"exact-audio-own1": False}


def _without_teardown(env: Mapping[str, str], scratch: Path, run: int) -> str:
    """A child the hard timeout ended with `os._exit`: no fixture `finally`, no summary."""
    server = _start_server(env, scratch, f"supervised-fault-r{run}x", supervised=True)
    (server / "teardown.json").unlink()
    return ""


def test_a_child_that_returns_without_its_teardown_has_its_servers_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: reap owned servers only when the child raised -> RED."""
    baseline_path = tmp_path / "baseline.json"
    _patch_preflight(monkeypatch, baseline_path=baseline_path, real_evidence=True)
    asked: list[str] = []
    monkeypatch.setattr(loaded_arm, "reap_marker", _reaper(asked=asked), raising=False)

    manifest = _sweep(tmp_path, monkeypatch, _without_teardown)

    run = _runs(manifest)[0]
    assert asked[:2] == ["supervised-fault-r1x", "supervised-fault-r1x.watch"]
    assert run["cleanup"] == {
        "success": True,
        "inventory": "complete",
        "reaped": {"supervised-fault-r1x": True, "supervised-fault-r1x.watch": True},
        "supervisor_grace_expired": [],
        "reaper_sha256": ["reaper-sha"],
    }
    assert "teardown was not reported" in _reason(manifest)


def test_an_owned_server_left_alive_voids_the_run_and_keeps_its_first_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: let a passing child's result stand over a failed cleanup -> RED."""
    baseline_path = tmp_path / "baseline.json"
    _patch_preflight(monkeypatch, baseline_path=baseline_path, real_evidence=True)
    monkeypatch.setattr(
        loaded_arm, "reap_marker", _reaper(lambda marker: False), raising=False
    )

    def passing(env: Mapping[str, str], scratch: Path, run: int) -> str:
        return _reports(_start_server(env, scratch, f"real-voice-r{run}x"))

    manifest = _sweep(tmp_path, monkeypatch, passing)
    reason = _reason(manifest)
    assert "owned cleanup failed: real-voice-r1x not confirmed gone" in reason

    unreported = _sweep(tmp_path, monkeypatch, _without_teardown, output_dir="again")
    assert "teardown was not reported" in _reason(unreported)
    assert "owned cleanup failed" in _reason(unreported)


@pytest.mark.parametrize(
    ("reaped", "mode", "named"),
    [
        (
            {"expired": True},
            Mode.MUTATE,
            "owned cleanup failed: real-voice-r1x's supervisor outlived its grace",
        ),
        (
            {"reaper": None},
            Mode.MUTATE,
            "owned cleanup failed: a reaper did not report its bytes",
        ),
        (
            {"reaper": "app-reaper"},
            Mode.SWEEP,
            "owned cleanup ran a reaper other than the checkout's",
        ),
    ],
    ids=["grace-expired", "unreported-reaper", "other-reaper"],
)
def test_a_parent_reap_that_was_not_clean_voids_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reaped: dict[str, object],
    mode: Mode,
    named: str,
) -> None:
    """Gone is not enough: the parent's reap is held to the fixture's teardown.

    Mutation: drop the expiry from the cleanup's success -> RED. Mutation: let an
    official run's cleanup use any reaper -> RED.
    """
    baseline_path = tmp_path / "baseline.json"
    _patch_preflight(monkeypatch, baseline_path=baseline_path, real_evidence=True)
    monkeypatch.setattr(
        loaded_arm,
        "reap_marker",
        _reaper(**reaped),  # pyright: ignore[reportArgumentType]
        raising=False,
    )

    def passing(env: Mapping[str, str], scratch: Path, run: int) -> str:
        return _reports(_start_server(env, scratch, f"real-voice-r{run}x"))

    manifest = _sweep(tmp_path, monkeypatch, passing, mode=mode)

    assert named in _reason(manifest)


def _record_gone(env: Mapping[str, str], record: Path) -> None:
    record.unlink()


def _record_undecodable(env: Mapping[str, str], record: Path) -> None:
    record.write_bytes(b"\xff\xfe")


def _malformed_line(env: Mapping[str, str], record: Path) -> None:
    _record_launch(env, record.parent.parent / ".e2e-tmp" / "journey-own1", supervised=False)
    with record.open("a", encoding="utf-8") as sink:
        sink.write('{"run_id": "torn\n')


@pytest.mark.parametrize(
    ("launch", "inventory"),
    [
        (_record_gone, "unknown: launch record"),
        (_record_undecodable, "unknown: launch record"),
        (_malformed_line, "unknown: launch record line 2 is malformed"),
    ],
    ids=["missing", "undecodable", "malformed-line"],
)
def test_an_inventory_the_run_cannot_read_is_a_failed_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    launch: Callable[[Mapping[str, str], Path], object],
    inventory: str,
) -> None:
    """Mutation: treat an unreadable record as empty -> "success" with nothing reaped -> RED."""
    cleanup, asked = _interrupted_with(tmp_path, monkeypatch, launch)

    assert cleanup["success"] is False
    assert str(cleanup["inventory"]).startswith(inventory)
    assert asked == (["journey-own1"] if launch is _malformed_line else [])


def test_a_launch_record_read_once_is_the_whole_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record that vanishes after the cleanup read it still names what to reap.

    Mutation: read the record a second time to parse it -> it is gone by then,
    the inventory is empty and the cleanup a success with nothing reaped -> RED.
    """
    read_text = Path.read_text

    def read_then_vanish(path: Path, *args: object, **kwargs: object) -> str:
        text = read_text(path, *args, **kwargs)  # pyright: ignore[reportArgumentType]
        if path.name.endswith(".launches.jsonl"):
            path.unlink()
        return text

    def launch(env: Mapping[str, str], record: Path) -> None:
        _record_launch(
            env, tmp_path / ".e2e-tmp" / "exact-audio-own1", supervised=False
        )
        monkeypatch.setattr(Path, "read_text", read_then_vanish)

    cleanup, asked = _interrupted_with(tmp_path, monkeypatch, launch)

    assert asked == ["exact-audio-own1"]
    assert cleanup["success"] is True


def test_manifest_replacement_never_leaves_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    atomic_write_manifest(path, {"status": "VOID"})
    atomic_write_manifest(path, {"status": "PASS"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"status": "PASS"}
    assert list(tmp_path.glob("*.tmp")) == []


def test_artifact_retention_prunes_only_regenerable_model_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / ".e2e-tmp"
    artifact = scratch / "real-voice-proof"
    model = artifact / "models" / "embeddings" / "weights.bin"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"weights")
    evidence = artifact / "server.log"
    evidence.write_text("evidence\n", encoding="utf-8")
    monkeypatch.setattr(loaded_arm, "E2E_TMP", scratch)

    pruned = prune_artifact_payloads([artifact])

    assert pruned == [
        {"apparent_bytes": len(b"weights"), "path": str(artifact / "models")}
    ]
    assert not (artifact / "models").exists()
    assert evidence.read_text(encoding="utf-8") == "evidence\n"


def test_artifact_retention_refuses_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / ".e2e-tmp"
    artifact = scratch / "real-voice-proof"
    outside = tmp_path / "outside"
    outside.mkdir()
    artifact.mkdir(parents=True)
    (artifact / "models").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(loaded_arm, "E2E_TMP", scratch)

    with pytest.raises(RetentionError, match="symlink"):
        prune_artifact_payloads([artifact])

    assert outside.is_dir()


def test_artifact_retention_surfaces_cleanup_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / ".e2e-tmp"
    artifact = scratch / "real-voice-proof"
    models = artifact / "models"
    models.mkdir(parents=True)
    monkeypatch.setattr(loaded_arm, "E2E_TMP", scratch)

    def fail_cleanup(path: Path) -> None:
        raise OSError(f"cannot remove {path}")

    monkeypatch.setattr(loaded_arm.shutil, "rmtree", fail_cleanup)

    with pytest.raises(RetentionError, match="cannot prune model cache"):
        prune_artifact_payloads([artifact])

    assert models.is_dir()


def _role(
    pids: list[int], cpus: str, *, ticks: tuple[int, int] = (10, 14)
) -> dict[str, object]:
    return {
        "pids_start": pids,
        "pids_end": pids,
        "observed_cpus": [cpus],
        "process_cpu_ticks_start": ticks[0],
        "process_cpu_ticks_end": ticks[1],
        "process_cpu_ticks_delta": ticks[1] - ticks[0],
        "process_runqueue_wait_ns_start": 5,
        "process_runqueue_wait_ns_end": 9,
        "process_runqueue_wait_ns_delta": 4,
    }


def _with_roles(arm_kind: ArmKind, **overrides: dict[str, object]) -> dict[str, object]:
    evidence = _resource_evidence("real-voice-one", arm_kind)
    cpus = ARM.server_cpus if arm_kind is ArmKind.LOADED else "0-15"
    roles: dict[str, object] = {
        "server": _role([123], cpus),
        "inference": _role([124], cpus),
        "worker-1": _role([125], cpus),
        "worker-1.child": _role([126], cpus),
    }
    evidence["roles"] = roles | overrides
    return evidence


def _validate(evidence: dict[str, object], arm_kind: ArmKind) -> None:
    loaded_arm.validate_resource_evidence(
        evidence,
        artifact_dir=Path("real-voice-one"),
        arm=ARM,
        arm_kind=arm_kind,
        compatibility=_compatibility(),
    )


def test_role_evidence_is_optional_and_reconciled_when_present() -> None:
    """M2: per-role aggregates are additive; the single-server contract is untouched."""
    _validate(_resource_evidence("real-voice-one", ArmKind.LOADED), ArmKind.LOADED)
    _validate(_with_roles(ArmKind.LOADED), ArmKind.LOADED)
    _validate(_with_roles(ArmKind.QUIET), ArmKind.QUIET)

    tampered = _role([124], ARM.server_cpus)
    tampered["process_cpu_ticks_delta"] = 99
    with pytest.raises(loaded_arm.EvidenceError, match="inference process_cpu_ticks"):
        _validate(_with_roles(ArmKind.LOADED, inference=tampered), ArmKind.LOADED)


def test_every_loaded_role_must_run_on_the_arm_cpus() -> None:
    """The pin is inherited; a worker off it means the arm the run claims never ran.

    Mutation: skip the per-role CPU-set check -> RED.
    """
    unpinned = _role([125], "0-15")

    with pytest.raises(loaded_arm.EvidenceError, match="worker-1 ran outside"):
        _validate(_with_roles(ArmKind.LOADED, **{"worker-1": unpinned}), ArmKind.LOADED)


def test_the_server_role_must_be_the_server_pid_alone() -> None:
    with pytest.raises(loaded_arm.EvidenceError, match="server pid alone"):
        _validate(
            _with_roles(ArmKind.LOADED, server=_role([123, 999], ARM.server_cpus)),
            ArmKind.LOADED,
        )
    evidence = _with_roles(ArmKind.LOADED)
    roles = cast(dict[str, object], evidence["roles"])
    del roles["server"]
    with pytest.raises(loaded_arm.EvidenceError, match="include the server role"):
        _validate(evidence, ArmKind.LOADED)


def test_a_full_host_volume_refuses_the_experiment_before_any_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED at HEAD: the arm started servers on a volume with no room for them."""
    _patch_preflight(monkeypatch, baseline_path=None)
    monkeypatch.setattr(shutil, "disk_usage", _Disk(3))

    def forbidden_collection(python: str, target: str) -> tuple[int, list[str]]:
        pytest.fail("a refused experiment collects nothing")

    def forbidden_runner(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        pytest.fail("a refused experiment starts no server")

    monkeypatch.setattr(loaded_arm, "_collect_target", forbidden_collection)
    status, manifest_path = run_experiment(
        mode=Mode.CALIBRATE,
        arm=ARM,
        target=ARM.calibration_target,
        assertion_id=None,
        baseline_path=None,
        output_dir=tmp_path / "run",
        python="python",
        command_runner=forbidden_runner,
    )

    assert status == 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "VOID_SETUP"
    assert "below the 20.0 GiB floor" in manifest["error"]


def test_a_host_volume_that_fills_mid_experiment_stops_it_as_void(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED at HEAD: every iteration ran whatever the disk held."""
    _patch_preflight(monkeypatch, baseline_path=None)
    disk = _Disk(100)
    monkeypatch.setattr(shutil, "disk_usage", disk)
    monkeypatch.setattr(
        loaded_arm, "_reap_owned_servers", lambda launches: {"success": True}  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    )

    def runner(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        output = _output(passed=True, marker=False)
        log_path.write_text(output, encoding="utf-8")
        disk.free_gib = 12  # this iteration's evidence filled the volume
        return CommandResult(0, output)

    status, manifest_path = run_experiment(
        mode=Mode.CALIBRATE,
        arm=ARM,
        target=ARM.calibration_target,
        assertion_id=None,
        baseline_path=None,
        output_dir=tmp_path / "run",
        python="python",
        command_runner=runner,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["runs"]) == 1
    assert status == 2
    assert manifest["status"] == "VOID"
    assert "12.0 GiB" in manifest["error"]
    assert manifest["cleanup"] == {"success": True}


@pytest.mark.parametrize(
    ("void_class", "status"), [("rerun", 98), ("setup", 95)], ids=["rerun", "setup"]
)
def test_a_declared_void_stops_the_experiment_and_names_its_hole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, void_class: str, status: int
) -> None:
    """VOID_DECLARED is read before HOLE/RED; the caller re-runs a rerun void and
    repairs a setup one, and it needs the hole to apply ruling (2)'s cap."""
    baseline_path = tmp_path / "baseline.json"
    _patch_preflight(monkeypatch, baseline_path=baseline_path)
    calls = 0

    def runner(
        argv: Sequence[str], env: Mapping[str, str], log_path: Path
    ) -> CommandResult:
        nonlocal calls
        calls += 1
        output = _void(void_class)
        log_path.write_text(output, encoding="utf-8")
        return CommandResult(98, output)

    exit_status, manifest_path = run_experiment(
        mode=Mode.CERTIFY,
        arm=ARM,
        target=TARGET,
        assertion_id=ASSERTION,
        baseline_path=baseline_path,
        output_dir=tmp_path / "run",
        python="python",
        command_runner=runner,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert exit_status == status
    assert calls == 1
    assert manifest["status"] == "VOID_DECLARED"
    (run,) = manifest["runs"]
    assert run["outcome"] == "VOID_DECLARED"
    assert [signal["class"] for signal in run["void_signals"]] == [void_class]
    assert run["void_signals"][0]["node"] == TARGET
    assert run["void_signals"][0]["reason"] == "the seam let go"


def _init_git_repo(root: Path, content: str) -> str:
    """Create a minimal committed git repository and return its HEAD sha."""
    import subprocess as _sp

    root.mkdir(parents=True, exist_ok=True)
    src = root / "src" / "therapy"
    src.mkdir(parents=True, exist_ok=True)
    (src / "__init__.py").write_text(content, encoding="utf-8")
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
    _sp.run(["git", "-C", str(root), "init", "-q"], check=True)
    _sp.run(["git", "-C", str(root), "add", "-A"], check=True)
    _sp.run(["git", "-C", str(root), *identity, "commit", "-q", "-m", "init"], check=True)
    return _sp.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _commit_file(root: Path, rel_path: str, content: str, message: str = "update") -> str:
    """Write a file in a git repo, commit it, and return the new HEAD sha."""
    import subprocess as _sp

    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
    _sp.run(["git", "-C", str(root), "add", "-A"], check=True)
    _sp.run(["git", "-C", str(root), *identity, "commit", "-q", "-m", message], check=True)
    return _sp.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_source_state_detects_repo_edit_when_e2e_source_tree_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED on d06b17c: an edit in REPO must change _source_state() even when THERAPY_E2E_SOURCE_TREE is set."""
    main_repo = tmp_path / "main"
    worktree = tmp_path / "worktree"
    main_head = _init_git_repo(main_repo, 'VERSION = "main"\n')
    wt_head = _init_git_repo(worktree, 'VERSION = "worktree"\n')
    assert main_head != wt_head

    monkeypatch.setattr(loaded_arm, "REPO", main_repo)
    monkeypatch.setenv("THERAPY_E2E_SOURCE_TREE", str(worktree))

    before = loaded_arm._source_state()  # pyright: ignore[reportPrivateUsage]
    assert before["head"] == main_head
    assert before["dirty"] is False
    assert cast(dict[str, object], before["source_tree"])["head"] == wt_head

    # Edit a test/harness file in REPO while THERAPY_E2E_SOURCE_TREE is unchanged.
    (main_repo / "src" / "therapy" / "__init__.py").write_text(
        'VERSION = "main-edited"\n', encoding="utf-8"
    )
    after = loaded_arm._source_state()  # pyright: ignore[reportPrivateUsage]
    assert after != before
    assert after["dirty"] is True
    assert after["working_tree_sha256"] != before["working_tree_sha256"]
    assert after["source_tree"] == before["source_tree"]


def test_source_state_detects_new_commit_in_e2e_source_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED on d0a9323: a new commit or edit in THERAPY_E2E_SOURCE_TREE must change _source_state()."""
    main_repo = tmp_path / "main"
    worktree = tmp_path / "worktree"
    main_head = _init_git_repo(main_repo, 'VERSION = "main"\n')
    wt_head_1 = _init_git_repo(worktree, 'VERSION = "wt-1"\n')

    monkeypatch.setattr(loaded_arm, "REPO", main_repo)
    monkeypatch.setenv("THERAPY_E2E_SOURCE_TREE", str(worktree))

    before = loaded_arm._source_state()  # pyright: ignore[reportPrivateUsage]
    assert before["head"] == main_head
    before_st = cast(dict[str, object], before["source_tree"])
    assert before_st["head"] == wt_head_1
    assert before_st["dirty"] is False

    # A new commit in THERAPY_E2E_SOURCE_TREE changes the state with distinct keys.
    wt_head_2 = _commit_file(
        worktree, "src/therapy/__init__.py", 'VERSION = "wt-2"\n', "second"
    )
    assert wt_head_2 != wt_head_1
    after_commit = loaded_arm._source_state()  # pyright: ignore[reportPrivateUsage]
    assert after_commit != before
    assert after_commit["head"] == main_head
    assert after_commit["working_tree_sha256"] == before["working_tree_sha256"]
    after_st = cast(dict[str, object], after_commit["source_tree"])
    assert after_st["head"] == wt_head_2
    assert after_st["dirty"] is False
    assert after_st["working_tree_sha256"] != before_st["working_tree_sha256"]

    # An uncommitted edit in THERAPY_E2E_SOURCE_TREE is also recorded.
    (worktree / "src" / "therapy" / "__init__.py").write_text(
        'VERSION = "wt-dirty"\n', encoding="utf-8"
    )
    after_dirty = loaded_arm._source_state()  # pyright: ignore[reportPrivateUsage]
    dirty_st = cast(dict[str, object], after_dirty["source_tree"])
    assert dirty_st["dirty"] is True
    assert dirty_st["status_sha256"] != after_st["status_sha256"]
    assert dirty_st["working_tree_sha256"] != after_st["working_tree_sha256"]


def test_baseline_accepts_logs_inside_selected_e2e_source_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED at HEAD: _repo_contained_path rejects baseline logs stored in the worktree."""
    main_repo = tmp_path / "main"
    worktree = tmp_path / "worktree"
    main_repo.mkdir()
    worktree.mkdir()
    monkeypatch.setattr(loaded_arm, "REPO", main_repo)
    monkeypatch.setenv("THERAPY_E2E_SOURCE_TREE", str(worktree))

    baseline = _baseline(main_repo)
    runs = cast(list[dict[str, object]], baseline["runs"])
    wt_log = worktree / ".e2e-tmp" / "loaded-arm" / "calibration-1.log"
    wt_log.parent.mkdir(parents=True)
    raw_log = b"1 passed in 0.01s\n"
    wt_log.write_bytes(raw_log)
    runs[0]["log_path"] = str(wt_log)
    runs[0]["log_sha256"] = hashlib.sha256(raw_log).hexdigest()
    runs[0]["log_size_bytes"] = len(raw_log)

    validate_baseline(
        baseline, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY
    )

    # Path traversal outside both REPO and THERAPY_E2E_SOURCE_TREE is still rejected.
    outside_log = tmp_path / "outside.log"
    outside_log.write_bytes(raw_log)
    runs[0]["log_path"] = str(outside_log)
    with pytest.raises(PreflightError, match="escapes the repository"):
        validate_baseline(
            baseline, arm=ARM, compatibility=_compatibility(), mode=Mode.CERTIFY
        )

