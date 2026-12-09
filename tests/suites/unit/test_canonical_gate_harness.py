from __future__ import annotations

import inspect
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from tests.scripts import (
    e2e_disk_guard,
    preflight_quiet_host,
    run_canonical_gate,
    run_e2e_shards,
)


def test_preflight_main_runs_each_probe_once(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []

    def result(name: str) -> preflight_quiet_host.PreflightResult:
        calls.append(name)
        return preflight_quiet_host.PreflightResult(True, f"{name} ok")

    stubs = {
        "_probe_ollama": "ollama",
        "_competing_gui": "gui",
        "_competing_nongui": "non-gui",
        "_stray_gate": "gate",
        "_container_uptime": "containers",
        "_profile_holder": "profile",
    }
    # A probe this test forgets to stub does not fail loudly -- it runs for real
    # and reads the host, so the unit lane's verdict quietly starts depending on
    # whatever else happens to be awake on the machine. `_competing_nongui` was
    # added to `_run_checks` without being added here, and this test went red on
    # a laptop that had `adb` running: a green suite reporting someone else's
    # background process as a defect in the gate harness. Pin the two lists
    # together so the next probe fails here by name instead.
    probed = set(
        re.findall(
            r",\s*(_\w+)\(\)",
            # Reaching into the private wiring is the point: this guard exists to
            # notice a probe added there and not here, which no public surface
            # reports.
            inspect.getsource(preflight_quiet_host._run_checks),  # pyright: ignore[reportPrivateUsage]
        )
    )
    assert probed == set(stubs), (
        f"probes this test does not stub (they would read the real host): "
        f"{sorted(probed - set(stubs))}; stubs for probes that no longer exist: "
        f"{sorted(set(stubs) - probed)}"
    )
    for probe, name in stubs.items():
        monkeypatch.setattr(preflight_quiet_host, probe, lambda name=name: result(name))

    assert preflight_quiet_host.main() == 0
    assert calls == ["ollama", "gui", "non-gui", "gate", "containers", "profile"]
    assert capsys.readouterr().out.count(" ok") == len(stubs)


def test_preflight_rejects_an_unrelated_canonical_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processes: subprocess.CompletedProcess[str] = subprocess.CompletedProcess(
        args=["pgrep"],
        returncode=0,
        stdout=("11 make gate\n44 python tests/scripts/run_canonical_gate.py\n"),
        stderr="",
    )

    def fake_process_list(_args: list[str]) -> subprocess.CompletedProcess[str]:
        return processes

    monkeypatch.setattr(preflight_quiet_host, "_run", fake_process_list)
    monkeypatch.setattr(preflight_quiet_host, "_ancestor_process_ids", lambda: {11})
    passing = preflight_quiet_host.PreflightResult(True, "ok")
    monkeypatch.setattr(preflight_quiet_host, "_probe_ollama", lambda: passing)
    monkeypatch.setattr(preflight_quiet_host, "_competing_gui", lambda: passing)
    # Stubbed so this test keeps reading only the stray-gate verdict it was
    # written for; the canned process list above is not a container listing.
    monkeypatch.setattr(preflight_quiet_host, "_container_uptime", lambda: passing)
    monkeypatch.setattr(preflight_quiet_host, "_profile_holder", lambda: passing)

    result = preflight_quiet_host.check()

    assert not result.ok
    assert "44 python tests/scripts/run_canonical_gate.py" in result.detail
    assert "11 make gate" not in result.detail


def _stub_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exit_codes: Sequence[int],
) -> list[list[str]]:
    """Drive the runner with scripted exit codes; return the commands it ran."""
    calls: list[list[str]] = []
    codes = iter(exit_codes)

    def fake_run(cmd: list[str], _log_path: Path) -> int:
        calls.append(cmd)
        return next(codes)

    monkeypatch.setattr(run_canonical_gate, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run_canonical_gate.preflight, "main", lambda: 0)
    monkeypatch.setattr(run_canonical_gate, "run_gate_command", fake_run)
    # Real quiescence polls the host's load average, which a unit test must not
    # wait on and cannot control.
    monkeypatch.setattr(run_canonical_gate, "await_quiescence", lambda: "stub")
    return calls


def test_gate_runs_the_cheap_deterministic_stage_first(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`test` before `e2e`, three runs each, when nothing fails."""
    calls = _stub_gate(monkeypatch, tmp_path, (0, 0, 0, 0, 0, 0))

    assert run_canonical_gate.main([]) == 0
    assert calls == [["make", "test"]] * 3 + [["make", "e2e"]] * 3
    assert "=== VERDICT: PASS ===" in capsys.readouterr().out


def test_a_source_delivery_void_log_produces_a_void_verdict_and_status_97(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run_canonical_gate, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run_canonical_gate, "STAGES", ("e2e",))
    monkeypatch.setattr(run_canonical_gate, "RUNS", (1,))
    monkeypatch.setattr(run_canonical_gate.preflight, "main", lambda: 0)
    monkeypatch.setattr(run_canonical_gate, "await_quiescence", lambda: "stub")

    def void_run(_cmd: list[str], log_path: Path) -> int:
        log_path.write_text(
            "E2E shard 1/1: VOID, not failed — the stimulus did not reach the app "
            "(source-delivery witness): tests/a.py::test_audio\n",
            encoding="utf-8",
        )
        return 2

    monkeypatch.setattr(run_canonical_gate, "run_gate_command", void_run)

    assert run_canonical_gate.main([]) == 97
    output = capsys.readouterr().out
    assert "e2e run 1 exit=2 VOID (stimulus not delivered)" in output
    assert "=== VERDICT: VOID — e2e run 1 void; re-run the gate whole ===" in output


def test_a_source_delivery_void_plus_a_red_still_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run_canonical_gate, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run_canonical_gate, "STAGES", ("test", "e2e"))
    monkeypatch.setattr(run_canonical_gate, "RUNS", (1,))
    monkeypatch.setattr(run_canonical_gate.preflight, "main", lambda: 0)
    monkeypatch.setattr(run_canonical_gate, "await_quiescence", lambda: "stub")

    def mixed_run(cmd: list[str], log_path: Path) -> int:
        if cmd == ["make", "e2e"]:
            log_path.write_text(
                "E2E shard 1/1: VOID, not failed — the stimulus did not reach the app "
                "(source-delivery witness): tests/a.py::test_audio\n",
                encoding="utf-8",
            )
            return 2
        log_path.write_text("ordinary deterministic failure\n", encoding="utf-8")
        return 7

    monkeypatch.setattr(run_canonical_gate, "run_gate_command", mixed_run)

    assert run_canonical_gate.main([]) == 7
    output = capsys.readouterr().out
    assert "=== VERDICT: FAIL" in output
    assert "=== VERDICT: VOID" not in output


def test_a_void_line_beside_a_failed_shard_is_not_a_void_run(tmp_path: Path) -> None:
    log_path = tmp_path / "mixed-e2e.log"
    log_path.write_text(
        "E2E shard 1/2: VOID, not failed — the stimulus did not reach the app "
        "(source-delivery witness): tests/a.py::test_audio\n"
        "E2E shard 2/2: FAILED (exit 1) — continuing\n",
        encoding="utf-8",
    )

    assert run_canonical_gate._e2e_log_is_void(log_path) is False  # pyright: ignore[reportPrivateUsage]


_DISK_STOP = (
    "E2E runner: VOID_SETUP, nothing started: the host volume holding /repo has "
    "12.0 GiB free, below the 20.0 GiB floor"
)
_MEMORY_STOP = (
    "E2E shard 4/18: VOID, not judged — it ran past the H8 memory budget (pss+swap "
    "over 4.60GB or its peak at the cap), so swap was under every timing in it."
)
_DAEMON_STOP = (
    "E2E shard 7/18: VOID, not failed — the Docker daemon stopped answering, so "
    "every server in this shard died with it."
)


def _make_e2e_log(status: int, *runner_lines: str, target: str = "test-e2e") -> str:
    """What `make e2e` leaves when its runner exits `status`; make itself exits 2.

    The default target form is GNU make 3.81's, the one this host's gate logs carry.
    """
    return "\n".join([*runner_lines, f"make: *** [{target}] Error {status}", ""])


def _stub_lane(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    logs: dict[str, tuple[str, int]],
) -> None:
    """One run per stage in `logs`; `make <stage>` leaves that log and exit code."""

    def fake_run(cmd: list[str], log_path: Path) -> int:
        text, exit_code = logs[cmd[-1]]
        log_path.write_text(text, encoding="utf-8")
        return exit_code

    monkeypatch.setattr(run_canonical_gate, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run_canonical_gate, "STAGES", tuple(logs))
    monkeypatch.setattr(run_canonical_gate, "RUNS", (1,))
    monkeypatch.setattr(run_canonical_gate.preflight, "main", lambda: 0)
    monkeypatch.setattr(run_canonical_gate, "await_quiescence", lambda: "stub")
    monkeypatch.setattr(run_canonical_gate, "_guest_load", lambda: "")
    monkeypatch.setattr(run_canonical_gate, "observability_up", lambda: ())
    monkeypatch.setattr(run_canonical_gate, "run_gate_command", fake_run)


@pytest.mark.parametrize(
    ("status", "runner_line", "target"),
    [
        (e2e_disk_guard.VOID_DISK_STATUS, _DISK_STOP, "test-e2e"),
        (run_e2e_shards.VOID_MEMORY_STATUS, _MEMORY_STOP, "test-e2e"),
        (run_e2e_shards.VOID_INFRASTRUCTURE_STATUS, _DAEMON_STOP, "test-e2e"),
        (e2e_disk_guard.VOID_DISK_STATUS, _DISK_STOP, "Makefile:187: test-e2e"),
    ],
    ids=["disk", "memory", "daemon", "disk-make4"],
)
def test_a_lane_the_runner_stopped_on_a_setup_fault_is_void_not_red(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    status: int,
    runner_line: str,
    target: str,
) -> None:
    """A disk-floor, memory-budget or dead-daemon stop asked the product nothing.

    RED at HEAD: `make e2e` exits 2 whatever the runner returned and the log has
    no stimulus line, so the run is red, the verdict FAIL, and the per-AC runner
    latches a red that a full disk produced.
    Mutation: drop the memory entry from `_E2E_SETUP_VOIDS` -> [memory] RED;
    drop the daemon entry -> [daemon] RED; accept only the 3.81 `[target]` form
    -> [disk-make4] RED.
    """
    _stub_lane(
        monkeypatch,
        tmp_path,
        {"e2e": (_make_e2e_log(status, runner_line, target=target), 2)},
    )

    assert run_canonical_gate.main([]) == run_canonical_gate.VOID_SETUP_GATE_STATUS
    output = capsys.readouterr().out
    assert "=== VERDICT: VOID_SETUP — e2e run 1: " in output
    assert runner_line in output, "a VOID must print the evidence it rests on"
    assert "VERDICT: FAIL" not in output
    assert "e2e run 1 RED" not in output
    recorded = (tmp_path / "quiet-gates.out").read_text(encoding="utf-8")
    assert "e2e run 1 exit=2 VOID (" in recorded
    assert f"runner exit {status}: {runner_line}" in recorded


_GATE_VOID_LINE = (
    'GATE_VOID {"class":"rerun","kind":"precondition","node":"tests/x.py::test_x",'
    '"reason":"the seam let go","record":"/r.json","v":1}'
)


def _make_test_log(container: str, host: str, *lines: str, status: int | None) -> str:
    """What `make test` leaves: its half markers, then make's own error line."""
    tail = [] if status is None else [f"make: *** [test] Error {status}"]
    return "\n".join(
        [*lines, f"=== make test: container={container} host={host} ===", *tail, ""]
    )


def test_a_test_stage_whose_halves_only_voided_is_void_and_the_e2e_stage_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ruling 2026-11-08 (3): a VOID stops its stage, never reads green, and the
    gate is re-run whole (97). RED at 1eeebcc: the test stage read any non-zero
    `make test` as a red."""
    calls: list[str] = []
    logs = {
        "test": (_make_test_log("PASS", "VOID", _GATE_VOID_LINE, status=98), 2),
        "e2e": ("", 0),
    }

    def fake_run(cmd: list[str], log_path: Path) -> int:
        calls.append(cmd[-1])
        text, exit_code = logs[cmd[-1]]
        log_path.write_text(text, encoding="utf-8")
        return exit_code

    _stub_lane(monkeypatch, tmp_path, logs)
    monkeypatch.setattr(run_canonical_gate, "RUNS", (1, 2))
    monkeypatch.setattr(run_canonical_gate, "run_gate_command", fake_run)

    assert run_canonical_gate.main([]) == run_canonical_gate.VOID_GATE_STATUS
    output = capsys.readouterr().out
    assert calls == ["test", "e2e", "e2e"]
    assert (
        "test run 1 exit=2 VOID (make test: container=PASS host=VOID; "
        "declared precondition)"
    ) in output
    assert "test run 2 skipped — stage already void at run 1" in output
    assert "=== VERDICT: VOID — test run 1 void; re-run the gate whole ===" in output
    assert "  VOID rate per kind: precondition 1/3 runs" in output
    # The hole a caller's re-run cap compares (ruling 2): node, kind, reason.
    assert "  VOID hole: precondition tests/x.py::test_x: the seam let go" in output
    assert "VERDICT: PASS" not in output


@pytest.mark.parametrize(
    ("container", "host", "status"),
    [
        ("FAIL", "VOID", 1),
        ("PASS", "VOID", 1),
        ("PASS", "VOID", None),
        ("PASS", "PASS", 98),
    ],
    ids=["a-failed-half", "make-said-red", "no-make-status", "no-void-half"],
)
def test_a_test_stage_void_needs_both_its_markers_and_make_status_98(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    container: str,
    host: str,
    status: int | None,
) -> None:
    """Any FAIL half, or a VOID marker make did not exit 98 for, is a red."""
    log = _make_test_log(container, host, _GATE_VOID_LINE, status=status)
    _stub_lane(monkeypatch, tmp_path, {"test": (log, 2)})

    assert run_canonical_gate.main([]) == 2
    output = capsys.readouterr().out
    assert "=== VERDICT: FAIL — test 1/1 red ===" in output
    assert "VOID (" not in output


def test_an_e2e_lane_that_declared_a_precondition_void_is_void(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The runner's "declared <kinds>" line and its 98 make a VOID, whatever the
    kind; RED at 1eeebcc, where only the stimulus line did."""
    line = (
        "E2E shard 3/9: VOID, not failed — declared precondition: "
        "tests/suites/e2e/test_x.py::test_x"
    )
    _stub_lane(monkeypatch, tmp_path, {"e2e": (_make_e2e_log(98, line), 2)})

    assert run_canonical_gate.main([]) == run_canonical_gate.VOID_GATE_STATUS
    output = capsys.readouterr().out
    assert "e2e run 1 exit=2 VOID (declared precondition)" in output
    assert "  VOID rate per kind: precondition 1/1 runs" in output
    assert "  VOID hole: precondition tests/suites/e2e/test_x.py::test_x" in output


def test_a_declared_void_line_without_the_runners_98_stays_red(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    line = (
        "E2E shard 3/9: VOID, not failed — declared precondition: "
        "tests/suites/e2e/test_x.py::test_x"
    )
    _stub_lane(monkeypatch, tmp_path, {"e2e": (_make_e2e_log(1, line), 2)})

    assert run_canonical_gate.main([]) == 2
    assert "=== VERDICT: FAIL" in capsys.readouterr().out


def test_the_gate_void_setup_exit_is_no_shard_runner_status() -> None:
    """A gate exit equal to a runner status would read as the runner's own verdict.

    Mutation: `VOID_SETUP_GATE_STATUS = 97` (the dead-daemon status) -> RED.
    """
    taken = {
        0,
        run_canonical_gate.VOID_GATE_STATUS,
        e2e_disk_guard.VOID_DISK_STATUS,
        run_e2e_shards.VOID_MEMORY_STATUS,
        run_e2e_shards.VOID_INFRASTRUCTURE_STATUS,
        run_e2e_shards.VOID_STIMULUS_STATUS,
    }

    assert run_canonical_gate.VOID_SETUP_GATE_STATUS not in taken


def test_a_red_the_runner_found_before_the_disk_filled_stays_red(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Only the two setup statuses void a run, whatever VOID lines the log holds.

    `run_e2e_shards.run` returns a red found earlier even when the disk then
    stops the lane, leaving its VOID line beside the red.
    Mutation: void any failed run whose log carries a runner VOID line -> RED.
    """
    log = _make_e2e_log(
        1,
        "E2E shard 1/3: FAILED (exit 1) — continuing",
        "E2E shard 1/3: VOID — stopping before shard 2: the host volume holding "
        "/repo has 12.0 GiB free, below the 20.0 GiB floor",
    )
    _stub_lane(monkeypatch, tmp_path, {"e2e": (log, 2)})

    assert run_canonical_gate.main([]) == 2
    output = capsys.readouterr().out
    assert "=== VERDICT: FAIL — e2e 1/1 red ===" in output
    assert "VERDICT: VOID" not in output


def test_a_setup_status_without_the_runners_void_line_stays_red(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A status alone is not evidence: the recipe's other lines can exit with it.

    Mutation: classify on the status alone -> RED.
    """
    log = _make_e2e_log(e2e_disk_guard.VOID_DISK_STATUS)
    _stub_lane(monkeypatch, tmp_path, {"e2e": (log, 2)})

    assert run_canonical_gate.main([]) == 2
    assert "=== VERDICT: FAIL — e2e 1/1 red ===" in capsys.readouterr().out


def test_a_setup_void_beside_a_red_still_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A valid red latches whatever else the gate saw.

    Mutation: report VOID_SETUP before looking for reds -> RED.
    """
    _stub_lane(
        monkeypatch,
        tmp_path,
        {
            "test": ("ordinary deterministic failure\n", 7),
            "e2e": (_make_e2e_log(e2e_disk_guard.VOID_DISK_STATUS, _DISK_STOP), 2),
        },
    )

    assert run_canonical_gate.main([]) == 7
    output = capsys.readouterr().out
    assert "=== VERDICT: FAIL — test 1/1 red ===" in output
    assert "VERDICT: VOID" not in output


def test_a_red_stage_does_not_suppress_the_stages_after_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The whole point of the rewrite: a red stops its own stage only.

    The runner used to return on the first non-zero exit, which meant the e2e
    stage was unreachable whenever the stage before it failed — the mechanism
    that hid eleven deterministic failures for a whole campaign. A red is still
    never re-rolled: the failing stage's remaining runs are recorded as skipped,
    with the reason, rather than re-run in the hope of a different answer.
    """
    calls = _stub_gate(monkeypatch, tmp_path, (7, 0, 0, 0))

    assert run_canonical_gate.main([]) == 7
    assert calls == [["make", "test"]] + [["make", "e2e"]] * 3

    recorded = (tmp_path / "quiet-gates.out").read_text(encoding="utf-8")
    assert "test run 1 exit=7" in recorded
    assert "test run 2 skipped  (stage already red at run 1" in recorded
    assert "test run 3 skipped  (stage already red at run 1" in recorded
    # The stage after the red ran in full and reported for itself.
    assert "e2e run 3 exit=0" in recorded


def test_measure_flake_sizes_a_red_stage_without_re_rolling_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A later green never rescues a stage that has already gone red.

    `--measure-flake` finishes a failed stage so the record says whether it
    fails one time in three or three times in three, which is the distinction a
    3x gate exists to measure. It is not a re-roll, and this pins that: run 3
    passes here and the gate still returns the first red's exit code.
    """
    calls = _stub_gate(monkeypatch, tmp_path, (7, 7, 0, 0, 0, 0))

    assert run_canonical_gate.main(["--measure-flake"]) == 7
    assert calls == [["make", "test"]] * 3 + [["make", "e2e"]] * 3

    recorded = (tmp_path / "quiet-gates.out").read_text(encoding="utf-8")
    assert "skipped" not in recorded
    assert "test run 3 exit=0" in recorded


def test_gate_waits_for_the_host_to_settle_before_every_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Before EVERY run — each stage's own storm bleeds into the next run's
    timing bounds and episodic network legs, so one between-stage settle does
    not guard the runs that matter. Stricter than the old once-before-e2e pin."""
    settles: list[int] = []
    _stub_gate(monkeypatch, tmp_path, (0,) * 6)
    monkeypatch.setattr(
        run_canonical_gate,
        "await_quiescence",
        lambda: (settles.append(1), "settled (stub)")[1],
    )

    assert run_canonical_gate.main([]) == 0
    assert len(settles) == len(run_canonical_gate.STAGES) * len(run_canonical_gate.RUNS)
    out = capsys.readouterr().out
    assert "-- quiescence before e2e run 1: settled (stub)" in out


def test_a_blocked_preflight_still_aborts_everything(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The one global abort that survives: an untrustworthy instrument.

    A blocked pre-flight does not mean a check failed, it means no measurement
    taken now is worth having — which is why it is the exception to "a red never
    stops the next stage".
    """
    calls = _stub_gate(monkeypatch, tmp_path, ())
    monkeypatch.setattr(run_canonical_gate.preflight, "main", lambda: 2)

    assert run_canonical_gate.main([]) == 2
    assert calls == []


def test_gate_streams_combined_output_to_its_evidence_file(tmp_path: Path) -> None:
    log_path = tmp_path / "gate.log"

    exit_code = run_canonical_gate.run_gate_command(
        [
            sys.executable,
            "-u",
            "-c",
            "import sys; print('out'); print('err', file=sys.stderr); raise SystemExit(3)",
        ],
        log_path,
    )

    assert exit_code == 3
    assert log_path.read_text(encoding="utf-8") == ("out\nerr\n\n=== EXIT 3 ===\n")


def _no_ancestors() -> set[int]:
    return set()


def _the_launcher_alone() -> set[int]:
    return {77}


def _only_this_probe(monkeypatch: pytest.MonkeyPatch, probe: str, stdout: str) -> None:
    """Let one pre-flight probe run for real and pass every other one.

    The probes are private, and reaching around `check()` to call one directly
    would be the only place in this file that does. Stubbing its siblings by
    name keeps the module's own surface the one under test.
    """
    completed: subprocess.CompletedProcess[str] = subprocess.CompletedProcess(
        args=["stub"], returncode=0, stdout=stdout, stderr=""
    )

    def canned(_args: list[str]) -> subprocess.CompletedProcess[str]:
        return completed

    monkeypatch.setattr(preflight_quiet_host, "_run", canned)
    if probe in {"_competing_gui", "_competing_nongui"}:
        _process_table(monkeypatch, stdout)
    passing = preflight_quiet_host.PreflightResult(True, "stubbed")
    siblings = (
        "_probe_ollama",
        "_competing_gui",
        "_stray_gate",
        "_container_uptime",
        "_profile_holder",
    )
    for name in siblings:
        if name != probe:
            monkeypatch.setattr(preflight_quiet_host, name, lambda: passing)


def test_preflight_passes_containers_that_have_carried_a_run_already(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _only_this_probe(
        monkeypatch,
        "_container_uptime",
        "therapy-therapy-1\tUp 12 hours (healthy)\n"
        "therapy-turn-1\tUp 12 hours (healthy)\n"
        "therapy-lgtm-1\tUp 5 days (healthy)\n",
    )

    result = preflight_quiet_host.check()

    assert result.ok, result.detail


@pytest.mark.parametrize(
    "command",
    [
        "44 /usr/bin/sleep 600 GATE=run_e2e_shards",
        "44 /usr/bin/sleep 600 ARGS=loaded_arm.py",
        "44 /repo/.venv/bin/python tools/report.py tests/scripts/run_canonical_gate.py",
        "44 /repo/.venv/bin/python tools/report.py tests/scripts/loaded_arm.py",
        "44 /usr/bin/grep 'make e2e' run.log",
        "44 /usr/bin/grep 'python -m pytest tests/suites/e2e' run.log",
        "44 /repo/.venv/bin/python -m pytest tests/suites/unit/test_e2e_shards.py",
        "44 /repo/.venv/bin/python -m pytest -m unit and not e2e and not dom",
        "44 /repo/.venv/bin/python -m pytest -m not (e2e or dom) tests/suites/unit",
        "44 /repo/.venv/bin/python -m pytest --deselect tests/suites/e2e/test_voice.py tests/suites/unit",
        "44 /repo/.venv/bin/python -m pytest --ignore tests/suites/e2e tests/suites/unit",
        "44 /repo/.venv/bin/python -m pytest --ignore-glob tests/suites/dom/* tests/suites/unit",
        "44 /usr/local/bin/uv run --locked pytest -q tests/suites/unit/test_e2e_shards.py",
        "44 /repo/.venv/bin/python3 /repo/.venv/bin/pytest -q tests/suites/unit/test_e2e_shards.py",
        "44 /repo/.venv/bin/pytest -q tests/suites/unit/test_e2e_shards.py",
        "44 /repo/.venv/bin/python -c print('tests/suites/dom')",
    ],
    ids=[
        "environment",
        "loaded-arm-env",
        "python-argument",
        "loaded-arm-argument",
        "other-executable",
        "grep-pytest-e2e",
        "unit-pytest-mentioning-e2e",
        "pytest-excluding-e2e-and-dom",
        "pytest-excluding-grouped-e2e-or-dom",
        "pytest-deselect-e2e-path",
        "pytest-ignore-e2e-path",
        "pytest-ignore-glob-dom-path",
        "uv-run-unit-pytest",
        "shebang-unit-pytest",
        "console-script-unit-pytest",
        "python-inline-code",
    ],
)
def test_preflight_ignores_gate_names_in_unrelated_processes(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    _only_this_probe(monkeypatch, "_stray_gate", command + "\n")
    monkeypatch.setattr(preflight_quiet_host, "_ancestor_process_ids", _no_ancestors)

    result = preflight_quiet_host.check()

    assert result.ok, result.detail


@pytest.mark.parametrize(
    "command",
    [
        "44 /repo/.venv/bin/python3.13 tests/scripts/run_e2e_shards.py --keep-going",
        "44 /usr/bin/make gate-flake",
        "44 /repo/.venv/bin/python tests/scripts/loaded_arm.py --node tests/suites/e2e/test_x.py::test_y",
        "44 /repo/.venv/bin/python -m pytest tests/suites/e2e/test_voice.py",
        "44 /repo/.venv/bin/python3.12 -m pytest tests/suites/dom -n 4",
        "44 /repo/.venv/bin/python -m pytest -m e2e",
        "44 /repo/.venv/bin/python -m pytest -m dom and not realtime_audio",
        "44 /repo/.venv/bin/python -m pytest --collect-only -q -m e2e tests/suites/e2e",
        "44 /usr/local/bin/uv run pytest tests/suites/e2e/test_voice.py",
        "44 /usr/local/bin/uv run --locked pytest -m dom tests/suites/dom/test_x.py",
        "44 /repo/.venv/bin/pytest -m dom tests/suites/dom/test_x.py",
        "44 /repo/.venv/bin/python3 /repo/.venv/bin/pytest -m dom tests/suites/dom/test_x.py",
        "44 /repo/.venv/bin/python -B -m pytest -m e2e tests/suites/e2e/test_voice.py",
        "44 /repo/.venv/bin/python -u -m pytest tests/suites/dom/test_x.py",
        "44 /repo/.venv/bin/python3 -X dev -m pytest tests/suites/dom",
        "44 /Library/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python tests/scripts/run_e2e_shards.py",
    ],
    ids=[
        "run-e2e-shards",
        "make-gate-flake",
        "loaded-arm",
        "pytest-e2e-path",
        "pytest-dom-path",
        "pytest-e2e-marker",
        "pytest-dom-marker",
        "pytest-collect-only-e2e",
        "uv-run-pytest-e2e",
        "uv-run-locked-pytest-dom",
        "console-script-pytest-dom",
        "shebang-pytest-dom",
        "python-B-m-pytest-e2e",
        "python-u-m-pytest-dom",
        "python-X-dev-m-pytest-dom",
        "macos-framework-python",
    ],
)
def test_preflight_blocks_a_gate_executable_and_entry_point(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    _only_this_probe(monkeypatch, "_stray_gate", command + "\n")
    monkeypatch.setattr(preflight_quiet_host, "_ancestor_process_ids", _no_ancestors)

    result = preflight_quiet_host.check()

    assert not result.ok
    assert command in result.detail


def test_preflight_blocks_a_required_container_that_restarted_moments_ago(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Gate m42: the relay was restarted minutes into a run and every WebRTC
    # failure that followed read as a test bug.
    _only_this_probe(
        monkeypatch,
        "_container_uptime",
        "therapy-therapy-1\tUp 12 hours (healthy)\n"
        "therapy-turn-1\tUp 2 minutes (healthy)\n",
    )

    result = preflight_quiet_host.check()

    assert not result.ok
    assert "therapy-turn-1" in result.detail
    assert "therapy-therapy-1" not in result.detail


def test_preflight_blocks_a_required_container_that_is_not_running_at_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _only_this_probe(
        monkeypatch, "_container_uptime", "therapy-therapy-1\tUp 12 hours (healthy)\n"
    )

    result = preflight_quiet_host.check()

    assert not result.ok
    assert "turn" in result.detail


def test_preflight_blocks_a_required_container_reporting_itself_unhealthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _only_this_probe(
        monkeypatch,
        "_container_uptime",
        "therapy-therapy-1\tUp 3 hours (unhealthy)\n"
        "therapy-turn-1\tUp 12 hours (healthy)\n",
    )

    result = preflight_quiet_host.check()

    assert not result.ok
    assert "therapy-therapy-1" in result.detail


def test_preflight_blocks_a_stale_browser_still_holding_the_e2e_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Gate m43: a SIGKILLed shard left a Chromium on the persistent profile and
    # the next launch spent its whole 180s ceiling waiting for the singleton.
    _only_this_probe(
        monkeypatch,
        "_profile_holder",
        "9001 /Applications/Chromium.app/Contents/MacOS/Chromium "
        "--user-data-dir=/repo/.local/e2e-profile\n",
    )
    monkeypatch.setattr(preflight_quiet_host, "_ancestor_process_ids", _no_ancestors)

    result = preflight_quiet_host.check()

    assert not result.ok
    assert "9001" in result.detail


def test_preflight_does_not_read_its_own_launcher_as_a_profile_holder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _only_this_probe(
        monkeypatch,
        "_profile_holder",
        "77 zsh -c make gate  # touches .local/e2e-profile\n",
    )
    monkeypatch.setattr(
        preflight_quiet_host, "_ancestor_process_ids", _the_launcher_alone
    )

    result = preflight_quiet_host.check()

    assert result.ok, result.detail


def test_nongui_competitor_matcher_uses_the_compound_java_rule() -> None:
    # Bare `java` must not trip the gate — only an AVD/emulator-parented JVM does.
    assert preflight_quiet_host._is_nongui_competitor(  # pyright: ignore[reportPrivateUsage]
        "java", ["-jar", "/opt/emu/lib/emulator.jar", "-avd", "pixel"]
    )
    assert not preflight_quiet_host._is_nongui_competitor("java", ["-jar", "jenkins.war"])  # pyright: ignore[reportPrivateUsage]
    assert preflight_quiet_host._is_nongui_competitor(  # pyright: ignore[reportPrivateUsage]
        "/opt/android/emulator/qemu/darwin-x86_64/qemu-system-x86_64"
    )
    assert preflight_quiet_host._is_nongui_competitor(  # pyright: ignore[reportPrivateUsage]
        "/opt/android/cmdline-tools/emulator"
    )
    assert preflight_quiet_host._is_nongui_competitor(  # pyright: ignore[reportPrivateUsage]
        "/usr/bin/adb", ["-s", "emulator-5554"]
    )


def test_preflight_names_a_parked_android_emulator_without_blocking(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The emulator is worth NAMING and is not worth refusing to start over.

    This test asserted a BLOCK until 2026-08-29. The owner ruled CPU
    percentages are annotations, so the blocking half was stale policy pinned by
    a test; the half worth keeping is that the VM is still seen at all — it
    carries no `.app/` in its path, so the GUI rule never sees it.
    """
    _only_this_probe(
        monkeypatch,
        "_competing_nongui",
        "2001 /opt/android/emulator/qemu/darwin-x86_64/qemu-system-x86_64 "
        "-avd pixel_api34\n",
    )

    # Through `main`, not `check`: an annotation is not a failure, so it reaches
    # the trail the gate log keeps rather than the aggregate verdict.
    assert preflight_quiet_host.main() == 0, "a CPU percentage must never block a run"

    assert "qemu-system-x86_64" in capsys.readouterr().out


def test_preflight_passes_a_low_cpu_emulator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Below the non-GUI floor an emulator is not yet contending; do not block.
    _only_this_probe(
        monkeypatch,
        "_competing_nongui",
        "  3.0 /opt/android/emulator/qemu/darwin-x86_64/qemu-system-x86_64 "
        "-avd pixel_api34\n",
    )

    result = preflight_quiet_host.check()

    assert result.ok, result.detail


def test_host_load_probe_records_the_run_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os as _os

    real = _os.getloadavg
    # Zero the poll interval so the background daemon samples immediately and the
    # context manager returns without a 15s wait; the test is then race-free.
    monkeypatch.setattr(run_canonical_gate, "HOST_LOAD_SAMPLE_S", 0.0)
    _os.getloadavg = lambda: (12.5, 0.0, 0.0)
    try:
        probe = run_canonical_gate._HostLoadProbe()  # pyright: ignore[reportPrivateUsage]
        with probe:
            time.sleep(0.05)
            peak = probe.take_peak()
    finally:
        _os.getloadavg = real

    assert peak == 12.5


def test_a_run_whose_host_saturated_mid_run_is_marked_contended(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The mid-run peak has to reach the verdict, not just the log.

    `_HostLoadProbe` has always stamped its peak beside each recorded result,
    and nothing has ever read it back. So a stage could run at load 58 on an
    8-core box, finish green, and print `VERDICT: PASS` with no qualifier —
    the pre-run barrier had passed, and the barrier is the only thing `note`
    was ever fed from. Two full `make test` runs were thrown away by hand for
    exactly this reason (VERIFICATION, 2026-08-28).

    Observation window: one scripted stage with `make` stubbed out. Load is
    raised above the run's own baseline only after the stage starts, so a note
    here can only come from the mid-run sampler.
    """
    monkeypatch.setattr(run_canonical_gate, "HOST_LOAD_SAMPLE_S", 0.0)
    monkeypatch.setattr(run_canonical_gate, "RUNS", (1,))
    monkeypatch.setattr(
        run_canonical_gate,
        "await_quiescence",
        lambda: "settled at load 1.00 <= 4.00 after 0s",
    )
    monkeypatch.setattr(run_canonical_gate, "_guest_load", lambda: "")
    monkeypatch.setattr(
        run_canonical_gate, "observability_up", lambda: ("collector", "lgtm")
    )

    def no_record(*_a: object, **_k: object) -> None:
        return None

    # Contention is peak-minus-baseline, so the competitor has to ARRIVE after
    # the run starts; a host pinned high throughout is just a high floor, which
    # is the case this rework exists to stop calling contention.
    load = [1.0]

    def green(*_a: object, **_k: object) -> int:
        load[0] = 1.0 + run_canonical_gate.expected_excess_band()[1] + 10.0
        time.sleep(0.05)  # let the sampler, polling at interval 0, see it
        return 0

    monkeypatch.setattr(run_canonical_gate, "_record_result", no_record)
    monkeypatch.setattr(run_canonical_gate, "run_gate_command", green)
    monkeypatch.setattr(os, "getloadavg", lambda: (load[0], 0.0, 0.0))

    results = run_canonical_gate._run_stage(  # pyright: ignore[reportPrivateUsage]
        "test", tmp_path / "gates.log", measure_flake=False, quiescence=[]
    )

    assert results[0].note, (
        "a run that spent its whole window on a saturated host recorded no note, "
        "so the summary will call it a clean PASS"
    )


def test_the_mid_run_peak_is_attributed_to_the_run_that_saw_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stage-wide peak blames every run for one run's competitor.

    Observation window: two explicit reads separated by a load change. The
    probe polls on demand here (interval 0), so each `take_peak` closes its own
    window and the second must not inherit the first's high-water mark.
    """
    monkeypatch.setattr(run_canonical_gate, "HOST_LOAD_SAMPLE_S", 0.0)
    loads = [40.0, 1.0]
    monkeypatch.setattr(os, "getloadavg", lambda: (loads[0], 0.0, 0.0))

    probe = run_canonical_gate._HostLoadProbe()  # pyright: ignore[reportPrivateUsage]
    with probe:
        time.sleep(0.05)
        # Drop the load BEFORE closing the first window. The sampler is free-
        # running, so flipping it afterwards leaves a race where an in-flight
        # read carries the old value into the new window and the test fails for
        # the scheduler's reasons rather than the probe's.
        loads[0] = 1.0
        time.sleep(0.05)
        first = probe.take_peak()
        time.sleep(0.05)
        second = probe.take_peak()

    assert first >= 40.0, f"the loaded window did not record its peak (got {first})"
    assert second < 40.0, (
        f"the quiet window inherited the previous window's peak ({second}): a "
        "stage-wide high-water mark blames every run for one run's competitor"
    )


def test_a_second_gate_refuses_to_start_while_one_holds_the_lock(
    tmp_path: Path,
) -> None:
    """Overlapping gates are the measured cause of the contention, not ambient noise.

    Observation window: the inner `with` only. The outer holder never releases
    inside it, so a second acquisition succeeding there can only mean the lock
    does not exclude.
    """
    lock_path = tmp_path / "gate.lock"

    with run_canonical_gate.exclusive_gate_lock(lock_path) as first:
        assert first, "the first gate could not take a free lock"
        with run_canonical_gate.exclusive_gate_lock(lock_path) as second:
            assert not second, (
                "a second gate took the lock while the first still held it: "
                "two gates can run concurrently and contend for the same host"
            )

    with run_canonical_gate.exclusive_gate_lock(lock_path) as third:
        assert third, "the lock was not released when its holder exited"


def test_the_cpu_budget_counts_physical_cores_not_hyperthreads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Load average counts runnable threads; SMT siblings do not add throughput.

    `os.cpu_count()` reports 16 on this 8-core host, so every per-CPU ceiling
    derived from it was silently doubled. Observation window: one call, with
    the platform probe pinned.
    """
    run_canonical_gate.cpu_budget.cache_clear()
    monkeypatch.setattr(run_canonical_gate, "_physical_cpus", lambda: 8)

    assert run_canonical_gate.cpu_budget() == 8
    run_canonical_gate.cpu_budget.cache_clear()


def test_a_busy_start_alone_does_not_devalue_a_run_that_ran_quiet(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Only measured mid-run contention may qualify a verdict.

    The pre-run barrier is a smoothed reading taken BEFORE the window it is
    used to judge, and on a host that permanently carries ollama and Docker it
    can never settle -- so it timed out every run and stamped every gate
    DEGRADED_ENVIRONMENT, which is the same as stamping none. The run's own
    sampled peak is the direct measurement and is the only thing allowed to
    qualify the verdict now; the barrier's reading stays in the quiescence
    trail, unlost.

    Observation window: one scripted stage. The barrier reports NOT settled and
    the sampled load is pinned well under the ceiling, so a DEGRADED verdict
    here can only come from the pre-run reading.
    """
    monkeypatch.setattr(run_canonical_gate, "HOST_LOAD_SAMPLE_S", 0.0)
    monkeypatch.setattr(run_canonical_gate, "RUNS", (1,))
    monkeypatch.setattr(
        run_canonical_gate,
        "await_quiescence",
        lambda: "NOT settled: load 9.00 > 4.00 after 180s — proceeding anyway",
    )
    monkeypatch.setattr(run_canonical_gate, "_guest_load", lambda: "")
    monkeypatch.setattr(
        run_canonical_gate, "observability_up", lambda: ("collector", "lgtm")
    )
    monkeypatch.setattr(os, "getloadavg", lambda: (0.5, 0.5, 0.5))

    def no_record(*_a: object, **_k: object) -> None:
        return None

    def green(*_a: object, **_k: object) -> int:
        return 0

    monkeypatch.setattr(run_canonical_gate, "_record_result", no_record)
    monkeypatch.setattr(run_canonical_gate, "run_gate_command", green)

    quiescence: list[str] = []
    results = run_canonical_gate._run_stage(  # pyright: ignore[reportPrivateUsage]
        "test", tmp_path / "gates.log", measure_flake=False, quiescence=quiescence
    )
    run_canonical_gate._print_summary(results, quiescence)  # pyright: ignore[reportPrivateUsage]
    out = capsys.readouterr().out

    assert "DEGRADED_ENVIRONMENT" not in out, (
        "a run that ran quiet was devalued by a barrier reading taken before it "
        "started; that marker fires on every gate and so marks nothing"
    )
    assert "VERDICT: PASS" in out
    assert any("NOT settled" in line for line in quiescence), (
        "the barrier reading was dropped rather than demoted"
    )


def test_contention_is_measured_against_the_stack_that_was_already_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An absolute ceiling encodes one stack and misjudges every other one.

    Some runs legitimately need the observability containers up and some do
    not, and the load floor moves with them. Any fixed number therefore either
    flags a required stack as contention or hides a real competitor behind the
    headroom left for one. Judge the run against the floor it actually started
    from instead.

    Observation window: two calls, no I/O. Same excess over baseline, two very
    different floors -- the verdict must not depend on the floor.
    """
    run_canonical_gate.cpu_budget.cache_clear()
    monkeypatch.setattr(run_canonical_gate, "_physical_cpus", lambda: 8)
    headroom = run_canonical_gate.expected_excess_band()[1]

    quiet_stack = run_canonical_gate.contention_note(
        peak=1.0 + headroom + 5.0, baseline=1.0
    )
    full_stack = run_canonical_gate.contention_note(
        peak=12.0 + headroom + 5.0, baseline=12.0
    )
    stack_only = run_canonical_gate.contention_note(peak=12.5, baseline=12.0)

    assert quiet_stack, "a real competitor on a quiet host was not flagged"
    assert full_stack, (
        "the same competitor went unflagged because the observability stack had "
        "raised the floor: an absolute ceiling hides it behind its own headroom"
    )
    assert not stack_only, (
        "a run that added nothing beyond the stack it started with was flagged "
        "as contended: the required stack is being counted against the run"
    )


def test_a_contended_run_is_annotated_but_its_verdict_is_not_qualified(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Host load annotates a result; it must never decide one.

    A production server does not hold a swiss-clock load, so "the host was busy"
    cannot be a reason to disbelieve a green -- a bound that only holds on a
    quiet machine is a defective bound, and that is an AC question, not a
    harness one. Equally it is not a licence to excuse a red. What the number is
    good for is ATTRIBUTION: whoever RCAs a red should be able to see the host
    was contended without going to the log.

    Observation window: one summary render over fixed results, no I/O.
    """
    results = [
        run_canonical_gate.RunResult(
            "test", 1, 0, "host saturated mid-run (peak 40.00 ...)"
        ),
        run_canonical_gate.RunResult("test", 2, 0, ""),
    ]

    run_canonical_gate._print_summary(results, [])  # pyright: ignore[reportPrivateUsage]
    out = capsys.readouterr().out

    assert "=== VERDICT: PASS ===" in out, (
        "host load qualified a verdict it is not entitled to qualify"
    )
    assert "host saturated mid-run" in out, (
        "the contention was dropped from the summary, so a red under it cannot "
        "be attributed without going to the log"
    )


def test_the_expected_load_is_a_range_and_a_relaxed_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One number pretends the gate has one right answer for its own draw.

    It does not: the two halves of `make test` run concurrently with the host
    half under xdist, `make e2e` drives a real browser and real inference, and
    ollama's draw depends on what it is asked. So the limit is a band, it is
    deliberately generous, and it annotates rather than gates. Observation
    window: pure calls, no I/O.
    """
    run_canonical_gate.cpu_budget.cache_clear()
    monkeypatch.setattr(run_canonical_gate, "_physical_cpus", lambda: 8)
    low, high = run_canonical_gate.expected_excess_band()

    assert low < high, "the limit collapsed back into a single number"
    # The gate's own draw on 8 cores is ~+16. A band that flags that flags
    # everything, and an annotation that always fires annotates nothing.
    assert run_canonical_gate.contention_note(peak=2.0 + 16.0, baseline=2.0) == ""
    # ... including once the observability stack has raised the floor, which is
    # the normal condition here, not the exception.
    assert run_canonical_gate.contention_note(peak=14.0 + 16.0, baseline=14.0) == ""
    # The pathological run on record: peak 58 over a ~2 baseline.
    assert run_canonical_gate.contention_note(peak=58.36, baseline=2.00), (
        "the worst contention on record falls inside the band, so the band "
        "cannot discriminate anything"
    )


def test_an_observability_service_that_starts_mid_run_is_named_not_blamed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The obs stack is required machinery on this project, not a competitor.

    Development, testing and the owner exercising the app by hand all run with
    it up, so a run that brings it up inside its own window has not been
    contended -- it has been configured. Observation window: pure calls.
    """
    run_canonical_gate.cpu_budget.cache_clear()
    monkeypatch.setattr(run_canonical_gate, "_physical_cpus", lambda: 8)

    note = run_canonical_gate.contention_note(
        peak=58.36, baseline=2.00, obs_before=(), obs_after=("collector", "lgtm")
    )

    assert "collector+lgtm" in note, (
        "a stack that came up inside the window was counted as contention with "
        "no way for a reader to tell it was required machinery"
    )


def test_the_stamp_records_which_stack_the_load_was_measured_against() -> None:
    """A figure taken with the obs stack down is not comparable to one with it up."""
    assert "obs=[collector+lgtm]" in run_canonical_gate.load_stamp(
        peak=30.0, baseline=14.0, obs=("collector", "lgtm")
    )
    assert "obs=[none]" in run_canonical_gate.load_stamp(peak=18.0, baseline=2.0)


def test_make_test_does_not_run_its_two_halves_concurrently() -> None:
    """Oversubscription, measured: it costs correctness AND wall-clock.

    The container half runs pipecat integration serially; the host half runs
    xdist -n 4. Started together on 8 physical cores they contend, and the
    container half stretches 215s -> 617s (2.87x). Two wall-clock budgets that
    clear with 2.5x headroom alone then expire, so `make test` manufactures reds
    in code that is fine -- the worst kind, because they are reproducible enough
    to look real (VERIFICATION, 2026-08-28).

    Sequential is also FASTER: 215 + 250 = ~465s against a 617s wall. There is
    no throughput being bought here to trade against the false reds.

    Observation window: the recipe text. A half launched with a trailing `&` is
    backgrounded, which is exactly what this forbids.
    """
    recipe = Path("Makefile").read_text(encoding="utf-8")
    body = recipe.split("=== make test: container half")[1].split(
        "=== make test: container="
    )[0]
    backgrounded = [
        line.strip()
        for line in body.splitlines()
        if "-m pytest" in line and line.rstrip().rstrip("\\").rstrip().endswith("&")
    ]

    assert not backgrounded, (
        "a half of `make test` is backgrounded, so both halves contend for one "
        f"machine and manufacture timing reds: {backgrounded}"
    )


def test_the_gate_lock_follows_a_redirected_out_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The lock a run takes is the one under the *current* `OUT_DIR`.

    Bound at import instead, every test above reaches for the real host lock —
    which the gate running them is holding — so they abort rather than measure,
    and `make gate` can never be green. That is what this pins.
    """
    monkeypatch.setattr(run_canonical_gate, "OUT_DIR", tmp_path)

    assert run_canonical_gate.gate_lock_path() == tmp_path / "canonical-gate.lock"


def _process_table(monkeypatch: pytest.MonkeyPatch, table: str) -> None:
    rows: dict[int, tuple[float, str, list[str]]] = {}
    for pid, line in enumerate(table.splitlines(), 100):
        cpu, command = line.split(None, 1)
        if ".app/" in command:
            executable = command.split(" --", 1)[0]
            argv = [executable, *shlex.split(command[len(executable):])]
        else:
            argv = shlex.split(command)
            executable = argv[0]
        rows[pid] = float(cpu), executable, argv

    class Process:
        def __init__(self, pid: int) -> None:
            self._proc = self
            self.row = rows[pid]

        def exe(self) -> str:
            return self.row[1]

        def cmdline(self) -> list[str]:
            return self.row[2]

    def fake_ps(args: list[str]) -> subprocess.CompletedProcess[str]:
        assert args == ["ps", "-A", "-o", "pid=,pcpu="]
        return subprocess.CompletedProcess(
            args, 0, stdout="".join(f"{pid} {row[0]}\n" for pid, row in rows.items()), stderr=""
        )

    monkeypatch.setattr(preflight_quiet_host, "_run", fake_ps)
    monkeypatch.setattr("psutil.Process", Process)


def test_a_cpu_hungry_competitor_is_annotated_and_does_not_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU percentages are annotations. Owner ruling 2026-08-29.

    Blocking here cost gate m49 a launch over an `adb` daemon at 6.2% CPU.
    Naming the competitor is the useful half; refusing to start on it was not.
    A run on a busy host is still a valid run — a bound that only holds on a
    quiet machine is a defective bound, which is the test's problem.
    """
    _process_table(
        monkeypatch,
        " 6.2 adb -L tcp:5037 fork-server server --reply-fd 4\n",
    )

    result = preflight_quiet_host._competing_nongui()  # pyright: ignore[reportPrivateUsage]

    assert result.ok, "a CPU percentage must never block a run"
    assert "adb" in result.detail, "the competitor must still be named in the trail"


def test_a_cpu_hungry_gui_is_annotated_and_does_not_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same ruling, the GUI half of it."""
    _process_table(
        monkeypatch,
        " 91.0 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome\n",
    )

    result = preflight_quiet_host._competing_gui()  # pyright: ignore[reportPrivateUsage]

    assert result.ok, "a CPU percentage must never block a run"
    assert "Chrome" in result.detail, "the competitor must still be named in the trail"


def test_preflight_names_an_unknown_process_burning_a_core(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A runaway that matches no known competitor still has to be seen.

    A shell loop sat at 100% CPU on the host for 27 days while every preflight
    reported "no competing non-GUI load" (2026-10-09): only known emulator and
    browser names were looked for. Named, never blocking, like every CPU note.
    """
    _only_this_probe(
        monkeypatch,
        "_competing_nongui",
        "100.0 bash /Users/someone/dev/codex-docker/codexbox recreate --yes\n"
        "95.0 /Applications/Ollama.app/Contents/Resources/llama-server --port 1\n",
    )

    assert preflight_quiet_host.main() == 0, "a CPU percentage must never block a run"

    out = capsys.readouterr().out
    assert "codexbox recreate" in out
    assert "llama-server" not in out, "the lane's own model server is not a competitor"
