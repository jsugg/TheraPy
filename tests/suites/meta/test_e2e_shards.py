from __future__ import annotations

import html
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import FrameType
from typing import NamedTuple, cast

import pytest

import tests.scripts.run_e2e_shards as runner
from tests.scripts.run_e2e_shards import (
    build_shard_command,
    build_shards,
    classify_shard_memory,
    container_clock_skew_s,
    parse_collected_node_ids,
    parse_production_kinds,
    reap_process_group,
    request_shard_termination,
    run_shard_process,
    shard_items,
    wait_for_process_exit_without_reaping,
)

_GIB = 1 << 30


class _Usage(NamedTuple):
    total: int
    used: int
    free: int


class _Disk:
    """A `shutil.disk_usage` whose free space a test sets, recording what it was asked."""

    def __init__(self, free_gib: float) -> None:
        self.free_gib = free_gib
        self.asked: list[str] = []

    def __call__(self, path: str | os.PathLike[str]) -> _Usage:
        self.asked.append(os.fspath(path))
        return _Usage(total=4096 * _GIB, used=0, free=int(self.free_gib * _GIB))


@pytest.fixture(autouse=True)
def hermetic_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The runner reads the host's disk and evidence; no test here reads the real ones."""
    monkeypatch.setattr(shutil, "disk_usage", _Disk(4096))
    monkeypatch.setattr(runner, "container_clock_skew_s", lambda: 0.0)
    monkeypatch.delenv("THERAPY_E2E_MIN_FREE_GB", raising=False)
    evidence, citations = tmp_path / "e2e-tmp", tmp_path / "voice-messaging"
    evidence.mkdir()
    citations.mkdir()
    monkeypatch.setattr(runner.prune_e2e_evidence, "E2E_TMP", evidence)
    monkeypatch.setattr(runner.prune_e2e_evidence, "CITATION_DIR", citations)


def _mock_signal_mask(monkeypatch: pytest.MonkeyPatch) -> set[signal.Signals]:
    """Replace thread signal-mask operations with deterministic state."""
    current_mask: set[signal.Signals] = set()

    def pthread_sigmask(
        operation: int, signals: set[signal.Signals]
    ) -> set[signal.Signals]:
        previous = current_mask.copy()
        if operation == signal.SIG_BLOCK:
            current_mask.update(signals)
        elif operation == signal.SIG_SETMASK:
            current_mask.clear()
            current_mask.update(signals)
        else:
            raise AssertionError(f"unexpected signal-mask operation: {operation}")
        return previous

    monkeypatch.setattr(runner.signal, "pthread_sigmask", pthread_sigmask)
    return current_mask


def test_parse_collected_node_ids_ignores_pytest_summary() -> None:
    output = """tests/suites/e2e/test_pwa.py::test_installable[chromium]
tests/suites/e2e/test_pwa.py::test_telemetry[firefox]

2 tests collected in 0.12s
"""

    assert parse_collected_node_ids(output) == [
        "tests/suites/e2e/test_pwa.py::test_installable[chromium]",
        "tests/suites/e2e/test_pwa.py::test_telemetry[firefox]",
    ]


def test_shard_items_preserves_order_and_rejects_invalid_size() -> None:
    assert shard_items([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    with pytest.raises(ValueError, match="positive"):
        shard_items([1], 0)


def test_build_shards_separates_browser_capability_lanes() -> None:
    node_ids = [
        "test_ui_a[firefox]",
        "test_chrome_reports_pwa_installable",
        "test_telemetry[chromium]",
        "test_live_connection_renders_transcript_presence_and_resume_flow",
        "test_ui_b[firefox]",
    ]

    shards = build_shards(node_ids, 6)

    # Ordinary browser-capability tests remain batched; marked full-browser
    # journeys are split into process-isolated singleton shards.
    assert shards == [
        [
            "test_chrome_reports_pwa_installable",
            "test_telemetry[chromium]",
            "test_live_connection_renders_transcript_presence_and_resume_flow",
        ],
        ["test_ui_a[firefox]", "test_ui_b[firefox]"],
    ]


def test_no_shard_mixes_browser_lanes() -> None:
    """A mixed shard would launch two browsers in one process — the crash mode."""
    node_ids = [
        "test_cap_a",
        "test_ui_a[firefox]",
        "test_cap_b",
        "test_ui_b[firefox]",
    ]

    for shard in build_shards(node_ids, 6):
        lanes = {"firefox" if "[firefox]" in node else "chromium" for node in shard}
        assert len(lanes) == 1, f"shard mixes lanes: {shard}"


def test_every_node_is_scheduled_exactly_once() -> None:
    """The guarantee the runner exists for, including the case that broke it.

    An isolated test that is *also* browser-parameterised must not be matched
    by name into its own shard and by lane into a Firefox shard — that runs it
    twice and silently voids "each node exactly once".
    """
    node_ids = [
        "test_chrome_reports_pwa_installable",
        "test_chrome_reports_pwa_installable[firefox]",
        "test_live_connection_renders_transcript_presence_and_resume_flow[firefox]",
        "test_telemetry[chromium]",
        "test_telemetry[firefox]",
        "test_ui[firefox]",
        "test_capability",
    ]

    shards = build_shards(node_ids, 2)
    scheduled = [node_id for shard in shards for node_id in shard]

    assert sorted(scheduled) == sorted(node_ids)
    assert len(scheduled) == len(set(scheduled)), "a node was scheduled twice"
    assert all(shard for shard in shards), "an empty shard would spawn a dead process"


def test_firefox_shards_stay_bounded_and_chromium_capabilities_lead() -> None:
    node_ids = [f"test_ui_{index}[firefox]" for index in range(5)] + ["test_cap"]

    shards = build_shards(node_ids, 2)

    assert shards[0] == ["test_cap"], "Chromium capabilities must run first"
    assert [len(shard) for shard in shards[1:]] == [2, 2, 1]


@pytest.mark.parametrize("firefox_size", [0, -1])
def test_build_shards_rejects_non_positive_firefox_size(firefox_size: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        build_shards(["test_capability"], firefox_size)


def test_isolated_singletons_preserve_lane_order() -> None:
    node_ids = [
        "test_chromium_before",
        "test_chromium_isolated",
        "test_chromium_after",
        "test_firefox_before[firefox]",
        "test_firefox_isolated[firefox]",
        "test_firefox_after[firefox]",
    ]

    shards = build_shards(
        node_ids,
        firefox_size=2,
        isolated_node_ids=(
            "test_chromium_isolated",
            "test_firefox_isolated[firefox]",
        ),
    )

    assert shards == [
        ["test_chromium_before"],
        ["test_chromium_isolated"],
        ["test_chromium_after"],
        ["test_firefox_before[firefox]"],
        ["test_firefox_isolated[firefox]"],
        ["test_firefox_after[firefox]"],
    ]


def test_isolated_marker_overlap_runs_each_parametrized_node_once() -> None:
    node_ids = [
        "test_chromium_before",
        "test_overlap[firefox]",
        "test_overlap[chromium]",
        "test_firefox_after[firefox]",
        "test_chromium_after",
    ]
    isolated_node_ids = ("test_overlap[firefox]", "test_overlap[chromium]")

    shards = build_shards(node_ids, firefox_size=2, isolated_node_ids=isolated_node_ids)
    scheduled = [node_id for shard in shards for node_id in shard]

    assert scheduled == [
        "test_chromium_before",
        "test_overlap[chromium]",
        "test_chromium_after",
        "test_overlap[firefox]",
        "test_firefox_after[firefox]",
    ]
    assert len(scheduled) == len(set(scheduled)) == len(node_ids)
    assert all(
        len({"firefox" if "[firefox]" in node else "chromium" for node in shard}) == 1
        for shard in shards
    )


def test_shard_command_enables_browser_diagnostics_only_for_isolated_shards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEBUG", "app:request")

    command, environment = build_shard_command(
        ["test_first", "test_second"], isolated=True
    )

    assert command[-2:] == ["test_first", "test_second"]
    assert environment is not None
    assert environment["DEBUG"] == "app:request,pw:browser"
    _, ordinary_environment = build_shard_command(["test_ordinary"], isolated=False)
    assert ordinary_environment is None


def test_a_passing_nodes_printed_evidence_reaches_the_run_output(
    tmp_path: Path,
) -> None:
    """A gate's evidence is what its nodes print (spec r13: the computed ceiling in the
    run output), and `-q` alone discards a passing node's stdout. Run a passing test
    that prints a marker, a failing one and a skipped one, with pyproject's `-ra` then
    the report options the shard command carries, as a shard does. Reds when the run
    output omits the marker or the FAILED/SKIPPED summary lines (a later `-r` replaces
    an earlier one)."""
    pyproject = Path(__file__).parents[3] / "pyproject.toml"
    assert '"-ra",' in pyproject.read_text(encoding="utf-8")
    command, _ = build_shard_command(["test_node"], isolated=False)
    probe = tmp_path / "test_prints.py"
    probe.write_text(
        "import pytest\n\n"
        "def test_prints():\n    print('GATE_ASSERTION ceiling=42 measured=7')\n\n"
        "def test_fails():\n    assert False, 'red on purpose'\n\n"
        "def test_skipped():\n    pytest.skip('skipped on purpose')\n",
        encoding="utf-8",
    )
    reports = [value for value in command if value.startswith("-r")]
    output = subprocess.run(
        [sys.executable, "-m", "pytest", str(probe), "-q", "-p", "no:cacheprovider",
         "-p", "no:randomly", "-ra", *reports],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    ).stdout
    assert "GATE_ASSERTION ceiling=42 measured=7" in output, (reports, output)
    assert "FAILED test_prints.py::test_fails" in output, (reports, output)
    assert "SKIPPED [1] test_prints.py" in output, (reports, output)


@pytest.mark.parametrize(
    ("source", "selection", "expected_exit", "diagnostic"),
    [
        (
            "import _missing_shard_probe_dependency\n",
            ["test_probe.py"],
            pytest.ExitCode.INTERRUPTED,
            "No module named '_missing_shard_probe_dependency'",
        ),
        (
            "def test_probe(): pass\n",
            ["test_probe.py", "-m", "does_not_match"],
            pytest.ExitCode.NO_TESTS_COLLECTED,
            "1 deselected",
        ),
        (
            "def test_probe(): pass\n",
            ["test_probe.py::test_missing"],
            pytest.ExitCode.USAGE_ERROR,
            "not found:",
        ),
    ],
    ids=["collection-error", "marker-deselection", "missing-node"],
)
def test_targeted_runner_voids_a_run_that_selects_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    selection: list[str],
    expected_exit: pytest.ExitCode,
    diagnostic: str,
) -> None:
    repo = Path(__file__).resolve().parents[3]
    (tmp_path / "test_probe.py").write_text(source, encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(repo))
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    completed = subprocess.run(
        [
            sys.executable,
            str(repo / "tests/scripts/run_e2e_shards.py"),
            "--pytest",
            "-p",
            "tests.conftest",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:randomly",
            "-q",
            *selection,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == expected_exit, output
    assert diagnostic in output, output
    assert "selected=0 executed=0 verdict=VOID" in output, output


def test_run_prints_ordered_node_ids_under_each_shard_header(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    all_node_ids = ["test_before", "test_isolated", "test_after"]
    collected_expressions: list[str] = []
    executed: list[tuple[list[str], bool]] = []

    def collect(marker_expression: str = "e2e and not t2") -> list[str]:
        collected_expressions.append(marker_expression)
        if "browser_process_isolated" in marker_expression:
            return ["test_isolated"]
        return all_node_ids

    def run_shard(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        assert junit_path is not None
        executed.append((node_ids, isolated))
        return 0

    monkeypatch.setattr(runner, "_collect", collect)
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", run_shard)

    assert runner.run(6) == 0

    assert executed == [
        (["test_before"], False),
        (["test_isolated"], True),
        (["test_after"], False),
    ]
    assert collected_expressions == [
        "e2e and not t2",
        "(e2e and not t2) and browser_process_isolated",
    ]
    assert capsys.readouterr().out == (
        "E2E shard 1/3: 1 tests\n"
        "  test_before\n"
        "E2E shard 2/3: 1 tests\n"
        "  test_isolated\n"
        "E2E shard 3/3: 1 tests\n"
        "  test_after\n"
    )


def test_sigterm_stops_keep_going_before_restart_or_next_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    restart_calls = 0
    executed: list[list[str]] = []

    def restart_runtime() -> int:
        nonlocal restart_calls
        restart_calls += 1
        return 0

    def collect(marker_expression: str = "e2e and not t2") -> list[str]:
        if "browser_process_isolated" in marker_expression:
            return []
        return ["test_first[firefox]", "test_second[firefox]"]

    def terminate(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        assert isolated is False
        assert junit_path is not None
        executed.append(node_ids)
        request_shard_termination(signal.SIGTERM)

    monkeypatch.setattr(runner, "_restart_runtime", restart_runtime)
    monkeypatch.setattr(runner, "_collect", collect)
    monkeypatch.setattr(runner, "run_shard_process", terminate)

    with pytest.raises(Exception, match=str(signal.SIGTERM)) as exc_info:
        runner.run(1, keep_going=True)

    assert type(exc_info.value).__name__ == "_ShardTermination"
    assert restart_calls == 1
    assert executed == [["test_first[firefox]"]]


def test_main_maps_sigterm_to_shell_status(monkeypatch: pytest.MonkeyPatch) -> None:
    def terminate(_size: int, keep_going: bool = False) -> int:
        assert keep_going is True
        request_shard_termination(signal.SIGTERM)

    monkeypatch.setattr(runner, "run", terminate)

    assert runner.main(["--keep-going"]) == 128 + signal.SIGTERM


def test_reap_process_group_is_noop_when_group_is_already_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signals: list[int] = []

    class CensusResult:
        returncode: int = 0
        stdout: str = "123 123 Z\n456 123 Z\n789 789 S\n"
        stderr: str = ""

    def run_census(*_args: object, **_kwargs: object) -> CensusResult:
        return CensusResult()

    def killpg(_process_group_id: int, sent_signal: int) -> None:
        signals.append(sent_signal)

    monkeypatch.setattr(runner.subprocess, "run", run_census)
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.os, "getpgrp", lambda: 999)

    reap_process_group(123, leader_pid=123, ownership_anchored=True)

    assert signals == []


def test_reap_process_group_stops_after_term_when_descendants_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signals: list[int] = []
    descendants: Iterator[bool] = iter((True, False))

    def killpg(_process_group_id: int, sent_signal: int) -> None:
        signals.append(sent_signal)

    def has_descendants(_process_group_id: int, _leader_pid: int) -> bool:
        return next(descendants)

    monkeypatch.setattr(runner, "process_group_has_live_descendants", has_descendants)
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.os, "getpgrp", lambda: 999)
    monotonic_values: Iterator[float] = iter((0.0, 0.0))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(monotonic_values))

    reap_process_group(123, leader_pid=123, ownership_anchored=True)

    assert signals == [signal.SIGTERM]


def test_reap_process_group_escalates_to_kill_after_bounded_poll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signals: list[int] = []
    sleeps: list[float] = []
    descendants: Iterator[bool] = iter((True, True))

    def killpg(_process_group_id: int, sent_signal: int) -> None:
        signals.append(sent_signal)

    def has_descendants(_process_group_id: int, _leader_pid: int) -> bool:
        return next(descendants)

    monotonic_values: Iterator[float] = iter((0.0, 0.0, 1.0))
    monkeypatch.setattr(runner, "process_group_has_live_descendants", has_descendants)
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.os, "getpgrp", lambda: 999)
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(monotonic_values))
    monkeypatch.setattr(runner.time, "sleep", sleeps.append)

    reap_process_group(123, leader_pid=123, ownership_anchored=True)

    assert signals == [signal.SIGTERM, signal.SIGKILL]
    assert sleeps == [0.05]


def test_reap_process_group_refuses_inconclusive_cleanup_without_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signals: list[int] = []
    census_called = False

    def census_failed(_process_group_id: int, _leader_pid: int) -> None:
        nonlocal census_called
        census_called = True
        return None

    def killpg(_process_group_id: int, sent_signal: int) -> None:
        signals.append(sent_signal)

    monkeypatch.setattr(runner, "process_group_has_live_descendants", census_failed)
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.os, "getpgrp", lambda: 999)

    reap_process_group(123, leader_pid=123, ownership_anchored=False)

    assert signals == []
    assert census_called is False


def test_wait_for_process_exit_retains_the_waitable_leader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wait_calls: list[tuple[int, int, int]] = []

    def waitid(id_type: int, process_id: int, options: int) -> None:
        wait_calls.append((id_type, process_id, options))

    monkeypatch.setattr(runner.sys, "platform", "linux")
    monkeypatch.setattr(
        runner.os,
        "waitid",
        waitid,
        raising=False,
    )

    wait_for_process_exit_without_reaping(123)

    assert wait_calls == [(runner.os.P_PID, 123, runner.os.WEXITED | runner.os.WNOWAIT)]


def test_wait_for_process_exit_uses_darwin_waitid_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waited_for: list[int] = []

    monkeypatch.setattr(runner.sys, "platform", "darwin")
    monkeypatch.setattr(runner, "_darwin_waitid", waited_for.append)

    wait_for_process_exit_without_reaping(123)

    assert waited_for == [123]


def test_waitid_failure_after_leader_reap_does_not_signal_group(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Process:
        pid = 123

        def wait(self, timeout: float | None = None) -> int:
            assert timeout == 1.0
            lifecycle.append("wait/state-check")
            return 9

    lifecycle: list[str] = []
    signals: list[int] = []
    handlers: dict[int, object] = {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: signal.SIG_DFL,
    }
    signal_mask = _mock_signal_mask(monkeypatch)

    def wait_failed(_process_id: int, _state: Path) -> None:
        lifecycle.append("waitid/fail")
        raise OSError("waitid failed")

    def set_signal_handler(signal_number: int, handler: object) -> object:
        previous = handlers[signal_number]
        handlers[signal_number] = handler
        return previous

    def popen(_command: list[str], **_kwargs: object) -> Process:
        return Process()

    def killpg(_process_group_id: int, sent_signal: int) -> None:
        signals.append(sent_signal)

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(runner, "wait_for_process_exit_without_reaping", wait_failed)
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.signal, "signal", set_signal_handler)

    with pytest.raises(OSError, match="waitid failed"):
        run_shard_process(["test_one"], isolated=True)

    assert lifecycle == ["waitid/fail", "wait/state-check"]
    assert signals == []
    assert "descendant cleanup is inconclusive" in capsys.readouterr().out
    assert handlers[signal.SIGTERM] == signal.SIG_DFL
    assert signal_mask == set()


def test_waitid_failure_with_live_leader_cleans_owned_group_then_reraises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wait_calls = 0

    class Process:
        pid = 123

        def wait(self, timeout: float | None = None) -> int:
            nonlocal wait_calls
            assert timeout == 1.0
            assert signal_mask.issuperset({signal.SIGINT, signal.SIGTERM})
            wait_calls += 1
            if wait_calls == 1:
                lifecycle.append("wait/state-check")
                assert timeout is not None
                raise subprocess.TimeoutExpired("pytest", timeout)
            lifecycle.append("wait/reap")
            return 9

    lifecycle: list[str] = []
    descendants: Iterator[bool | None] = iter((None, False))
    handlers: dict[int, object] = {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: signal.SIG_DFL,
    }
    signal_mask = _mock_signal_mask(monkeypatch)

    def wait_failed(_process_id: int, _state: Path) -> None:
        lifecycle.append("waitid/fail")
        raise OSError("waitid failed")

    def has_descendants(_process_group_id: int, _leader_pid: int) -> bool | None:
        lifecycle.append("poll")
        return next(descendants)

    def killpg(_process_group_id: int, sent_signal: int) -> None:
        assert signal_mask.issuperset({signal.SIGINT, signal.SIGTERM})
        lifecycle.append(signal.Signals(sent_signal).name)

    def set_signal_handler(signal_number: int, handler: object) -> object:
        previous = handlers[signal_number]
        handlers[signal_number] = handler
        return previous

    def popen(_command: list[str], **_kwargs: object) -> Process:
        return Process()

    monotonic_values: Iterator[float] = iter((0.0, 0.0))
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(runner, "wait_for_process_exit_without_reaping", wait_failed)
    monkeypatch.setattr(runner, "process_group_has_live_descendants", has_descendants)
    monkeypatch.setattr(runner.os, "getpgrp", lambda: 999)
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.signal, "signal", set_signal_handler)
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(monotonic_values))

    with pytest.raises(OSError, match="waitid failed"):
        run_shard_process(["test_one"], isolated=True)

    assert lifecycle == [
        "waitid/fail",
        "wait/state-check",
        "poll",
        "SIGTERM",
        "poll",
        "wait/reap",
    ]
    assert handlers[signal.SIGTERM] == signal.SIG_DFL
    assert signal_mask == set()


def test_cleanup_window_signal_is_delivered_after_caller_handler_is_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        pid = 123

        def wait(self, timeout: float | None = None) -> int:
            assert timeout == 1.0
            assert signal.SIGTERM in current_mask
            lifecycle.append("wait/reap")
            pending_signals.add(signal.Signals.SIGTERM)
            return 0

    lifecycle: list[str] = []
    current_mask: set[signal.Signals] = set()
    pending_signals: set[signal.Signals] = set()

    def caller_sigterm(signum: int, _frame: FrameType | None) -> None:
        assert signum == signal.SIGTERM
        lifecycle.append("caller/SIGTERM")

    handlers: dict[int, object] = {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: caller_sigterm,
    }

    def pthread_sigmask(
        operation: int, signals: set[signal.Signals]
    ) -> set[signal.Signals]:
        previous = current_mask.copy()
        if operation == signal.SIG_BLOCK:
            current_mask.update(signals)
        elif operation == signal.SIG_SETMASK:
            current_mask.clear()
            current_mask.update(signals)
            for pending_signal in tuple(pending_signals):
                if pending_signal in current_mask:
                    continue
                pending_signals.remove(pending_signal)
                handler = handlers[pending_signal]
                assert callable(handler)
                cast(Callable[[int, FrameType | None], None], handler)(
                    pending_signal, None
                )
        return previous

    def set_signal_handler(signal_number: int, handler: object) -> object:
        previous = handlers[signal_number]
        handlers[signal_number] = handler
        return previous

    def wait_without_reaping(_process_id: int, _state: Path) -> None:
        lifecycle.append("waitid/success")

    def popen(_command: list[str], **_kwargs: object) -> Process:
        return Process()

    def has_descendants(_process_group_id: int, _leader_pid: int) -> bool:
        return False

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(
        runner, "wait_for_process_exit_without_reaping", wait_without_reaping
    )
    monkeypatch.setattr(
        runner,
        "process_group_has_live_descendants",
        has_descendants,
    )
    monkeypatch.setattr(runner.signal, "signal", set_signal_handler)
    monkeypatch.setattr(runner.signal, "pthread_sigmask", pthread_sigmask)

    assert run_shard_process(["test_one"], isolated=True) == 0

    assert lifecycle == ["waitid/success", "wait/reap", "caller/SIGTERM"]
    assert pending_signals == set()
    assert handlers[signal.SIGTERM] is caller_sigterm
    assert current_mask == set()


def test_shard_return_code_is_preserved_after_process_group_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        pid = 123

        def wait(self, timeout: float | None = None) -> int:
            assert timeout == 1.0
            assert signal_mask.issuperset({signal.SIGINT, signal.SIGTERM})
            assert handlers[signal.SIGINT] == signal.default_int_handler
            assert handlers[signal.SIGTERM] != signal.SIG_IGN
            lifecycle.append("wait/reap")
            return 7

    created: list[tuple[list[str], dict[str, object]]] = []

    def popen(command: list[str], **kwargs: object) -> Process:
        created.append((command, kwargs))
        return Process()

    lifecycle: list[str] = []
    descendants: Iterator[bool] = iter((True, True))
    handlers: dict[int, object] = {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: signal.SIG_DFL,
    }
    signal_mask = _mock_signal_mask(monkeypatch)

    def wait_without_reaping(process_id: int, _state: Path) -> None:
        assert process_id == 123
        lifecycle.append("wait-without-reap")

    def has_descendants(_process_group_id: int, _leader_pid: int) -> bool:
        lifecycle.append("poll")
        return next(descendants)

    def killpg(_process_group_id: int, sent_signal: int) -> None:
        assert signal_mask.issuperset({signal.SIGINT, signal.SIGTERM})
        assert handlers[signal.SIGINT] == signal.default_int_handler
        assert handlers[signal.SIGTERM] != signal.SIG_IGN
        lifecycle.append(signal.Signals(sent_signal).name)

    def sleep(_seconds: float) -> None:
        return None

    def set_signal_handler(signal_number: int, handler: object) -> object:
        previous = handlers[signal_number]
        handlers[signal_number] = handler
        return previous

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(
        runner,
        "wait_for_process_exit_without_reaping",
        wait_without_reaping,
    )
    monkeypatch.setattr(runner.os, "getpgrp", lambda: 999)
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner, "process_group_has_live_descendants", has_descendants)
    monkeypatch.setattr(runner.signal, "signal", set_signal_handler)
    monotonic_values: Iterator[float] = iter((0.0, 0.0, 1.0))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(monotonic_values))
    monkeypatch.setattr(runner.time, "sleep", sleep)

    return_code = run_shard_process(["test_one"], isolated=True)

    assert return_code == 7
    assert created[0][0][-1] == "test_one"
    assert created[0][1]["start_new_session"] is True
    assert lifecycle == [
        "wait-without-reap",
        "poll",
        "SIGTERM",
        "poll",
        "SIGKILL",
        "wait/reap",
    ]
    assert handlers == {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: signal.SIG_DFL,
    }
    assert signal_mask == set()


def test_shard_keyboard_interrupt_cleans_then_reraises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        pid = 123

        def wait(self, timeout: float | None = None) -> int:
            assert timeout == 1.0
            assert signal_mask.issuperset({signal.SIGINT, signal.SIGTERM})
            assert handlers[signal.SIGINT] == signal.default_int_handler
            assert handlers[signal.SIGTERM] != signal.SIG_IGN
            lifecycle.append("wait/reap")
            return -signal.SIGTERM

    lifecycle: list[str] = []
    descendants: Iterator[bool | None] = iter((None, False))
    handlers: dict[int, object] = {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: signal.SIG_DFL,
    }
    signal_mask = _mock_signal_mask(monkeypatch)

    def wait_without_reaping(_process_id: int, _state: Path) -> None:
        lifecycle.append("wait-without-reap")
        raise KeyboardInterrupt

    def has_descendants(_process_group_id: int, _leader_pid: int) -> bool | None:
        lifecycle.append("poll")
        return next(descendants)

    def killpg(_process_group_id: int, sent_signal: int) -> None:
        assert signal_mask.issuperset({signal.SIGINT, signal.SIGTERM})
        assert handlers[signal.SIGINT] == signal.default_int_handler
        assert handlers[signal.SIGTERM] != signal.SIG_IGN
        lifecycle.append(signal.Signals(sent_signal).name)

    def set_signal_handler(signal_number: int, handler: object) -> object:
        previous = handlers[signal_number]
        handlers[signal_number] = handler
        return previous

    def popen(_command: list[str], **_kwargs: object) -> Process:
        return Process()

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(
        runner, "wait_for_process_exit_without_reaping", wait_without_reaping
    )
    monkeypatch.setattr(runner, "process_group_has_live_descendants", has_descendants)
    monkeypatch.setattr(runner.os, "getpgrp", lambda: 999)
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.signal, "signal", set_signal_handler)
    monotonic_values: Iterator[float] = iter((0.0, 0.0))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(monotonic_values))

    with pytest.raises(KeyboardInterrupt):
        run_shard_process(["test_one"], isolated=True)

    assert lifecycle == [
        "wait-without-reap",
        "poll",
        "SIGTERM",
        "poll",
        "wait/reap",
    ]
    assert handlers == {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: signal.SIG_DFL,
    }
    assert signal_mask == set()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_cancellation_before_nonreaping_wait_anchors_owned_group_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    signum: signal.Signals,
) -> None:
    """Cancellation retains the un-reaped session leader as the ownership anchor."""

    class Process:
        pid = 123

        def wait(self, timeout: float | None = None) -> int:
            assert timeout == 1.0
            assert signal_mask.issuperset({signal.SIGINT, signal.SIGTERM})
            lifecycle.append("wait/reap")
            return 0

    lifecycle: list[str] = []
    descendants: Iterator[bool] = iter((True, False))
    handlers: dict[int, object] = {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: signal.SIG_DFL,
    }
    signal_mask = _mock_signal_mask(monkeypatch)

    def wait_without_reaping(_process_id: int, _state: Path) -> None:
        lifecycle.append("wait-without-reap")
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        request_shard_termination(signum)

    def has_descendants(_process_group_id: int, _leader_pid: int) -> bool:
        lifecycle.append("poll")
        return next(descendants)

    def killpg(_process_group_id: int, sent_signal: int) -> None:
        assert signal_mask.issuperset({signal.SIGINT, signal.SIGTERM})
        lifecycle.append(signal.Signals(sent_signal).name)

    def set_signal_handler(signal_number: int, handler: object) -> object:
        previous = handlers[signal_number]
        handlers[signal_number] = handler
        return previous

    def popen(_command: list[str], **_kwargs: object) -> Process:
        return Process()

    monotonic_values: Iterator[float] = iter((0.0, 0.0))
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(
        runner, "wait_for_process_exit_without_reaping", wait_without_reaping
    )
    monkeypatch.setattr(runner, "process_group_has_live_descendants", has_descendants)
    monkeypatch.setattr(runner.os, "getpgrp", lambda: 999)
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.signal, "signal", set_signal_handler)
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(monotonic_values))

    if signum == signal.SIGINT:
        with pytest.raises(KeyboardInterrupt):
            run_shard_process(["test_one"], isolated=True)
    else:
        with pytest.raises(Exception, match=str(signal.SIGTERM)) as exc_info:
            run_shard_process(["test_one"], isolated=True)
        assert type(exc_info.value).__name__ == "_ShardTermination"
    assert lifecycle == [
        "wait-without-reap",
        "poll",
        "SIGTERM",
        "poll",
        "wait/reap",
    ]
    assert signal_mask == set()


def test_shard_sigterm_cleans_then_reraises_termination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        pid = 123

        def wait(self, timeout: float | None = None) -> int:
            assert timeout == 1.0
            assert signal_mask.issuperset({signal.SIGINT, signal.SIGTERM})
            assert handlers[signal.SIGINT] == signal.default_int_handler
            assert handlers[signal.SIGTERM] != signal.SIG_IGN
            lifecycle.append("wait/reap")
            return -signal.SIGTERM

    lifecycle: list[str] = []
    descendants: Iterator[bool | None] = iter((None, False))
    handlers: dict[int, object] = {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: signal.SIG_DFL,
    }
    signal_mask = _mock_signal_mask(monkeypatch)
    installed_sigterm_handler: Callable[[int, FrameType | None], None] | None = None

    def wait_without_reaping(_process_id: int, _state: Path) -> None:
        lifecycle.append("wait-without-reap")
        assert installed_sigterm_handler is not None
        installed_sigterm_handler(signal.SIGTERM, None)

    def has_descendants(_process_group_id: int, _leader_pid: int) -> bool | None:
        lifecycle.append("poll")
        return next(descendants)

    def killpg(_process_group_id: int, sent_signal: int) -> None:
        assert signal_mask.issuperset({signal.SIGINT, signal.SIGTERM})
        assert handlers[signal.SIGINT] == signal.default_int_handler
        assert handlers[signal.SIGTERM] != signal.SIG_IGN
        lifecycle.append(signal.Signals(sent_signal).name)

    def set_signal_handler(signal_number: int, handler: object) -> object:
        nonlocal installed_sigterm_handler
        previous = handlers[signal_number]
        handlers[signal_number] = handler
        if signal_number == signal.SIGTERM and callable(handler):
            installed_sigterm_handler = cast(
                Callable[[int, FrameType | None], None], handler
            )
        return previous

    def popen(_command: list[str], **_kwargs: object) -> Process:
        return Process()

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(
        runner, "wait_for_process_exit_without_reaping", wait_without_reaping
    )
    monkeypatch.setattr(runner, "process_group_has_live_descendants", has_descendants)
    monkeypatch.setattr(runner.os, "getpgrp", lambda: 999)
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.signal, "signal", set_signal_handler)
    monotonic_values: Iterator[float] = iter((0.0, 0.0))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(monotonic_values))

    with pytest.raises(Exception, match=str(signal.SIGTERM)) as exc_info:
        run_shard_process(["test_one"], isolated=True)

    assert type(exc_info.value).__name__ == "_ShardTermination"
    assert lifecycle == [
        "wait-without-reap",
        "poll",
        "SIGTERM",
        "poll",
        "wait/reap",
    ]
    assert handlers == {
        signal.SIGINT: signal.default_int_handler,
        signal.SIGTERM: signal.SIG_DFL,
    }
    assert signal_mask == set()


def _collect_stub(node_ids: list[str]) -> Callable[..., list[str]]:
    def collect(marker_expression: str = "e2e and not t2") -> list[str]:
        return [] if "browser_process_isolated" in marker_expression else node_ids

    return collect


def _shard_stub(status: int, junit: str | None = None) -> Callable[..., int]:
    def run_shard(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        if junit is not None:
            assert junit_path is not None
            junit_path.write_text(junit, encoding="utf-8")
        return status

    return run_shard


_VOID_CLASS = {"stimulus": "rerun", "precondition": "rerun", "memory": "setup"}


class _Void(NamedTuple):
    """One node's certified void, as the plugin reports it in JUnit."""

    node: str
    kind: str
    record: Path


def _testcase(node: str, body: str) -> str:
    module, name = node.split("::", 1)
    classname = module.removesuffix(".py").replace("/", ".")
    return f'<testcase classname="{classname}" name="{name}">{body}</testcase>'


def _void_testcase(void: _Void, *, signal: dict[str, object] | None = None) -> str:
    """The plugin's property on the failed testcase, as junitxml writes it."""
    signal = signal or {
        "class": _VOID_CLASS[void.kind],
        "kind": void.kind,
        "node": void.node,
        "record": str(void.record),
        "v": 1,
    }
    value = html.escape(json.dumps(signal), quote=True)
    return _testcase(
        void.node,
        f'<properties><property name="gate_void" value="{value}"/></properties>'
        f'<failure message="Failed: VOID_{void.kind.upper()} x">evidence</failure>',
    )


def _junit(cases: Sequence[str]) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite>'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def _void_shard_stub(
    voids: Sequence[_Void],
    *,
    reds: Sequence[str] = (),
    write_records: bool = True,
    executed: list[list[str]] | None = None,
) -> Callable[..., int]:
    """A shard as pytest runs it under ruling (3): red -> 1, only voids -> 98."""

    def run_shard(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        assert junit_path is not None
        if executed is not None:
            executed.append(node_ids)
        mine = [void for void in voids if void.node in node_ids]
        red = [node for node in reds if node in node_ids]
        if write_records:
            # The records are written by the tests while their shard runs.
            for void in mine:
                void.record.write_text(
                    json.dumps({"kind": void.kind, "node": void.node}), "utf-8"
                )
        cases = [_void_testcase(void) for void in mine] + [
            _testcase(node, '<failure message="AssertionError">red</failure>')
            for node in red
        ]
        junit_path.write_text(_junit(cases), encoding="utf-8")
        if red:
            return 1
        return runner.PYTEST_VOID_EXIT if mine else 0

    return run_shard


def _shards(monkeypatch: pytest.MonkeyPatch, shards: list[list[str]]) -> None:
    def plan(size: int) -> tuple[list[list[str]], frozenset[str]]:
        return shards, frozenset()

    monkeypatch.setattr(runner, "_plan", plan)
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "docker_daemon_is_up", lambda: True)


def _one_shard_each(monkeypatch: pytest.MonkeyPatch, nodes: list[str]) -> None:
    _shards(monkeypatch, [[node] for node in nodes])


_A = "tests/suites/e2e/test_audio.py::test_a"
_B = "tests/suites/e2e/test_audio.py::test_b"


def test_a_precondition_void_shard_returns_98_and_names_its_kind(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _one_shard_each(monkeypatch, [_A])
    void = _Void(_A, "precondition", tmp_path / "a.json")
    monkeypatch.setattr(runner, "run_shard_process", _void_shard_stub([void]))

    assert runner.run(2) == runner.VOID_STIMULUS_STATUS

    output = capsys.readouterr().out
    assert f"E2E shard 1/1: VOID, not failed — declared precondition: {_A}" in output
    assert "source-delivery witness" not in output


@pytest.mark.parametrize(
    ("offset_ns", "expected_status"), [(0, runner.VOID_STIMULUS_STATUS), (-1, 1)]
)
def test_shard_record_freshness_uses_the_file_clock_at_launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    offset_ns: int,
    expected_status: int,
) -> None:
    _one_shard_each(monkeypatch, [_A])
    launch_ns = 1_000_001_000_000
    file_clock_ns = launch_ns - 500_000 if sys.platform == "linux" else launch_ns
    monkeypatch.setattr(time, "time", lambda: launch_ns / 1_000_000_000)
    monkeypatch.setattr(time, "time_ns", lambda: launch_ns)

    def clock_gettime_ns(clock_id: int) -> int:
        return file_clock_ns if clock_id == 5 else launch_ns

    monkeypatch.setattr(
        time,
        "clock_gettime_ns",
        clock_gettime_ns,
    )
    void = _Void(_A, "precondition", tmp_path / "a.json")
    stub = _void_shard_stub([void])

    def shard(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        status = stub(node_ids, isolated=isolated, junit_path=junit_path)
        mtime_ns = file_clock_ns + offset_ns
        os.utime(void.record, ns=(mtime_ns, mtime_ns))
        return status

    monkeypatch.setattr(runner, "run_shard_process", shard)

    assert runner.run(2) == expected_status


def test_a_memory_void_stops_the_lane_as_a_setup_void_even_when_keeping_going(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _one_shard_each(monkeypatch, [_A, _B])
    executed: list[list[str]] = []
    void = _Void(_A, "memory", tmp_path / "a.json")
    monkeypatch.setattr(
        runner, "run_shard_process", _void_shard_stub([void], executed=executed)
    )

    assert runner.run(2, keep_going=True) == runner.VOID_MEMORY_STATUS
    assert executed == [[_A]]
    assert "VOID, not failed — declared memory: " in capsys.readouterr().out


def test_a_setup_void_beside_a_rerun_void_in_one_shard_asks_for_repair(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _shards(monkeypatch, [[_A, _B]])
    voids = [
        _Void(_A, "stimulus", tmp_path / "a.json"),
        _Void(_B, "memory", tmp_path / "b.json"),
    ]
    monkeypatch.setattr(runner, "run_shard_process", _void_shard_stub(voids))

    assert runner.run(2) == runner.VOID_MEMORY_STATUS


def test_keeping_going_past_a_void_still_lets_a_later_red_win(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """RED at 6c24a12 + R2: `max(1, 98)` made a red plus a void exit 98."""
    _one_shard_each(monkeypatch, [_A, _B])
    executed: list[list[str]] = []
    void = _Void(_A, "precondition", tmp_path / "a.json")
    monkeypatch.setattr(
        runner,
        "run_shard_process",
        _void_shard_stub([void], reds=[_B], executed=executed),
    )

    assert runner.run(2, keep_going=True) == 1
    assert executed == [[_A], [_B]]


def test_keeping_going_past_a_void_runs_the_rest_and_ends_void(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _one_shard_each(monkeypatch, [_A, _B])
    executed: list[list[str]] = []
    void = _Void(_A, "precondition", tmp_path / "a.json")
    monkeypatch.setattr(
        runner, "run_shard_process", _void_shard_stub([void], executed=executed)
    )

    assert runner.run(2, keep_going=True) == runner.VOID_STIMULUS_STATUS
    assert executed == [[_A], [_B]]
    assert "E2E shard 1/2: VOID, not failed — declared precondition: " in (
        capsys.readouterr().out
    )


def test_a_void_the_certifier_refused_reads_red(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """The plugin refused it (N1-N5), so pytest exits 1 and no property names it;
    its marker-headed message and its record do not make it a void."""
    _one_shard_each(monkeypatch, [_A])
    record = tmp_path / "a.json"

    def refused(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        assert junit_path is not None
        record.write_text(json.dumps({"kind": "stimulus", "node": _A}), "utf-8")
        failure = '<failure message="Failed: VOID_STIMULUS x">evidence</failure>'
        junit_path.write_text(_junit([_testcase(_A, failure)]), encoding="utf-8")
        return 1

    monkeypatch.setattr(runner, "run_shard_process", refused)

    assert runner.run(2) == 1
    assert "VOID" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "fault", ["unsigned failure", "record before the shard", "record of another node"]
)
def test_an_exit_98_the_runner_cannot_verify_reads_red(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fault: str,
) -> None:
    """Void = property, its record written during this shard for this node, exit 98."""
    _one_shard_each(monkeypatch, [_A])
    void = _Void(_A, "precondition", tmp_path / "a.json")
    stub = _void_shard_stub([void])

    def shard(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        status = stub(node_ids, isolated=isolated, junit_path=junit_path)
        assert junit_path is not None
        if fault == "unsigned failure":
            bare = _testcase(_B, '<failure message="AssertionError">red</failure>')
            junit_path.write_text(
                _junit([_void_testcase(void), bare]), encoding="utf-8"
            )
        elif fault == "record before the shard":
            os.utime(void.record, (time.time() - 3_600, time.time() - 3_600))
        else:
            void.record.write_text(
                json.dumps({"kind": "precondition", "node": _B}), "utf-8"
            )
        return status

    monkeypatch.setattr(runner, "run_shard_process", shard)

    assert runner.run(2) == 1
    output = capsys.readouterr().out
    assert "VOID, not failed" not in output
    assert "E2E shard 1/1: FAILED (exit 98" in output


_CONTROL = (
    "tests/suites/e2e/test_a_declared_void_reaches_the_shard_runner.py"
    "::test_a_declared_precondition_void_ends_its_shard_void"
)


def test_the_lane_never_runs_a_void_control(monkeypatch: pytest.MonkeyPatch) -> None:
    """A forced void in the lane would make every gate VOID."""
    executed: list[list[str]] = []
    _shards(monkeypatch, [[_A, _CONTROL], [_B]])
    monkeypatch.setattr(
        runner, "run_shard_process", _void_shard_stub([], executed=executed)
    )

    assert runner.run(2) == 0
    assert executed == [[_A], [_B]]


def test_a_named_node_runs_alone_in_its_own_shard_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[list[str]] = []
    _shards(monkeypatch, [[_A, _CONTROL], [_B]])
    monkeypatch.setattr(
        runner, "run_shard_process", _void_shard_stub([], executed=executed)
    )

    assert runner.run(2, only=[_CONTROL]) == 0
    assert executed == [[_CONTROL]]


def test_naming_a_node_the_lane_did_not_collect_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _shards(monkeypatch, [[_A]])

    with pytest.raises(ValueError, match="not collected"):
        runner.run(2, only=[_B])


def test_every_registered_control_file_exists() -> None:
    repo = Path(__file__).resolve().parents[3]
    assert runner.CONTROL_FILES
    assert all((repo / path).is_file() for path in runner.CONTROL_FILES)


def test_a_shard_whose_failures_are_all_void_stimulus_returns_98(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    nodes = [
        "tests/suites/e2e/test_audio.py::test_first",
        "tests/suites/e2e/test_audio.py::test_second",
    ]
    voids = [
        _Void(node, "stimulus", tmp_path / f"{index}.json")
        for index, node in enumerate(nodes)
    ]
    monkeypatch.setattr(runner, "_collect", _collect_stub(nodes))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", _void_shard_stub(voids))
    monkeypatch.setattr(runner, "docker_daemon_is_up", lambda: True)

    assert runner.run(2) == runner.VOID_STIMULUS_STATUS

    output = capsys.readouterr().out
    assert "VOID, not failed" in output
    assert "stimulus did not reach the app (source-delivery witness)" in output
    assert "VOID, not failed — declared stimulus: " in output
    assert all(node in output for node in nodes)


def test_a_shard_with_a_void_and_an_ordinary_failure_keeps_its_status(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    junit = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite tests="2" failures="2">
  <testcase classname="tests.suites.e2e.test_audio" name="test_void">
    <failure message="Failed: VOID_STIMULUS test_void">VOID_STIMULUS evidence</failure>
  </testcase>
  <testcase classname="tests.suites.e2e.test_audio" name="test_red">
    <failure message="AssertionError">ordinary product failure</failure>
  </testcase>
</testsuite></testsuites>"""
    nodes = [
        "tests/suites/e2e/test_audio.py::test_void",
        "tests/suites/e2e/test_audio.py::test_red",
    ]
    monkeypatch.setattr(runner, "_collect", _collect_stub(nodes))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(7, junit))
    monkeypatch.setattr(runner, "docker_daemon_is_up", lambda: True)

    assert runner.run(2) == 7
    assert "VOID, not failed" not in capsys.readouterr().out


def test_a_red_whose_traceback_quotes_the_void_marker_is_not_a_void(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Only the failure's own message can declare a void, never its traceback."""
    junit = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite tests="1" failures="1">
  <testcase classname="tests.suites.e2e.test_audio" name="test_red">
    <failure message="_GateAssertionFailure: AC-1 binding failed">
      if kind == "upstream_loss": declare_void_stimulus(_VOID_STIMULUS_DIR)
    </failure>
  </testcase>
</testsuite></testsuites>"""
    nodes = ["tests/suites/e2e/test_audio.py::test_red"]
    monkeypatch.setattr(runner, "_collect", _collect_stub(nodes))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(1, junit))
    monkeypatch.setattr(runner, "docker_daemon_is_up", lambda: True)

    assert runner.run(2) == 1
    assert "VOID, not failed" not in capsys.readouterr().out


def test_a_void_message_without_its_durable_record_is_not_a_void(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """A void is declared by its certified signal and the record it names, not by text."""
    node = "tests/suites/e2e/test_audio.py::test_first"
    void = _Void(node, "stimulus", tmp_path / "never-written.json")
    monkeypatch.setattr(runner, "_collect", _collect_stub([node]))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(
        runner, "run_shard_process", _void_shard_stub([void], write_records=False)
    )
    monkeypatch.setattr(runner, "docker_daemon_is_up", lambda: True)

    assert runner.run(2) == 1
    assert "VOID, not failed" not in capsys.readouterr().out


def test_a_shard_that_fails_with_the_daemon_gone_is_void_not_failed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dead machine must not be reported as a red.

    The whole point of the distinction: `keep_going` is irrelevant here, and so
    is the shard's own exit code. Neither says anything once the servers were
    killed by something other than the code under test.
    """
    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_a", "test_b"]))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(2))
    monkeypatch.setattr(runner, "docker_daemon_is_up", lambda: False)

    assert runner.run(1, keep_going=True) == runner.VOID_INFRASTRUCTURE_STATUS

    output = capsys.readouterr().out
    assert "VOID, not failed" in output
    assert "Nothing here is evidence about the product" in output


def test_a_shard_that_fails_with_the_daemon_alive_is_still_a_red(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The guard must not swallow real failures: it only fires on a dead daemon."""
    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_a"]))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(2))
    monkeypatch.setattr(runner, "docker_daemon_is_up", lambda: True)

    assert runner.run(1) == 2
    assert "VOID" not in capsys.readouterr().out


def test_a_pytest_deadline_stays_red_even_if_the_daemon_is_down(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _one_shard_each(monkeypatch, ["test_a"])
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(124))
    monkeypatch.setattr(runner, "docker_daemon_is_up", lambda: False)

    assert runner.run(1, keep_going=True) == 124
    assert "E2E shard 1/1: FAILED (pytest deadline)" in capsys.readouterr().out


def test_a_passing_lane_never_probes_the_daemon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The probe is a subprocess; it belongs only on a path that already failed."""
    probes = 0

    def probe() -> bool:
        nonlocal probes
        probes += 1
        return True

    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_a"]))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(0))
    monkeypatch.setattr(runner, "docker_daemon_is_up", probe)

    assert runner.run(1) == 0
    assert probes == 0


def test_an_unreachable_daemon_reads_as_down_rather_than_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probe that cannot even launch is the strongest evidence the daemon is gone.

    `docker info` against a missing socket exits non-zero, but a missing `docker`
    binary or a hung daemon raises instead, and an exception here would replace
    the void verdict with a crash inside the reporting path.
    """

    def explode(*_: object, **__: object) -> subprocess.CompletedProcess[bytes]:
        raise OSError("no such file or directory: docker")

    monkeypatch.setattr(runner.subprocess, "run", explode)
    assert runner.docker_daemon_is_up() is False

    def hang(*_: object, **__: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(cmd="docker", timeout=10.0)

    monkeypatch.setattr(runner.subprocess, "run", hang)
    assert runner.docker_daemon_is_up() is False


def test_the_shard_runner_reads_what_the_void_plugin_emits() -> None:
    """The script spells the property, the exit and the classes itself; they must
    stay the ones `tests.utils.gate_void` emits, for every kind it declares."""
    from tests.utils.gate_void import GATE_VOID_ATTR, KIND_RULES, VOID_EXIT_STATUS

    assert runner.GATE_VOID_PROPERTY == GATE_VOID_ATTR
    assert runner.PYTEST_VOID_EXIT == VOID_EXIT_STATUS
    assert {rule.void_class for rule in KIND_RULES.values()} <= set(
        runner.VOID_CLASS_STATUS
    )
    assert dict(runner.VOID_CLASS_STATUS) == {
        "rerun": runner.VOID_STIMULUS_STATUS,
        "setup": runner.VOID_MEMORY_STATUS,
    }


# --- Spec C2 S0: one production stack per shard, `:8000` on the gate profile,
# --- and a memory record per shard (H1, H2, H8).

_RV = "real_voice_server"
_SF = "supervised_fault_server"


def test_two_production_kinds_never_share_a_shard() -> None:
    """H1: session-scoped servers live until their shard ends, so a kind change cuts.

    Mutation: drop the kind cut in `_build_lane_shards` -> the first shard holds
    both stacks and this reds.
    """
    node_ids = ["test_rv_a", "test_plain", "test_sf", "test_rv_b"]
    kinds = {"test_rv_a": {_RV}, "test_sf": {_SF}, "test_rv_b": {_RV}}

    shards = build_shards(node_ids, 6, production_kinds=kinds)

    for shard in shards:
        shard_kinds = {kind for node in shard for kind in kinds.get(node, ())}
        assert len(shard_kinds) <= 1, f"shard holds two production stacks: {shard}"
    assert shards == [["test_rv_a"], ["test_plain"], ["test_sf"], ["test_rv_b"]]


def test_the_kind_cut_keeps_collection_order_and_the_size_bound() -> None:
    """Cutting never reorders: order-dependence is cumulative, so order is evidence."""
    node_ids = [f"test_rv_{index}" for index in range(7)] + ["test_plain", "test_sf"]
    kinds = {node: {_RV} for node in node_ids[:7]} | {"test_sf": {_SF}}

    shards = build_shards(node_ids, 6, production_kinds=kinds)

    assert [node for shard in shards for node in shard] == node_ids
    assert [len(shard) for shard in shards] == [6, 1, 1, 1]


def test_a_test_mode_server_never_outlives_its_turn_beside_a_production_stack() -> None:
    """A node of no kind brings the test-mode server, which then lives to the shard's end.

    Mutation: let a kindless node join the open shard -> this reds.
    """
    node_ids = [
        "test_plain_a",
        "test_rv_a",
        "test_rv_b",
        "test_plain_b",
        "test_plain_c",
    ]
    kinds = {"test_rv_a": {_RV}, "test_rv_b": {_RV}}

    shards = build_shards(node_ids, 6, production_kinds=kinds)

    assert shards == [
        ["test_plain_a"],
        ["test_rv_a", "test_rv_b"],
        ["test_plain_b", "test_plain_c"],
    ]


def test_a_node_that_starts_two_production_servers_is_refused() -> None:
    with pytest.raises(ValueError, match="two production servers"):
        build_shards(["test_both"], 6, production_kinds={"test_both": {_RV, _SF}})


def test_the_kind_report_round_trips_from_collection_to_the_plan() -> None:
    """The conftest prints what the runner parses; the closure carries `voice_page`'s kind."""
    from tests.utils.production_lanes import kind_report_lines

    items = [
        ("tests/suites/e2e/test_a.py::test_push", ["voice_page", "real_voice_server"]),
        ("tests/suites/e2e/test_b.py::test_plain", ["page", "e2e_server"]),
        ("tests/suites/e2e/test_c.py::test_dump", ["supervised_fault_server"]),
    ]
    node_ids = [node for node, _ in items]
    output = "\n".join([*kind_report_lines(items), *node_ids, "", "3 tests collected"])

    assert parse_collected_node_ids(output) == node_ids
    assert parse_production_kinds(output, node_ids) == {
        "tests/suites/e2e/test_a.py::test_push": frozenset({_RV}),
        "tests/suites/e2e/test_c.py::test_dump": frozenset({_SF}),
    }


def test_a_collection_without_a_complete_kind_report_is_refused() -> None:
    """Fail closed: no report means no evidence that the plan keeps stacks apart."""
    node_ids = ["tests/suites/e2e/test_a.py::test_one"]
    with pytest.raises(ValueError, match="did not report"):
        parse_production_kinds("tests/suites/e2e/test_a.py::test_one\n", node_ids)
    with pytest.raises(ValueError, match="did not report"):
        parse_production_kinds("E2E_PRODUCTION_SERVERS items=2\n", node_ids)


def test_the_runner_spells_the_kind_report_the_collection_prints() -> None:
    """The script spells the report itself; it must stay the one the conftest prints."""
    from tests.utils import production_lanes

    assert runner.KIND_REPORT_ENV == production_lanes.KIND_REPORT_ENV
    assert runner.KIND_REPORT_HEADER == production_lanes.KIND_REPORT_HEADER
    assert runner.KIND_REPORT_LINE == production_lanes.KIND_REPORT_LINE


def test_lane_worker_counts_follow_the_spec() -> None:
    """H4: two workers where a carrier needs two, one everywhere else until C3.

    Mutation: `real_voice_server` on one worker -> RED.
    """
    from tests.utils.production_lanes import LANE_VOICE_WORKERS

    assert dict(LANE_VOICE_WORKERS) == {
        _RV: 2,
        _SF: 2,
        "queued_voice_fault_server": 2,
        "due_time_fault_server": 2,
        "exact_audio_server": 1,
        "native_capture_diagnostic_server": 1,
        "lifecycle_fault_server": 2,
        "production_cold_server": 1,
    }


# --- Spec C2 S5: `lifecycle_fault_server` is a production kind of its own (H5).

_LF = "lifecycle_fault_server"


def test_the_lifecycle_fault_server_is_kept_alone_in_its_shard() -> None:
    """H1 + H5: its own stack, cut from every other production kind.

    Its carriers reach it through its push page, so the kind must come from the
    fixture closure. Mutation: leave the kind out of the registry -> its nodes
    ride in the real-voice and supervised-fault shards -> RED.
    """
    from tests.utils.production_lanes import kind_report_lines

    rv, lf_page, plain, sf, lf = (
        f"tests/suites/e2e/test_{name}.py::test_it"
        for name in ("rv", "lf_page", "plain", "sf", "lf")
    )
    items = [
        (rv, ["voice_page", "voice_ctx", "real_voice_server"]),
        (lf_page, ["lifecycle_fault_page", "voice_ctx", _LF]),
        (plain, ["page", "e2e_server"]),
        (sf, ["supervised_fault_server"]),
        (lf, [_LF, "lifecycle_fault_server_log_path"]),
    ]
    node_ids = [node for node, _ in items]
    output = "\n".join([*kind_report_lines(items), *node_ids, "", "5 tests collected"])

    kinds = parse_production_kinds(output, node_ids)
    shards = build_shards(node_ids, 6, production_kinds=kinds)

    assert kinds == {
        rv: frozenset({_RV}),
        lf_page: frozenset({_LF}),
        sf: frozenset({_SF}),
        lf: frozenset({_LF}),
    }
    for shard in shards:
        shard_kinds = {kind for node in shard for kind in kinds.get(node, ())}
        assert len(shard_kinds) <= 1, f"shard holds two production stacks: {shard}"
    assert shards == [[rv], [lf_page], [plain], [sf], [lf]]


def test_the_production_cold_server_is_never_in_a_shard_with_another_stack() -> None:
    """H1 + C2 S12: the function-scoped cold stack is cut from every session stack.

    A session-scoped stack lives to its shard's end, so a cold carrier sharing its
    shard would start a second real-model stack beside it. Mutation: leave the kind
    out of the registry -> the cold node rides in the real-voice shard -> RED.
    """
    from tests.utils.production_lanes import kind_report_lines

    rv, cold, plain = (
        f"tests/suites/e2e/test_{name}.py::test_it" for name in ("rv", "cold", "plain")
    )
    items = [
        (rv, ["voice_page", "voice_ctx", "real_voice_server"]),
        (cold, ["speaking_page", "production_cold_server"]),
        (plain, ["page", "e2e_server"]),
    ]
    node_ids = [node for node, _ in items]
    output = "\n".join([*kind_report_lines(items), *node_ids, "", "3 tests collected"])

    kinds = parse_production_kinds(output, node_ids)
    shards = build_shards(node_ids, 6, production_kinds=kinds)

    assert kinds == {
        rv: frozenset({_RV}),
        cold: frozenset({"production_cold_server"}),
    }
    assert shards == [[rv], [cold], [plain]]


def test_the_lifecycle_fault_server_runs_two_conversation_workers() -> None:
    """H4/H5: its carriers place two conversations on distinct workers.

    Mutation: one worker -> RED.
    """
    from tests.utils.production_lanes import LANE_VOICE_WORKERS

    assert LANE_VOICE_WORKERS[_LF] == 2


def test_run_cuts_shards_where_the_collected_kind_changes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    executed: list[list[str]] = []

    def run_shard(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        executed.append(node_ids)
        return 0

    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_rv", "test_sf"]))
    monkeypatch.setattr(
        runner,
        "_collected_production_kinds",
        {"test_rv": frozenset({_RV}), "test_sf": frozenset({_SF})},
    )
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", run_shard)

    assert runner.run(6) == 0

    assert executed == [["test_rv"], ["test_sf"]]
    output = capsys.readouterr().out
    assert f"E2E shard 1/2: 1 tests [{_RV}]" in output
    assert f"E2E shard 2/2: 1 tests [{_SF}]" in output


class _Healthy:
    status = 200

    def __enter__(self) -> _Healthy:
        return self

    def __exit__(self, *_: object) -> None:
        return None


def test_port_8000_runs_test_mode_during_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H2: the runner reads only `/health`, so `:8000` runs test mode on one worker.

    RED at HEAD: every epoch is a bare `restart`, which keeps the production
    `:8000` and its models. Mutation: drop the gate-profile `up` -> RED.
    """
    commands: list[list[str]] = []
    overlays: list[object] = []

    def run(
        command: list[str], *, check: bool, **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        assert check is False
        commands.append(list(command))
        if "up" in command and "-f" in command:
            files = [
                command[index + 1] for index, arg in enumerate(command) if arg == "-f"
            ]
            overlays.append(json.loads(Path(files[-1]).read_text(encoding="utf-8")))
        return subprocess.CompletedProcess(command, 0)

    def urlopen(url: str, timeout: float) -> _Healthy:
        assert url == "http://127.0.0.1:8000/health"
        return _Healthy()

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner.urllib.request, "urlopen", urlopen)
    nodes = ["test_a[firefox]", "test_b[firefox]"]
    monkeypatch.setattr(runner, "_collect", _collect_stub(nodes))
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(0))

    assert runner.run(1) == 0

    compose = Path(runner.__file__).resolve().parents[2] / "compose.yaml"
    gate_profile = ["docker", "compose", "-f", str(compose), "-f"]
    converge = [command for command in commands if "up" in command and "-f" in command]
    restarts = [command for command in commands if "restart" in command]
    assert len(converge) == len(restarts) == 2, "every epoch converges, then restarts"
    for command in converge:
        assert command[:5] == gate_profile
        assert command[-5:] == ["up", "-d", "--no-build", "--no-deps", "therapy"]
    assert restarts[0] == ["docker", "compose", "restart", "therapy"]
    assert commands.index(converge[0]) < commands.index(restarts[0])
    overlay = cast(dict[str, dict[str, dict[str, dict[str, str]]]], overlays[0])
    environment = overlay["services"]["therapy"]["environment"]
    assert environment == dict(runner.GATE_RUNTIME_ENV)
    assert environment["THERAPY_TEST_MODE"] == "1"
    assert environment["THERAPY_VOICE_WORKERS"] == "1"
    assert not environment["THERAPY_DATA_DIR"].startswith("/data")


def test_every_epoch_recreates_the_relay_after_clearing_its_old_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relay that crashed on stop cannot wedge the next epoch.

    coturn can die on SIGTERM (exit 139); under OrbStack a container that dies
    inside `restart` leaves its endpoint registered, and every later start of
    it fails with "endpoint … already exists". RED at HEAD: the epoch restarts
    `turn` in place. Mutation: skip the force-disconnect -> RED.
    """
    commands: list[list[str]] = []

    def run(
        command: list[str], *, check: bool, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert check is False
        commands.append(list(command))
        stdout = ""
        if command[:3] == ["docker", "compose", "ps"]:
            stdout = "therapy-turn-1\n"
        elif command[:2] == ["docker", "inspect"]:
            stdout = "therapy_default\n"
        return subprocess.CompletedProcess(command, 0, stdout=stdout)

    def urlopen(url: str, timeout: float) -> _Healthy:
        return _Healthy()

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_a"]))
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(0))

    assert runner.run(1) == 0

    restarts = [command for command in commands if "restart" in command]
    assert restarts
    assert all("turn" not in command for command in restarts)
    removal = ["docker", "compose", "rm", "--stop", "--force", "turn"]
    disconnect = [
        "docker",
        "network",
        "disconnect",
        "--force",
        "therapy_default",
        "therapy-turn-1",
    ]
    recreate = ["docker", "compose", "up", "-d", "--no-build", "--no-deps", "turn"]
    assert removal in commands
    assert disconnect in commands
    assert recreate in commands
    assert (
        commands.index(removal) < commands.index(disconnect) < commands.index(recreate)
    )


def test_a_gate_profile_that_cannot_be_applied_stops_before_the_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []

    def run(command: list[str], *, check: bool) -> subprocess.CompletedProcess[bytes]:
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 17 if "up" in command else 0)

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_a"]))

    assert runner.run(1) == 17
    assert not any("restart" in command for command in commands)


def _shard_record(peak: int | None, limit: int | None) -> dict[str, object]:
    return {
        "schema_version": 1,
        "cgroup": {"memory_peak": peak, "memory_max": limit, "swap_current": 1_000_000},
        "servers": [{"container_pss_swap_bytes": 3_800_000_000}],
        "production_kinds_started": [_RV],
    }


@pytest.mark.parametrize(
    ("peak", "limit", "verdict"),
    [
        (5_368_709_120, 5_368_709_120, "VOID"),
        (5_368_709_121, 5_368_709_120, "VOID"),
        (5_368_709_119, 5_368_709_120, "VALID"),
        (4_000_000_000, None, "VALID"),
        (None, 5_368_709_120, "UNMEASURED"),
    ],
)
def test_a_shard_whose_memory_peak_reaches_the_cap_is_void(
    peak: int | None, limit: int | None, verdict: str
) -> None:
    """H8: a peak AT the cap already means reclaim and swap under the shard.

    Mutation: `peak > limit` instead of `>=` -> the at-the-cap case reds.
    """
    memory = classify_shard_memory(_shard_record(peak, limit))

    assert memory.verdict == verdict
    assert memory.pss_swap_max_bytes == 3_800_000_000
    assert memory.production_kinds == (_RV,)


def test_a_missing_or_malformed_record_is_unmeasured_never_valid() -> None:
    assert classify_shard_memory(None).verdict == "UNMEASURED"
    assert classify_shard_memory({"cgroup": "5 GiB"}).verdict == "UNMEASURED"


@pytest.mark.parametrize(
    ("pss_swap", "peak", "verdict"),
    [
        (4_600_000_001, 4_000_000_000, "VOID"),
        (4_600_000_001, None, "VOID"),
        (4_600_000_000, 4_000_000_000, "VALID"),
    ],
)
def test_a_shard_whose_stack_outgrew_the_pss_ceiling_is_void(
    pss_swap: int, peak: int | None, verdict: str
) -> None:
    """H8 from C2 S1: summed Pss+SwapPss at most 4.6 GB, peak or no peak.

    Mutation: drop the ceiling check -> the over-ceiling shard reads VALID -> RED.
    """
    record = _shard_record(peak, 5_368_709_120)
    record["servers"] = [{"container_pss_swap_bytes": pss_swap}]

    memory = classify_shard_memory(record)

    assert memory.verdict == verdict
    assert memory.pss_swap_max_bytes == pss_swap


def test_a_shard_whose_memory_is_void_voids_the_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """H8 gates from C2 S1 on: a VOID shard ends the run VOID, passing or not.

    Mutation: the runner ignores the verdict -> `run` returns 0 -> RED.
    """

    def run_shard(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        assert junit_path is not None
        record = _shard_record(5_368_709_120, 5_368_709_120)
        record["production_kinds_started"] = [_RV, _SF]
        junit_path.with_name(runner.SHARD_RECORD_NAME).write_text(
            json.dumps(record), encoding="utf-8"
        )
        return 0

    ledger_dir = tmp_path / "shard-memory"
    monkeypatch.setattr(runner, "_SHARD_MEMORY_DIR", ledger_dir)
    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_rv"]))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", run_shard)

    assert runner.run(6) == runner.VOID_MEMORY_STATUS

    output = capsys.readouterr().out
    assert "E2E shard 1/1: memory peak=5.37GB max=5.37GB" in output
    assert "-> VOID H1 BREACH" in output
    assert "E2E shard 1/1: VOID, not judged" in output
    assert "E2E memory: 1/1 shards measured, worst peak 5.37GB, 1 VOID" in output
    (ledger,) = ledger_dir.glob("*.jsonl")
    entry = cast(dict[str, object], json.loads(ledger.read_text(encoding="utf-8")))
    assert entry["verdict"] == "VOID"
    assert entry["node_ids"] == ["test_rv"]


def test_every_shard_command_names_its_memory_record_beside_its_junit(
    tmp_path: Path,
) -> None:
    junit = tmp_path / "pytest.xml"

    command, environment = build_shard_command(
        ["test_a"], isolated=False, junit_path=junit
    )

    assert f"--e2e-shard-record={tmp_path / runner.SHARD_RECORD_NAME}" in command
    assert command[-1] == "test_a"
    assert environment is None


_SHIPPED_RESTORE = [
    "docker",
    "compose",
    "-f",
    str(Path(runner.__file__).resolve().parents[2] / "compose.yaml"),
    "up",
    "-d",
    "--no-build",
    "therapy",
]


@pytest.mark.parametrize("ending", ["passed", "failed", "sigterm", "interrupt"])
def test_the_runner_puts_port_8000_back_on_the_shipped_profile_however_it_ends(
    monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """RED at HEAD: `:8000` stayed on the gate profile until `make up`, which builds.

    The restore is `compose.yaml` alone and `--no-build`: the image the lane ran
    against, never a rebuild on a disk that may be full. Mutation: drop the
    restore -> RED.
    """
    commands: list[list[str]] = []
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def run_command(
        command: list[str], *, check: bool
    ) -> subprocess.CompletedProcess[bytes]:
        assert check is False
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 0)

    handlers: list[object] = []

    def lane(_size: int, keep_going: bool = False) -> int:
        handlers.append(signal.getsignal(signal.SIGTERM))
        assert runner._converge_gate_runtime() == 0  # pyright: ignore[reportPrivateUsage]
        if ending == "sigterm":
            request_shard_termination(signal.SIGTERM)
        if ending == "interrupt":
            raise KeyboardInterrupt
        return 0 if ending == "passed" else 1

    monkeypatch.setattr(runner.subprocess, "run", run_command)
    monkeypatch.setattr(runner, "run", lane)

    if ending == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            runner.main([])
    else:
        expected = {"passed": 0, "failed": 1, "sigterm": 128 + signal.SIGTERM}
        assert runner.main([]) == expected[ending]

    assert len(commands) == 2, "the gate profile, then the shipped one"
    assert commands[-1] == _SHIPPED_RESTORE
    # SIGTERM anywhere in the lane, not only inside a shard, reaches the restore.
    assert handlers == [runner._raise_shard_termination]  # pyright: ignore[reportPrivateUsage]
    assert signal.getsignal(signal.SIGTERM) == previous_sigterm


def test_a_runner_that_never_moved_port_8000_does_not_touch_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--plan`, or a lane refused before its first restart, leaves `:8000` alone."""
    commands: list[list[str]] = []

    def run_command(
        command: list[str], *, check: bool
    ) -> subprocess.CompletedProcess[bytes]:
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner.subprocess, "run", run_command)
    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_a[firefox]"]))

    def red_lane(_size: int, keep_going: bool = False) -> int:
        return 1

    assert runner.main(["--plan"]) == 0
    monkeypatch.setattr(runner, "run", red_lane)
    assert runner.main([]) == 1

    assert commands == []


def test_a_full_host_volume_refuses_the_lane_before_it_touches_the_runtime(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """RED at HEAD: the lane started on a full disk, and its evidence filled it.

    Mutation: drop the start check -> RED.
    """
    disk = _Disk(19.9)
    restarts: list[int] = []

    def restart() -> int:
        restarts.append(1)
        return 0

    def collect(marker_expression: str = "e2e and not t2") -> list[str]:
        pytest.fail("a refused lane collects nothing")

    monkeypatch.setattr(shutil, "disk_usage", disk)
    monkeypatch.setattr(runner, "_restart_runtime", restart)
    monkeypatch.setattr(runner, "_collect", collect)

    status = runner.run(1)

    assert status != 0
    assert restarts == []
    output = capsys.readouterr().out
    assert "VOID_SETUP" in output
    assert "19.9 GiB" in output
    assert "20.0 GiB" in output
    assert "THERAPY_E2E_MIN_FREE_GB" in output
    assert status == runner.VOID_DISK_STATUS
    assert disk.asked == [str(Path(runner.__file__).resolve().parents[2])]


def test_the_floor_is_the_owners_to_move(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "disk_usage", _Disk(19.9))
    monkeypatch.setenv("THERAPY_E2E_MIN_FREE_GB", "5")
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_a[firefox]"]))
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(0))

    assert runner.run(1) == 0


def test_a_host_volume_that_fills_mid_lane_stops_before_the_next_shard(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """RED at HEAD: every shard ran whatever the disk held.

    Mutation: drop the between-shard check -> RED.
    """
    disk = _Disk(100)
    executed: list[list[str]] = []
    restarts: list[int] = []

    def run_shard(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        executed.append(node_ids)
        disk.free_gib = 12  # the shard's evidence filled the volume
        return 0

    def restart() -> int:
        restarts.append(1)
        return 0

    monkeypatch.setattr(shutil, "disk_usage", disk)
    monkeypatch.setattr(runner, "_restart_runtime", restart)
    nodes = ["test_a[firefox]", "test_b[firefox]", "test_c[firefox]"]
    monkeypatch.setattr(runner, "_collect", _collect_stub(nodes))
    monkeypatch.setattr(runner, "run_shard_process", run_shard)

    status = runner.run(1, keep_going=True)

    assert executed == [["test_a[firefox]"]]
    assert restarts == [1], "no restart for a shard that will not run"
    assert status == runner.VOID_DISK_STATUS
    assert "E2E shard 1/3: VOID" in capsys.readouterr().out


def test_a_red_found_before_the_disk_filled_is_still_reported_red(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unfinished lane with a red in it is a red, not a void."""
    disk = _Disk(100)
    executed: list[list[str]] = []

    def red_shard(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        executed.append(node_ids)
        disk.free_gib = 12
        return 1

    monkeypatch.setattr(shutil, "disk_usage", disk)
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    nodes = ["test_a[firefox]", "test_b[firefox]"]
    monkeypatch.setattr(runner, "_collect", _collect_stub(nodes))
    monkeypatch.setattr(runner, "run_shard_process", red_shard)
    monkeypatch.setattr(runner, "docker_daemon_is_up", lambda: True)

    assert runner.run(1, keep_going=True) == 1
    assert executed == [["test_a[firefox]"]]


@pytest.mark.parametrize("void", ["memory", "stimulus", "daemon"])
def test_a_red_found_before_a_void_shard_is_still_reported_red(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, void: str
) -> None:
    """A valid red wins over any later void, as it does on the disk path.

    RED at HEAD: under `--keep-going` a later void shard returned its own status,
    so the lane's exit hid the red that shard 1 had already found.
    Mutation: return the bare void status at any one of the three -> its case RED.
    """
    executed: list[list[str]] = []

    def run_shard(
        node_ids: list[str], *, isolated: bool, junit_path: Path | None = None
    ) -> int:
        executed.append(node_ids)
        if len(executed) == 1:
            return 1
        if void == "memory":
            assert junit_path is not None
            record = _shard_record(5_368_709_120, 5_368_709_120)
            junit_path.with_name(runner.SHARD_RECORD_NAME).write_text(
                json.dumps(record), encoding="utf-8"
            )
            return 0
        return runner.PYTEST_VOID_EXIT if void == "stimulus" else 2

    def void_stimulus(
        junit_path: Path, shard: Sequence[str], started_at_ns: int
    ) -> list[runner.DeclaredVoid] | None:
        if void == "stimulus" and len(executed) == 2:
            return [runner.DeclaredVoid(node, "stimulus", "rerun") for node in shard]
        return None

    monkeypatch.setattr(runner, "_SHARD_MEMORY_DIR", tmp_path / "shard-memory")
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    nodes = ["test_a[firefox]", "test_b[firefox]"]
    monkeypatch.setattr(runner, "_collect", _collect_stub(nodes))
    monkeypatch.setattr(runner, "run_shard_process", run_shard)
    monkeypatch.setattr(runner, "_certified_voids", void_stimulus)
    monkeypatch.setattr(
        runner, "docker_daemon_is_up", lambda: len(executed) == 1 or void != "daemon"
    )

    assert runner.run(1, keep_going=True) == 1
    assert executed == [["test_a[firefox]"], ["test_b[firefox]"]]


def test_the_runner_prints_what_old_evidence_would_free_before_the_lane(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """A dry run only: the lane deletes nothing, and says what `--apply` would.

    Mutation: drop the report from `main` -> RED.
    """
    evidence = runner.prune_e2e_evidence.E2E_TMP
    (evidence / "real-voice-old").mkdir()
    (evidence / "real-voice-old" / "server.log").write_text("x" * 9000, "utf-8")
    month_ago = time.time() - 30 * 86_400
    for path in (
        evidence / "real-voice-old" / "server.log",
        evidence / "real-voice-old",
    ):
        os.utime(path, (month_ago, month_ago))

    def green_lane(_size: int, keep_going: bool = False) -> int:
        return 0

    monkeypatch.setattr(runner, "run", green_lane)

    assert runner.main([]) == 0

    output = capsys.readouterr().out
    assert "E2E evidence: 1 .e2e-tmp entries" in output
    assert "reclaimable" in output
    assert "--apply" in output
    assert (evidence / "real-voice-old" / "server.log").is_file()


@pytest.mark.parametrize(("free_gib", "pruned"), [(29.9, True), (30.0, False)])
def test_a_crowded_volume_prunes_old_uncited_evidence_before_the_lane(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    free_gib: float,
    pruned: bool,
) -> None:
    """Within 10 GiB of the floor the start-of-run prune applies; otherwise it lists.

    Young evidence stays either way. Mutation: never apply -> RED.
    """
    evidence = runner.prune_e2e_evidence.E2E_TMP
    for name in ("real-voice-old", "real-voice-young"):
        (evidence / name).mkdir()
        (evidence / name / "server.log").write_text("x" * 9000, "utf-8")
    month_ago = time.time() - 30 * 86_400
    for path in (
        evidence / "real-voice-old" / "server.log",
        evidence / "real-voice-old",
    ):
        os.utime(path, (month_ago, month_ago))
    monkeypatch.setattr(shutil, "disk_usage", _Disk(free_gib))

    def green_lane(_size: int, keep_going: bool = False) -> int:
        return 0

    monkeypatch.setattr(runner, "run", green_lane)

    assert runner.main([]) == 0

    assert (evidence / "real-voice-old").exists() is not pruned
    assert (evidence / "real-voice-young" / "server.log").is_file()
    output = capsys.readouterr().out
    assert ("E2E evidence: pruned 1 .e2e-tmp entries" in output) is pruned


def test_a_container_clock_past_the_bound_voids_the_lane_before_any_shard(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Measured: a 4.45 s skew read as an AC-8b product red (delta_ms -2983).

    Server timestamps and browser receipts are compared across that gap, so a run
    under it says nothing. Mutation: read the skew and go on -> a shard runs -> RED.
    """
    ran: list[list[str]] = []

    def shard(nodes: Sequence[str], **_kwargs: object) -> int:
        ran.append(list(nodes))
        return 0

    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_a"]))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", shard)
    monkeypatch.setattr(runner, "container_clock_skew_s", lambda: 4.45)

    assert runner.run(1, keep_going=True) == runner.VOID_INFRASTRUCTURE_STATUS

    assert ran == []
    assert "VOID_INFRASTRUCTURE" in capsys.readouterr().out


def test_a_clock_that_cannot_be_read_voids_the_lane_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown is not fine. Mutation: treat None as no skew -> a shard runs -> RED."""
    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_a"]))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(0))
    monkeypatch.setattr(runner, "container_clock_skew_s", lambda: None)

    assert runner.run(1) == runner.VOID_INFRASTRUCTURE_STATUS


def test_a_clock_that_drifts_between_shards_voids_the_rest_of_the_lane(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Audit F17: read once, a lane hours long compared timestamps on a clock nobody
    looked at again. A red already found stands. Mutation: check at the start only ->
    the second shard runs under the skew -> RED."""
    ran: list[list[str]] = []
    skews = iter([0.0, 4.45])

    def shard(nodes: Sequence[str], **_kwargs: object) -> int:
        ran.append(list(nodes))
        return 0

    def plan(_size: int) -> tuple[list[list[str]], frozenset[str]]:
        return [["test_a"], ["test_b"]], frozenset()

    monkeypatch.setattr(runner, "_plan", plan)
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", shard)
    monkeypatch.setattr(runner, "container_clock_skew_s", lambda: next(skews))

    assert runner.run(1, keep_going=True) == runner.VOID_INFRASTRUCTURE_STATUS

    assert ran == [["test_a"]]
    assert "stopping before shard 2" in capsys.readouterr().out


def test_the_clock_check_alone_reads_the_clocks_and_touches_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What `repeat_e2e.sh` runs. Mutation: `--check-clock` ignores the refusal -> a
    loop goes on under the skew -> RED."""

    def no_restart() -> int:
        raise AssertionError("a clock check restarted the runtime")

    monkeypatch.setattr(runner, "_restart_runtime", no_restart)
    assert runner.main(["--check-clock"]) == 0
    monkeypatch.setattr(runner, "container_clock_skew_s", lambda: 4.45)
    assert runner.main(["--check-clock"]) == runner.VOID_INFRASTRUCTURE_STATUS


def test_a_clock_inside_the_bound_runs_the_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bound is a bound. Mutation: `>=` 0 -> every lane voids -> RED."""
    monkeypatch.setattr(runner, "_collect", _collect_stub(["test_a"]))
    monkeypatch.setattr(runner, "_restart_runtime", lambda: 0)
    monkeypatch.setattr(runner, "run_shard_process", _shard_stub(0))
    monkeypatch.setattr(
        runner, "container_clock_skew_s", lambda: runner.CLOCK_SKEW_CEILING_S
    )

    assert runner.run(1) == 0


@pytest.mark.parametrize(
    ("container_reads", "skew_s"),
    [(97.5, 2.5), (100.5, 0.0), (104.5, 3.5)],
    ids=["behind", "inside-the-read", "ahead"],
)
def test_the_skew_is_how_far_the_container_reads_outside_the_host_bracket(
    monkeypatch: pytest.MonkeyPatch, container_reads: float, skew_s: float
) -> None:
    """The exec takes real time, so a read counts only outside the host's two.

    Mutation: compare against one host read -> a slow exec reads as skew -> RED.
    """
    host_reads = iter([100.0, 101.0])

    def read_container(*_args: object, **_kwargs: object) -> object:
        return subprocess.CompletedProcess[str](
            [], 0, stdout=f"{container_reads}\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", read_container)

    assert container_clock_skew_s(lambda: next(host_reads)) == skew_s


def test_a_failed_read_of_the_container_clock_is_no_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> object:
        return subprocess.CompletedProcess[str]([], 1, stdout="", stderr="no service")

    monkeypatch.setattr(subprocess, "run", refuse)

    assert container_clock_skew_s() is None
