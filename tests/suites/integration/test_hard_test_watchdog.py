"""Exercise lethal pytest timeouts only in disposable process groups."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]


def _run_probe(source: str, *options: str, bound: float = 2.0) -> tuple[int, str]:
    """Run a real pytest node with an independent kill/reap deadline."""
    with tempfile.TemporaryDirectory(prefix="watchdog-probe-", dir=_REPO / "tests") as raw:
        directory = Path(raw)
        probe = directory / "test_probe.py"
        probe.write_text(textwrap.dedent(source), encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "pytest",
            str(probe),
            "-p",
            "no:cacheprovider",
            "-vv",
            "-o",
            f"hard_test_timeout={bound}",
            *options,
        ]
        child = subprocess.Popen(
            command,
            cwd=_REPO,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            try:
                output, _ = child.communicate(timeout=20.0)
            except subprocess.TimeoutExpired:
                pytest.fail("outer watchdog timeout: Event-blocked pytest survived 20s")
            assert child.returncode is not None
            try:
                os.killpg(child.pid, 0)
            except ProcessLookupError:
                pass
            else:
                pytest.fail("watchdog probe left descendant processes")
            print(output)
            return child.returncode, output
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.communicate(timeout=5.0)


_BLOCKED_ASYNC = """
import asyncio

def test_event_blocked():
    async def blocked():
        await asyncio.Event().wait()
    asyncio.run(blocked())

def test_after():
    pass
"""


def test_watchdog_kills_an_event_blocked_serial_node() -> None:
    """Serial lanes terminate nonzero instead of falsely printing a verdict."""
    code, output = _run_probe(_BLOCKED_ASYNC)
    assert code != 0
    assert "HARD TEST TIMEOUT" in output
    assert "test_probe.py::test_event_blocked" in output
    assert "Current thread" in output or "Thread 0x" in output
    assert "=== run:" not in output


@pytest.mark.parametrize("restarts", [0, 1])
def test_watchdog_crash_is_red_with_either_worker_restart_budget(restarts: int) -> None:
    """A restarted worker cannot turn its crashed predecessor into a green lane."""
    code, output = _run_probe(
        _BLOCKED_ASYNC,
        "-n",
        "1",
        "--dist=loadfile",
        f"--max-worker-restart={restarts}",
    )
    assert code != 0
    assert "HARD TEST TIMEOUT" in output
    assert "test_probe.py::test_event_blocked" in output
    assert "crashed" in output
    # With a restart, xdist hands the crashed node to the replacement, which times out too.
    assert "selected=2 executed=1 verdict=VOID void=0 red=1" in output


@pytest.mark.parametrize("phase", ["setup", "teardown"])
def test_watchdog_covers_fixture_lifecycle(phase: str) -> None:
    body = "asyncio.run(asyncio.Event().wait())"
    code, output = _run_probe(
        f"""
        import asyncio
        import pytest

        @pytest.fixture
        def held():
            {body if phase == 'setup' else 'pass'}
            yield
            {body if phase == 'teardown' else 'pass'}

        def test_fixture_blocked(held):
            pass
        """
    )
    assert code != 0
    assert "HARD TEST TIMEOUT" in output
    assert "test_probe.py::test_fixture_blocked" in output


def test_watchdog_is_disarmed_and_reset_between_nodes() -> None:
    code, output = _run_probe(
        """
        import time

        def test_first():
            time.sleep(0.6)

        def test_second():
            time.sleep(0.6)
        """,
        bound=1.0,
    )
    assert code == 0, output
    assert "selected=2 executed=2 verdict=VALID void=0 red=0" in output
    assert "HARD TEST TIMEOUT" not in output


@pytest.mark.parametrize("bound", [0.0, -1.0, float("inf"), float("nan")])
def test_watchdog_rejects_an_unbounded_configuration(bound: float) -> None:
    code, output = _run_probe("def test_unused(): pass", bound=bound)
    assert code == pytest.ExitCode.USAGE_ERROR
    assert "hard_test_timeout must be finite and positive" in output
