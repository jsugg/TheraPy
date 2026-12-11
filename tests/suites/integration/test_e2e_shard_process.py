from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

import tests.scripts.run_e2e_shards as runner
from tests.scripts.run_e2e_shards import (
    process_group_has_live_descendants,
    wait_for_process_exit_without_reaping,
)


def test_a_failed_pytest_run_has_no_delayed_traceback_dump(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(
        "import faulthandler\n"
        "def arm(*args, **kwargs):\n"
        "    raise RuntimeError('delayed traceback dump armed')\n"
        "faulthandler.dump_traceback_later = arm\n"
    )
    test = tmp_path / "test_failure.py"
    test.write_text("def test_failure():\n    assert False, 'synthetic failure'\n")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-c", str(Path("pyproject.toml").resolve()), str(test)],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert "delayed traceback dump armed" not in result.stdout + result.stderr
    assert result.returncode == 1
    assert "1 failed" in result.stdout
    assert "synthetic failure" in result.stdout


def test_a_wedged_pytest_is_red_and_its_detached_child_is_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pids = tmp_path / "pids"
    release = tmp_path / "release"
    reaped_servers: list[str] = []
    child = tmp_path / "wedged.py"
    detached = (
        "import signal, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print(1, flush=True)\n"
        f"until = Path({str(release)!r})\n"
        "limit = time.monotonic() + 30\n"
        "while not until.exists() and time.monotonic() < limit: time.sleep(0.05)\n"
    )
    child.write_text(
        "import os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"browser = subprocess.Popen([sys.executable, '-c', {detached!r}], "
        "start_new_session=True, stdout=subprocess.PIPE)\n"
        "try:\n"
        "    assert browser.stdout.readline() == b'1\\n'\n"
        f"    Path({str(pids)!r}).write_text(f'{{os.getpid()}} {{browser.pid}}')\n"
        "    if state := os.environ.get('THERAPY_E2E_PROCESS_STATE'):\n"
        "        (Path(state) / 'servers' / 'owned-server').write_text('/tmp/owned-server')\n"
        "        (Path(state) / 'deadline').write_text('0\\ntest_node (call)')\n"
        "    time.sleep(3)\n"
        "finally:\n"
        "    browser.kill()\n"
        "    browser.wait()\n"
    )

    def command(
        _nodes: Sequence[str], *, isolated: bool, junit_path: Path | None = None
    ) -> tuple[list[str], None]:
        return [sys.executable, str(child)], None

    def reap_server(marker: str) -> bool:
        reaped_servers.append(marker)
        return True

    monkeypatch.setattr(runner, "build_shard_command", command)
    monkeypatch.setattr(runner.e2e_process_state, "reap_server", reap_server)
    monkeypatch.setattr(runner, "_PYTEST_EXIT_GRACE_S", 0.25, raising=False)
    try:
        assert runner.run_shard_process(["test_node"], isolated=False) == 124
        leader, browser = (int(pid) for pid in pids.read_text().split())
        out = capsys.readouterr().out
        assert "RED: pytest did not exit within 0.25 s after its own deadline" in out
        assert "test_node (call)" in out
        assert reaped_servers == ["owned-server"]
        with pytest.raises(ChildProcessError):
            os.waitpid(leader, os.WNOHANG)
        until = time.monotonic() + 2
        while True:
            census = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(browser)],
                check=False, capture_output=True, text=True, timeout=2,
            ).stdout.strip()
            if not census or census.startswith("Z"):
                break
            assert time.monotonic() < until, f"detached browser {browser} still live"
            time.sleep(0.05)
    finally:
        release.touch()


@pytest.mark.parametrize(
    ("stop", "raised"),
    [(signal.SIGTERM, "_ShardTermination"), (signal.SIGINT, "KeyboardInterrupt")],
    ids=["SIGTERM", "SIGINT"],
)
def test_a_stopped_runner_reaps_the_servers_its_pytest_registered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: signal.Signals,
    raised: str,
) -> None:
    reaped_servers: list[str] = []
    child = tmp_path / "stopped.py"
    child.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "state = Path(os.environ['THERAPY_E2E_PROCESS_STATE'])\n"
        "(state / 'servers' / 'owned-server').write_text('/tmp/owned-server')\n"
        f"os.kill(os.getppid(), {int(stop)})\n"
        "time.sleep(30)\n"
    )

    def command(
        _nodes: Sequence[str], *, isolated: bool, junit_path: Path | None = None
    ) -> tuple[list[str], None]:
        return [sys.executable, str(child)], None

    def reap_server(marker: str) -> bool:
        reaped_servers.append(marker)
        return True

    monkeypatch.setattr(runner, "build_shard_command", command)
    monkeypatch.setattr(runner.e2e_process_state, "reap_server", reap_server)
    with pytest.raises((KeyboardInterrupt, Exception)) as stopped:
        runner.run_shard_process(["test_node"], isolated=False)

    assert type(stopped.value).__name__ == raised
    assert reaped_servers == ["owned-server"]


def test_wait_without_reaping_retains_the_process_group_leader() -> None:
    process = subprocess.Popen(
        [sys.executable, "-c", "pass"],
        start_new_session=True,
    )
    try:
        wait_for_process_exit_without_reaping(process.pid)

        assert process.returncode is None
        assert process_group_has_live_descendants(process.pid, process.pid) is False
    finally:
        try:
            return_code = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            return_code = process.wait(timeout=5)

    assert return_code == 0


def test_shard_child_restores_parent_mask_and_accepts_group_sigterm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    initial_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    assert not initial_mask.intersection({signal.SIGINT, signal.SIGTERM})
    try:
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
        expected_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        child_mask_path = tmp_path / "child-mask"
        child = (
            "import os\n"
            "import signal\n"
            "import time\n"
            "from pathlib import Path\n"
            "blocked = signal.pthread_sigmask(signal.SIG_BLOCK, set())\n"
            f"Path({str(child_mask_path)!r}).write_text(\n"
            "    ' '.join(str(int(signum)) for signum in blocked)\n"
            ")\n"
            "os.killpg(os.getpgrp(), signal.SIGTERM)\n"
            "time.sleep(0.1)\n"
            "raise SystemExit(99)\n"
        )

        def build_shard_command(
            node_ids: Sequence[str], *, isolated: bool, junit_path: Path | None = None
        ) -> tuple[list[str], None]:
            assert node_ids == ["test_node"]
            assert isolated is False
            return [sys.executable, "-c", child], None

        monkeypatch.setattr(runner, "build_shard_command", build_shard_command)

        assert (
            runner.run_shard_process(["test_node"], isolated=False) == -signal.SIGTERM
        )
        child_mask = {
            signal.Signals(int(signum))
            for signum in child_mask_path.read_text().split()
        }
        assert child_mask == expected_mask
        assert not child_mask.intersection({signal.SIGINT, signal.SIGTERM})
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, initial_mask)
