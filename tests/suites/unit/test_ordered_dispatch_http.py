"""Run the shipped voice dispatch and upload code without a browser."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from playwright._impl._driver import compute_driver_executable

_HELD_RECONNECT = "a manual hold replayed on a replacement peer while still held stays live"


def _run_dispatch(*options: str) -> None:
    node, _ = compute_driver_executable()
    runner = Path(__file__).with_name("ordered-dispatch.test.mjs")
    result = subprocess.run(
        [node, "--test", "--test-reporter=tap", *options, str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    # Node exits successfully even when a name filter selects no test.
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    if not re.search(rf"^ok [0-9]+ - {_HELD_RECONNECT}$", result.stdout, re.MULTILINE):
        raise AssertionError(f"{_HELD_RECONNECT} did not pass\n{result.stdout}")


def test_ordered_dispatch_preserves_capture_mode_on_voice_upload() -> None:
    _run_dispatch()


if __name__ == "__main__":
    _run_dispatch(f"--test-name-pattern=^{_HELD_RECONNECT}$")
