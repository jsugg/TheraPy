"""Run the shipped voice dispatch and upload code without a browser."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from playwright._impl._driver import compute_driver_executable

_HELD_RECONNECT = "a manual hold replayed on a replacement peer while still held stays live"
_REQUIRED_CASES = (
    _HELD_RECONNECT,
    "rejected/incomplete on an awaiting-empty POST closure releases the slot for the next turn",
    "same-lease retry after incomplete PCM and 503 fallback recovers both turns byte-exact",
)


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
    for case in _REQUIRED_CASES:
        if not re.search(rf"^ok [0-9]+ - {re.escape(case)}$", result.stdout, re.MULTILINE):
            raise AssertionError(f"{case} did not pass\n{result.stdout}")


def test_ordered_dispatch_preserves_capture_mode_on_voice_upload() -> None:
    _run_dispatch()


if __name__ == "__main__":
    pattern = "|".join(re.escape(case) for case in _REQUIRED_CASES)
    _run_dispatch(f"--test-name-pattern=^({pattern})$")
