"""A cancelled or refused turn never gives its sound to the next one, and never takes from it."""

import subprocess
from pathlib import Path

import pytest


@pytest.mark.dom
def test_native_cancelled_turns_keep_their_sound_out_of_the_next() -> None:
    runner = Path(__file__).with_name("capture_native_cancel_raw.mjs")
    result = subprocess.run(
        ["nice", "-n", "10", "node", "--test", str(runner)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
