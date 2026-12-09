import subprocess
from pathlib import Path

import pytest


@pytest.mark.dom
@pytest.mark.parametrize("rate", [16_000, 44_100, 48_000])
def test_long_hold_checkpoints_keep_up_at_the_device_rate(rate: int) -> None:
    runner = Path(__file__).with_name("capture_device_rate_checkpoints.mjs")
    result = subprocess.run(
        ["nice", "-n", "10", "node", str(runner), str(rate)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
