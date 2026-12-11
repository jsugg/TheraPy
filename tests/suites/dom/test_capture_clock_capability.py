import subprocess
from pathlib import Path

import pytest


@pytest.mark.dom
@pytest.mark.parametrize("script", ["capture_clock_capability.mjs", "capture_native_clock_precision.mjs"])
def test_clock_capability_and_rejections_resolve_native_turns(script: str) -> None:
    result = subprocess.run(
        ["node", "--test", str(Path(__file__).with_name(script))],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
