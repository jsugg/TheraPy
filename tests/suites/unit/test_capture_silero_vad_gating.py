import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_capture_silero_vad_gating() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    runner = Path(__file__).with_name("capture_silero_vad_gating.mjs")
    result = subprocess.run(
        [node, "--test", str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
