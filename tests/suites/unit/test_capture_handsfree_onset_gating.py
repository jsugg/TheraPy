import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("fallback", ["", "loading", "failed"])
def test_handsfree_onset_gating(fallback: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    runner = Path(__file__).with_name("capture_handsfree_onset_gating.mjs")
    result = subprocess.run(
        [node, "--test", str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**os.environ, "THERAPY_VAD_FALLBACK": fallback},
    )
    assert result.returncode == 0, result.stdout + result.stderr
