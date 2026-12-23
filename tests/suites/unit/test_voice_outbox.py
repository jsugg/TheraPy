"""Run the kept messages' delivery tests against the shipped module."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_the_voice_outbox_delivers_what_the_page_kept() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    runner = Path(__file__).with_name("voice-outbox.test.mjs")
    result = subprocess.run(
        [node, "--test", str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
