"""Run browser-free regressions against the shipped UI modules."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("suite", ["sessions", "offline-shell"])
def test_ui_polish(suite: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    subprocess.run(
        [node, "--test", str(Path(__file__).with_name(f"ui-{suite}.test.cjs"))],
        check=True,
        timeout=30,
    )
