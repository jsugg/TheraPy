"""Regression tests for refreshing an unsafe first checkpoint once native relay clock proves."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from playwright._impl._driver import compute_driver_executable


@pytest.mark.dom
def test_clock_proof_refreshes_unsafe_first_checkpoint_and_guards_edges() -> None:
    runner = Path(__file__).with_name("capture_clock_checkpoint_refresh.mjs")
    node, _ = compute_driver_executable()
    result = subprocess.run(
        [node, "--test", str(runner)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
