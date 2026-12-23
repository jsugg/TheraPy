"""Run the kept messages' delivery tests against the shipped module."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


def test_voice_outbox() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    subprocess.run(
        [node, "--test", str(Path(__file__).with_name("voice-outbox.test.mjs"))], check=True, timeout=30,
    )
