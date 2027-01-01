"""Regression tests for refreshing an unsafe first checkpoint once native relay clock proves."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests


@pytest.mark.dom
def test_clock_proof_refreshes_unsafe_first_checkpoint_and_guards_edges() -> None:
    runner = Path(__file__).with_name("capture_clock_checkpoint_refresh.mjs")
    check_node_tests(runner, 11)
