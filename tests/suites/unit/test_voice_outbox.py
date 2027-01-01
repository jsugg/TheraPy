"""Run the kept messages' delivery tests against the shipped module."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests

pytestmark = pytest.mark.unit


def test_the_voice_outbox_delivers_what_the_page_kept() -> None:
    runner = Path(__file__).with_name("voice-outbox.test.mjs")
    check_node_tests(
        runner, 10, timeout=120, cwd=runner.parents[3],
        required=(
            "one conversation's kept recordings are posted in the order they were spoken, one after another",
            "an unreleased partial draft is still discarded when a prior live upload blocks its conversation",
        ),
    )
