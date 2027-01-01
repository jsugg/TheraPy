from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests

pytestmark = pytest.mark.unit


def test_segmented_recording_continuity_and_delivery() -> None:
    runner = Path(__file__).with_name("segmented-continuity.test.mjs")
    check_node_tests(
        runner, 5, cwd=runner.parents[3],
        required=(
            "multi-segment rollover at 48000 Hz matches single-pass normalizePcm bit-for-bit",
            "multi-segment rollover at 44100 Hz matches single-pass normalizePcm bit-for-bit",
            "rolloverLatched refuses to commit zero-filled gaps and flags segmentFault as draft",
            "VoiceOutbox preserves interrupted latched and segmentFault drafts instead of auto-discarding",
            "OrderedDispatch routes segmented intents strictly via finalize HTTP and rearms backoff on peer swap",
        ),
    )
