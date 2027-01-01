"""Page exit must retain every committed sample and keep pending workers alive until safe."""

from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests


@pytest.mark.dom
@pytest.mark.parametrize(
    ("script", "minimum"),
    [
        ("capture_pagehide_committed_tail.mjs", 3),
        ("capture_pagehide_termination.mjs", 19),
        ("capture_checkpoint_schedule.mjs", 1),
        ("capture_checkpoint_long_hold.mjs", 3),
    ],
)
def test_pagehide_recovery(script: str, minimum: int) -> None:
    check_node_tests(Path(__file__).with_name(script), minimum)
