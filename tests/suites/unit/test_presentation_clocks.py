from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests


@pytest.mark.unit
@pytest.mark.parametrize(
    ("script", "minimum"),
    [("presentation-onset.test.mjs", 6), ("presentation-receipts.test.mjs", 4)],
)
def test_presentation_clocks(script: str, minimum: int) -> None:
    check_node_tests(Path(__file__).with_name(script), minimum)
