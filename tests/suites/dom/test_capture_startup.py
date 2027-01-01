from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests


@pytest.mark.dom
@pytest.mark.parametrize(
    ("script", "minimum"),
    [
        ("capture_render_auto_startup.mjs", 2),
        ("capture_native_fallback_prefix.mjs", 5),
        ("capture_native_startup.mjs", 12),
        ("capture_native_press_occurrence.mjs", 2),
        ("capture_native_pending_source_point.mjs", 8),
        ("capture_native_receipt_abandonment.mjs", 3),
        ("capture_standby_cold_press.mjs", 13),
    ],
)
def test_capture_startup(script: str, minimum: int) -> None:
    check_node_tests(Path(__file__).with_name(script), minimum)
