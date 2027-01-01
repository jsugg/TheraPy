import re
import subprocess
from pathlib import Path

import pytest
from playwright._impl._driver import compute_driver_executable

from tests.utils.node_contract import check_node_tests

pytestmark = pytest.mark.unit
_RUNNER = Path(__file__).with_name("capture_smart_turn_endpoint.mjs")
_SMOKE = "Smart Turn fallback keeps both words through 1800 ms and splits at 2100 ms"


def test_smart_turn_fallback_smoke() -> None:
    node, _ = compute_driver_executable()
    result = subprocess.run(
        [node, "--test", "--test-reporter=tap", f"--test-name-pattern=^{_SMOKE}$", str(_RUNNER)],
        cwd=_RUNNER.parents[3],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # Node can report one passing file when the name filter matches no test.
    assert re.search(rf"^ok [0-9]+ - {_SMOKE}$", result.stdout, re.MULTILINE), result.stdout


def test_capture_smart_turn_endpoint() -> None:
    check_node_tests(
        _RUNNER, 41, timeout=300, cwd=_RUNNER.parents[3],
        required=(
            _SMOKE,
            "16 kHz energy fallback keeps a 1.8 s pause in one turn across lead=7264..7328 and still splits >2.0 s silence",
        ),
    )
