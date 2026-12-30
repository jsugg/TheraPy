import re
import subprocess
from pathlib import Path

import pytest
from playwright._impl._driver import compute_driver_executable

pytestmark = pytest.mark.unit
_SMOKE = "Smart Turn fallback keeps both words through 1800 ms and splits at 2100 ms"


def _run_endpoint(*options: str) -> None:
    node, _ = compute_driver_executable()
    runner = Path(__file__).with_name("capture_smart_turn_endpoint.mjs")
    result = subprocess.run(
        [node, "--test", "--test-reporter=tap", *options, str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # Node can report one passing file when the name filter matches no test.
    assert re.search(rf"^ok [0-9]+ - {_SMOKE}$", result.stdout, re.MULTILINE), result.stdout


def test_smart_turn_fallback_smoke() -> None:
    _run_endpoint(f"--test-name-pattern=^{_SMOKE}$")


def test_capture_smart_turn_endpoint() -> None:
    _run_endpoint()
