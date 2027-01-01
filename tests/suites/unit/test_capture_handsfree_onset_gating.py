from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("fallback", ["", "loading", "failed"])
def test_handsfree_onset_gating(fallback: str) -> None:
    runner = Path(__file__).with_name("capture_handsfree_onset_gating.mjs")
    with pytest.MonkeyPatch.context() as env:
        env.setenv("THERAPY_VAD_FALLBACK", fallback)
        check_node_tests(
            runner, 37, timeout=120, cwd=runner.parents[3],
            required=(
                "releasing a hands-free turn via page clock publishes captured PCM and resets detector",
                "turning hands-free off mid-turn resets detector state and emits no stale endpoint",
            ),
        )
