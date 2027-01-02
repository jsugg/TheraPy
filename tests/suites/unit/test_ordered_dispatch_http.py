"""Run the shipped voice dispatch and upload code without a browser."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from playwright._impl._driver import compute_driver_executable

_HELD_RECONNECT = "a manual hold replayed on a replacement peer while still held stays live"
_REQUIRED_CASES = (
    _HELD_RECONNECT,
    "first hands_free turn streams before release and waits for durable acceptance",
    "first manual turn streams before release and waits for durable acceptance",
    "rejected/incomplete on an awaiting-empty POST closure releases the slot for the next turn",
    "same-lease retry after incomplete PCM and 503 fallback recovers both turns byte-exact",
    "a released draft waits for the same conversation's streaming receipt",
)
_RUNNER = Path(__file__).with_name("ordered-dispatch.test.mjs")


def _run_pre_push() -> None:
    node, _ = compute_driver_executable()
    cases: dict[str, Path] = dict.fromkeys(_REQUIRED_CASES, _RUNNER)
    cases["a cold native hold recovers a leading 200 ms sourceGap that arrived before native-first-pcm"] = (
        _RUNNER.parent.parent / "dom/capture_native_cold_opening.mjs"
    )
    transport = _RUNNER.with_name("voice-stream-transport.test.mjs")
    cases["repeated synchronous send exceptions on turn_begin exhaust reconnect backoff instead of storming"] = transport
    for failure in ("pcm", "turn_end", "disconnect"):
        cases[f"resuming without progress after {failure} exhausts the retry budget"] = transport
    pattern = "|".join(re.escape(case) for case in cases)
    result = subprocess.run(
        [node, "--test", "--test-reporter=tap", f"--test-name-pattern=^({pattern})$",
         *map(str, dict.fromkeys(cases.values()))],
        cwd=_RUNNER.parents[3],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    # Node exits successfully even when a name filter selects no test.
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    passed = re.findall(r"^ok [0-9]+ - (.+)$", result.stdout, re.MULTILINE)
    if missing := cases.keys() - set(passed):
        raise AssertionError(f"Voice regressions did not pass: {sorted(missing)}\n{result.stdout}")


def test_ordered_dispatch_preserves_capture_mode_on_voice_upload() -> None:
    from tests.utils.node_contract import check_node_tests

    check_node_tests(_RUNNER, 34, required=_REQUIRED_CASES, cwd=_RUNNER.parents[3], timeout=120)


if __name__ == "__main__":
    _run_pre_push()
