"""Run the shipped voice dispatch and upload code without a browser."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from playwright._impl._driver import compute_driver_executable

_HELD_RECONNECT = "a manual hold replayed on a replacement peer while still held stays live"
_REQUIRED_CASES = (
    _HELD_RECONNECT,
    "rejected/incomplete on an awaiting-empty POST closure releases the slot for the next turn",
    "same-lease retry after incomplete PCM and 503 fallback recovers both turns byte-exact",
    "a released draft waits for the same conversation's streaming receipt",
)


def _run_dispatch(*, pre_push: bool = False) -> None:
    node, _ = compute_driver_executable()
    runner = Path(__file__).with_name("ordered-dispatch.test.mjs")
    cases: dict[str, Path] = dict.fromkeys(_REQUIRED_CASES, runner)
    options: list[str] = []
    if pre_push:
        cases["a cold native hold recovers a leading 200 ms sourceGap that arrived before native-first-pcm"] = (
            runner.parent.parent / "dom/capture_native_cold_opening.mjs"
        )
        transport = runner.with_name("voice-stream-transport.test.mjs")
        cases["repeated synchronous send exceptions on turn_begin exhaust reconnect backoff instead of storming"] = transport
        for failure in ("pcm", "turn_end", "disconnect"):
            cases[f"resuming without progress after {failure} exhausts the retry budget"] = transport
        pattern = "|".join(re.escape(case) for case in cases)
        options.append(f"--test-name-pattern=^({pattern})$")
    result = subprocess.run(
        [node, "--test", "--test-reporter=tap", *options, *map(str, dict.fromkeys(cases.values()))],
        cwd=runner.parents[3],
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
    _run_dispatch()


if __name__ == "__main__":
    _run_dispatch(pre_push=True)
