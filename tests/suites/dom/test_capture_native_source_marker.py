import re
import subprocess
from pathlib import Path

import pytest
from playwright._impl._driver import compute_driver_executable


def _native_suite(script: str, minimum: int, *required: str) -> None:
    from tests.utils.node_contract import check_node_tests

    runner = Path(__file__).with_name(script)
    check_node_tests(runner, minimum, required=required, cwd=runner.parents[3], nice=10)


@pytest.mark.dom
def test_native_source_marker() -> None:
    _native_suite(
        "capture_native_source_marker.mjs", 421,
        "hands-free page-clock close preserves recovered PCM at the successor boundary without duplication",
    )


@pytest.mark.dom
def test_native_cutoff_smoke() -> None:
    runner = Path(__file__).with_name("capture_native_source_marker.mjs")
    node, _ = compute_driver_executable()
    cases = [
        "a relay bounds in-flight samples against rendered progress and paces stale expiry one block at a time",
        *(
            f"F19-1 S7 {rate} Hz next {mode} excludes a cancelled hold with renderer lag"
            for rate in (16000, 44100)
            for mode in ("auto", "hold")
        ),
        "stopping a backpressured relay cancels its wait slot cleanly",
        "the native graph renders the relayed microphone, not the raw clone",
        *(f"two released native turns at page cutoff: {order}" for order in (
            "cutoff first", "EOF first", "A sealed before EOF", "unexpected EOF", "unresponsive page",
        )),
    ]
    result = subprocess.run(
        ["nice", "-n", "10", node, "--test", "--test-reporter=tap",
         "--test-concurrency=1", f"--test-name-pattern=^({'|'.join(cases)})$",
         str(runner.with_name("capture_native_cancel_raw.mjs")), str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # Node can report a passing file even when no test matches the filter.
    passed = re.findall(r"^ok [0-9]+ - (.+)$", result.stdout, re.MULTILINE)
    assert sorted(passed) == sorted(cases), result.stdout


@pytest.mark.dom
def test_native_frame_marker() -> None:
    _native_suite(
        "capture_native_frame_marker.mjs", 7,
        "native markers unwrap and retain real frame holes without inserting PCM",
        "native end waits for its real PCM and trims FIFO padding",
    )


@pytest.mark.dom
def test_native_ended_replacement() -> None:
    _native_suite(
        "capture_native_ended_replacement.mjs", 2,
        "detaching a replaced native source with PCM ahead of its block metadata is not a graph fault",
        "a native stream that ends on its own with unmatched PCM is still a marker fault",
    )


@pytest.mark.dom
def test_native_retired_writer() -> None:
    _native_suite(
        "capture_native_retired_writer.mjs", 2,
        "a rejected native writer retired by the page leaves the replacement alive",
        "a rejected native writer on a live source still faults",
    )


@pytest.mark.dom
def test_native_release_order() -> None:
    _native_suite(
        "capture_native_release_order.mjs", 1,
        "a native release reaches the ledger before its worklet can fail the frame clock",
    )


@pytest.mark.dom
def test_native_cold_opening() -> None:
    _native_suite(
        "capture_native_cold_opening.mjs", 27,
        "a cold native hold recovers a leading 200 ms sourceGap that arrived before native-first-pcm",
        "a cold native hold reports a leading 200 ms sourceGap that arrived before native-first-pcm",
        "a short word entirely inside the recovered cold prefix with a silent remainder publishes intact",
    )


@pytest.mark.dom
def test_native_marker_graph() -> None:
    runner = Path(__file__).with_name("capture_native_marker_graph.mjs")
    # The hook and CI share Playwright's locked Node, including its ES module support.
    node, _ = compute_driver_executable()
    result = subprocess.run(
        ["nice", "-n", "10", node, "--test", "--test-reporter=tap", str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    passed = set(re.findall(r"^ok [0-9]+ - (.+)$", result.stdout, re.MULTILINE))
    assert {
        "native press waits for a producer marker and excludes the earlier observed frame",
        "native end retains its drain until the turn proof or backstop",
        "a queued native opening still pairs with its delivery mark after close",
        "a queued native opening still pairs with its delivery mark after release-source",
    } <= passed, result.stdout


if __name__ == "__main__":
    test_native_marker_graph()
    test_native_cutoff_smoke()
