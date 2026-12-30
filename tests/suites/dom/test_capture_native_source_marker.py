import subprocess
from pathlib import Path

import pytest
from playwright._impl._driver import compute_driver_executable


@pytest.mark.dom
def test_native_source_marker() -> None:
    runner = Path(__file__).with_name("capture_native_source_marker.mjs")
    result = subprocess.run(
        ["nice", "-n", "10", "node", "--test", str(runner)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.dom
def test_native_frame_marker() -> None:
    runner = Path(__file__).with_name("capture_native_frame_marker.mjs")
    result = subprocess.run(
        ["nice", "-n", "10", "node", "--test", str(runner)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.dom
def test_native_ended_replacement() -> None:
    runner = Path(__file__).with_name("capture_native_ended_replacement.mjs")
    result = subprocess.run(
        ["nice", "-n", "10", "node", "--test", str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.dom
def test_native_retired_writer() -> None:
    runner = Path(__file__).with_name("capture_native_retired_writer.mjs")
    result = subprocess.run(
        ["nice", "-n", "10", "node", "--test", str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.dom
def test_native_release_order() -> None:
    runner = Path(__file__).with_name("capture_native_release_order.mjs")
    result = subprocess.run(
        ["nice", "-n", "10", "node", "--test", str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.dom
def test_native_cold_opening() -> None:
    runner = Path(__file__).with_name("capture_native_cold_opening.mjs")
    result = subprocess.run(
        ["nice", "-n", "10", "node", "--test", str(runner)],
        cwd=runner.parents[3],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.dom
def test_native_marker_graph() -> None:
    runner = Path(__file__).with_name("capture_native_marker_graph.mjs")
    # The hook and CI share Playwright's locked Node, including its ES module support.
    node, _ = compute_driver_executable()
    subprocess.run(
        ["nice", "-n", "10", node, "--test", str(runner)],
        cwd=runner.parents[3],
        check=True,
        timeout=30,
    )


if __name__ == "__main__":
    test_native_marker_graph()
