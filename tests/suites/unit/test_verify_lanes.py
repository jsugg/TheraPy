"""The container's serial and parallel passes cover its integration files exactly once."""

from __future__ import annotations

import sys
from unittest.mock import Mock, patch

import pytest

from tests import conftest
from tests.scripts import verify_lanes


@pytest.fixture(scope="module")
def integration_files() -> dict[verify_lanes.Half, list[str]]:
    return verify_lanes.partition_integration_files()


def test_container_subpartitions_cover_the_old_container_set_exactly_once(
    integration_files: dict[verify_lanes.Half, list[str]],
) -> None:
    container = integration_files["container"]
    parts = verify_lanes.partition_container_files(container)
    exclusive = parts["container-exclusive"]
    parallel = parts["container-parallel"]

    assert exclusive == [
        "tests/suites/integration/test_the_per_connection_voice_build_fits_its_budget.py",
        "tests/suites/integration/test_the_recall_session_runs_on_more_than_one_core.py",
    ]
    assert parallel
    assert not set(exclusive) & set(parallel)
    assert sorted(exclusive + parallel) == container


@pytest.mark.parametrize("missing", [
    "tests/suites/integration/test_the_per_connection_voice_build_fits_its_budget.py",
    "tests/suites/integration/test_the_recall_session_runs_on_more_than_one_core.py",
])
def test_exclusive_file_leaving_container_partition_is_an_error(
    missing: str, integration_files: dict[verify_lanes.Half, list[str]],
) -> None:
    container = integration_files["container"].copy()
    container.remove(missing)

    with pytest.raises(ValueError, match=f"exclusive files outside container partition: {missing}"):
        verify_lanes.partition_container_files(container)


@pytest.mark.parametrize("partition", [
    "container", "host", "container-exclusive", "container-parallel",
])
def test_print_partition_emits_only_the_requested_files(
    partition: str,
    integration_files: dict[verify_lanes.Half, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parts = verify_lanes.partition_container_files(integration_files["container"])
    expected = {**integration_files, **parts}[partition]
    monkeypatch.setattr(sys, "argv", ["verify_lanes.py", "--print-partition", partition])

    assert verify_lanes.main() == 0
    output = capsys.readouterr()
    assert output.out.splitlines() == expected
    assert output.err == ""


@pytest.mark.parametrize("nodeids", [
    (),
    ("tests/suites/dom/test_example.py::test_page",),
    ("tests/suites/unit/test_example.py::test_value",),
])
def test_non_integration_runs_avoid_partition_scan(nodeids: tuple[str, ...]) -> None:
    session = Mock(items=[Mock(nodeid=node) for node in nodeids])
    with patch.object(conftest, "Path") as path, patch.object(conftest, "partition_integration_files") as scan:
        path.return_value.exists.return_value = False
        assert conftest._misplaced_container_tests(session) == []  # pyright: ignore[reportPrivateUsage]
        scan.assert_not_called()


def test_mixed_run_reports_only_selected_container_files() -> None:
    target = "tests/suites/integration/test_voice.py"
    session = Mock(items=[
        Mock(nodeid="tests/suites/dom/test_page.py::test_ui"),
        Mock(nodeid="tests/suites/integration/test_host.py::test_local"),
        Mock(nodeid=f"{target}::test_first"),
        Mock(nodeid=f"{target}::test_second"),
    ])
    with patch.object(conftest, "Path") as path, patch.object(conftest, "partition_integration_files") as scan:
        path.return_value.exists.return_value = False
        scan.return_value = {"container": [target, "tests/suites/integration/test_other.py"]}
        assert conftest._misplaced_container_tests(session) == [target]  # pyright: ignore[reportPrivateUsage]
        scan.assert_called_once_with()
