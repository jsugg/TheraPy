"""The container's serial and parallel passes cover its integration files exactly once."""

from __future__ import annotations

import sys

import pytest

from tests.scripts import verify_lanes


def test_container_subpartitions_cover_the_old_container_set_exactly_once() -> None:
    container = verify_lanes.partition_integration_files()["container"]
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
def test_exclusive_file_leaving_container_partition_is_an_error(missing: str) -> None:
    container = verify_lanes.partition_integration_files()["container"]
    container.remove(missing)

    with pytest.raises(ValueError, match=f"exclusive files outside container partition: {missing}"):
        verify_lanes.partition_container_files(container)


@pytest.mark.parametrize("partition", [
    "container", "host", "container-exclusive", "container-parallel",
])
def test_print_partition_emits_only_the_requested_files(
    partition: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    halves = verify_lanes.partition_integration_files()
    parts = verify_lanes.partition_container_files(halves["container"])
    expected = {**halves, **parts}[partition]
    monkeypatch.setattr(sys, "argv", ["verify_lanes.py", "--print-partition", partition])

    assert verify_lanes.main() == 0
    output = capsys.readouterr()
    assert output.out.splitlines() == expected
    assert output.err == ""
