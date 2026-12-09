from __future__ import annotations

import pytest

from tests.utils.proc_evidence import parse_cpu_list, validate_server_evidence


def _evidence() -> dict[str, object]:
    return {
        "schema_version": 1,
        "server_id": "server-1",
        "pid": 42,
        "starttime": 123,
        "inspector_sha256": "a" * 64,
        "clock_ticks_per_second": 100,
        "observed_server_cpus": "0-1",
        "container_effective_cpus": "0-3",
        "memory_max_bytes": 1024,
        "process_cpu_ticks": 10,
        "process_runqueue_wait_ns": 20,
        "processes": [],
    }


def test_parse_cpu_list_expands_ranges_and_single_cpus() -> None:
    assert parse_cpu_list("0-2,4,6-7") == {0, 1, 2, 4, 6, 7}


def test_validate_loaded_server_evidence_checks_requested_affinity() -> None:
    assert validate_server_evidence(
        _evidence(), server_id="server-1", arm_kind="loaded", requested_cpus="0-1"
    )["pid"] == 42


def test_validate_server_evidence_rejects_wrong_loaded_affinity() -> None:
    with pytest.raises(AssertionError, match="affinity"):
        validate_server_evidence(
            _evidence(), server_id="server-1", arm_kind="loaded", requested_cpus="2-3"
        )


@pytest.mark.parametrize("field", ["starttime", "inspector_sha256"])
def test_validate_server_evidence_requires_process_identity(field: str) -> None:
    evidence = _evidence()
    evidence.pop(field)
    with pytest.raises(AssertionError):
        validate_server_evidence(
            evidence, server_id="server-1", arm_kind="loaded", requested_cpus="0-1"
        )
