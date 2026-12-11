"""Validate process and cgroup evidence emitted by the E2E container probe."""

from __future__ import annotations

import time
from typing import cast


def parse_cpu_list(value: str) -> set[int]:
    """Expand the Linux CPU-list syntax used by taskset and cgroups."""
    cpus: set[int] = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        assert part, f"empty CPU range in {value!r}"
        if "-" not in part:
            cpu = int(part)
            assert cpu >= 0, f"negative CPU in {value!r}"
            cpus.add(cpu)
            continue
        raw_start, raw_end = part.split("-", 1)
        start = int(raw_start)
        end = int(raw_end)
        assert 0 <= start <= end, f"invalid CPU range {part!r} in {value!r}"
        cpus.update(range(start, end + 1))
    assert cpus, "the requested server CPU set was empty"
    return cpus


def validate_server_evidence(
    raw_evidence: object,
    *,
    server_id: str,
    arm_kind: str,
    requested_cpus: str | None,
) -> dict[str, object]:
    """Validate one server sample and add its host-side monotonic timestamp."""
    assert isinstance(raw_evidence, dict), (
        f"loaded-arm server evidence was not an object: {raw_evidence!r}"
    )
    evidence = cast("dict[object, object]", raw_evidence)
    observed_cpus = evidence.get("observed_server_cpus")
    container_cpus = evidence.get("container_effective_cpus")
    assert evidence.get("schema_version") == 1
    assert evidence.get("server_id") == server_id
    assert isinstance(observed_cpus, str)
    assert observed_cpus
    assert isinstance(container_cpus, str)
    assert container_cpus
    assert arm_kind in {"loaded", "quiet"}, f"unknown resource arm {arm_kind!r}"
    if arm_kind == "loaded":
        assert requested_cpus is not None
        assert parse_cpu_list(observed_cpus) == parse_cpu_list(requested_cpus), (
            "loaded-arm server affinity did not match the requested CPUs: "
            f"requested={requested_cpus!r}, observed={observed_cpus!r}"
        )
    else:
        assert requested_cpus is None
        assert parse_cpu_list(observed_cpus) == parse_cpu_list(container_cpus), (
            "quiet-arm server did not inherit the container's full CPU set: "
            f"observed={observed_cpus!r}, container={container_cpus!r}"
        )
    assert parse_cpu_list(observed_cpus) <= parse_cpu_list(container_cpus), (
        "loaded-arm server affinity fell outside the container's effective CPUs: "
        f"observed={observed_cpus!r}, container={container_cpus!r}"
    )
    memory_max_bytes = evidence.get("memory_max_bytes")
    assert memory_max_bytes is None or (
        isinstance(memory_max_bytes, int) and memory_max_bytes > 0
    )
    assert isinstance(evidence.get("pid"), int)
    assert cast("int", evidence["pid"]) > 0
    assert isinstance(evidence.get("starttime"), int)
    assert isinstance(evidence.get("inspector_sha256"), str)
    assert isinstance(evidence.get("process_cpu_ticks"), int)
    assert cast("int", evidence["process_cpu_ticks"]) >= 0
    assert isinstance(evidence.get("process_runqueue_wait_ns"), int)
    assert cast("int", evidence["process_runqueue_wait_ns"]) >= 0
    assert isinstance(evidence.get("clock_ticks_per_second"), int)
    assert cast("int", evidence["clock_ticks_per_second"]) > 0
    assert isinstance(evidence.get("processes"), list)
    evidence["sample_monotonic"] = time.monotonic()
    return cast("dict[str, object]", evidence)
