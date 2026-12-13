#!/usr/bin/env python3
"""Deterministic node-balanced CI test sharding, disk telemetry, and coverage aggregation."""

from __future__ import annotations

import argparse
import heapq
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import cast

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Heavy files whose parameterized nodes are scheduled individually across shards.
#: Verified free of module/session-scoped fixtures.
NODE_SPLIT_FILES: frozenset[str] = frozenset({
    "tests/suites/unit/test_data_operations_explorer.py",
    "tests/suites/integration/test_voice_turn_pipeline.py",
    "tests/suites/unit/test_data_operations_explorer_review.py",
    "tests/suites/unit/test_data_operations_explorer_closing.py",
})

#: Measured file-level durations (seconds) from serial public CI run 48929039084.
FILE_WEIGHTS_S: dict[str, float] = {
    "tests/suites/unit/test_data_operations_explorer.py": 3964.5,
    "tests/suites/integration/test_voice_turn_pipeline.py": 659.8,
    "tests/suites/unit/test_data_operations_explorer_review.py": 357.2,
    "tests/suites/unit/test_data_operations_explorer_closing.py": 242.7,
    "tests/suites/integration/test_emotion_readings_follow_the_message.py": 124.0,
    "tests/suites/integration/test_worker_supervision.py": 94.4,
    "tests/suites/integration/test_inference_synthesis.py": 89.1,
    "tests/suites/integration/test_a_late_first_reply_leaves_no_message_unanswered.py": 68.7,
    "tests/suites/unit/test_an_answer_that_lands_is_pushed_at_most_once.py": 61.1,
    "tests/suites/integration/test_a_reply_waits_while_the_owner_holds_the_floor.py": 57.0,
    "tests/suites/integration/test_out_of_process_stall_dump.py": 56.9,
    "tests/suites/integration/test_remote_ollama_unicode.py": 48.1,
    "tests/suites/unit/test_decode_dispatch_authority.py": 42.7,
    "tests/suites/integration/test_auth_mode_process.py": 41.5,
    "tests/suites/integration/test_accounts_erase_recovery.py": 41.5,
    "tests/suites/integration/test_muted_reply_leak.py": 38.4,
    "tests/suites/unit/test_capture_handsfree_onset_gating.py": 37.0,
    "tests/suites/integration/test_extension_reply_dispatch.py": 33.6,
    "tests/suites/integration/test_housekeeping_in_one_worker_gives_way_to_an_owner_waiting_in_another.py": 31.3,
    "tests/suites/unit/test_verify_lanes.py": 30.2,
}

#: Relative heavy node weights inside node-split files so multi-minute searches
#: distribute evenly across runners before fine-grained JUnit timings refine them.
NODE_PREFIX_WEIGHTS_S: tuple[tuple[str, float], ...] = (
    ("tests/suites/unit/test_data_operations_explorer.py::test_declared_root_exhausts_depth_one_with_all_invariants[", 160.0),
    ("tests/suites/unit/test_data_operations_explorer.py::test_field_damage_enumerates_every_populated_record_field[", 140.0),
    ("tests/suites/unit/test_data_operations_explorer.py::test_revised_search_rediscovers_life_and_contract_failures[", 110.0),
    ("tests/suites/unit/test_data_operations_explorer.py::test_search_kills_both_mutations_that_escaped_r68[", 90.0),
    ("tests/suites/unit/test_data_operations_explorer.py::test_warm_and_cold_edges_and_verdicts_agree_on_all_roots", 90.0),
    ("tests/suites/unit/test_data_operations_explorer.py::test_new_engine_resumes_the_exact_frontier_and_suffix", 80.0),
    ("tests/suites/unit/test_data_operations_explorer.py::test_guided_search_reopens_a_state_reached_later_by_a_shorter_path", 80.0),
    ("tests/suites/unit/test_data_operations_explorer.py::test_real_process_cuts_around_local_ack_are_reopened_offline", 70.0),
    ("tests/suites/unit/test_data_operations_explorer.py::test_each_successful_method_trace_boundary_can_actually_be_interrupted", 70.0),
)


def collect_nodeids(paths: Sequence[str], *, python: str = sys.executable, cwd: Path = REPO_ROOT) -> list[str]:
    """Collect the exact pytest nodeids selected under pyproject.toml's default addopts."""
    cmd = [python, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *paths]
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"pytest --collect-only failed (exit {result.returncode}):\n{result.stdout}\n{result.stderr}"
        )
    nodeids: list[str] = []
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if "::" in stripped and not stripped.startswith(("=", "-", "WARNING", "ERROR")):
            nodeids.append(stripped)
    if not nodeids:
        raise RuntimeError(f"pytest --collect-only yielded zero nodeids for {paths!r}")
    return nodeids


def _node_weight(nodeid: str, file_count: int) -> float:
    for prefix, weight in NODE_PREFIX_WEIGHTS_S:
        if nodeid.startswith(prefix):
            return weight
    file_path = nodeid.split("::", 1)[0]
    total = FILE_WEIGHTS_S.get(file_path)
    if total is not None and file_count > 0:
        return max(1.0, total / file_count)
    return 1.0


def build_shards(nodeids: Sequence[str], shard_count: int) -> list[list[str]]:
    """Deterministically partition nodeids into `shard_count` balanced, disjoint shards."""
    if shard_count < 1:
        raise ValueError("shard_count must be >= 1")
    seen: set[str] = set()
    ordered_unique: list[str] = []
    for nodeid in nodeids:
        if nodeid in seen:
            raise ValueError(f"duplicate collected nodeid: {nodeid}")
        seen.add(nodeid)
        ordered_unique.append(nodeid)

    by_file: dict[str, list[str]] = defaultdict(list)
    for nodeid in ordered_unique:
        by_file[nodeid.split("::", 1)[0]].append(nodeid)

    units: list[tuple[float, str, list[str]]] = []
    for file_path, nodes in sorted(by_file.items()):
        if file_path in NODE_SPLIT_FILES:
            count = len(nodes)
            for nodeid in nodes:
                units.append((_node_weight(nodeid, count), nodeid, [nodeid]))
        else:
            weight = FILE_WEIGHTS_S.get(file_path, min(25.0, max(0.5, len(nodes) * 0.05)))
            units.append((weight, file_path, nodes))

    # Longest-Processing-Time-First (LPT) with deterministic lexicographic tie-breaking.
    units.sort(key=lambda item: (-item[0], item[1]))
    heap: list[tuple[float, int]] = [(0.0, idx) for idx in range(shard_count)]
    heapq.heapify(heap)
    shards: list[list[str]] = [[] for _ in range(shard_count)]
    for weight, _key, unit_nodes in units:
        load, idx = heapq.heappop(heap)
        shards[idx].extend(unit_nodes)
        heapq.heappush(heap, (load + weight, idx))

    # Preserve original pytest collection order inside each shard.
    rank = {nodeid: pos for pos, nodeid in enumerate(ordered_unique)}
    for shard in shards:
        shard.sort(key=lambda nodeid: rank[nodeid])

    # Mechanical self-check: disjoint union must equal collected set.
    union: set[str] = set()
    for shard in shards:
        overlap = union.intersection(shard)
        if overlap:
            raise AssertionError(f"shard partition overlap: {sorted(overlap)[:5]}")
        union.update(shard)
    if union != seen:
        raise AssertionError("shard partition union does not equal collected nodeids")
    return shards


def verify_and_aggregate(
    *,
    expected_nodeids: Sequence[str],
    shard_count: int,
    artifacts_dir: Path,
    cov_min: float,
    cov_xml: Path,
    coverage_bin: str | None = None,
    cwd: Path = REPO_ROOT,
) -> dict[str, object]:
    """Verify shard completeness/disjointness/verdicts and combine raw coverage data."""
    expected = set(expected_nodeids)
    report_paths = sorted(artifacts_dir.rglob("shard-report-*.json"))
    coverage_by_shard: dict[int, list[Path]] = defaultdict(list)
    for path in sorted(artifacts_dir.rglob("coverage.shard-*")):
        if not path.is_file():
            continue
        suffix = path.name.removeprefix("coverage.shard-")
        if suffix.isdecimal():
            coverage_by_shard[int(suffix)].append(path)
    coverage_paths: list[Path] = []
    errors: list[str] = []
    for idx in range(1, shard_count + 1):
        matches = coverage_by_shard.get(idx, [])
        if len(matches) != 1:
            errors.append(f"expected 1 raw coverage file for shard {idx}, found {len(matches)}")
        else:
            coverage_paths.append(matches[0])
    extra_cov = sorted(set(coverage_by_shard) - set(range(1, shard_count + 1)))
    if extra_cov:
        errors.append(f"unexpected raw coverage shard indices: {extra_cov}")
    seen_shards: set[int] = set()
    executed_union: set[str] = set()
    all_timings: list[tuple[float, str, str]] = []
    outcome_counts: dict[str, int] = defaultdict(int)
    cores: dict[int, dict[str, object]] = {}

    for report_path in report_paths:
        raw = cast(dict[str, object], json.loads(report_path.read_text(encoding="utf-8")))
        idx = raw.get("shard_index")
        count = raw.get("shard_count")
        if not isinstance(idx, int) or idx < 1 or idx > shard_count:
            errors.append(f"{report_path.name}: invalid shard_index={idx!r}")
            continue
        if count != shard_count:
            errors.append(f"shard {idx}: shard_count={count!r}, expected {shard_count}")
        if idx in seen_shards:
            errors.append(f"duplicate report for shard {idx}")
            continue
        seen_shards.add(idx)

        verdict = raw.get("verdict")
        voids = raw.get("void")
        reds = raw.get("red")
        exitstatus = raw.get("exitstatus")
        selected = raw.get("selected")
        executed = raw.get("executed")
        if verdict != "VALID":
            errors.append(f"shard {idx}: verdict={verdict!r} (expected VALID)")
        if voids != 0:
            errors.append(f"shard {idx}: void={voids!r} (expected 0)")
        if reds != 0:
            errors.append(f"shard {idx}: red={reds!r} (expected 0)")
        if exitstatus != 0:
            errors.append(f"shard {idx}: exitstatus={exitstatus!r} (expected 0)")
        if not isinstance(selected, int) or not isinstance(executed, int) or executed != selected or selected <= 0:
            errors.append(f"shard {idx}: selected={selected!r}, executed={executed!r}")

        core = raw.get("coverage_core")
        if isinstance(core, dict):
            cores[idx] = cast(dict[str, object], core)

        node_outcomes = raw.get("node_outcomes")
        if not isinstance(node_outcomes, dict):
            errors.append(f"shard {idx}: missing node_outcomes map")
            continue
        shard_nodes = set(cast(dict[str, object], node_outcomes).keys())
        duplicates = executed_union.intersection(shard_nodes)
        if duplicates:
            errors.append(f"shard {idx}: {len(duplicates)} duplicate node(s) across shards (first: {sorted(duplicates)[0]})")
        executed_union.update(shard_nodes)
        for nodeid, info in cast(dict[str, dict[str, object]], node_outcomes).items():
            outcome = str(info.get("outcome", "unknown"))
            outcome_counts[outcome] += 1
            if outcome in ("failed", "error", "unknown"):
                errors.append(f"shard {idx}: failing node {nodeid} outcome={outcome}")
            total_s = float(cast(float | int, info.get("total_s", 0.0)))
            all_timings.append((total_s, nodeid, outcome))

    missing_shards = sorted(set(range(1, shard_count + 1)) - seen_shards)
    if missing_shards:
        errors.append(f"missing shard report(s): {missing_shards}")

    for cov_path in coverage_paths:
        if cov_path.stat().st_size == 0:
            errors.append(f"empty raw coverage file: {cov_path.name}")

    missing_nodes = sorted(expected - executed_union)
    extra_nodes = sorted(executed_union - expected)
    if missing_nodes:
        errors.append(f"{len(missing_nodes)} collected node(s) missing from shard union (first: {missing_nodes[0]})")
    if extra_nodes:
        errors.append(f"{len(extra_nodes)} unexpected node(s) in shard union (first: {extra_nodes[0]})")

    if errors:
        raise RuntimeError("CI shard verification failed:\n- " + "\n- ".join(errors))

    cov_exe = coverage_bin or shutil.which("coverage") or str(Path(sys.executable).with_name("coverage"))
    combined_db = artifacts_dir / ".coverage.combined"
    combined_db.unlink(missing_ok=True)
    combine_cmd = [cov_exe, "combine", "--keep", f"--data-file={combined_db}", *(str(p) for p in coverage_paths)]
    combine_res = subprocess.run(combine_cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if combine_res.returncode != 0:
        raise RuntimeError(f"coverage combine failed:\n{combine_res.stdout}\n{combine_res.stderr}")

    xml_cmd = [cov_exe, "xml", f"--data-file={combined_db}", "-o", str(cov_xml)]
    xml_res = subprocess.run(xml_cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if xml_res.returncode != 0:
        raise RuntimeError(f"coverage xml failed:\n{xml_res.stdout}\n{xml_res.stderr}")

    report_cmd = [cov_exe, "report", f"--data-file={combined_db}", "--show-missing", f"--fail-under={cov_min}"]
    report_res = subprocess.run(report_cmd, cwd=cwd, capture_output=True, text=True, check=False)
    sys.stdout.write(report_res.stdout)
    if report_res.stderr:
        sys.stderr.write(report_res.stderr)
    if report_res.returncode != 0:
        raise RuntimeError(f"coverage report failed (floor {cov_min}%, exit {report_res.returncode})")

    all_timings.sort(reverse=True)
    return {
        "shards": shard_count,
        "expected": len(expected),
        "executed": len(executed_union),
        "outcomes": dict(sorted(outcome_counts.items())),
        "coverage_cores": cores,
        "slowest": [
            {"nodeid": nodeid, "total_s": round(total, 2), "outcome": outcome}
            for total, nodeid, outcome in all_timings[:20]
        ],
    }


def print_disk_report(label: str) -> None:
    """Emit free bytes, free inodes, and bounded directory sizes to live CI stdout."""
    print(f"=== disk telemetry: {label} ===", flush=True)
    for cmd in (["df", "-h", "/"], ["df", "-i", "/"]):
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.stdout:
            sys.stdout.write(res.stdout)
    candidates = [
        REPO_ROOT / ".venv",
        REPO_ROOT / ".local",
        Path.home() / ".cache",
        Path(os.environ["THERAPY_DATA_DIR"]) if os.environ.get("THERAPY_DATA_DIR") else None,
        Path(os.environ["RUNNER_TEMP"]) if os.environ.get("RUNNER_TEMP") else None,
    ]
    existing = [str(p) for p in candidates if p is not None and p.exists()]
    if existing:
        du = subprocess.run(["du", "-sh", *existing], capture_output=True, text=True, check=False)
        if du.stdout:
            sys.stdout.write(du.stdout)
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CI test sharding and coverage aggregation.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Collect tests and write one shard's nodeid manifest.")
    p_plan.add_argument("--shards", type=int, required=True)
    p_plan.add_argument("--shard", type=int, required=True)
    p_plan.add_argument("--out", type=Path, required=True)
    p_plan.add_argument("paths", nargs="+")

    p_agg = sub.add_parser("aggregate", help="Verify all shard reports and combine coverage.")
    p_agg.add_argument("--shards", type=int, required=True)
    p_agg.add_argument("--artifacts-dir", type=Path, required=True)
    p_agg.add_argument("--cov-min", type=float, default=85.0)
    p_agg.add_argument("--cov-xml", type=Path, default=Path("coverage.xml"))
    p_agg.add_argument("paths", nargs="+")

    p_disk = sub.add_parser("disk-report", help="Print runner disk and inode headroom.")
    p_disk.add_argument("--label", default="snapshot")

    args = parser.parse_args(argv)
    if args.command == "disk-report":
        print_disk_report(args.label)
        return 0
    if args.command == "plan":
        shard_num = int(args.shard)
        shard_total = int(args.shards)
        if not 1 <= shard_num <= shard_total:
            parser.error(f"--shard must be between 1 and {shard_total}")
        nodeids = collect_nodeids(args.paths)
        shards = build_shards(nodeids, shard_total)
        selected: list[str] = shards[shard_num - 1]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "shard_index": shard_num,
                    "shard_count": shard_total,
                    "total_collected": len(nodeids),
                    "nodeids": selected,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"ci-shard: shard {shard_num}/{shard_total} selected {len(selected)} of {len(nodeids)} nodes",
            flush=True,
        )
        return 0
    if args.command == "aggregate":
        expected = collect_nodeids(args.paths)
        summary = verify_and_aggregate(
            expected_nodeids=expected,
            shard_count=args.shards,
            artifacts_dir=args.artifacts_dir,
            cov_min=args.cov_min,
            cov_xml=args.cov_xml,
        )
        print("=== CI shard verification summary ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
