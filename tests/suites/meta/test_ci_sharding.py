"""Verify deterministic CI sharding, sysmon coverage parity, and aggregator failure gates."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import cast

import coverage
import pytest
import yaml

from tests.scripts import ci_shard_tests

REPO_ROOT = Path(__file__).resolve().parents[3]


def _covered_lines(data_file: Path) -> set[tuple[str, int]]:
    data = coverage.CoverageData(basename=str(data_file))
    data.read()
    pairs: set[tuple[str, int]] = set()
    for filename in data.measured_files():
        normalized = Path(filename).resolve()
        try:
            rel = str(normalized.relative_to(REPO_ROOT))
        except ValueError:
            rel = filename
        for line in data.lines(filename) or ():
            pairs.add((rel, line))
    return pairs


def test_explorer_nodes_distribute_across_all_four_shards() -> None:
    nodeids = ci_shard_tests.collect_nodeids(["tests/suites/unit/test_data_operations_explorer.py"])
    assert len(nodeids) >= 60
    shards = ci_shard_tests.build_shards(nodeids, 4)
    assert len(shards) == 4
    union: set[str] = {n for shard in shards for n in shard}
    assert union == set(nodeids)
    assert sum(len(shard) for shard in shards) == len(nodeids)
    # Every shard receives a meaningful slice of explorer nodes and exactly 2 of each 8-root group.
    for shard in shards:
        assert len(shard) >= 10
        depth_one = [
            n for n in shard
            if "::test_declared_root_exhausts_depth_one_with_all_invariants[" in n
        ]
        field_damage = [
            n for n in shard
            if "::test_field_damage_enumerates_every_populated_record_field[" in n
        ]
        assert len(depth_one) == 2
        assert len(field_damage) == 2


def test_collector_ignores_warnings_containing_double_colon_and_records_teardown_skip(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "test_collection_and_teardown.py"
    sample.write_text(
        "import warnings\n"
        "import pytest\n"
        "warnings.warn('API::legacy deprecation notice', UserWarning, stacklevel=1)\n"
        "@pytest.fixture\n"
        "def skip_in_teardown():\n"
        "    yield\n"
        "    pytest.skip('skipped during teardown')\n"
        "def test_only_real_node(skip_in_teardown):\n"
        "    assert True\n",
        encoding="utf-8",
    )
    collected = ci_shard_tests.collect_nodeids([str(sample)], cwd=REPO_ROOT)
    assert len(collected) == 1
    assert collected[0].endswith("test_collection_and_teardown.py::test_only_real_node")

    report_path = tmp_path / "report.json"
    junit_path = tmp_path / "junit.xml"
    res = subprocess.run(
        [
            sys.executable, "-m", "pytest", str(sample),
            "-p", "tests.utils.ci_shard_plugin",
            f"--ci-shard-report={report_path}",
            f"--junitxml={junit_path}",
            "-p", "no:cacheprovider", "-q",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    report = cast(dict[str, object], json.loads(report_path.read_text(encoding="utf-8")))
    outcomes = cast(dict[str, dict[str, object]], report["node_outcomes"])
    assert outcomes[collected[0]]["outcome"] == "skipped"
    junit_root = ET.fromstring(junit_path.read_text(encoding="utf-8"))
    assert junit_root.find(".//testcase/skipped") is not None


def test_sharded_sysmon_run_matches_serial_outcomes_and_covered_lines_and_rejects_mutations(
    tmp_path: Path,
) -> None:
    targets = [
        "tests/suites/unit/test_local_stt_backend.py",
        "tests/suites/unit/test_backup_commit_marker.py",
    ]
    nodeids = ci_shard_tests.collect_nodeids(targets)
    assert len(nodeids) >= 6
    shards = ci_shard_tests.build_shards(nodeids, 2)
    assert all(shards)

    base_env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "COVERAGE_CORE": "sysmon",
    }

    # 1. Serial baseline with sysmon.
    serial_cov = tmp_path / "coverage.serial"
    serial_report = tmp_path / "serial-report.json"
    serial_res = subprocess.run(
        [
            sys.executable, "-m", "pytest", *targets,
            "--cov=therapy", "--cov-report=",
            f"--ci-shard-report={serial_report}",
            "-p", "no:cacheprovider", "-q",
        ],
        cwd=REPO_ROOT,
        env={**base_env, "COVERAGE_FILE": str(serial_cov)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert serial_res.returncode == 0, serial_res.stdout + serial_res.stderr
    serial_meta = cast(dict[str, object], json.loads(serial_report.read_text(encoding="utf-8")))
    serial_core = cast(dict[str, object], serial_meta["coverage_core"])
    assert serial_core["configured"] == "sysmon"
    assert serial_core["tracer"] == "SysMonitor"
    serial_outcomes = {
        nodeid: str(info["outcome"])
        for nodeid, info in cast(dict[str, dict[str, object]], serial_meta["node_outcomes"]).items()
    }
    serial_lines = _covered_lines(serial_cov)
    assert serial_lines

    # 2. Two-shard run with sysmon + shard manifests + shard reports.
    artifacts = tmp_path / "artifacts"
    for idx, shard_nodes in enumerate(shards, start=1):
        shard_dir = artifacts / f"ci-shard-{idx}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        manifest = shard_dir / f"manifest-{idx}.json"
        manifest.write_text(
            json.dumps({"shard_index": idx, "shard_count": 2, "nodeids": shard_nodes}),
            encoding="utf-8",
        )
        cov_file = shard_dir / f"coverage.shard-{idx}"
        report_file = shard_dir / f"shard-report-{idx}.json"
        res = subprocess.run(
            [
                sys.executable, "-m", "pytest", *targets,
                "--cov=therapy", "--cov-report=",
                f"--ci-shard-file={manifest}",
                f"--ci-shard-report={report_file}",
                "-p", "no:cacheprovider", "-q",
            ],
            cwd=REPO_ROOT,
            env={**base_env, "COVERAGE_FILE": str(cov_file)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stdout + res.stderr

    # 3. Aggregate and prove exact outcome and covered-line parity with serial baseline.
    cov_xml = tmp_path / "coverage.xml"
    summary = ci_shard_tests.verify_and_aggregate(
        expected_nodeids=nodeids,
        shard_count=2,
        artifacts_dir=artifacts,
        cov_min=0.0,
        cov_xml=cov_xml,
        cwd=REPO_ROOT,
    )
    assert summary["executed"] == len(nodeids)
    assert summary["node_outcomes"] == serial_outcomes
    assert cov_xml.is_file()
    cores = cast(dict[int, dict[str, object]], summary["coverage_cores"])
    assert all(info["tracer"] == "SysMonitor" for info in cores.values())
    combined_lines = _covered_lines(artifacts / ".coverage.combined")
    assert combined_lines == serial_lines

    # 4. Mutation proofs: every completeness, integrity, verdict, and floor violation must fail loudly.
    def copy_artifacts(name: str) -> Path:
        dest = tmp_path / name
        shutil.copytree(artifacts, dest)
        (dest / ".coverage.combined").unlink(missing_ok=True)
        return dest

    # 4a. Missing shard report.
    missing_rep = copy_artifacts("mut-missing-report")
    (missing_rep / "ci-shard-2" / "shard-report-2.json").unlink()
    with pytest.raises(RuntimeError, match="missing shard report"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=missing_rep,
            cov_min=0.0, cov_xml=tmp_path / "m1.xml", cwd=REPO_ROOT,
        )

    # 4b. Missing raw coverage file.
    missing_cov = copy_artifacts("mut-missing-cov")
    (missing_cov / "ci-shard-2" / "coverage.shard-2").unlink()
    with pytest.raises(RuntimeError, match="raw coverage"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=missing_cov,
            cov_min=0.0, cov_xml=tmp_path / "m2.xml", cwd=REPO_ROOT,
        )

    # 4c. Corrupt raw coverage database (plain text replacing SQLite DB).
    corrupt_cov = copy_artifacts("mut-corrupt-cov")
    (corrupt_cov / "ci-shard-2" / "coverage.shard-2").write_text("not a sqlite coverage db", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupt raw coverage"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=corrupt_cov,
            cov_min=0.0, cov_xml=tmp_path / "m2b.xml", cwd=REPO_ROOT,
        )

    # 4d. Duplicate node across shards.
    dup_dir = copy_artifacts("mut-duplicate")
    r1 = dup_dir / "ci-shard-1" / "shard-report-1.json"
    r2 = dup_dir / "ci-shard-2" / "shard-report-2.json"
    d1 = cast(dict[str, object], json.loads(r1.read_text(encoding="utf-8")))
    d2 = cast(dict[str, object], json.loads(r2.read_text(encoding="utf-8")))
    dup_node = next(iter(cast(dict[str, object], d1["node_outcomes"])))
    cast(dict[str, object], d2["node_outcomes"])[dup_node] = {"outcome": "passed", "total_s": 0.01}
    d2["selected"] = int(cast(int, d2["selected"])) + 1
    d2["executed"] = int(cast(int, d2["executed"])) + 1
    r2.write_text(json.dumps(d2), encoding="utf-8")
    with pytest.raises(RuntimeError, match="duplicate node"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=dup_dir,
            cov_min=0.0, cov_xml=tmp_path / "m3.xml", cwd=REPO_ROOT,
        )

    # 4e. Dropped node (union smaller than freshly collected set).
    drop_dir = copy_artifacts("mut-dropped")
    r1 = drop_dir / "ci-shard-1" / "shard-report-1.json"
    d1 = cast(dict[str, object], json.loads(r1.read_text(encoding="utf-8")))
    outcomes = cast(dict[str, object], d1["node_outcomes"])
    outcomes.pop(next(iter(outcomes)))
    d1["selected"] = len(outcomes)
    d1["executed"] = len(outcomes)
    r1.write_text(json.dumps(d1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing from shard union"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=drop_dir,
            cov_min=0.0, cov_xml=tmp_path / "m4.xml", cwd=REPO_ROOT,
        )

    # 4f. Inflated selected/executed count mismatching node_outcomes length.
    inflated_dir = copy_artifacts("mut-inflated-count")
    r1 = inflated_dir / "ci-shard-1" / "shard-report-1.json"
    d1 = cast(dict[str, object], json.loads(r1.read_text(encoding="utf-8")))
    d1["selected"] = 200
    d1["executed"] = 200
    r1.write_text(json.dumps(d1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="node_outcomes count"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=inflated_dir,
            cov_min=0.0, cov_xml=tmp_path / "m4b.xml", cwd=REPO_ROOT,
        )

    # 4g. Disallowed outcome string (e.g. "unexecuted").
    bad_outcome_dir = copy_artifacts("mut-bad-outcome")
    r1 = bad_outcome_dir / "ci-shard-1" / "shard-report-1.json"
    d1 = cast(dict[str, object], json.loads(r1.read_text(encoding="utf-8")))
    first_key = next(iter(cast(dict[str, dict[str, object]], d1["node_outcomes"])))
    cast(dict[str, dict[str, object]], d1["node_outcomes"])[first_key]["outcome"] = "unexecuted"
    r1.write_text(json.dumps(d1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="disallowed node outcome"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=bad_outcome_dir,
            cov_min=0.0, cov_xml=tmp_path / "m4c.xml", cwd=REPO_ROOT,
        )

    # 4h. VOID verdict on a shard.
    void_dir = copy_artifacts("mut-void")
    r1 = void_dir / "ci-shard-1" / "shard-report-1.json"
    d1 = cast(dict[str, object], json.loads(r1.read_text(encoding="utf-8")))
    d1["verdict"] = "VOID"
    d1["void"] = 1
    r1.write_text(json.dumps(d1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="verdict='VOID'"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=void_dir,
            cov_min=0.0, cov_xml=tmp_path / "m5.xml", cwd=REPO_ROOT,
        )

    # 4i. Combined coverage below floor fails hard.
    floor_dir = copy_artifacts("mut-floor")
    with pytest.raises(RuntimeError, match="coverage report failed"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=floor_dir,
            cov_min=100.0, cov_xml=tmp_path / "m6.xml", cwd=REPO_ROOT,
        )


def test_disk_monitor_samples_periodically_and_tracks_pytest_basetemp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    basetemp = tmp_path / "pytest-basetemp"
    basetemp.mkdir()
    (basetemp / "blob").write_bytes(b"x" * 4096)
    rc = ci_shard_tests.run_with_disk_monitor(
        [sys.executable, "-c", "import time; time.sleep(0.25)"],
        interval_s=0.08,
        basetemp=basetemp,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "=== disk telemetry: before-tests ===" in out
    assert "=== disk telemetry: during-tests-1 ===" in out
    assert "=== disk telemetry: after-tests ===" in out
    assert str(basetemp) in out


def test_ci_workflow_pins_actions_enables_sysmon_and_never_skips_quality_gate() -> None:
    workflow_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    workflow = cast(dict[str, object], yaml.safe_load(workflow_text))
    jobs = cast(dict[str, dict[str, object]], workflow["jobs"])
    assert {"static", "test", "quality"} <= set(jobs)

    # All third-party actions must be pinned to 40-hex commit SHAs.
    sha_pin = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    for job_name, job in jobs.items():
        for step in cast(list[dict[str, object]], job["steps"]):
            if "uses" in step:
                uses = str(step["uses"])
                assert sha_pin.fullmatch(uses), f"unpinned action in {job_name}: {uses}"

    test_job = jobs["test"]
    strategy = cast(dict[str, object], test_job["strategy"])
    assert strategy["fail-fast"] is False
    matrix = cast(dict[str, object], strategy["matrix"])
    assert matrix["shard"] == [1, 2, 3, 4]

    run_step = next(
        step for step in cast(list[dict[str, object]], test_job["steps"])
        if "sysmon" in str(step.get("name", ""))
    )
    env = cast(dict[str, object], run_step["env"])
    assert env["COVERAGE_CORE"] == "sysmon"
    assert "ci_shard_tests.py run" in str(run_step["run"])
    assert "--basetemp" in str(run_step["run"])

    upload_step = next(
        step for step in cast(list[dict[str, object]], test_job["steps"])
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    )
    assert upload_step.get("if") == "always()"
    assert cast(dict[str, object], upload_step["with"])["include-hidden-files"] is True

    quality_job = jobs["quality"]
    assert quality_job["name"] == "Lint, types, and tests"
    assert set(cast(list[str], quality_job["needs"])) == {"static", "test"}
    # Never let a failed upstream job skip the required combined check.
    assert quality_job.get("if") == "always()"
    first_step = cast(list[dict[str, object]], quality_job["steps"])[0]
    first_env = cast(dict[str, object], first_step["env"])
    assert first_env["STATIC_RESULT"] == "${{ needs.static.result }}"
    assert first_env["TEST_RESULT"] == "${{ needs.test.result }}"
    assert '!= "success"' in str(first_step["run"])
