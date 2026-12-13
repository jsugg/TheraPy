"""Verify deterministic CI sharding, sysmon coverage parity, and aggregator failure gates."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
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


def test_two_shard_reproducer_fails_independently_for_zero_lines_and_xpass_teardown_skip(
    tmp_path: Path,
) -> None:
    pkg_dir = tmp_path / "sample_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "mod.py").write_text(
        "def covered_fn() -> int:\n"
        "    return 42\n",
        encoding="utf-8",
    )

    test_s1 = tmp_path / "test_s1.py"
    test_s1.write_text(
        "def test_covers_module() -> None:\n"
        "    from sample_pkg.mod import covered_fn\n"
        "    assert covered_fn() == 42\n",
        encoding="utf-8",
    )
    test_s2_zero = tmp_path / "test_s2_zero.py"
    test_s2_zero.write_text(
        "def test_executes_zero_measured_lines() -> None:\n"
        "    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )
    test_s2_xpass = tmp_path / "test_s2_xpass.py"
    test_s2_xpass.write_text(
        "import pytest\n"
        "@pytest.fixture\n"
        "def skip_in_teardown():\n"
        "    yield\n"
        "    pytest.skip('teardown skip after xpass')\n"
        "@pytest.mark.xfail(reason='non-strict unexpected pass')\n"
        "def test_xpass_with_teardown_skip(skip_in_teardown) -> None:\n"
        "    from sample_pkg.mod import covered_fn\n"
        "    assert covered_fn() == 42\n",
        encoding="utf-8",
    )
    test_s2_clean = tmp_path / "test_s2_clean.py"
    test_s2_clean.write_text(
        "def test_clean_second_shard() -> None:\n"
        "    from sample_pkg.mod import covered_fn\n"
        "    assert covered_fn() == 42\n",
        encoding="utf-8",
    )

    py_env = {
        **os.environ,
        "PYTHONPATH": f"{tmp_path}{os.pathsep}{REPO_ROOT / 'src'}",
        "COVERAGE_CORE": "sysmon",
    }

    def run_pair(name: str, second_file: Path) -> tuple[Path, list[str], dict[str, object]]:
        pair_targets = [str(test_s1), str(second_file)]
        collected = ci_shard_tests.collect_nodeids(pair_targets, cwd=REPO_ROOT)
        assert len(collected) == 2
        artifacts = tmp_path / f"artifacts-{name}"
        second_report_data: dict[str, object] = {}
        for idx, nodeid in enumerate(collected, start=1):
            shard_dir = artifacts / f"ci-shard-{idx}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            manifest = shard_dir / f"manifest-{idx}.json"
            manifest.write_text(
                json.dumps({"shard_index": idx, "shard_count": 2, "nodeids": [nodeid]}),
                encoding="utf-8",
            )
            cov_file = shard_dir / f"coverage.shard-{idx}"
            report_file = shard_dir / f"shard-report-{idx}.json"
            res = subprocess.run(
                [
                    sys.executable, "-m", "pytest", *pair_targets,
                    "-p", "tests.utils.ci_shard_plugin",
                    f"--cov={pkg_dir}", "--cov-report=",
                    f"--ci-shard-file={manifest}",
                    f"--ci-shard-report={report_file}",
                    "-p", "no:cacheprovider", "-q",
                ],
                cwd=REPO_ROOT,
                env={**py_env, "COVERAGE_FILE": str(cov_file)},
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, res.stdout + res.stderr
            if idx == 2:
                second_report_data = cast(
                    dict[str, object], json.loads(report_file.read_text(encoding="utf-8"))
                )
        return artifacts, collected, second_report_data

    # 1. Healthy two-shard control passes the 85% floor with SysMonitor required.
    clean_artifacts, clean_nodes, _ = run_pair("clean", test_s2_clean)
    clean_summary = ci_shard_tests.verify_and_aggregate(
        expected_nodeids=clean_nodes,
        shard_count=2,
        artifacts_dir=clean_artifacts,
        cov_min=85.0,
        cov_xml=tmp_path / "clean.xml",
        expected_coverage_core="sysmon",
        cwd=REPO_ROOT,
    )
    assert clean_summary["executed"] == 2

    # 2. Genuine pytest-cov SQLite DB with a measured filename and zero executed lines fails.
    zero_artifacts, zero_nodes, _ = run_pair("zero-lines", test_s2_zero)
    zero_db = coverage.CoverageData(basename=str(zero_artifacts / "ci-shard-2" / "coverage.shard-2"))
    zero_db.read()
    zero_files = zero_db.measured_files()
    assert zero_files, "expected pytest-cov to record at least one measured filename"
    assert sum(len(zero_db.lines(f) or ()) for f in zero_files) == 0
    with pytest.raises(RuntimeError, match="zero measured lines"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=zero_nodes,
            shard_count=2,
            artifacts_dir=zero_artifacts,
            cov_min=85.0,
            cov_xml=tmp_path / "zero.xml",
            expected_coverage_core="sysmon",
            cwd=REPO_ROOT,
        )

    # 3. Non-strict XPASS followed by teardown skip stays 'xpassed' and fails aggregation.
    xpass_artifacts, xpass_nodes, xpass_report = run_pair("xpass-teardown", test_s2_xpass)
    xpass_outcomes = cast(dict[str, dict[str, object]], xpass_report["node_outcomes"])
    assert xpass_outcomes[xpass_nodes[1]]["outcome"] == "xpassed"
    with pytest.raises(RuntimeError, match="disallowed node outcome"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=xpass_nodes,
            shard_count=2,
            artifacts_dir=xpass_artifacts,
            cov_min=85.0,
            cov_xml=tmp_path / "xpass.xml",
            expected_coverage_core="sysmon",
            cwd=REPO_ROOT,
        )


def test_sharded_sysmon_run_matches_serial_outcomes_and_covered_lines_and_rejects_mutations(
    tmp_path: Path,
) -> None:
    targets = [
        "tests/suites/unit/test_language_choice.py",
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
        expected_coverage_core="sysmon",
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

    # 4c2. Valid SQLite coverage database with a measured filename but zero executed lines.
    zero_lines_cov = copy_artifacts("mut-zero-lines-cov")
    zero_cov_path = zero_lines_cov / "ci-shard-2" / "coverage.shard-2"
    zero_cov_path.unlink()
    empty_lines_db = coverage.CoverageData(basename=str(zero_cov_path))
    empty_lines_db.add_lines({str(REPO_ROOT / "src" / "therapy" / "__init__.py"): []})
    empty_lines_db.write()
    with pytest.raises(RuntimeError, match="zero measured lines"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=zero_lines_cov,
            cov_min=0.0, cov_xml=tmp_path / "m2c.xml", cwd=REPO_ROOT,
        )

    # 4c3. Valid SQLite coverage database containing only synthetic line 0 (empty __init__.py).
    line_zero_cov = copy_artifacts("mut-line-zero-cov")
    line_zero_path = line_zero_cov / "ci-shard-2" / "coverage.shard-2"
    line_zero_path.unlink()
    line_zero_db = coverage.CoverageData(basename=str(line_zero_path))
    line_zero_db.add_lines({str(REPO_ROOT / "src" / "therapy" / "__init__.py"): [0]})
    line_zero_db.write()
    with pytest.raises(RuntimeError, match="zero measured lines"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=line_zero_cov,
            cov_min=0.0, cov_xml=tmp_path / "m2d.xml", cwd=REPO_ROOT,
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

    # 4j. Missing coverage_core fails when sysmon is required.
    missing_core_dir = copy_artifacts("mut-missing-core")
    r1 = missing_core_dir / "ci-shard-1" / "shard-report-1.json"
    d1 = cast(dict[str, object], json.loads(r1.read_text(encoding="utf-8")))
    d1.pop("coverage_core", None)
    r1.write_text(json.dumps(d1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="coverage_core"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=missing_core_dir,
            cov_min=0.0, cov_xml=tmp_path / "m7.xml", expected_coverage_core="sysmon", cwd=REPO_ROOT,
        )

    # 4k. Configured sysmon but wrong observed tracer (CTracer instead of SysMonitor) fails.
    wrong_tracer_dir = copy_artifacts("mut-wrong-tracer")
    r1 = wrong_tracer_dir / "ci-shard-1" / "shard-report-1.json"
    d1 = cast(dict[str, object], json.loads(r1.read_text(encoding="utf-8")))
    d1["coverage_core"] = {"configured": "sysmon", "tracer": "CTracer"}
    r1.write_text(json.dumps(d1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="coverage_core"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=wrong_tracer_dir,
            cov_min=0.0, cov_xml=tmp_path / "m8.xml", expected_coverage_core="sysmon", cwd=REPO_ROOT,
        )

    # 4l. Right observed tracer but wrong configured core fails.
    wrong_cfg_dir = copy_artifacts("mut-wrong-config")
    r1 = wrong_cfg_dir / "ci-shard-1" / "shard-report-1.json"
    d1 = cast(dict[str, object], json.loads(r1.read_text(encoding="utf-8")))
    d1["coverage_core"] = {"configured": "ctrace", "tracer": "SysMonitor"}
    r1.write_text(json.dumps(d1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="coverage_core"):
        ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids, shard_count=2, artifacts_dir=wrong_cfg_dir,
            cov_min=0.0, cov_xml=tmp_path / "m9.xml", expected_coverage_core="sysmon", cwd=REPO_ROOT,
        )


def test_canonical_cov_min_tracks_makefile_floor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    canonical = ci_shard_tests.read_canonical_cov_min()
    makefile_text = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "--cov-fail-under=$(COV_MIN)" in makefile_text

    if shutil.which("make") is not None:
        clean_env = {
            key: value
            for key, value in os.environ.items()
            if key not in {"COV_MIN", "MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES"}
        }
        make_default = subprocess.run(
            ["make", "-n", "coverage"],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=True,
        )
        default_match = re.search(r"--cov-fail-under=([0-9]+(?:\.[0-9]+)?)", make_default.stdout)
        assert default_match is not None, make_default.stdout
        assert canonical == float(default_match.group(1))

        make_override = subprocess.run(
            ["make", "-n", "coverage", "COV_MIN=90"],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=True,
        )
        override_match = re.search(r"--cov-fail-under=([0-9]+(?:\.[0-9]+)?)", make_override.stdout)
        assert override_match is not None, make_override.stdout
        assert float(override_match.group(1)) == 90.0

    # Exercise the aggregate CLI default (no --cov-min) against a 7/8 (87.5%) sample package:
    # passes with an 85% fixture Makefile and fails when the fixture Makefile ratchets to 90%.
    floor_pkg = tmp_path / "floor_pkg"
    floor_pkg.mkdir()
    (floor_pkg / "mod.py").write_text(
        "def run_part_one() -> int:\n"
        "    a = 1\n"
        "    b = 2\n"
        "    return a + b\n"
        "def run_part_two(branch: bool) -> int:\n"
        "    if branch:\n"
        "        return 10\n"
        "    return 20\n",
        encoding="utf-8",
    )
    t1 = tmp_path / "test_floor_1.py"
    t1.write_text(
        "def test_one() -> None:\n"
        "    from floor_pkg.mod import run_part_one\n"
        "    assert run_part_one() == 3\n",
        encoding="utf-8",
    )
    t2 = tmp_path / "test_floor_2.py"
    t2.write_text(
        "def test_two() -> None:\n"
        "    from floor_pkg.mod import run_part_two\n"
        "    assert run_part_two(False) == 20\n",
        encoding="utf-8",
    )
    targets = [str(t1), str(t2)]
    collected = ci_shard_tests.collect_nodeids(targets, cwd=REPO_ROOT)
    assert len(collected) == 2
    artifacts = tmp_path / "floor-artifacts"
    py_env = {
        **os.environ,
        "PYTHONPATH": f"{tmp_path}{os.pathsep}{REPO_ROOT / 'src'}",
        "COVERAGE_CORE": "sysmon",
    }
    for idx, nodeid in enumerate(collected, start=1):
        shard_dir = artifacts / f"ci-shard-{idx}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        manifest = shard_dir / f"manifest-{idx}.json"
        manifest.write_text(
            json.dumps({"shard_index": idx, "shard_count": 2, "nodeids": [nodeid]}),
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                sys.executable, "-m", "pytest", *targets,
                "-p", "tests.utils.ci_shard_plugin",
                f"--cov={floor_pkg}", "--cov-report=",
                f"--ci-shard-file={manifest}",
                f"--ci-shard-report={shard_dir / f'shard-report-{idx}.json'}",
                "-p", "no:cacheprovider", "-q",
            ],
            cwd=REPO_ROOT,
            env={**py_env, "COVERAGE_FILE": str(shard_dir / f"coverage.shard-{idx}")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stdout + res.stderr

    # Independent 85% fixture Makefile passes through the real CLI without --cov-min.
    baseline_mk = tmp_path / "Makefile.85"
    baseline_mk.write_text("COV_MIN ?= 85\n", encoding="utf-8")
    assert ci_shard_tests.main([
        "aggregate",
        "--shards", "2",
        "--artifacts-dir", str(artifacts),
        "--makefile", str(baseline_mk),
        "--require-coverage-core", "sysmon",
        "--cov-xml", str(tmp_path / "floor-85.xml"),
        *targets,
    ]) == 0

    # Ratcheted 90% fixture Makefile fails through the real CLI without --cov-min.
    ratcheted = tmp_path / "Makefile.90"
    ratcheted.write_text("COV_MIN ?= 90\n", encoding="utf-8")
    assert ci_shard_tests.read_canonical_cov_min(ratcheted) == 90.0
    with pytest.raises(RuntimeError, match=r"coverage report failed \(floor 90\.0%"):
        ci_shard_tests.main([
            "aggregate",
            "--shards", "2",
            "--artifacts-dir", str(artifacts),
            "--makefile", str(ratcheted),
            "--require-coverage-core", "sysmon",
            "--cov-xml", str(tmp_path / "floor-ratchet.xml"),
            *targets,
        ])

    # Independently verify the live repo Makefile default (no --makefile, no --cov-min)
    # on a 100%-covered fixture so raising repo COV_MIN to 90 never breaks this test.
    full_pkg = tmp_path / "full_pkg"
    full_pkg.mkdir()
    (full_pkg / "mod.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    f1 = tmp_path / "test_full_1.py"
    f1.write_text("def test_a() -> None:\n    from full_pkg.mod import ok\n    assert ok() == 1\n", encoding="utf-8")
    f2 = tmp_path / "test_full_2.py"
    f2.write_text("def test_b() -> None:\n    from full_pkg.mod import ok\n    assert ok() == 1\n", encoding="utf-8")
    full_targets = [str(f1), str(f2)]
    full_collected = ci_shard_tests.collect_nodeids(full_targets, cwd=REPO_ROOT)
    full_artifacts = tmp_path / "full-artifacts"
    for idx, nodeid in enumerate(full_collected, start=1):
        shard_dir = full_artifacts / f"ci-shard-{idx}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        manifest = shard_dir / f"manifest-{idx}.json"
        manifest.write_text(
            json.dumps({"shard_index": idx, "shard_count": 2, "nodeids": [nodeid]}),
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                sys.executable, "-m", "pytest", *full_targets,
                "-p", "tests.utils.ci_shard_plugin",
                f"--cov={full_pkg}", "--cov-report=",
                f"--ci-shard-file={manifest}",
                f"--ci-shard-report={shard_dir / f'shard-report-{idx}.json'}",
                "-p", "no:cacheprovider", "-q",
            ],
            cwd=REPO_ROOT,
            env={**py_env, "COVERAGE_FILE": str(shard_dir / f"coverage.shard-{idx}")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stdout + res.stderr

    capsys.readouterr()
    assert ci_shard_tests.main([
        "aggregate",
        "--shards", "2",
        "--artifacts-dir", str(full_artifacts),
        "--require-coverage-core", "sysmon",
        "--cov-xml", str(tmp_path / "full-live.xml"),
        *full_targets,
    ]) == 0
    cli_out = capsys.readouterr().out
    summary_json = cli_out.split("=== CI shard verification summary ===", 1)[1].strip()
    summary = cast(dict[str, object], json.loads(summary_json))
    assert summary["cov_min"] == canonical


def test_disk_monitor_samples_periodically_and_tracks_pytest_basetemp(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    basetemp = tmp_path / "pytest-basetemp"
    basetemp.mkdir()
    (basetemp / "blob").write_bytes(b"x" * 4096)

    fake_tmp = tmp_path / "fake-tmp"
    pytest_of = fake_tmp / "pytest-of-ci-runner"
    pytest_of.mkdir(parents=True)
    (pytest_of / "blob").write_bytes(b"y" * 4096)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(fake_tmp))

    real_run = subprocess.run
    observed_df: list[tuple[list[str], str]] = []

    def spy_run(cmd: object, *args: object, **kwargs: object) -> subprocess.CompletedProcess[object]:
        completed = cast(
            subprocess.CompletedProcess[object],
            real_run(cmd, *args, **kwargs),  # type: ignore[call-overload]
        )
        if isinstance(cmd, list):
            cmd_list = [str(part) for part in cast(list[object], cmd)]
            if cmd_list and cmd_list[0] == "df":
                observed_df.append((cmd_list, str(completed.stdout or "")))
        return completed

    monkeypatch.setattr(ci_shard_tests.subprocess, "run", spy_run)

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
    # Platform-independent proof that both byte (df -h /) and inode (df -i /) sampling ran
    # and emitted real tables (GNU Linux: Use%/IUse%, macOS BSD: Capacity/%iused).
    df_h_outputs = [stdout for cmd, stdout in observed_df if cmd == ["df", "-h", "/"]]
    df_i_outputs = [stdout for cmd, stdout in observed_df if cmd == ["df", "-i", "/"]]
    assert df_h_outputs
    assert all(len(s.splitlines()) >= 2 for s in df_h_outputs)
    assert df_i_outputs
    assert all(len(s.splitlines()) >= 2 for s in df_i_outputs)
    assert re.search(r"(?:Use%|Capacity)", out) is not None
    assert re.search(r"(?:IUse%|%iused|Inodes|iused)", out) is not None
    assert str(basetemp) in out
    assert str(pytest_of) in out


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

    # Static job must run this regression suite so CI guards its own sharding invariants.
    static_steps = cast(list[dict[str, object]], jobs["static"]["steps"])
    assert any(
        "tests/suites/meta/test_ci_sharding.py" in str(step.get("run", ""))
        for step in static_steps
    )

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
    run_script = str(run_step["run"])
    expected_basetemp = "${{ runner.temp }}/pytest-shard-${{ matrix.shard }}"
    assert "ci_shard_tests.py run" in run_script
    assert f'--basetemp "{expected_basetemp}"' in run_script
    assert f'--basetemp="{expected_basetemp}"' in run_script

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
    quality_steps = cast(list[dict[str, object]], quality_job["steps"])
    first_step = quality_steps[0]
    first_env = cast(dict[str, object], first_step["env"])
    assert first_env["STATIC_RESULT"] == "${{ needs.static.result }}"
    assert first_env["TEST_RESULT"] == "${{ needs.test.result }}"

    # Execute the actual gate shell script across all 16 upstream result pairs.
    gate_script = str(first_step["run"])
    statuses = ("success", "failure", "cancelled", "skipped")
    for static_res in statuses:
        for test_res in statuses:
            proc = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", gate_script],
                env={**os.environ, "STATIC_RESULT": static_res, "TEST_RESULT": test_res},
                capture_output=True,
                text=True,
                check=False,
            )
            if static_res == "success" and test_res == "success":
                assert proc.returncode == 0, (static_res, test_res, proc.stdout, proc.stderr)
            else:
                assert proc.returncode != 0, (static_res, test_res, proc.stdout, proc.stderr)

    # Both test and quality jobs collect the full unit+integration suite, so both must
    # provision the native shared libraries (libGL/glib/xcb/atomic) before collection.
    for job_key in ("test", "quality"):
        job_steps = cast(list[dict[str, object]], jobs[job_key]["steps"])
        deps_idx = next(
            (
                idx for idx, step in enumerate(job_steps)
                if all(
                    lib in str(step.get("run", ""))
                    for lib in ("libatomic1", "libgl1", "libglib2.0-0t64", "libxcb1")
                )
            ),
            None,
        )
        collect_idx = next(
            idx for idx, step in enumerate(job_steps)
            if "ci_shard_tests.py " in str(step.get("run", ""))
        )
        assert deps_idx is not None, f"{job_key} job must install native collection libraries"
        assert deps_idx < collect_idx, f"{job_key} must install native libraries before collection"

    aggregate_step = next(
        step for step in quality_steps
        if "ci_shard_tests.py aggregate" in str(step.get("run", ""))
    )
    agg_script = str(aggregate_step["run"])
    assert "--require-coverage-core sysmon" in agg_script
    assert "--cov-min" not in agg_script

    # Container meta lane (`make test-meta` and worktree helper) must see live files.
    compose_data = cast(
        dict[str, object],
        yaml.safe_load((REPO_ROOT / "compose.yaml").read_text(encoding="utf-8")),
    )
    services = cast(dict[str, dict[str, object]], compose_data["services"])
    volumes = [str(v) for v in cast(list[object], services["therapy"]["volumes"])]
    required_mounts = ("compose.yaml", "Makefile", ".github/workflows/ci.yml")
    for rel_path in required_mounts:
        assert f"./{rel_path}:/app/{rel_path}:ro" in volumes

    helper_text = (REPO_ROOT / "tests" / "scripts" / "worktree_container_pytest.sh").read_text(
        encoding="utf-8",
    )
    mount_match = re.search(r"^for path in ([^;]+); do$", helper_text, re.M)
    assert mount_match is not None
    helper_paths = set(mount_match.group(1).split())
    assert set(required_mounts) <= helper_paths
    assert 'mounts+=(-v "$worktree/$path:/app/$path:ro")' in helper_text


def test_attention_isolation_prevents_conversation_end_from_stalling_later_tests(
    tmp_path: Path,
) -> None:
    prior = tmp_path / "test_prior_conversation_end.py"
    prior.write_text(
        "from therapy.voice import attention\n"
        "def test_ends_conversation() -> None:\n"
        "    attention.the_conversation_ended()\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            str(prior),
            "tests/suites/integration/test_the_housekeeping_waits_while_i_wait_for_an_answer.py"
            "::test_nothing_is_held_up_when_i_am_not_waiting_for_anything",
            "tests/suites/integration/test_the_housekeeping_waits_while_i_am_still_connecting.py"
            "::test_the_summary_of_my_last_chat_waits_while_my_next_one_connects",
            "-p", "no:cacheprovider", "-q",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_spoken_turn_test_allows_cold_ci_hub_download_only_when_network_enabled() -> None:
    source = (
        REPO_ROOT / "tests" / "suites" / "integration" / "test_voice_turn_pipeline.py"
    ).read_text(encoding="utf-8")
    anchor = "def test_a_spoken_turn_becomes_the_words_that_were_spoken("
    body = source.split(anchor, 1)[1][:1500]
    assert 'if os.environ.get("THERAPY_TESTS_ALLOW_NETWORK") != "1":' in body
    assert 'monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)' in body
