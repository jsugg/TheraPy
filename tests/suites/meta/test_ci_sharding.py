"""Verify deterministic CI sharding, sysmon coverage parity, and aggregator failure gates."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import cast
from unittest.mock import patch

import coverage
import pytest
import yaml

from tests.scripts import ci_apt, ci_shard_tests, fetch_test_models
from tests.suites.dom import known_failures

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

    # Across 8 shards, each 8-root group lands exactly once per shard.
    shards8 = ci_shard_tests.build_shards(nodeids, 8)
    assert len(shards8) == 8
    assert {n for shard in shards8 for n in shard} == set(nodeids)
    for shard in shards8:
        depth_one = [
            n for n in shard
            if "::test_declared_root_exhausts_depth_one_with_all_invariants[" in n
        ]
        field_damage = [
            n for n in shard
            if "::test_field_damage_enumerates_every_populated_record_field[" in n
        ]
        assert len(depth_one) == 1
        assert len(field_damage) == 1


def test_heavy_node_split_files_are_fixture_safe_and_spread_across_shards(tmp_path: Path) -> None:
    expected_heavy = {
        "tests/suites/integration/test_streamed_reply_barge_in_matrix.py",
        "tests/suites/integration/test_memory_wave1_contracts.py",
        "tests/suites/integration/test_immediate_memory_wave0.py",
        "tests/suites/integration/test_streaming_reply_pipeline.py",
    }
    assert expected_heavy <= ci_shard_tests.NODE_SPLIT_FILES
    for rel_path in sorted(ci_shard_tests.NODE_SPLIT_FILES):
        assert rel_path in ci_shard_tests.FILE_WEIGHTS_S, rel_path
        assert ci_shard_tests.file_is_safe_to_node_split(Path(rel_path)), (
            f"NODE_SPLIT_FILES entry has non-function-scoped fixtures or is unreadable: {rel_path}"
        )

    # Verify barge-in matrix nodes split evenly across 8 shards without importing native libs.
    barge_in = [
        f"tests/suites/integration/test_streamed_reply_barge_in_matrix.py::test_cell[{idx}]"
        for idx in range(303)
    ]
    shards = ci_shard_tests.build_shards(barge_in, 8)
    assert len(shards) == 8
    assert {n for shard in shards for n in shard} == set(barge_in)
    assert sum(len(shard) for shard in shards) == len(barge_in)
    counts = [len(shard) for shard in shards]
    assert max(counts) - min(counts) <= 2, counts

    cache = tmp_path / "node-timings.json"
    cold = ci_shard_tests.build_shards(barge_in, 10, timings=ci_shard_tests.load_timings(cache))
    cache.write_text("{invalid", encoding="utf-8")
    assert ci_shard_tests.build_shards(barge_in, 10, timings=ci_shard_tests.load_timings(cache)) == cold
    timings = {node: 11.0 + i % 3 for i, node in enumerate(barge_in)}
    cache.write_text(json.dumps(timings), encoding="utf-8")
    warm, loads, _ = ci_shard_tests.build_shard_plan(barge_in, 10, timings=ci_shard_tests.load_timings(cache))
    assert sum(loads) == sum(timings.values())
    assert max(loads) - min(loads) <= max(timings.values())
    for plan in (cold, warm):
        assert len(plan) == 10
        assert all(plan)
        assert sorted(node for shard in plan for node in shard) == sorted(barge_in)


def test_path_filter_classifies_docs_vs_code_and_fails_closed(tmp_path: Path) -> None:
    for doc_path in (
        "docs/architecture.md",
        "docs/diagrams/flow.svg",
        "README.md",
        "AGENTS.md",
        ".local/notes.txt",
        "LICENSE",
    ):
        assert ci_shard_tests.is_docs_only_path(doc_path), doc_path

    for code_path in (
        ".github/workflows/ci.yml",
        ".github/PULL_REQUEST_TEMPLATE.md",
        "docs/observability.md",
        "docs/voice-stream-v2.md",
        "deploy/vps/README.md",
        "tests/suites/topology/README.md",
        "src/therapy/server/app.py",
        "tests/conftest.py",
        "pyproject.toml",
        "uv.lock",
        "Makefile",
        "scripts/check.py",
        "typings/custom.pyi",
        "",
        "/etc/passwd",
        "../README.md",
    ):
        assert not ci_shard_tests.is_docs_only_path(code_path), code_path

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        res = subprocess.run(
            ["git", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test User")
    (repo / "src").mkdir()
    (repo / "docs").mkdir()
    (repo / ".github" / "workflows").mkdir(parents=True)
    (repo / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "chore: init")
    c_base = git("rev-parse", "HEAD")

    # Docs-only commit skips tests.
    (repo / "docs" / "guide.md").write_text("# Guide v2\n", encoding="utf-8")
    (repo / "README.md").write_text("# Readme\n", encoding="utf-8")
    (repo / "LICENSE").write_text("MIT\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "docs: update guide")
    c_docs = git("rev-parse", "HEAD")
    run_docs, _, changed_docs = ci_shard_tests.should_run_tests(c_base, c_docs, cwd=repo)
    assert run_docs is False
    assert set(changed_docs) == {"docs/guide.md", "README.md", "LICENSE"}

    # Code commit runs tests.
    (repo / "src" / "mod.py").write_text("x = 2\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "fix: update mod")
    c_code = git("rev-parse", "HEAD")
    run_code, _, _ = ci_shard_tests.should_run_tests(c_docs, c_code, cwd=repo)
    assert run_code is True

    # Workflow change mixed with docs still runs tests.
    (repo / "docs" / "guide.md").write_text("# Guide v3\n", encoding="utf-8")
    (repo / ".github" / "workflows" / "ci.yml").write_text("name: CI\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "ci: touch workflow")
    c_wf = git("rev-parse", "HEAD")
    run_wf, _, _ = ci_shard_tests.should_run_tests(c_code, c_wf, cwd=repo)
    assert run_wf is True

    # Renaming a code/test file into docs/ must still trigger tests in both diff modes
    # (git diff --no-renames reports the deleted source path too).
    (repo / "tests").mkdir()
    (repo / "tests" / "test_moved.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "test: add movable test")
    c_before_mv = git("rev-parse", "HEAD")
    git("mv", "tests/test_moved.py", "docs/moved.md")
    git("commit", "-m", "docs: move test into docs")
    c_after_mv = git("rev-parse", "HEAD")
    for mode in ("three-dot", "two-dot"):
        run_mv, _, changed_mv = ci_shard_tests.should_run_tests(
            c_before_mv, c_after_mv, diff_mode=mode, cwd=repo,
        )
        assert run_mv is True, (mode, changed_mv)
        assert "tests/test_moved.py" in changed_mv, (mode, changed_mv)

    # Empty commit fails closed to run_tests=True.
    git("commit", "--allow-empty", "-m", "chore: empty")
    c_empty = git("rev-parse", "HEAD")
    run_empty, _, _ = ci_shard_tests.should_run_tests(c_after_mv, c_empty, cwd=repo)
    assert run_empty is True

    # Missing, zeroed, malformed, or unreachable base SHA fails closed to run_tests=True.
    for bad_base in (None, "", "0" * 40, "f" * 40, "HEAD~1"):
        run_bad, _, _ = ci_shard_tests.should_run_tests(bad_base, c_docs, cwd=repo)
        assert run_bad is True, bad_base

    # CLI writes GITHUB_OUTPUT cleanly for both docs-only and fail-closed paths.
    gh_out_docs = tmp_path / "gh_docs.out"
    assert ci_shard_tests.main([
        "changes",
        "--cwd", str(repo),
        "--base", c_base,
        "--head", c_docs,
        "--diff-mode", "two-dot",
        "--github-output", str(gh_out_docs),
    ]) == 0
    assert gh_out_docs.read_text(encoding="utf-8").strip() == "run_tests=false"

    gh_out_fallback = tmp_path / "gh_fallback.out"
    assert ci_shard_tests.main([
        "changes",
        "--cwd", str(repo),
        "--base", "0" * 40,
        "--head", c_docs,
        "--github-output", str(gh_out_fallback),
    ]) == 0
    assert gh_out_fallback.read_text(encoding="utf-8").strip() == "run_tests=true"


def test_dynamic_timings_and_auto_node_splitting(tmp_path: Path) -> None:
    safe_file = tmp_path / "test_heavy_safe.py"
    safe_file.write_text(
        "import pytest\n"
        "@pytest.fixture\n"
        "def fn_only():\n"
        "    return 1\n"
        + "".join(f"def test_s{i}(fn_only):\n    assert fn_only == 1\n" for i in range(8)),
        encoding="utf-8",
    )
    mod_file = tmp_path / "test_heavy_module_fixture.py"
    mod_file.write_text(
        "import pytest\n"
        "@pytest.fixture(scope='module')\n"
        "def shared_mod():\n"
        "    return 1\n"
        + "".join(f"def test_m{i}(shared_mod):\n    assert shared_mod == 1\n" for i in range(4)),
        encoding="utf-8",
    )
    light_file = tmp_path / "test_light.py"
    light_file.write_text(
        "".join(f"def test_l{i}():\n    assert True\n" for i in range(4)),
        encoding="utf-8",
    )

    assert ci_shard_tests.file_is_safe_to_node_split(safe_file, repo_root=tmp_path) is True
    assert ci_shard_tests.file_is_safe_to_node_split(mod_file, repo_root=tmp_path) is False
    assert ci_shard_tests.file_is_safe_to_node_split(tmp_path / "missing.py", repo_root=tmp_path) is False

    nodeids = (
        [f"test_heavy_safe.py::test_s{i}" for i in range(8)]
        + [f"test_heavy_module_fixture.py::test_m{i}" for i in range(4)]
        + [f"test_light.py::test_l{i}" for i in range(4)]
    )
    timings: dict[str, float] = {
        **{f"test_heavy_safe.py::test_s{i}": 20.0 for i in range(8)},
        **{f"test_heavy_module_fixture.py::test_m{i}": 15.0 for i in range(4)},
        **{f"test_light.py::test_l{i}": 1.0 for i in range(4)},
    }
    shards, loads, auto_split = ci_shard_tests.build_shard_plan(
        nodeids, 4, timings=timings, repo_root=tmp_path,
    )
    assert "test_heavy_safe.py" in auto_split
    assert "test_heavy_module_fixture.py" not in auto_split
    assert "test_light.py" not in auto_split

    # Safe heavy file spread across multiple shards; module-fixture file stayed whole in one shard.
    safe_shards = {
        idx for idx, shard in enumerate(shards)
        if any(n.startswith("test_heavy_safe.py::") for n in shard)
    }
    mod_shards = {
        idx for idx, shard in enumerate(shards)
        if any(n.startswith("test_heavy_module_fixture.py::") for n in shard)
    }
    light_shards = {
        idx for idx, shard in enumerate(shards)
        if any(n.startswith("test_light.py::") for n in shard)
    }
    assert len(safe_shards) >= 3
    assert len(mod_shards) == 1
    assert len(light_shards) == 1
    assert max(loads) <= 64.0

    # Missing or corrupt timings JSON falls back gracefully to empty dict.
    assert ci_shard_tests.load_timings(tmp_path / "nonexistent.json") == {}
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    assert ci_shard_tests.load_timings(corrupt) == {}


def test_plan_all_manifest_files_and_write_timings_end_to_end(tmp_path: Path) -> None:
    targets = [
        "tests/suites/unit/test_language_choice.py",
        "tests/suites/unit/test_backup_commit_marker.py",
    ]
    plan_dir = tmp_path / "ci-plan"
    assert ci_shard_tests.main([
        "plan-all",
        "--shards", "2",
        "--out-dir", str(plan_dir),
        *targets,
    ]) == 0
    expected_plan = plan_dir / "expected-nodeids.json"
    assert expected_plan.is_file()
    expected_nodes = cast(list[str], json.loads(expected_plan.read_text(encoding="utf-8")))
    assert len(expected_nodes) >= 6

    artifacts = tmp_path / "artifacts"
    base_env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "COVERAGE_CORE": "sysmon",
    }
    for idx in (1, 2):
        manifest_path = plan_dir / f"manifest-{idx}.json"
        assert manifest_path.is_file()
        manifest_data = cast(dict[str, object], json.loads(manifest_path.read_text(encoding="utf-8")))
        files = cast(list[str], manifest_data["files"])
        assert len(files) == 1
        shard_dir = artifacts / f"ci-shard-{idx}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        # Run pytest passing ONLY --manifest-files (no test directories on command line).
        rc = subprocess.run(
            [
                sys.executable, "tests/scripts/ci_shard_tests.py", "run",
                "--interval-s", "60",
                "--manifest-files", str(manifest_path),
                "--", sys.executable, "-m", "pytest",
                "--cov=therapy", "--cov-report=",
                f"--ci-shard-file={manifest_path}",
                f"--ci-shard-report={shard_dir / f'shard-report-{idx}.json'}",
                "-p", "no:cacheprovider", "-q",
            ],
            cwd=REPO_ROOT,
            env={**base_env, "COVERAGE_FILE": str(shard_dir / f"coverage.shard-{idx}")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert rc.returncode == 0, rc.stdout + rc.stderr

    timings_path = tmp_path / "timings" / "node-timings.json"
    assert ci_shard_tests.main([
        "aggregate",
        "--shards", "2",
        "--artifacts-dir", str(artifacts),
        "--expected-plan", str(expected_plan),
        "--cov-min", "0.0",
        "--require-coverage-core", "sysmon",
        "--cov-xml", str(tmp_path / "plan-all.xml"),
        "--write-timings", str(timings_path),
        *targets,
    ]) == 0
    assert timings_path.is_file()
    loaded_timings = ci_shard_tests.load_timings(timings_path)
    assert set(loaded_timings) == set(expected_nodes)
    assert all(val >= 0.0 for val in loaded_timings.values())

    # Mutation proof 1: tampered expected-nodeids.json fails aggregate loudly.
    tampered_plan = tmp_path / "tampered-expected.json"
    tampered_plan.write_text(json.dumps(expected_nodes[:-1]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="expected-nodeids"):
        ci_shard_tests.main([
            "aggregate",
            "--shards", "2",
            "--artifacts-dir", str(artifacts),
            "--expected-plan", str(tampered_plan),
            "--cov-min", "0.0",
            "--require-coverage-core", "sysmon",
            "--cov-xml", str(tmp_path / "tampered.xml"),
            *targets,
        ])

    # Mutation proof 2: failed coverage floor does not write timings file.
    unwritten_timings = tmp_path / "should-not-exist.json"
    with pytest.raises(RuntimeError, match="coverage report failed"):
        ci_shard_tests.main([
            "aggregate",
            "--shards", "2",
            "--artifacts-dir", str(artifacts),
            "--cov-min", "100.0",
            "--require-coverage-core", "sysmon",
            "--cov-xml", str(tmp_path / "fail.xml"),
            "--write-timings", str(unwritten_timings),
            *targets,
        ])
    assert not unwritten_timings.exists()

    # Mutation proof 3: manifest missing a file from "files" fails pytest collection check.
    bad_manifest = tmp_path / "bad-manifest.json"
    m1 = cast(dict[str, object], json.loads((plan_dir / "manifest-1.json").read_text(encoding="utf-8")))
    m1["files"] = [targets[1] if cast(list[str], m1["files"])[0] == targets[0] else targets[0]]
    bad_manifest.write_text(json.dumps(m1), encoding="utf-8")
    bad_rc = subprocess.run(
        [
            sys.executable, "tests/scripts/ci_shard_tests.py", "run",
            "--interval-s", "60",
            "--manifest-files", str(bad_manifest),
            "--", sys.executable, "-m", "pytest",
            f"--ci-shard-file={bad_manifest}",
            "-p", "no:cacheprovider", "-q",
        ],
        cwd=REPO_ROOT,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_rc.returncode != 0
    assert "not collected" in (bad_rc.stdout + bad_rc.stderr)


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


def _ci_workflow() -> dict[str, object]:
    workflow_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    return cast(dict[str, object], yaml.safe_load(workflow_text))


def _ci_steps(job: str) -> list[dict[str, object]]:
    jobs = cast(dict[str, dict[str, object]], _ci_workflow()["jobs"])
    return cast(list[dict[str, object]], jobs[job]["steps"])


def test_a_push_reuses_only_a_pass_of_the_same_tree_from_this_repository(tmp_path: Path) -> None:
    """Run the workflow's own lookup and decision scripts against artifact listings."""
    static_steps = _ci_steps("static")
    lookup = next(step for step in static_steps if step.get("id") == "passed")
    changes = next(step for step in static_steps if step.get("id") == "changes")
    assert lookup.get("if") == "github.event_name == 'push'"
    assert static_steps.index(lookup) < static_steps.index(changes)
    assert (
        cast(dict[str, object], changes["env"])["PASSED_RUN_ID"]
        == "${{ steps.passed.outputs.run_id }}"
    )
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=tmp_path, capture_output=True, text=True, check=True,
        ).stdout.strip()

    git("init", "-q")
    git("commit", "--allow-empty", "-qm", "Base")
    base = git("rev-parse", "HEAD")
    script = Path("tests/scripts/ci_shard_tests.py")
    (tmp_path / script.parent).mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / script, tmp_path / script)
    git("add", str(script))
    git("commit", "-qm", "Add shard planner")
    tree = git("rev-parse", "HEAD^{tree}")

    shims = tmp_path / "bin"
    shims.mkdir()
    (shims / "gh").write_text(
        '#!/bin/sh\nprintf "%s\\n" "$*" > "$GH_CALL"\ncat "$GH_ANSWER"\nexit "$GH_EXIT"\n',
        encoding="utf-8",
    )
    (shims / "uv").write_text(f'#!/bin/sh\nshift 3\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    for shim in shims.iterdir():
        shim.chmod(0o755)

    def decide(answer: str, gh_exit: int = 0) -> tuple[str, str]:
        """Return (run_id, run_tests) for a push whose diff changes code."""
        answer_file, call_file = tmp_path / "answer.json", tmp_path / "call.txt"
        answer_file.write_text(answer, encoding="utf-8")
        outputs: dict[str, str] = {}
        for step, extra in ((lookup, {}), (changes, {"EVENT_NAME": "push", "PUSH_BEFORE_SHA": base})):
            output_file = tmp_path / "github-output"
            output_file.write_text("", encoding="utf-8")
            subprocess.run(
                ["bash", "-e", "-c", str(step["run"])],
                cwd=tmp_path,
                env={
                    **os.environ,
                    **extra,
                    "PATH": f"{shims}{os.pathsep}{os.environ['PATH']}",
                    "GH_ANSWER": str(answer_file),
                    "GH_CALL": str(call_file),
                    "GH_EXIT": str(gh_exit),
                    "GITHUB_REPOSITORY": "owner/name",
                    "GITHUB_OUTPUT": str(output_file),
                    "PASSED_RUN_ID": outputs.get("run_id", ""),
                },
                capture_output=True, text=True, check=True,
            )
            for line in output_file.read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition("=")
                outputs[key] = value
        assert f"repos/owner/name/actions/artifacts?name=ci-passed-{tree}&" in call_file.read_text(
            encoding="utf-8",
        )
        return outputs["run_id"], outputs["run_tests"]

    def listing(**changed: object) -> str:
        run: dict[str, object] = {"id": 42, "repository_id": 7, "head_repository_id": 7}
        entry: dict[str, object] = {
            "name": f"ci-passed-{tree}", "expired": False, "workflow_run": run,
        }
        run.update({key: value for key, value in changed.items() if key in run})
        entry.update({key: value for key, value in changed.items() if key in entry})
        return json.dumps({"total_count": 1, "artifacts": [entry]})

    assert decide(listing()) == ("42", "false")
    for refused in (
        listing(name="ci-passed-" + git("rev-parse", "HEAD~1^{tree}")),
        listing(expired=True),
        listing(head_repository_id=8),
        listing(head_repository_id=None),
        listing(name="ci-passed-" + "0" * 40),
        listing(workflow_run=None),
        json.dumps({"total_count": 0, "artifacts": []}),
        json.dumps({"message": "Not Found"}),
        "",
    ):
        assert decide(refused) == ("", "true"), refused
    assert decide(json.dumps({"message": "Server Error"}), gh_exit=1) == ("", "true")


def test_quality_records_the_tree_only_after_every_check_passed() -> None:
    quality_steps = _ci_steps("quality")
    name_step, record_step = quality_steps[-2:]
    assert name_step["id"] == "tree"
    assert "git rev-parse 'HEAD^{tree}'" in str(name_step["run"])
    record = cast(dict[str, object], record_step["with"])
    assert record["name"] == "ci-passed-${{ steps.tree.outputs.sha }}"
    assert record["path"] == ".local/ci-timings/node-timings.json"
    for step in (name_step, record_step):
        assert step["if"] == "needs.static.outputs.run_tests == 'true'"
        assert "continue-on-error" not in step

    # On main the reused run's timings replace the ones main would have measured.
    static_steps = _ci_steps("static")
    fetch, save = (
        next(step for step in static_steps if str(step.get("name")) == name)
        for name in ("Fetch the timings of the passing run", "Save the timings of the passing run")
    )
    for step in (fetch, save):
        assert step["if"] == "steps.passed.outputs.run_id != ''"
    assert cast(dict[str, object], fetch["with"])["run-id"] == "${{ steps.passed.outputs.run_id }}"
    assert cast(dict[str, object], save["with"])["path"] == record["path"]


def test_every_shard_starts_with_the_models_and_downloads_none() -> None:
    env = cast(dict[str, object], _ci_workflow()["env"])
    cached = str(env["TEST_MODELS"]).split()
    assert cached == [
        "~/.cache/huggingface/hub",
        "~/.cache/pipecat/kokoro-onnx",
        "~/.cache/therapy/test-embeddings",
        "~/nltk_data",
    ]
    static_steps = _ci_steps("static")
    look, fetch, save = (
        next(step for step in static_steps if step.get("name") == name)
        for name in ("Look for the test models", "Fetch the test models", "Save the test models")
    )
    key = {
        "path": "${{ env.TEST_MODELS }}",
        "key": "test-models-${{ hashFiles('tests/scripts/fetch_test_models.py') }}",
    }
    # Main looks too: a pull request finds only the models kept there or by its own runs.
    assert "if" not in look
    assert look["with"] == {**key, "lookup-only": True}
    for job in ("test", "dom"):
        steps = _ci_steps(job)
        restored = next(i for i, step in enumerate(steps) if step.get("name") == "Restore the test models")
        run = next(i for i, step in enumerate(steps) if "ci_shard_tests.py run" in str(step.get("run")))
        assert restored < run
        assert steps[restored]["with"] == {**key, "fail-on-cache-miss": True}
        # The hub otherwise asks its server for a newer model at every load.
        assert cast(dict[str, object], steps[run]["env"])["HF_HUB_OFFLINE"] == "1"
    assert save["with"] == key
    for step in (fetch, save):
        assert step["if"] == "steps.models.outputs.cache-hit != 'true'"
    assert "tests/scripts/fetch_test_models.py" in str(fetch["run"])
    # Without this setting the tests refuse every connection off the host.
    workflow = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "THERAPY_TESTS_ALLOW_NETWORK" not in workflow


def test_a_model_takes_its_name_only_whole(tmp_path: Path) -> None:
    served = tmp_path / "served"
    served.write_bytes(b"weights")
    whole = hashlib.sha256(b"weights").hexdigest()
    model = tmp_path / "cache" / "model.onnx"

    served.write_bytes(b"weig")
    with pytest.raises(ValueError, match="expected " + whole):
        fetch_test_models.fetch(served.as_uri(), whole, model)
    assert list(model.parent.iterdir()) == []

    served.write_bytes(b"weights")
    fetch_test_models.fetch(served.as_uri(), whole, model)
    assert {path.name: path.read_bytes() for path in model.parent.iterdir()} == {"model.onnx": b"weights"}


@pytest.mark.parametrize(("file", "expected"), [
    ("app.js", "account voice layout menu"),
    ("capture-v62/app.js", "account voice layout menu durability mic playout"),
    ("capture-v62/capture-core.js", "durability"),
    ("capture-v62/capture-graph.js", "durability"),
    ("capture-v62/capture-runtime.js", "durability reload"),
    ("capture-v62/capture-session.js", "durability"),
    ("capture-v62/frame-clock.js", "durability"),
    ("capture-v62/mic-capture-worker.js", "durability"),
    ("capture-v62/native-frame-marker.js", "durability"),
    ("capture-v62/ordered-dispatch.js", "reload"),
    ("capture-v62/recovery-store.js", "durability reload"),
    ("capture-v62/voice-outbox.js", "reload"),
    ("capture-v62/turn-ledger.js", "durability"),
    ("index.html", "account voice layout menu"),
    ("ui/tokens.css", "layout menu"),
    ("ui/sheet.js", "layout menu"),
    ("ui/i18n.js", "menu"),
    ("capture-v62/i18n.js", "menu"),
    ("ui/signin.js", "registration"),
    ("signin.html", "registration"),
])
def test_single_client_change_prioritizes_regressions(tmp_path: Path, file: str, expected: str) -> None:
    out = tmp_path / "outputs"
    paths = [f"src/therapy/server/static/{file}"]
    with patch.object(ci_shard_tests, "detect_changed_files", return_value=(paths, "ok")):
        assert ci_shard_tests.main(["changes", "--github-output", str(out)]) == 0
    assert out.read_text().splitlines() == ["run_tests=true", f"dom_priorities={expected}"]


def test_changed_paths_only_prioritize_the_browser_plan(tmp_path: Path) -> None:
    for path, expected in {
        "src/therapy/accounts/routes.py": "account registration",
        "tests/utils/password_policy.py": "registration",
        "tests/suites/unit/test_password_policy.py": "registration",
        "tests/suites/unit/password-policy.mjs": "registration",
        "tests/suites/dom/test_signin_email_password.py": "registration",
        "tests/suites/dom/test_signin_password_reset.py": "registration",
        "tests/suites/dom/test_ui_polish_layout.py": "registration layout",
        "src/therapy/server/static/app.js": "account voice layout menu",
        "src/therapy/server/static/capture-v62/app.js": "account voice layout menu durability mic playout",
        "tests/suites/dom/test_capture_v62_a_hold_the_page_unloads_during_is_kept.py": "durability",
        "src/therapy/integrations/pipecat/pipeline.py": "playout",
        "src/therapy/server/static/companion.js": "playout",
        "tests/suites/dom/reply_playback_fixture.js": "playout",
        "tests/suites/dom/test_background_voice_continuity.py": "playout",
        "tests/suites/integration/test_pipecat_voice_archiver.py": "playout",
        "other/pipeline.py": "",
        "other/reply_playback_fixture.js": "",
        "tests/suites/dom/test_capture_pagehide.py": "durability",
        "tests/suites/dom/test_capture_startup.py": "durability",
        "other/test_capture_startup.py": "",
        "tests/suites/dom/test_voice_mode_handoff.py": "durability",
        "other/test_voice_mode_handoff.py": "",
        "tests/suites/dom/test_capture_v62_runtime.py": "reload",
        "tests/suites/dom/test_voice_reopen_order.py": "reload",
        "other/test_voice_reopen_order.py": "",
        "other/ordered-dispatch.js": "",
        "other/voice-outbox.js": "",
        "tests/suites/dom/test_capture_clock_checkpoint_refresh.py": "durability",
        "tests/suites/dom/capture_clock_checkpoint_refresh.mjs": "durability",
        "tests/suites/dom/ramp_microphone.py": "durability",
        "src/therapy/server/static/ui/account-gate.js": "account menu",
        "src/therapy/server/static/ui/memory.js": "account voice layout",
        "tests/suites/dom/test_your_data.py": "account",
        "tests/suites/dom/test_review_queue.py": "account",
        "tests/suites/dom/test_check_ins.py": "voice layout",
        "src/therapy/dialogue/outreach.py": "voice",
        "src/therapy/dialogue/proactive.py": "voice",
        "src/therapy/server/static/ui/dates.js": "voice",
        "scripts/watchdog.py": "watchdog",
        "src/therapy/server/static/ui/reconnect.js": "watchdog",
        "src/therapy/server/static/styles.css": "layout menu",
        "tests/suites/dom/test_a_notification_tap_reads_its_conversation.py": "menu",
        "tests/suites/dom/test_device_unlock.py": "menu",
        "tests/suites/dom/test_menu_polish.py": "menu",
        "tests/suites/dom/test_more_menu_navigation_stack.py": "menu",
        "tests/suites/dom/app_screens.py": "menu",
        "tests/menu-regressions.txt": "menu",
        "other/ui/sheet.js": "",
        "other/app.js": "",
    }.items():
        out = tmp_path / "outputs"
        out.write_text("", encoding="utf-8")
        with patch.object(ci_shard_tests, "detect_changed_files", return_value=(["docs/x.md", path], "ok")):
            assert ci_shard_tests.main(["changes", "--github-output", str(out)]) == 0
        assert out.read_text().splitlines() == ["run_tests=true"] + (
            [f"dom_priorities={expected}"] if expected else []
        ), path

    plans = [step for step in _ci_steps("static") if "ci_shard_tests.py plan-all" in str(step.get("run"))]
    assert len(plans) == 2
    for step in plans:
        env = cast(dict[str, str], step.get("env", {}))
        if "tests/suites/dom" in str(step["run"]):
            assert env["CI_DOM_PRIORITIES"] == "${{ steps.changes.outputs.dom_priorities }}"
        else:
            assert "CI_DOM_PRIORITIES" not in env


def test_dom_priorities_preserve_the_balanced_plan(tmp_path: Path) -> None:
    targets = [
        f"tests/suites/dom/test_{name}.py"
        for name in ("landing_tail", "review_queue", "memory_translations", "delete_data_and_account")
    ]
    account_files = set(targets)
    voice = "tests/voice-regressions.txt"
    assert f"-m pytest -n 0 -q @{voice}" in (REPO_ROOT / "Makefile").read_text()
    selectors = (REPO_ROOT / voice).read_text().splitlines()
    assert selectors == [
        "tests/suites/dom/test_mic_capture_clock.py::test_the_clock_observer_records_failure_before_processor_construction",
        "tests/suites/dom/test_capture_v62_one_dock_at_a_time.py::"
        "test_a_hold_whose_graph_fails_before_promotion_and_cannot_be_rebuilt_ends_as_a_capture_failure",
        "tests/suites/dom/test_a_full_house_is_not_an_outage.py",
    ]
    watchdog = (
        "tests/suites/dom/test_the_app_speaks_only_once_it_gives_up.py::"
        "test_the_server_is_given_one_whole_repair_of_its_own"
    )
    layout = {
        "tests/suites/dom/test_ui_polish_layout.py::test_the_desktop_menu_fits_without_scrolling",
        "tests/suites/dom/test_light_mode.py::test_everything_can_be_read_in_light_mode[check-ins]",
    }
    registration = {
        "tests/suites/dom/test_ui_polish_layout.py::test_registration_states_the_password_rule_up_front",
        "tests/suites/dom/test_signin_email_password.py::test_creating_an_account_checks_the_password_before_sending",
        "tests/suites/dom/test_signin_password_reset.py::test_a_new_password_is_checked_before_sending",
    }
    menu_file = "tests/menu-regressions.txt"
    assert f"-m pytest -n 0 -q @{menu_file}" in (REPO_ROOT / "Makefile").read_text()
    notification = (
        "tests/suites/dom/test_a_notification_tap_reads_its_conversation.py::"
        "test_end_after_a_notification_can_only_finalize_the_routed_conversation"
    )
    menu = [
        f"{notification}[startup_hash]",
        f"{notification}[hash_while_probe_waits]",
        "tests/suites/dom/test_device_unlock.py::test_a_computer_needs_no_mouse",
    ]
    assert (REPO_ROOT / menu_file).read_text().splitlines() == menu
    playout = {
        "tests/suites/dom/test_background_voice_continuity.py::"
        f"test_hidden_one_word_answer_is_heard_once_across_rtp_and_archive[{variant}]"
        for variant in ("False-False", "False-True", "True-False", "True-True")
    }
    targets.append("tests/suites/dom/test_background_voice_continuity.py")
    mic = {
        "tests/suites/dom/test_capture_v62_a_released_turn_drains_only_on_proof.py::"
        "test_a_new_microphone_mid_hold_is_never_read_for_the_old_ones_turn",
        "tests/suites/dom/test_voice_capture_arming.py::test_ended_conversation_releases_pending_flush_sender_ownership",
        "tests/suites/dom/test_voice_turn_delivery.py::test_the_native_recorder_keeps_the_next_turn_after_reconnect",
    }
    targets.extend(ci_shard_tests.manifest_files([*selectors, watchdog, *menu, *sorted(layout | registration | mic)]))
    unload = "tests/suites/dom/test_capture_v62_a_hold_the_page_unloads_during_is_kept.py"
    runtime = "tests/suites/dom/test_capture_v62_runtime.py"
    pagehide = "tests/suites/dom/test_capture_pagehide.py"
    startup = "tests/suites/dom/test_capture_startup.py"
    cold = "tests/suites/dom/test_a_held_turn_before_the_mic_is_ready_is_not_lost.py"
    handoff = "tests/suites/dom/test_voice_mode_handoff.py"
    reopen = "tests/suites/dom/test_voice_reopen_order.py"
    targets.extend([unload, runtime, pagehide, startup, cold, handoff, reopen])
    reload_cases = {
        f"{runtime}::test_a_released_turn_waiting_behind_an_unacknowledged_turn_survives_reload[{checkpoint}]"
        for checkpoint in ("released", "held", "absent")
    } | {f"{runtime}::test_a_released_recording_past_the_replay_window_stays_available_after_another_reload"}
    durability = {
        f"{unload}::test_a_hold_the_page_unloads_during_leaves_a_durable_draft[{ms}]"
        for ms in (300, 2500)
    } | {
        f"{unload}::test_a_hold_whose_relay_clock_proves_around_first_checkpoint_ack_survives_short_unload[{order}]"
        for order in ("after-ack", "before-ack")
    }
    nodes = ci_shard_tests.collect_nodeids(targets)
    assert not any("capture_cold_worklet_page_stall.mjs" in node for node in nodes)
    durability.add(f"{cold}::test_cold_worklet_clock_sampling")
    handoff_cases = {node for node in nodes if node.partition("::")[0] == handoff}
    assert handoff_cases
    reopen_cases = {node for node in nodes if node.partition("::")[0] == reopen}
    assert len(reopen_cases) == 4
    durability.update(handoff_cases)
    reload_cases.update(handoff_cases)
    reload_cases.update(reopen_cases)
    reload_cases.update(
        f"{runtime}::test_released_draft_waits_for_the_prior_live_upload[{settle}]"
        for settle in ("ack", "expire", "pass")
    )
    for module in (pagehide, startup):
        cases = {node for node in nodes if node.partition("::")[0] == module}
        assert cases
        durability.update(cases)
    voice_nodes = {n for n in nodes if n in selectors or n.partition("::")[0] == selectors[-1]}
    assert set(selectors[:2]) < voice_nodes
    shards, _, _ = ci_shard_tests.build_shard_plan(nodes, 3)
    groups = ("account", "registration", "voice", "watchdog", "layout", "menu", "durability", "reload", "mic", "playout")
    for value in ("", *groups, " ".join(groups)):
        active = value.split()
        with patch.dict(os.environ, CI_DOM_PRIORITIES=value), patch.object(
            ci_shard_tests, "collect_nodeids", return_value=nodes,
        ):
            assert ci_shard_tests.main(["plan-all", "--shards", "3", "--out-dir", str(tmp_path), *targets]) == 0
        assert json.loads((tmp_path / "expected-nodeids.json").read_text()) == nodes
        priorities: list[str] = []
        for index, shard in enumerate(shards, 1):
            data = json.loads((tmp_path / f"manifest-{index}.json").read_text())
            assert data["nodeids"] == shard
            assert data["files"] == ci_shard_tests.manifest_files(shard)
            assert set(data.get("priority_nodeids", [])) <= set(shard)
            priorities.extend(data.get("priority_nodeids", []))
        account = {n for n in priorities if n.partition("::")[0] in account_files}
        expected: set[str] = set()
        if "account" in active:
            assert len(account) == 5
            assert set(ci_shard_tests.manifest_files(sorted(account))) == account_files
            assert {node.partition("[")[2].removesuffix("]") for node in account} == {
                "owner", "therapy:account-changed", "chromium-account", "webkit-v62-en-owner",
                "chromium-v61-data-delete-/api/data-DELETE EVERYTHING-en",
            }
            expected.update(account)
        if "registration" in active:
            expected.update(registration)
        if "voice" in active:
            expected.update(voice_nodes)
        if "watchdog" in active:
            expected.add(watchdog)
        if "layout" in active:
            expected.update(layout)
        if "menu" in active:
            expected.update(menu)
        if "durability" in active:
            expected.update(durability)
        if "reload" in active:
            expected.update(reload_cases)
        if "mic" in active:
            expected.update(mic)
        if "playout" in active:
            expected.update(playout)
        assert sorted(priorities) == sorted(expected)


def test_priority_cases_run_first_and_report_failures_without_stopping_the_shard(tmp_path: Path) -> None:
    (tmp_path / "test_order.py").write_text(
        "from pathlib import Path\n"
        "import pytest\n"
        "@pytest.mark.parametrize('n', range(6))\n"
        "def test_case(n):\n"
        "    with Path(__file__).with_name('order').open('a') as f: print(n, file=f)\n"
        "    assert n != 2\n",
        encoding="utf-8",
    )
    nodes = [f"test_order.py::test_case[{n}]" for n in range(5)]
    manifest = tmp_path / "manifest.json"
    report = tmp_path / "report.json"
    manifest.write_text(json.dumps({"nodeids": nodes, "priority_nodeids": [nodes[4], nodes[2]]}))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(tmp_path / "test_order.py"), f"--rootdir={tmp_path}",
         "-p", "tests.conftest", "-p", "no:cacheprovider", "-q",
         f"--ci-shard-file={manifest}", f"--ci-shard-report={report}"],
        cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'src'}"},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert (tmp_path / "order").read_text().split() == ["2", "4", "0", "1", "3"]
    line = f"ci-shard: failed {nodes[2]} [call] assert 2 != 2"
    assert result.stdout.count(line) == 1
    assert result.stdout.index(line) < result.stdout.index("FAILURES")
    data = json.loads(report.read_text())
    assert data["selected"] == data["executed"] == 5
    assert set(data["node_outcomes"]) == set(nodes)
    assert data["node_outcomes"][nodes[2]]["outcome"] == "failed"


def test_shard_explains_failed_phases_before_the_next_test(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(
        "def pytest_runtest_logstart(nodeid): print('starting', nodeid, flush=True)\n",
        encoding="utf-8",
    )
    (tmp_path / "test_phases.py").write_text(
        "import pytest\n"
        "@pytest.fixture\n"
        "def resource(request):\n"
        "    if request.param == 'setup': raise LookupError('missing input')\n"
        "    yield\n"
        "    raise RuntimeError('cleanup failed')\n"
        "@pytest.mark.parametrize('resource', ['setup', 'both'], indirect=True)\n"
        "def test_case(resource): raise ValueError('wrong note\\n' + 'x' * 800)\n"
        "def test_skip(): pytest.skip('optional')\n"
        "def test_expected(): pytest.xfail('expected')\n"
        "def test_upload():\n"
        "    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError\n"
        "    log = ' logs '.center(60, '=') + '\\n' + 'waiting for request ' * 20 + '\\n' + '=' * 60\n"
        "    error = PlaywrightTimeoutError('Upload timeout\\n' + log)\n"
        "    error.add_note('First hands-free upload: staged=0 kept=1')\n"
        "    raise error\n"
        "def test_last(): pass\n",
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(tmp_path / "test_phases.py"), f"--rootdir={tmp_path}",
         "-p", "tests.utils.ci_shard_plugin", "-p", "no:cacheprovider", "-q", f"--ci-shard-report={report}"],
        cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    prefix = "test_phases.py::test_"
    lines = [line for line in result.stdout.splitlines() if line.startswith("ci-shard: ")]
    assert len(lines) == 4
    assert lines[0] == f"ci-shard: error {prefix}case[setup] [setup] LookupError: missing input"
    assert lines[1].startswith(f"ci-shard: failed {prefix}case[both] [call] ValueError: wrong note")
    assert len(lines[1]) < 400
    assert lines[2] == f"ci-shard: error {prefix}case[both] [teardown] RuntimeError: cleanup failed"
    assert result.stdout.index(lines[0]) < result.stdout.index(f"starting {prefix}case[both]")
    assert result.stdout.index(lines[2]) < result.stdout.index(f"starting {prefix}skip")
    assert lines[3].startswith(f"ci-shard: failed {prefix}upload [call] ")
    assert "Upload timeout First hands-free upload: staged=0 kept=1" in lines[3]
    assert len(lines[3].split("[call] ", 1)[1]) <= 300
    assert result.stdout.index(lines[3]) < result.stdout.index(f"starting {prefix}last")
    data = json.loads(report.read_text())
    assert data["selected"] == data["executed"] == 6
    assert data["node_outcomes"][prefix + "case[both]"]["outcome"] == "error"
    assert data["node_outcomes"][prefix + "last"]["outcome"] == "passed"


def test_ci_runs_every_browser_test_one_at_a_time() -> None:
    workflow = _ci_workflow()
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    parallel = re.search(r'tests/suites/dom -m "(dom and [^"$]+)" -n 4 --dist loadfile', makefile)
    realtime = re.search(r"^REALTIME_AUDIO_MARKERS := (.+)$", makefile, re.M)
    assert parallel is not None
    assert realtime is not None
    markers = cast(dict[str, object], workflow["env"])["DOM_MARKERS"]
    assert markers == parallel.group(1).replace(" and not realtime_audio", "")
    assert markers == realtime.group(1).replace(" and realtime_audio", "")

    dom_job = cast(dict[str, dict[str, object]], workflow["jobs"])["dom"]
    assert dom_job["needs"] == ["static", "pyright", "sharding"]
    assert dom_job["if"] == "needs.static.outputs.run_tests == 'true'"
    strategy = cast(dict[str, object], dom_job["strategy"])
    assert strategy["fail-fast"] is False
    matrix = cast(dict[str, list[int]], strategy["matrix"])
    shards = matrix["shard"]
    assert matrix == {"shard": list(range(1, len(shards) + 1))}

    for job, command in (("static", "plan-all"), ("quality", "aggregate")):
        script = next(
            str(step["run"]) for step in _ci_steps(job)
            if f"ci_shard_tests.py {command}" in str(step.get("run")) and "suites/dom" in str(step["run"])
        )
        assert f"--shards {len(shards)} " in script
        assert '-- tests/suites/dom -m "${DOM_MARKERS}"' in script
        assert ".local/ci-plan/dom" in script

    # The tests skip an engine that is not installed, so all three have to be.
    scripts = [str(step.get("run", "")) for step in _ci_steps("dom")]
    assert any("playwright install-deps chromium firefox webkit" in script for script in scripts)
    assert any("playwright install chromium firefox webkit" in script for script in scripts)
    run_step = next(step for step in _ci_steps("dom") if "ci_shard_tests.py run" in str(step.get("run")))
    run_env = cast(dict[str, object], run_step["env"])
    assert run_env["MANIFEST"] == ".local/ci-plan/dom/manifest-${{ matrix.shard }}.json"
    run_script = str(run_step["run"])
    for argument in ('-m "${DOM_MARKERS}"', '--manifest-files "${MANIFEST}"', '--ci-shard-file="${MANIFEST}"'):
        assert argument in run_script
    assert not re.search(r"(^|\s)(-n|--numprocesses)\b", run_script)
    report = ".local/ci-shards/shard-report-${{ matrix.shard }}.json"
    assert f"--rerun-voided {report} " in run_script
    assert f"--ci-shard-report={report} " in run_script
    assert run_script.index("prlimit --pid $$ --rtprio=99") < run_script.index("ci_shard_tests.py run")


def test_every_known_browser_failure_names_a_test_and_a_reason() -> None:
    for nodeid, reason in known_failures.KNOWN_FAILURES.items():
        file, _, name = nodeid.partition("::")
        source = (REPO_ROOT / "tests" / "suites" / "dom" / file).read_text(encoding="utf-8")
        assert f"def {name.partition('[')[0]}(" in source, nodeid
        assert reason.endswith("."), nodeid


def test_a_known_failure_that_passes_and_a_new_failure_both_fail(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(
        "from tests.suites.dom.known_failures import expect_known_failures\n"
        "KNOWN = {f'test_lane.py::test_known[{n}]': 'It fails.' for n in (0, 1)}\n"
        "def pytest_collection_modifyitems(items): expect_known_failures(items, KNOWN)\n",
        encoding="utf-8",
    )
    (tmp_path / "test_lane.py").write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('fixed', [0, 1])\n"
        "def test_known(fixed): assert fixed\n"
        "def test_new(): assert False\n",
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    subprocess.run(
        [sys.executable, "-m", "pytest", str(tmp_path / "test_lane.py"), "-q", "-p", "no:cacheprovider",
         "-p", "tests.utils.ci_shard_plugin", f"--ci-shard-report={report}", f"--rootdir={tmp_path}"],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    payload = cast(dict[str, dict[str, dict[str, object]]], json.loads(report.read_text(encoding="utf-8")))
    nodes = payload["node_outcomes"]
    assert {nodeid: node["outcome"] for nodeid, node in nodes.items()} == {
        "test_lane.py::test_known[0]": "xfailed",
        "test_lane.py::test_known[1]": "failed",
        "test_lane.py::test_new": "failed",
    }


@pytest.mark.parametrize(
    ("first", "second", "exit_code", "reruns"),
    [
        (["void"], "pass", 0, 1),
        (["void"], "void", 98, 1),
        (["void"], "red", 1, 1),
        # A red beside a void is not run again, and too many voids are the machine's.
        (["void", "red"], "pass", 1, 0),
        (["void", "void"], "pass", 98, 0),
    ],
    ids=["passes-again", "void-again", "red-again", "red-beside-it", "unfit-machine"],
)
def test_a_void_test_runs_once_more_by_itself(
    tmp_path: Path, first: list[str], second: str, exit_code: int, reruns: int,
) -> None:
    (tmp_path / "test_sound.py").write_text(
        "from pathlib import Path\n"
        "import pytest\n"
        "from tests.utils.gate_void import declare_void\n"
        "RUNS = Path(__file__).with_name('runs')\n"
        f"FIRST, SECOND = {first!r}, {second!r}\n"
        "@pytest.mark.realtime_audio\n"
        "@pytest.mark.parametrize('n', range(20))\n"
        "def test_sound(n):\n"
        "    with RUNS.open('a') as runs: print(n, file=runs)\n"
        "    again = RUNS.read_text().split().count(str(n)) > 1\n"
        "    does = SECOND if again else dict(enumerate(FIRST)).get(n, 'pass')\n"
        "    if does == 'void':\n"
        "        declare_void('stimulus', 'the test microphone lost a block', {'lostMs': 60},\n"
        "                     pending={}, explains={}, record_dir=RUNS.parent)\n"
        "    assert does == 'pass'\n",
        encoding="utf-8",
    )
    nodeids = [f"test_sound.py::test_sound[{n}]" for n in range(20)]
    manifest, artifacts = tmp_path / "manifest-1.json", tmp_path / "artifacts"
    manifest.write_text(json.dumps({
        "shard_index": 1, "shard_count": 1, "nodeids": nodeids, "priority_nodeids": [nodeids[0]],
    }), encoding="utf-8")
    report, summary = artifacts / "shard-report-1.json", tmp_path / "summary.md"
    res = subprocess.run(
        [
            sys.executable, "tests/scripts/ci_shard_tests.py", "run", "--rerun-voided", str(report), "--",
            sys.executable, "-m", "pytest", str(tmp_path / "test_sound.py"), f"--rootdir={tmp_path}",
            "-p", "tests.conftest", "-p", "no:cacheprovider", "-q",
            f"--ci-shard-file={manifest}", f"--ci-shard-report={report}",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'src'}", "GITHUB_STEP_SUMMARY": str(summary)},
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == exit_code, res.stdout + res.stderr
    diagnostic = f"ci-shard: failed {nodeids[0]}"
    before_void = re.split(r"^GATE_VOID ", res.stdout, maxsplit=1, flags=re.MULTILINE)[0]
    assert diagnostic not in before_void, "the first result was a certified void"
    assert res.stdout.count(diagnostic) == int(second == "red" and reruns == 1)
    ran = (tmp_path / "runs").read_text(encoding="utf-8").split()
    assert ran[20:] == ["0"] * reruns, "only the void test runs again, once"
    if "red" not in first:
        said = summary.read_text(encoding="utf-8")
        assert f"{len(first)} of 20 sound tests void" in said
        assert '`test_sound.py::test_sound[0]`: `{"lostMs": 60}`' in said
    outcome = json.loads(report.read_text(encoding="utf-8"))
    passed = exit_code == 0
    assert outcome["void"] == (0 if passed else first.count("void"))
    assert (outcome["exitstatus"] == 0) is passed
    assert outcome["node_outcomes"][nodeids[0]]["outcome"] == ("passed" if passed else "failed")


@pytest.mark.parametrize("outcome", ["skipped", "xfailed", None], ids=["skip", "xfail", "missing"])
def test_every_void_needs_a_passing_retry(tmp_path: Path, outcome: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    report = tmp_path / "shard-report-1.json"
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    original = json.dumps({
        "shard_index": 1, "shard_count": 1, "sound_tests": 40, "void": 2, "exitstatus": 98,
        "voided": {node: {"evidence": {"lostMs": 60}} for node in ("a", "b")},
        "node_outcomes": {node: {"outcome": "failed"} for node in ("a", "b")},
    })
    report.write_text(original, encoding="utf-8")
    retry = {"a": {"outcome": "passed"}}
    if outcome is not None:
        retry["b"] = {"outcome": outcome}
    (tmp_path / "voided-report.json").write_text(json.dumps({"node_outcomes": retry}), encoding="utf-8")
    with patch.object(subprocess, "run") as run:
        run.return_value.returncode = 0
        assert ci_shard_tests.rerun_voided_tests(["pytest"], report) == 98
    run.assert_called_once()
    assert report.read_text(encoding="utf-8") == original
    assert "Each passed" not in summary.read_text(encoding="utf-8")


def test_a_browser_shard_reports_its_whole_manifest_and_keeps_other_timings(tmp_path: Path) -> None:
    sample = tmp_path / "test_browser.py"
    sample.write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('n', range(4))\n"
        "def test_n(n):\n"
        "    assert n < 4\n",
        encoding="utf-8",
    )
    nodeids = ci_shard_tests.collect_nodeids([str(sample)], cwd=REPO_ROOT)
    artifacts = tmp_path / "artifacts"

    def run_shard(names: list[str]) -> None:
        shutil.rmtree(artifacts, ignore_errors=True)
        artifacts.mkdir()
        manifest = tmp_path / "manifest-1.json"
        manifest.write_text(
            json.dumps({"shard_index": 1, "shard_count": 1, "nodeids": names}), encoding="utf-8",
        )
        res = subprocess.run(
            [
                sys.executable, "-m", "pytest", str(sample),
                "-p", "tests.utils.ci_shard_plugin",
                f"--ci-shard-file={manifest}",
                f"--ci-shard-report={artifacts / 'shard-report-1.json'}",
                "-p", "no:cacheprovider", "-q",
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stdout + res.stderr

    def aggregate() -> dict[str, object]:
        return ci_shard_tests.verify_and_aggregate(
            expected_nodeids=nodeids,
            shard_count=1,
            artifacts_dir=artifacts,
            cov_min=0.0,
            cov_xml=tmp_path / "unused.xml",
            measures_coverage=False,
            write_timings_path=timings,
        )

    timings = tmp_path / "timings.json"
    timings.write_text('{"tests/other.py::test_kept": 3.0}', encoding="utf-8")
    run_shard(nodeids)
    assert aggregate()["executed"] == len(nodeids) == 4
    assert set(ci_shard_tests.load_timings(timings)) == {*nodeids, "tests/other.py::test_kept"}

    run_shard(nodeids[:-1])
    with pytest.raises(RuntimeError, match="missing from shard union"):
        aggregate()


def test_handsfree_gate_requires_the_release_and_reset_regressions() -> None:
    from tests.suites.unit import test_capture_handsfree_onset_gating as onset

    cases = [
        "releasing a hands-free turn via page clock publishes captured PCM and resets detector",
        "turning hands-free off mid-turn resets detector state and emits no stale endpoint",
        *(f"other {i}" for i in range(35)),
    ]
    lines = [f"ok {i} - {case}\n" for i, case in enumerate(cases, 1)]
    report = "".join(lines) + "# pass 37\n# skipped 0\n# todo 0\n"
    with patch.object(subprocess, "run") as run:
        run.return_value.returncode = 0
        run.return_value.stderr = ""
        for mode in ("", "loading", "failed"):
            run.return_value.stdout = report
            onset.test_handsfree_onset_gating(mode)
            for invalid in (
                report.replace(cases[0], "replacement"),
                report.replace(cases[1], "replacement"),
                report.replace(lines[-1], "").replace("# pass 37", "# pass 36"),
                report.replace("# skipped 0", "# skipped 1"),
                report.replace("# todo 0", "# todo 1"),
                report.replace(cases[-1], "capture_handsfree_onset_gating.mjs"),
            ):
                run.return_value.stdout = invalid
                with pytest.raises(AssertionError):
                    onset.test_handsfree_onset_gating(mode)


def test_outbox_requires_the_order_and_blocked_draft_regressions() -> None:
    from tests.suites.unit import test_voice_outbox as outbox

    cases = [
        "one conversation's kept recordings are posted in the order they were spoken, one after another",
        "an unreleased partial draft is still discarded when a prior live upload blocks its conversation",
        *(f"other {i}" for i in range(8)),
    ]
    lines = [f"ok {i} - {case}\n" for i, case in enumerate(cases, 1)]
    report = "".join(lines) + "# pass 10\n# skipped 0\n# todo 0\n"
    with patch.object(subprocess, "run") as run:
        run.return_value.returncode = 0
        run.return_value.stderr = ""
        run.return_value.stdout = report
        outbox.test_the_voice_outbox_delivers_what_the_page_kept()
        for invalid in (
            report.replace(cases[0], "replacement"),
            report.replace(cases[1], "replacement"),
            report.replace(lines[-1], "").replace("# pass 10", "# pass 9"),
            report.replace("# skipped 0", "# skipped 1"),
            report.replace("# todo 0", "# todo 1"),
        ):
            run.return_value.stdout = invalid
            with pytest.raises(AssertionError):
                outbox.test_the_voice_outbox_delivers_what_the_page_kept()


def test_pre_push_requires_each_named_voice_regression() -> None:
    cases = (
        "a manual hold replayed on a replacement peer while still held stays live",
        "first hands_free turn streams before release and waits for durable acceptance",
        "first manual turn streams before release and waits for durable acceptance",
        "rejected/incomplete on an awaiting-empty POST closure releases the slot for the next turn",
        "same-lease retry after incomplete PCM and 503 fallback recovers both turns byte-exact",
        "a released draft waits for the same conversation's streaming receipt",
        "a cold native hold recovers a leading 200 ms sourceGap that arrived before native-first-pcm",
        "repeated synchronous send exceptions on turn_begin exhaust reconnect backoff instead of storming",
        "resuming without progress after pcm exhausts the retry budget",
        "resuming without progress after turn_end exhausts the retry budget",
        "resuming without progress after disconnect exhausts the retry budget",
    )
    runner = REPO_ROOT / "tests/suites/unit/test_ordered_dispatch_http.py"
    with patch.object(subprocess, "run") as run:
        run.return_value.returncode = 0
        passed = [f"ok {i} - {case}\n" for i, case in enumerate(cases, 1)]
        run.return_value.stdout = "".join(passed)
        runpy.run_path(str(runner), run_name="__main__")
        run.assert_called_once()
        command = run.call_args.args[0]
        pattern = "|".join(re.escape(case) for case in cases)
        assert f"--test-name-pattern=^({pattern})$" in command
        assert sorted(Path(arg).name for arg in command if arg.endswith(".mjs")) == [
            "capture_native_cold_opening.mjs", "ordered-dispatch.test.mjs", "voice-stream-transport.test.mjs",
        ]
        for line in passed:
            run.return_value.stdout = "".join(passed).replace(line, line.rstrip() + " # SKIP\n")
            with pytest.raises(AssertionError):
                runpy.run_path(str(runner), run_name="__main__")
        full = runpy.run_path(str(runner))["test_ordered_dispatch_preserves_capture_mode_on_voice_upload"]
        run.return_value.stderr = ""
        lines = passed[:6] + [f"ok {i} - other {i}\n" for i in range(7, 35)]
        report = "".join(lines) + "# pass 34\n# skipped 0\n# todo 0\n"
        for invalid in (
            "".join(passed[:6]) + "# pass 6\n# skipped 0\n# todo 0\n",
            *(report.replace(case, "replacement") for case in cases[:6]),
            report.replace(lines[-1], "").replace("# pass 34", "# pass 33"),
            report.replace("# skipped 0", "# skipped 1"),
            report.replace("# todo 0", "# todo 1"),
            report.replace("other 34", "ordered-dispatch.test.mjs"),
        ):
            run.return_value.stdout = invalid
            with pytest.raises(AssertionError):
                full()
        run.return_value.stdout = report
        full()
        assert not any(arg.startswith("--test-name-pattern") for arg in run.call_args.args[0])


def test_native_cutoff_smoke_requires_each_named_case_and_keeps_the_full_sweep() -> None:
    from tests.suites.dom import test_capture_native_source_marker as marker

    cases = [
        "a relay bounds in-flight samples against rendered progress and paces stale expiry one block at a time",
        "F19-1 S7 16000 Hz next auto excludes a cancelled hold with renderer lag",
        "F19-1 S7 16000 Hz next hold excludes a cancelled hold with renderer lag",
        "F19-1 S7 44100 Hz next auto excludes a cancelled hold with renderer lag",
        "F19-1 S7 44100 Hz next hold excludes a cancelled hold with renderer lag",
        "stopping a backpressured relay cancels its wait slot cleanly",
        "the native graph renders the relayed microphone, not the raw clone",
        "two released native turns at page cutoff: cutoff first",
        "two released native turns at page cutoff: EOF first",
        "two released native turns at page cutoff: A sealed before EOF",
        "two released native turns at page cutoff: unexpected EOF",
        "two released native turns at page cutoff: unresponsive page",
    ]
    passed = [f"ok {i} - {case}\n" for i, case in enumerate(cases, 1)]
    with patch.object(subprocess, "run") as run:
        run.return_value.returncode = 0
        run.return_value.stdout = "".join(passed)
        marker.test_native_cutoff_smoke()
        command = run.call_args.args[0]
        assert f"--test-name-pattern=^({'|'.join(cases)})$" in command
        assert "--test-concurrency=1" in command
        assert Path(command[-2]).name == "capture_native_cancel_raw.mjs"
        assert Path(command[-1]).name == "capture_native_source_marker.mjs"
        graph = [
            "native press waits for a producer marker and excludes the earlier observed frame",
            "native end retains its drain until the turn proof or backstop",
            "a queued native opening still pairs with its delivery mark after close",
            "a queued native opening still pairs with its delivery mark after release-source",
        ]
        run.return_value.stdout = "".join(f"ok {i} - {case}\n" for i, case in enumerate(graph, 1))
        with pytest.raises(AssertionError):
            runpy.run_path(marker.__file__, run_name="__main__")
        assert run.call_args.args[0] == command

        run.return_value.stdout = "".join(passed[6:])
        with pytest.raises(AssertionError):
            marker.test_native_cutoff_smoke()
        for line in passed:
            run.return_value.stdout = "".join(passed).replace(line, line.rstrip() + " # SKIP\n")
            with pytest.raises(AssertionError):
                marker.test_native_cutoff_smoke()
        run.return_value.stderr = ""
        run.return_value.stdout = "ok 1 - capture_native_source_marker.mjs\n# pass 1\n"
        with pytest.raises(AssertionError):
            marker.test_native_cutoff_smoke()
        with pytest.raises(AssertionError):
            marker.test_native_source_marker()

        boundary = "hands-free page-clock close preserves recovered PCM at the successor boundary without duplication"
        lines = [f"ok {i} - other {i}\n" for i in range(1, 421)]
        report = "".join(lines) + f"ok 421 - {boundary}\n# pass 421\n# skipped 0\n# todo 0\n"
        for invalid in (
            report.replace(lines[0], "").replace("# pass 421", "# pass 420"),
            report.replace(boundary, "replacement"),
            report.replace("# skipped 0", "# skipped 1"),
            report.replace("# todo 0", "# todo 1"),
            report.replace("other 1\n", "capture_native_source_marker.mjs\n"),
        ):
            run.return_value.stdout = invalid
            with pytest.raises(AssertionError):
                marker.test_native_source_marker()
        run.return_value.stdout = report
        marker.test_native_source_marker()
        assert run.call_args.args[0][:6] == command[:6]
        assert not any(arg.startswith("--test-name-pattern") for arg in run.call_args.args[0])


def test_smart_turn_smoke_requires_one_named_case_and_keeps_the_full_sweep() -> None:
    from tests.suites.unit import test_capture_smart_turn_endpoint as endpoint

    case = "Smart Turn fallback keeps both words through 1800 ms and splits at 2100 ms"
    with patch.object(subprocess, "run") as run:
        run.return_value.returncode = 0
        run.return_value.stderr = ""
        run.return_value.stdout = "ok 1 - capture_smart_turn_endpoint.mjs\n# pass 1\n"
        with pytest.raises(AssertionError):
            endpoint.test_smart_turn_fallback_smoke()
        run.return_value.stdout = f"ok 1 - {case}\n# pass 1\n"
        endpoint.test_smart_turn_fallback_smoke()
        assert f"--test-name-pattern=^{case}$" in run.call_args.args[0]
        with pytest.raises(AssertionError):
            endpoint.test_capture_smart_turn_endpoint()

        energy = "16 kHz energy fallback keeps a 1.8 s pause in one turn across lead=7264..7328 and still splits >2.0 s silence"
        cases = [case, *(f"other {i}" for i in range(39)), energy]
        lines = [f"ok {i} - {name}\n" for i, name in enumerate(cases, 1)]
        report = "".join(lines) + "# pass 41\n# skipped 0\n# todo 0\n"
        for invalid in (
            report.replace(lines[1], "").replace("# pass 41", "# pass 40"),
            report.replace(case, "replacement"),
            report.replace(energy, "replacement"),
            report.replace("# skipped 0", "# skipped 1"),
            report.replace("# todo 0", "# todo 1"),
        ):
            run.return_value.stdout = invalid
            with pytest.raises(AssertionError):
                endpoint.test_capture_smart_turn_endpoint()
        run.return_value.stdout = report
        endpoint.test_capture_smart_turn_endpoint()
        assert not any(arg.startswith("--test-name-pattern") for arg in run.call_args.args[0])


@pytest.mark.parametrize("mode", ["skip", "xfail", "filter", "collect"])
def test_smoke_rejects_an_incomplete_run(tmp_path: Path, mode: str) -> None:
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "import pytest\n"
        "def test_first(): pass\n"
        "def test_second():\n"
        f"    if {mode!r} == 'skip': pytest.skip('missing dependency')\n"
        f"    if {mode!r} == 'xfail': pytest.xfail('known issue')\n",
        encoding="utf-8",
    )
    options = {"filter": ["-k", "first"], "collect": ["--collect-only"]}.get(mode, [])
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.utils.smoke_plugin",
         *options, str(sample)],
        cwd=tmp_path, capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTEST_ADDOPTS": "", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Incomplete smoke run" in result.stderr


def test_early_contracts_run_before_the_shard_plans() -> None:
    steps = _ci_steps("static")
    check = _named_step("static", "Run smoke tests")
    assert "if" not in check
    assert not check.get("continue-on-error")
    assert check["run"] == "make test-smoke"
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    recipe = makefile.split("\ntest-smoke:", 1)[1].split("\n\n", 1)[0].split("\n", 1)[1]
    assert recipe.replace("\\\n", " ").split() == [
        "$(PY)", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.utils.smoke_plugin",
        "tests/suites/dom/test_capture_native_source_marker.py::test_native_marker_graph",
        "tests/suites/dom/test_capture_native_source_marker.py::test_native_cutoff_smoke",
        "tests/suites/dom/test_a_held_turn_before_the_mic_is_ready_is_not_lost.py::test_cold_worklet_clock_sampling",
        "tests/suites/unit/test_capture_navigation_anchor.py::test_native_reader_copy_to_anchor_matches_only_read_source",
        "tests/suites/dom/test_capture_clock_checkpoint_refresh.py::"
        "test_clock_proof_refreshes_unsafe_first_checkpoint_and_guards_edges",
        "tests/suites/unit/test_ordered_dispatch_http.py::test_ordered_dispatch_preserves_capture_mode_on_voice_upload",
        "tests/suites/unit/test_capture_smart_turn_endpoint.py::test_smart_turn_fallback_smoke",
        "tests/suites/unit/test_reverify_b_carriers.py::test_field_ac10_probe_matches_capture_v62_lifecycle_listener",
        "tests/suites/unit/test_backup_reader.py::test_reader_export_preserves_every_source_byte_and_job",
        "tests/suites/unit/test_password_policy.py",
        "tests/suites/unit/test_account_unlock.py::test_the_right_pin_unlocks_and_marks_the_unlock_time",
        "tests/suites/integration/test_route_policy.py::test_manifest_matches_every_fastapi_operation",
        "tests/suites/integration/test_static.py::test_every_locale_defines_every_string",
        "tests/suites/meta/test_llm_defaults.py::test_ollama_install_instructions_match_the_default",
        "tests/suites/meta/test_client_failure_registry.py",
    ]
    if (REPO_ROOT / ".git").exists():
        hook = (REPO_ROOT / ".githooks/pre-push").read_text(encoding="utf-8").splitlines()
        clock = "uv run --locked python tests/suites/dom/test_capture_native_source_marker.py"
        dispatch = "uv run --locked python tests/suites/unit/test_ordered_dispatch_http.py"
        password = "uv run --locked python -m tests.suites.unit.test_password_policy"
        assert hook.index("make lint") < hook.index(clock) < hook.index(dispatch)
        assert hook.index(dispatch) < hook.index(password) < hook.index("make typecheck-host")
    assert steps.index(check) < next(i for i, step in enumerate(steps) if step.get("id") == "changes")
    plans = [i for i, step in enumerate(steps) if "ci_shard_tests.py plan-all" in str(step.get("run", ""))]
    assert len(plans) == 2
    assert steps.index(check) < min(plans)


def test_ci_workflow_pins_actions_enables_sysmon_and_never_skips_quality_gate() -> None:
    jobs = cast(dict[str, dict[str, object]], _ci_workflow()["jobs"])
    assert {"static", "pyright", "sharding", "test", "dom", "quality"} <= set(jobs)

    # All third-party actions must be pinned to 40-hex commit SHAs.
    sha_pin = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    for job_name, job in jobs.items():
        for step in cast(list[dict[str, object]], job["steps"]):
            if "uses" in step:
                uses = str(step["uses"])
                assert sha_pin.fullmatch(uses), f"unpinned action in {job_name}: {uses}"

    for job in ("static", "pyright", "sharding"):
        assert "needs" not in jobs[job]
        assert "if" not in jobs[job]
        assert "continue-on-error" not in jobs[job]
    for job, name, command in (
        ("pyright", "Strict Pyright", "uv run --locked pyright --warnings"),
        (
            "sharding",
            "Verify CI sharding, test priorities and coverage gates",
            "uv run --locked python -m pytest tests/suites/meta/test_ci_sharding.py "
            "tests/suites/meta/test_ci_test_priorities.py "
            "tests/suites/meta/test_pre_push_paths.py "
            "tests/suites/meta/test_e2e_shards.py::test_the_shard_runner_reads_what_the_void_plugin_emits "
            "tests/suites/meta/test_e2e_shards.py::test_a_precondition_void_shard_returns_98_and_names_its_kind "
            "tests/suites/meta/test_e2e_shards.py::test_an_exit_98_the_runner_cannot_verify_reads_red "
            "tests/suites/meta/test_e2e_shards.py::test_keeping_going_past_a_void_still_lets_a_later_red_win "
            "-p no:cacheprovider -q",
        ),
    ):
        check = _named_step(job, name)
        assert check["run"] == command
        assert "if" not in check
        assert "continue-on-error" not in check

    # Only preparation detects changes and publishes the shard plans.
    static_job = jobs["static"]
    static_outputs = cast(dict[str, object], static_job["outputs"])
    assert static_outputs["run_tests"] == "${{ steps.changes.outputs.run_tests }}"
    static_steps = cast(list[dict[str, object]], static_job["steps"])
    static_checkout = next(
        step for step in static_steps
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    assert cast(dict[str, object], static_checkout["with"]).get("fetch-depth") == 0
    changes_step = next(
        step for step in static_steps
        if step.get("id") == "changes"
    )
    assert "ci_shard_tests.py changes" in str(changes_step.get("run", ""))
    plan_all_step = next(
        step for step in static_steps
        if "ci_shard_tests.py plan-all" in str(step.get("run", ""))
        and "tests/suites/unit" in str(step["run"])
    )
    assert plan_all_step.get("if") == "steps.changes.outputs.run_tests == 'true'"
    assert "--shards 10 " in str(plan_all_step["run"])
    assert "--timings" in str(plan_all_step["run"])
    assert any(
        str(step.get("uses", "")).startswith("actions/cache/restore@")
        and step.get("if") == "steps.changes.outputs.run_tests == 'true'"
        for step in static_steps
    )
    assert any(
        str(step.get("uses", "")).startswith("actions/upload-artifact@")
        and cast(dict[str, object], step.get("with", {})).get("name") == "ci-plan"
        and step.get("if") == "steps.changes.outputs.run_tests == 'true'"
        for step in static_steps
    )

    test_job = jobs["test"]
    assert test_job["needs"] == ["static", "pyright", "sharding"]
    assert test_job.get("if") == "needs.static.outputs.run_tests == 'true'"
    assert test_job.get("timeout-minutes") == 60
    strategy = cast(dict[str, object], test_job["strategy"])
    assert strategy["fail-fast"] is False
    matrix = cast(dict[str, object], strategy["matrix"])
    assert matrix["shard"] == list(range(1, 11))
    test_steps = cast(list[dict[str, object]], test_job["steps"])
    assert not any(
        "/usr/share/dotnet" in str(step.get("run", ""))
        for step in test_steps
    ), "slow runner SDK deletion step must be removed now that vendor blobs are shared"
    assert not any(
        "ci_shard_tests.py plan" in str(step.get("run", ""))
        for step in test_steps
    ), "shards must download the single plan from static instead of re-collecting"
    assert any(
        str(step.get("uses", "")).startswith("actions/download-artifact@")
        and cast(dict[str, object], step.get("with", {})).get("name") == "ci-plan"
        for step in test_steps
    )

    run_step = next(
        step for step in test_steps
        if "sysmon" in str(step.get("name", ""))
    )
    env = cast(dict[str, object], run_step["env"])
    assert env["COVERAGE_CORE"] == "sysmon"
    run_script = str(run_step["run"])
    expected_basetemp = "${{ runner.temp }}/pytest-shard-${{ matrix.shard }}"
    expected_manifest = ".local/ci-plan/manifest-${{ matrix.shard }}.json"
    assert "ci_shard_tests.py run" in run_script
    assert f'--basetemp "{expected_basetemp}"' in run_script
    assert f'--basetemp="{expected_basetemp}"' in run_script
    assert f"--manifest-files {expected_manifest}" in run_script
    assert f"--ci-shard-file={expected_manifest}" in run_script
    assert "tests/suites/unit tests/suites/integration" not in run_script

    for job in ("test", "dom"):
        upload = next(
            step for step in _ci_steps(job)
            if str(step.get("uses", "")).startswith("actions/upload-artifact@")
        )
        assert upload.get("if") == "always()"
        options = cast(dict[str, object], upload["with"])
        assert options["overwrite"] is True
        if job == "test":
            assert options["include-hidden-files"] is True

    quality_job = jobs["quality"]
    assert quality_job["name"] == (
        "${{ github.event_name == 'pull_request' && github.event.pull_request.draft "
        "&& 'Draft checks (no test shards)' || 'Lint, types, and tests' }}"
    )
    assert set(cast(list[str], quality_job["needs"])) == {"static", "pyright", "sharding", "test", "dom"}
    # Never let a failed upstream job skip the required combined check.
    assert quality_job.get("if") == "always()"
    assert "continue-on-error" not in quality_job
    quality_steps = cast(list[dict[str, object]], quality_job["steps"])
    first_step = quality_steps[0]
    assert "if" not in first_step
    assert "continue-on-error" not in first_step
    first_env = cast(dict[str, object], first_step["env"])
    assert first_env["STATIC_RESULT"] == "${{ needs.static.result }}"
    assert first_env["PYRIGHT_RESULT"] == "${{ needs.pyright.result }}"
    assert first_env["SHARDING_RESULT"] == "${{ needs.sharding.result }}"
    assert first_env["TEST_RESULT"] == "${{ needs.test.result }}"
    assert first_env["DOM_RESULT"] == "${{ needs.dom.result }}"
    assert first_env["RUN_TESTS"] == "${{ needs.static.outputs.run_tests }}"

    gate_script = str(first_step["run"])
    statuses = ("success", "failure", "cancelled", "skipped")
    cases = list(itertools.product(statuses, statuses, statuses, statuses, statuses, ("true", "false", "")))
    # Keep each real gate invocation isolated without starting 3,072 Bash interpreters.
    proc = subprocess.run(
        ["bash", "-uo", "pipefail", "-c", (
            "while IFS='|' read -r STATIC_RESULT PYRIGHT_RESULT SHARDING_RESULT TEST_RESULT DOM_RESULT RUN_TESTS; do\n"
            f"  (set -e\n{gate_script}\n  ) >&2\n"
            '  echo "$?"\n'
            "done"
        )],
        input="".join("|".join(case) + "\n" for case in cases),
        capture_output=True,
        text=True,
        check=True,
    )
    for case, rc in zip(cases, proc.stdout.splitlines(), strict=True):
        static, pyright, sharding, test, dom, run_tests = case
        required = {"true": "success", "false": "skipped"}.get(run_tests)
        allowed = static == pyright == sharding == "success" and test == dom == required
        assert (rc == "0") is allowed, (case, rc)

    for step in quality_steps[1:]:
        assert step.get("if") == "needs.static.outputs.run_tests == 'true'", (
            f"post-gate quality step must run only when run_tests=='true': {step.get('name')}"
        )

    # static (plan-all), test (shard execution), and quality (aggregate) all collect pytest
    # files from unit/integration, so all three must install native shared libraries first.
    for job_key, marker in (
        ("static", "ci_shard_tests.py plan-all"),
        ("test", "ci_shard_tests.py run"),
        ("quality", "ci_shard_tests.py aggregate"),
    ):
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
            if marker in str(step.get("run", ""))
        )
        assert deps_idx is not None, f"{job_key} job must install native collection libraries"
        assert deps_idx < collect_idx, f"{job_key} must install native libraries before collection"

    aggregate_step = next(
        step for step in quality_steps
        if "ci_shard_tests.py aggregate" in str(step.get("run", ""))
    )
    assert "continue-on-error" not in aggregate_step
    agg_script = str(aggregate_step["run"])
    assert "--shards 10 " in agg_script
    assert "--expected-plan .local/ci-plan/expected-nodeids.json" in agg_script
    assert "--require-coverage-core sysmon" in agg_script
    assert "--no-coverage" not in agg_script
    assert "--write-timings .local/ci-timings/node-timings.json" in agg_script
    assert "--cov-min" not in agg_script
    assert any(
        str(step.get("uses", "")).startswith("actions/cache/save@")
        for step in quality_steps
    )

    # Container meta lane (`make test-meta` and worktree helper) must see live files.
    compose_data = cast(
        dict[str, object],
        yaml.safe_load((REPO_ROOT / "compose.yaml").read_text(encoding="utf-8")),
    )
    services = cast(dict[str, dict[str, object]], compose_data["services"])
    volumes = [str(v) for v in cast(list[object], services["therapy"]["volumes"])]
    required_mounts = ("compose.yaml", "Makefile", ".githooks", ".github/workflows/ci.yml")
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


def test_draft_pull_requests_skip_test_shards_until_marked_ready(tmp_path: Path) -> None:
    workflow_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    workflow = cast(dict[object, object], yaml.safe_load(workflow_text))
    # PyYAML reads the bare `on` key as the boolean True.
    triggers = cast(dict[str, dict[str, object]], workflow[True])
    assert {"opened", "synchronize", "reopened", "converted_to_draft", "ready_for_review"} <= set(
        cast(list[str], triggers["pull_request"]["types"]),
    )
    assert triggers["push"] == {"branches": ["main"]}

    jobs = cast(dict[str, dict[str, object]], workflow["jobs"])
    changes_step = next(
        step for step in cast(list[dict[str, object]], jobs["static"]["steps"])
        if step.get("id") == "changes"
    )
    step_env = cast(dict[str, object], changes_step["env"])
    assert step_env["EVENT_NAME"] == "${{ github.event_name }}"
    assert step_env["PR_DRAFT"] == "${{ github.event.pull_request.draft }}"

    # Run the real step script with `uv` replaced by a recorder.
    uv_stub = 'uv() { printf "%s\\n" "$@" > "${UV_STUB_ARGS}"; return "${UV_STUB_RC}"; }\n'
    script = uv_stub + str(changes_step["run"])

    def run_step(
        case: str, event_name: str, draft: str, uv_rc: int = 0,
    ) -> tuple[subprocess.CompletedProcess[str], Path, list[str] | None]:
        case_dir = tmp_path / case
        case_dir.mkdir()
        github_output = case_dir / "github_output"
        github_output.touch()
        uv_args = case_dir / "uv_args"
        proc = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script],
            env={
                **os.environ,
                "EVENT_NAME": event_name,
                "PR_DRAFT": draft,
                "PR_BASE_SHA": "pr-base",
                "PUSH_BEFORE_SHA": "push-before",
                "GITHUB_OUTPUT": str(github_output),
                "UV_STUB_ARGS": str(uv_args),
                "UV_STUB_RC": str(uv_rc),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        args = (
            uv_args.read_text(encoding="utf-8").splitlines() if uv_args.exists() else None
        )
        return proc, github_output, args

    proc, github_output, args = run_step("draft", "pull_request", "true")
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert args is None, "a draft pull request must not run the path filter"
    assert github_output.read_text(encoding="utf-8") == "run_tests=false\n"
    assert "Draft PR: skipping heavy test shards; static checks only." in proc.stdout

    # Only a pull_request event that is a draft skips; everything else runs the path filter.
    for case, event_name, draft, base, diff_mode in (
        ("ready", "pull_request", "false", "pr-base", "three-dot"),
        ("push", "push", "", "push-before", "two-dot"),
        ("push-draft-flag", "push", "true", "push-before", "two-dot"),
        ("other-draft-flag", "workflow_dispatch", "true", "", "two-dot"),
    ):
        proc, github_output, args = run_step(case, event_name, draft)
        assert proc.returncode == 0, (case, proc.stdout, proc.stderr)
        assert args == [
            "run", "--locked", "python", "tests/scripts/ci_shard_tests.py", "changes",
            "--base", base,
            "--diff-mode", diff_mode,
            "--github-output", str(github_output),
        ], case
        assert github_output.read_text(encoding="utf-8") == "", case
        assert "Draft PR" not in proc.stdout, case

    # A path filter that fails must fail the step, never fall back to skipping shards.
    for case, event_name, draft in (
        ("ready-filter-fails", "pull_request", "false"),
        ("push-filter-fails", "push", ""),
    ):
        proc, github_output, args = run_step(case, event_name, draft, uv_rc=3)
        assert proc.returncode != 0, (case, proc.stdout, proc.stderr)
        assert args is not None, case
        assert github_output.read_text(encoding="utf-8") == "", case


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


CACHE_ACTION_SHA = "caa296126883cff596d87d8935842f9db880ef25"
BROWSER_CACHE_PATH = "~/.cache/ms-playwright"


def _named_step(job: str, name: str) -> dict[str, object]:
    return next(step for step in _ci_steps(job) if step.get("name") == name)


def _wrapped_apt_script(script: str, per_attempt_timeout: int) -> tuple[str, str]:
    """Split a step into the script run under ci_apt.py and whatever follows it."""
    match = re.search(
        rf"^python3 tests/scripts/ci_apt\.py run --per-attempt-timeout {per_attempt_timeout}"
        r" -- bash -euo pipefail -c '(.*?)'\n(.*)$",
        script,
        re.S,
    )
    assert match is not None, script
    return match.group(1), match.group(2)


def test_every_apt_step_of_the_test_jobs_fails_over_and_cannot_hang_the_job() -> None:
    expected = {
        ("static", "Install native collection libraries"): (5, 90),
        ("test", "Install system dependencies"): (6, 100),
        ("dom", "Install browsers and a silent audio output"): (8, 120),
        ("quality", "Install native collection libraries"): (5, 90),
    }
    attempts = 1 + len(ci_apt.FALLBACK_MIRRORS)
    for job in ("static", "pyright", "sharding", "test", "dom", "quality"):
        for step in _ci_steps(job):
            if "apt-get" in str(step.get("run", "")):
                assert (job, str(step["name"])) in expected, (job, step["name"])
    for (job, name), (minutes, per_attempt) in expected.items():
        step = _named_step(job, name)
        assert step["timeout-minutes"] == minutes, (job, name)
        assert cast(int, step["timeout-minutes"]) <= 10
        assert attempts * per_attempt < minutes * 60, (job, name)
        wrapped, after = _wrapped_apt_script(str(step["run"]), per_attempt)
        assert "apt-get" in wrapped, (job, name)
        assert "--no-upgrade" in wrapped, (job, name)
        assert "apt-get" not in after, (job, name)
        subprocess.run(["bash", "-n", "-c", str(step["run"])], check=True)


def test_static_installs_the_native_libraries_under_the_apt_failover() -> None:
    for job in ("static", "quality"):
        wrapped, after = _wrapped_apt_script(
            str(_named_step(job, "Install native collection libraries")["run"]), 90,
        )
        assert after == ""
        assert "sudo apt-get update" in wrapped
        assert "sudo apt-get install -y --no-install-recommends --no-upgrade" in wrapped
        for lib in ("libatomic1", "libgl1", "libglib2.0-0t64", "libxcb1"):
            assert lib in wrapped


def test_test_shards_install_their_system_dependencies_under_the_apt_failover() -> None:
    wrapped, after = _wrapped_apt_script(
        str(_named_step("test", "Install system dependencies")["run"]), 100,
    )
    assert after == ""
    assert "sudo apt-get update" in wrapped
    assert "sudo apt-get install -y --no-install-recommends --no-upgrade" in wrapped
    for package in (
        "libatomic1", "libgl1", "libglib2.0-0t64", "libxcb1", "tesseract-ocr",
        "tesseract-ocr-eng", "tesseract-ocr-spa", "tesseract-ocr-por", "age", "ffmpeg",
    ):
        assert package in wrapped


def test_static_reads_the_playwright_pin_and_keeps_the_browsers_for_every_shard() -> None:
    steps = _ci_steps("static")
    names = [str(step.get("name")) for step in steps]
    jobs = cast(dict[str, dict[str, object]], _ci_workflow()["jobs"])
    outputs = cast(dict[str, object], jobs["static"]["outputs"])
    assert outputs["playwright_version"] == "${{ steps.pw_version.outputs.version }}"

    read = steps[names.index("Read pinned Playwright version")]
    assert read["id"] == "pw_version"
    assert read["run"] == (
        'python3 tests/scripts/ci_apt.py playwright-version --lockfile uv.lock'
        ' --github-output "${GITHUB_OUTPUT}"'
    )
    assert names.index("Read pinned Playwright version") == 1

    key = "playwright-browsers-v1-${{ runner.os }}-${{ steps.pw_version.outputs.version }}"
    gate = "steps.changes.outputs.run_tests == 'true' || github.event_name == 'push'"
    missed = "steps.pw_browsers.outputs.cache-hit != 'true'"
    look = steps[names.index("Look for Playwright browsers")]
    fetch = steps[names.index("Fetch Playwright browsers")]
    save = steps[names.index("Save Playwright browsers")]
    assert look["id"] == "pw_browsers"
    assert look["if"] == gate
    assert look["uses"] == f"actions/cache/restore@{CACHE_ACTION_SHA}"
    assert look["with"] == {"path": BROWSER_CACHE_PATH, "key": key, "lookup-only": True}
    assert fetch["if"] == f"({gate}) && {missed}"
    assert fetch["timeout-minutes"] == 8
    assert fetch["run"] == "uv run --locked playwright install chromium firefox webkit"
    assert save["if"] == f"({gate}) && {missed}"
    assert save["uses"] == f"actions/cache/save@{CACHE_ACTION_SHA}"
    assert save["with"] == {"path": BROWSER_CACHE_PATH, "key": key}
    assert (
        names.index("Save the test models")
        < names.index("Look for Playwright browsers")
        < names.index("Fetch Playwright browsers")
        < names.index("Save Playwright browsers")
        < names.index("Upload shard plan")
    )
    assert names.index("Sync locked dependencies") < names.index("Fetch Playwright browsers")


def test_a_browser_shard_restores_the_browsers_and_cannot_hang_installing_them() -> None:
    steps = _ci_steps("dom")
    names = [str(step.get("name")) for step in steps]
    restore = steps[names.index("Restore Playwright browsers")]
    assert restore["uses"] == f"actions/cache/restore@{CACHE_ACTION_SHA}"
    assert restore["with"] == {
        "path": BROWSER_CACHE_PATH,
        "key": "playwright-browsers-v1-${{ runner.os }}-${{ needs.static.outputs.playwright_version }}",
    }
    install = steps[names.index("Install browsers and a silent audio output")]
    assert names.index("Restore Playwright browsers") < names.index(
        "Install browsers and a silent audio output",
    )
    assert cast(int, install["timeout-minutes"]) <= 10

    wrapped, after = _wrapped_apt_script(str(install["run"]), 120)
    assert "uv run --locked playwright install-deps chromium firefox webkit" in wrapped
    assert "sudo apt-get install -y --no-install-recommends --no-upgrade pulseaudio pulseaudio-utils" in wrapped
    assert "playwright install chromium" not in wrapped
    assert after.splitlines() == [
        "uv run --locked playwright install chromium firefox webkit",
        "pulseaudio --start --exit-idle-time=-1",
        "pactl load-module module-null-sink",
    ]
    assert "--with-deps" not in str(install["run"])


def test_the_dom_job_keeps_the_host_runner_the_audio_priority_and_the_models() -> None:
    jobs = cast(dict[str, dict[str, object]], _ci_workflow()["jobs"])
    for job in ("static", "pyright", "sharding", "test", "dom", "quality"):
        assert jobs[job]["runs-on"] == "ubuntu-24.04"
    assert "container" not in jobs["dom"]
    run = str(_named_step("dom", "Run browser shard ${{ matrix.shard }}/9")["run"])
    assert "sudo prlimit --pid $$ --rtprio=99 --nice=40" in run
    assert _named_step("dom", "Restore the test models")["with"] == {
        "path": "${{ env.TEST_MODELS }}",
        "key": "test-models-${{ hashFiles('tests/scripts/fetch_test_models.py') }}",
        "fail-on-cache-miss": True,
    }


def test_the_playwright_pin_is_read_from_the_lockfile(tmp_path: Path) -> None:
    lock_text = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    pinned = re.search(r'\[\[package\]\]\nname = "playwright"\nversion = "([^"]+)"', lock_text)
    assert pinned is not None
    assert ci_apt.read_playwright_version(REPO_ROOT / "uv.lock") == pinned.group(1)

    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(
        'version = 1\n\n[[package]]\nname = "pytest-playwright"\nversion = "0.7.2"\n\n'
        '[[package]]\nname = "playwright"\nversion = "9.8.7"\n',
        encoding="utf-8",
    )
    assert ci_apt.read_playwright_version(lockfile) == "9.8.7"
    lockfile.write_text(
        'version = 1\n\n[[package]]\nname = "pytest-playwright"\nversion = "0.7.2"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="playwright"):
        ci_apt.read_playwright_version(lockfile)


def test_the_playwright_pin_reaches_the_github_output_of_the_step(tmp_path: Path) -> None:
    output = tmp_path / "github-output"
    output.write_text("run_tests=true\n", encoding="utf-8")
    res = subprocess.run(
        [
            sys.executable, "tests/scripts/ci_apt.py", "playwright-version",
            "--lockfile", "uv.lock", "--github-output", str(output),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    version = ci_apt.read_playwright_version(REPO_ROOT / "uv.lock")
    assert res.returncode == 0, res.stdout + res.stderr
    assert version in res.stdout
    assert output.read_text(encoding="utf-8") == f"run_tests=true\nversion={version}\n"


def _write_apt_sources(root: Path) -> dict[str, Path]:
    azure = "http://azure.archive.ubuntu.com/ubuntu/"
    paths = {
        "mirrors": root / "apt-mirrors.txt",
        "legacy": root / "sources.list",
        "deb822": root / "sources.list.d" / "ubuntu.sources",
        "list": root / "sources.list.d" / "extra.list",
        "third_party": root / "sources.list.d" / "microsoft.list",
    }
    paths["deb822"].parent.mkdir()
    paths["mirrors"].write_text(f"{azure}\tpriority:1\nhttps://azure.archive.ubuntu.com/ubuntu\n", encoding="utf-8")
    paths["legacy"].write_text(
        f"deb {azure} noble main\ndeb http://security.ubuntu.com/ubuntu/ noble-security main\n",
        encoding="utf-8",
    )
    paths["deb822"].write_text(
        f"Types: deb\nURIs: {azure}\nSuites: noble noble-updates\nComponents: main\n\n"
        "Types: deb\nURIs: http://security.ubuntu.com/ubuntu/\nSuites: noble-security\n",
        encoding="utf-8",
    )
    paths["list"].write_text(
        "deb https://mirrors.edge.kernel.org/ubuntu/ noble universe\n"
        "deb http://archive.ubuntu.com/ubuntu/ noble multiverse\n",
        encoding="utf-8",
    )
    paths["third_party"].write_text(
        "deb [arch=amd64] https://packages.microsoft.com/ubuntu/24.04/prod noble main\n",
        encoding="utf-8",
    )
    return paths


def test_a_mirror_rewrite_moves_only_the_ubuntu_archive_entries(tmp_path: Path) -> None:
    paths = _write_apt_sources(tmp_path)
    third_party = paths["third_party"].read_text(encoding="utf-8")
    kernel = "https://mirrors.edge.kernel.org/ubuntu/"

    changed = ci_apt.rewrite_ubuntu_mirrors(
        kernel,
        mirrors_file=paths["mirrors"],
        sources_file=paths["legacy"],
        sources_dir=paths["deb822"].parent,
    )

    assert sorted(changed) == sorted([paths["mirrors"], paths["legacy"], paths["deb822"], paths["list"]])
    assert paths["mirrors"].read_text(encoding="utf-8") == f"{kernel}\tpriority:1\n{kernel}\n"
    assert paths["legacy"].read_text(encoding="utf-8") == (
        f"deb {kernel} noble main\ndeb http://security.ubuntu.com/ubuntu/ noble-security main\n"
    )
    deb822 = paths["deb822"].read_text(encoding="utf-8")
    assert f"URIs: {kernel}\nSuites: noble noble-updates" in deb822
    assert "URIs: http://security.ubuntu.com/ubuntu/\n" in deb822
    assert "azure.archive.ubuntu.com" not in deb822
    assert paths["list"].read_text(encoding="utf-8") == (
        f"deb {kernel} noble universe\ndeb {kernel} noble multiverse\n"
    )
    assert paths["third_party"].read_text(encoding="utf-8") == third_party

    assert ci_apt.rewrite_ubuntu_mirrors(
        kernel,
        mirrors_file=paths["mirrors"],
        sources_file=paths["legacy"],
        sources_dir=paths["deb822"].parent,
    ) == []

    archive = "http://archive.ubuntu.com/ubuntu/"
    changed = ci_apt.rewrite_ubuntu_mirrors(
        archive,
        mirrors_file=paths["mirrors"],
        sources_file=tmp_path / "absent.list",
        sources_dir=paths["deb822"].parent,
    )
    assert sorted(changed) == sorted([paths["mirrors"], paths["deb822"], paths["list"]])
    assert paths["mirrors"].read_text(encoding="utf-8") == f"{archive}\tpriority:1\n{archive}\n"
    assert "kernel.org" not in paths["list"].read_text(encoding="utf-8")


def test_the_apt_resilience_settings_are_written_whole(tmp_path: Path) -> None:
    assert ci_apt.APT_RESILIENCE_CONF == (
        'Acquire::Retries "3";\n'
        'Acquire::http::Timeout "20";\n'
        'Acquire::https::Timeout "20";\n'
        'Acquire::ForceIPv4 "true";\n'
        'DPkg::Lock::Timeout "30";\n'
    )
    assert ci_apt.FALLBACK_MIRRORS == (
        "https://mirrors.edge.kernel.org/ubuntu/",
        "http://archive.ubuntu.com/ubuntu/",
    )
    conf = tmp_path / "apt.conf.d" / "99-ci-resilience"
    conf.parent.mkdir()
    ci_apt.write_apt_resilience_conf(conf)
    assert conf.read_text(encoding="utf-8") == ci_apt.APT_RESILIENCE_CONF


def _failover(outcomes: list[int | subprocess.TimeoutExpired]) -> tuple[int, list[str]]:
    events: list[str] = []
    pending = iter(outcomes)

    def run_attempt(command: Sequence[str], timeout_s: int) -> int:
        events.append(f"run {' '.join(command)} {timeout_s}")
        outcome = next(pending)
        if isinstance(outcome, subprocess.TimeoutExpired):
            raise outcome
        return outcome

    def rewrite(mirror: str) -> list[Path]:
        events.append(f"rewrite {mirror}")
        return []

    code = ci_apt.run_with_mirror_failover(
        ["apt-get", "update"],
        per_attempt_timeout_s=90,
        run_attempt=run_attempt,
        write_conf=lambda: events.append("conf"),
        recover=lambda: events.append("recover"),
        rewrite=rewrite,
    )
    return code, events


def test_apt_succeeds_on_the_first_mirror_without_touching_the_sources() -> None:
    assert _failover([0]) == (0, ["conf", "run apt-get update 90"])


def test_apt_fails_over_to_the_kernel_mirror_after_a_failure_or_a_stall() -> None:
    expected = [
        "conf", "run apt-get update 90", "recover",
        "rewrite https://mirrors.edge.kernel.org/ubuntu/", "run apt-get update 90",
    ]
    assert _failover([100, 0]) == (0, expected)
    assert _failover([subprocess.TimeoutExpired("apt-get", 90), 0]) == (0, expected)


def test_apt_fails_over_to_the_ubuntu_archive_after_the_kernel_mirror_fails() -> None:
    code, events = _failover([100, 100, 0])
    assert code == 0
    assert events == [
        "conf", "run apt-get update 90", "recover",
        "rewrite https://mirrors.edge.kernel.org/ubuntu/", "run apt-get update 90", "recover",
        "rewrite http://archive.ubuntu.com/ubuntu/", "run apt-get update 90",
    ]


def test_apt_fails_the_step_when_every_mirror_fails() -> None:
    code, events = _failover([100, subprocess.TimeoutExpired("apt-get", 90), 7])
    assert code == 7
    assert [event for event in events if event.startswith("run")] == ["run apt-get update 90"] * 3
    assert events[-1] == "run apt-get update 90"
    code, _ = _failover([1, 1, subprocess.TimeoutExpired("apt-get", 90)])
    assert code != 0


def test_a_stalled_apt_attempt_is_killed_with_everything_it_started(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    started = time.monotonic()
    with patch.object(ci_apt.subprocess, "run") as privileged, pytest.raises(subprocess.TimeoutExpired):
        ci_apt.run_attempt(
            ["bash", "-c", f"sleep 60 & echo $! > {pid_file}; wait"], timeout_s=1,
        )
    privileged.assert_not_called()
    assert time.monotonic() - started < 30
    child = int(pid_file.read_text(encoding="utf-8"))
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(child, 9)
        pytest.fail("the stalled attempt left its child running")


def test_an_apt_attempt_keeps_its_output_and_its_exit_code(capfd: pytest.CaptureFixture[str]) -> None:
    assert ci_apt.run_attempt(["bash", "-c", "echo to-out; echo to-err >&2; exit 3"], 30) == 3
    captured = capfd.readouterr()
    assert "to-out" in captured.out
    assert "to-err" in captured.err


def test_recovery_clears_partial_lists_and_finishes_interrupted_installs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def record(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(ci_apt.subprocess, "run", record)
    ci_apt.recover_apt()
    flat = [" ".join(call) for call in calls]
    kill_idx = next(i for i, call in enumerate(flat) if "pkill" in call and "apt-get" in call)
    assert any("pkill" in call and "dpkg" in call for call in flat)
    partial_idx = next(i for i, call in enumerate(flat) if "/var/lib/apt/lists/partial/" in call)
    assert any("/var/cache/apt/archives/partial/" in call for call in flat)
    dpkg_idx = flat.index("sudo dpkg --configure -a")
    assert kill_idx < partial_idx < dpkg_idx


@pytest.mark.parametrize("denied", [True, False])
def test_stalled_apt_group_with_privileged_children_targets_only_its_session(denied: bool) -> None:
    command = ["sudo", "apt-get", "update"]
    with (
        patch.object(ci_apt.subprocess, "Popen") as popen,
        patch.object(ci_apt.os, "killpg") as killpg,
        patch.object(ci_apt.os, "geteuid", return_value=1001),
        patch.object(ci_apt.subprocess, "run") as privileged,
    ):
        popen.return_value.pid = 1433574
        popen.return_value.wait.side_effect = [subprocess.TimeoutExpired(command, 1), -9]
        if denied:
            killpg.side_effect = PermissionError
            with pytest.raises(subprocess.TimeoutExpired):
                ci_apt.run_attempt(command, 1)
        else:
            with patch.object(ci_apt, "FALLBACK_MIRRORS", ()):
                code = ci_apt.run_with_mirror_failover(
                    command, per_attempt_timeout_s=1, write_conf=lambda: None,
                )
            assert code == ci_apt.TIMEOUT_EXIT_CODE
    popen.assert_called_once_with(command, start_new_session=True)
    killpg.assert_called_once_with(1433574, signal.SIGKILL)
    privileged.assert_called_once_with(
        ["sudo", "-n", "kill", "-KILL", "--", "-1433574"],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


@pytest.mark.parametrize("pid", [0, 1])
def test_apt_timeout_rejects_special_signal_targets(pid: int) -> None:
    with (
        patch.object(ci_apt.subprocess, "Popen") as popen,
        patch.object(ci_apt.os, "killpg") as killpg,
        patch.object(ci_apt.subprocess, "run") as privileged,
    ):
        popen.return_value.pid = pid
        popen.return_value.wait.side_effect = [subprocess.TimeoutExpired(["bash"], 1), -9]
        with pytest.raises(subprocess.TimeoutExpired):
            ci_apt.run_attempt(["bash"], 1)
    killpg.assert_not_called()
    privileged.assert_not_called()


def test_the_run_command_hands_what_follows_the_dashes_to_the_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[list[str], int]] = []

    def failover(command: Sequence[str], *, per_attempt_timeout_s: int) -> int:
        seen.append((list(command), per_attempt_timeout_s))
        return 5

    monkeypatch.setattr(ci_apt, "run_with_mirror_failover", failover)
    code = ci_apt.main(
        ["run", "--per-attempt-timeout", "150", "--", "bash", "-euo", "pipefail", "-c", "a b"],
    )
    assert code == 5
    assert seen == [(["bash", "-euo", "pipefail", "-c", "a b"], 150)]
    with pytest.raises(SystemExit):
        ci_apt.main(["run", "--per-attempt-timeout", "150", "--"])


def test_installed_update_smoke_requires_both_engines_before_the_browser_plan(tmp_path: Path) -> None:
    steps = _ci_steps("dom")
    smoke = _named_step("dom", "Smoke test the installed app update notice")
    assert not smoke.get("continue-on-error")
    assert smoke["if"] == "matrix.shard == 1 || matrix.shard == 2"
    assert smoke["env"] == {"ENGINE": "${{ matrix.shard == 1 && 'chromium' || 'webkit' }}"}
    install = _named_step("dom", "Install browsers and a silent audio output")
    download = _named_step("dom", "Download shard plan")
    assert steps.index(install) < steps.index(smoke) < steps.index(download)

    names = (
        "test_launch_announces_a_new_release_once",
        "test_first_open_offers_the_next_release",
    )
    report = tmp_path / "launch.xml"
    stub = 'uv() { printf "%s\\n" "$@"; return "$UV_RC"; }\n'
    for engine, cases, status, expected_ok in (
        (
            "chromium",
            f'<testcase name="{names[0]}[chromium-v62]"/><testcase name="{names[1]}[chromium-v62]"/>',
            0,
            True,
        ),
        (
            "webkit",
            f'<testcase name="{names[0]}[webkit-v62]"/><testcase name="{names[1]}[webkit-v62]"/>',
            0,
            True,
        ),
        (
            "webkit",
            f'<testcase name="{names[0]}[webkit-v62]"><skipped/></testcase><testcase name="{names[1]}[webkit-v62]"/>',
            0,
            False,
        ),
        ("chromium", f'<testcase name="{names[0]}[chromium-v62]"/>', 0, False),
        (
            "chromium",
            f'<testcase name="{names[0]}[chromium-v62]"/><testcase name="{names[0]}[chromium-v62]"/>',
            0,
            False,
        ),
        (
            "webkit",
            f'<testcase name="{names[0]}[chromium-v62]"/><testcase name="{names[1]}[webkit-v62]"/>',
            0,
            False,
        ),
        ("chromium", "", 0, False),
        (
            "chromium",
            f'<testcase name="{names[0]}[chromium-v62]"/><testcase name="{names[1]}[chromium-v62]"/>',
            1,
            False,
        ),
    ):
        report.write_text(f"<testsuite>{cases}</testsuite>")
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", stub + str(smoke["run"])],
            cwd=tmp_path,
            env={**os.environ, "ENGINE": engine, "RUNNER_TEMP": str(tmp_path), "UV_RC": str(status)},
            capture_output=True, text=True, check=False,
        )
        args = result.stdout.splitlines()
        assert args[:5] == ["run", "--locked", "python", "-m", "pytest"]
        assert f"--junitxml={report}" in args
        assert args[-2:] == [f"tests/suites/dom/test_pwa_launch_notice.py::{name}[{engine}-v62]" for name in names]
        assert (result.returncode == 0) == expected_ok, result.stderr
