"""Offline test recommendations must never authorize a narrower CI run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.scripts import ci_test_priorities as priorities

ROUTE = "tests/suites/integration/test_route_policy.py"
REGISTRY = "tests/suites/dom/test_no_failure_is_told_on_the_way.py"
UNLOCK = "tests/suites/unit/test_account_unlock.py"
READER = "tests/suites/dom/test_device_unlock_without_a_reader.py"
PUSH = "tests/suites/e2e/test_pwa_service_worker_and_push.py"
OTHER = "tests/suites/unit/test_other.py"


@pytest.fixture
def plan(tmp_path: Path) -> Path:
    (tmp_path / "expected-nodeids.json").write_text(
        json.dumps(
            [
                f"{ROUTE}::test_routes[False]",
                f"{ROUTE}::test_routes[True]",
                f"{UNLOCK}::test_pin",
                f"{OTHER}::test_other",
            ]
        )
    )
    (tmp_path / "dom").mkdir()
    (tmp_path / "dom/expected-nodeids.json").write_text(
        json.dumps(
            [
                f"{REGISTRY}::test_registry",
                f"{READER}::test_pin[webkit-1440]",
            ]
        )
    )
    return tmp_path


def test_priorities_combine_features_changed_modules_and_shared_contracts(
    plan: Path,
) -> None:
    nodes = priorities.inventory(plan)
    before = nodes.copy()
    result = priorities.recommend(
        nodes, ["src/therapy/accounts/unlock.py", READER, OTHER, "docs/guide.md"]
    )
    assert nodes == before
    assert result["full_suite_required"] is True
    assert "nodeids" not in result
    files = result["priority_files"]
    assert set(files) == {ROUTE, REGISTRY, UNLOCK, READER, OTHER}
    assert files[ROUTE]["count"] == 2
    assert files[READER]["reasons"] == ["changed test", "unlock"]
    assert files[UNLOCK]["reasons"] == ["unlock"]
    assert files[OTHER]["reasons"] == ["changed test"]
    assert result["priority_count"] == 6
    assert result["unmapped_changes"] == []
    assert "tests/suites/integration/test_accounts_unlock.py" in result["missing_tests"]


def test_unknown_changes_keep_contracts_visible_and_do_not_claim_a_hit(
    plan: Path,
) -> None:
    changes = [
        "src/therapy/server/static/app.js",
        "tests/conftest.py",
        "tests/suites/unit/test_gone.py",
    ]
    result = priorities.recommend(priorities.inventory(plan), changes)
    assert result["unmapped_changes"] == sorted(changes)
    assert result["full_suite_required"] is True
    assert ROUTE in result["priority_files"]
    assert REGISTRY in result["priority_files"]
    assert OTHER not in result["priority_files"]


def test_secondary_inventory_is_explicit_and_preserves_variants(plan: Path) -> None:
    changes = ["src/therapy/server/static/sw.js"]
    result = priorities.recommend(priorities.inventory(plan), changes)
    assert PUSH in result["missing_tests"]
    assert "e2e" not in result["inventory_counts"]
    extra = plan / "e2e.json"
    extra.write_text(json.dumps([f"{PUSH}::test_push[en]", f"{PUSH}::test_push[es]"]))
    result = priorities.recommend(priorities.inventory(plan, extra), changes)
    assert result["inventory_counts"]["e2e"] == 2
    assert result["priority_files"][PUSH]["count"] == 2
    assert PUSH not in result["missing_tests"]


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        {},
        [1],
        ["bad"],
        [f"{READER}::"],
        [f"{OTHER}::test_other"],
        [f"{READER}::test_a"] * 2,
        ["tests/suites/dom/../test_untrusted.py::test_x"],
    ],
)
def test_bad_browser_inventory_is_an_error(plan: Path, invalid: object) -> None:
    (plan / "dom/expected-nodeids.json").write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="expected-nodeids"):
        priorities.inventory(plan)


def test_missing_inventory_and_unknown_diff_cannot_give_an_empty_pass(
    plan: Path,
) -> None:
    with pytest.raises(ValueError, match="empty diff"):
        priorities.recommend(priorities.inventory(plan), [])
    (plan / "dom/expected-nodeids.json").unlink()
    with pytest.raises(FileNotFoundError):
        priorities.inventory(plan)


def test_workspace_access_and_memory_review_are_cross_feature_checks(
    plan: Path,
) -> None:
    nodes = priorities.inventory(plan)
    data = "tests/suites/dom/test_delete_data_and_account.py"
    queue = "tests/suites/dom/test_review_queue.py"
    translation = "tests/suites/dom/test_memory_translations.py"
    nodes.update(f"{module}::test_example" for module in (data, queue, translation))
    result = priorities.recommend(
        nodes,
        [
            "tests/suites/dom/test_one_unlock_per_launch.py",
            "src/therapy/server/static/ui/memory.js",
            "src/therapy/server/static/app.js",
        ],
    )
    files = result["priority_files"]
    assert files[data]["reasons"] == ["unlock"]
    assert files[queue]["reasons"] == ["memories"]
    assert files[translation]["reasons"] == ["memories"]
    assert "src/therapy/server/static/app.js" in result["unmapped_changes"]


def test_feature_paths_exist_in_the_checkout() -> None:
    root = Path(__file__).resolve().parents[3]
    for sources, tests in priorities.FEATURES.values():
        for source in sources:
            assert (root / "src/therapy" / source).is_file()
        for test in tests:
            suite, name = test.split("/")
            assert (root / "tests/suites" / suite / f"test_{name}.py").is_file()


@pytest.mark.parametrize(
    ("base", "head", "reason"),
    [("short", "HEAD", "malformed base SHA"), ("a" * 40, "short", "full head SHA")],
)
def test_cli_rejects_invalid_revisions(
    plan: Path, base: str, head: str, reason: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        priorities.main(["--plan", str(plan), "--base-sha", base, "--head-sha", head])
    assert error.value.code == 2
    assert reason in capsys.readouterr().err


def test_exact_cases_use_only_collected_shard_priorities(plan: Path) -> None:
    unlock = "tests/suites/dom/test_device_unlock.py::test_a_computer_needs_no_mouse"
    layout = "tests/suites/dom/test_light_mode.py::test_everything_can_be_read_in_light_mode"
    unload = "tests/suites/dom/test_capture_v62_a_hold_the_page_unloads_during_is_kept.py"
    short = f"{unload}::test_a_hold_the_page_unloads_during_leaves_a_durable_draft[300]"
    nodes = [unlock, f"{layout}[check-ins]", f"{layout}[other]", short]
    (plan / "dom/expected-nodeids.json").write_text(json.dumps(nodes))
    result = priorities.recommend(
        priorities.inventory(plan),
        [
            "src/therapy/server/static/ui/sheet.js",
            "src/therapy/server/static/capture-v62/recovery-store.js",
            "unrelated.py",
        ],
    )
    assert result.get("priority_cases") == {
        unlock: ["menu"],
        f"{layout}[check-ins]": ["layout"],
        short: ["durability"],
    }
    assert set(result["priority_files"]) == {ROUTE}
    assert result["priority_count"] == 5
    assert result["unmapped_changes"] == ["unrelated.py"]
    assert result["full_suite_required"] is True


@pytest.mark.parametrize("script", ["ordered-dispatch", "voice-stream-transport", "capture-runtime"])
def test_replay_pair_requires_the_exact_transport_path(plan: Path, script: str) -> None:
    replay = "tests/suites/dom/test_capture_v62_begin_says_whether_the_recording_is_live.py"
    held = f"{replay}::test_a_turn_replayed_while_still_held_stays_live"
    released = f"{replay}::test_a_turn_released_before_its_replay_is_replayed_not_live"
    other = f"{replay}::test_a_turn_opened_after_its_release_is_not_live"
    (plan / "dom/expected-nodeids.json").write_text(json.dumps([held, released, other]))
    nodes = priorities.inventory(plan)
    source = f"src/therapy/server/static/capture-v62/{script}.js"
    result = priorities.recommend(nodes, [source])
    assert result.get("priority_cases") == {held: ["voice replay"], released: ["voice replay"]}
    assert result["unmapped_changes"] == []
    assert not priorities.recommend(nodes, [f"other/{script}.js"])["priority_cases"]


@pytest.mark.parametrize("source", ["data.py", "backup_source.py"])
def test_export_reader_does_not_invent_missing_cases(plan: Path, source: str) -> None:
    reader = "tests/suites/unit/test_backup_reader.py"
    export = f"{reader}::test_reader_export_preserves_every_source_byte_and_job"
    change = f"src/therapy/{source}"
    nodes = priorities.inventory(plan)
    unavailable = priorities.recommend(nodes, [change])
    assert unavailable.get("priority_cases") == {}
    assert unavailable["unmapped_changes"] == [change]
    nodes.update([export, f"{reader}::test_unrelated"])
    result = priorities.recommend(nodes, [change])
    assert result["priority_cases"] == {export: ["backup export"]}
    assert reader not in result["priority_files"]
    assert result["priority_count"] == 4
    changed = priorities.recommend(nodes, [reader])
    assert changed["priority_cases"] == result["priority_cases"]
    assert changed["priority_count"] == 5


@pytest.mark.parametrize("path", ["app.js", "capture-v62/app.js", "ui/memory.js", "review"])
def test_duplicate_edit_preserves_locales_without_double_counting(plan: Path, path: str) -> None:
    queue = "tests/suites/dom/test_review_queue.py"
    edit = f"{queue}::test_duplicate_edit_keeps_the_draft"
    variants = [f"{edit}[{notice}]" for notice in ("en-already exists", "es-Ya existe", r"pt-J\xe1 existe")]
    (plan / "dom/expected-nodeids.json").write_text(json.dumps([*variants, edit + "_other"]))
    change = queue if path == "review" else f"src/therapy/server/static/{path}"
    result = priorities.recommend(priorities.inventory(plan), [change])
    assert result.get("priority_cases") == {case: ["duplicate edit"] for case in variants}
    whole = path in {"review", "ui/memory.js"}
    assert (queue in result["priority_files"]) == whole
    assert result["priority_count"] == (6 if whole else 5)


@pytest.mark.parametrize("path", [
    "src/therapy/server/static/capture-v62/capture-core.js",
    "tests/suites/unit/capture_smart_turn_endpoint.mjs",
    "tests/suites/unit/test_capture_smart_turn_endpoint.py",
])
def test_smart_turn_advice_distinguishes_smoke_from_the_full_sweep(plan: Path, path: str) -> None:
    endpoint = "tests/suites/unit/test_capture_smart_turn_endpoint.py"
    smoke = f"{endpoint}::test_smart_turn_fallback_smoke"
    nodes = priorities.inventory(plan)
    nodes.update([smoke, f"{endpoint}::test_capture_smart_turn_endpoint"])
    report = priorities.recommend(nodes, [path])
    assert report["priority_cases"] == {smoke: ["Smart Turn fallback"]}
    assert (endpoint in report["priority_files"]) == (path == endpoint)
