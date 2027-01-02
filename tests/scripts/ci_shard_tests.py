#!/usr/bin/env python3
"""Deterministic node-balanced CI test sharding, path filtering, disk telemetry, and coverage aggregation."""

from __future__ import annotations

import argparse
import ast
import heapq
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import coverage

REPO_ROOT = Path(__file__).resolve().parents[2]

#: `tests.utils.gate_void.VOID_EXIT_STATUS`. This script also runs outside the `tests` package.
VOID_EXIT_STATUS = 98
#: The share of a shard's sound tests that may be void before its machine is unfit for them.
_VOID_LIMIT = 0.05

#: Allowed passing node outcomes in a valid CI shard report.
_ALLOWED_PASSING_OUTCOMES: frozenset[str] = frozenset({"passed", "xfailed", "skipped"})

#: Expected coverage.py tracer class name for each configured core.
_EXPECTED_TRACER_BY_CORE: dict[str, str] = {
    "sysmon": "SysMonitor",
    "ctrace": "CTracer",
    "pytrace": "PyTracer",
}

_COV_MIN_PATTERN = re.compile(r"^\s*COV_MIN\s*(?:\?=|:=|=)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:#.*)?$")
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_ZERO_SHA = "0" * 40

#: Path prefixes and exact repo-relative filenames that never require running test shards.
_DOCS_ONLY_PREFIXES: tuple[str, ...] = ("docs/", ".local/")
_DOCS_ONLY_EXACT: frozenset[str] = frozenset({"LICENSE"})
#: Prefixes and exact doc paths that are executable test inputs and must run tests.
_FORCE_TEST_PREFIXES: tuple[str, ...] = (".github/",)
_FORCE_TEST_EXACT: frozenset[str] = frozenset({
    "docs/observability.md",
    "docs/voice-stream-v2.md",
})

#: Files with estimated duration >= this threshold are auto-split into individual nodes
#: when AST inspection proves they define no module/session/package/class-scoped fixtures.
AUTO_NODE_SPLIT_THRESHOLD_S: float = 30.0

_XUNIT_NON_FUNCTION_HOOKS: frozenset[str] = frozenset({
    "setup_module",
    "teardown_module",
    "setup_class",
    "teardown_class",
    "setUpModule",
    "tearDownModule",
    "setUpClass",
    "tearDownClass",
})


def read_canonical_cov_min(makefile: Path = REPO_ROOT / "Makefile") -> float:
    """Read the canonical COV_MIN coverage floor from Makefile."""
    for line in makefile.read_text(encoding="utf-8").splitlines():
        match = _COV_MIN_PATTERN.match(line)
        if match:
            return float(match.group(1))
    raise RuntimeError(f"COV_MIN not found in {makefile}")


#: Heavy files whose parameterized nodes are scheduled individually across shards.
#: Verified free of module/session/package/class-scoped fixtures.
NODE_SPLIT_FILES: frozenset[str] = frozenset({
    "tests/suites/unit/test_data_operations_explorer.py",
    "tests/suites/integration/test_streamed_reply_barge_in_matrix.py",
    "tests/suites/integration/test_voice_turn_pipeline.py",
    "tests/suites/integration/test_memory_wave1_contracts.py",
    "tests/suites/unit/test_data_operations_explorer_review.py",
    "tests/suites/integration/test_immediate_memory_wave0.py",
    "tests/suites/unit/test_data_operations_explorer_closing.py",
    "tests/suites/integration/test_streaming_reply_pipeline.py",
})

#: Measured file-level durations (seconds) used as cold-cache fallback weights
#: until cached per-node timings from previous CI runs are available.
FILE_WEIGHTS_S: dict[str, float] = {
    "tests/suites/unit/test_data_operations_explorer.py": 3964.5,
    "tests/suites/integration/test_streamed_reply_barge_in_matrix.py": 3354.0,
    "tests/suites/integration/test_voice_turn_pipeline.py": 659.8,
    "tests/suites/integration/test_memory_wave1_contracts.py": 393.0,
    "tests/suites/unit/test_data_operations_explorer_review.py": 357.2,
    "tests/suites/integration/test_immediate_memory_wave0.py": 280.0,
    "tests/suites/unit/test_data_operations_explorer_closing.py": 242.7,
    "tests/suites/integration/test_streaming_reply_pipeline.py": 219.0,
    "tests/suites/integration/test_emotion_readings_follow_the_message.py": 124.0,
    "tests/suites/integration/test_worker_supervision.py": 94.4,
    "tests/suites/integration/test_inference_synthesis.py": 89.1,
    "tests/suites/integration/test_a_late_first_reply_leaves_no_message_unanswered.py": 68.7,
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
    "tests/suites/unit/test_an_answer_that_lands_is_pushed_at_most_once.py": 30.0,
}

#: Relative heavy node weights inside node-split files so multi-minute searches
#: distribute evenly across runners before dynamic node timings refine them.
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


def is_docs_only_path(path: str) -> bool:
    """Return True only when a repo-relative path belongs strictly to docs/metadata."""
    rel = path.strip()
    while rel.startswith("./"):
        rel = rel[2:]
    if not rel or rel.startswith("/") or "\\" in rel:
        return False
    if ".." in rel.split("/"):
        return False
    if rel.startswith(_FORCE_TEST_PREFIXES) or rel in _FORCE_TEST_EXACT:
        return False
    return (
        rel in _DOCS_ONLY_EXACT
        or rel.startswith(_DOCS_ONLY_PREFIXES)
        or ("/" not in rel and rel.endswith(".md"))
    )


def detect_changed_files(
    base_sha: str | None,
    head_sha: str = "HEAD",
    *,
    diff_mode: str = "three-dot",
    cwd: Path = REPO_ROOT,
) -> tuple[list[str] | None, str]:
    """Return changed repo-relative paths between base_sha and head_sha, or None on error."""
    if diff_mode not in {"two-dot", "three-dot"}:
        raise ValueError(f"unsupported diff_mode: {diff_mode!r}")
    if not base_sha or base_sha == _ZERO_SHA or _HEX_SHA_RE.fullmatch(base_sha) is None:
        return None, f"missing, zeroed, or malformed base SHA: {base_sha!r}"
    for rev in (base_sha, head_sha):
        check = subprocess.run(
            ["git", "cat-file", "-e", f"{rev}^{{commit}}"],
            cwd=cwd,
            capture_output=True,
            check=False,
        )
        if check.returncode != 0:
            return None, f"unreachable commit: {rev!r}"
    diff_args = (
        ["git", "diff", "--name-only", "--no-renames", "-z", f"{base_sha}...{head_sha}"]
        if diff_mode == "three-dot"
        else ["git", "diff", "--name-only", "--no-renames", "-z", base_sha, head_sha]
    )
    res = subprocess.run(diff_args, cwd=cwd, capture_output=True, check=False)
    if res.returncode != 0:
        return None, f"git diff exited {res.returncode}"
    files = [os.fsdecode(part) for part in res.stdout.split(b"\0") if part]
    return files, "ok"


# The launch, account-change and data-panel regressions from #205.
_ACCOUNT_WORKSPACE_CASES = frozenset({
    "tests/suites/dom/test_landing_tail.py::"
    "test_early_launch_waits_to_cache_until_the_same_account_is_uncovered[owner]",
    "tests/suites/dom/test_review_queue.py::"
    "test_pending_and_queued_claim_changes_cancel_on_exit[therapy:account-changed]",
    "tests/suites/dom/test_memory_translations.py::"
    "test_review_translated_reflection_checks_original_before_save[chromium-account]",
    "tests/suites/dom/test_delete_data_and_account.py::"
    "test_danger_zone_actions_fit_their_card[webkit-v62-en-owner]",
    "tests/suites/dom/test_delete_data_and_account.py::"
    "test_guest_confirms_data_wipe_or_account_removal[chromium-v61-data-delete-/api/data-DELETE EVERYTHING-en]",
})
_ACCOUNT_WORKSPACE_PATHS = {
    "src/therapy/server/static/app.js",
    "src/therapy/server/static/capture-v62/app.js",
    "src/therapy/server/static/index.html",
    "src/therapy/server/static/ui/account-gate.js",
    "src/therapy/server/static/ui/owner-accounts.js",
    "src/therapy/server/static/ui/memory.js",
    "src/therapy/server/static/ui/transcript-cache.js",
    "tests/suites/dom/test_your_data.py",
    *(node.partition("::")[0] for node in _ACCOUNT_WORKSPACE_CASES),
}

_REGISTRATION_CASES = {
    "tests/suites/dom/test_ui_polish_layout.py::test_registration_states_the_password_rule_up_front",
    "tests/suites/dom/test_signin_email_password.py::test_creating_an_account_checks_the_password_before_sending",
    "tests/suites/dom/test_signin_password_reset.py::test_a_new_password_is_checked_before_sending",
}
_REGISTRATION_PATHS = {
    "src/therapy/accounts/routes.py",
    "src/therapy/server/static/ui/signin.js",
    "src/therapy/server/static/signin.html",
    "tests/utils/password_policy.py",
    "tests/suites/unit/test_password_policy.py",
    "tests/suites/unit/password-policy.mjs",
    *(node.partition("::")[0] for node in _REGISTRATION_CASES),
}
_CHECK_IN_PATHS = {
    "src/therapy/dialogue/outreach.py",
    "src/therapy/dialogue/proactive.py",
    "src/therapy/server/static/app.js",
    "src/therapy/server/static/capture-v62/app.js",
    "src/therapy/server/static/index.html",
    "src/therapy/server/static/ui/dates.js",
    "src/therapy/server/static/ui/memory.js",
    "tests/suites/dom/test_check_ins.py",
}
_HANDOFF_MODULE = "tests/suites/dom/test_voice_mode_handoff.py"
_DURABILITY_MODULES = {
    _HANDOFF_MODULE,
    "tests/suites/dom/test_capture_v62_a_hold_the_page_unloads_during_is_kept.py",
    "tests/suites/dom/test_capture_pagehide.py",
    "tests/suites/dom/test_capture_startup.py",
}
_DURABILITY_PATHS = {
    "src/therapy/server/static/capture-v62/app.js",
    "src/therapy/server/static/capture-v62/capture-core.js",
    "src/therapy/server/static/capture-v62/capture-graph.js",
    "src/therapy/server/static/capture-v62/capture-runtime.js",
    "src/therapy/server/static/capture-v62/capture-session.js",
    "src/therapy/server/static/capture-v62/frame-clock.js",
    "src/therapy/server/static/capture-v62/mic-capture-worker.js",
    "src/therapy/server/static/capture-v62/native-frame-marker.js",
    "src/therapy/server/static/capture-v62/recovery-store.js",
    "src/therapy/server/static/capture-v62/turn-ledger.js",
    *_DURABILITY_MODULES,
    "tests/suites/dom/capture_clock_checkpoint_refresh.mjs",
    "tests/suites/dom/test_capture_clock_checkpoint_refresh.py",
    "tests/suites/dom/ramp_microphone.py",
}
_RUNTIME_MODULE = "tests/suites/dom/test_capture_v62_runtime.py"
_REOPEN_MODULE = "tests/suites/dom/test_voice_reopen_order.py"
_RELOAD_PATHS = {
    "src/therapy/server/static/capture-v62/capture-runtime.js",
    "src/therapy/server/static/capture-v62/ordered-dispatch.js",
    "src/therapy/server/static/capture-v62/recovery-store.js",
    "src/therapy/server/static/capture-v62/voice-outbox.js",
    _RUNTIME_MODULE,
    _REOPEN_MODULE,
}
_RELOAD_CASES = {
    f"{_RUNTIME_MODULE}::test_a_released_turn_waiting_behind_an_unacknowledged_turn_survives_reload[{checkpoint}]"
    for checkpoint in ("released", "held", "absent")
} | {f"{_RUNTIME_MODULE}::test_a_released_recording_past_the_replay_window_stays_available_after_another_reload"}
_RELOAD_CASES.update(
    f"{_RUNTIME_MODULE}::test_released_draft_waits_for_the_prior_live_upload[{settle}]"
    for settle in ("ack", "expire", "pass")
)
_PLAYOUT_MODULE = "tests/suites/dom/test_background_voice_continuity.py"
_PLAYOUT_PATHS = {
    "src/therapy/integrations/pipecat/pipeline.py",
    "src/therapy/server/static/capture-v62/app.js",
    "src/therapy/server/static/companion.js",
    "tests/suites/dom/reply_playback_fixture.js",
    "tests/suites/integration/test_pipecat_voice_archiver.py",
    _PLAYOUT_MODULE,
}
_WATCHDOG_PATHS = {
    "scripts/watchdog.py",
    "src/therapy/server/static/ui/reconnect.js",
    "tests/suites/dom/test_the_app_speaks_only_once_it_gives_up.py",
}
_LAYOUT_PATHS = {
    "src/therapy/server/static/styles.css",
    "src/therapy/server/static/index.html",
    "src/therapy/server/static/app.js",
    "src/therapy/server/static/capture-v62/app.js",
    "src/therapy/server/static/ui/memory.js",
    "src/therapy/server/static/ui/sheet.js",
    "src/therapy/server/static/ui/tokens.css",
    "tests/suites/dom/test_check_ins.py",
    "tests/suites/dom/test_light_mode.py",
    "tests/suites/dom/test_ui_polish_layout.py",
}
_MENU_PATHS = {
    "src/therapy/server/static/app.js",
    "src/therapy/server/static/capture-v62/app.js",
    "src/therapy/server/static/capture-v62/i18n.js",
    "src/therapy/server/static/index.html",
    "src/therapy/server/static/styles.css",
    "src/therapy/server/static/ui/account-gate.js",
    "src/therapy/server/static/ui/i18n.js",
    "src/therapy/server/static/ui/sheet.js",
    "src/therapy/server/static/ui/tokens.css",
    "tests/menu-regressions.txt",
    "tests/suites/dom/app_screens.py",
    "tests/suites/dom/test_a_notification_tap_reads_its_conversation.py",
    "tests/suites/dom/test_device_unlock.py",
    "tests/suites/dom/test_menu_polish.py",
    "tests/suites/dom/test_more_menu_navigation_stack.py",
}


def _dom_priorities(changed: Sequence[str]) -> list[str]:
    groups: list[str] = []
    if any(path.startswith("src/therapy/accounts/") or path in _ACCOUNT_WORKSPACE_PATHS for path in changed):
        groups.append("account")
    if _REGISTRATION_PATHS.intersection(changed):
        groups.append("registration")
    if _CHECK_IN_PATHS.intersection(changed):
        groups.append("voice")
    if _WATCHDOG_PATHS.intersection(changed):
        groups.append("watchdog")
    if _LAYOUT_PATHS.intersection(changed):
        groups.append("layout")
    if _MENU_PATHS.intersection(changed):
        groups.append("menu")
    if _DURABILITY_PATHS.intersection(changed):
        groups.append("durability")
    if _RELOAD_PATHS.intersection(changed):
        groups.append("reload")
    if "src/therapy/server/static/capture-v62/app.js" in changed:
        groups.append("mic")
    if _PLAYOUT_PATHS.intersection(changed):
        groups.append("playout")
    return groups


def _priority_nodes(nodeids: Sequence[str], groups: Sequence[str]) -> set[str]:
    priority: set[str] = set()
    if "account" in groups:
        priority.update(_ACCOUNT_WORKSPACE_CASES)
    if "registration" in groups:
        priority.update(_REGISTRATION_CASES)
    if "voice" in groups:
        # Share the exact cases and whole modules from make test-voice-regressions.
        selectors = (REPO_ROOT / "tests/voice-regressions.txt").read_text(encoding="utf-8").splitlines()
        priority.update(n for n in nodeids if n in selectors or n.partition("::")[0] in selectors)
    if "watchdog" in groups:
        priority.add(
            "tests/suites/dom/test_the_app_speaks_only_once_it_gives_up.py::"
            "test_the_server_is_given_one_whole_repair_of_its_own"
        )
    if "layout" in groups:
        priority.update({
            "tests/suites/dom/test_ui_polish_layout.py::test_the_desktop_menu_fits_without_scrolling",
            "tests/suites/dom/test_light_mode.py::test_everything_can_be_read_in_light_mode[check-ins]",
        })
    if "menu" in groups:
        priority.update((REPO_ROOT / "tests/menu-regressions.txt").read_text(encoding="utf-8").splitlines())
    if "durability" in groups:
        priority.update(n for n in nodeids if n.partition("::")[0] in _DURABILITY_MODULES)
        priority.add("tests/suites/dom/test_a_held_turn_before_the_mic_is_ready_is_not_lost.py::test_cold_worklet_clock_sampling")
    if "reload" in groups:
        priority.update(_RELOAD_CASES)
        priority.update(n for n in nodeids if n.partition("::")[0] in {_HANDOFF_MODULE, _REOPEN_MODULE})
    if "mic" in groups:
        priority.update({
            "tests/suites/dom/test_capture_v62_a_released_turn_drains_only_on_proof.py::"
            "test_a_new_microphone_mid_hold_is_never_read_for_the_old_ones_turn",
            "tests/suites/dom/test_voice_capture_arming.py::test_ended_conversation_releases_pending_flush_sender_ownership",
            "tests/suites/dom/test_voice_turn_delivery.py::test_the_native_recorder_keeps_the_next_turn_after_reconnect",
        })
    if "playout" in groups:
        case = f"{_PLAYOUT_MODULE}::test_hidden_one_word_answer_is_heard_once_across_rtp_and_archive"
        priority.update(node for node in nodeids if node.partition("[")[0] == case)
    return priority


def should_run_tests(
    base_sha: str | None,
    head_sha: str = "HEAD",
    *,
    diff_mode: str = "three-dot",
    cwd: Path = REPO_ROOT,
) -> tuple[bool, str, list[str]]:
    """Decide whether CI must execute test shards; always fails closed to True."""
    files, reason = detect_changed_files(
        base_sha, head_sha, diff_mode=diff_mode, cwd=cwd,
    )
    if files is None:
        return True, f"fail-closed: {reason}", []
    if not files:
        return True, "fail-closed: empty diff", []
    non_doc = [path for path in files if not is_docs_only_path(path)]
    if non_doc:
        return (
            True,
            f"non-doc changes ({len(non_doc)}/{len(files)}, first: {non_doc[0]})",
            files,
        )
    return False, f"docs-only changes ({len(files)} file(s))", files


def passing_run(listing: str, artifact: str) -> int | None:
    """Return the run of this repository that uploaded `artifact`, given the API's artifact listing."""
    try:
        for entry in json.loads(listing)["artifacts"]:
            run = entry["workflow_run"]
            if (
                entry["name"] == artifact
                and entry["expired"] is False
                and run["head_repository_id"] == run["repository_id"]
            ):
                return int(run["id"])
    except (KeyError, TypeError, ValueError) as exc:
        print(f"ci-passed: unusable artifact listing: {exc!r}", file=sys.stderr)
    return None


def file_is_safe_to_node_split(
    file_path: Path,
    *,
    repo_root: Path = REPO_ROOT,
    _visited: set[Path] | None = None,
) -> bool:
    """Return True iff AST inspection proves the file has no non-function-scoped fixtures."""
    resolved = file_path if file_path.is_absolute() else (repo_root / file_path)
    visited: set[Path] = _visited if _visited is not None else set()
    if resolved in visited:
        return True
    visited.add(resolved)
    if not resolved.is_file():
        return False
    try:
        tree = ast.parse(resolved.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return False

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in _XUNIT_NON_FUNCTION_HOOKS:
                return False
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                func = dec.func
                is_fixture = (
                    (isinstance(func, ast.Name) and func.id == "fixture")
                    or (isinstance(func, ast.Attribute) and func.attr == "fixture")
                )
                if not is_fixture:
                    continue
                if dec.args:
                    first = dec.args[0]
                    if not (isinstance(first, ast.Constant) and first.value == "function"):
                        return False
                for kw in dec.keywords:
                    if kw.arg is None:
                        return False
                    if kw.arg == "scope" and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value == "function"
                    ):
                        return False
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("tests.suites."):
            imported_path = repo_root.joinpath(*node.module.split(".")).with_suffix(".py")
            if imported_path.is_file() and not file_is_safe_to_node_split(
                imported_path, repo_root=repo_root, _visited=visited,
            ):
                return False
    return True


def load_timings(path: Path | None) -> dict[str, float]:
    """Load optional per-node duration JSON ({nodeid: seconds}), falling back to {}."""
    if path is None or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ci-shard: ignoring unreadable timings file {path}: {exc}", file=sys.stderr)
        return {}
    if not isinstance(raw, dict):
        print(f"ci-shard: ignoring malformed timings file {path} (expected JSON object)", file=sys.stderr)
        return {}
    timings: dict[str, float] = {}
    for key, value in cast(dict[object, object], raw).items():
        if (
            isinstance(key, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):
            seconds = float(value)
            if math.isfinite(seconds) and seconds >= 0.0:
                timings[key] = seconds
    return timings


def manifest_files(nodeids: Sequence[str]) -> list[str]:
    """Return unique test file paths referenced by nodeids in first-appearance order."""
    seen: set[str] = set()
    files: list[str] = []
    for nodeid in nodeids:
        file_path = nodeid.split("::", 1)[0]
        if file_path not in seen:
            seen.add(file_path)
            files.append(file_path)
    return files


def load_manifest_files(manifest_path: Path) -> list[str]:
    """Read the test file list from a shard manifest JSON."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RuntimeError(f"manifest must be a JSON object: {manifest_path}")
    data = cast(dict[str, object], raw)
    raw_files = data.get("files")
    if isinstance(raw_files, list) and all(isinstance(item, str) for item in cast(list[object], raw_files)):
        files = cast(list[str], raw_files)
        if files:
            return files
    raw_nodeids = data.get("nodeids")
    if isinstance(raw_nodeids, list) and all(isinstance(item, str) for item in cast(list[object], raw_nodeids)):
        files = manifest_files(cast(list[str], raw_nodeids))
        if files:
            return files
    raise RuntimeError(f"manifest lists zero test files: {manifest_path}")


def collect_nodeids(paths: Sequence[str], *, python: str = sys.executable, cwd: Path = REPO_ROOT) -> list[str]:
    """Collect the exact pytest nodeids (post-deselection) via ci_shard_plugin."""
    with tempfile.TemporaryDirectory(prefix="ci-collect-") as tmp_dir:
        out_file = Path(tmp_dir) / "collected.json"
        cmd = [
            python, "-m", "pytest", "--collect-only", "-q",
            "-p", "no:cacheprovider",
            "-p", "tests.utils.ci_shard_plugin",
            f"--ci-collect-out={out_file}",
            *paths,
        ]
        result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"pytest --collect-only failed (exit {result.returncode}):\n{result.stdout}\n{result.stderr}"
            )
        if not out_file.is_file():
            raise RuntimeError(f"pytest --collect-only did not write {out_file}")
        raw = json.loads(out_file.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not all(isinstance(item, str) for item in cast(list[object], raw)):
            raise RuntimeError("collected nodeids file is malformed")
        nodeids = cast(list[str], raw)
        if not nodeids:
            raise RuntimeError(f"pytest --collect-only yielded zero nodeids for {paths!r}")
        return nodeids


def _static_node_weight(nodeid: str, file_count: int) -> float:
    for prefix, weight in NODE_PREFIX_WEIGHTS_S:
        if nodeid.startswith(prefix):
            return weight
    file_path = nodeid.split("::", 1)[0]
    total = FILE_WEIGHTS_S.get(file_path)
    if total is not None and file_count > 0:
        return max(1.0, total / file_count)
    return 1.0


def build_shard_plan(
    nodeids: Sequence[str],
    shard_count: int,
    *,
    timings: Mapping[str, float] | None = None,
    auto_split_threshold_s: float = AUTO_NODE_SPLIT_THRESHOLD_S,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[list[str]], list[float], set[str]]:
    """Partition nodeids into balanced disjoint shards, returning (shards, loads_s, split_files)."""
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

    observed = timings or {}
    split_files: set[str] = set()
    units: list[tuple[float, str, list[str]]] = []
    for file_path, nodes in sorted(by_file.items()):
        count = len(nodes)
        timed_values = [max(0.01, float(observed[n])) for n in nodes if n in observed]
        if timed_values:
            mean_observed = sum(timed_values) / len(timed_values)
            per_node = [
                max(0.01, float(observed[n])) if n in observed else mean_observed
                for n in nodes
            ]
            file_weight = sum(per_node)
        elif file_path in NODE_SPLIT_FILES:
            per_node = [_static_node_weight(n, count) for n in nodes]
            file_weight = sum(per_node)
        else:
            file_weight = FILE_WEIGHTS_S.get(file_path, min(25.0, max(0.5, count * 0.05)))
            per_node = [max(0.05, file_weight / count) for _ in nodes]

        should_split = file_path in NODE_SPLIT_FILES or (
            count > 1
            and file_weight >= auto_split_threshold_s
            and file_is_safe_to_node_split(Path(file_path), repo_root=repo_root)
        )
        if should_split:
            split_files.add(file_path)
            for nodeid, weight in zip(nodes, per_node, strict=True):
                units.append((weight, nodeid, [nodeid]))
        else:
            units.append((file_weight, file_path, nodes))

    # Longest-Processing-Time-First (LPT) with deterministic lexicographic tie-breaking.
    units.sort(key=lambda item: (-item[0], item[1]))
    heap: list[tuple[float, int]] = [(0.0, idx) for idx in range(shard_count)]
    heapq.heapify(heap)
    shards: list[list[str]] = [[] for _ in range(shard_count)]
    loads: list[float] = [0.0 for _ in range(shard_count)]
    for weight, _key, unit_nodes in units:
        load, idx = heapq.heappop(heap)
        shards[idx].extend(unit_nodes)
        new_load = load + weight
        loads[idx] = new_load
        heapq.heappush(heap, (new_load, idx))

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
    return shards, loads, split_files


def build_shards(
    nodeids: Sequence[str],
    shard_count: int,
    *,
    timings: Mapping[str, float] | None = None,
    auto_split_threshold_s: float = AUTO_NODE_SPLIT_THRESHOLD_S,
    repo_root: Path = REPO_ROOT,
) -> list[list[str]]:
    """Deterministically partition nodeids into `shard_count` balanced, disjoint shards."""
    shards, _loads, _split_files = build_shard_plan(
        nodeids,
        shard_count,
        timings=timings,
        auto_split_threshold_s=auto_split_threshold_s,
        repo_root=repo_root,
    )
    return shards


def _validate_coverage_database(cov_path: Path) -> str | None:
    """Verify a raw coverage database is readable SQLite coverage data with measured lines."""
    if cov_path.stat().st_size == 0:
        return f"empty raw coverage file: {cov_path.name}"
    try:
        data = coverage.CoverageData(basename=str(cov_path))
        data.read()
        measured = data.measured_files()
        line_count = sum(
            sum(1 for line in (data.lines(path) or ()) if line > 0)
            + sum(1 for start, end in (data.arcs(path) or ()) if start > 0 or end > 0)
            for path in measured
        )
    except (coverage.CoverageException, sqlite3.Error, OSError) as exc:
        return f"corrupt raw coverage file {cov_path.name}: {type(exc).__name__}: {exc}"
    if not measured:
        return f"raw coverage file {cov_path.name} recorded zero measured files"
    if line_count == 0:
        return f"raw coverage file {cov_path.name} recorded zero measured lines"
    return None


def _combine_coverage(
    coverage_paths: Sequence[Path],
    *,
    combined_db: Path,
    cov_min: float,
    cov_xml: Path,
    coverage_bin: str | None,
    cwd: Path,
) -> None:
    """Combine raw shard coverage, write the XML report and enforce the floor."""
    cov_exe = coverage_bin or shutil.which("coverage") or str(Path(sys.executable).with_name("coverage"))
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


def verify_and_aggregate(
    *,
    expected_nodeids: Sequence[str],
    shard_count: int,
    artifacts_dir: Path,
    cov_min: float,
    cov_xml: Path,
    expected_coverage_core: str | None = None,
    expected_plan_path: Path | None = None,
    write_timings_path: Path | None = None,
    coverage_bin: str | None = None,
    measures_coverage: bool = True,
    cwd: Path = REPO_ROOT,
) -> dict[str, object]:
    """Verify shard completeness/disjointness/verdicts and combine raw coverage data."""
    expected_tracer: str | None = None
    if expected_coverage_core is not None:
        expected_tracer = _EXPECTED_TRACER_BY_CORE.get(expected_coverage_core)
        if expected_tracer is None:
            raise ValueError(f"unsupported expected_coverage_core: {expected_coverage_core!r}")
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
    if expected_plan_path is not None:
        if not expected_plan_path.is_file():
            errors.append(f"missing expected-nodeids plan file: {expected_plan_path}")
        else:
            raw_plan = json.loads(expected_plan_path.read_text(encoding="utf-8"))
            if not isinstance(raw_plan, list) or not all(
                isinstance(item, str) for item in cast(list[object], raw_plan)
            ):
                errors.append(f"malformed expected-nodeids plan file: {expected_plan_path}")
            else:
                planned_set = set(cast(list[str], raw_plan))
                if planned_set != expected:
                    missing_from_plan = len(expected - planned_set)
                    extra_in_plan = len(planned_set - expected)
                    errors.append(
                        f"expected-nodeids plan drifted from fresh collection "
                        f"(missing={missing_from_plan}, extra={extra_in_plan})"
                    )
    for idx in range(1, shard_count + 1) if measures_coverage else ():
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
    node_timings: dict[str, float] = {}
    outcome_counts: dict[str, int] = defaultdict(int)
    node_outcomes_merged: dict[str, str] = {}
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
        core_dict: dict[str, object] | None = None
        if isinstance(core, dict):
            core_dict = cast(dict[str, object], core)
            cores[idx] = core_dict
        if expected_coverage_core is not None and (
            core_dict is None
            or core_dict.get("configured") != expected_coverage_core
            or core_dict.get("tracer") != expected_tracer
        ):
            errors.append(
                f"shard {idx}: coverage_core={core!r} "
                f"(expected configured={expected_coverage_core!r}, tracer={expected_tracer!r})"
            )

        node_outcomes = raw.get("node_outcomes")
        if not isinstance(node_outcomes, dict):
            errors.append(f"shard {idx}: missing node_outcomes map")
            continue
        shard_nodes = set(cast(dict[str, object], node_outcomes).keys())
        if isinstance(executed, int) and len(shard_nodes) != executed:
            errors.append(
                f"shard {idx}: node_outcomes count ({len(shard_nodes)}) != executed ({executed})"
            )
        duplicates = executed_union.intersection(shard_nodes)
        if duplicates:
            errors.append(
                f"shard {idx}: {len(duplicates)} duplicate node(s) across shards "
                f"(first: {sorted(duplicates)[0]})"
            )
        executed_union.update(shard_nodes)
        for nodeid, info in cast(dict[str, dict[str, object]], node_outcomes).items():
            outcome = str(info.get("outcome", "unknown"))
            outcome_counts[outcome] += 1
            node_outcomes_merged[nodeid] = outcome
            if outcome not in _ALLOWED_PASSING_OUTCOMES:
                errors.append(f"shard {idx}: disallowed node outcome {nodeid} outcome={outcome!r}")
            total_s = max(0.0, float(cast(float | int, info.get("total_s", 0.0))))
            all_timings.append((total_s, nodeid, outcome))
            node_timings[nodeid] = round(total_s, 4)

    missing_shards = sorted(set(range(1, shard_count + 1)) - seen_shards)
    if missing_shards:
        errors.append(f"missing shard report(s): {missing_shards}")

    for cov_path in coverage_paths:
        if cov_error := _validate_coverage_database(cov_path):
            errors.append(cov_error)

    missing_nodes = sorted(expected - executed_union)
    extra_nodes = sorted(executed_union - expected)
    if missing_nodes:
        errors.append(f"{len(missing_nodes)} collected node(s) missing from shard union (first: {missing_nodes[0]})")
    if extra_nodes:
        errors.append(f"{len(extra_nodes)} unexpected node(s) in shard union (first: {extra_nodes[0]})")

    if errors:
        raise RuntimeError("CI shard verification failed:\n- " + "\n- ".join(errors))

    if measures_coverage:
        _combine_coverage(
            coverage_paths,
            combined_db=artifacts_dir / ".coverage.combined",
            cov_min=cov_min,
            cov_xml=cov_xml,
            coverage_bin=coverage_bin,
            cwd=cwd,
        )

    if write_timings_path is not None:
        write_timings_path.parent.mkdir(parents=True, exist_ok=True)
        write_timings_path.write_text(
            json.dumps(dict(sorted({**load_timings(write_timings_path), **node_timings}.items())), indent=2) + "\n",
            encoding="utf-8",
        )

    all_timings.sort(reverse=True)
    return {
        "shards": shard_count,
        "expected": len(expected),
        "executed": len(executed_union),
        "cov_min": cov_min,
        "outcomes": dict(sorted(outcome_counts.items())),
        "node_outcomes": node_outcomes_merged,
        "node_timings": node_timings,
        "coverage_cores": cores,
        "slowest": [
            {"nodeid": nodeid, "total_s": round(total, 2), "outcome": outcome}
            for total, nodeid, outcome in all_timings[:20]
        ],
    }


def _disk_targets(basetemp: Path | None = None) -> list[str]:
    candidates: list[Path | None] = [
        REPO_ROOT / ".venv",
        REPO_ROOT / ".local",
        Path.home() / ".cache",
        Path(os.environ["THERAPY_DATA_DIR"]) if os.environ.get("THERAPY_DATA_DIR") else None,
        Path(os.environ["RUNNER_TEMP"]) if os.environ.get("RUNNER_TEMP") else None,
        basetemp,
    ]
    tmp_root = Path(tempfile.gettempdir())
    for pytest_dir in sorted(tmp_root.glob("pytest-of-*")):
        candidates.append(pytest_dir)
    seen: set[str] = set()
    existing: list[str] = []
    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        resolved = str(candidate)
        if resolved not in seen:
            seen.add(resolved)
            existing.append(resolved)
    return existing


def print_disk_report(label: str, *, basetemp: Path | None = None) -> None:
    """Emit free bytes, free inodes, and bounded directory sizes to live CI stdout."""
    print(f"=== disk telemetry: {label} ===", flush=True)
    for cmd in (["df", "-h", "/"], ["df", "-i", "/"]):
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.stdout:
            sys.stdout.write(res.stdout)
    existing = _disk_targets(basetemp=basetemp)
    for target in existing:
        du = subprocess.run(["du", "-sh", "--", target], capture_output=True, text=True, check=False)
        if du.stdout:
            sys.stdout.write(du.stdout)
    sys.stdout.flush()


def run_with_disk_monitor(
    command: Sequence[str],
    *,
    interval_s: float = 120.0,
    basetemp: Path | None = None,
) -> int:
    """Run a child command while periodically emitting live disk/inode samples."""
    stop = threading.Event()
    sample_index = 0

    def monitor() -> None:
        nonlocal sample_index
        while not stop.wait(interval_s):
            sample_index += 1
            print_disk_report(f"during-tests-{sample_index}", basetemp=basetemp)

    print_disk_report("before-tests", basetemp=basetemp)
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        completed = subprocess.run(list(command), check=False)
        return int(completed.returncode)
    finally:
        stop.set()
        watcher.join(timeout=2.0)
        print_disk_report("after-tests", basetemp=basetemp)


def rerun_voided_tests(command: Sequence[str], report_path: Path) -> int:
    """Run once more, by themselves, the tests a shard certified void (exit 98).

    Only a pass clears a void. The shard also fails if the machine lost the microphone of
    more than one sound test in twenty: it proves nothing.
    """
    report = cast(dict[str, Any], json.loads(report_path.read_text(encoding="utf-8")))
    voided = cast(dict[str, dict[str, Any]], report["voided"])
    lines = [f"### {len(voided)} of {report['sound_tests']} sound tests void: the runner lost their microphone"]
    lines += [f"- `{nodeid}`: `{json.dumps(void['evidence'])}`" for nodeid, void in voided.items()]
    second_path = report_path.with_name("voided-report.json")
    if len(voided) > max(1, report["sound_tests"] * _VOID_LIMIT):
        code = VOID_EXIT_STATUS
        lines.append("Too many. This runner is unfit for them.")
    else:
        manifest = report_path.with_name("voided-manifest.json")
        manifest.write_text(
            json.dumps({**{key: report[key] for key in ("shard_index", "shard_count")}, "nodeids": list(voided)}),
            encoding="utf-8",
        )
        replaced = {
            "--ci-shard-file": manifest,
            "--ci-shard-report": second_path,
            "--junitxml": report_path.with_name("voided-junit.xml"),
        }
        options = [part.partition("=")[0] for part in command]
        again = [
            f"{option}={replaced[option]}" if option in replaced else part
            for option, part in zip(options, command, strict=True)
        ]
        code = subprocess.run(again, check=False).returncode
        if code == 0:
            second = cast(dict[str, Any], json.loads(second_path.read_text(encoding="utf-8")))
            outcomes = second["node_outcomes"]
            if outcomes.keys() != voided.keys() or any(info["outcome"] != "passed" for info in outcomes.values()):
                code = VOID_EXIT_STATUS
            else:
                report["node_outcomes"].update(outcomes)
                report.update(void=0, exitstatus=0)
                report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        lines.append("Each passed when run again." if code == 0 else "Run again, they did not all pass.")
    print("\n".join(lines), flush=True)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    return code


def _write_manifest(
    out_path: Path,
    *,
    shard_index: int,
    shard_count: int,
    total_collected: int,
    estimated_s: float,
    nodeids: list[str],
    priority_nodeids: Sequence[str] = (),
) -> list[str]:
    files = manifest_files(nodeids)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "shard_index": shard_index,
                "shard_count": shard_count,
                "total_collected": total_collected,
                "estimated_s": round(estimated_s, 2),
                "files": files,
                "nodeids": nodeids,
                **({"priority_nodeids": priority_nodeids} if priority_nodeids else {}),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return files


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CI test sharding and coverage aggregation.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_changes = sub.add_parser("changes", help="Classify changed paths to decide if tests must run.")
    p_changes.add_argument("--base", default="")
    p_changes.add_argument("--head", default="HEAD")
    p_changes.add_argument("--diff-mode", choices=("two-dot", "three-dot"), default="three-dot")
    p_changes.add_argument("--github-output", type=Path, default=None)
    p_changes.add_argument("--cwd", type=Path, default=REPO_ROOT)

    p_passing = sub.add_parser(
        "passing-run", help="Find the run that uploaded an artifact in the API listing on stdin.",
    )
    p_passing.add_argument("--artifact", required=True)
    p_passing.add_argument("--github-output", type=Path, required=True)

    p_plan = sub.add_parser("plan", help="Collect tests and write one shard's nodeid manifest.")
    p_plan.add_argument("--shards", type=int, required=True)
    p_plan.add_argument("--shard", type=int, required=True)
    p_plan.add_argument("--out", type=Path, required=True)
    p_plan.add_argument("--timings", type=Path, default=None)
    p_plan.add_argument("paths", nargs="+")

    p_plan_all = sub.add_parser(
        "plan-all",
        help="Collect tests once and write expected-nodeids.json plus all shard manifests.",
    )
    p_plan_all.add_argument("--shards", type=int, required=True)
    p_plan_all.add_argument("--out-dir", type=Path, required=True)
    p_plan_all.add_argument("--timings", type=Path, default=None)
    p_plan_all.add_argument("paths", nargs="+")

    p_agg = sub.add_parser("aggregate", help="Verify all shard reports and combine coverage.")
    p_agg.add_argument("--shards", type=int, required=True)
    p_agg.add_argument("--artifacts-dir", type=Path, required=True)
    p_agg.add_argument(
        "--cov-min",
        type=float,
        default=None,
        help="Minimum combined coverage percentage (defaults to COV_MIN in Makefile).",
    )
    p_agg.add_argument("--makefile", type=Path, default=REPO_ROOT / "Makefile")
    p_agg.add_argument(
        "--require-coverage-core",
        choices=tuple(sorted(_EXPECTED_TRACER_BY_CORE)),
        default=None,
    )
    p_agg.add_argument("--expected-plan", type=Path, default=None)
    p_agg.add_argument("--write-timings", type=Path, default=None, help="Add node timings to this JSON file.")
    p_agg.add_argument(
        "--no-coverage",
        action="store_true",
        help="Verify the shard reports of a lane that measures no Python coverage.",
    )
    p_agg.add_argument("--cov-xml", type=Path, default=Path("coverage.xml"))
    p_agg.add_argument("paths", nargs="+")

    p_disk = sub.add_parser("disk-report", help="Print runner disk and inode headroom.")
    p_disk.add_argument("--label", default="snapshot")
    p_disk.add_argument("--basetemp", type=Path, default=None)

    p_run = sub.add_parser("run", help="Run a test command with periodic disk/inode telemetry.")
    p_run.add_argument("--interval-s", type=float, default=120.0)
    p_run.add_argument("--basetemp", type=Path, default=None)
    p_run.add_argument("--manifest-files", type=Path, default=None)
    p_run.add_argument(
        "--rerun-voided", type=Path, default=None, metavar="REPORT",
        help="When the command exits 98, run the void tests of this shard report once more.",
    )
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    if args.command == "changes":
        run_tests, reason, changed = should_run_tests(
            args.base, args.head, diff_mode=args.diff_mode, cwd=args.cwd,
        )
        flag = "true" if run_tests else "false"
        print(f"ci-changes: run_tests={flag} ({reason})", flush=True)
        if args.github_output is not None:
            args.github_output.parent.mkdir(parents=True, exist_ok=True)
            with args.github_output.open("a", encoding="utf-8") as handle:
                handle.write(f"run_tests={flag}\n")
                if groups := _dom_priorities(changed):
                    handle.write(f"dom_priorities={' '.join(groups)}\n")
        return 0
    if args.command == "passing-run":
        run_id = passing_run(sys.stdin.read(), args.artifact)
        print(f"{args.artifact}: {run_id or 'no passing run'}", flush=True)
        with args.github_output.open("a", encoding="utf-8") as handle:
            handle.write(f"run_id={run_id or ''}\n")
        return 0
    if args.command == "disk-report":
        print_disk_report(args.label, basetemp=args.basetemp)
        return 0
    if args.command == "run":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("run requires a command after --")
        if args.manifest_files is not None:
            cmd.extend(load_manifest_files(args.manifest_files))
        code = run_with_disk_monitor(cmd, interval_s=float(args.interval_s), basetemp=args.basetemp)
        if code == VOID_EXIT_STATUS and args.rerun_voided is not None:
            return rerun_voided_tests(cmd, args.rerun_voided)
        return code
    if args.command == "plan":
        shard_num = int(args.shard)
        shard_total = int(args.shards)
        if not 1 <= shard_num <= shard_total:
            parser.error(f"--shard must be between 1 and {shard_total}")
        nodeids = collect_nodeids(args.paths)
        timings = load_timings(args.timings)
        shards, loads, _split_files = build_shard_plan(nodeids, shard_total, timings=timings)
        selected = shards[shard_num - 1]
        files = _write_manifest(
            args.out,
            shard_index=shard_num,
            shard_count=shard_total,
            total_collected=len(nodeids),
            estimated_s=loads[shard_num - 1],
            nodeids=selected,
        )
        print(
            f"ci-shard: shard {shard_num}/{shard_total} selected {len(selected)} of {len(nodeids)} "
            f"nodes across {len(files)} file(s) (est {loads[shard_num - 1]:.1f}s)",
            flush=True,
        )
        return 0
    if args.command == "plan-all":
        shard_total = int(args.shards)
        if shard_total < 1:
            parser.error("--shards must be >= 1")
        nodeids = collect_nodeids(args.paths)
        timings = load_timings(args.timings)
        shards, loads, split_files = build_shard_plan(nodeids, shard_total, timings=timings)
        out_dir: Path = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "expected-nodeids.json").write_text(
            json.dumps(nodeids, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"ci-shard: planned {len(nodeids)} nodes into {shard_total} shards "
            f"(timings={len(timings)}, node_split_files={len(split_files)})",
            flush=True,
        )
        priority = _priority_nodes(nodeids, os.environ.get("CI_DOM_PRIORITIES", "").split())
        for idx, shard_nodes in enumerate(shards, start=1):
            files = _write_manifest(
                out_dir / f"manifest-{idx}.json",
                shard_index=idx,
                shard_count=shard_total,
                total_collected=len(nodeids),
                estimated_s=loads[idx - 1],
                nodeids=shard_nodes,
                priority_nodeids=[node for node in shard_nodes if node in priority],
            )
            print(
                f"  shard {idx}/{shard_total}: {len(shard_nodes)} nodes, "
                f"{len(files)} files, est {loads[idx - 1]:.1f}s",
                flush=True,
            )
        return 0
    if args.command == "aggregate":
        cov_min = (
            float(args.cov_min)
            if args.cov_min is not None
            else read_canonical_cov_min(args.makefile)
        )
        expected = collect_nodeids(args.paths)
        summary = verify_and_aggregate(
            expected_nodeids=expected,
            shard_count=args.shards,
            artifacts_dir=args.artifacts_dir,
            cov_min=cov_min,
            cov_xml=args.cov_xml,
            expected_coverage_core=args.require_coverage_core,
            expected_plan_path=args.expected_plan,
            write_timings_path=args.write_timings,
            measures_coverage=not args.no_coverage,
        )
        printable = {
            key: value
            for key, value in summary.items()
            if key not in {"node_outcomes", "node_timings"}
        }
        print("=== CI shard verification summary ===", flush=True)
        print(json.dumps(printable, indent=2), flush=True)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
