"""Suggest test modules and exact cases to run first, using a previously collected CI plan.

Run from the project root with:
    uv run --locked python -m tests.scripts.ci_test_priorities --plan PATH --base-sha SHA

Use a ci-plan artifact from the revision being analyzed. Its inventories have no
revision stamp. priority_cases identifies focused checks even within recommended
modules. priority_count counts their union once. The full suite remains required.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict, cast

from tests.scripts.ci_shard_tests import (
    _RELOAD_PATHS,  # pyright: ignore[reportPrivateUsage]
    _dom_priorities,  # pyright: ignore[reportPrivateUsage]
    _priority_nodes,  # pyright: ignore[reportPrivateUsage]
    detect_changed_files,
    is_docs_only_path,
)


class Priority(TypedDict):
    count: int
    reasons: list[str]


class Report(TypedDict):
    full_suite_required: bool
    inventory_counts: dict[str, int]
    priority_count: int
    priority_files: dict[str, Priority]
    priority_cases: dict[str, list[str]]
    unmapped_changes: list[str]
    missing_tests: list[str]


def inventory(plan: Path, e2e: Path | None = None) -> set[str]:
    """Preserve every parameterization without running collection."""
    nodes: set[str] = set()
    sources = [
        (plan / "expected-nodeids.json", {"unit", "integration"}),
        (plan / "dom/expected-nodeids.json", {"dom"}),
    ]
    if e2e is not None:
        sources.append((e2e, {"e2e"}))
    for path, required in sources:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"{path}: expected a list of node IDs")
        suites: set[str] = set()
        for node in cast(list[object], raw):
            if not isinstance(node, str) or node in nodes:
                raise ValueError(f"{path}: invalid or duplicate node ID {node!r}")
            file, _, name = node.partition("::")
            match = re.fullmatch(r"tests/suites/(\w+)/test_[\w.-]+\.py", file)
            if not match or not name.strip() or match[1] not in required:
                raise ValueError(f"{path}: unexpected node ID {node!r}")
            suites.add(match[1])
            nodes.add(node)
        if required != suites:
            raise ValueError(f"{path}: missing suites {sorted(required - suites)}")
    return nodes


# Exact paths only. The shared app bundles and server entry point span many features.
FEATURES: dict[str, tuple[set[str], set[str]]] = {
    "check-ins": (
        {"dialogue/outreach.py", "dialogue/proactive.py", "server/static/ui/dates.js"},
        {
            "unit/proactive",
            "integration/check_in_delivery",
            "integration/outreach",
            "dom/check_ins",
            "dom/reflections_controls",
        },
    ),
    "language": (
        {
            "dialogue/language_choice.py",
            "dialogue/anthropic_cache.py",
            "server/static/ui/i18n.js",
            "server/static/capture-v62/i18n.js",
        },
        {
            "unit/language_choice",
            "unit/reply_language_requests",
            "integration/first_message_language",
            "dom/i18n_completeness",
            "dom/language_ui",
            "dom/shell_extension_surfaces",
            "e2e/reply_language_follows_each_utterance_when_the_language_changes_mid_conversation",
        },
    ),
    "unlock": (
        {"accounts/unlock.py", "server/static/ui/account-gate.js"},
        {
            "unit/account_unlock",
            "integration/accounts_unlock",
            "dom/device_unlock_without_a_reader",
            "dom/one_unlock_per_launch",
            "dom/accounts_lock",
            "dom/delete_data_and_account",
            "dom/your_data",
        },
    ),
    "memories": (
        {"server/static/ui/memory.js"},
        {
            "integration/memory_translation",
            "dom/memories",
            "dom/memory_translations",
            "dom/review_queue",
        },
    ),
    "notifications": (
        {"voice/push.py", "server/static/sw.js"},
        {
            "unit/answer_push_payload",
            "unit/webpush_sender_headers",
            "integration/push_api",
            "dom/a_notification_tap_reads_its_conversation",
            "dom/push_resilience",
            "e2e/pwa_service_worker_and_push",
        },
    ),
    "app updates": (
        {
            "server/static/ui/app-update.js",
            "server/static/sw.js",
            "server/shell_manifest.py",
            "server/static/manifest.webmanifest",
        },
        {
            "unit/sw_precache_graph",
            "unit/shell_manifest",
            "dom/manual_update_activation",
            "dom/one_unlock_per_launch",
            "dom/pwa_launch_notice",
            "dom/pwa_hybrid_auto_refresh",
            "e2e/pwa_installability",
        },
    ),
    "voice reload": (
        {
            path.removeprefix("src/therapy/")
            for path in _RELOAD_PATHS
            if path.startswith("src/therapy/")
        },
        {
            "e2e/a_pending_voice_turn_does_not_survive_a_reload",
            "e2e/a_reload_keeps_my_message_waiting_until_its_words_are_back",
        },
    ),
    "voice capture": (
        {
            f"server/static/capture-v62/{name}.js"
            for name in (
                "capture-graph",
                "capture-core",
                "frame-clock",
                "turn-ledger",
                "render-worklet",
            )
        },
        {
            "unit/frame_clock_guard",
            "unit/ramp_span",
            "dom/mic_capture_clock",
            "dom/capture_native_source_marker",
            "dom/a_full_house_is_not_an_outage",
            "dom/capture_v62_one_dock_at_a_time",
            "e2e/firefox_push_to_talk_stores_pcm",
        },
    ),
}


_REPLAY = "tests/suites/dom/test_capture_v62_begin_says_whether_the_recording_is_live.py"
_REVIEW = "tests/suites/dom/test_review_queue.py"
_READER = "tests/suites/unit/test_backup_reader.py"
_ENDPOINT = "tests/suites/unit/test_capture_smart_turn_endpoint.py"
_PIPELINE = "tests/suites/integration/test_voice_turn_pipeline.py"
_ADMISSION = "tests/suites/integration/test_accounts_voice_channel_lock.py"
_CASES = {
    "voice ingress": (
        {
            "src/therapy/integrations/pipecat/pipeline.py",
            "src/therapy/voice/peer_admission.py",
            _PIPELINE,
            _ADMISSION,
        },
        {
            f"{_PIPELINE}::test_a_suspended_turn_end_cannot_consume_the_next_turn",
            f"{_PIPELINE}::test_back_to_back_audio_turns_are_each_confirmed_as_themselves",
            f"{_PIPELINE}::test_a_silent_turn_cannot_lend_its_id_to_the_next_turn",
            f"{_ADMISSION}::test_a_held_turn_begun_before_the_lock_is_refused_at_its_end",
            f"{_ADMISSION}::test_a_held_turn_still_admitted_at_its_end_is_taken",
        },
    ),
    "Smart Turn fallback": (
        {
            "src/therapy/server/static/capture-v62/capture-core.js",
            "tests/suites/unit/capture_smart_turn_endpoint.mjs",
            _ENDPOINT,
        },
        {f"{_ENDPOINT}::test_smart_turn_fallback_smoke"},
    ),
    "voice outbox": (
        {
            "src/therapy/server/static/capture-v62/voice-outbox.js",
            "tests/suites/unit/voice-outbox.test.mjs",
        },
        {"tests/suites/unit/test_voice_outbox.py::test_the_voice_outbox_delivers_what_the_page_kept"},
    ),
    "voice delivery": (
        {"tests/suites/dom/voice_capture_observer.py"},
        {
            "tests/suites/dom/test_a_fault_the_app_can_repair_is_not_told.py"
            "::test_a_message_the_server_would_not_have_now_goes_again_by_itself",
            "tests/suites/dom/test_voice_unsent_recovery.py"
            "::test_late_server_settlement_removes_recovery_audio_and_its_bubble",
            "tests/suites/dom/test_voice_modes_use_the_acked_path.py"
            "::test_a_latched_tap_turn_is_delivered_as_one_buffered_turn",
        },
    ),
    "voice replay": (
        {
            f"src/therapy/server/static/capture-v62/{name}.js"
            for name in ("ordered-dispatch", "capture-runtime", "voice-stream-transport")
        },
        {
            f"{_REPLAY}::test_a_turn_replayed_while_still_held_stays_live",
            f"{_REPLAY}::test_a_turn_released_before_its_replay_is_replayed_not_live",
        },
    ),
    "backup export": (
        {"src/therapy/data.py", "src/therapy/backup_source.py", _READER},
        {f"{_READER}::test_reader_export_preserves_every_source_byte_and_job"},
    ),
    "duplicate edit": (
        {
            "src/therapy/server/static/ui/memory.js",
            "src/therapy/server/static/app.js",
            "src/therapy/server/static/capture-v62/app.js",
            _REVIEW,
        },
        {f"{_REVIEW}::test_duplicate_edit_keeps_the_draft"},
    ),
}


def _exact_cases(
    nodes: set[str], changed: set[str], unmapped: set[str]
) -> dict[str, list[str]]:
    triggers: defaultdict[str, set[str]] = defaultdict(set)
    for path in changed:
        for group in _dom_priorities([path]):
            triggers[group].add(path)

    cases: defaultdict[str, set[str]] = defaultdict(set)
    dom = [node for node in nodes if node.startswith("tests/suites/dom/")]
    for group, paths in triggers.items():
        for node in nodes.intersection(_priority_nodes(dom, [group])):
            cases[node].add(group)
            unmapped.difference_update(paths)
    for reason, (paths, functions) in _CASES.items():
        if changed.intersection(paths):
            for node in nodes:
                if node.partition("[")[0] in functions:
                    cases[node].add(reason)
                    unmapped.difference_update(paths)
    return {node: sorted(cases[node]) for node in sorted(cases)}


def recommend(nodes: set[str], changes: Sequence[str]) -> Report:
    if not changes:
        raise ValueError("empty diff")
    files = Counter(node.partition("::")[0] for node in nodes)
    changed = {path for path in changes if not is_docs_only_path(path)}
    reasons: defaultdict[str, set[str]] = defaultdict(set)
    for path in changed.intersection(files):
        reasons[path].add("changed test")
    unmapped = changed.difference(files)
    if changed:
        for contract in (
            "integration/test_route_policy",
            "integration/test_static",
            "dom/test_no_failure_is_told_on_the_way",
        ):
            reasons[f"tests/suites/{contract}.py"].add("shared contract")
    for feature, (sources, tests) in FEATURES.items():
        paths = {f"src/therapy/{path}" for path in sources}
        modules = {
            f"tests/suites/{suite}/test_{name}.py"
            for suite, name in (test.split("/") for test in tests)
        }
        if changed.intersection(paths | modules):
            unmapped.difference_update(paths)
            for module in modules:
                reasons[module].add(feature)

    counts: Counter[str] = Counter()
    for path, count in files.items():
        counts[path.split("/")[2]] += count
    priority = {
        path: Priority(count=files[path], reasons=sorted(reasons[path]))
        for path in sorted(reasons.keys() & files.keys())
    }
    cases = _exact_cases(nodes, changed, unmapped)
    return Report(
        full_suite_required=True,
        inventory_counts=dict(counts),
        priority_count=sum(
            node in cases or node.partition("::")[0] in priority for node in nodes
        ),
        priority_cases=cases,
        priority_files=priority,
        unmapped_changes=sorted(unmapped),
        missing_tests=sorted(reasons.keys() - files.keys()),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, required=True, help="extracted ci-plan directory"
    )
    parser.add_argument(
        "--e2e", type=Path, help="optional JSON list of collected end-to-end node IDs"
    )
    parser.add_argument("--base-sha", required=True, help="full PR base commit SHA")
    parser.add_argument(
        "--head-sha", default="HEAD", help="full PR head commit SHA (defaults to HEAD)"
    )
    args = parser.parse_args(argv)
    if args.head_sha != "HEAD" and not re.fullmatch("[0-9a-fA-F]{40}", args.head_sha):
        parser.error("expected a full head SHA")
    changes, reason = detect_changed_files(args.base_sha, args.head_sha)
    if changes is None:
        parser.error(reason)
    try:
        report = recommend(inventory(args.plan, args.e2e), changes)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
