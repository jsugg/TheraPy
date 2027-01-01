"""Mandatory pre-push production-parity gate for voice capture and turn delivery.

Owner directive (2026-12-31 03:01 UTC): production-equivalent testing before CI
and staging is mandatory for voice capture, turn delivery, and ingress ordering
changes. This module lives under ``tests/scripts/`` so both host hooks and
in-container meta tests exercise the exact same ref-parsing and candidate-wide
diff logic.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from tests.scripts.ci_shard_tests import REPO_ROOT, detect_changed_files

ZERO_SHA = "0" * 40
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

DEFAULT_BASE_REFS: tuple[str, ...] = (
    "refs/remotes/origin/main",
    "refs/heads/main",
)

VOICE_PARITY_EXACT_PATHS: frozenset[str] = frozenset({
    ".githooks/pre-push",
    "src/therapy/accounts/catalog.py",
    "src/therapy/accounts/middleware.py",
    "src/therapy/accounts/scope.py",
    "src/therapy/integrations/pipecat/pipeline.py",
    "src/therapy/integrations/pipecat/runtime.py",
    "src/therapy/memory/store.py",
    "src/therapy/presentation.py",
    "src/therapy/server/app.py",
    "src/therapy/server/static/app.js",
    "src/therapy/server/static/companion.js",
    "src/therapy/server/static/ui/answer-ownership.js",
    "src/therapy/server/static/ui/transport.js",
    "src/therapy/server/static/ui/turn.js",
    "src/therapy/server/static/ui/voice-dock.js",
    "src/therapy/server/static/ui/voice-storage.js",
    "src/therapy_care/intake.py",
    "src/therapy_care/reload/boot_agent.py",
    "src/therapy_care/reload/ingress.py",
    "src/therapy_care/reload/routing.py",
    "tests/care/reload/test_care_graceful_reload.py",
    "tests/data/audio/como-estas.wav",
    "tests/data/audio/dia-largo.wav",
    "tests/data/audio/hola-alder.wav",
    "tests/data/audio/one_sentence_16k.wav",
    "tests/scripts/pre_push_voice_gate.py",
    "tests/utils/pipecat_frames_harness.py",
    "tests/utils/voice_parity_plugin.py",
    "tests/utils/voice_pipeline_scenario.py",
    "tests/utils/voice_stream_client.py",
    "tests/suites/e2e/outage_server.py",
    "tests/suites/e2e/outage_speech.py",
    "tests/suites/e2e/test_an_outage_is_repaired_quietly_and_loses_nothing.py",
    "tests/suites/e2e/test_voice_production_parity_e2e.py",
    "tests/suites/integration/test_accounts_voice_channel_lock.py",
    "tests/suites/integration/test_voice_production_parity.py",
    "tests/suites/integration/test_voice_turn_pipeline.py",
})

VOICE_PARITY_PREFIXES: tuple[str, ...] = (
    "src/therapy/voice/",
    "src/therapy/server/static/capture-v62/",
    "src/therapy/server/static/capture-v61/",
    "src/therapy/server/static/mic-capture-",
)

VOICE_PARITY_PYTEST_TARGETS: tuple[str, ...] = (
    "tests/suites/integration/test_voice_production_parity.py",
    "tests/suites/integration/test_accounts_voice_channel_lock.py",
    "tests/suites/integration/test_voice_turn_pipeline.py::test_a_suspended_turn_end_cannot_consume_the_next_turn",
    "tests/suites/e2e/test_voice_production_parity_e2e.py",
)


@dataclass(frozen=True)
class PushRef:
    local_ref: str
    local_oid: str
    remote_ref: str
    remote_oid: str


@dataclass(frozen=True)
class GateDecision:
    required: bool
    fail_closed: bool
    matched_paths: tuple[str, ...]
    candidate_oids: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["matched_paths"] = list(self.matched_paths)
        data["candidate_oids"] = list(self.candidate_oids)
        return data


def is_voice_parity_path(path: str) -> bool:
    """Return True when a repo-relative path touches voice capture/delivery/gate logic."""
    return path in VOICE_PARITY_EXACT_PATHS or path.startswith(VOICE_PARITY_PREFIXES)


def parse_pre_push_refs(stdin_text: str) -> list[PushRef]:
    """Parse git pre-push stdin lines (`<local_ref> <local_oid> <remote_ref> <remote_oid>`)."""
    refs: list[PushRef] = []
    for lineno, raw in enumerate(stdin_text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 4:
            raise ValueError(f"malformed pre-push ref line {lineno}: expected 4 fields")
        local_ref, local_oid, remote_ref, remote_oid = parts
        if _HEX_SHA_RE.fullmatch(local_oid) is None or _HEX_SHA_RE.fullmatch(remote_oid) is None:
            raise ValueError(f"malformed commit OID on pre-push ref line {lineno}")
        refs.append(
            PushRef(
                local_ref=local_ref,
                local_oid=local_oid,
                remote_ref=remote_ref,
                remote_oid=remote_oid,
            )
        )
    return refs


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def resolve_base_sha(
    *,
    cwd: Path = REPO_ROOT,
    base_ref: str | None = None,
) -> tuple[str | None, str]:
    """Resolve the base commit SHA for candidate-wide comparison (never falls back silently)."""
    candidates = (base_ref,) if base_ref is not None else DEFAULT_BASE_REFS
    for ref in candidates:
        if not ref:
            continue
        res = _git(cwd, "rev-parse", "--verify", f"{ref}^{{commit}}")
        if res.returncode == 0:
            sha = res.stdout.strip()
            if _HEX_SHA_RE.fullmatch(sha) is not None:
                return sha, ref
    label = base_ref if base_ref is not None else " or ".join(DEFAULT_BASE_REFS)
    return None, f"missing or unreachable base ref: {label}"


def evaluate_push(
    stdin_text: str,
    *,
    cwd: Path = REPO_ROOT,
    base_ref: str | None = None,
    require_matching_head: bool = True,
    compare_trees: bool = False,
) -> GateDecision:
    """Decide whether a push must run production-equivalent voice parity tests."""
    try:
        refs = parse_pre_push_refs(stdin_text)
    except ValueError as exc:
        return GateDecision(
            required=False,
            fail_closed=True,
            matched_paths=(),
            candidate_oids=(),
            reason=str(exc),
        )

    outgoing = [ref for ref in refs if ref.local_oid != ZERO_SHA]
    if not outgoing:
        return GateDecision(
            required=False,
            fail_closed=False,
            matched_paths=(),
            candidate_oids=(),
            reason="delete-only push",
        )

    candidate_oids = tuple(dict.fromkeys(ref.local_oid for ref in outgoing))
    base_sha, base_status = resolve_base_sha(cwd=cwd, base_ref=base_ref)
    if base_sha is None:
        return GateDecision(
            required=False,
            fail_closed=True,
            matched_paths=(),
            candidate_oids=candidate_oids,
            reason=base_status,
        )

    changed: set[str] = set()
    for ref in outgoing:
        # A release replaces the running tree, including changes absent on an older branch.
        mode = "two-dot" if compare_trees else "three-dot"
        candidate_paths, status = detect_changed_files(base_sha, ref.local_oid, diff_mode=mode, cwd=cwd)
        if candidate_paths is None:
            return GateDecision(
                required=False,
                fail_closed=True,
                matched_paths=(),
                candidate_oids=candidate_oids,
                reason=f"cannot diff {base_sha[:12]} and {ref.local_oid[:12]} ({mode}): {status}",
            )
        changed.update(candidate_paths)

        # A rewrite can drop a voice change even when the new branch differs from main only in docs.
        if not compare_trees and ref.remote_oid != ZERO_SHA:
            inc_paths, inc_status = detect_changed_files(
                ref.remote_oid, ref.local_oid, diff_mode="two-dot", cwd=cwd
            )
            if inc_paths is None:
                return GateDecision(
                    required=False,
                    fail_closed=True,
                    matched_paths=(),
                    candidate_oids=candidate_oids,
                    reason=f"cannot diff {ref.remote_oid[:12]}..{ref.local_oid[:12]}: {inc_status}",
                )
            changed.update(inc_paths)

    matched = tuple(sorted(path for path in changed if is_voice_parity_path(path)))
    if not matched:
        return GateDecision(
            required=False,
            fail_closed=False,
            matched_paths=(),
            candidate_oids=candidate_oids,
            reason="no voice parity paths changed",
        )

    if require_matching_head:
        if len(candidate_oids) != 1:
            return GateDecision(
                required=True,
                fail_closed=True,
                matched_paths=matched,
                candidate_oids=candidate_oids,
                reason=(
                    "multiple outgoing commits include voice changes; push the voice "
                    "branch alone from a clean matching checkout"
                ),
            )
        head_res = _git(cwd, "rev-parse", "--verify", "HEAD^{commit}")
        if head_res.returncode != 0:
            return GateDecision(
                required=True,
                fail_closed=True,
                matched_paths=matched,
                candidate_oids=candidate_oids,
                reason="cannot resolve checked-out HEAD commit",
            )
        head_sha = head_res.stdout.strip()
        if head_sha != candidate_oids[0]:
            return GateDecision(
                required=True,
                fail_closed=True,
                matched_paths=matched,
                candidate_oids=candidate_oids,
                reason=(
                    f"outgoing commit {candidate_oids[0][:12]} does not match "
                    f"checked-out HEAD {head_sha[:12]}; check out the pushed commit first"
                ),
            )
        dirty_res = _git(cwd, "status", "--porcelain", "--untracked-files=no")
        if dirty_res.returncode != 0 or dirty_res.stdout.strip():
            return GateDecision(
                required=True,
                fail_closed=True,
                matched_paths=matched,
                candidate_oids=candidate_oids,
                reason=(
                    "working tree has uncommitted tracked changes; commit or stash so "
                    "voice parity verifies the exact pushed commit"
                ),
            )

        # Python and the browser can load local files missing from the outgoing commit.
        untracked = _git(
            cwd, "ls-files", "--others", "-z", "--",
            *sorted(VOICE_PARITY_EXACT_PATHS),
            *(target.partition("::")[0] for target in VOICE_PARITY_PYTEST_TARGETS),
            *(f"{prefix}*{ext}" for prefix in VOICE_PARITY_PREFIXES for ext in (".py", ".js")),
        )
        if untracked.returncode or untracked.stdout:
            return GateDecision(
                required=True,
                fail_closed=True,
                matched_paths=matched,
                candidate_oids=candidate_oids,
                reason=(
                    "cannot check for untracked voice parity inputs" if untracked.returncode
                    else "untracked voice parity input missing from the outgoing commit: "
                    + untracked.stdout.split("\0", 1)[0]
                ),
            )

    return GateDecision(
        required=True,
        fail_closed=False,
        matched_paths=matched,
        candidate_oids=candidate_oids,
        reason="voice parity paths changed",
    )


def _run_parity_suite(cwd: Path, python_exe: str) -> int:
    from tests.utils.voice_parity_plugin import care_targets

    care = care_targets(cwd)
    cmd = [
        python_exe,
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-p",
        "tests.utils.voice_parity_plugin",
        "-m",
        "" if care else "integration or e2e",
        *VOICE_PARITY_PYTEST_TARGETS,
        *care,
    ]
    env = {**os.environ, "PYTEST_ADDOPTS": ""}
    return subprocess.run(cmd, cwd=cwd, env=env, check=False).returncode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mandatory pre-push production-parity gate for voice capture/delivery."
    )
    parser.add_argument("--refs-file", type=Path, default=None, help="File with pre-push stdin lines.")
    parser.add_argument("--base-ref", default=None, help="Explicit base git ref (default: origin/main or main).")
    parser.add_argument("--cwd", type=Path, default=REPO_ROOT, help="Git repository root.")
    parser.add_argument("--check-only", action="store_true", help="Print JSON decision without executing tests.")
    parser.add_argument(
        "--no-require-matching-head",
        action="store_true",
        help="Skip verifying checked-out HEAD matches the outgoing commit.",
    )
    parser.add_argument(
        "--compare-trees", action="store_true", help="Compare a staging candidate directly to the running release."
    )
    args = parser.parse_args(argv)
    if args.compare_trees and not (args.check_only and args.base_ref):
        parser.error("--compare-trees requires --check-only and --base-ref")

    stdin_text = (
        args.refs_file.read_text(encoding="utf-8")
        if args.refs_file is not None
        else sys.stdin.read()
    )
    decision = evaluate_push(
        stdin_text,
        cwd=args.cwd,
        base_ref=args.base_ref,
        require_matching_head=not args.no_require_matching_head,
        compare_trees=args.compare_trees,
    )

    if args.check_only:
        print(json.dumps(decision.to_dict(), sort_keys=True))
        if decision.fail_closed:
            return 2
        return 10 if decision.required else 0

    if decision.fail_closed:
        print(f"pre-push voice parity gate refused push: {decision.reason}", file=sys.stderr)
        return 2
    if not decision.required:
        return 0
    print(
        f"pre-push voice parity gate: running production-equivalent voice parity checks "
        f"({len(decision.matched_paths)} matched path(s): {', '.join(decision.matched_paths[:5])})",
        file=sys.stderr,
    )
    return _run_parity_suite(args.cwd, sys.executable)


if __name__ == "__main__":
    raise SystemExit(main())
