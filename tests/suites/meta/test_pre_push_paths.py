"""Exercise the pre-push voice gate with real Git histories and isolated pytest targets."""

import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.scripts import pre_push_voice_gate as gate

VOICE = "src/therapy/integrations/pipecat/pipeline.py"
DISPATCH = "src/therapy/server/static/capture-v62/ordered-dispatch.js"
E2E = "tests/suites/e2e/test_voice_production_parity_e2e.py"
DOC = "docs/release notes.md"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.strip()


def _commit(repo: Path, path: str, contents: str) -> str:
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(contents, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "Update " + path)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "topic")
    base = _commit(tmp_path, VOICE, "original\n")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", base)
    return tmp_path


def _ref(oid: str, previous: str = gate.ZERO_SHA, branch: str = "topic") -> str:
    return f"refs/heads/{branch} {oid} refs/heads/{branch} {previous}\n"


@pytest.mark.parametrize("status", [0, 17])
def test_hook_forwards_all_refs_and_propagates_parity_status(repo: Path, status: int) -> None:
    base = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, VOICE, "candidate\n")
    refs = _ref(head, base) + _ref(head, branch="copy")
    hooks = Path(__file__).resolve().parents[3] / ".githooks"
    shutil.copytree(hooks, repo / ".githooks")
    script = """
gate_status=$1
make() { :; }
uv() {
    case "$*" in
        "run --locked python -m tests.scripts.pre_push_voice_gate --refs-file "*)
            cat "$7" >> forwarded
            return "$gate_status" ;;
    esac
}
. ./.githooks/pre-push
"""
    result = subprocess.run(
        ["sh", "-c", script, "pre-push", str(status)], cwd=repo, input=refs,
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == status, result.stderr
    assert (repo / "forwarded").read_text() == refs


def test_upstream_merge_then_docs_update_still_requires_parity(repo: Path) -> None:
    _git(repo, "switch", "-qc", "upstream")
    core = _commit(repo, DISPATCH, "stream\n")
    _git(repo, "update-ref", "refs/remotes/upstream/main", core)
    _git(repo, "switch", "-q", "topic")
    _commit(repo, DOC, "Care\n")
    _git(repo, "merge", "--no-ff", "-qm", "Merge Core", core)
    prior = _git(repo, "rev-parse", "HEAD")
    head = _commit(repo, DOC, "Care update\n")
    result = gate.evaluate_push(_ref(head, prior), cwd=repo)
    assert result.required
    assert not result.fail_closed
    assert result.matched_paths == (DISPATCH,)


def test_rename_away_and_delete_only_push(repo: Path) -> None:
    (repo / VOICE).rename(repo / "removed.md")
    head = _commit(repo, DOC, "retired\n")
    deletion = f"(delete) {gate.ZERO_SHA} refs/heads/retired {head}\n"
    skip = gate.evaluate_push(deletion, cwd=repo)
    assert not skip.required
    assert not skip.fail_closed
    result = gate.evaluate_push(deletion + _ref(head) + _ref(head, branch="copy"), cwd=repo)
    assert result.candidate_oids == (head,)
    assert result.matched_paths == (VOICE,)
    assert result.required
    assert not result.fail_closed


def test_reverting_the_remote_voice_change_is_not_docs_only(repo: Path) -> None:
    old = _commit(repo, VOICE, "changed\n")
    _commit(repo, VOICE, "original\n")
    head = _commit(repo, DOC, "rollback\n")
    result = gate.evaluate_push(_ref(head, old), cwd=repo)
    assert result.required
    assert not result.fail_closed
    assert result.matched_paths == (VOICE,)


@pytest.mark.parametrize("previous_path", [VOICE, DOC])
def test_rewriting_a_branch_checks_changes_removed_from_its_old_tip(repo: Path, previous_path: str) -> None:
    old = _commit(repo, previous_path, "superseded\n")
    _git(repo, "switch", "-qc", "replacement", "origin/main")
    head = _commit(repo, DOC, "replacement\n")
    result = gate.evaluate_push(_ref(head, old), cwd=repo)
    assert not result.fail_closed
    assert result.required == (previous_path == VOICE)
    assert result.matched_paths == ((VOICE,) if previous_path == VOICE else ())


def test_rewinding_to_before_a_voice_change_checks_the_removed_path(repo: Path) -> None:
    earlier = _git(repo, "rev-parse", "HEAD")
    old = _commit(repo, DISPATCH, "stream\n")
    _git(repo, "update-ref", "refs/remotes/origin/main", old)
    _git(repo, "switch", "--detach", earlier)
    result = gate.evaluate_push(_ref(earlier, old, branch="main"), cwd=repo)
    assert result.required
    assert not result.fail_closed
    assert result.matched_paths == (DISPATCH,)


def test_only_the_clean_outgoing_voice_commit_can_be_verified(repo: Path) -> None:
    voice = _commit(repo, DISPATCH, "stream\n")
    (repo / VOICE).write_text("dirty\n")
    assert gate.evaluate_push(_ref(voice), cwd=repo).fail_closed
    _git(repo, "add", VOICE)
    assert gate.evaluate_push(_ref(voice), cwd=repo).fail_closed
    _git(repo, "restore", "--staged", "--worktree", VOICE)
    _git(repo, "switch", "-qc", "other", "origin/main")
    docs = _commit(repo, DOC, "draft\n")
    assert gate.evaluate_push(_ref(voice), cwd=repo).fail_closed
    mixed = gate.evaluate_push(_ref(docs, branch="other") + _ref(voice), cwd=repo)
    assert mixed.candidate_oids == (docs, voice)
    assert mixed.required
    assert mixed.fail_closed


@pytest.mark.parametrize("path", [
    "tests/utils/voice_parity_plugin.py",
    "tests/suites/integration/test_voice_turn_pipeline.py",
    "src/therapy/voice/codec/new_module.py",
    "src/therapy/server/static/capture-v62/new component.js",
])
def test_voice_push_rejects_untracked_inputs_but_allows_local_artifacts(repo: Path, path: str) -> None:
    head = _commit(repo, VOICE, "candidate\n")
    (repo / "compose.override.yaml").touch()
    (repo / "src/therapy/voice").mkdir(parents=True)
    (repo / "src/therapy/voice/debug.log").touch()
    assert not gate.evaluate_push(_ref(head), cwd=repo).fail_closed

    local = repo / path
    local.parent.mkdir(parents=True, exist_ok=True)
    local.touch()
    result = gate.evaluate_push(_ref(head), cwd=repo)
    assert result.fail_closed
    assert path in result.reason
    assert not gate.evaluate_push(_ref(head), cwd=repo, require_matching_head=False).fail_closed


@pytest.mark.parametrize("path", [
    "src/therapy/server/static/companion.js",
    "tests/suites/e2e/outage_speech.py",
    "tests/data/audio/one_sentence_16k.wav",
    "tests/data/audio/dia-largo.wav",
    "tests/data/audio/hola-alder.wav",
    "tests/data/audio/como-estas.wav",
    "tests/utils/pipecat_frames_harness.py",
    "tests/utils/voice_pipeline_scenario.py",
    "tests/utils/voice_stream_client.py",
])
def test_parity_requires_committed_voice_inputs(repo: Path, path: str) -> None:
    head = _commit(repo, path, "reference input")
    changed = gate.evaluate_push(_ref(head), cwd=repo)
    assert changed.required, changed.reason
    assert not changed.fail_closed
    assert changed.matched_paths == (path,)

    _git(repo, "rm", "--cached", path)
    _git(repo, "commit", "-qm", "Omit the reference input")
    removed = _git(repo, "rev-parse", "HEAD")
    omitted = gate.evaluate_push(_ref(removed, head), cwd=repo)
    assert omitted.fail_closed
    assert path in omitted.reason


def test_main_advancing_separately_does_not_trigger_a_docs_branch(repo: Path) -> None:
    head = _commit(repo, DOC, "draft\n")
    _git(repo, "switch", "-qc", "advanced", "origin/main")
    main = _commit(repo, DISPATCH, "stream\n")
    _git(repo, "update-ref", "refs/remotes/origin/main", main)
    result = gate.evaluate_push(_ref(head), cwd=repo)
    assert not result.required
    assert not result.fail_closed


def test_staging_compares_the_running_tree_even_when_the_candidate_is_older(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _git(repo, "rev-parse", "HEAD")
    prior = _commit(repo, DISPATCH, "stream\n")
    _git(repo, "switch", "-qc", "other", base)
    sibling = _commit(repo, DOC, "release notes\n")
    same_voice = _commit(repo, DISPATCH, "stream\n")
    args = [
        "--cwd", str(repo), "--base-ref", prior, "--check-only",
        "--no-require-matching-head", "--compare-trees",
    ]
    for oid, expected in ((base, [DISPATCH]), (sibling, [DISPATCH]), (same_voice, [])):
        monkeypatch.setattr(sys, "stdin", io.StringIO(_ref(oid, prior)))
        assert gate.main(args) == (10 if expected else 0)
        assert json.loads(capsys.readouterr().out)["matched_paths"] == expected


def test_malformed_or_unresolvable_input_is_not_a_skip(repo: Path) -> None:
    head = _commit(repo, DOC, "draft\n")
    for bad in ("missing fields\n", _ref("invalid"), _ref("f" * 40), _ref(head, "f" * 40)):
        assert gate.evaluate_push(_ref(head) + bad, cwd=repo).fail_closed
    assert gate.evaluate_push(_ref(head), cwd=repo, base_ref="absent").fail_closed


def test_voice_paths_include_admission_storage_and_gate_inputs() -> None:
    target_modules = tuple(target.partition("::")[0] for target in gate.VOICE_PARITY_PYTEST_TARGETS)
    for path in (
        "src/therapy/accounts/catalog.py",
        "src/therapy/accounts/middleware.py",
        "src/therapy/accounts/scope.py",
        VOICE, DISPATCH, E2E, ".githooks/pre-push", "tests/scripts/pre_push_voice_gate.py",
        "src/therapy/integrations/pipecat/runtime.py", "src/therapy_care/reload/routing.py",
        "src/therapy_care/reload/boot_agent.py", "src/therapy_care/reload/ingress.py",
        "tests/care/reload/test_care_graceful_reload.py",
        "tests/utils/voice_parity_plugin.py",
        "tests/suites/e2e/outage_server.py",
        "tests/suites/e2e/test_an_outage_is_repaired_quietly_and_loses_nothing.py",
        *target_modules,
        "src/therapy/memory/store.py", "src/therapy/presentation.py", "src/therapy_care/intake.py",
        "src/therapy/server/static/ui/voice-storage.js", "src/therapy/server/static/ui/answer-ownership.js",
        "src/therapy/voice/peer_admission.py", "src/therapy/server/static/capture-v61/mic-capture-worker.js",
        "src/therapy/server/static/mic-capture-worklet.js",
    ):
        assert gate.is_voice_parity_path(path), path
        assert not gate.is_voice_parity_path(f"other/{path}"), path
    assert not gate.is_voice_parity_path("src/therapy/voiceover/example.py")


def test_check_only_reports_skip_required_and_refusal(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = _commit(repo, DOC, "draft\n")
    voice = _commit(repo, DISPATCH, "stream\n")
    for oid, expected in [(docs, 0), (voice, 10), ("invalid", 2)]:
        monkeypatch.setattr(sys, "stdin", io.StringIO(_ref(oid)))
        assert gate.main(["--cwd", str(repo), "--check-only"]) == expected
        assert json.loads(capsys.readouterr().out) == gate.evaluate_push(_ref(oid), cwd=repo).to_dict()


@pytest.mark.parametrize(
    ("addopts", "outcome", "expected"),
    [
        ("", "pass", 0), ("", "fail", 1), ("--collect-only", "fail", 1), ("", "skip", 1),
        ("", "care-pass", 0), ("", "care-skip", 1), ("", "care-omit", 1),
        ("", "untracked", 2), ("", "replace-ingress", 1), ("", "replace-lock", 1), ("", "replace-replay", 1),
        ("", "replace-first-turn", 1),
    ],
)
def test_push_requires_every_voice_parity_case_to_pass(
    repo: Path, monkeypatch: pytest.MonkeyPatch, addopts: str, outcome: str, expected: int
) -> None:
    root = Path(__file__).resolve().parents[3]
    for path in ("pyproject.toml", "tests/utils/voice_parity_plugin.py"):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, repo / path)
    monkeypatch.setenv("PYTEST_ADDOPTS", addopts)
    for target in gate.VOICE_PARITY_PYTEST_TARGETS:
        path, _, name = target.partition("::")
        module = repo / path
        module.parent.mkdir(parents=True, exist_ok=True)
        if path == E2E:
            cases = ["0", "1", "1-hands-free", "1-drop-manual", "1-drop-hands-free", "1-lost-ack"]
            if outcome == "replace-first-turn":
                cases[-1] = "other"
            module.write_text(
                "from pathlib import Path\nimport pytest\n"
                "@pytest.mark.e2e\n"
                "@pytest.mark.parametrize('engine', ['chromium', 'webkit'])\n"
                f"@pytest.mark.parametrize('stream', {cases!r})\n"
                "def test_authenticated_real_transport_voice_parity(stream, engine):\n"
                "    if (stream, engine) == ('0', 'webkit'):\n"
                "        Path('e2e.ran').touch()\n"
                f"        if {outcome!r} == 'skip': pytest.skip('missing browser')\n"
                f"        assert {outcome!r} != 'fail'\n"
            )
        elif module.name == "test_voice_production_parity.py":
            cases = ["serial", "begin", "end_before_chunk", "end_after_chunk", "onset"]
            if outcome == "replace-ingress":
                cases[2] = "unrelated"
            module.write_text(f"""import pytest
pytestmark = pytest.mark.integration

def test_held_turn_buffer_rejects_mismatched_turn_id_and_preserves_legacy_chunks(): pass
def test_post_detach_suspension_never_deadlocks_next_turn_under_auth_admission(): pass

@pytest.mark.parametrize('stream', ['0', '1'])
@pytest.mark.parametrize('case', {cases!r})
def test_concurrent_audio_turn_ingress_preserves_exact_pcm_and_ack_order(case, stream): pass

@pytest.mark.parametrize('stream', ['0', '1'])
def test_client_ready_negotiation_orders_ahead_of_concurrent_audio_turn(stream): pass

@pytest.mark.parametrize('stream', ['0', '1'])
def test_authenticated_buffered_voice_intake_and_stream_v2_flag_parity(stream): pass
""")
        elif module.name == "test_accounts_voice_channel_lock.py":
            source = """import pytest
pytestmark = pytest.mark.integration

def test_a_locked_peer_admits_no_typed_or_held_turn_and_replays_nothing(): pass
def test_an_unlocked_peer_takes_the_same_messages(): pass
def test_a_held_turn_begun_before_the_lock_is_refused_at_its_end(): pass
def test_a_held_turn_still_admitted_at_its_end_is_taken(): pass
"""
            module.write_text(source.replace("test_a_locked_peer", "test_other") if outcome == "replace-lock" else source)
        else:
            replay = "other" if outcome == "replace-replay" else "duplicate-a"
            module.write_text(
                "from pathlib import Path\nimport pytest\n"
                "@pytest.mark.integration\n"
                f"@pytest.mark.parametrize('case', ['new-a', {replay!r}])\n"
                f"def {name}(case):\n"
                "    Path('integration.ran').touch()\n"
            )
    if outcome.startswith("care-"):
        proxy = repo / "tests/care/reload/test_care_graceful_reload.py"
        proxy.parent.mkdir(parents=True)
        proxy.write_text(f"""from pathlib import Path
import pytest

def test_routing_table_uses_exact_sid_cookie_owner_default_and_body_session_keys():
    Path("routing.ran").touch()

def test_h11_ingress_keepalive_cutover_peer_header_and_ws_splice():
    if {outcome!r} == "care-skip":
        pytest.skip("missing proxy")
    Path("splice.ran").touch()
""")
        if outcome == "care-omit":
            (repo / "conftest.py").write_text(
                "def pytest_collection_modifyitems(items):\n"
                "    items[:] = [item for item in items if not item.name.startswith('test_h11_ingress')]\n"
            )
        head = _commit(repo, "src/therapy_care/reload/ingress.py", "candidate\n")
    else:
        head = _commit(repo, VOICE, "candidate\n")
    if outcome == "untracked":
        _git(repo, "rm", "--cached", E2E)
        _git(repo, "commit", "-qm", "Omit the browser suite from the candidate")
        head = _git(repo, "rev-parse", "HEAD")
    refs = repo / "outgoing"
    refs.write_text(_ref(head))
    assert gate.main(["--cwd", str(repo), "--refs-file", str(refs)]) == expected
    if outcome.startswith("care-"):
        assert (repo / "routing.ran").is_file()
        assert (repo / "splice.ran").is_file() == (outcome == "care-pass")
    if outcome == "untracked":
        assert not (repo / "integration.ran").exists()
        assert not (repo / "e2e.ran").exists()
    else:
        assert (repo / "integration.ran").is_file()
        assert (repo / "e2e.ran").is_file()
