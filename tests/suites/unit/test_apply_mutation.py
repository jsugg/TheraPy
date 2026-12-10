"""G-14 tool checks run against byte copies of the pinned candidate."""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
import sys
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from playwright.sync_api import Page

from tests.scripts import apply_mutation as tool
from tests.suites.e2e import (
    test_backgrounding_while_holding_preserves_an_unsent_partial as lifecycle,
)
from tests.suites.e2e import (
    test_the_gap_between_the_answer_and_a_connected_peer_is_accounted_for as ac17,
)
from tests.utils.evidence_clock import ClockOffset
from tests.utils.historical_source import historical_source

REPO = Path(__file__).resolve().parents[3]
TOOL = REPO / "tests/scripts/apply_mutation.py"
BASE = "7e93b19a"
WAVE1B_BASE = "a0b82cb536e90f1d82a1190b4fec775cc45b8e4a"
STATIC = "src/therapy/server/static"
PIPECAT = "src/therapy/integrations/pipecat"
WAVE1B_TARGETS = {
    "AC-2-lifecycle-commit": (
        f"{STATIC}/capture-v62/app.js",
        "disconnectConversationForHiddenPage",
    ),
    "AC-2-lifecycle": (f"{STATIC}/capture-v62/capture-runtime.js", "#effect"),
    "AC-7": (f"{PIPECAT}/pipeline.py", "_wrap_data_channel_send"),
    "AC-13": (f"{PIPECAT}/runtime.py", "_default_pipeline_runner"),
    "AC-17": (f"{STATIC}/capture-v62/app.js", "connect"),
}
ANCHORED = tuple(m for m in tool.CATALOG if m.anchor is not None)


def run(repo: Path, state: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(TOOL),
            "--repo",
            str(repo),
            "--state-dir",
            str(state),
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def pinned_bytes(file: str, base: str) -> bytes:
    return historical_source(f"{base}:{file}")


def copy_target(repo: Path, mutation: tool.Mutation) -> tuple[Path, bytes]:
    original = pinned_bytes(mutation.file, BASE)
    target = repo / mutation.file
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(original)
    return target, original


def copy_wave1b_target(repo: Path, mutation: tool.Mutation) -> tuple[Path, bytes]:
    original = pinned_bytes(mutation.file, WAVE1B_BASE)
    target = repo / mutation.file
    target.parent.mkdir(parents=True)
    target.write_bytes(original)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", mutation.file], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=TheraPy Tests", "-c", "user.email=tests@example.test", "commit", "-qm", "fixture"], cwd=repo, check=True)
    return target, original


def test_mutation_tool_is_versioned() -> None:
    assert TOOL.is_file(), "G-14 mutation tool must live in tests/scripts"


def test_defaults_use_this_checkout_and_ignored_state() -> None:
    assert tool.DEFAULT_REPO == REPO
    assert tool.DEFAULT_STATE == REPO / ".e2e-tmp/g14-state"


def test_catalog_has_unique_keys_and_explicit_missing_sites(tmp_path: Path) -> None:
    assert len(tool.BY_KEY) == len(tool.CATALOG)
    for mutation in tool.CATALOG:
        shown = run(tmp_path, tmp_path / "state", "show", mutation.key)
        assert shown.returncode == 0, shown.stderr
        assert json.loads(shown.stdout) == json.loads(json.dumps(asdict(mutation)))
        assert mutation.status in tool.APPLICABLE | {"no-carrier", "blocked", "pending"}
        assert mutation.ac in {f"AC-{i}" for i in range(1, 18)}
        if mutation.anchor is None:
            assert mutation.replacement is None
            assert mutation.status not in tool.APPLICABLE
            assert mutation.note
        else:
            assert mutation.anchor != mutation.replacement
            carrier_path, _, node = mutation.carrier.partition("::")
            carrier = REPO / carrier_path
            assert carrier.is_file()
            if node:
                assert f"def {node.partition('[')[0]}(" in carrier.read_text()


@pytest.mark.parametrize("mutation", ANCHORED, ids=lambda m: m.key)
def test_pinned_anchor_diff_apply_verify_restore(
    tmp_path: Path,
    mutation: tool.Mutation,
) -> None:
    repo, state = tmp_path / "repo", tmp_path / "state"
    copy = copy_wave1b_target if mutation.key in WAVE1B_TARGETS else copy_target
    target, original = copy(repo, mutation)
    assert mutation.anchor is not None
    assert mutation.replacement is not None
    assert original.count(mutation.anchor.encode()) == 1
    diff = run(repo, state, "diff", mutation.key)
    assert diff.returncode == 0, diff.stderr
    assert diff.stdout.startswith(f"--- a/{mutation.file}\n")
    assert target.read_bytes() == original
    assert not state.exists()
    args = ["apply", mutation.key]
    if mutation.status not in tool.APPLICABLE:
        args.append("--force-status")
    applied = run(repo, state, *args)
    assert applied.returncode == 0, applied.stderr
    changed = target.read_bytes()
    assert changed != original
    assert changed == original.replace(
        mutation.anchor.encode(), mutation.replacement.encode(), 1
    )
    if target.suffix == ".py":
        ast.parse(changed)
    else:
        parsed = subprocess.run(
            ["node", "--input-type=module", "--check"],
            input=changed,
            capture_output=True,
        )
        assert parsed.returncode == 0, parsed.stderr
    assert run(repo, state, "verify", mutation.key).returncode == 0
    assert run(repo, state, "status").returncode == 1
    assert run(repo, state, "apply", mutation.key).returncode == 2
    restored = run(repo, state, "restore", mutation.key)
    assert restored.returncode == 0, restored.stderr
    assert target.read_bytes() == original
    assert list(state.iterdir()) == []
    assert run(repo, state, "status").returncode == 0


@pytest.mark.parametrize("key", WAVE1B_TARGETS)
def test_wave1b_mutation_uses_the_active_path(key: str) -> None:
    path, symbol = WAVE1B_TARGETS[key]
    mutation = tool.BY_KEY[key]
    assert mutation.file == path
    assert mutation.anchor is not None
    source = pinned_bytes(path, WAVE1B_BASE).decode()
    anchor_at = source.index(mutation.anchor)
    if path.endswith(".py"):
        functions = [
            node
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and node.name == symbol
        ]
        [function] = functions
        assert function.end_lineno is not None
        assert (
            function.lineno
            <= source.count("\n", 0, anchor_at) + 1
            <= function.end_lineno
        )
    else:
        index = pinned_bytes(f"{STATIC}/index.html", WAVE1B_BASE)
        bootstrap = pinned_bytes(f"{STATIC}/capture-v62/bootstrap.js", WAVE1B_BASE)
        assert b'src="/capture-v62/bootstrap.js"' in index
        assert (
            b'await loadClassic("./app.js")' in bootstrap
            if path.endswith("/app.js")
            else b'import {CaptureRuntime} from "./capture-runtime.js"' in bootstrap
        )
        definition = f"  {symbol}(" if symbol == "#effect" else f"function {symbol}("
        end_indent = "  " if symbol == "#effect" else ""
        start = source.index(definition)
        assert start <= anchor_at < source.index(f"\n{end_indent}}}", start)


def test_ac17_restores_separate_audio_first_transport_setup(tmp_path: Path) -> None:
    repo, state = tmp_path / "repo", tmp_path / "state"
    target, original = copy_wave1b_target(repo, tool.BY_KEY["AC-17"])
    applied = run(repo, state, "apply", "AC-17")
    assert applied.returncode == 0, applied.stderr
    try:
        verified = run(repo, state, "verify", "AC-17")
        assert verified.returncode == 0, verified.stderr
        connect = target.read_text().split("async function connect(", 1)[1]
        setup = connect[connect.index("    connection = new RTCPeerConnection("):]
        setup = setup[:setup.index("    sender = audioTransceiver.sender;")]
        assert 'bundlePolicy: "max-compat"' in setup, (
            "audio and SCTP must start on distinct DTLS transports before BUNDLE"
        )
        assert setup.index('connection.addTransceiver("audio"') < setup.index(
            'connection.createDataChannel("chat"'
        )
        assert setup.count("connection.addTransceiver(") == 1
        assert setup.count("connection.createDataChannel(") == 1
    finally:
        restored = run(repo, state, "restore", "AC-17")
        assert restored.returncode == 0, restored.stderr
        assert target.read_bytes() == original


def applied_wave1b_function(
    tmp_path: Path, key: str
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    mutation = tool.BY_KEY[key]
    target, _ = copy_wave1b_target(tmp_path, mutation)
    applied = run(tmp_path, tmp_path / "state", "apply", key)
    assert applied.returncode == 0, applied.stderr
    _, symbol = WAVE1B_TARGETS[key]
    [function] = [
        node
        for node in ast.parse(target.read_bytes()).body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name == symbol
    ]
    return function


def test_ac7_duplicates_client_delivery_after_display_arbitration(
    tmp_path: Path,
) -> None:
    sent: list[dict[str, object]] = []

    async def send_message(frame: SimpleNamespace) -> None:
        sent.append(cast(dict[str, object], frame.message))

    def message_type(message: dict[str, object]) -> object:
        return message["type"]

    def no_op(*_args: object, **_kwargs: object) -> None:
        pass

    client = SimpleNamespace(_can_send=lambda: True, send_message=send_message)
    namespace: dict[str, object] = {
        "_data_channel_type_class": message_type,
        "_count_data_channel": no_op,
        "_live_pc_id": no_op,
        "emit_event": no_op,
    }
    function = applied_wave1b_function(tmp_path, "AC-7")
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "<transport>", "exec"),
        namespace,
    )
    wrap = cast(Callable[[SimpleNamespace], None], namespace[function.name])
    wrap(SimpleNamespace(_client=client))

    reply = {"type": "transcript", "role": "assistant", "id": 1}
    audio = {**reply, "type": "transcript_audio", "has_audio": True}
    user = {**reply, "role": "user"}
    client_send = cast(
        Callable[[SimpleNamespace], Coroutine[object, object, None]],
        client.send_message,
    )
    for message in (user, reply, audio):
        asyncio.run(client_send(SimpleNamespace(message=message)))
    assert sent == [user, reply, reply, audio]


def test_ac13_stalls_only_the_measured_launch(tmp_path: Path) -> None:
    calls: list[str] = []

    @asynccontextmanager
    async def watch_loop_around_seam(*, blame: str) -> AsyncGenerator[None]:
        calls.append(blame)
        yield
        calls.append("disarmed")

    def time_module(_name: str) -> SimpleNamespace:
        def sleep(_seconds: float) -> None:
            calls.append("blocked")

        return SimpleNamespace(sleep=sleep)

    function = applied_wave1b_function(tmp_path, "AC-13")
    [seam] = [node for node in function.body if isinstance(node, ast.AsyncWith)]
    function.body[:] = [seam]
    namespace: dict[str, object] = {
        "asyncio": asyncio,
        "watch_loop_around_seam": watch_loop_around_seam,
        "_load_run_bot": lambda: None,
        "__import__": time_module,
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "<runner>", "exec"),
        namespace,
    )
    runner = cast(
        Callable[[object, SimpleNamespace], Coroutine[object, object, None]],
        namespace[function.name],
    )

    asyncio.run(runner(None, SimpleNamespace(persona=None)))
    assert calls == ["runtime._default_pipeline_runner", "disarmed"]
    calls.clear()
    asyncio.run(runner(None, SimpleNamespace(persona="luna")))
    assert calls == ["runtime._default_pipeline_runner", "blocked", "disarmed"]


WAVE1B_RED_CASES: tuple[tuple[str, str, str, str, dict[str, bool]], ...] = (
    (
        "AC-2-lifecycle-commit",
        "AC-2",
        "backgrounded-partial-never-auto-committed",
        "the unfinished recording was transcribed, so it was committed to the pipeline",
        {
            "foreground_window_closed": True,
            "wire_messages_witnessed": True,
            "no_user_transcript": False,
        },
    ),
    (
        "AC-2-lifecycle",
        "AC-10",
        "backgrounding-left-no-orphaned-upload",
        "backgrounding left an orphaned voice upload",
        {"held_upload_reservation_observed": True, "no_orphaned_upload": False},
    ),
    (
        "AC-7",
        "AC-7",
        "client_receives_one_audio_reply_per_close_turn_boundary",
        "the client must receive one audio-bearing transcript per reply boundary",
        {},
    ),
    (
        "AC-13",
        "AC-13",
        "launching-the-pipeline-does-not-stall-the-loop-it-was-negotiated-on",
        "launching the pipeline blocked the event loop that had just negotiated that very connection",
        {
            "pipeline_launched_in_window": True,
            "launching_process_watcher_live_in_window": True,
            "no_stall_blamed_on_the_launch_path": False,
        },
    ),
    (
        "AC-17",
        "AC-17",
        "no-dtls-teardown-between-the-answer-and-a-connected-peer",
        "a DTLS transport was torn down 5ms after answer invocation, "
        "before the matched peer connected — AC-17 forbids a mid-connect teardown",
        {
            "answer_invocation_captured": True,
            "answer_applied_captured": True,
            "peer_reached_connected": True,
            "dtls_listener_fired": True,
            "no_dtls_teardown_mid_connect": False,
        },
    ),
)


@pytest.mark.parametrize(
    ("key", "ac", "claim", "fragment", "conjuncts"),
    WAVE1B_RED_CASES,
    ids=[case[0] for case in WAVE1B_RED_CASES],
)
@pytest.mark.parametrize("verdict", ["own-reason", "green", "unrelated-failure"])
def test_wave1b_red_check_requires_the_carrier_failure(
    tmp_path: Path,
    key: str,
    ac: str,
    claim: str,
    fragment: str,
    conjuncts: dict[str, bool],
    verdict: str,
) -> None:
    mutation = tool.BY_KEY[key]
    passed = verdict != "own-reason"
    file = mutation.carrier.split("::")[0]
    node = f"{file}::{mutation.failed_nodes[0].split('::')[-1]}"
    markers = (
        [{name: value or passed} for name, value in conjuncts.items()]
        if key == "AC-13"
        else [{name: value or passed for name, value in conjuncts.items()}]
    )
    measured: dict[str, object] = {
        "boundary_count": 2,
        "assistant_transcript_count": 2 if passed else 4,
        "assistant_reply_has_audio": [True] * (2 if passed else 4),
        "held_reservation_ids": ["held-id"],
        "dispatch_pending_at_drain": [] if passed else ["held-id"],
        "teardown_peer": None if passed else 1,
    }
    lines = [
        f"{node} GATE_ASSERTION "
        + json.dumps(
            {
                "ac": ac,
                "claim": claim,
                "evaluated": True,
                "passed": all(marker.values()) if marker else passed,
                "conjuncts": marker,
                "measured": measured,
                "witness": {"browser_peer": 1},
            }
        )
        for marker in markers
    ]
    if verdict == "green":
        lines.append(f"PASSED {node}")
    else:
        lines.append(f"FAILED {node} - AssertionError: {fragment}")
    lines.extend(
        f"PASSED {file}::{control.split('::')[-1]}" for control in mutation.passed_nodes
    )
    log = tmp_path / "carrier.log"
    log.write_text("\n".join(lines))
    checked = run(tmp_path, tmp_path / "state", "red-check", key, str(log))
    assert checked.returncode == (0 if verdict == "own-reason" else 5), checked.stdout


def replay_carrier(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    key: str,
    invoke: Callable[[], None],
) -> tuple[subprocess.CompletedProcess[str], str | None]:
    mutation = tool.BY_KEY[key]
    file = mutation.carrier.split("::")[0]
    node = f"{file}::{mutation.failed_nodes[0].split('::')[-1]}"
    failure = None
    try:
        invoke()
    except AssertionError as error:
        failure = str(error).splitlines()[0]
    output = capsys.readouterr().out
    summary = (
        f"PASSED {node}"
        if failure is None
        else f"FAILED {node} - AssertionError: {failure}"
    )
    controls = [
        f"PASSED {file}::{control.split('::')[-1]}" for control in mutation.passed_nodes
    ]
    log = tmp_path / "replay.log"
    log.write_text("\n".join([f"{node} {output}", summary, *controls]))
    return run(tmp_path, tmp_path / "state", "red-check", key, str(log)), failure


_AC17_TRANSPORT_REPLAY = """
const vm = require('node:vm');
const scenario = process.argv[2];
let now = 0;
class Transport extends EventTarget {
  state = 'new';
  iceTransport = null;

  change(state) {
    this.state = state;
    this.dispatchEvent(new Event('statechange'));
  }
}
class Peer extends EventTarget {
  createDataChannel() {
    this.sctp = {transport: new Transport()};
    return new EventTarget();
  }

  async setRemoteDescription({sdp}) {
    if (sdp === 'unrelated-answer' || scenario.startsWith('replacement')) {
      const initial = this.sctp.transport;
      this.sctp.transport = new Transport();
      now += 1;
      initial.change('closed');
    }
  }
}
const polls = new Set();
const window = {RTCPeerConnection: Peer};
vm.runInNewContext(process.argv[1], {
  window, performance: {now: () => now}, setTimeout() {},
  setInterval(callback) { polls.add(callback); return callback; },
  clearInterval(callback) { polls.delete(callback); },
});
(async () => {
  const matched = new window.RTCPeerConnection();
  matched.createDataChannel('chat');
  const other = new window.RTCPeerConnection();
  other.createDataChannel('chat');
  if (scenario !== 'replacement-before-poll') {
    for (const poll of polls) poll();
  }
  now = 10;
  await matched.setRemoteDescription({sdp: 'matched-answer'});
  if (scenario === 'other-peer') {
    now = 14;
    await other.setRemoteDescription({sdp: 'unrelated-answer'});
  }
  now = 18;
  matched.sctp.transport.change('connected');
  now = 20;
  matched.connectionState = 'connected';
  matched.dispatchEvent(new Event('connectionstatechange'));
  console.log(JSON.stringify({events: window.__ice, answers: window.__answerSDPs}));
})().catch(error => { console.error(error); process.exitCode = 1; });
"""


@pytest.mark.parametrize(
    ("scenario", "closed_peer", "verdict"),
    [
        ("replacement", 1, 0),
        ("replacement-before-poll", 1, 0),
        ("other-peer", 2, 5),
        ("max-bundle", None, 5),
    ],
)
def test_ac17_replay_credits_only_the_peer_that_applied_the_server_answer(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    closed_peer: int | None,
    verdict: int,
) -> None:
    probe = subprocess.run(
        ["node", "-e", _AC17_TRANSPORT_REPLAY, ac17._INSTRUMENT, scenario],  # pyright: ignore[reportPrivateUsage]
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    trace = cast(dict[str, object], json.loads(probe.stdout))
    events = cast(list[dict[str, object]], trace["events"])
    answers = cast(dict[str, str], trace["answers"])
    response = Mock()
    response.json.return_value = {"sdp": "matched-answer", "pc_id": "server-peer"}
    response.header_value.return_value = "trace"
    page = Mock()
    page.locator.return_value.is_visible.return_value = False
    page.expect_response.return_value = nullcontext(SimpleNamespace(value=response))

    def evaluate(script: str, sdp: str | None = None) -> object:
        if script == "() => window.__ice":
            return events
        if sdp == "matched-answer":
            return [answer_id for answer_id, answer in answers.items() if answer == sdp]
        return None

    page.evaluate.side_effect = evaluate
    monkeypatch.setattr(ac17, "expect", Mock())
    monkeypatch.setattr(ac17, "sample_offset", Mock(return_value=ClockOffset(0, 0)))
    monkeypatch.setattr(
        ac17, "ServerEventCursor", Mock(return_value=nullcontext(Mock()))
    )
    server_log = tmp_path / "worker.log"
    worker = {"trace_id": "trace", "pc_id": "server-peer", "pid": 42}
    server_log.write_text(
        "\n".join(
            json.dumps(worker | event)
            for event in (
                {"event.name": "voice.offer_timing", "operation": "worker_received"},
                {
                    "event.name": "voice.dtls_transport",
                    "operation": "observed",
                    "transport_id": 1,
                },
                {
                    "event.name": "voice.dtls_transport",
                    "operation": "statechange",
                    "transport_id": 1,
                    "outcome": "connected",
                },
            )
        )
    )
    checked, failure = replay_carrier(
        tmp_path,
        capsys,
        "AC-17",
        lambda: ac17.test_no_transport_is_torn_down_between_answer_and_connected(
            cast(Page, page), "http://unused", server_log
        ),
    )
    assert checked.returncode == verdict, (failure, checked.stdout)
    assert (failure is None) == (closed_peer != 1)
    expected_dtls = [(1, "connected")]
    if closed_peer is not None:
        expected_dtls.insert(0, (closed_peer, "closed"))
    assert [
        (event["peer"], event["detail"]) for event in events if event["what"] == "dtls"
    ] == expected_dtls
    if closed_peer == 1:
        assert "OWN-REASON-RED AC-17" in checked.stdout
        log = tmp_path / "replay.log"
        evidence = log.read_text()
        assert '"teardown_peer": 1' in evidence
        log.write_text(evidence.replace('"teardown_peer": 1', '"teardown_peer": 2'))
        rejected = run(tmp_path, tmp_path / "state", "red-check", "AC-17", str(log))
        assert rejected.returncode == 5, rejected.stdout
        assert "NOT-OWN-REASON AC-17" in rejected.stdout


@pytest.mark.parametrize(("pending_dispatch", "verdict"), [(["held-id"], 0), ([], 5)])
def test_ac10_replay_credits_only_the_held_turn_reservation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    pending_dispatch: list[str],
    verdict: int,
) -> None:
    observation = lifecycle.BackgroundedHoldObservation(
        start={},
        capture={"v62": {"held": ["held-id"], "dispatchPending": ["held-id"]}},
        after_blur={},
        hidden={},
        preservation={},
        released={},
        drained={
            "audioTurnOutbox": int(not pending_dispatch),
            "v62": {
                "dispatchPending": pending_dispatch,
                "pendingUploads": pending_dispatch or ["other-id"],
            },
        },
        foreground={},
        after_reload={},
        lifecycle_failure=None,
        preservation_failure=None,
        release_failure=None,
        drain_failure="backgrounding left an orphaned voice upload",
        foreground_failure=None,
        reload_failure=None,
    )
    checked, failure = replay_carrier(
        tmp_path,
        capsys,
        "AC-2-lifecycle",
        lambda: lifecycle.test_backgrounding_left_no_orphaned_upload(observation),
    )
    assert checked.returncode == verdict, checked.stdout
    assert failure == observation.drain_failure


@pytest.mark.parametrize("key", ["AC-1", "AC-4", "AC-5", "AC-11"])
def test_formal_client_mutation_targets_v62_not_legacy(
    tmp_path: Path, key: str
) -> None:
    mutation = tool.BY_KEY[key]
    legacy, legacy_original = copy_target(
        tmp_path, replace(mutation, file="src/therapy/server/static/app.js")
    )
    target, original = copy_target(
        tmp_path, replace(mutation, file="src/therapy/server/static/capture-v62/app.js")
    )
    state = tmp_path / "state"
    applied = run(tmp_path, state, "apply", key)
    assert applied.returncode == 0, applied.stderr
    assert target.read_bytes() != original
    assert legacy.read_bytes() == legacy_original


@pytest.mark.parametrize(
    "bad_anchor", [b"no anchor\r\n", None], ids=["missing", "duplicate"]
)
def test_apply_refuses_missing_or_duplicate_anchor(
    tmp_path: Path, bad_anchor: bytes | None
) -> None:
    mutation = tool.BY_KEY["AC-3"]
    target, original = copy_target(tmp_path, mutation)
    before = bad_anchor if bad_anchor is not None else original + original
    target.write_bytes(before)
    state = tmp_path / "state"
    refused = run(tmp_path, state, "apply", mutation.key)
    assert refused.returncode == 2
    assert "need exactly 1" in refused.stderr
    assert target.read_bytes() == before
    assert not state.exists()


def test_restore_preserves_non_normalized_bytes_and_mode(
    tmp_path: Path,
) -> None:
    mutation = tool.BY_KEY["AC-13"]
    target, original = copy_target(tmp_path, mutation)
    original = original.replace(b"\n", b"\r\n") + b"# caf\xc3\xa9\r\n"
    # Use the normal anchor in a file with other non-normalized bytes.
    assert mutation.anchor is not None
    original = original.replace(
        mutation.anchor.replace("\n", "\r\n").encode(), mutation.anchor.encode()
    )
    target.write_bytes(original)
    target.chmod(0o640)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "add", mutation.file], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=TheraPy Tests", "-c", "user.email=tests@example.test", "commit", "-qm", "fixture"], cwd=tmp_path, check=True)
    state = tmp_path / "state"
    assert run(tmp_path, state, "apply", mutation.key).returncode == 0
    assert run(tmp_path, state, "restore", "--any").returncode == 0
    assert target.read_bytes() == original
    assert target.stat().st_mode & 0o777 == 0o640
    assert run(tmp_path, state, "restore", "--any").returncode == 0


def test_corrupt_backup_is_never_restored(tmp_path: Path) -> None:
    mutation = tool.BY_KEY["AC-13"]
    target, _ = copy_target(tmp_path, mutation)
    state = tmp_path / "state"
    assert run(tmp_path, state, "apply", mutation.key).returncode == 0
    applied = target.read_bytes()
    (state / f"{mutation.key}.orig").write_bytes(b"corrupt")
    assert run(tmp_path, state, "restore", mutation.key).returncode == 1
    assert target.read_bytes() == applied
    assert (state / f"{mutation.key}.json").exists()


def test_no_site_cannot_report_an_own_reason_red(tmp_path: Path) -> None:
    log = tmp_path / "empty.log"
    log.write_text("")
    assert (
        run(
            tmp_path, tmp_path / "state", "red-check", "AC-13-inference", str(log)
        ).returncode
        == 2
    )


@pytest.mark.parametrize(
    ("subject", "witness", "expected"),
    [(False, True, 0), (True, True, 5), (False, False, 6)],
)
def test_red_check_requires_subject_and_witness(
    tmp_path: Path,
    subject: bool,
    witness: bool,
    expected: int,
) -> None:
    mutation = tool.BY_KEY["AC-16-inference"]
    conjuncts = dict(mutation.marker_expect)
    conjuncts["inference_outage_declared"] = witness
    conjuncts["models_never_ready_while_inference_cannot_answer"] = subject
    marker = {"ac": mutation.ac, "conjuncts": conjuncts}
    log = tmp_path / "red.log"
    log.write_text(
        "\n".join((*mutation.fragments_all, "GATE_ASSERTION " + json.dumps(marker)))
    )
    checked = run(tmp_path, tmp_path / "state", "red-check", mutation.key, str(log))
    assert checked.returncode == expected, checked.stdout


def test_ac15_queue_metric_mutation_is_registered() -> None:
    assert "AC-15-bs1" in tool.BY_KEY


def test_every_ac_has_a_mutation_or_an_explicit_gap() -> None:
    missing: dict[str, str] = getattr(tool, "UNREGISTERED_ACS", {})
    covered = {
        mutation.ac for mutation in tool.CATALOG if mutation.status in tool.APPLICABLE
    }
    assert covered | set(missing) == {f"AC-{i}" for i in range(1, 18)}
    assert not covered & set(missing)
    assert all(missing.values())


@pytest.mark.parametrize(("count", "expected"), [(2, 0), (1, 5)])
def test_ac3_red_check_rejects_count_loss(
    tmp_path: Path, count: int, expected: int
) -> None:
    mutation = tool.BY_KEY["AC-3"]
    utterances = ["Cómo estás hoy", "Ha sido un día largo"]
    marker = {
        "ac": mutation.ac,
        "passed": False,
        "expected_count": 2,
        "expected_texts": utterances,
        "wire": {"count": count, "texts": utterances[::-1]},
        "visible": {"count": 2},
        "durable": {"count": 2},
    }
    log = tmp_path / "red.log"
    log.write_text(mutation.fragments_any[0] + "\nGATE_ASSERTION " + json.dumps(marker))
    assert (
        run(
            tmp_path, tmp_path / "state", "red-check", mutation.key, str(log)
        ).returncode
        == expected
    )


@pytest.mark.parametrize(("control_status", "expected"), [("PASSED", 0), ("FAILED", 5)])
def test_lifecycle_red_check_requires_preservation_controls(
    tmp_path: Path,
    control_status: str,
    expected: int,
) -> None:
    mutation = tool.BY_KEY["AC-2-lifecycle"]
    [node] = mutation.failed_nodes
    lines = [
        f"{node} GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-10",
                "claim": "backgrounding-left-no-orphaned-upload",
                "evaluated": True,
                "passed": False,
                "conjuncts": {
                    "held_upload_reservation_observed": True,
                    "no_orphaned_upload": False,
                },
                "measured": {
                    "held_reservation_ids": ["held-id"],
                    "dispatch_pending_at_drain": ["held-id"],
                },
            }
        ),
        f"FAILED {node} - AssertionError: backgrounding left an orphaned voice upload",
        *(f"{control_status} {control}" for control in mutation.passed_nodes),
    ]
    log = tmp_path / "red.log"
    log.write_text("\n".join(lines))
    assert (
        run(
            tmp_path, tmp_path / "state", "red-check", mutation.key, str(log)
        ).returncode
        == expected
    )


def test_check_keeps_the_deliberate_no_site_pending(
    tmp_path: Path,
) -> None:
    repo, state = tmp_path / "repo", tmp_path / "state"
    for mutation in ANCHORED:
        copy_target(repo, mutation)
    checked = run(repo, state, "check")
    assert checked.returncode == 3
    assert "0 error(s), 2 pending" in checked.stdout
    assert "UNREGISTERED AC-6" in checked.stdout
    assert list(tool.UNREGISTERED_ACS) == ["AC-6"]
    assert run(repo, state, "apply", "AC-3").returncode == 0
    assert run(repo, state, "check").returncode == 1
    assert run(repo, state, "restore", "--any").returncode == 0


@pytest.mark.parametrize("key", ["AC-13-inference", "AC-14-m2"])
def test_non_applicable_entries_are_refused_by_default(
    tmp_path: Path, key: str
) -> None:
    state = tmp_path / "state"
    assert run(tmp_path, state, "apply", key).returncode == 2
    assert not state.exists()


NEW_AC_CASES = (
    (
        "AC-1",
        "press-before-warm-loses-nothing-and-shows-no-waiting-state",
        "no_waiting_state_at_release",
        "the exact bubble from the field session",
    ),
    (
        "AC-4",
        "playback_control",
        "passed",
        "voice message had no working playback control",
    ),
    (
        "AC-5",
        "a-pending-turn-settles-within-budget-after-a-reload",
        "no_placeholder_left",
        "AC5_SETTLEMENT",
    ),
    (
        "AC-8",
        "an-answer-in-flight-when-the-app-hides-is-stored-with-its-own-audio",
        "original_reply_completed_after_detach",
        "and the answer did not survive",
    ),
    (
        "AC-9",
        "each-reply-follows-the-language-of-its-utterance",
        "reply_labels_match_full_text",
        "the app labelled a reply with a language other than that of its full",
    ),
    (
        "AC-11",
        "no-push-manager-labels-push-unavailable",
        "push_control_not_inviting",
        "PushManager is absent, yet the push control still invites a press",
    ),
    (
        "AC-12",
        "no-housekeeping-runs-while-waiting-in-another-worker",
        "in_flight_housekeeping_yielded",
        "a write-up on the model kept it while the owner waited",
    ),
)


@pytest.mark.parametrize(("key", "claim", "subject", "fragment"), NEW_AC_CASES)
@pytest.mark.parametrize(
    "scenario",
    [
        "own-reason",
        "green",
        "wrong-claim",
        "wrong-node",
        "source-only",
        "adjacent-failure",
        "empty",
    ],
)
def test_new_ac_failure_match_is_specific(
    tmp_path: Path,
    key: str,
    claim: str,
    subject: str,
    fragment: str,
    scenario: str,
) -> None:
    assert key in tool.BY_KEY, f"missing mutation registration: {key}"
    mutation = tool.BY_KEY[key]
    assert mutation.status in tool.APPLICABLE
    assert mutation.ac == key
    assert mutation.assertion_claim == claim
    assert mutation.failed_nodes == (new_ac_node(key),)
    assert mutation.anchor is not None
    assert mutation.replacement is not None
    marker, conjuncts, _, extra = new_ac_evidence(key)
    if scenario == "green":
        marker["passed"] = True
        conjuncts["passed"] = True
        conjuncts[subject] = True
    elif scenario == "wrong-claim":
        marker["claim"] = "another claim"
    elif scenario == "adjacent-failure":
        if subject == "passed":
            marker[subject] = True
        else:
            conjuncts[subject] = True
    lines = [
        fragment,
        "GATE_ASSERTION " + json.dumps(marker),
        f"FAILED {new_ac_node(key)} - {new_ac_error(key)}",
        extra,
    ]
    if scenario == "source-only":
        lines[1] = "assert subject, 'GATE_ASSERTION expected source text'"
    elif scenario == "wrong-node":
        lines[2] = f"FAILED tests/other.py::{mutation.carrier.split('::')[-1]}"
    elif scenario == "empty":
        lines = []
    log = tmp_path / "carrier.log"
    log.write_text("\n".join(lines))
    checked = run(tmp_path, tmp_path / "state", "red-check", key, str(log))
    assert checked.returncode == (0 if scenario == "own-reason" else 5), checked.stdout


@pytest.mark.parametrize("key", [case[0] for case in NEW_AC_CASES])
def test_new_ac_entries_round_trip_pinned_candidate(tmp_path: Path, key: str) -> None:
    assert key in tool.BY_KEY, f"missing mutation registration: {key}"
    test_pinned_anchor_diff_apply_verify_restore(tmp_path, tool.BY_KEY[key])


def new_ac_node(key: str) -> str:
    return tool.BY_KEY[key].carrier + ("[chromium]" if key == "AC-9" else "")


def new_ac_error(key: str) -> str:
    if key == "AC-5":
        return "playwright._impl._errors.TimeoutError: Page.wait_for_function: Timeout 35000ms exceeded."
    if key == "AC-8":
        return (
            "AssertionError: the owner backgrounded the app while their answer was being written "
            "and the answer did not survive on the original attempt: ('llm.attempt:incomplete',)"
        )
    return "AssertionError: " + next(case[3] for case in NEW_AC_CASES if case[0] == key)


def new_ac_evidence(
    key: str,
) -> tuple[dict[str, object], dict[str, object], dict[str, object], str]:
    _, claim, subject, _ = next(case for case in NEW_AC_CASES if case[0] == key)
    conjuncts: dict[str, object] = {} if subject == "passed" else {subject: False}
    measured: dict[str, object] = {}
    marker: dict[str, object] = {
        "ac": key,
        "claim": claim,
        "evaluated": True,
        "passed": False,
        "conjuncts": conjuncts,
        "measured": measured,
    }
    extra = ""
    if key == "AC-4":
        marker.update(phase="live", role="user", control_at_ms=None, budget_ms=2000)
        extra = (
            "________________ test_both_voice_messages_have_working_playback_live_and_after_returning ________________\n"
            "E AssertionError: the live user voice message had no working playback control dom={'bubbles': [{'className': 'msg user', 'audioUrl': None, 'hasWave': False, 'transcript': 'heard words', 'dataset': {}}]}\n"
            "tests/suites/e2e/test_voice_real_pipeline.py:1277: AssertionError\n"
        )
    elif key == "AC-5":
        settlement = {"pending": 1, "stranded": 0, "delivered": 0, "unheard": 0}
        measured["settlement"] = settlement
        extra = "AC5_SETTLEMENT " + json.dumps(settlement)
    elif key == "AC-8":
        conjuncts["original_reply_detach_witnessed"] = True
        measured["original_reply_terminal_after_detach"] = "incomplete"
        measured["server_answer_events"] = [
            "voice.answer_detached:started",
            "voice.answer_detached:success",
            "llm.attempt:incomplete",
        ]
    elif key == "AC-9":
        conjuncts.update(
            turns_heard_as_themselves=True,
            switch_detected_on_spoken_turns=True,
            each_turn_journalled_once=True,
            no_language_order_outlives_its_turn=True,
        )
        measured.update(reply_labels=[None, None], reply_languages=["en", "es"])
    elif key == "AC-11":
        conjuncts["no_page_errors_without_push_manager"] = True
    elif key == "AC-12":
        conjuncts.update(
            conversations_in_two_workers=True,
            reply_started_in_window=True,
            housekeeping_in_flight_witnessed=True,
        )
    return marker, conjuncts, measured, extra


def check_new_log(
    tmp_path: Path,
    key: str,
    marker: dict[str, object],
    extra: str = "",
    *,
    node: str | None = None,
    error: str | None = None,
    prefix: str = "GATE_ASSERTION ",
) -> int:
    fragment = next(case[3] for case in NEW_AC_CASES if case[0] == key)
    log = tmp_path / "match.log"
    log.write_text(
        "\n".join(
            (
                fragment,
                prefix + json.dumps(marker),
                extra,
                f"FAILED {node or new_ac_node(key)} - {error or new_ac_error(key)}",
            )
        )
    )
    return run(tmp_path, tmp_path / "state", "red-check", key, str(log)).returncode


@pytest.mark.parametrize("key", [case[0] for case in NEW_AC_CASES])
def test_r126_valid_emission_in_verbose_pytest_output(tmp_path: Path, key: str) -> None:
    marker, _, _, extra = new_ac_evidence(key)
    assert (
        check_new_log(
            tmp_path, key, marker, extra, prefix=new_ac_node(key) + " GATE_ASSERTION "
        )
        == 0
    )


@pytest.mark.parametrize(
    ("parameter", "expected"), [("[stranded]", 0), ("[race]", 5), ("", 5)]
)
def test_ac5_accepts_only_the_stranded_carrier(
    tmp_path: Path, parameter: str, expected: int
) -> None:
    carrier = (
        "tests/suites/e2e/test_a_pending_voice_turn_does_not_survive_a_reload.py"
        "::test_a_pending_voice_turn_resolves_within_budget_after_a_reload"
    )
    node = carrier + parameter
    marker, _, _, extra = new_ac_evidence("AC-5")
    assert (
        check_new_log(
            tmp_path, "AC-5", marker, extra, node=node, prefix=f"{node} GATE_ASSERTION "
        )
        == expected
    )


@pytest.mark.parametrize("key", [case[0] for case in NEW_AC_CASES])
def test_r126_traceback_source_is_not_emitted_evidence(
    tmp_path: Path, key: str
) -> None:
    marker, _, _, extra = new_ac_evidence(key)
    assert (
        check_new_log(
            tmp_path, key, marker, extra, prefix=">       print('GATE_ASSERTION "
        )
        != 0
    )


@pytest.mark.parametrize("key", [case[0] for case in NEW_AC_CASES])
def test_r126_exact_parameter_id_is_required(tmp_path: Path, key: str) -> None:
    marker, _, _, extra = new_ac_evidence(key)
    assert (
        check_new_log(
            tmp_path, key, marker, extra, node=tool.BY_KEY[key].carrier + "[webkit]"
        )
        != 0
    )


@pytest.mark.parametrize("key", [case[0] for case in NEW_AC_CASES])
def test_r126_marker_from_another_verbose_node_is_refused(
    tmp_path: Path, key: str
) -> None:
    marker, _, _, extra = new_ac_evidence(key)
    assert (
        check_new_log(
            tmp_path,
            key,
            marker,
            extra,
            prefix="tests/other.py::test_other GATE_ASSERTION ",
        )
        != 0
    )


def test_r126_split_marker_fields_do_not_make_one_observation(tmp_path: Path) -> None:
    marker, conjuncts, _, _ = new_ac_evidence("AC-12")
    lines: list[str] = []
    for key, value in conjuncts.items():
        lines.append(
            "GATE_ASSERTION " + json.dumps(dict(marker, conjuncts={key: value}))
        )
    lines.append(f"FAILED {new_ac_node('AC-12')} - {new_ac_error('AC-12')}")
    log = tmp_path / "split.log"
    log.write_text("\n".join(lines))
    assert (
        run(tmp_path, tmp_path / "state", "red-check", "AC-12", str(log)).returncode
        != 0
    )


@pytest.mark.parametrize(
    "missing", [None, "turn_confirmed_by_server", "single_user_message_rendered"]
)
def test_r126_ac1_waiting_label_seen_after_release(
    tmp_path: Path, missing: str | None
) -> None:
    marker, conjuncts, _, _ = new_ac_evidence("AC-1")
    conjuncts.update(
        no_waiting_state_at_release=True,
        turn_confirmed_by_server=True,
        single_user_message_rendered=True,
        no_waiting_state_after_delivery=False,
    )
    if missing:
        conjuncts.pop(missing)
    error = "AssertionError: the message was delivered, but at some point along the way the app still flashed the 'waiting for the connection' state AC-1 forbids"
    result = check_new_log(tmp_path, "AC-1", marker, error, error=error)
    assert (result == 0) == (missing is None)


@pytest.mark.parametrize("case", ["late-control", "url-present", "dom-missing"])
def test_r126_ac4_requires_absent_control_and_missing_url(
    tmp_path: Path, case: str
) -> None:
    marker, _, _, extra = new_ac_evidence("AC-4")
    if case == "late-control":
        marker["control_at_ms"] = 2310
    elif case == "url-present":
        extra = extra.replace("'audioUrl': None", "'audioUrl': '/audio.wav'")
    else:
        extra = ""
    assert check_new_log(tmp_path, "AC-4", marker, extra) != 0


@pytest.mark.parametrize(
    "case",
    [
        "delivered",
        "settled",
        "multiple-pending",
        "early-error",
        "missing-counts",
        "assertion",
    ],
)
def test_r126_ac5_requires_stranded_turn_and_observed_deadline(
    tmp_path: Path, case: str
) -> None:
    marker, _, measured, _ = new_ac_evidence("AC-5")
    settlement: dict[str, object] = {
        "pending": 1,
        "stranded": 0,
        "delivered": 0,
        "unheard": 0,
    }
    error = new_ac_error("AC-5")
    if case == "delivered":
        settlement["delivered"] = 1
    elif case == "settled":
        settlement["stranded"] = 1
    elif case == "multiple-pending":
        settlement["pending"] = 2
    elif case == "early-error":
        error = "playwright._impl._errors.Error: Page.wait_for_function: Execution context was destroyed"
    elif case == "missing-counts":
        settlement = {"pending": 1}
    else:
        error = "AssertionError: a placeholder outlived the budget"
    measured["settlement"] = settlement
    result = check_new_log(
        tmp_path,
        "AC-5",
        marker,
        "AC5_SETTLEMENT " + json.dumps(settlement),
        error=error,
    )
    assert (result == 0) == (case == "assertion")


@pytest.mark.parametrize(
    "events",
    [
        [],
        ["llm.attempt:error"],
        ["voice.answer_detached:started"],
        ["voice.answer_detached:success"],
        ["voice.answer_detached:success", "voice.answer_detached:started"],
        ["voice.answer_detached:started", "voice.answer_detached:cancelled"],
        ["voice.answer_detached:started", "llm.attempt:incomplete", "voice.answer_detached:success"],
    ],
)
def test_r126_ac8_requires_entered_and_exited_detach(
    tmp_path: Path, events: list[str]
) -> None:
    marker, _, measured, _ = new_ac_evidence("AC-8")
    measured["server_answer_events"] = events
    assert check_new_log(tmp_path, "AC-8", marker) != 0


@pytest.mark.parametrize("labels", [["es", "en"], [None, "es"], [], [None]])
def test_r126_ac9_requires_missing_projected_labels(
    tmp_path: Path, labels: list[object]
) -> None:
    marker, _, measured, _ = new_ac_evidence("AC-9")
    measured["reply_labels"] = labels
    assert check_new_log(tmp_path, "AC-9", marker) != 0


def test_r126_ac12_mutation_removes_running_housekeeping_floor(tmp_path: Path) -> None:
    mutation = tool.BY_KEY["AC-12"]
    target, original = copy_target(tmp_path, mutation)
    probe = """
import json, runpy, sys
ns = runpy.run_path(sys.argv[1])
table = ns['ArbitrationTable'](ns['ArbitrationBounds'](connecting_s=1,settle_s=1,quiet_s=1,wait_s=1,queue_s=1))
key = ns['ArbitrationKey'](account='owner',session='session',slot=1,generation=1,incarnation='worker')
table.spoke(key, 'turn', now=1)
table.hold_acquired(key, 'reply-floor', kind='floor', ttl_ms=5000, now=1)
print(json.dumps(dict(waiting=table.state.owner_waiting, holds=list(table.state.foreground_holds))))
"""
    before = subprocess.check_output(
        [sys.executable, "-c", probe, str(target)], text=True
    )
    assert json.loads(before) == {"waiting": True, "holds": ["reply-floor"]}
    assert mutation.anchor is not None
    assert mutation.replacement is not None
    target.write_bytes(
        original.replace(mutation.anchor.encode(), mutation.replacement.encode(), 1)
    )
    after = subprocess.check_output(
        [sys.executable, "-c", probe, str(target)], text=True
    )
    assert json.loads(after) == {"waiting": True, "holds": []}


def test_r126_ac4_does_not_borrow_dom_from_another_failure(tmp_path: Path) -> None:
    marker, _, _, extra = new_ac_evidence("AC-4")
    extra = extra.replace(
        "test_both_voice_messages_have_working_playback_live_and_after_returning",
        "test_other",
    )
    assert check_new_log(tmp_path, "AC-4", marker, extra) != 0


@pytest.mark.parametrize("layout", ["progress", "captured", "ambiguous"])
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_r126c_ac9_marker_belongs_to_its_parameter(
    tmp_path: Path, layout: str, engine: str
) -> None:
    mutation = tool.BY_KEY["AC-9"]
    chromium = mutation.carrier + "[chromium]"
    webkit = mutation.carrier + "[webkit]"
    owner = mutation.carrier + f"[{engine}]"
    path, _, name = owner.partition("::")
    marker, _, _, _ = new_ac_evidence("AC-9")
    emitted = "GATE_ASSERTION " + json.dumps(marker)
    error = new_ac_error("AC-9")
    if layout == "progress":
        lines = [f"{owner} AC9_MODEL_ADHERENCE", emitted, "FAILED"]
    elif layout == "captured":
        lines = [
            f"{owner} FAILED",
            f"________________ {name} ________________",
            f"E {error}",
            f"{path}:654: AssertionError",
            "---------------- Captured stdout call ----------------",
            "AC9_MODEL_ADHERENCE",
            emitted,
        ]
    else:
        lines = [emitted]
    lines.extend(
        (
            f"FAILED {webkit} - {error}",
            f"FAILED {chromium} - {error if engine == 'chromium' else 'RuntimeError: failed before measurement'}",
        )
    )
    log = tmp_path / "two-parameters.log"
    log.write_text("\n".join(lines))
    result = run(tmp_path, tmp_path / "state", "red-check", "AC-9", str(log))
    assert (result.returncode == 0) == (
        engine == "chromium" and layout != "ambiguous"
    ), result.stdout


@pytest.mark.parametrize("key", ["AC-1", "AC-5"])
@pytest.mark.parametrize("case", ["own-reason", "unrelated", "wrong-section"])
def test_r126c_exception_can_be_only_in_exact_traceback(
    tmp_path: Path, key: str, case: str
) -> None:
    marker, conjuncts, _, extra = new_ac_evidence(key)
    node = new_ac_node(key)
    path, _, name = node.partition("::")
    error = new_ac_error(key)
    if key == "AC-1":
        conjuncts.update(
            no_waiting_state_at_release=True,
            turn_confirmed_by_server=True,
            single_user_message_rendered=True,
            no_waiting_state_after_delivery=False,
        )
        error = "AssertionError: the message was delivered, but at some point along the way the app still flashed the 'waiting for the connection' state AC-1 forbids"
    if case == "unrelated":
        error = "RuntimeError: execution context was destroyed"
    elif case == "wrong-section":
        name = "test_other"
    log = tmp_path / "short-summary.log"
    log.write_text(
        "\n".join(
            (
                f"{node} {extra}",
                "GATE_ASSERTION " + json.dumps(marker),
                "FAILED",
                f"________________ {name} ________________",
                f"E       {error}",
                f"{path}:200: {error.split(':')[0].split('.')[-1]}",
                "================ short test summary info ================",
                f"FAILED {node}",
            )
        )
    )
    result = run(tmp_path, tmp_path / "state", "red-check", key, str(log))
    assert (result.returncode == 0) == (case == "own-reason"), result.stdout


@pytest.mark.parametrize("position", ["none", "before", "during", "after"])
def test_r126c_ac8_provider_stop_during_wait_is_not_mutation_red(
    tmp_path: Path, position: str
) -> None:
    marker, _, measured, _ = new_ac_evidence("AC-8")
    events = ["voice.answer_detached:started", "voice.answer_detached:success"]
    if position != "none":
        events.insert(
            {"before": 0, "during": 1, "after": 2}[position],
            "voice.reply_stopped:ErrorFrame",
        )
    events.append("llm.attempt:incomplete")
    measured["server_answer_events"] = events
    result = check_new_log(tmp_path, "AC-8", marker)
    assert (result == 0) == (position != "during")


@pytest.mark.parametrize("exception", ["TimeoutError", "RuntimeError"])
def test_r126c_nested_wait_traceback_keeps_its_carrier_owner(
    tmp_path: Path, exception: str
) -> None:
    marker, _, _, extra = new_ac_evidence("AC-5")
    node = new_ac_node("AC-5")
    path, _, name = node.partition("::")
    log = tmp_path / "nested-traceback.log"
    log.write_text(
        "\n".join(
            (
                f"{node} {extra}",
                "GATE_ASSERTION " + json.dumps(marker),
                "FAILED",
                f"________________ {name} ________________",
                "    page.wait_for_function(predicate, timeout=35000)",
                f"{path}:183:",
                "_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _",
                f"E       playwright._impl._errors.{exception}: Page.wait_for_function: Timeout 35000ms exceeded.",
                f".venv/lib/playwright/_impl/_connection.py:563: {exception}",
                "================ short test summary info ================",
                f"FAILED {node}",
            )
        )
    )
    checked = run(tmp_path, tmp_path / "state", "red-check", "AC-5", str(log))
    assert (checked.returncode == 0) == (exception == "TimeoutError"), checked.stdout


@pytest.mark.parametrize("key", ["AC-1", "AC-5"])
@pytest.mark.parametrize(
    "case", ["actual", "quoted-line", "quoted-suffix", "chained", "summary"]
)
def test_r126d_terminal_exception_owns_diagnostic(
    tmp_path: Path, key: str, case: str
) -> None:
    marker, conjuncts, _, extra = new_ac_evidence(key)
    node = new_ac_node(key)
    path, _, name = node.partition("::")
    expected = new_ac_error(key)
    if key == "AC-1":
        conjuncts.update(
            no_waiting_state_at_release=True,
            turn_confirmed_by_server=True,
            single_user_message_rendered=True,
            no_waiting_state_after_delivery=False,
        )
        expected = "AssertionError: the message was delivered, but at some point along the way the app still flashed the 'waiting for the connection' state AC-1 forbids"
    terminal = expected.split(":", 1)[0].split(".")[-1]
    error = f"E       {expected}"
    summary = f"FAILED {node}"
    if case == "quoted-line":
        terminal = "RuntimeError"
        error = f"E       RuntimeError: page closed while reading a diagnostic\nE       {expected}"
    elif case in {"quoted-suffix", "summary"}:
        terminal = "RuntimeError"
        error = (
            f"E       RuntimeError: context destroyed; prior diagnostic was {expected}"
        )
        if case == "summary":
            summary += (
                f" - RuntimeError: context destroyed; prior diagnostic was {expected}"
            )
    elif case == "chained":
        error += f"\n\n{path}:3: {terminal}\n\nDuring handling of the above exception, another exception occurred:\n\nE       RuntimeError: page closed"
        terminal = "RuntimeError"
    lines = [f"{node} {extra}", "GATE_ASSERTION " + json.dumps(marker), "FAILED"]
    if case != "summary":
        lines.extend(
            (
                f"________________ {name} ________________",
                error,
                f"{path}:4: {terminal}",
            )
        )
    lines.append(summary)
    log = tmp_path / "terminal.log"
    log.write_text("\n".join(lines))
    checked = run(tmp_path, tmp_path / "state", "red-check", key, str(log))
    assert (checked.returncode == 0) == (case == "actual"), checked.stdout


@pytest.mark.parametrize("key", ["AC-1", "AC-5"])
@pytest.mark.parametrize("verbosity", ["v", "vv"])
@pytest.mark.parametrize("terminal_message", ["", "expected"])
def test_r126e_final_same_type_exception_keeps_its_own_message(
    tmp_path: Path, key: str, verbosity: str, terminal_message: str
) -> None:
    marker, conjuncts, _, extra = new_ac_evidence(key)
    node = new_ac_node(key)
    path, _, name = node.partition("::")
    expected = new_ac_error(key)
    if key == "AC-1":
        conjuncts.update(
            no_waiting_state_at_release=True,
            turn_confirmed_by_server=True,
            single_user_message_rendered=True,
            no_waiting_state_after_delivery=False,
        )
        expected = "AssertionError: the message was delivered, but at some point along the way the app still flashed the 'waiting for the connection' state AC-1 forbids"
    qualified_type = expected.split(":", 1)[0]
    terminal_type = qualified_type.split(".")[-1]
    final = expected if terminal_message else qualified_type
    summary = f"FAILED {node}" + (f" - {final}" if verbosity == "vv" else "")
    log = tmp_path / "same-type-chain.log"
    log.write_text(
        "\n".join(
            (
                f"{node} {extra}",
                "GATE_ASSERTION " + json.dumps(marker),
                "FAILED",
                f"________________ {name} ________________",
                f"E       {expected}",
                f"{path}:18: {terminal_type}",
                "The above exception was the direct cause of the following exception:",
                '    raise Expected("") from exc',
                f"E       {final}",
                f"{path}:27: {terminal_type}",
                "================ short test summary info ================",
                summary,
            )
        )
    )
    checked = run(tmp_path, tmp_path / "state", "red-check", key, str(log))
    assert (checked.returncode == 0) == bool(terminal_message), checked.stdout


@pytest.mark.parametrize("key", ["AC-1", "AC-5"])
@pytest.mark.parametrize("verbosity", ["v", "vv"])
@pytest.mark.parametrize("tail", ["group", "bare-assert", "valid", "valid-after-noise"])
def test_r126f_only_final_chain_segment_can_supply_failure(
    tmp_path: Path, key: str, verbosity: str, tail: str
) -> None:
    marker, conjuncts, _, extra = new_ac_evidence(key)
    node = new_ac_node(key)
    path, _, name = node.partition("::")
    expected = new_ac_error(key)
    if key == "AC-1":
        conjuncts.update(
            no_waiting_state_at_release=True,
            turn_confirmed_by_server=True,
            single_user_message_rendered=True,
            no_waiting_state_after_delivery=False,
        )
        expected = "AssertionError: the message was delivered, but at some point along the way the app still flashed the 'waiting for the connection' state AC-1 forbids"
    if tail == "bare-assert" and key == "AC-5":
        expected = "AssertionError: a placeholder outlived the budget"
    terminal_type = expected.split(":", 1)[0].split(".")[-1]
    cause = "RuntimeError: earlier noise" if tail == "valid-after-noise" else expected
    lines = [
        f"{node} {extra}",
        "GATE_ASSERTION " + json.dumps(marker),
        "FAILED",
        f"________________ {name} ________________",
        f"E       {cause}",
        f"{path}:18: {cause.split(':', 1)[0].split('.')[-1]}",
    ]
    separator = (
        "During handling of the above exception, another exception occurred:"
        if tail == "bare-assert"
        else "The above exception was the direct cause of the following exception:"
    )
    lines.extend(("", separator, ""))
    if tail == "group":
        lines.extend(
            (
                "  + Exception Group Traceback (most recent call last):",
                '  |     raise ExceptionGroup("cleanup failed", errors) from cause',
                "  | ExceptionGroup: cleanup failed (2 sub-exceptions)",
                "  +-+---------------- 1 ----------------",
                "    | RuntimeError: context closed",
                "    +------------------------------------",
            )
        )
        summary_error = "ExceptionGroup: cleanup failed (2 sub-exceptions)"
    elif tail == "bare-assert":
        lines.extend(
            ("    assert 1 == 2", "E       assert 1 == 2", f"{path}:27: AssertionError")
        )
        summary_error = "assert 1 == 2"
    else:
        lines.extend((f"E       {expected}", f"{path}:27: {terminal_type}"))
        summary_error = expected
    lines.extend(
        (
            "================ short test summary info ================",
            f"FAILED {node}" + (f" - {summary_error}" if verbosity == "vv" else ""),
        )
    )
    log = tmp_path / "final-segment.log"
    log.write_text("\n".join(lines))
    checked = run(tmp_path, tmp_path / "state", "red-check", key, str(log))
    assert (checked.returncode == 0) == tail.startswith("valid"), checked.stdout


@pytest.mark.parametrize(
    ("message", "exit_code", "verdict"),
    [
        (
            "the answer's archived audio at http://fixture/audio came back as "
            "64 bytes, which is not a spoken reply.",
            5,
            "NOT-OWN-REASON AC-8",
        ),
        (
            "the owner backgrounded the app while their answer was being written "
            "and the answer did not survive on the original attempt: ('llm.attempt:incomplete',)",
            0,
            "OWN-REASON-RED AC-8",
        ),
        (
            "the owner backgrounded the app while their answer was being written "
            "and the answer did not survive: a reply model call was in flight",
            0,
            "OWN-REASON-RED AC-8",
        ),
    ],
)
def test_ac8_red_checker_requires_the_terminal_carrier_assertion(
    tmp_path: Path, message: str, exit_code: int, verdict: str
) -> None:
    marker, conjuncts, measured, _ = new_ac_evidence("AC-8")
    short_audio = exit_code == 5
    conjuncts["answer_stored_with_text_and_audio"] = "did not survive:" not in message
    if short_audio:
        conjuncts["archived_audio_is_a_spoken_reply"] = False
        measured["archived_audio_bytes"] = 64
    node = new_ac_node("AC-8")
    path, _, name = node.partition("::")
    log = tmp_path / "ac8-terminal.log"
    log.write_text(
        "\n".join(
            (
                f"{node} GATE_ASSERTION " + json.dumps(marker),
                "FAILED",
                f"________________ {name} ________________",
                '        "and the answer did not survive on the original attempt: "',
                f"E       AssertionError: {message}",
                f"{path}:535: AssertionError",
                "================ short test summary info ================",
                f"FAILED {node} - AssertionError: {message}",
            )
        )
    )
    result = run(tmp_path, tmp_path / "state", "red-check", "AC-8", str(log))
    assert result.returncode == exit_code, result.stdout
    assert verdict in result.stdout
