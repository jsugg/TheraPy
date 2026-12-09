"""Structural guards for the real-voice E2E assertion boundaries."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

from tests.suites.e2e.test_voice_real_pipeline import mic_loop_probe

_TARGET = Path(__file__).parents[3] / "tests/suites/e2e/test_voice_real_pipeline.py"
_CONFTEST_TARGET = _TARGET.with_name("conftest.py")
_BROWSER_FIXTURES_TARGET = _TARGET.with_name("browser_fixtures.py")


def test_native_speech_probe_observes_delivery_without_counting_publications() -> None:
    result = subprocess.run(
        ["node", "--input-type=module"],
        input="const probe = " + json.dumps(mic_loop_probe) + ";\n" + r"""
import assert from 'node:assert/strict';
import vm from 'node:vm';
const blobs = new Map();
const workers = [];
let nextBlob = 0;
class Worker extends EventTarget {
  constructor(url, options) {
    super(); this.url = url; this.options = options; this.posts = []; workers.push(this);
  }
  postMessage(...args) { this.posts.push(args); return 'forwarded'; }
}
const document = new EventTarget();
const context = vm.createContext({
  window: {Worker, AudioWorkletNode: class {}}, document, navigator: {},
  location: {href: 'https://therapy.test/'}, performance, Int16Array, Float32Array,
  Blob, URL: class extends URL {
    static createObjectURL(blob) { const id = 'blob:probe-' + nextBlob++; blobs.set(id, blob); return id; }
    static revokeObjectURL() {}
  },
});
vm.runInContext(probe, context);
const worker = vm.runInContext(
  `new window.Worker('/capture-v62/mic-capture-worker.js', {type: 'module'})`, context,
);
const arm = {type: 'arm', id: 'mine'};
const transfers = [];
assert.equal(worker.postMessage(arm, transfers), 'forwarded');
assert.equal(worker.posts[0][0], arm);
assert.equal(worker.posts[0][1], transfers);
worker.postMessage({type: 'promote', id: 'mine', mode: 'hold'});
assert.equal(context.window.__voice.length, 0);
worker.dispatchEvent(new MessageEvent('message', {data: {type: 'effect', effect: {type: 'armed', id: 'mine'}}}));
assert.deepEqual(Array.from(context.window.__voice, row => Array.from(row).slice(0, 2)), [['start', 'hold']]);
worker.postMessage({type: 'cancel', id: 'foreign'});
assert.equal(context.window.__voice.length, 1);
worker.postMessage({type: 'cancel', id: 'mine'});
worker.postMessage({type: 'arm', id: 'next'});
worker.postMessage({type: 'promote', id: 'next', mode: 'hold'});
worker.dispatchEvent(new MessageEvent('message', {data: {type: 'effect', effect: {type: 'armed', id: 'next'}}}));
worker.postMessage({type: 'release', id: 'next'});
assert.deepEqual(Array.from(context.window.__voice, row => Array.from(row).slice(0, 2)),
  [['start', 'hold'], ['end', true], ['start', 'hold'], ['end', false]]);
const publication = new MessageEvent('message', {data: {type: 'pcm', pcm: new Int16Array([2000, 0])}});
worker.dispatchEvent(publication);
assert.equal(context.window.__micLoop.pcmSamples, 0);
assert.equal(workers[0].options.type, 'module');
const bootstrap = await blobs.get(worker.url).text();
assert.ok(bootstrap.includes('https://therapy.test/capture-v62/mic-capture-worker.js'));
const observerUrl = JSON.parse(bootstrap.match(/^import ("[^"\n]+");/m)[1]);
const observer = (await blobs.get(observerUrl).text()).replace(/^import .*;$/gm, '');
const {PcmResampler} = await import('file://' + process.cwd() + '/src/therapy/server/static/capture-v61/mic-capture-pcm.js');
const messages = [];
const scope = {postMessage: message => messages.push(message)};
Object.defineProperty(scope, 'onmessage', {configurable: true, get() { return this.handler; },
  set(handler) { this.handler = handler; }});
class MessagePort {}
Object.defineProperty(MessagePort.prototype, 'onmessage', {get() { return this.handler; },
  set(handler) { this.handler = handler; }});
vm.runInNewContext(observer, {self: scope, MessagePort, Float32Array, Int16Array, PcmResampler});
const original = {done: false, value: {numberOfFrames: 4, sampleRate: 16000,
  copyTo(target) { target.set([0.1, -0.1, 0, 0]); }}};
const reader = {read: async () => original};
const readable = {getReader: () => reader};
let attached;
scope.onmessage = event => { attached = event.data; };
const attach = {type: 'attach', readable};
scope.onmessage({data: attach});
assert.equal(attached, attach);
assert.equal(await readable.getReader().read(), original);
assert.equal(messages.length, 1);
assert.equal(messages[0].rate, 16000);
assert.deepEqual(Array.from(messages[0].pcm), [3276, -3276, 0, 0]);
for (const data of messages) worker.dispatchEvent(new MessageEvent('message', {data}));
assert.equal(context.window.__micLoop.pcmSamples, 4);
assert.equal(context.window.__micLoop.speechTransitions, 1);
const highTone = new Int16Array(48000);
for (let i = 0; i < highTone.length; i++) highTone[i] = Math.round(4000 * Math.sin(2 * Math.PI * 18000 * i / 48000)
  * Math.min(1, i / 1000, (highTone.length - 1 - i) / 1000));
const highReadable = {getReader: () => ({read: async () => ({done: false, value: {
  sampleRate: 48000, numberOfFrames: highTone.length,
  copyTo(target) { for (let i = 0; i < target.length; i++) target[i] = highTone[i] / 32768; },
}})})};
scope.onmessage({data: {type: 'attach', source: 'high', readable: highReadable}});
await highReadable.getReader().read();
worker.dispatchEvent(new MessageEvent('message', {data: messages.at(-1)}));
assert.equal(context.window.__micLoop.state, 'quiet');
assert.ok(context.window.__micLoop.peak <= 65);
console.log('native event forwarding and delivered PCM observed exactly once');
""",
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _module() -> ast.Module:
    """Parse the real-voice E2E module."""
    return ast.parse(_TARGET.read_text(encoding="utf-8"), filename=str(_TARGET))


def _function(module: ast.Module, name: str) -> ast.FunctionDef:
    """Return one named top-level test or helper."""
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def _integer_constant(module: ast.Module, name: str) -> int:
    """Return one named integer constant."""
    for node in module.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, int):
                return value
    raise AssertionError(f"missing integer constant {name}")


def _timeout_names_in(nodes: list[ast.stmt]) -> list[str]:
    """Return names passed to timeout keywords below statements."""
    names: list[str] = []
    for statement in nodes:
        for call in (
            node for node in ast.walk(statement) if isinstance(node, ast.Call)
        ):
            for keyword in call.keywords:
                if keyword.arg == "timeout" and isinstance(keyword.value, ast.Name):
                    names.append(keyword.value.id)
    return names


def _timeout_names(function: ast.FunctionDef) -> list[str]:
    """Return names passed to timeout keywords in a function."""
    return _timeout_names_in(function.body)


def _marker_value(function: ast.FunctionDef, key: str) -> ast.expr:
    """Return a literal-keyed marker dictionary value."""
    for dictionary in (
        node for node in ast.walk(function) if isinstance(node, ast.Dict)
    ):
        for candidate, value in zip(dictionary.keys, dictionary.values, strict=True):
            if isinstance(candidate, ast.Constant) and candidate.value == key:
                return value
    raise AssertionError(f"missing marker key {key}")


def _strings(function: ast.FunctionDef) -> set[str]:
    """Return string literals nested in a function."""
    return {
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def test_ac3_outcome_wait_is_not_its_timing_diagnostic() -> None:
    """A slow correct transcript must reach AC-3's loss verdict."""
    module = _module()
    heard_budget = _integer_constant(module, "HEARD_BUDGET_MS")
    settle_timeout = _integer_constant(module, "TURN_SETTLE_TIMEOUT_MS")
    function = _function(
        module, "test_i_say_something_and_the_companion_writes_down_what_i_said"
    )

    assert settle_timeout > heard_budget
    assert _timeout_names(function) == [
        "TURN_SETTLE_TIMEOUT_MS",
        "TURN_SETTLE_TIMEOUT_MS",
    ]
    marker = _function(module, "_emit_ac3_assertion")
    budget = _marker_value(marker, "budget_ms")
    assert isinstance(budget, ast.Name)
    assert budget.id == "HEARD_BUDGET_MS"

    verdict_names = {
        node.id
        for node in ast.walk(_marker_value(marker, "passed"))
        if isinstance(node, ast.Name)
    }
    assert "HEARD_BUDGET_MS" not in verdict_names
    assert "ran_out_of_budget" not in verdict_names
    assert "bubbles_once_it_settled" in verdict_names
    assert "bubbles_when_the_words_landed" not in verdict_names
    input_samples = _marker_value(marker, "input_samples")
    assert isinstance(input_samples, ast.Name)
    assert input_samples.id == "input_samples"


def test_alignment_observes_one_complete_fixture_loop_before_release() -> None:
    """A partial rendition cannot satisfy the speaking-input precondition."""
    module = _module()
    probe_source = ast.get_source_segment(
        _TARGET.read_text(encoding="utf-8"),
        next(
            node
            for node in module.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "_MIC_LOOP_PROBE"
                for target in node.targets
            )
        ),
    )
    assert probe_source is not None
    assert "pcmSamples" in probe_source

    strings = _strings(_function(module, "_say_the_sentence"))
    assert any(
        "window.__micLoop.pcmSamples - counts.samples >= counts.loop" in value
        for value in strings
    )

    say_the_sentence = _function(module, "_say_the_sentence")
    returns = [
        node for node in ast.walk(say_the_sentence) if isinstance(node, ast.Return)
    ]
    assert len(returns) == 1
    assert isinstance(returns[0].value, ast.Name)
    assert returns[0].value.id == "observed_samples"

    conftest = ast.parse(
        _CONFTEST_TARGET.read_text(encoding="utf-8"), filename=str(_CONFTEST_TARGET)
    )
    fixture = _function(conftest, "loop_aligned_speaking_page")
    loop_assignment = next(
        node
        for node in fixture.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "loop_samples"
            for target in node.targets
        )
    )
    # The alignment expression moved with the loop-aligned capture refactor
    # (test-harness.md:325): the fixture now delegates to `loop_aligned_capture`
    # (tests/suites/e2e/browser_fixtures.py, so unit tests never import a conftest)
    # rather than spelling the expression out. Assert the delegation (each part
    # its own assertion, per PT018), and that the helper still returns the exact
    # frames+silence expression the fixture used to build inline.
    assert isinstance(loop_assignment.value, ast.Call), (
        f"loop_samples must be a call, got {ast.dump(loop_assignment.value)}"
    )
    assert isinstance(loop_assignment.value.func, ast.Name), (
        f"loop_samples call target must be a name, got "
        f"{ast.dump(loop_assignment.value.func)}"
    )
    assert loop_assignment.value.func.id == "loop_aligned_capture", (
        f"loop_samples must come from loop_aligned_capture, got "
        f"{loop_assignment.value.func.id!r}"
    )
    assert bool(loop_assignment.value.args), "loop_samples call missing its arg"
    assert isinstance(loop_assignment.value.args[0], ast.Name), (
        f"loop_samples argument must be a name, got "
        f"{ast.dump(loop_assignment.value.args[0])}"
    )
    assert loop_assignment.value.args[0].id == "capture_path", (
        f"loop_samples must be built from capture_path, got "
        f"{loop_assignment.value.args[0].id!r}"
    )
    browser_fixtures = ast.parse(
        _BROWSER_FIXTURES_TARGET.read_text(encoding="utf-8"),
        filename=str(_BROWSER_FIXTURES_TARGET),
    )
    alignment = _function(browser_fixtures, "loop_aligned_capture")
    expected_loop = ast.parse(
        "params.nframes + len(silence) // (params.nchannels * params.sampwidth)",
        mode="eval",
    ).body
    returned_alignment = [
        value
        for node in ast.walk(alignment)
        if isinstance(node, ast.Return) and (value := node.value) is not None
    ]
    assert returned_alignment, "the alignment helper never returns"
    assert ast.dump(returned_alignment[0]) == ast.dump(expected_loop), (
        "the alignment helper no longer returns the frames+silence expression "
        "the speaking fixture depends on"
    )
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_init_script"
        and bool(node.args)
        and "window.__fakeMicLoopSamples = {loop_samples}" in ast.unparse(node.args[0])
        for node in ast.walk(fixture)
    )


def test_ac3_timeout_emits_its_failed_binding_marker() -> None:
    """Complete-input message loss must be a valid AC-3 red, not a hole."""
    module = _module()
    function = _function(
        module, "test_i_say_something_and_the_companion_writes_down_what_i_said"
    )
    try_blocks = [node for node in ast.walk(function) if isinstance(node, ast.Try)]
    assert len(try_blocks) == 1
    guarded_timeouts = _timeout_names_in(try_blocks[0].body)
    assert guarded_timeouts == ["TURN_SETTLE_TIMEOUT_MS", "TURN_SETTLE_TIMEOUT_MS"]

    handlers = try_blocks[0].handlers
    assert len(handlers) == 1
    assert isinstance(handlers[0].type, ast.Tuple)
    caught = {
        element.id
        for element in handlers[0].type.elts
        if isinstance(element, ast.Name)
    }
    assert caught == {"AssertionError", "PlaywrightTimeoutError"}
    calls = [
        node
        for node in ast.walk(handlers[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_emit_ac3_assertion"
    ]
    assert len(calls) == 1
    input_keywords = [
        keyword.value for keyword in calls[0].keywords if keyword.arg == "input_samples"
    ]
    assert len(input_keywords) == 1
    assert isinstance(input_keywords[0], ast.Name)
    assert input_keywords[0].id == "input_samples"

    marker_calls = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_emit_ac3_assertion"
    ]
    assert len(marker_calls) == 2
    for marker_call in marker_calls:
        input_keyword = next(
            keyword for keyword in marker_call.keywords if keyword.arg == "input_samples"
        )
        assert isinstance(input_keyword.value, ast.Name)
        assert input_keyword.value.id == "input_samples"

    assignments = [
        node
        for node in function.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "input_samples"
            for target in node.targets
        )
    ]
    assert len(assignments) == 1
    assert isinstance(assignments[0].value, ast.Call)
    assert isinstance(assignments[0].value.func, ast.Name)
    assert assignments[0].value.func.id == "_say_the_sentence"


def test_only_the_answer_latency_test_uses_the_answer_budget_to_wait() -> None:
    """Outcome tests wait to settle; the explicit latency test keeps its gate."""
    module = _module()
    expected = {
        "test_i_say_something_and_the_companion_answers_me": "TURN_SETTLE_TIMEOUT_MS",
        "test_i_say_something_and_the_companion_says_it_back_out_loud": "TURN_SETTLE_TIMEOUT_MS",
        "test_the_answer_arrives_before_i_would_have_given_up": "ANSWER_BUDGET_MS",
    }
    for function_name, timeout_name in expected.items():
        function = _function(module, function_name)
        calls = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_wait_to_be_answered"
        ]
        assert len(calls) == 1
        timeout = calls[0].args[2]
        assert isinstance(timeout, ast.Name)
        assert timeout.id == timeout_name
