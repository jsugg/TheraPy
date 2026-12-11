"""Fake-only controls for the original-context binding instrument."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

_FIRST = (
    "tests/suites/integration/test_the_per_connection_voice_build_fits_its_budget.py"
)
_SECOND = (
    "tests/suites/integration/test_the_recall_session_runs_on_more_than_one_core.py"
)
_NODES = [
    _FIRST + "::test_every_per_connection_voice_build_fits_the_budget",
    _SECOND + "::test_the_recall_session_runs_on_more_than_one_core",
]


def test_method_source_identity_follows_defining_code_instead_of_public_class_alias(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.utils.voice_binding_observer import method_source_identity

    implementation = tmp_path / "implementation.py"
    implementation.write_text(
        "class Styles:\n def __getitem__(self, key): return key\n"
    )
    namespace: dict[str, Any] = {"__name__": "binding_implementation"}
    exec(compile(implementation.read_text(), str(implementation), "exec"), namespace)
    facade_file = tmp_path / "facade.py"
    facade_file.write_text("# public facade has different bytes\n")
    facade: Any = ModuleType("binding_facade")
    facade.__file__ = str(facade_file)
    target = namespace["Styles"]
    target.__module__ = facade.__name__
    facade.Styles = target
    monkeypatch.setitem(sys.modules, facade.__name__, facade)
    assert inspect.getfile(target) == str(facade_file)
    identity = method_source_identity(target, "__getitem__")
    assert identity["facade"]["path"] == str(facade_file)
    assert identity["method"]["code_filename"] == str(implementation)
    assert identity["method"]["source"]["path"] == str(implementation)
    assert (
        identity["method"]["source"]["sha256"]
        == hashlib.sha256(implementation.read_bytes()).hexdigest()
    )
    assert identity["method"]["code_source"] == identity["method"]["source"]
    assert identity["method"]["source"]["sha256"] != identity["facade"]["sha256"]


_FAKE_CONFTEST = """
import gc,inspect,sys,types
import pytest
state=types.ModuleType("binding_fake_state")
state.events=[]
sys.modules[state.__name__]=state
for name in ["therapy","therapy.inference","therapy.integrations","therapy.integrations.pipecat"]:
 module=types.ModuleType(name);module.__path__=[];sys.modules[name]=module
pipeline=types.ModuleType("therapy.integrations.pipecat.pipeline")
service=types.ModuleType("therapy.inference.service")
class Engine:
 @classmethod
 def from_session(cls,*args,**kwargs):
  state.events.append("from_session");return cls()
 def get_voice_style(self,name):
  state.events.append("style");return name
class Styles:
 def __getitem__(self,name):return name
kokoro=types.ModuleType("kokoro_onnx");kokoro.Kokoro=Engine;kokoro.__file__=__file__
numpy=types.ModuleType("numpy.lib._npyio_impl");numpy.NpzFile=Styles;numpy.__file__=__file__
sys.modules["kokoro_onnx"]=kokoro;sys.modules["numpy.lib._npyio_impl"]=numpy
pipeline._kokoro_session=None
pipeline._uses_inference_service=lambda: False
pipeline.voice_for=lambda *args:"af_heart"
def prewarm():
 state.events.append("prewarm");return Engine.from_session()
def native_emit(*args,**kwargs):raise AssertionError("body collector was bypassed")
def bind(synthesizer,voice,session_id):
 engine=Engine.from_session();result=engine.get_voice_style(voice)
 service.emit_event("tts.voice.load",outcome="success",duration_ms=1.0,cpu_ms=1.0)
 return result
pipeline.load_tts_synthesizer=prewarm;service._bind_voice=bind;service.emit_event=native_emit
sys.modules[pipeline.__name__]=pipeline;sys.modules[service.__name__]=service
state.pipeline=pipeline;state.service=service;state.Engine=Engine
state.originals=(prewarm,bind,inspect.getattr_static(Engine,"from_session"),Engine.get_voice_style,native_emit)
def pytest_addoption(parser):parser.addoption("--lane")
@pytest.fixture(autouse=True)
def teardown_witness():
 yield
 assert pipeline.load_tts_synthesizer is state.originals[0]
 assert service._bind_voice is state.originals[1]
 assert inspect.getattr_static(Engine,"from_session") is state.originals[2]
 assert Engine.get_voice_style is state.originals[3]
 state.events.append("fixture_teardown")
"""

_FAKE_BUDGET = """
from therapy.inference import service
from therapy.integrations.pipecat import pipeline
import binding_fake_state as state
state.events.append("normal_collection_first")
def test_every_per_connection_voice_build_fits_the_budget(monkeypatch):
 state.events.append("body_entry")
 reports=[]
 def collector(event,**fields):
  state.events.append("collector");reports.append(fields)
 monkeypatch.setattr(service,"emit_event",collector)
 synthesizer=pipeline.load_tts_synthesizer()
 for index in range(20):
  assert service._bind_voice(synthesizer,"af_heart",str(index))=="af_heart"
 assert len(reports)==20
 {assertion}
"""

_FAKE_RECALL = """
import binding_fake_state as state
state.events.append("normal_collection_second")
def test_the_recall_session_runs_on_more_than_one_core():
 state.events.append("second_test")
"""


@pytest.mark.parametrize(
    "fails", [False, True], ids=["pass", "original-assertion-fails"]
)
def test_actual_fake_pytest_preserves_collector_assertion_exit_and_teardown_order(
    tmp_path: Path, fails: bool
) -> None:
    repository = Path(__file__).resolve().parents[3]
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "conftest.py").write_text(_FAKE_CONFTEST)
    first, second = tmp_path / _FIRST, tmp_path / _SECOND
    first.parent.mkdir(parents=True)
    first.write_text(
        _FAKE_BUDGET.format(
            assertion='assert False, "original budget failure"'
            if fails
            else "assert True"
        )
    )
    second.write_text(_FAKE_RECALL)
    script = """
import json,sys
from tests.utils import voice_binding_pytest as instrument
from tests.utils.voice_binding_pytest import observe_pytest_context
source_identity=instrument.source_identity
def guarded_source_identity(filename):
 import binding_fake_state as state
 assert state.events[-1]=="gc_control", "source hash before fixture teardown and postcontrols"
 return source_identity(filename)
instrument.source_identity=guarded_source_identity
def phase(name,call):
 if name!="pytest_window":
  import binding_fake_state as state
  state.events.append(name)
 return call()
code,report=observe_pytest_context(phase)
import binding_fake_state as state
report["fake_events"]=state.events
report["fake_emitter_restored"]=state.service.emit_event is state.originals[4]
print(json.dumps({"code":code,"report":report}))
"""
    environment = dict(os.environ, PYTHONPATH=str(repository))
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    print(completed.stderr)
    payload = json.loads(completed.stdout)
    assert payload["code"] == (1 if fails else 0)
    report = payload["report"]
    assert report["collected_nodeids"] == _NODES
    assert report["pytest_exit"] == payload["code"]
    assert report["diagnostic_errors"] == []
    assert report["before_collection_imports"]["kokoro_onnx"] is False
    assert (
        report["before_collection_imports"]["therapy.integrations.pipecat.pipeline"]
        is False
    )
    assert report["observation"]["operation_counts"] == {
        "prewarm": 1,
        "binding": 20,
        "from_session": 21,
        "get_voice_style": 20,
        "fixed_work": 1,
        "sleep_control": 1,
        "gc_control": 1,
    }
    assert len(report["service_reports"]) == 20
    assert report["fake_emitter_restored"] is True
    events = report["fake_events"]
    assert events[:2] == ["normal_collection_first", "normal_collection_second"]
    assert events.count("collector") == 20
    assert events[-4:] == ["fixture_teardown", "fixed_work", "sleep", "gc_control"]
    assert events.index("second_test") > events.index("fixture_teardown")
    entry = report["target_entry"]
    assert entry["session_already_present"] is False
    assert entry["uses_inference_service"] is False
    assert entry["imports"]["kokoro_onnx"] is True
    assert isinstance(entry["gc_enabled"], bool)
    assert len(entry["gc_threshold"]) == 3
    assert len(entry["gc_count"]) == 3
    assert isinstance(entry["gc_freeze_count"], int)
    assert [r["outcome"] for r in report["pytest_reports"] if r["when"] == "call"] == [
        "failed" if fails else "passed",
        "passed",
    ]
    assert (
        next(
            r
            for r in report["observation"]["records"]
            if r["operation"] == "gc_control"
        )["gc_overlap_ns"]
        > 0
    )


def test_context_arguments_are_exactly_the_original_exclusive_files_and_options() -> (
    None
):
    from tests.scripts.verify_lanes import CONTAINER_EXCLUSIVE_FILES
    from tests.utils.voice_binding_pytest import PYTEST_ARGUMENTS

    assert PYTEST_ARGUMENTS == [
        _FIRST,
        _SECOND,
        "-n",
        "0",
        "--lane=container-exclusive",
        "-p",
        "no:cacheprovider",
        "-p",
        "no:randomly",
        "-rA",
    ]
    assert set(PYTEST_ARGUMENTS[:2]) == CONTAINER_EXCLUSIVE_FILES


def test_context_plan_and_guest_preserve_the_original_environment_without_models(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.scripts import observe_voice_binding

    seen: list[tuple[str, bool, str | None]] = []

    def guest(identity: str, *, pytest_context: bool = False) -> int:
        seen.append(
            (identity, pytest_context, os.environ.get("THERAPY_INFERENCE_PROCESS"))
        )
        return 1

    monkeypatch.delenv("THERAPY_INFERENCE_PROCESS", raising=False)
    monkeypatch.setattr(observe_voice_binding, "execute_guest", guest)
    assert observe_voice_binding.main(["--pytest-context", "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "pytest-context"
    assert plan["phases"] == ["pytest_window", "fixed_work", "sleep", "gc_control"]
    assert seen == []
    assert (
        observe_voice_binding.main(
            ["--execute", "--guest", "--pytest-context", "--identity", "fake"]
        )
        == 1
    )
    assert seen == [("fake", True, None)]


@pytest.mark.parametrize(
    "context_mode", [True, False], ids=["context", "wrong-standalone-vocabulary"]
)
def test_transport_accepts_only_the_explicit_context_phase_vocabulary(
    tmp_path: Path,
    context_mode: bool,
) -> None:
    from tests.scripts.observe_voice_binding import capture_transport

    script = """
import json,sys
print(json.dumps({'kind':'hello','pid':42,'ppid':12,'start_ticks':7,'parent_start_ticks':5,'identity':'fake'}),flush=True)
for phase in ['pytest_window','fixed_work','sleep','gc_control']:
 print(json.dumps({'kind':'ready','phase':phase}),flush=True)
 assert json.loads(sys.stdin.readline())=={'go':phase}
 print(json.dumps({'kind':'closed','phase':phase}),flush=True)
print(json.dumps({'kind':'result','data':{'pytest_exit':1}}),flush=True)
"""
    result = capture_transport(
        [sys.executable, "-u", "-c", script],
        tmp_path,
        timeout_s=5,
        phases=("pytest_window", "fixed_work", "sleep", "gc_control")
        if context_mode
        else ("binding_window", "fixed_work", "sleep", "gc_control"),
    )
    if not context_mode:
        assert result["error"]
        assert result["result"] is None
        assert result["process_reaped"] is True
        return
    assert result["error"] is None
    assert result["result"] == {"pytest_exit": 1}
    assert result["process_reaped"] is True
    assert [w["phase"] for w in result["host_windows"]] == [
        "pytest_window",
        "fixed_work",
        "sleep",
        "gc_control",
    ]


@pytest.mark.parametrize("failure_at", [None, "native", "collector"])
def test_bind_wrapper_forwards_the_body_collector_and_original_result_or_exception_once(
    monkeypatch: pytest.MonkeyPatch, failure_at: str | None
) -> None:
    from types import SimpleNamespace

    from tests.utils.voice_binding_pytest import EXPECTED_NODEIDS, PytestBindingObserver

    calls: list[object] = []
    result, emission_result = object(), object()
    failure = RuntimeError("original failure")

    class Engine:
        @classmethod
        def from_session(cls) -> Any:
            return cls()

        def get_voice_style(self, name: str) -> str:
            return name

    service: Any = ModuleType("therapy.inference.service")
    pipeline: Any = ModuleType("therapy.integrations.pipecat.pipeline")
    kokoro: Any = ModuleType("kokoro_onnx")
    kokoro.Kokoro = Engine
    pipeline._kokoro_session = None
    pipeline._uses_inference_service = lambda: False
    pipeline.load_tts_synthesizer = lambda: result

    def stale_emitter(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("pre-body emitter used")

    service.emit_event = stale_emitter

    def native(synth: object, voice: str, session_id: str) -> object:
        calls.append((synth, voice, session_id))
        if failure_at == "native":
            raise failure
        assert (
            service.emit_event("tts.voice.load", outcome="success") is emission_result
        )
        return result

    service._bind_voice = native
    for module in (service, pipeline, kokoro):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    original_class = inspect.getattr_static(Engine, "from_session")
    callbacks = list(__import__("gc").callbacks)
    plugin = PytestBindingObserver()
    hook = plugin.pytest_runtest_call(
        cast(pytest.Item, SimpleNamespace(nodeid=EXPECTED_NODEIDS[0]))
    )
    next(hook)

    def body_collector(event: str, **fields: Any) -> object:
        calls.append((event, fields))
        if failure_at == "collector":
            raise failure
        return emission_result

    service.emit_event = body_collector
    try:
        if failure_at is None:
            assert service._bind_voice(result, "voice", "session") is result
        else:
            with pytest.raises(RuntimeError, match="original failure") as caught:
                service._bind_voice(result, "voice", "session")
            assert caught.value is failure
        assert service.emit_event is body_collector
        assertion = AssertionError("original test assertion")
        with pytest.raises(
            AssertionError, match="original test assertion"
        ) as caught_assertion:
            hook.throw(assertion)
        assert caught_assertion.value is assertion
    finally:
        hook.close()
    assert service._bind_voice is native
    assert inspect.getattr_static(Engine, "from_session") is original_class
    assert __import__("gc").callbacks == callbacks
    assert len(calls) == (1 if failure_at == "native" else 2)
    assert plugin.observer is not None
    binding = plugin.observer.report()["records"][0]
    assert binding["outcome"] == ("success" if failure_at is None else "error")


def test_missing_collected_vendor_refuses_instrumentation_without_importing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from tests.utils.voice_binding_pytest import EXPECTED_NODEIDS, PytestBindingObserver

    monkeypatch.delitem(sys.modules, "kokoro_onnx", raising=False)
    plugin = PytestBindingObserver()
    hook = plugin.pytest_runtest_call(
        cast(pytest.Item, SimpleNamespace(nodeid=EXPECTED_NODEIDS[0]))
    )
    next(hook)
    hook.close()
    assert "kokoro_onnx" not in sys.modules
    assert plugin.observer is None
    assert plugin.errors


def test_post_control_failure_is_reported_without_replacing_original_pytest_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.utils import voice_binding_pytest as module
    from tests.utils.voice_binding_observer import BindingObserver

    class Engine:
        @classmethod
        def from_session(cls) -> Any:
            return cls()

        def get_voice_style(self, name: str) -> str:
            return name

    plugin = module.PytestBindingObserver()
    plugin.observer = BindingObserver(Engine)
    monkeypatch.setattr(module, "PytestBindingObserver", lambda: plugin)

    def fake_pytest(*_args: Any, **_kwargs: Any) -> int:
        return 1

    def empty_sources() -> dict[str, Any]:
        return {}

    monkeypatch.setattr(module.pytest, "main", fake_pytest)
    monkeypatch.setattr(plugin, "source_report", empty_sources)
    phases: list[str] = []

    def phase(name: str, call: Any) -> Any:
        phases.append(name)
        if name == "fixed_work":
            raise RuntimeError("control failed")
        return call()

    code, report = module.observe_pytest_context(phase)
    assert code == report["pytest_exit"] == 1
    assert phases == ["pytest_window", "fixed_work", "sleep", "gc_control"]
    assert report["diagnostic_errors"] == [
        "fixed_work control unavailable: RuntimeError"
    ]


def test_context_host_default_timeout_and_mode_route_without_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.scripts import observe_voice_binding

    seen: list[tuple[float, bool]] = []

    def host(_root: Path, timeout: float, *, pytest_context: bool = False) -> int:
        seen.append((timeout, pytest_context))
        return 1

    monkeypatch.setattr(observe_voice_binding, "execute_host", host)
    assert observe_voice_binding.main(["--execute", "--pytest-context"]) == 1
    assert seen == [(600.0, True)]


def test_context_host_routes_the_mode_and_protocol_to_one_fake_owned_guest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tests.scripts import launch_context, observe_voice_binding, run_canonical_gate

    steps: list[str] = []

    def launch() -> int:
        steps.append("launch")
        return 0

    def preflight() -> int:
        steps.append("preflight")
        return 0

    def transport(command: list[str], output: Path, **kwargs: Any) -> dict[str, Any]:
        steps.append("guest")
        assert command[-1] == "--pytest-context"
        assert command[command.index("--identity") + 1] == kwargs["identity"]
        assert kwargs["phases"] == (
            "pytest_window",
            "fixed_work",
            "sleep",
            "gc_control",
        )
        assert kwargs["timeout_s"] == 600
        assert output.stat().st_mode & 0o777 == 0o700
        return {"exit": 1, "error": None}

    monkeypatch.setattr(launch_context, "main", launch)
    monkeypatch.setattr(run_canonical_gate.preflight, "main", preflight)
    monkeypatch.setattr(
        run_canonical_gate, "gate_lock_path", lambda: tmp_path / "unit.lock"
    )
    monkeypatch.setattr(observe_voice_binding, "capture_transport", transport)
    assert (
        observe_voice_binding.execute_host(
            tmp_path / "artifacts", 600, pytest_context=True
        )
        == 1
    )
    assert steps == ["launch", "preflight", "guest"]


def test_changed_collection_order_is_explicit_and_no_target_is_instrumented() -> None:
    from types import SimpleNamespace

    from tests.utils.voice_binding_pytest import EXPECTED_NODEIDS, PytestBindingObserver

    plugin = PytestBindingObserver()
    session: Any = SimpleNamespace(
        items=[SimpleNamespace(nodeid=node) for node in reversed(EXPECTED_NODEIDS)]
    )
    plugin.pytest_collection_finish(session)
    hook = plugin.pytest_runtest_call(
        cast(pytest.Item, SimpleNamespace(nodeid=EXPECTED_NODEIDS[0]))
    )
    next(hook)
    hook.close()
    assert plugin.collected_nodeids == list(reversed(EXPECTED_NODEIDS))
    assert plugin.errors == [
        "exclusive collection/order differs from the original two nodes"
    ]
    assert plugin.observer is None
