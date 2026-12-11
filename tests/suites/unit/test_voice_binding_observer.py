"""Diagnostic forwarding and transport controls. No model loads or probe runs."""

from __future__ import annotations

import gc
import inspect
import json
import sys
import threading
import weakref
from pathlib import Path
from typing import Any

import pytest


def test_native_binding_descriptors_forward_once_and_restore_even_on_failure() -> None:
    from tests.utils.voice_binding_observer import BindingObserver

    calls: list[object] = []
    sentinel = object()
    failure = RuntimeError("native style failure")

    class Engine:
        @classmethod
        def from_session(cls, session: object, *, label: str) -> Any:
            calls.append((cls, session, label))
            return cls()

        def get_voice_style(self, name: str) -> object:
            calls.append((self, name))
            if name == "bad":
                raise failure
            return sentinel

    class Child(Engine):
        pass

    original_class = inspect.getattr_static(Engine, "from_session")
    original_style = inspect.getattr_static(Engine, "get_voice_style")
    observer = BindingObserver(Engine)
    with observer:
        instance = Child.from_session(sentinel, label="original keyword")
        assert isinstance(instance, Child)
        assert instance.get_voice_style("af_heart") is sentinel
        with pytest.raises(RuntimeError) as caught:
            instance.get_voice_style("bad")
        assert caught.value is failure
    assert inspect.getattr_static(Engine, "from_session") is original_class
    assert inspect.getattr_static(Engine, "get_voice_style") is original_style
    assert calls == [
        (Child, sentinel, "original keyword"),
        (instance, "af_heart"),
        (instance, "bad"),
    ]
    report = observer.report()
    assert [r["operation"] for r in report["records"]] == [
        "from_session",
        "get_voice_style",
        "get_voice_style",
    ]
    assert [r["voice"] for r in report["records"]] == [None, "af_heart", "bad"]
    assert report["records"][-1]["exception_type"] == "RuntimeError"
    assert report["records"][-1]["outcome"] == "error"


def test_observer_restores_inherited_descriptors_without_leaving_local_overrides() -> (
    None
):
    from tests.utils.voice_binding_observer import BindingObserver

    class Engine:
        @classmethod
        def from_session(cls) -> Any:
            return cls()

        def get_voice_style(self, name: str) -> str:
            return name

    class Child(Engine):
        pass

    with BindingObserver(Child):
        assert Child.from_session().get_voice_style("voice") == "voice"
    assert "from_session" not in vars(Child)
    assert "get_voice_style" not in vars(Child)


def test_bounded_records_do_not_drop_native_calls_and_keep_overflow_explicit() -> None:
    from tests.utils.voice_binding_observer import BindingObserver

    calls: list[str] = []

    class Engine:
        @classmethod
        def from_session(cls) -> Any:
            return cls()

        def get_voice_style(self, name: str) -> str:
            calls.append(name)
            return name

    observer = BindingObserver(Engine, limit=2)
    with observer:
        for name in ("one", "two", "three", "four"):
            assert Engine().get_voice_style(name) == name
    report = observer.report()
    assert calls == ["one", "two", "three", "four"]
    assert len(report["records"]) == 2
    assert report["overflow"] == 2
    assert report["operation_counts"]["get_voice_style"] == 4


def test_gc_overlap_has_real_positive_and_zero_controls_and_preserves_other_callbacks() -> (
    None
):
    from tests.utils.voice_binding_observer import BindingObserver

    class Engine:
        @classmethod
        def from_session(cls) -> Any:
            return cls()

        def get_voice_style(self, name: str) -> str:
            if name == "collect":
                gc.collect()
            return name

    foreign_events: list[str] = []

    def foreign(phase: str, _info: dict[str, int]) -> None:
        foreign_events.append(phase)

    was_enabled = gc.isenabled()
    gc.disable()
    gc.callbacks.append(foreign)
    observer = BindingObserver(Engine)

    def measured_then_fail() -> None:
        with observer:
            Engine().get_voice_style("no-gc")
            Engine().get_voice_style("collect")
            raise RuntimeError("outside native")

    try:
        with pytest.raises(RuntimeError, match="outside native"):
            measured_then_fail()
        assert foreign in gc.callbacks
        assert observer.gc_callback not in gc.callbacks
    finally:
        gc.callbacks.remove(foreign)
        if was_enabled:
            gc.enable()
    records = observer.report()["records"]
    assert foreign_events == ["start", "stop"]
    assert records[0]["gc_overlap_ns"] == 0
    assert records[1]["gc_overlap_ns"] > 0
    assert records[1]["gc_events"] >= 1


def test_gc_disposal_uses_identity_even_when_a_foreign_callback_compares_equal() -> (
    None
):
    from tests.utils.voice_binding_observer import BindingObserver

    class Engine:
        @classmethod
        def from_session(cls) -> Any:
            return cls()

        def get_voice_style(self, name: str) -> str:
            return name

    class EqualCallback:
        def __call__(self, _phase: str, _info: dict[str, int]) -> None:
            return None

        def __eq__(self, _other: object) -> bool:
            return True

    foreign = EqualCallback()
    gc.callbacks.append(foreign)
    observer = BindingObserver(Engine)
    try:
        with observer:
            Engine().get_voice_style("voice")
        assert any(callback is foreign for callback in gc.callbacks)
        assert not any(callback is observer.gc_callback for callback in gc.callbacks)
    finally:
        gc.callbacks[:] = [
            callback
            for callback in gc.callbacks
            if callback is not foreign and callback is not observer.gc_callback
        ]


def test_resource_counter_reads_keep_missing_and_malformed_values_unavailable(
    tmp_path: Path,
) -> None:
    from tests.utils.voice_binding_observer import snapshot_resources

    entry = tmp_path / "42" / "task" / "43"
    entry.mkdir(parents=True)
    # Same stat parser as marker_processes, including ')' in the task name.
    (entry / "stat").write_text("43 (a task (name)) S 42 " + "0 " * 9 + "7 8 0 0\n")
    (entry / "schedstat").write_text("1000 2000 3\n")
    sample = snapshot_resources(proc=tmp_path, pid=42, tid=43)
    assert sample["task_cpu_ticks"] == 15
    assert sample["task_runtime_ns"] == 1000
    assert sample["task_runqueue_ns"] == 2000
    assert sample["task_slices"] == 3
    assert sample["units"]["task_cpu_ticks"] == "kernel ticks"
    assert sample["clock_ticks_per_second"] > 0
    (entry / "stat").write_text("broken")
    (entry / "schedstat").unlink()
    missing = snapshot_resources(proc=tmp_path, pid=42, tid=43)
    assert missing["task_cpu_ticks"] is None
    assert missing["task_runtime_ns"] is None
    assert missing["unavailable"]["task_cpu_ticks"]
    assert missing["unavailable"]["schedstat"]


def test_missing_resource_deltas_are_not_coerced_to_zero() -> None:
    from tests.utils.voice_binding_observer import resource_delta

    assert (
        resource_delta({"task_cpu_ticks": None}, {"task_cpu_ticks": 5})[
            "task_cpu_ticks"
        ]
        is None
    )
    assert (
        resource_delta({"task_cpu_ticks": 7}, {"task_cpu_ticks": 5})["task_cpu_ticks"]
        == -2
    )


def test_discarded_binding_results_are_not_kept_alive_by_the_observer() -> None:
    from tests.utils.voice_binding_observer import BindingObserver

    references: list[weakref.ReferenceType[Any]] = []

    class Engine:
        @classmethod
        def from_session(cls) -> Any:
            value = cls()
            references.append(weakref.ref(value))
            return value

        def get_voice_style(self, name: str) -> str:
            return name

    observer = BindingObserver(Engine)
    with observer:
        for _ in range(3):
            observer.measure("binding", Engine.from_session, voice="voice")
    assert all(reference() is None for reference in references)
    by_sequence = sorted(observer.report()["records"], key=lambda r: r["sequence"])
    assert [r["operation"] for r in by_sequence] == ["binding", "from_session"] * 3


def test_a_failed_resource_snapshot_does_not_replace_native_results_or_exceptions() -> (
    None
):
    from tests.utils.voice_binding_observer import BindingObserver

    class Engine:
        @classmethod
        def from_session(cls) -> Any:
            return cls()

        def get_voice_style(self, name: str) -> str:
            return name

    def unavailable() -> dict[str, Any]:
        raise OSError("counter unavailable")

    failure = RuntimeError("native failed")

    def fails() -> None:
        raise failure

    observer = BindingObserver(Engine, resources=unavailable)
    with observer:
        assert Engine().get_voice_style("voice") == "voice"
        with pytest.raises(RuntimeError, match="native failed") as caught:
            observer.measure("error", fails)
        assert caught.value is failure
    assert all(
        r["resource_before"]["unavailable"] == {"snapshot": "OSError"}
        for r in observer.report()["records"]
    )


def test_gc_overlap_is_charged_only_to_the_native_thread_that_collected() -> None:
    from tests.utils.voice_binding_observer import BindingObserver

    class Engine:
        @classmethod
        def from_session(cls) -> Any:
            return cls()

        def get_voice_style(self, name: str) -> str:
            return name

    observer = BindingObserver(Engine)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        with observer:

            def other_thread() -> None:
                observer.measure("other_gc", gc.collect)

            thread = threading.Thread(target=other_thread)
            thread.start()
            thread.join(5)
            assert not thread.is_alive()
            Engine().get_voice_style("main")
    finally:
        if was_enabled:
            gc.enable()
    records = observer.report()["records"]
    other = next(r for r in records if r["operation"] == "other_gc")
    main = next(r for r in records if r["operation"] == "get_voice_style")
    assert other["tid"] != main["tid"]
    assert other["gc_overlap_ns"] > 0
    assert main["gc_overlap_ns"] == 0


def test_thread_rusage_unavailability_is_reported_without_fake_cpu_zero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from tests.utils import voice_binding_observer

    monkeypatch.setattr(voice_binding_observer, "resource", SimpleNamespace())
    sample = voice_binding_observer.snapshot_resources(proc=tmp_path)
    assert sample["rusage_user_s"] is None
    assert sample["rusage_system_s"] is None
    assert sample["unavailable"]["rusage_thread"] == "AttributeError"


def test_fake_guest_timeout_and_partial_window_keep_evidence_without_signalling(
    tmp_path: Path,
) -> None:
    from tests.scripts.observe_voice_binding import capture_transport

    script = """
import json,sys
print(json.dumps({'kind':'hello','pid':123,'start_ticks':7,'identity':'fake','ppid':12,'parent_start_ticks':5}),flush=True)
print(json.dumps({'kind':'ready','phase':'binding_window'}),flush=True)
sys.stdin.readline()
print(json.dumps({'kind':'closed','phase':'binding_window'}),flush=True)
sys.stdin.readline()
"""
    stopped: list[dict[str, Any]] = []

    def no_signal(record: dict[str, Any]) -> dict[str, Any]:
        stopped.append(record)
        return {"status": "unexpected signal request"}

    result = capture_transport(
        [sys.executable, "-u", "-c", script],
        tmp_path,
        timeout_s=0.2,
        stop_owned=no_signal,
    )
    assert "deadline" in result["error"]
    assert result["result"] is None
    assert len(result["host_windows"]) == 1
    assert result["process_reaped"] is True
    assert stopped == []


@pytest.mark.parametrize("launch_exit", [0, 2], ids=["allowed", "blocked"])
def test_host_execution_guard_order_and_private_artifacts_with_no_real_preflight(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    launch_exit: int,
) -> None:
    from tests.scripts import launch_context, observe_voice_binding, run_canonical_gate

    steps: list[str] = []

    def launch() -> int:
        steps.append("launch")
        return launch_exit

    def preflight() -> int:
        steps.append("preflight")
        return 0

    def fake_transport(
        command: list[str], output: Path, **_kwargs: Any
    ) -> dict[str, Any]:
        steps.append("guest")
        assert (output.stat().st_mode & 0o777) == 0o700
        assert command[:5] == ["docker", "compose", "exec", "-T", "therapy"]
        return {"exit": 0, "error": None}

    monkeypatch.setattr(launch_context, "main", launch)
    monkeypatch.setattr(run_canonical_gate.preflight, "main", preflight)
    monkeypatch.setattr(
        run_canonical_gate, "gate_lock_path", lambda: tmp_path / "unit.lock"
    )
    monkeypatch.setattr(observe_voice_binding, "capture_transport", fake_transport)
    assert observe_voice_binding.execute_host(tmp_path / "artifacts", 5) == launch_exit
    assert steps == (
        ["launch", "preflight", "guest"] if launch_exit == 0 else ["launch"]
    )


def test_script_help_and_plan_never_import_models_or_launch_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.scripts import observe_voice_binding

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("plan/help launched execution")

    monkeypatch.setattr(observe_voice_binding, "execute_host", forbidden)
    assert observe_voice_binding.main(["--plan", "--output-root", str(tmp_path)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["binding_count"] == 20
    assert plan["executes"] is False
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(SystemExit) as ended:
        observe_voice_binding.main(["--help"])
    assert ended.value.code == 0


def test_guest_main_sets_inference_process_flag_before_the_guest_can_import_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    from tests.scripts import observe_voice_binding

    seen: list[tuple[str, str | None]] = []

    def fake_guest(identity: str) -> int:
        seen.append((identity, os.environ.get("THERAPY_INFERENCE_PROCESS")))
        return 0

    monkeypatch.delenv("THERAPY_INFERENCE_PROCESS", raising=False)
    monkeypatch.setattr(observe_voice_binding, "execute_guest", fake_guest)
    assert (
        observe_voice_binding.main(["--execute", "--guest", "--identity", "fake-token"])
        == 0
    )
    assert seen == [("fake-token", "1")]
    assert "THERAPY_INFERENCE_PROCESS" not in os.environ


def test_readable_but_unsafe_guest_lineage_is_rejected_before_any_model_import(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import builtins
    from types import SimpleNamespace

    from tests.scripts import observe_voice_binding

    stat_reads: list[str] = []
    model_imports: list[str] = []
    original_import = builtins.__import__

    def stat_fields(path: Path) -> list[str]:
        stat_reads.append(str(path))
        return ["7"] * 20

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith(("numpy", "kokoro_onnx", "therapy")):
            model_imports.append(name)
            raise AssertionError("unsafe lineage reached model imports")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(
        observe_voice_binding,
        "os",
        SimpleNamespace(getpid=lambda: 42, getppid=lambda: 1),
    )
    monkeypatch.setattr(observe_voice_binding, "_stat_fields", stat_fields)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert observe_voice_binding.execute_guest("fake-token") == 2
    record = json.loads(capsys.readouterr().out)
    assert record["kind"] == "setup_error"
    assert record["ppid"] == 1
    assert stat_reads == ["/proc/42", "/proc/1"]
    assert model_imports == []


def test_fake_guest_handshake_brackets_windows_and_writes_only_after_closure(
    tmp_path: Path,
) -> None:
    from tests.scripts.observe_voice_binding import capture_transport

    script = """
import json,sys
print(json.dumps({'kind':'hello','pid':123,'start_ticks':7,'identity':'fake','ppid':12,'parent_start_ticks':5}),flush=True)
for phase in ['binding_window','fixed_work','sleep','gc_control']:
 print(json.dumps({'kind':'ready','phase':phase}),flush=True)
 command=json.loads(sys.stdin.readline())
 if command != {'go':phase}: raise RuntimeError(command)
 print(json.dumps({'kind':'closed','phase':phase}),flush=True)
print(json.dumps({'kind':'result','data':{'fake':True}}),flush=True)
"""
    result = capture_transport(
        [sys.executable, "-u", "-c", script], tmp_path, timeout_s=5.0
    )
    assert result["exit"] == 0
    assert result["result"] == {"fake": True}
    assert [r["phase"] for r in result["host_windows"]] == [
        "binding_window",
        "fixed_work",
        "sleep",
        "gc_control",
    ]
    assert all(r["start_ns"] <= r["end_ns"] for r in result["host_windows"])
    assert result["process_reaped"] is True


@pytest.mark.parametrize(
    "line", ["not json", '{"kind":"hello","pid":1}', '{"kind":"ready","phase":"sleep"}']
)
def test_partial_or_malformed_guest_protocol_is_retained_and_child_reaped(
    tmp_path: Path, line: str
) -> None:
    from tests.scripts.observe_voice_binding import capture_transport

    script = f"import sys;print({line!r},flush=True);sys.stdin.readline()"
    result = capture_transport(
        [sys.executable, "-u", "-c", script], tmp_path, timeout_s=0.5
    )
    assert result["error"]
    assert result["result"] is None
    assert result["process_reaped"] is True


@pytest.mark.parametrize(
    "change",
    [
        "pid-one",
        "pid-missing",
        "reused-pid",
        "wrong-token",
        "foreign-command",
        "wrong-parent",
    ],
)
def test_guest_cleanup_verification_refuses_foreign_or_incomplete_identity(
    tmp_path: Path, change: str
) -> None:
    from tests.scripts.observe_voice_binding import verify_guest_identity

    identity = {
        "pid": 42,
        "ppid": 12,
        "start_ticks": 70,
        "parent_start_ticks": 50,
        "identity": "token",
    }
    for pid, ppid, ticks in [(42, 12, 70), (12, 1, 50)]:
        entry = tmp_path / str(pid)
        entry.mkdir()
        fields = ["S", str(ppid), *("0" for _ in range(17)), str(ticks)]
        (entry / "stat").write_text(f"{pid} (python) " + " ".join(fields))
    command = [
        "python",
        "/app/tests/scripts/observe_voice_binding.py",
        "--execute",
        "--guest",
        "--identity",
        "token",
    ]
    (tmp_path / "42" / "cmdline").write_bytes("\0".join(command).encode() + b"\0")
    assert verify_guest_identity(identity, proc=tmp_path) == 42
    match change:
        case "pid-one":
            identity["pid"] = 1
        case "pid-missing":
            identity.pop("pid")
        case "reused-pid":
            identity["start_ticks"] = 71
        case "wrong-token":
            identity["identity"] = "other"
        case "foreign-command":
            (tmp_path / "42" / "cmdline").write_bytes(b"python\0foreign.py\0")
        case "wrong-parent":
            identity["ppid"] = 13
        case _:
            raise ValueError(change)
    with pytest.raises(ValueError, match="guest"):
        verify_guest_identity(identity, proc=tmp_path)


@pytest.mark.parametrize(
    "case", ["valid", "rejected", "target-exited", "pid-one", "no-pidfd"]
)
def test_cleanup_pins_identity_before_verifying_and_never_signals_a_reused_pid(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    from types import SimpleNamespace

    from tests.scripts import observe_voice_binding

    events: list[str] = []

    def open_pidfd(pid: int, _flags: int) -> int:
        events.append(f"open:{pid}")
        return 77

    def verify(_record: dict[str, Any], **_kwargs: Any) -> int:
        events.append("verify")
        if case == "rejected":
            raise ValueError("guest identity changed")
        return 42

    def send(fd: int, _signal: int, _info: object, _flags: int) -> None:
        events.append(f"pidfd-signal:{fd}")
        if case == "target-exited":
            raise ProcessLookupError(
                "original process exited; reused PID is not signalled"
            )

    def close(fd: int) -> None:
        events.append(f"close:{fd}")

    monkeypatch.setattr(
        observe_voice_binding,
        "os",
        SimpleNamespace(
            pidfd_open=None if case == "no-pidfd" else open_pidfd, close=close
        ),
    )
    monkeypatch.setattr(
        observe_voice_binding,
        "signal",
        SimpleNamespace(pidfd_send_signal=send, SIGTERM=15),
    )
    monkeypatch.setattr(observe_voice_binding, "verify_guest_identity", verify)
    record = {"pid": 1 if case == "pid-one" else 42}
    if case == "valid":
        assert observe_voice_binding.stop_verified_guest(record) == 42
        assert events == ["open:42", "verify", "pidfd-signal:77", "close:77"]
    else:
        error = (
            ProcessLookupError
            if case == "target-exited"
            else RuntimeError
            if case == "no-pidfd"
            else ValueError
        )
        with pytest.raises(error):
            observe_voice_binding.stop_verified_guest(record)
        assert events == (
            []
            if case in {"pid-one", "no-pidfd"}
            else [
                "open:42",
                "verify",
                *(["pidfd-signal:77"] if case == "target-exited" else []),
                "close:77",
            ]
        )
