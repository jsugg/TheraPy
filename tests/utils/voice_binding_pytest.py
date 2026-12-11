"""Observe the current exclusive pytest context without replacing its verdict.

No vendor or product import occurs in this plugin. Only modules present after
ordinary collection can be observed. Source hashing and controls are deferred
until pytest.main returns, including session fixture and plugin teardown.
"""

from __future__ import annotations

import gc
import os
import sys
import time
from collections.abc import Callable, Generator
from contextlib import redirect_stdout
from typing import Any

import pytest

from tests.utils.voice_binding_observer import (
    BindingObserver,
    method_source_identity,
    source_identity,
)

PYTEST_ARGUMENTS = [
    "tests/suites/integration/test_the_per_connection_voice_build_fits_its_budget.py",
    "tests/suites/integration/test_the_recall_session_runs_on_more_than_one_core.py",
    "-n",
    "0",
    "--lane=container-exclusive",
    "-p",
    "no:cacheprovider",
    "-p",
    "no:randomly",
    "-rA",
]
EXPECTED_NODEIDS = [
    PYTEST_ARGUMENTS[0] + "::test_every_per_connection_voice_build_fits_the_budget",
    PYTEST_ARGUMENTS[1] + "::test_the_recall_session_runs_on_more_than_one_core",
]
_IMPORTS = (
    "kokoro_onnx",
    "kokoro_onnx.tokenizer",
    "numpy",
    "numpy.lib._npyio_impl",
    "therapy.integrations.pipecat.pipeline",
    "therapy.inference.service",
)


class PytestBindingObserver:
    def __init__(self) -> None:
        self.before_collection_imports = {
            name: name in sys.modules for name in _IMPORTS
        }
        self.collected_nodeids: list[str] = []
        self.target_entry: dict[str, Any] | None = None
        self.observer: BindingObserver | None = None
        self.service_reports: list[dict[str, Any]] = []
        self.report_overflow = 0
        self.pytest_reports: list[dict[str, Any]] = []
        self.pytest_report_overflow = 0
        self.errors: list[str] = []

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.collected_nodeids = [item.nodeid for item in session.items]
        if self.collected_nodeids != EXPECTED_NODEIDS:
            self.errors.append(
                "exclusive collection/order differs from the original two nodes"
            )

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_call(self, item: pytest.Item) -> Generator[None, Any, Any]:
        if item.nodeid != EXPECTED_NODEIDS[0] or self.errors:
            return (yield)
        # Refuse instrumentation rather than importing anything to make it work.
        try:
            pipeline: Any = sys.modules["therapy.integrations.pipecat.pipeline"]
            service: Any = sys.modules["therapy.inference.service"]
            kokoro: Any = sys.modules["kokoro_onnx"]
            self.target_entry = {
                "imports": {name: name in sys.modules for name in _IMPORTS},
                "session_already_present": pipeline._kokoro_session is not None,
                "uses_inference_service": pipeline._uses_inference_service(),
                "inference_process": os.environ.get("THERAPY_INFERENCE_PROCESS"),
                "test_mode": os.environ.get("THERAPY_TEST_MODE"),
                "inference_socket_present": bool(
                    os.environ.get("THERAPY_INFERENCE_SOCKET")
                ),
                "gc_enabled": gc.isenabled(),
                "gc_threshold": gc.get_threshold(),
                "gc_count": gc.get_count(),
                "gc_freeze_count": gc.get_freeze_count(),
            }
            observer = BindingObserver(kokoro.Kokoro)
            native_prewarm = pipeline.load_tts_synthesizer
            native_bind = service._bind_voice
            observer.__enter__()
        except Exception as error:
            self.errors.append(
                "target instrumentation unavailable: " + type(error).__name__
            )
            return (yield)
        self.observer = observer

        def prewarm(*args: Any, **kwargs: Any) -> Any:
            return observer.measure("prewarm", lambda: native_prewarm(*args, **kwargs))

        def bind(*args: Any, **kwargs: Any) -> Any:
            # The body has now installed its collector. Do not replace that
            # collector before the body or forward to a stale production emitter.
            collector = service.emit_event

            def emit(event: str, *emit_args: Any, **fields: Any) -> Any:
                try:
                    return collector(event, *emit_args, **fields)
                finally:
                    if event == "tts.voice.load":
                        if len(self.service_reports) < 128:
                            self.service_reports.append(
                                {
                                    key: value
                                    for key, value in fields.items()
                                    if isinstance(value, (str, int, float, bool))
                                    or value is None
                                }
                            )
                        else:
                            self.report_overflow += 1

            service.emit_event = emit
            voice = args[1] if len(args) > 1 else kwargs.get("voice")
            try:
                return observer.measure(
                    "binding",
                    lambda: native_bind(*args, **kwargs),
                    voice=voice if isinstance(voice, str) else None,
                )
            finally:
                service.emit_event = collector

        try:
            pipeline.load_tts_synthesizer = prewarm
            service._bind_voice = bind
            return (yield)
        finally:
            pipeline.load_tts_synthesizer = native_prewarm
            service._bind_voice = native_bind
            observer.__exit__(None, None, None)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if len(self.pytest_reports) < 16:
            self.pytest_reports.append(
                {
                    "nodeid": report.nodeid,
                    "when": report.when,
                    "outcome": report.outcome,
                }
            )
        else:
            self.pytest_report_overflow += 1

    def source_report(self) -> dict[str, Any]:
        sources: dict[str, Any] = {}
        for key, module_name in (
            ("kokoro", "kokoro_onnx"),
            ("tokenizer", "kokoro_onnx.tokenizer"),
            ("pipeline", "therapy.integrations.pipecat.pipeline"),
            ("service", "therapy.inference.service"),
        ):
            module = sys.modules.get(module_name)
            filename = getattr(module, "__file__", None)
            sources[key] = (
                source_identity(filename)
                if isinstance(filename, str)
                else {"unavailable": "module/file absent"}
            )
        numpy_io = sys.modules.get("numpy.lib._npyio_impl")
        target = getattr(numpy_io, "NpzFile", None)
        sources["numpy_style"] = (
            method_source_identity(target, "__getitem__")
            if target is not None
            else {"unavailable": "defining module absent"}
        )
        sources["plugin"] = source_identity(__file__)
        sources["observer"] = source_identity(
            sys.modules[BindingObserver.__module__].__file__ or ""
        )
        return sources


def _fixed_work() -> int:
    checksum = 0
    for index in range(250_000):
        checksum = (checksum * 33 + index) & 0xFFFFFFFF
    return checksum


def observe_pytest_context(
    phase: Callable[[str, Callable[[], Any]], Any],
) -> tuple[int, dict[str, Any]]:
    plugin = PytestBindingObserver()
    with redirect_stdout(sys.stderr):
        code = int(
            phase(
                "pytest_window", lambda: pytest.main(PYTEST_ARGUMENTS, plugins=[plugin])
            )
        )
    observer = plugin.observer
    controls: dict[str, Any] = {}

    def control(name: str, operation: str, call: Callable[[], Any]) -> Any:
        try:
            return phase(
                name,
                lambda: (
                    observer.measure(operation, call) if observer is not None else None
                ),
            )
        except Exception as error:
            plugin.errors.append(name + " control unavailable: " + type(error).__name__)
            return None

    if observer is not None:
        # pytest.main has returned after both tests, fixtures and unconfigure.
        with observer:
            controls["fixed_work_checksum"] = control(
                "fixed_work", "fixed_work", _fixed_work
            )
            control("sleep", "sleep_control", lambda: time.sleep(0.05))
            controls["collected_control"] = control(
                "gc_control", "gc_control", gc.collect
            )
    else:
        plugin.errors.append(
            "post-teardown controls unavailable without a target observer"
        )
        for name in ("fixed_work", "sleep", "gc_control"):
            control(name, "unavailable", lambda: None)
    try:
        sources = plugin.source_report()
    except Exception as error:
        sources = {"unavailable": type(error).__name__}
        plugin.errors.append(
            "post-teardown source identity unavailable: " + type(error).__name__
        )
    return code, {
        "mode": "pytest-context",
        "pytest_arguments": list(PYTEST_ARGUMENTS),
        "collected_nodeids": plugin.collected_nodeids,
        "pytest_exit": code,
        "before_collection_imports": plugin.before_collection_imports,
        "target_entry": plugin.target_entry,
        "diagnostic_errors": plugin.errors,
        "observation": observer.report() if observer is not None else None,
        "service_reports": plugin.service_reports,
        "service_report_overflow": plugin.report_overflow,
        "pytest_reports": plugin.pytest_reports,
        "pytest_report_overflow": plugin.pytest_report_overflow,
        "source": sources,
        **controls,
        "limits": [
            "Current instrumented pytest heap/context, never historical replay.",
            "Original assertion, fixtures and pytest exit remain deciding; all-fast is non-reproduction only.",
            "Observer allocations/resource reads can induce GC and perturb timings.",
            "Outer binding GC includes emitter/collector/copy and observer resource-read overhead; it cannot prove overlap with the service's own duration timer.",
            "Service reports retain durations, not the original start/end timestamps.",
            "Inner style/from_session GC overlap is instrumented candidate evidence only.",
            "Host pytest window includes collection and fixture teardown, not individual operation clock proof.",
            "Second exclusive test owns a model subprocess with its own timeout; transport cleanup only owns the guest PID, not arbitrary descendants.",
        ],
    }
