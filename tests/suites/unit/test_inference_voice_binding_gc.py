"""Durable binding GC evidence with fake synthesizers, never model loads."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from therapy.inference import service

_REAL_GC_CASE = r"""
import gc,io,json,logging,sys,threading
sys.path[:0] = _PATH_
from therapy.inference import service
from therapy.observability import gc_pauses
from therapy.observability.logging import BroadJsonFormatter,broad_logger
case = _CASE_
assert not gc_pauses._installed, "fresh interpreter unexpectedly has the GC observer"
assert not any(c is gc_pauses._on_collection for c in gc.callbacks)
was_enabled=gc.isenabled()
gc.disable()
state_before=(gc.isenabled(),gc.get_threshold(),gc.get_freeze_count())
foreign_events=[]
def foreign(phase,info):
 if phase=="stop":foreign_events.append(threading.get_ident())
gc.callbacks.append(foreign)
stream=io.StringIO()
handler=logging.StreamHandler(stream);handler.setFormatter(BroadJsonFormatter())
logger=broad_logger();logger.handlers=[handler];logger.propagate=False;logger.setLevel(logging.INFO)
original_emit=service.emit_event
records=[]
emitter_gc=[]
other_gc=[]
native_gc=[]
registered_at_native=[]
sentinel=object();failure=RuntimeError("native binding failure")
phase_mode=case
session_id="00000000-0000-0000-0000-000000000001"
calls=[]
class Synthesizer:
 voices_artifact="fake-voices.bin"
 def bind(self,voice):
  calls.append(voice)
  registered_at_native.append(any(c is gc_pauses._on_collection for c in gc.callbacks))
  before=gc_pauses.thread_gc_ms()
  if phase_mode in ("inside","failure","formatted"):gc.collect()
  if phase_mode=="other-thread":
   def collect_other():
    begun=gc_pauses.thread_gc_ms();gc.collect();other_gc.append(gc_pauses.thread_gc_ms()-begun)
   worker=threading.Thread(target=collect_other);worker.start();worker.join(5)
   assert not worker.is_alive()
  native_gc.append(gc_pauses.thread_gc_ms()-before)
  if phase_mode=="failure":raise failure
  return sentinel
synthesizer=Synthesizer()
def collector(event,**fields):
 records.append((event,fields))
 if phase_mode=="emitter":
  begun=gc_pauses.thread_gc_ms();gc.collect();emitter_gc.append(gc_pauses.thread_gc_ms()-begun)
service.emit_event=original_emit if case=="formatted" else collector
prior_gc=None
if case=="prior":
 gc_pauses.install_gc_pause_observer()
 begun=gc_pauses.thread_gc_ms();gc.collect();prior_gc=gc_pauses.thread_gc_ms()-begun
caught_identity=False
try:
 result=service._bind_voice(synthesizer,"af_heart",session_id)
 assert result is sentinel
except RuntimeError as caught:
 assert case=="failure"
 assert caught is failure
 caught_identity=True
assert calls==["af_heart"], "native binding was not called exactly once"
if case=="formatted":
 fields=json.loads(stream.getvalue().splitlines()[-1])
 assert fields["event.name"]=="tts.voice.load"
else:
 assert len(records)==1 and records[0][0]=="tts.voice.load"
 fields=records[0][1]
assert "gc_ms" in fields, "actual inference tts.voice.load event lacks gc_ms"
assert registered_at_native==[True], "direct binding did not register the GC observer before native work"
assert fields["outcome"]==("error" if case=="failure" else "success")
assert fields["component"]=="inference" and fields["operation"]=="connection"
assert fields["artifact"]=="fake-voices.bin" and fields["session_id"]==session_id
assert fields["duration_ms"]>=0 and fields["cpu_ms"]>=0
if case in ("inside","failure","formatted"):
 assert fields["gc_ms"]>0, "a real same-thread collection was missing from the binding event"
 assert native_gc[0]>0
else:
 assert fields["gc_ms"]==0, "GC outside the binding window was charged to the event"
if case=="prior":assert prior_gc>0
if case=="emitter":assert emitter_gc[0]>0
if case=="other-thread":assert other_gc[0]>0 and native_gc==[0]
assert foreign_events, "positive real-GC witness did not run"
assert gc_pauses._installed
assert sum(c is gc_pauses._on_collection for c in gc.callbacks)==1
assert any(c is foreign for c in gc.callbacks), "foreign callback was disturbed"
# A second direct bind uses the same installed callback, with no extra collection.
phase_mode="plain";service.emit_event=collector
assert service._bind_voice(synthesizer,"second",None) is sentinel
assert calls==["af_heart","second"]
assert sum(c is gc_pauses._on_collection for c in gc.callbacks)==1
assert records[-1][1]["gc_ms"]==0
assert (gc.isenabled(),gc.get_threshold(),gc.get_freeze_count())==state_before
print(json.dumps({"case":case,"first_fields":fields,"prior_gc":prior_gc,"emitter_gc":emitter_gc,"other_gc":other_gc,"native_gc":native_gc,"registered_at_native":registered_at_native,"hook_count":1,"native_calls":len(calls),"exception_identity":caught_identity,"foreign_witness_count":len(foreign_events),"gc_state_unchanged":True}))
# This isolated interpreter owns its registration. Exit disposes it without
# resetting global installation flags or removing callbacks in parent pytest.
if was_enabled:gc.enable()
"""


@pytest.mark.parametrize(
    "case", ["inside", "prior", "emitter", "other-thread", "failure", "formatted"]
)
def test_binding_gc_event_uses_real_thread_gc_and_excludes_outside_collections(
    case: str,
) -> None:
    script = _REAL_GC_CASE.replace("_PATH_", repr(sys.path)).replace(
        "_CASE_", repr(case)
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = cast(dict[str, Any], json.loads(completed.stdout))
    print(json.dumps(payload, sort_keys=True))
    assert payload["native_calls"] == 2
    assert payload["hook_count"] == 1
    assert payload["gc_state_unchanged"] is True
    assert payload["exception_identity"] is (case == "failure")


def test_binding_snapshots_end_before_the_actual_collector_and_preserve_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    records: list[tuple[str, dict[str, Any]]] = []
    result = object()

    def install() -> None:
        calls.append("install")

    def clock(label: str, values: list[float]) -> Callable[[], float]:
        def read() -> float:
            calls.append(label)
            return values.pop(0)

        return read

    class Synthesizer:
        voices_artifact = "fake.bin"

        def bind(self, voice: str) -> object:
            assert voice == "voice"
            calls.append("native")
            return result

    def emit(event: str, **fields: Any) -> None:
        calls.append("emit")
        records.append((event, fields))

    monkeypatch.setattr(service, "install_gc_pause_observer", install, raising=False)
    monkeypatch.setattr(
        service, "thread_gc_ms", clock("gc", [10.0, 17.0]), raising=False
    )
    monkeypatch.setattr(
        service,
        "time",
        SimpleNamespace(
            perf_counter=clock("wall", [1.0, 1.25]),
            thread_time=clock("cpu", [2.0, 2.125]),
        ),
    )
    monkeypatch.setattr(service, "emit_event", emit)
    assert (
        service._bind_voice(  # pyright: ignore[reportPrivateUsage]
            cast(service.Synthesizer, Synthesizer()), "voice", "session"
        )
        is result
    )
    assert calls == [
        "install",
        "wall",
        "cpu",
        "gc",
        "native",
        "gc",
        "wall",
        "cpu",
        "emit",
    ]
    assert records == [
        (
            "tts.voice.load",
            dict(
                component="inference",
                operation="connection",
                outcome="success",
                duration_ms=250.0,
                cpu_ms=125.0,
                gc_ms=7.0,
                artifact="fake.bin",
                session_id="session",
            ),
        )
    ]


def test_production_startup_registers_gc_before_model_hooks_and_prewarm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def mark(name: str) -> Callable[[], None]:
        def called() -> None:
            calls.append(name)

        return called

    monkeypatch.setattr(service, "install_gc_pause_observer", mark("gc"), raising=False)
    monkeypatch.setattr(
        service, "install_inference_session_observer", mark("onnx-hook")
    )
    monkeypatch.setattr(
        service, "install_sentence_model_observer", mark("sentence-hook")
    )
    monkeypatch.setattr(service, "_load_synthesizer", mark("tts-prewarm"))
    monkeypatch.setattr(service, "_build_embedder", mark("recall-prewarm"))
    monkeypatch.setattr(service, "_load_decoder", mark("stt-prewarm"))

    def announce(**_fields: Any) -> None:
        pass

    monkeypatch.setattr(service, "announce_serving", announce)
    inference = service.InferenceService(tmp_path / "unused.sock")
    asyncio.run(inference._load())  # pyright: ignore[reportPrivateUsage]
    assert calls == [
        "gc",
        "onnx-hook",
        "sentence-hook",
        "tts-prewarm",
        "recall-prewarm",
        "stt-prewarm",
    ]


@pytest.mark.parametrize("entry", ["direct-binding", "startup"])
def test_registration_failure_propagates_before_native_work_or_a_false_zero_event(
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
) -> None:
    calls: list[str] = []
    failure = RuntimeError("observer registration failed")

    def install() -> None:
        raise failure

    class Synthesizer:
        voices_artifact = "fake.bin"

        def bind(self, voice: str) -> object:
            calls.append("native")
            return object()

    def emit(*_args: Any, **_fields: Any) -> None:
        calls.append("event")

    def model_hook() -> None:
        calls.append("model-hook")

    monkeypatch.setattr(service, "install_gc_pause_observer", install, raising=False)
    monkeypatch.setattr(service, "emit_event", emit)
    monkeypatch.setattr(service, "install_inference_session_observer", model_hook)
    monkeypatch.setattr(service, "install_sentence_model_observer", model_hook)

    def invoke() -> None:
        if entry == "direct-binding":
            service._bind_voice(cast(service.Synthesizer, Synthesizer()), "voice", None)  # pyright: ignore[reportPrivateUsage]
        else:
            service._observe_model_builds()  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(RuntimeError, match="observer registration failed") as caught:
        invoke()
    assert caught.value is failure
    assert calls == []
