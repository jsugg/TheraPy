"""The session-build observer reports every build, labelled by when it ran."""

from __future__ import annotations

import threading
import types

import pytest

from therapy.observability import inference_loads


class _Session:
    def __init__(self, path_or_bytes: object, *_args: object, **_kwargs: object):
        if path_or_bytes == "broken.onnx":
            raise RuntimeError("cannot read model")
        self.path = path_or_bytes


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = types.ModuleType("fake_onnxruntime")
    module.InferenceSession = _Session  # type: ignore[attr-defined]
    monkeypatch.setattr(inference_loads, "_installed", False)
    monkeypatch.setattr(inference_loads, "_serving", threading.Event())
    return module


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    seen: list[dict[str, object]] = []

    def record(name: str, **fields: object) -> None:
        seen.append({"name": name, **fields})

    monkeypatch.setattr(inference_loads, "emit_event", record)
    return seen


def test_a_build_after_serving_is_reported_as_a_request_path_load(
    runtime: types.ModuleType, events: list[dict[str, object]]
) -> None:
    inference_loads.install_inference_session_observer(runtime)

    runtime.InferenceSession("/models/silero_vad.onnx")
    inference_loads.declare_serving()
    session = runtime.InferenceSession("/models/smart-turn-v3.onnx")

    assert isinstance(session, _Session)
    assert [(e["operation"], e["artifact"], e["outcome"]) for e in events] == [
        ("startup", "silero_vad.onnx", "success"),
        ("connection", "smart-turn-v3.onnx", "success"),
    ]
    assert all(e["name"] == "inference.session.load" for e in events)
    assert all(isinstance(e["duration_ms"], float) for e in events)


def test_a_failed_build_is_still_reported(
    runtime: types.ModuleType, events: list[dict[str, object]]
) -> None:
    inference_loads.install_inference_session_observer(runtime)
    inference_loads.declare_serving()

    with pytest.raises(RuntimeError):
        runtime.InferenceSession("broken.onnx")

    assert [(e["operation"], e["outcome"]) for e in events] == [("connection", "error")]


def test_installing_twice_does_not_report_a_build_twice(
    runtime: types.ModuleType, events: list[dict[str, object]]
) -> None:
    inference_loads.install_inference_session_observer(runtime)
    inference_loads.install_inference_session_observer(runtime)

    runtime.InferenceSession(b"\x00")

    assert [e["artifact"] for e in events] == ["in-memory"]


@pytest.mark.parametrize("broken", [False, True])
def test_provider_reset_reports_the_recreated_session(
    runtime: types.ModuleType,
    events: list[dict[str, object]],
    broken: bool,
) -> None:
    class ResettableSession(_Session):
        def __init__(self, path_or_bytes: object) -> None:
            self._model_path = path_or_bytes
            self._create_inference_session(False)

        def _create_inference_session(self, broken: bool) -> None:
            if broken:
                raise RuntimeError("provider failed")

        def set_providers(self, broken: bool) -> None:
            self._create_inference_session(broken)

    runtime.InferenceSession = ResettableSession  # type: ignore[attr-defined]
    inference_loads.install_inference_session_observer(runtime)
    session = runtime.InferenceSession("/models/reset.onnx")
    inference_loads.declare_serving()
    if broken:
        with pytest.raises(RuntimeError, match="provider failed"):
            session.set_providers(True)
    else:
        session.set_providers(False)
    assert [(e["operation"], e["artifact"], e["outcome"]) for e in events] == [
        ("startup", "reset.onnx", "success"),
        ("connection", "reset.onnx", "error" if broken else "success"),
    ]
