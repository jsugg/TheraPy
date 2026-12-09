"""The sentence-model observer reports every Punkt table load, labelled by when it ran."""

from __future__ import annotations

import threading
import types

import pytest

from therapy.observability import inference_loads


class _Punkt:
    def __init__(self, lang: str = "english") -> None:
        self.load_lang(lang)

    def load_lang(self, lang: str = "english") -> None:
        if lang == "klingon":
            raise LookupError("no punkt_tab for klingon")
        self.lang = lang


@pytest.fixture
def punkt(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = types.ModuleType("fake_punkt")
    module.PunktTokenizer = type("PunktTokenizer", (_Punkt,), {})  # type: ignore[attr-defined]
    monkeypatch.setattr(inference_loads, "_sentence_model_observed", False)
    monkeypatch.setattr(inference_loads, "_serving", threading.Event())
    return module


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    seen: list[dict[str, object]] = []

    def record(name: str, **fields: object) -> None:
        seen.append({"name": name, **fields})

    monkeypatch.setattr(inference_loads, "emit_event", record)
    return seen


def test_a_sentence_model_loaded_after_serving_is_a_request_path_load(
    punkt: types.ModuleType, events: list[dict[str, object]]
) -> None:
    inference_loads.install_sentence_model_observer(punkt)

    punkt.PunktTokenizer("english")
    inference_loads.declare_serving()
    tokenizer = punkt.PunktTokenizer("spanish")

    assert tokenizer.lang == "spanish"
    assert [(e["operation"], e["artifact"], e["outcome"]) for e in events] == [
        ("startup", "punkt_tab/english", "success"),
        ("connection", "punkt_tab/spanish", "success"),
    ]
    assert all(e["name"] == "nlp.sentence_model.load" for e in events)
    assert all(isinstance(e["duration_ms"], float) for e in events)


def test_a_failed_sentence_model_load_is_still_reported(
    punkt: types.ModuleType, events: list[dict[str, object]]
) -> None:
    inference_loads.install_sentence_model_observer(punkt)
    inference_loads.declare_serving()

    with pytest.raises(LookupError):
        punkt.PunktTokenizer("klingon")

    assert [(e["operation"], e["outcome"]) for e in events] == [("connection", "error")]


def test_installing_the_sentence_model_observer_twice_reports_a_load_once(
    punkt: types.ModuleType, events: list[dict[str, object]]
) -> None:
    inference_loads.install_sentence_model_observer(punkt)
    inference_loads.install_sentence_model_observer(punkt)

    punkt.PunktTokenizer()

    assert [e["artifact"] for e in events] == ["punkt_tab/english"]


def test_a_reset_flag_does_not_wrap_an_observed_class_twice(
    punkt: types.ModuleType,
    events: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The class is process-wide: whoever installed first already observes it."""
    inference_loads.install_sentence_model_observer(punkt)
    monkeypatch.setattr(inference_loads, "_sentence_model_observed", False)
    inference_loads.install_sentence_model_observer(punkt)

    punkt.PunktTokenizer()

    assert [e["artifact"] for e in events] == ["punkt_tab/english"]
