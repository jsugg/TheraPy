"""The inference service builds every ONNX session before Whisper, off its loop.

Measured in the container (VERIFICATION "AC-4 RCA"): once CTranslate2 has
loaded a Whisper model, an ONNX session built afterwards in the same process
runs its intra-op threads on a single core — the same Kokoro synthesis took
14.9 s on 1.0 core instead of 4.0 s on 3.7 — while the order does not change
Whisper's own speed. So the order of the builds is load-bearing: Kokoro, then
the recall model (C2 S1, also ONNX), then Whisper. The cores the recall session
really gets are measured in
`tests/suites/integration/test_the_recall_session_runs_on_more_than_one_core.py`.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import cast

import pytest

from therapy.inference import service as inference_service

pytestmark = pytest.mark.unit

#: A test holds a load open with this; only a mutant ever waits it out.
_LOAD_HELD_AT_MOST_S = 2.0


def test_the_synthesis_session_is_built_before_the_speech_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mutation: build the recall model after Whisper -> order differs -> RED."""
    built: list[str] = []

    def decode(audio: bytes, no_speech: float, language: str | None) -> None:
        del audio, no_speech, language

    def load_decoder() -> object:
        built.append("stt")
        return decode

    def load_synthesizer() -> object:
        built.append("tts")
        return object()

    def build_embedder() -> object:
        built.append("recall")
        return object()

    monkeypatch.setattr(inference_service, "_observe_model_builds", lambda: None)
    monkeypatch.setattr(inference_service, "_load_decoder", load_decoder)
    monkeypatch.setattr(inference_service, "_load_synthesizer", load_synthesizer)
    monkeypatch.setattr(inference_service, "_build_embedder", build_embedder)

    def announce(**fields: object) -> None:
        del fields

    monkeypatch.setattr(inference_service, "announce_serving", announce)

    service = inference_service.InferenceService(tmp_path / "s.sock")
    asyncio.run(service._load())  # pyright: ignore[reportPrivateUsage]

    print(f"[load-order] built={built}")
    assert built == ["tts", "recall", "stt"]


class _Connection:
    """What `hello` is answered through, kept so a test can read the answer."""

    def __init__(self) -> None:
        self.sent: list[dict[str, object]] = []

    async def send(self, header: dict[str, object]) -> None:
        self.sent.append(header)


def test_whisper_loads_once_off_the_serving_loop_before_the_service_says_it_is_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Main warms no speech model any more: this process owns the first one.

    A cold load on this loop answers nobody for seconds, and a `hello` saying warm
    ahead of it sends the first turn into the load. Mutations: load on the loop ->
    `load_threads` names it -> RED; settle `stt` first -> warm during the load -> RED.
    """
    load_threads: list[int] = []
    loading = threading.Event()
    finish = threading.Event()

    def decode(audio: bytes, no_speech: float, language: str | None) -> None:
        del audio, no_speech, language

    def load_decoder() -> object:
        load_threads.append(threading.get_ident())
        loading.set()
        finish.wait(_LOAD_HELD_AT_MOST_S)
        return decode

    def announce(**fields: object) -> None:
        del fields

    monkeypatch.setattr(inference_service, "_observe_model_builds", lambda: None)
    monkeypatch.setattr(inference_service, "_load_decoder", load_decoder)
    monkeypatch.setattr(inference_service, "_load_synthesizer", object)
    monkeypatch.setattr(inference_service, "_build_embedder", object)
    monkeypatch.setattr(inference_service, "announce_serving", announce)

    async def scenario() -> tuple[int, object, object]:
        service = inference_service.InferenceService(tmp_path / "s.sock")
        connection = _Connection()
        load = asyncio.create_task(service._load())  # pyright: ignore[reportPrivateUsage]
        await asyncio.to_thread(loading.wait, _LOAD_HELD_AT_MOST_S)
        await service._hello(  # pyright: ignore[reportPrivateUsage]
            cast("inference_service._Connection", connection)  # pyright: ignore[reportPrivateUsage]
        )
        finish.set()
        await load
        await service._hello(  # pyright: ignore[reportPrivateUsage]
            cast("inference_service._Connection", connection)  # pyright: ignore[reportPrivateUsage]
        )
        during, after = connection.sent
        return threading.get_ident(), during["warm"], after["warm"]

    loop_thread, warm_during_the_load, warm_after_it = asyncio.run(scenario())

    print(f"[whisper] threads={load_threads} loop={loop_thread}")
    assert len(load_threads) == 1, "the speech model was loaded more than once"
    assert loop_thread not in load_threads, "Whisper was loaded on the serving loop"
    assert warm_during_the_load is False, "warm before the speech model was loaded"
    assert warm_after_it is True
