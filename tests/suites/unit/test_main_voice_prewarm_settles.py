"""Host proof of the main-process prewarm boundary, without spawning children."""

import asyncio
from importlib import import_module
from pathlib import Path

import httpx
import pytest

from therapy.observability import logging as event_log
from therapy.server import app as app_mod


def test_disabled_smart_turn_prewarm_does_not_call_the_analyzer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.integrations.pipecat import pipeline

    calls: list[bytes] = []

    def predict(pcm: bytes) -> tuple[bool, float]:
        calls.append(pcm)
        return True, 0.9

    monkeypatch.setenv("THERAPY_SMART_TURN_PREWARM", "0")
    monkeypatch.setattr(pipeline, "predict_turn_completion", predict)
    app_mod._warm_http_smart_turn()  # pyright: ignore[reportPrivateUsage]
    assert calls == []


def test_missing_punkt_does_not_strand_main_prewarm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the real splitter with an isolated, missing resource."""
    from nltk import tokenize

    from therapy.integrations.pipecat import pipeline

    data = import_module("nltk.data")
    order: list[str] = []
    events: list[dict[str, object]] = []

    def missing_english(resource_name: str) -> None:
        assert resource_name == "tokenizers/punkt_tab/english/"
        order.append("splitter")
        raise LookupError("missing fixture resource")

    def record(event: str, **fields: object) -> None:
        if event == "app.prewarm_failed":
            events.append(fields)

    def warm_smart_turn(pcm: bytes) -> tuple[bool, float]:
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        assert pcm
        assert len(pcm) % 2 == 0
        order.append("smart_turn")
        return True, 0.9

    def warmer(phase: str) -> None:
        async def warm() -> bool:
            order.append(phase)
            return True

        monkeypatch.setattr(app_mod, f"_prewarm_{phase}", warm)

    async def nothing() -> None:
        pass

    monkeypatch.setenv("THERAPY_SMART_TURN_PREWARM", "1")
    monkeypatch.setattr(data, "find", missing_english)
    monkeypatch.setattr(event_log, "emit_event", record)
    monkeypatch.setattr(app_mod, "_observe_model_builds", lambda: None)
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", nothing)
    monkeypatch.setattr(app_mod, "_preload_the_language_detector", lambda: None)
    monkeypatch.setattr(pipeline, "predict_turn_completion", warm_smart_turn)
    monkeypatch.setattr(app_mod, "_freeze_the_startup_heap", nothing)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)
    monkeypatch.setattr(app_mod, "_inference_readiness_active", False)
    monkeypatch.setattr(app_mod, "_inference_supervisor", None)
    monkeypatch.setattr(app_mod, "_local_models_warm", False)
    monkeypatch.setattr(app_mod, "_model_warmth", "warming")
    for phase in ("llm", "stt", "memory"):
        warmer(phase)

    clear_punkt = tokenize._get_punkt_tokenizer.cache_clear  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]
    clear_punkt()
    try:
        # Window: through the return of main's prewarm. RED: missing Punkt escapes.
        asyncio.run(app_mod._prewarm_models())  # pyright: ignore[reportPrivateUsage]
    finally:
        clear_punkt()

    assert order == ["splitter", "smart_turn", "llm", "stt", "memory"]
    assert [(e["operation"], e["error_type"]) for e in events] == [
        ("sentence_splitter", "LookupError")
    ]
    assert app_mod._model_warmth == "unavailable"  # pyright: ignore[reportPrivateUsage]
    app_mod._require_prewarm_done()  # pyright: ignore[reportPrivateUsage]


def test_a_failed_gateway_is_reported_even_without_heap_freeze(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """Observe a finished task via real lifespan wiring, then ask for an offer."""
    events: list[tuple[str, object]] = []

    def record(event: str, **fields: object) -> None:
        if event in {"app.prewarm_task_failed", "loop.exception_unhandled"}:
            events.append((event, fields.get("error_type")))

    async def attempt() -> None:
        failed = asyncio.Event()

        async def raise_from_gateway() -> None:
            asyncio.get_running_loop().call_soon(failed.set)
            raise RuntimeError("gateway did not build")

        monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", raise_from_gateway)
        async with app_mod.lifespan(app_mod.app):
            await failed.wait()
            transport = httpx.ASGITransport(app=app_mod.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.post("/api/offer", json={"type": "offer", "sdp": "v=0\r\n"})
                # Window: the gateway task has failed; offers must stop retrying startup.
                assert response.status_code == 503
                assert response.json()["detail"]["reason"] == "unavailable"
                assert "retry-after" not in response.headers

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_GC_FREEZE", "0")
    monkeypatch.setattr(app_mod, "_start_the_worker_pool", lambda: None)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)
    monkeypatch.setattr(app_mod, "_prewarm_task_failed", False, raising=False)
    monkeypatch.setattr(app_mod, "_voice_gateway", None)
    monkeypatch.setattr(event_log, "emit_event", record)
    assert data_dir.is_dir()
    asyncio.run(attempt())
    assert events == [("app.prewarm_task_failed", "RuntimeError")]
