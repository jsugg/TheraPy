"""Speech availability and full model readiness are different promises."""

import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from therapy.dialogue import outreach
from therapy.inference.supervisor import InferenceSupervisor
from therapy.observability import capture, health
from therapy.server import app as server


@pytest.fixture
def ready_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setattr(server, "_voice_gateway", object())
    monkeypatch.setattr(server, "_worker_health", "ready")
    monkeypatch.setattr(server, "_inference_readiness_active", True)
    monkeypatch.setattr(server, "_inference_warm", False)
    monkeypatch.setattr(server, "_local_models_warm", True)
    monkeypatch.setattr(server, "_model_warmth", "warming")
    monkeypatch.setattr(server, "_prewarm_task_failed", False)
    monkeypatch.setattr(server, "_voice_readiness", lambda: "ready")
    monkeypatch.delitem(sys.modules, "therapy.integrations.pipecat.pipeline", raising=False)
    monkeypatch.setattr(health, "registry", lambda: SimpleNamespace(snapshot=dict))
    monkeypatch.setattr(outreach, "last_scheduler_tick", lambda: None)
    monkeypatch.setattr(capture, "capture_service", lambda: SimpleNamespace(writer=object()))

    def no_turn_probe(*_args: object, **_kwargs: object) -> None:
        raise OSError("fixture has no network")

    monkeypatch.setattr(socket, "create_connection", no_turn_probe)


@pytest.mark.usefixtures("ready_app")
def test_replacement_recall_failure_does_not_make_full_readiness_green(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    supervisor = InferenceSupervisor(
        tmp_path / "inference.sock",
        state_changed=server._inference_state_changed,  # pyright: ignore[reportPrivateUsage]
    )
    monkeypatch.setattr(server, "_inference_supervisor", supervisor)

    def hello(recall: str) -> None:
        supervisor._became_ready({  # pyright: ignore[reportPrivateUsage]
            "warm": True, "models": {"stt": "ready", "tts": "ready", "recall": recall},
        })

    hello("ready")
    assert cast(dict[str, str], server.ready()["checks"])["models"] == "ready"
    supervisor._set_warm(False)  # pyright: ignore[reportPrivateUsage]
    hello("failed")
    body = server.ready()
    checks = cast(dict[str, str], body["checks"])
    assert supervisor.warm, "the replacement still serves speech"
    assert (checks["inference"], checks["models"], checks["tts"]) == (
        "degraded", "unavailable", "ready",
    )
    assert body["status"] == "unavailable"
    supervisor._set_warm(False)  # pyright: ignore[reportPrivateUsage]
    hello("ready")
    assert cast(dict[str, str], server.ready()["checks"])["models"] == "ready"


@pytest.mark.usefixtures("ready_app")
def test_local_model_failure_is_visible_in_the_top_level_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server, "_inference_supervisor", None)
    monkeypatch.setattr(server, "_model_warmth", "unavailable")
    body = server.ready()
    assert cast(dict[str, str], body["checks"])["models"] == "unavailable"
    assert body["status"] == "unavailable", "a failed local warm-up must not report ready"


@pytest.mark.usefixtures("ready_app")
def test_ser_loss_is_visible_without_disabling_voice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from therapy.database import database_path
    from therapy.observability.model import Component

    database_path(tmp_path).touch()
    monkeypatch.setenv("THERAPY_SER_ENABLED", "1")
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    registry = health.HealthRegistry()
    monkeypatch.setattr(health, "registry", lambda: registry)
    registry.set_state(Component.SER, health.ComponentState.DEGRADED)
    body = server.ready()
    assert cast(dict[str, str], body["checks"])["component.ser"] == "degraded"
    assert body["status"] == "ready"
