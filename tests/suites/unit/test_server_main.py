"""Server launcher tests for UDS binding and stdout JSON logging bootstrap."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


def test_server_main_supports_therapy_uds_with_json_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`python -m therapy.server` must support THERAPY_UDS so Unix-socket
    deployments keep stdout JSON logging and broad telemetry active.
    """
    from therapy.observability import logging as obs_logging
    from therapy.observability import telemetry as obs_telemetry
    from therapy.server import __main__ as server_main

    calls: dict[str, object] = {}

    def fake_configure(**kwargs: object) -> None:
        calls["configured_logging"] = kwargs

    def fake_init_telemetry(config: object, *, service_version: str) -> bool:
        calls["telemetry_init"] = service_version
        return False

    def fake_shutdown_telemetry() -> None:
        calls["telemetry_shutdown"] = True

    def fake_emit_event(event_name: str, **kwargs: object) -> None:
        if event_name == "app.starting":
            calls["starting_event"] = kwargs

    def fake_uvicorn_run(app_ref: str, **kwargs: object) -> None:
        assert "configured_logging" in calls, "logging must bootstrap before uvicorn"
        calls["uvicorn"] = (app_ref, kwargs)

    def fake_boot_phase(_phase: str) -> None:
        return None

    monkeypatch.setenv("THERAPY_UDS", "/backend/app.sock")
    monkeypatch.setenv("THERAPY_PORT", "")
    monkeypatch.setattr(server_main, "check_compatibility", lambda: None)
    monkeypatch.setattr(server_main, "announce_e2e_startup", lambda: None)
    monkeypatch.setattr(server_main, "report_e2e_boot_phase", fake_boot_phase)
    monkeypatch.setattr(obs_logging, "configure_stdout_json_logging", fake_configure)
    monkeypatch.setattr(obs_logging, "emit_event", fake_emit_event)
    monkeypatch.setattr(obs_telemetry, "initialize", fake_init_telemetry)
    monkeypatch.setattr(obs_telemetry, "shutdown", fake_shutdown_telemetry)
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=fake_uvicorn_run))

    assert server_main.main() == 0
    assert calls["starting_event"] == {
        "severity": logging.INFO,
        "component": "server",
        "operation": "bootstrap",
        "outcome": "success",
        "listening_on": "/backend/app.sock",
    }
    app_ref, uv_kwargs = calls["uvicorn"]  # type: ignore[misc]
    assert app_ref == "therapy.server.app:app"
    assert uv_kwargs["uds"] == "/backend/app.sock"
    assert "host" not in uv_kwargs
    assert "port" not in uv_kwargs
    assert uv_kwargs["server_header"] is False
    assert uv_kwargs["access_log"] is False
    assert uv_kwargs["log_config"] is None
    assert calls["telemetry_shutdown"] is True
