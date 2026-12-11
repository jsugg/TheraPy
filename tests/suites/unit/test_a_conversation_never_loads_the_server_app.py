"""A conversation never loads the server app (C2 LD17).

Main sends every answer push; a conversation only reports its landings. Once
conversations run in workers, a pipeline that imported the app to push would
load the whole server on a worker's loop, and so would telemetry that
instruments HTTP. Both are pinned by shape, not by `sys.modules`: an in-process
test runs where the app is already loaded.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from therapy.observability import telemetry
from therapy.observability.config import (
    DEFAULT_PROFILING_SAMPLE_HZ,
    ObservabilityConfig,
)
from therapy.observability.model import CaptureMode

_SERVER_APP = "therapy.server.app"


def _imported(path: Path) -> set[str]:
    """Every module `path` imports, at any depth, by its full dotted name."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_the_conversation_pipeline_never_imports_the_server_app(
    repo_root: Path,
) -> None:
    sources = [
        repo_root / "src/therapy/integrations/pipecat/pipeline.py",
        *sorted((repo_root / "src/therapy/voice").rglob("*.py")),
    ]
    importing = [
        str(path.relative_to(repo_root))
        for path in sources
        if _SERVER_APP in _imported(path)
    ]
    print(f"[ld17] importing={importing}")
    assert importing == []


def test_a_worker_starts_telemetry_without_instrumenting_http(
    monkeypatch: pytest.MonkeyPatch, repo_root: Path, tmp_path: Path
) -> None:
    instrumented: list[str] = []
    monkeypatch.setattr(
        telemetry, "_instrument_fastapi", lambda: instrumented.append("http")
    )
    monkeypatch.setattr(telemetry, "_instrument_system_metrics", lambda: None)
    current = telemetry.state()
    current.enabled = False
    current.provider = None
    config = ObservabilityConfig(
        capture_mode=CaptureMode.RUNTIME,
        journal_path=tmp_path / "journal.sqlite3",
        interaction_backend="journal",
        remote_export_enabled=False,
        retention_days=30,
        queue_size=32,
        group_commit_ms=10,
        otel_enabled=True,
        otlp_broad_endpoint=None,
        otlp_restricted_endpoint=None,
        otel_export_timeout_secs=1.0,
        environment="test",
        log_level="INFO",
        client_telemetry_enabled=False,
        stall_threshold_ms=1000,
        stall_poll_ms=250,
        profiling_enabled=False,
        profiling_endpoint=None,
        profiling_sample_hz=DEFAULT_PROFILING_SAMPLE_HZ,
    )
    try:
        started = telemetry.initialize(
            config, service_version="test", instrument_http=False
        )
    finally:
        telemetry.shutdown()

    entry = repo_root / "src/therapy/voice/workers/__main__.py"
    worker_calls = [
        {keyword.arg: ast.unparse(keyword.value) for keyword in node.keywords}
        for node in ast.walk(ast.parse(entry.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "initialize"
    ]
    print(f"[ld17] started={started} instrumented={instrumented} {worker_calls}")
    assert started is True
    assert instrumented == []
    assert [call.get("instrument_http") for call in worker_calls] == ["False"]
