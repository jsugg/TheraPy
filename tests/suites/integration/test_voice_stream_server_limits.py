"""The launched server caps a WebSocket message far below uvicorn's 16 MiB default."""

from __future__ import annotations

from pathlib import Path

import pytest
import uvicorn

from therapy.server import __main__ as launcher
from therapy.voice.stream_ingest import WS_MAX_SIZE

pytestmark = pytest.mark.integration


def test_the_launcher_caps_websocket_messages(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> None:
    del data_dir
    seen: dict[str, object] = {}

    def run(app: object, **kwargs: object) -> None:
        seen["app"] = app
        seen.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", run)
    assert launcher.main() == 0
    assert seen["ws_max_size"] == WS_MAX_SIZE
    assert WS_MAX_SIZE <= 64 * 1024
