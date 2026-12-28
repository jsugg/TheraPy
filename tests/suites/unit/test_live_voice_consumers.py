"""Live Scribe and live SER each have their own switch, apart from the batch feature they serve."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from therapy.perception.ser_switch import emotion_enabled
from therapy.server import app as app_mod
from therapy.speech import scribe
from therapy.voice import live_scribe, live_ser

OFF = ("0", "false", "off", "no")


class _Hub:
    def __init__(self) -> None:
        self.subscribed = 0

    def subscribe(self, callback: Callable[..., None]) -> Callable[[], None]:
        del callback
        self.subscribed += 1
        return lambda: None


@pytest.fixture
def scribe_configured(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv("THERAPY_LIVE_SCRIBE_STREAM", raising=False)
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(tmp_path / "inference.sock"))
    monkeypatch.setenv("THERAPY_STT", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    monkeypatch.setattr(scribe, "_resolved", False)
    monkeypatch.setattr(scribe, "_configured", None)


def test_live_scribe_follows_the_stt_setting_while_its_switch_is_unset(scribe_configured: None) -> None:
    hub = _Hub()
    handle = live_scribe.attach(hub)
    assert handle is not None
    assert hub.subscribed == 1
    handle()


@pytest.mark.parametrize("value", OFF)
def test_live_scribe_stays_off_when_switched_off_with_scribe_still_the_stt(
    scribe_configured: None, monkeypatch: pytest.MonkeyPatch, value: str,
) -> None:
    monkeypatch.setenv("THERAPY_LIVE_SCRIBE_STREAM", value)
    hub = _Hub()
    assert live_scribe.attach(hub) is None
    assert hub.subscribed == 0
    assert scribe.configured() is not None


@pytest.fixture
def ser_configured(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("THERAPY_LIVE_SER_STREAM", raising=False)
    monkeypatch.setenv("THERAPY_SER_ENABLED", "1")
    monkeypatch.setenv("THERAPY_SER_SOCKET", str(tmp_path / "ser.sock"))


def test_live_ser_follows_the_ser_setting_while_its_switch_is_unset(ser_configured: None) -> None:
    hub = _Hub()
    detach = live_ser.attach(hub, lambda _: "generation")
    assert detach is not None
    assert hub.subscribed == 1

    async def stop() -> None:
        await detach()

    asyncio.run(stop())


@pytest.mark.parametrize("value", OFF)
def test_live_ser_stays_off_when_switched_off_with_ser_still_enabled(
    ser_configured: None, monkeypatch: pytest.MonkeyPatch, value: str,
) -> None:
    monkeypatch.setenv("THERAPY_LIVE_SER_STREAM", value)
    hub = _Hub()
    assert live_ser.attach(hub, lambda _: "generation") is None
    assert hub.subscribed == 0
    assert emotion_enabled(os.environ)


def test_shutdown_waits_for_the_live_scribe_watchers_it_stops(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    calls: list[object] = []

    class _Watchers:
        active_count = 0

        def __call__(self) -> None:
            calls.append("unsubscribed only")

        async def close(self, timeout: float | None = None) -> bool:
            calls.append(timeout)
            return True

    async def nothing() -> None:
        pass

    async def serve() -> None:
        async with app_mod.lifespan(app_mod.app):
            assert calls == []

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_GC_FREEZE", "0")
    monkeypatch.setattr(app_mod, "_start_the_worker_pool", lambda: None)
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", nothing)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)
    monkeypatch.setattr(app_mod, "_voice_gateway", None)
    def attach_watchers(_hub: object) -> _Watchers:
        return _Watchers()

    monkeypatch.setattr(app_mod.live_scribe, "attach", attach_watchers)
    assert data_dir.is_dir()
    asyncio.run(serve())
    assert calls == [5.0]
