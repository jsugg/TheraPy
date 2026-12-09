"""R116 regressions for process ownership and pre-copy IPC bounds."""

from __future__ import annotations

import asyncio
import io
import os
import signal
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.suites.unit import tts_worker_fixture
from tests.suites.unit.test_tts_worker import (
    _speak,  # pyright: ignore[reportPrivateUsage]
    _worker,  # pyright: ignore[reportPrivateUsage]
)
from therapy.inference import protocol, tts_worker
from therapy.inference.tts_worker import TTSWorker


class _LoopWatcher(Protocol):
    def _child_watcher_callback(self, *args: object) -> None: ...


def test_group_signals_never_follow_os_reaping(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        callback = cast(_LoopWatcher, loop)._child_watcher_callback  # pyright: ignore[reportPrivateUsage]

        def delayed_status(*args: object) -> None:
            loop.call_later(0.05, callback, *args)

        monkeypatch.setattr(loop, "_child_watcher_callback", delayed_status)
        waitpid = os.waitpid
        waitid = os.waitid
        killpg = os.killpg
        reaped: set[int] = set()
        unsafe: list[tuple[int, int]] = []
        signals: list[int] = []

        def record_reap(pid: int, options: int) -> tuple[int, int]:
            result = waitpid(pid, options)
            if result[0]:
                reaped.add(result[0])
            return result

        def record_waitid(
            idtype: int, child: int, options: int
        ) -> os.waitid_result | None:
            result = waitid(idtype, child, options)
            if result is not None and not options & os.WNOWAIT:
                reaped.add(result.si_pid)
            return result

        def record_signal(pid: int, sig: int) -> None:
            signals.append(pid)
            if pid in reaped:
                unsafe.append((pid, sig))
                return
            killpg(pid, sig)

        monkeypatch.setattr(os, "waitpid", record_reap)
        monkeypatch.setattr(os, "waitid", record_waitid)
        monkeypatch.setattr(os, "killpg", record_signal)
        async with _worker() as worker:
            pid = worker.pid
            with pytest.raises(Exception, match="truncated_frame"):
                await _speak(worker, "crash")
        assert not unsafe, f"numeric signals after waitpid: {unsafe}"
        assert pid in reaped
        assert pid in signals

    asyncio.run(run())


def test_shutdown_kills_a_helper_that_survives_its_leader(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        marker = tmp_path / "helper"
        worker = _worker()
        async with worker:
            await _speak(worker, f"helper:{marker}")
            helper = int(marker.read_text())
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 0.6
            closing = asyncio.create_task(worker.close())
            done, _ = await asyncio.wait({closing}, timeout=deadline - loop.time())
            if not done:
                os.kill(helper, signal.SIGKILL)
            await closing
            assert done, "helper survived leader exit and held shutdown open"
            stat = Path(f"/proc/{helper}/stat")
            async with asyncio.timeout_at(deadline):
                while True:
                    try:
                        state = stat.read_text().rsplit(")", 1)[1].split()[0]
                    except (FileNotFoundError, ProcessLookupError):
                        return
                    if state == "Z":
                        return
                    await asyncio.sleep(0.005)

    asyncio.run(run())


def _serve_in_process(synthesizer: object, monkeypatch: pytest.MonkeyPatch) -> bytes:
    header: dict[str, object] = {
        "type": "synthesize",
        "id": "test",
        "account_id": "account",
        "priority": "live_tts",
        "text": "words",
        "voice": "af_heart",
        "language": "en",
        "deadline_s": 1,
    }
    request = protocol.encode_frame(header)
    request += protocol.encode_frame({"type": "next"}, validator=tts_worker._validate)  # pyright: ignore[reportPrivateUsage]
    output = io.BytesIO()
    stdin = io.TextIOWrapper(io.BytesIO(request))
    stdout = io.TextIOWrapper(output)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdin", stdin)
        patch.setattr(sys, "stdout", stdout)
        patch.setattr(tts_worker_fixture, "create", lambda: synthesizer)
        tts_worker._serve("tests.suites.unit.tts_worker_fixture:create")  # pyright: ignore[reportPrivateUsage]
    return output.getvalue()


def test_oversized_preparation_is_rejected_before_deque_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied: list[bool] = []

    class Batches(list[object]):
        def __iter__(self) -> Iterator[object]:
            copied.append(True)
            return super().__iter__()

    class Provider(tts_worker_fixture.Synthesizer):
        def prepare(self, voice: object, text: str, language: str) -> list[object]:
            return Batches([None] * 257)

    output = _serve_in_process(Provider(), monkeypatch)
    assert b'"type":"error"' in output
    assert not copied, "oversized preparation was copied before checking its length"


def test_oversized_audio_is_rejected_before_float32_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    converted: list[bool] = []

    class Audio(np.ndarray[tuple[int], np.dtype[np.float64]]):
        pass

    def astype(*args: object, **kwargs: object) -> NDArray[np.float32]:
        converted.append(True)
        raise AssertionError("audio conversion before bound check")

    monkeypatch.setattr(Audio, "astype", astype)
    audio = np.broadcast_to(np.array(0.0), (protocol.MAX_PAYLOAD_BYTES // 4 + 1,)).view(
        Audio
    )

    class Provider(tts_worker_fixture.Synthesizer):
        def synthesize(self, batch: object) -> tuple[NDArray[np.float32], int]:
            return cast(NDArray[np.float32], audio), 24000

    output = _serve_in_process(Provider(), monkeypatch)
    assert b'"type":"error"' in output
    assert not converted, "oversized audio reached conversion before size validation"


@pytest.mark.parametrize("next_action", ["close", "retry"])
def test_failed_spawn_does_not_poison_shutdown_or_retry(
    monkeypatch: pytest.MonkeyPatch,
    next_action: str,
) -> None:
    async def run() -> None:
        async def fail(*args: object, **kwargs: object) -> tts_worker.OwnedProcess:
            raise OSError("injected spawn failure")

        worker = _worker()
        with monkeypatch.context() as patch:
            patch.setattr(tts_worker, "spawn_process", fail)
            with pytest.raises(OSError, match="injected spawn failure"):
                await _speak(worker, "first")
        if next_action == "retry":
            assert len(await _speak(worker, "retry")) == 1
        await worker.close()
        await worker.close()

    asyncio.run(run())


def test_operation_deadline_is_validated_against_the_protocol_limit() -> None:
    with pytest.raises(ValueError, match="300"):
        TTSWorker(timeout_s=301)
