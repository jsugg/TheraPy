"""Real process tests for bounded, cancellable speech synthesis."""

from __future__ import annotations

import asyncio
import os
import signal
from contextlib import aclosing, suppress
from pathlib import Path

import numpy as np
import pytest

from therapy.inference import tts_worker
from therapy.inference.protocol import Frame, MessageValidator
from therapy.inference.tts_worker import TTSWorker

_FACTORY = "tests.suites.unit.tts_worker_fixture:create"


def _worker(*, timeout_s: float = 2, max_pending: int = 8) -> TTSWorker:
    return TTSWorker(
        factory=_FACTORY,
        startup_timeout_s=10,
        terminate_grace_s=0.05,
        timeout_s=timeout_s,
        max_pending=max_pending,
    )


async def _started(path: Path) -> None:
    async with asyncio.timeout(5):
        while not path.exists():
            await asyncio.sleep(0.005)


async def _speak(worker: TTSWorker, text: str) -> list[int]:
    async with aclosing(
        worker.synthesize(
            text,
            voice="af_heart",
            language="en",
            account_id="account",
            session_id="session",
        )
    ) as stream:
        return [int(samples[0]) async for samples, _ in stream]


def _gone(pid: int) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_normal_synthesis_streams_batches_and_reuses_one_child() -> None:
    async def run() -> None:
        async with _worker(timeout_s=2) as worker:
            stream = worker.synthesize(
                "one|two",
                voice="af_heart",
                language="en",
                account_id="account",
                session_id="session",
            )
            async with aclosing(stream):
                batches = [batch async for batch in stream]
            assert len(batches) == 2
            pid = worker.pid
            assert pid is not None
            assert pid != os.getpid()
            for samples, rate in batches:
                assert rate == 24000
                assert samples.dtype == np.float32
                assert samples.tolist() == [pid, 8, 2]
            assert await _speak(worker, "again") == [pid]
        _gone(pid)

    asyncio.run(run())


def test_a_wedged_native_call_is_killed_and_next_synthesis_restarts(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        async with _worker(timeout_s=0.3) as worker:
            pid = worker.pid
            assert pid is not None
            marker = tmp_path / "wedge"
            async with asyncio.timeout(3):
                with pytest.raises(TimeoutError):
                    await _speak(worker, f"wedge:{marker}")
            assert marker.exists(), "native synthesis was never entered"
            _gone(pid)
            assert worker.pid is None
            [replacement] = await _speak(worker, "recovered")
            assert replacement != pid

    asyncio.run(run())


def test_cancellation_kills_in_flight_native_work_and_releases_the_lane(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        async with _worker(timeout_s=5) as worker:
            pid = worker.pid
            assert pid is not None
            marker = tmp_path / "cancel"
            task = asyncio.create_task(_speak(worker, f"wedge:{marker}"))
            await _started(marker)
            task.cancel()
            async with asyncio.timeout(2):
                with pytest.raises(asyncio.CancelledError):
                    await task
            _gone(pid)
            assert await _speak(worker, "after-cancel") != [pid]

    asyncio.run(run())


def test_slow_phonemization_leaves_the_parent_loop_responsive(tmp_path: Path) -> None:
    async def run() -> None:
        async with _worker(timeout_s=2) as worker:
            marker = tmp_path / "prepare"
            task = asyncio.create_task(_speak(worker, f"slow-prepare:{marker}"))
            await _started(marker)
            for _ in range(5):
                await asyncio.sleep(0.01)
            assert not task.done(), "phonemization blocked the event loop"
            assert await task == [worker.pid]

    asyncio.run(run())


def test_worker_crash_does_not_poison_subsequent_synthesis() -> None:
    async def run() -> None:
        async with _worker(timeout_s=2) as worker:
            pid = worker.pid
            with pytest.raises(Exception, match="truncated_frame"):
                await _speak(worker, "crash")
            assert await _speak(worker, "recovered") != [pid]

    asyncio.run(run())


def test_admission_is_bounded_and_cancelling_a_waiter_preserves_running_work(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        async with _worker(timeout_s=2, max_pending=2) as worker:
            pid = worker.pid
            marker = tmp_path / "prepare"
            active = asyncio.create_task(_speak(worker, f"slow-prepare:{marker}"))
            await _started(marker)
            waiting = asyncio.create_task(_speak(worker, "waiting"))
            await asyncio.sleep(0)
            with pytest.raises(RuntimeError, match="full"):
                await _speak(worker, "overflow")
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert await active == [pid]
            assert await _speak(worker, "after") == [pid]

    asyncio.run(run())


def test_closing_a_partially_consumed_stream_cleans_up_its_child() -> None:
    async def run() -> None:
        async with _worker(timeout_s=2) as worker:
            stream = worker.synthesize(
                "one|two",
                voice="af_heart",
                language="en",
                account_id="account",
                session_id="session",
            )
            await anext(stream)
            pid = worker.pid
            assert pid is not None
            await stream.aclose()
            _gone(pid)
            assert await _speak(worker, "next") != [pid]

    asyncio.run(run())


def test_shutdown_terminates_native_work_and_refuses_new_requests(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        worker = _worker(timeout_s=10)
        async with worker:
            pid = worker.pid
            assert pid is not None
            marker = tmp_path / "shutdown"
            task = asyncio.create_task(_speak(worker, f"wedge:{marker}"))
            await _started(marker)
            async with asyncio.timeout(2):
                await worker.close()
                with pytest.raises(Exception, match="truncated_frame"):
                    await task
            _gone(pid)
            with pytest.raises(RuntimeError, match="closed"):
                await _speak(worker, "after-close")

    asyncio.run(run())


def test_repeated_cancellation_waits_for_child_reaping(tmp_path: Path) -> None:
    async def run() -> None:
        async with _worker(timeout_s=10) as worker:
            pid = worker.pid
            assert pid is not None
            marker = tmp_path / "repeat-cancel"
            task = asyncio.create_task(_speak(worker, f"wedge:{marker}"))
            await _started(marker)
            task.cancel()
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            _gone(pid)
            assert await _speak(worker, "next") != [pid]

    asyncio.run(run())


def test_a_wedged_model_load_is_killed_on_startup_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "load"
    monkeypatch.setenv("TTS_TEST_LOAD_MARKER", str(marker))

    async def run() -> None:
        worker = TTSWorker(
            factory="tests.suites.unit.tts_worker_fixture:wedged_load",
            startup_timeout_s=1,
            terminate_grace_s=0.05,
        )
        async with asyncio.timeout(3):
            with pytest.raises(TimeoutError):
                async with worker:
                    pytest.fail("wedged model was reported ready")
        assert marker.exists()
        _gone(int(marker.read_text()))
        assert worker.pid is None
        await worker.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "field", ["timeout_s", "startup_timeout_s", "terminate_grace_s"]
)
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_time_bounds_are_rejected(field: str, value: float) -> None:
    settings = {"timeout_s": 20.0, "startup_timeout_s": 120.0, "terminate_grace_s": 1.0}
    settings[field] = value
    with pytest.raises(ValueError, match="finite and positive"):
        TTSWorker(
            timeout_s=settings["timeout_s"],
            startup_timeout_s=settings["startup_timeout_s"],
            terminate_grace_s=settings["terminate_grace_s"],
        )


def test_oversized_text_is_refused_without_poisoning_the_worker() -> None:
    async def run() -> None:
        async with _worker() as worker:
            pid = worker.pid
            with pytest.raises(ValueError, match="text"):
                await _speak(worker, "x" * 8001)
            assert await _speak(worker, "next") == [pid]

    asyncio.run(run())


@pytest.mark.parametrize("action", ["cancel", "close"])
def test_shutdown_during_process_creation_cannot_orphan_a_child(
    action: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        real_spawn = tts_worker.spawn_process
        started = asyncio.Event()
        release = asyncio.Event()
        children: list[tts_worker.OwnedProcess] = []

        async def delayed_spawn(
            *args: str,
            env: dict[str, str],
        ) -> tts_worker.OwnedProcess:
            process = await real_spawn(*args, env=env)
            children.append(process)
            started.set()
            await release.wait()
            return process

        monkeypatch.setattr(tts_worker, "spawn_process", delayed_spawn)
        worker = _worker()
        task = asyncio.create_task(_speak(worker, "hello"))
        await started.wait()
        try:
            if action == "cancel":
                task.cancel()
                await asyncio.sleep(0)
                task.cancel()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                closing = asyncio.create_task(worker.close())
                await asyncio.sleep(0)
                release.set()
                await closing
                with pytest.raises(RuntimeError, match="closed"):
                    await task
            _gone(children[0].pid)
        finally:
            release.set()
            process = children[0]
            if process.returncode is None:
                process.kill()
            await process.communicate()
            await worker.close()

    asyncio.run(run())


@pytest.mark.parametrize("ignore_term", [False, True])
def test_cancellation_drains_a_full_audio_pipe_before_reaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignore_term: bool
) -> None:
    async def run() -> None:
        read = tts_worker.read_frame
        reads = 0
        reading_audio = asyncio.Event()

        async def hold_audio_read(
            reader: asyncio.StreamReader, *, validator: MessageValidator
        ) -> Frame:
            nonlocal reads
            reads += 1
            if reads == 3:
                reading_audio.set()
                await asyncio.Event().wait()
            return await read(reader, validator=validator)

        monkeypatch.setattr(tts_worker, "read_frame", hold_audio_read)
        async with _worker() as worker:
            process = worker._process  # pyright: ignore[reportPrivateUsage]
            assert process is not None
            assert process.stdout is not None
            pidfd = os.pidfd_open(process.pid)
            try:
                marker = tmp_path / "large"
                mode = "large-ignore-term" if ignore_term else "large"
                task = asyncio.create_task(_speak(worker, f"{mode}:{marker}"))
                await reading_audio.wait()
                await _started(marker)
                await asyncio.sleep(0.1)
                task.cancel()
                done, _ = await asyncio.wait({task}, timeout=0.5)
                if not done:
                    # Rescue only a failing run, using the handle to this exact child.
                    with suppress(ProcessLookupError):
                        signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                    await process.stdout.read()
                with pytest.raises(asyncio.CancelledError):
                    await task
                drained = process.stdout.at_eof()
                if not drained:
                    await process.stdout.read()
                assert done, "child reaping blocked on unread audio"
                assert drained, "shutdown left unread audio and an open pipe transport"
                _gone(process.pid)
                assert await _speak(worker, "after-full-pipe") != [process.pid]
            finally:
                os.close(pidfd)

    asyncio.run(run())
