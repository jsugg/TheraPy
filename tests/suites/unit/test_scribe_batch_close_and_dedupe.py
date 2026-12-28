# pyright: reportPrivateUsage=false
"""Batch Scribe must finish recognition and authorization before handing off socket cleanup."""

from __future__ import annotations

import ast
import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from therapy.extensions import InferenceRouteUnavailable
from therapy.inference import client
from therapy.integrations.pipecat import pipeline
from therapy.speech import scribe

pytestmark = pytest.mark.unit
_CHUNK = b"\xff\x01" * (scribe.CHUNK_BYTES // 2)


class _Socket:
    def __init__(self, *, reply: str | None = "committed_transcript") -> None:
        self.reply = reply
        self.messages = asyncio.Queue[str]()
        self.messages.put_nowait('{"message_type":"session_started"}')
        self.sent = 0
        self.reader: asyncio.Task[object] | None = None
        self.closing = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False
        self.fail_close = False
        self.stt = scribe.ScribeSTT("key", connect=self.connect, clock=lambda: 0.0)

    @asynccontextmanager
    async def connect(self, _url: str, _headers: dict[str, str]) -> AsyncGenerator[_Socket]:
        try:
            yield self
        finally:
            await self.close()

    async def send(self, message: str) -> None:
        self.sent += 1
        if json.loads(message)["commit"] and self.reply:
            self.messages.put_nowait(json.dumps({"message_type": self.reply, "text": "hello"}))
            self.messages.put_nowait(
                '{"message_type":"committed_transcript_with_timestamps","language_code":"en"}'
            )

    async def recv(self) -> str:
        self.reader = asyncio.current_task()
        return await self.messages.get()

    async def close(self) -> None:
        self.closing.set()
        await self.release.wait()
        self.closed = True
        if self.fail_close:
            raise OSError("close failed")


def test_batch_returns_with_reader_stopped_before_socket_close_and_drain_waits() -> None:
    async def scenario() -> None:
        socket = _Socket()
        turn = asyncio.create_task(socket.stt.transcribe(_CHUNK))
        await asyncio.wait_for(socket.closing.wait(), 1)
        assert turn.done()
        assert turn.result() == scribe.ScribeTranscript("hello", "en")
        assert socket.reader is not None
        assert socket.reader.cancelled()
        drain = asyncio.create_task(scribe.drain_detached_closes())
        await asyncio.sleep(0)
        assert not drain.done()
        assert not socket.closed
        socket.release.set()
        await drain
        assert socket.closed

    asyncio.run(scenario())


def test_close_error_after_success_never_rests_scribe() -> None:
    async def scenario() -> None:
        unhandled: list[str] = []
        asyncio.get_running_loop().set_exception_handler(lambda _, ctx: unhandled.append(ctx["message"]))
        socket = _Socket()
        socket.fail_close = True
        socket.release.set()
        before = socket.stt._resting_until
        assert (await socket.stt.transcribe(_CHUNK)).text == "hello"
        await asyncio.sleep(0)
        await scribe.drain_detached_closes()
        assert socket.closed
        assert socket.stt.available
        assert socket.stt._resting_until == before
        assert not unhandled

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["quota_exceeded", "revoked", "timeout", "cancelled"])
def test_unsuccessful_turn_waits_for_socket_close_and_preserves_failure(failure: str) -> None:
    async def scenario() -> None:
        socket = _Socket(reply="quota_exceeded" if failure == "quota_exceeded" else None)
        if failure == "timeout":
            socket.stt._result_timeout_s = 0.01

        async def authorize(_commit: bool) -> None:
            if failure == "revoked" and socket.sent:
                raise InferenceRouteUnavailable("route_revoked")

        turn = asyncio.create_task(socket.stt.transcribe(_CHUNK * 3, authorize_send=authorize))
        if failure == "cancelled":
            await asyncio.sleep(0)
            turn.cancel()
        await asyncio.wait_for(socket.closing.wait(), 1)
        assert not turn.done()
        socket.release.set()
        if failure == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await turn
        elif failure == "revoked":
            with pytest.raises(InferenceRouteUnavailable):
                await turn
            assert socket.sent == 1
        else:
            with pytest.raises(scribe.ScribeError, match=failure) as caught:
                await turn
            assert caught.value.status == (402 if failure == "quota_exceeded" else None)
        assert socket.closed
        assert socket.stt.available == (failure in {"cancelled", "revoked"})

    asyncio.run(scenario())


def test_cancellation_while_stopping_reader_keeps_socket_close_synchronous() -> None:
    class SlowReader(_Socket):
        async def recv(self) -> str:
            try:
                return await super().recv()
            except asyncio.CancelledError:
                stopping.set()
                await asyncio.Event().wait()
                raise

    stopping = asyncio.Event()

    async def scenario() -> None:
        socket = SlowReader()
        turn = asyncio.create_task(socket.stt.transcribe(_CHUNK))
        await asyncio.wait_for(stopping.wait(), 1)
        turn.cancel()
        await asyncio.wait_for(socket.closing.wait(), 1)
        assert not turn.done()
        socket.release.set()
        with pytest.raises(asyncio.CancelledError):
            await turn
        assert socket.closed
        assert socket.stt.available

    asyncio.run(scenario())


def test_reader_shutdown_failure_is_synchronous_and_rests_scribe(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_session: scribe.ScribeSession) -> None:
        raise OSError("reader failed")

    monkeypatch.setattr(scribe.ScribeSession, "_flush", fail)

    async def scenario() -> None:
        socket = _Socket()
        turn = asyncio.create_task(socket.stt.transcribe(_CHUNK))
        await asyncio.wait_for(socket.closing.wait(), 1)
        assert not turn.done()
        socket.release.set()
        with pytest.raises(scribe.ScribeError, match="OSError"):
            await turn
        assert socket.closed
        assert not socket.stt.available

    asyncio.run(scenario())


def test_direct_session_still_waits_for_socket_close() -> None:
    async def scenario() -> None:
        socket = _Socket()

        async def live() -> None:
            async with socket.stt.session():
                pass

        turn = asyncio.create_task(live())
        await asyncio.wait_for(socket.closing.wait(), 1)
        assert not turn.done()
        socket.release.set()
        await turn
        assert socket.closed

    asyncio.run(scenario())


def test_draining_one_loop_leaves_the_other_loops_close_alone() -> None:
    first, second = _Socket(), _Socket()
    with asyncio.Runner() as one, asyncio.Runner() as two:
        one.run(asyncio.wait_for(first.stt.transcribe(_CHUNK), 1))
        two.run(asyncio.wait_for(second.stt.transcribe(_CHUNK), 1))
        first.release.set()
        one.run(scribe.drain_detached_closes())
        assert first.closed
        assert not second.closed
        second.release.set()
        two.run(scribe.drain_detached_closes())
        assert second.closed


def test_at_capacity_batch_waits_for_close_without_tripping_on_close_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scribe, "_MAX_DETACHED_CLOSES", 1, raising=False)

    async def scenario() -> None:
        first, second = _Socket(), _Socket()
        await asyncio.wait_for(first.stt.transcribe(_CHUNK), 1)
        await asyncio.wait_for(first.closing.wait(), 1)
        second.fail_close = True
        turn = asyncio.create_task(second.stt.transcribe(_CHUNK))
        await asyncio.wait_for(second.closing.wait(), 1)
        assert not turn.done()
        second.release.set()
        assert (await turn).text == "hello"
        assert second.closed
        assert second.stt.available
        assert not first.closed
        first.release.set()
        await scribe.drain_detached_closes()
        assert first.closed

    asyncio.run(scenario())


@pytest.mark.parametrize("timeout", ["close", "drain"])
def test_stuck_close_is_cancelled_and_forgotten(timeout: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if timeout == "close":
        monkeypatch.setattr(scribe, "_DETACHED_CLOSE_TIMEOUT_S", 0.01, raising=False)

    async def scenario() -> None:
        socket = _Socket()
        await asyncio.wait_for(socket.stt.transcribe(_CHUNK), 1)
        await asyncio.wait_for(socket.closing.wait(), 1)
        await asyncio.wait_for(scribe.drain_detached_closes(timeout=0 if timeout == "drain" else 2), 1)
        assert asyncio.get_running_loop() not in scribe._DETACHED_CLOSES
        assert not socket.closed
        assert socket.stt.available

    asyncio.run(scenario())


@pytest.mark.parametrize(("turn_id", "language", "recall"), [
    (None, None, "skip"), ("turn", "en", "skip"), ("turn", None, "unconfigured"),
    ("turn", None, "miss"), ("turn", None, "ipc_error"),
])
def test_admission_repeats_only_after_recall_await(
    monkeypatch: pytest.MonkeyPatch, turn_id: str | None, language: str | None, recall: str,
) -> None:
    events: list[str] = []
    socket = _Socket()
    socket.release.set()

    async def miss(*_args: object, **_kwargs: object) -> None:
        await asyncio.sleep(0)
        events.append("recall")
        if recall == "ipc_error":
            raise client.InferenceUnavailable("unavailable")

    def admit(*_args: object) -> None:
        events.append("admit")

    def check(*_args: object) -> None:
        events.append(f"check:{socket.sent}")

    if recall == "unconfigured":
        monkeypatch.delenv("THERAPY_INFERENCE_SOCKET", raising=False)
    else:
        monkeypatch.setattr(client, "inference_client", lambda: Mock(recall_transcript=miss))
    monkeypatch.setattr(scribe, "for_route", Mock(return_value=socket.stt))
    monkeypatch.setattr(scribe, "admit_route", admit)
    monkeypatch.setattr(scribe, "check_route_current", check)
    heard = asyncio.run(pipeline._heard_by_scribe(_CHUNK * 3, language, 0.6, turn_id=turn_id))
    assert heard is not None
    assert heard.text == "hello"
    expected = ["admit", "recall", "admit"] if recall in {"miss", "ipc_error"} else ["admit"]
    assert events == [*expected, "check:0", "check:1", "check:2", "check:3"]


@pytest.mark.parametrize("worker", ["host", "main"])
def test_worker_shutdown_awaits_detached_closes(worker: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy.dialogue import llm_transport
    from therapy.speech import usage_spool
    from therapy.voice.workers import __main__ as worker_main
    from therapy.voice.workers.host import WorkerHost

    drain = AsyncMock()
    monkeypatch.setattr(scribe, "drain_detached_closes", drain, raising=False)
    if worker == "host":
        asyncio.run(WorkerHost(Mock())._run_shutdown())
    else:
        monkeypatch.setattr(usage_spool, "start_tts_usage_spool_replay", Mock())
        monkeypatch.setattr(llm_transport, "close_llm_clients", AsyncMock())
        monkeypatch.setattr(pipeline, "drain_tts_usage_reports", AsyncMock())
        asyncio.run(worker_main._serve_until_terminated(Mock(run=AsyncMock()), 0))
    drain.assert_awaited_once()


def test_server_shutdown_awaits_detached_closes_after_live_detach() -> None:
    source = Path(scribe.__file__).parents[1] / "server" / "app.py"
    serving = next(node for node in ast.parse(source.read_text()).body
                   if isinstance(node, ast.AsyncFunctionDef) and node.name == "_serving")
    shutdown = next(node.finalbody for node in serving.body if isinstance(node, ast.Try)
                    and any("handles.detach_live_scribe.close" in ast.unparse(stmt) for stmt in node.finalbody))
    steps = [ast.unparse(stmt) for stmt in shutdown]
    detach = next(i for i, step in enumerate(steps) if "handles.detach_live_scribe.close" in step)
    assert steps[detach + 1] == "await scribe.drain_detached_closes()"
