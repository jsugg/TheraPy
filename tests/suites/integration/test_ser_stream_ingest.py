from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.utils.fake_ser import StreamingModel
from therapy.perception.ser_streaming import StreamingService
from therapy.perception.ser_wire import SerClient
from therapy.voice.stream_ingest import LiveTurnStream
from therapy.voice.stream_wire import PcmFrame, SpanMark, TurnEnded


class ReplayHub:
    def __init__(self, stream: LiveTurnStream) -> None:
        self.stream = stream
        self.subscribed = 0

    def subscribe(
        self, callback: Callable[[LiveTurnStream], None]
    ) -> Callable[[], None]:
        self.subscribed += 1
        callback(self.stream)
        return lambda: None


@pytest.mark.parametrize(
    "invalid",
    [None, "cancelled", "trimmed", "overlap", "digest", "rejected", "overflow"],
)
def test_subscriber_verifies_live_turn_including_declared_gap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid: str | None,
) -> None:
    from therapy.voice import live_ser

    async def exercise() -> None:
        path = tmp_path / "ser.sock"
        monkeypatch.setenv("THERAPY_SER_SOCKET", str(path))
        monkeypatch.setenv("THERAPY_SER_ENABLED", "1")
        model = StreamingModel()
        model.release.set()
        stream = LiveTurnStream("conversation", "message", account_id="member")
        hub = ReplayHub(stream)
        key = ("member", "conversation", "message", "generation")
        pcm = b"\x01\x80" * 251 + b"\xff\x7f" * 78
        digest = hashlib.sha256(pcm).hexdigest()
        stream.publish(SpanMark("gap", 0, 12))
        stream.publish(PcmFrame(12, pcm[:502]))
        async with StreamingService(model, limit=1).listen(path), SerClient(path) as worker:
            detach = live_ser.attach(hub, lambda _: "generation")
            assert detach is not None
            assert hub.subscribed == 1
            try:
                async with asyncio.timeout(3):
                    while not model.sessions:
                        await asyncio.sleep(0.002)
                assert (
                    await worker.request(
                        "claim",
                        key,
                        language="en",
                        rate=16_000,
                        digest=digest,
                        samples=len(pcm) // 2,
                    )
                )["state"] == "pending"
                stream.publish(PcmFrame(263, pcm[502:]))
                if invalid in ("cancelled", "trimmed"):
                    stream.publish(SpanMark(invalid, 12, 13))
                elif invalid == "overlap":
                    stream.publish(PcmFrame(12, pcm[:2]))
                elif invalid == "overflow":
                    for i in range(256):
                        stream.publish(PcmFrame(341 + i * 1600, bytes(3200)))
                stream.publish(
                    TurnEnded(
                        "rejected" if invalid == "rejected" else "accepted",
                        None,
                        12,
                        341,
                        len(pcm) // 2,
                        "a" * 64
                        if invalid == "digest"
                        else hashlib.sha256(pcm).hexdigest(),
                    )
                )
                async with asyncio.timeout(3):
                    while (answer := await worker.request("result", key))[
                        "state"
                    ] == "pending":
                        await asyncio.sleep(0.002)
                assert answer["state"] == ("shed" if invalid else "result")
                if invalid:
                    # A rejected result is visible while the native session is closing.
                    next_key = ("member", "conversation", "next", "generation")
                    async with asyncio.timeout(1):
                        while (reply := await worker.request("open", next_key, rate=16_000))["state"] != "open":
                            assert reply["reason"] == "capacity"
                            await asyncio.sleep(0.002)
                assert model.sessions[0].closed
                assert model.offline_calls == 0
            finally:
                await detach()

    asyncio.run(exercise())


def test_live_open_between_claim_miss_and_offline_admission_reuses_the_stream(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from typing import Any

    from therapy.memory.store import EmotionRecording
    from therapy.perception.ser_client import SidecarAnalyser
    from therapy.perception.ser_wire import TurnKey

    path = tmp_path / "race.sock"
    pcm = b"\x20\x01" * 127
    digest = hashlib.sha256(pcm).hexdigest()
    recording = EmotionRecording("session", "turn", "generation", "worker-claim", 16_000, 127, digest)
    original = SerClient.request
    model = StreamingModel()
    model.release.set()

    async def run() -> None:
        loop = asyncio.get_running_loop()
        async with StreamingService(model).listen(path), SerClient(path) as source:
            async def accept(key: TurnKey) -> None:
                assert (await original(source, "open", key, rate=16_000))["state"] == "open"
                await original(source, "push_pcm", key, seq=0, pcm=pcm)
                await original(source, "accepted_end", key, rate=16_000, digest=digest, samples=127)

            async def race(client: SerClient, op: str, key: TurnKey | None = None, **fields: Any) -> dict[str, Any]:
                if op == "fallback":
                    assert key is not None
                    await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(accept(key), loop))
                return await original(client, op, key, **fields)

            monkeypatch.setattr(SerClient, "request", race)
            analyser = SidecarAnalyser({"THERAPY_SER_SOCKET": str(path)})
            used, record = await asyncio.to_thread(analyser.analyze_recording, "member", recording, pcm, "en")
            assert used == "stream"
            assert record["status"] == "ok"
            assert len(model.sessions) == 1
            assert model.sessions[0].closed

    asyncio.run(run())


def test_one_worker_collects_a_live_final_and_closes_clients_while_post_replies_are_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any

    from therapy.memory.store import EmotionRecording
    from therapy.perception import ser_streaming
    from therapy.perception.ser_adapter import EmotionReadings
    from therapy.perception.ser_client import SidecarAnalyser

    async def run() -> None:
        path = tmp_path / "claims.sock"
        release = asyncio.Event()
        held_replies: asyncio.Queue[None] = asyncio.Queue()
        hold_post = True
        send_reply = ser_streaming.send_reply

        async def send(writer: asyncio.StreamWriter, reply: dict[str, Any]) -> None:
            if hold_post and reply["state"] == "result":
                held_replies.put_nowait(None)
                await release.wait()
            await send_reply(writer, reply)

        monkeypatch.setattr(ser_streaming, "send_reply", send)
        model = StreamingModel()
        model.release.set()
        pcm = b"\x01\x80" * 980
        proof: dict[str, Any] = {"samples": len(pcm) // 2, "digest": hashlib.sha256(pcm).hexdigest(), "rate": 16_000}

        def recording(session: str) -> EmotionRecording:
            return EmotionRecording(session, "turn", "generation", "claim", 16_000, len(pcm)//2, proof["digest"])

        loop = asyncio.get_running_loop()
        stores: asyncio.Queue[tuple[str, str]] = asyncio.Queue()

        def store(anchor: str, record: dict[str, Any]) -> int:
            loop.call_soon_threadsafe(stores.put_nowait, (anchor, record["status"]))
            return 1

        async with StreamingService(model).listen(path), SerClient(path) as source:
            readings = EmotionReadings(SidecarAnalyser({
                "THERAPY_SER_SOCKET": str(path), "THERAPY_SER_MAX_CONCURRENT_STREAMS": "1",
            }), store)
            try:
                first = recording("post")
                readings.start(first, pcm, account_id="member", language="pt")
                readings.at_boundary(first, "post")
                await asyncio.wait_for(held_replies.get(), 2)

                hold_post = False
                live = recording("live")
                key = ("member", live.session_id, live.client_turn_id, live.generation)
                await source.request("open", key, rate=16_000)
                await source.request("push_pcm", key, pcm=pcm, seq=0)
                await source.request("accepted_end", key, **proof)
                readings.start(live, pcm, account_id="member", language="en")
                readings.at_boundary(live, "live")
                assert await asyncio.wait_for(stores.get(), 1) == ("live", "ok")
                assert len(model.sessions) == 2

                hold_post = True
                for i in range(3):
                    post = recording(f"held-{i}")
                    readings.start(post, pcm, account_id="member", language="es")
                    readings.at_boundary(post, post.session_id)
                    await asyncio.wait_for(held_replies.get(), 2)

                # One configured live slot, one running POST and two host waiters
                # bound concurrent clients to four. Two more jobs may wait locally.
                for i in range(3):
                    readings.start(recording(f"waiting-{i}"), pcm, account_id="member", language="es")
                assert readings.counts()["dropped.busy"] == 1
                assert readings.at_boundary(recording("waiting-0"), "dropped").status == "busy"
                await asyncio.wait_for(asyncio.to_thread(readings.close), 1)
                assert readings.wait_idle(0)
                assert stores.empty()
            finally:
                release.set()
                await asyncio.to_thread(readings.close)

    asyncio.run(run())
