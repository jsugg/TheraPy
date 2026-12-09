from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from therapy.integrations.pipecat import runtime
from therapy.voice.contracts import WebRTCIceCandidate

# pyright: reportPrivateUsage=false


class CandidatePeer:
    def __init__(self, peer_id: str, *, normal_after_close: bool = False) -> None:
        self.pc_id = peer_id
        self.pc = SimpleNamespace(connectionState="connected")
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.candidates: list[object] = []
        self.terminated = False
        self.normal_after_close = normal_after_close

    async def disconnect(self) -> None:
        self.terminated = True
        self.pc.connectionState = "closed"

    async def add_ice_candidate(self, candidate: object) -> None:
        self.candidates.append(candidate)
        self.entered.set()
        await self.release.wait()
        if self.terminated and not self.normal_after_close:
            raise asyncio.InvalidStateError("closed while adding a candidate")


@pytest.mark.parametrize(
    ("terminate", "normal_after_close"), [(False, False), (True, False), (True, True)]
)
def test_candidate_io_does_not_hold_up_other_gateway_operations(
    monkeypatch: pytest.MonkeyPatch, terminate: bool, normal_after_close: bool
) -> None:
    async def scenario() -> None:
        parsed = object()

        def parse(candidate: WebRTCIceCandidate) -> object:
            assert candidate.sdp_mid == "0"
            return parsed

        monkeypatch.setattr(runtime, "_parsed_candidate", parse)
        gateway = runtime.PipecatVoiceGateway.__new__(runtime.PipecatVoiceGateway)
        gateway._lock = runtime._ObservedLock()
        gateway._closed = False
        gateway._pipeline_connection = None
        peer = CandidatePeer("old", normal_after_close=normal_after_close)
        gateway._pending = peer
        gateway._taking_over = {}
        replacement = CandidatePeer("new")
        posting = asyncio.create_task(gateway.add_ice_candidate(
            "old", WebRTCIceCandidate(candidate="candidate", sdp_mid="0")
        ))
        try:
            await asyncio.wait_for(peer.entered.wait(), 1.0)
            assert not gateway._lock.locked(), "candidate I/O holds the gateway lock"
            async with gateway._lock.held("replace-peer"):
                gateway._pending = replacement
                if terminate:
                    await peer.disconnect()
            peer.release.set()
            assert await posting is (not terminate)
            assert peer.candidates == [parsed]
            assert replacement.candidates == []
        finally:
            peer.release.set()
            await posting

    asyncio.run(scenario())
