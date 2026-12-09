"""Exercise one-sided TURN without importing Pipecat or product code.

The peers exchange only complete SDP documents through atomic files on an
ephemeral volume. Their packets still have exactly one possible cross-network
path: the offerer's allocation on the dual-homed TURN server.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, cast

from aiortc import (
    RTCConfiguration,
    RTCDataChannel,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)

type ProbeMode = Literal["positive", "negative", "silent", "half-open"]
type ProbeRole = Literal["answerer", "offerer"]

SIGNAL_ROOT = Path("/signaling")
TURN_URL = "turn:coturn:3478?transport=udp"
TURN_USERNAME = "therapy"
TURN_CREDENTIAL = "therapy-local"
RESULT_PREFIX = "TOPOLOGY_RESULT="
CHUNK_HEADER = struct.Struct("!I")
SESSION_PATTERN = re.compile(r"[a-z0-9-]{1,64}")


class _Hash(Protocol):
    """Hash operations used while validating the chunk stream."""

    def update(self, data: bytes, /) -> None: ...

    def hexdigest(self) -> str: ...


@dataclass(frozen=True)
class StateTransition:
    """One peer state observed against monotonic and wall clocks."""

    state: str
    elapsed_seconds: float
    unix_seconds: float

    def payload(self) -> dict[str, object]:
        """Return the stable JSON representation."""
        return {
            "state": self.state,
            "elapsed_seconds": self.elapsed_seconds,
            "unix_seconds": self.unix_seconds,
        }


def _transition_list() -> list[StateTransition]:
    """Create a typed mutable transition list for dataclass factories."""
    return []


def _string_list() -> list[str]:
    """Create a typed mutable string list for dataclass factories."""
    return []


def _int_set() -> set[int]:
    """Create a typed mutable integer set for dataclass factories."""
    return set()


@dataclass
class PeerObservation:
    """State transitions and selected-path evidence for one peer."""

    pc: RTCPeerConnection
    ice_states: list[str] = field(init=False)
    connection_states: list[str] = field(init=False)
    ice_state_transitions: list[StateTransition] = field(init=False)
    connection_state_transitions: list[StateTransition] = field(init=False)
    data_channel_state_transitions: list[StateTransition] = field(
        default_factory=_transition_list
    )
    started_at_monotonic: float = field(default_factory=time.monotonic)
    connected: asyncio.Event = field(default_factory=asyncio.Event)
    terminal: asyncio.Event = field(default_factory=asyncio.Event)
    data_channel_open: asyncio.Event = field(default_factory=asyncio.Event)
    data_channel_opened: bool = False
    selected_local_candidate_type: str | None = None
    selected_remote_candidate_type: str | None = None
    dtls_state: str | None = None
    sctp_state: str | None = None

    def __post_init__(self) -> None:
        self.ice_states = [self.pc.iceConnectionState]
        self.connection_states = [self.pc.connectionState]
        self.ice_state_transitions = [self._transition(self.pc.iceConnectionState)]
        self.connection_state_transitions = [self._transition(self.pc.connectionState)]

        def record_ice_state() -> None:
            state = self.pc.iceConnectionState
            self.ice_states.append(state)
            self.ice_state_transitions.append(self._transition(state))
            if state in ("closed", "disconnected", "failed"):
                self.terminal.set()

        def record_connection_state() -> None:
            state = self.pc.connectionState
            self.connection_states.append(state)
            self.connection_state_transitions.append(self._transition(state))
            if state == "connected":
                self.connected.set()
            elif state in ("closed", "disconnected", "failed"):
                self.terminal.set()

        self.pc.on("iceconnectionstatechange", record_ice_state)
        self.pc.on("connectionstatechange", record_connection_state)

    def _transition(self, state: str) -> StateTransition:
        """Timestamp one state relative to probe startup and the Unix epoch."""
        return StateTransition(
            state=state,
            elapsed_seconds=time.monotonic() - self.started_at_monotonic,
            unix_seconds=time.time(),
        )

    def observe_data_channel(self, channel: RTCDataChannel) -> None:
        """Record data-channel opening and closure without closing it."""
        self.data_channel_state_transitions.append(self._transition(channel.readyState))
        if channel.readyState == "open":
            self.data_channel_opened = True
            self.data_channel_open.set()

        def record_open() -> None:
            self.data_channel_opened = True
            self.data_channel_open.set()
            self.data_channel_state_transitions.append(self._transition("open"))

        def record_close() -> None:
            self.data_channel_state_transitions.append(self._transition("closed"))
            self.terminal.set()

        channel.on("open", record_open)
        channel.on("close", record_close)

    def capture_transports(self) -> None:
        """Capture transport state and the nominated candidate pair before close."""
        sctp = self.pc.sctp
        if sctp is None:
            return

        self.sctp_state = sctp.state
        self.dtls_state = sctp.transport.state
        # aiortc 1.14 has no public candidate-pair stats; the image pin owns this seam.
        connection: object = vars(sctp.transport.transport).get("_connection")
        if connection is None:
            return
        nominated: object = vars(connection).get("_nominated")
        if not isinstance(nominated, dict) or not nominated:
            return
        pairs = cast(dict[object, object], nominated)
        pair: object = next(iter(pairs.values()))
        local_candidate: object = getattr(pair, "local_candidate", None)
        remote_candidate: object = getattr(pair, "remote_candidate", None)
        local_type: object = getattr(local_candidate, "type", None)
        remote_type: object = getattr(remote_candidate, "type", None)
        if isinstance(local_type, str):
            self.selected_local_candidate_type = local_type
        if isinstance(remote_type, str):
            self.selected_remote_candidate_type = remote_type


@dataclass
class AnswerState:
    """Validate ordered chunks and acknowledge every message over the channel."""

    expected_chunks: int
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    hasher: _Hash = field(default_factory=hashlib.sha256)
    received_chunks: int = 0
    checksum: str | None = None
    checksum_verified: bool = False
    errors: list[str] = field(default_factory=_string_list)
    channel: RTCDataChannel | None = None

    def fail(self, message: str) -> None:
        """Surface a protocol failure to both peers and unblock the probe."""
        self.errors.append(message)
        if self.channel is not None and self.channel.readyState == "open":
            self.channel.send(f"error:{message}")
        self.finished.set()

    def receive(self, message: str | bytes) -> None:
        """Consume one ordered chunk or protocol-control message."""
        channel = self.channel
        if channel is None:
            self.fail("message arrived before the data channel")
            return

        if isinstance(message, bytes):
            if len(message) <= CHUNK_HEADER.size:
                self.fail("chunk frame is too short")
                return
            sequence = CHUNK_HEADER.unpack_from(message)[0]
            if sequence != self.received_chunks:
                self.fail(f"expected chunk {self.received_chunks}, received {sequence}")
                return
            payload = message[CHUNK_HEADER.size :]
            self.hasher.update(payload)
            self.received_chunks += 1
            channel.send(f"ack:{sequence}:{hashlib.sha256(payload).hexdigest()}")
            return

        if message.startswith("checksum:"):
            checksum = message.removeprefix("checksum:")
            self.checksum = self.hasher.hexdigest()
            self.checksum_verified = (
                self.received_chunks == self.expected_chunks
                and checksum == self.checksum
            )
            if not self.checksum_verified:
                self.fail("final checksum or chunk count did not match")
                return
            channel.send(f"checksum-ack:{checksum}")
            return

        if message.startswith("complete:"):
            checksum = message.removeprefix("complete:")
            if not self.checksum_verified or checksum != self.checksum:
                self.fail("completion checksum did not match")
                return
            channel.send(f"complete-ack:{checksum}")
            self.finished.set()
            return

        self.fail(f"unexpected text message: {message[:32]}")


@dataclass
class OfferState:
    """Send deterministic chunks and verify acknowledgements from the answerer."""

    chunks: tuple[bytes, ...]
    checksum: str
    channel: RTCDataChannel
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    acknowledgements: set[int] = field(default_factory=_int_set)
    checksum_verified: bool = False
    reply_checksum_verified: bool = False
    completion_sent: bool = False
    errors: list[str] = field(default_factory=_string_list)

    def fail(self, message: str) -> None:
        """Record a protocol failure and unblock the probe."""
        self.errors.append(message)
        self.finished.set()

    def send_chunks(self) -> None:
        """Stream all sequenced chunks followed by their aggregate checksum."""
        for sequence, payload in enumerate(self.chunks):
            self.channel.send(CHUNK_HEADER.pack(sequence) + payload)
        self.channel.send(f"checksum:{self.checksum}")

    def receive(self, message: str | bytes) -> None:
        """Validate acknowledgements and finish the bidirectional handshake."""
        if not isinstance(message, str):
            self.fail("offerer received an unexpected binary reply")
            return
        if message.startswith("error:"):
            self.fail(message)
            return
        if message.startswith("ack:"):
            parts = message.split(":", 2)
            try:
                sequence = int(parts[1])
            except (IndexError, ValueError):
                self.fail("malformed chunk acknowledgement")
                return
            if sequence < 0 or sequence >= len(self.chunks):
                self.fail(f"acknowledgement sequence out of range: {sequence}")
                return
            expected = hashlib.sha256(self.chunks[sequence]).hexdigest()
            if len(parts) != 3 or parts[2] != expected:
                self.fail(f"acknowledgement checksum mismatch: {sequence}")
                return
            self.acknowledgements.add(sequence)
            return
        if message.startswith("checksum-ack:"):
            checksum = message.removeprefix("checksum-ack:")
            self.checksum_verified = checksum == self.checksum
            if not self.checksum_verified:
                self.fail("answerer returned the wrong final checksum")
                return
            if len(self.acknowledgements) != len(self.chunks):
                self.fail("final checksum arrived before every acknowledgement")
                return
            self.channel.send(f"complete:{self.checksum}")
            self.completion_sent = True
            return
        if message.startswith("complete-ack:"):
            checksum = message.removeprefix("complete-ack:")
            self.reply_checksum_verified = (
                self.completion_sent and checksum == self.checksum
            )
            if not self.reply_checksum_verified:
                self.fail("completion acknowledgement did not match")
                return
            self.finished.set()
            return
        self.fail(f"unexpected text reply: {message[:32]}")


def _candidate_types(sdp: str) -> list[str]:
    """Return candidate types advertised in an SDP document."""
    candidate_types: list[str] = []
    for line in sdp.splitlines():
        if not line.startswith("a=candidate:"):
            continue
        tokens = line.split()
        try:
            candidate_type = tokens[tokens.index("typ") + 1]
        except (ValueError, IndexError):
            continue
        if candidate_type not in candidate_types:
            candidate_types.append(candidate_type)
    return candidate_types


def _description_payload(description: RTCSessionDescription) -> str:
    """Serialize an SDP description for the file-only signaling channel."""
    return json.dumps(
        {"sdp": description.sdp, "type": description.type},
        separators=(",", ":"),
    )


def _write_atomic(path: Path, content: str) -> None:
    """Publish a complete signaling document with an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


async def _read_description(path: Path, timeout: float) -> RTCSessionDescription:
    """Wait for and validate one SDP document from the other container."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not path.exists():
        if loop.time() >= deadline:
            raise TimeoutError(f"timed out waiting for {path.name}")
        await asyncio.sleep(0.05)

    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    payload = cast(dict[object, object], raw)
    sdp = payload.get("sdp")
    description_type = payload.get("type")
    if not isinstance(sdp, str) or not isinstance(description_type, str):
        raise ValueError(f"{path.name} has invalid SDP fields")
    return RTCSessionDescription(sdp=sdp, type=description_type)


def _make_chunks(count: int, size: int) -> tuple[bytes, ...]:
    """Build deterministic, non-repeating payloads without fixture files."""
    return tuple(
        hashlib.shake_256(f"topology-chunk:{sequence}".encode()).digest(size)
        for sequence in range(count)
    )


def _result(
    *,
    role: ProbeRole,
    mode: ProbeMode,
    observation: PeerObservation,
    success: bool,
    error: str | None,
    offer_candidate_types: list[str],
    chunks_sent: int,
    chunks_received: int,
    acknowledgements_received: int,
    checksum_verified: bool,
    reply_checksum_verified: bool,
    connected_within_window: bool,
) -> dict[str, object]:
    """Build the stable JSON contract consumed by the host-side tests."""
    return {
        "role": role,
        "mode": mode,
        "success": success,
        "error": error,
        "offer_candidate_types": offer_candidate_types,
        "selected_local_candidate_type": (observation.selected_local_candidate_type),
        "selected_remote_candidate_type": (observation.selected_remote_candidate_type),
        "ice_states": observation.ice_states,
        "connection_states": observation.connection_states,
        "ice_state_transitions": [
            transition.payload() for transition in observation.ice_state_transitions
        ],
        "connection_state_transitions": [
            transition.payload()
            for transition in observation.connection_state_transitions
        ],
        "data_channel_state_transitions": [
            transition.payload()
            for transition in observation.data_channel_state_transitions
        ],
        "dtls_state": observation.dtls_state,
        "sctp_state": observation.sctp_state,
        "data_channel_opened": observation.data_channel_opened,
        "connected_within_window": connected_within_window,
        "chunks_sent": chunks_sent,
        "chunks_received": chunks_received,
        "acknowledgements_received": acknowledgements_received,
        "checksum_verified": checksum_verified,
        "reply_checksum_verified": reply_checksum_verified,
    }


async def _run_answerer(
    session_dir: Path,
    mode: ProbeMode,
    timeout: float,
    chunk_count: int,
) -> dict[str, object]:
    """Run the host-only peer on server_net."""
    pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
    observation = PeerObservation(pc)
    state = AnswerState(expected_chunks=chunk_count)

    def on_datachannel(channel: RTCDataChannel) -> None:
        if channel.label != "topology" or not channel.ordered:
            state.fail("data channel is not the ordered topology channel")
            return
        state.channel = channel
        observation.observe_data_channel(channel)

        def on_open() -> None:
            _write_atomic(
                session_dir / "answerer-open.json",
                json.dumps({"opened_at_unix_seconds": time.time()}),
            )

        channel.on("open", on_open)
        channel.on("message", state.receive)
        if channel.readyState == "open":
            on_open()

    pc.on("datachannel", on_datachannel)

    try:
        offer = await _read_description(session_dir / "offer.json", timeout)
        await pc.setRemoteDescription(offer)
        await pc.setLocalDescription(await pc.createAnswer())
        answer = pc.localDescription
        _write_atomic(session_dir / "answer.json", _description_payload(answer))

        if mode == "positive":
            await asyncio.wait_for(state.finished.wait(), timeout=timeout)
            observation.capture_transports()
            await asyncio.sleep(0.25)
            connected_within_window = observation.connected.is_set()
            success = (
                not state.errors
                and observation.data_channel_opened
                and state.received_chunks == chunk_count
                and state.checksum_verified
            )
        elif mode == "negative":
            try:
                await asyncio.wait_for(
                    observation.connected.wait(),
                    timeout=timeout,
                )
            except TimeoutError:
                pass
            connected_within_window = observation.connected.is_set()
            success = (
                not connected_within_window and not observation.data_channel_opened
            )
            observation.capture_transports()
        elif mode == "silent":
            try:
                await asyncio.wait_for(observation.terminal.wait(), timeout=timeout)
            except TimeoutError:
                pass
            if observation.terminal.is_set():
                _write_atomic(
                    session_dir / "answerer-terminal.json",
                    json.dumps({"terminal_at_unix_seconds": time.time()}),
                )
            connected_within_window = observation.connected.is_set()
            success = not state.errors
            observation.capture_transports()
        else:
            await asyncio.sleep(timeout + 2.0)
            connected_within_window = observation.connected.is_set()
            success = not state.errors
            observation.capture_transports()

        return _result(
            role="answerer",
            mode=mode,
            observation=observation,
            success=success,
            error="; ".join(state.errors) or None,
            offer_candidate_types=[],
            chunks_sent=0,
            chunks_received=state.received_chunks,
            acknowledgements_received=0,
            checksum_verified=state.checksum_verified,
            reply_checksum_verified=False,
            connected_within_window=connected_within_window,
        )
    finally:
        await pc.close()


async def _run_offerer(
    session_dir: Path,
    mode: ProbeMode,
    timeout: float,
    chunk_count: int,
    chunk_size: int,
    turn_url: str,
) -> dict[str, object]:
    """Run the TURN-configured or host-only peer on client_net."""
    ice_servers = (
        [
            RTCIceServer(
                urls=[turn_url],
                username=TURN_USERNAME,
                credential=TURN_CREDENTIAL,
            )
        ]
        if mode != "negative"
        else []
    )
    pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))
    observation = PeerObservation(pc)
    channel = pc.createDataChannel("topology", ordered=True)
    observation.observe_data_channel(channel)
    chunks = _make_chunks(chunk_count, chunk_size)
    checksum = hashlib.sha256(b"".join(chunks)).hexdigest()
    state = OfferState(chunks=chunks, checksum=checksum, channel=channel)

    def on_open() -> None:
        _write_atomic(
            session_dir / "offerer-open.json",
            json.dumps({"opened_at_unix_seconds": time.time()}),
        )
        if mode == "positive":
            state.send_chunks()

    channel.on("open", on_open)
    channel.on("message", state.receive)

    try:
        await pc.setLocalDescription(await pc.createOffer())
        offer = pc.localDescription
        offer_candidate_types = _candidate_types(offer.sdp)
        _write_atomic(session_dir / "offer.json", _description_payload(offer))
        answer = await _read_description(session_dir / "answer.json", timeout)
        await pc.setRemoteDescription(answer)

        if mode == "positive":
            await asyncio.wait_for(state.finished.wait(), timeout=timeout)
            connected_within_window = observation.connected.is_set()
            success = (
                not state.errors
                and observation.data_channel_opened
                and len(state.acknowledgements) == chunk_count
                and state.checksum_verified
                and state.reply_checksum_verified
            )
        elif mode == "negative":
            try:
                await asyncio.wait_for(
                    observation.connected.wait(),
                    timeout=timeout,
                )
            except TimeoutError:
                pass
            connected_within_window = observation.connected.is_set()
            success = (
                not connected_within_window and not observation.data_channel_opened
            )
        elif mode == "silent":
            try:
                await asyncio.wait_for(observation.terminal.wait(), timeout=timeout)
            except TimeoutError:
                pass
            if observation.terminal.is_set():
                _write_atomic(
                    session_dir / "offerer-terminal.json",
                    json.dumps({"terminal_at_unix_seconds": time.time()}),
                )
            connected_within_window = observation.connected.is_set()
            success = not state.errors
        else:
            await asyncio.sleep(timeout)
            connected_within_window = observation.connected.is_set()
            success = not state.errors

        observation.capture_transports()
        return _result(
            role="offerer",
            mode=mode,
            observation=observation,
            success=success,
            error="; ".join(state.errors) or None,
            offer_candidate_types=offer_candidate_types,
            chunks_sent=chunk_count if mode == "positive" else 0,
            chunks_received=0,
            acknowledgements_received=len(state.acknowledgements),
            checksum_verified=state.checksum_verified,
            reply_checksum_verified=state.reply_checksum_verified,
            connected_within_window=connected_within_window,
        )
    finally:
        await pc.close()


def _error_result(role: ProbeRole, mode: ProbeMode, error: str) -> dict[str, object]:
    """Return the full result shape for startup or signaling failures."""
    return {
        "role": role,
        "mode": mode,
        "success": False,
        "error": error,
        "offer_candidate_types": [],
        "selected_local_candidate_type": None,
        "selected_remote_candidate_type": None,
        "ice_states": [],
        "connection_states": [],
        "ice_state_transitions": [],
        "connection_state_transitions": [],
        "data_channel_state_transitions": [],
        "dtls_state": None,
        "sctp_state": None,
        "data_channel_opened": False,
        "connected_within_window": False,
        "chunks_sent": 0,
        "chunks_received": 0,
        "acknowledgements_received": 0,
        "checksum_verified": False,
        "reply_checksum_verified": False,
    }


def _parse_args() -> argparse.Namespace:
    """Parse and validate the probe's bounded runtime controls."""
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("answerer", "offerer"))
    parser.add_argument(
        "--mode",
        choices=("positive", "negative", "silent", "half-open"),
        required=True,
    )
    parser.add_argument("--session", required=True)
    parser.add_argument("--timeout", type=float, default=12.0)
    parser.add_argument("--chunks", type=int, default=24)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--turn-url", default=TURN_URL)
    args = parser.parse_args()
    if SESSION_PATTERN.fullmatch(args.session) is None:
        parser.error("--session must contain 1-64 lowercase letters, digits, or dashes")
    if not 1.0 <= args.timeout <= 60.0:
        parser.error("--timeout must be between 1 and 60 seconds")
    if not 1 <= args.chunks <= 1024:
        parser.error("--chunks must be between 1 and 1024")
    if not 1 <= args.chunk_size <= 65531:
        parser.error("--chunk-size must be between 1 and 65531 bytes")
    return args


async def _run(args: argparse.Namespace) -> dict[str, object]:
    """Dispatch the selected peer role."""
    role = cast(ProbeRole, args.role)
    mode = cast(ProbeMode, args.mode)
    session_dir = SIGNAL_ROOT / cast(str, args.session)
    timeout = cast(float, args.timeout)
    chunk_count = cast(int, args.chunks)
    if role == "answerer":
        return await _run_answerer(session_dir, mode, timeout, chunk_count)
    return await _run_offerer(
        session_dir,
        mode,
        timeout,
        chunk_count,
        cast(int, args.chunk_size),
        cast(str, args.turn_url),
    )


def main() -> int:
    """Run one peer and emit one machine-readable result line."""
    args = _parse_args()
    role = cast(ProbeRole, args.role)
    mode = cast(ProbeMode, args.mode)
    try:
        result = asyncio.run(_run(args))
    except Exception as exc:
        result = _error_result(role, mode, f"{type(exc).__name__}: {exc}")
    print(f"{RESULT_PREFIX}{json.dumps(result, sort_keys=True)}", flush=True)
    return 0 if result["success"] is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
