"""File-controlled UDP/TCP fault-injection proxy for the topology lane."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import struct
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

type Direction = Literal["client_to_turn", "turn_to_client"]
type DirectionSelector = Literal["both", "client_to_turn", "turn_to_client"]
type Protocol = Literal["tcp", "udp"]

DEFAULT_CONTROL_FILE = Path("/signaling/turn-edge-control.json")
DEFAULT_STATUS_FILE = Path("/signaling/turn-edge-status.json")
STUN_MAGIC_COOKIE = b"\x21\x12\xa4\x42"
TURN_CHANNEL_HEADER = struct.Struct("!HH")
CONTROL_POLL_SECONDS = 0.05
MAX_UDP_CLIENTS = 64


@dataclass(frozen=True)
class EdgeConfig:
    """Validated fault policy loaded atomically from the signaling volume."""

    revision: str
    block_udp: bool = False
    block_tcp: bool = False
    delay_ms: float = 0.0
    stall_after_seconds: float | None = None
    stall_direction: DirectionSelector = "both"
    encrypted_packet_limit: int | None = None
    encrypted_cutoff_direction: DirectionSelector = "both"


@dataclass
class DirectionCounters:
    """Traffic counters for one protocol and direction."""

    received_packets: int = 0
    received_bytes: int = 0
    forwarded_packets: int = 0
    forwarded_bytes: int = 0
    dropped_packets: int = 0
    dropped_bytes: int = 0


@dataclass
class EdgeCounters:
    """Counters reset whenever a new control revision becomes active."""

    udp_client_to_turn: DirectionCounters
    udp_turn_to_client: DirectionCounters
    tcp_client_to_turn: DirectionCounters
    tcp_turn_to_client: DirectionCounters
    tcp_connections: int = 0
    tcp_blocked_connections: int = 0
    encrypted_packets_seen: int = 0
    encrypted_packets_forwarded: int = 0
    encrypted_packets_dropped: int = 0

    @classmethod
    def create(cls) -> EdgeCounters:
        """Create empty counters without sharing mutable instances."""
        return cls(
            udp_client_to_turn=DirectionCounters(),
            udp_turn_to_client=DirectionCounters(),
            tcp_client_to_turn=DirectionCounters(),
            tcp_turn_to_client=DirectionCounters(),
        )


def _atomic_json_write(path: Path, payload: Mapping[str, object]) -> None:
    """Write one complete JSON document with an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def _required_bool(payload: Mapping[str, object], name: str) -> bool:
    """Read a required boolean control value."""
    value = payload.get(name)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _required_string(payload: Mapping[str, object], name: str) -> str:
    """Read a required string control value."""
    value = payload.get(name)
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _optional_float(
    payload: Mapping[str, object],
    name: str,
    *,
    maximum: float,
) -> float | None:
    """Read a nullable non-negative finite float control value."""
    value = payload.get(name)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number or null")
    number = float(value)
    if not 0.0 <= number <= maximum:
        raise ValueError(f"{name} must be between 0 and {maximum:g}")
    return number


def _optional_int(payload: Mapping[str, object], name: str) -> int | None:
    """Read a nullable bounded non-negative integer control value."""
    value = payload.get(name)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer or null")
    if not 0 <= value <= 10_000:
        raise ValueError(f"{name} must be between 0 and 10000")
    return value


def _direction_selector(
    payload: Mapping[str, object],
    name: str,
) -> DirectionSelector:
    """Read a validated direction selector."""
    value = _required_string(payload, name)
    if value not in ("both", "client_to_turn", "turn_to_client"):
        raise ValueError(f"{name} has an unsupported direction: {value!r}")
    return value


def _parse_config(raw: object) -> EdgeConfig:
    """Validate the complete external control-file boundary."""
    if not isinstance(raw, dict):
        raise ValueError("edge control must be a JSON object")
    untyped_payload = cast(dict[object, object], raw)
    if not all(isinstance(key, str) for key in untyped_payload):
        raise ValueError("edge control keys must be strings")
    payload = cast(dict[str, object], untyped_payload)
    expected = {
        "revision",
        "block_udp",
        "block_tcp",
        "delay_ms",
        "stall_after_seconds",
        "stall_direction",
        "encrypted_packet_limit",
        "encrypted_cutoff_direction",
    }
    if set(payload) != expected:
        raise ValueError(
            f"edge control keys must be exactly {sorted(expected)!r}, "
            f"received {sorted(payload)!r}"
        )
    revision = _required_string(payload, "revision")
    if not revision or len(revision) > 128:
        raise ValueError("revision must contain 1-128 characters")
    delay_ms = _optional_float(payload, "delay_ms", maximum=60_000.0)
    if delay_ms is None:
        raise ValueError("delay_ms must not be null")
    return EdgeConfig(
        revision=revision,
        block_udp=_required_bool(payload, "block_udp"),
        block_tcp=_required_bool(payload, "block_tcp"),
        delay_ms=delay_ms,
        stall_after_seconds=_optional_float(
            payload,
            "stall_after_seconds",
            maximum=60.0,
        ),
        stall_direction=_direction_selector(payload, "stall_direction"),
        encrypted_packet_limit=_optional_int(payload, "encrypted_packet_limit"),
        encrypted_cutoff_direction=_direction_selector(
            payload,
            "encrypted_cutoff_direction",
        ),
    )


def _matches_direction(selector: DirectionSelector, direction: Direction) -> bool:
    """Return whether a directional policy applies to one packet."""
    return selector == "both" or selector == direction


def _is_encrypted_channel_data(data: bytes) -> bool:
    """Identify TURN ChannelData whose inner datagram is not an ICE/STUN packet."""
    if len(data) < TURN_CHANNEL_HEADER.size or data[0] & 0xC0 != 0x40:
        return False
    _, payload_length = TURN_CHANNEL_HEADER.unpack_from(data)
    payload = data[TURN_CHANNEL_HEADER.size : TURN_CHANNEL_HEADER.size + payload_length]
    if len(payload) != payload_length:
        return False
    is_stun = (
        len(payload) >= 20
        and payload[0] & 0xC0 == 0
        and payload[4:8] == STUN_MAGIC_COOKIE
    )
    return not is_stun


class EdgePolicy:
    """Watch the control file and publish active-policy traffic evidence."""

    def __init__(self, control_file: Path, status_file: Path) -> None:
        self._control_file = control_file
        self._status_file = status_file
        self.config = EdgeConfig(revision="default")
        self.loaded_at_monotonic = time.monotonic()
        self.loaded_at_unix_seconds = time.time()
        self.counters = EdgeCounters.create()
        self._publish()

    async def watch(self) -> None:
        """Poll for atomic control revisions until the service is cancelled."""
        while True:
            self._reload()
            await asyncio.sleep(CONTROL_POLL_SECONDS)

    def _reload(self) -> None:
        if not self._control_file.exists():
            return
        raw: object = json.loads(self._control_file.read_text(encoding="utf-8"))
        config = _parse_config(raw)
        if config.revision == self.config.revision:
            return
        self.config = config
        self.loaded_at_monotonic = time.monotonic()
        self.loaded_at_unix_seconds = time.time()
        self.counters = EdgeCounters.create()
        self._publish()

    def _publish(self) -> None:
        payload: dict[str, object] = {
            "config": asdict(self.config),
            "loaded_at_unix_seconds": self.loaded_at_unix_seconds,
            "counters": asdict(self.counters),
        }
        _atomic_json_write(self._status_file, payload)

    def record_received(
        self,
        protocol: Protocol,
        direction: Direction,
        data: bytes,
    ) -> None:
        """Record ingress before applying the active policy."""
        counters = self._direction_counters(protocol, direction)
        counters.received_packets += 1
        counters.received_bytes += len(data)
        self._publish()

    def record_forwarded(
        self,
        protocol: Protocol,
        direction: Direction,
        data: bytes,
    ) -> None:
        """Record successfully forwarded traffic."""
        counters = self._direction_counters(protocol, direction)
        counters.forwarded_packets += 1
        counters.forwarded_bytes += len(data)
        self._publish()

    def record_dropped(
        self,
        protocol: Protocol,
        direction: Direction,
        data: bytes,
    ) -> None:
        """Record silently discarded traffic."""
        counters = self._direction_counters(protocol, direction)
        counters.dropped_packets += 1
        counters.dropped_bytes += len(data)
        self._publish()

    def record_tcp_connection(self, *, blocked: bool) -> None:
        """Record an accepted TCP connection and whether policy rejected it."""
        self.counters.tcp_connections += 1
        if blocked:
            self.counters.tcp_blocked_connections += 1
        self._publish()

    def _direction_counters(
        self,
        protocol: Protocol,
        direction: Direction,
    ) -> DirectionCounters:
        name = f"{protocol}_{direction}"
        return cast(DirectionCounters, getattr(self.counters, name))

    def is_blocked(self, protocol: Protocol) -> bool:
        """Return whether the active policy blocks an entire protocol."""
        return self.config.block_udp if protocol == "udp" else self.config.block_tcp

    def is_stalled(self, direction: Direction) -> bool:
        """Return whether the timed cutoff is active for this direction."""
        cutoff = self.config.stall_after_seconds
        return (
            cutoff is not None
            and _matches_direction(self.config.stall_direction, direction)
            and time.monotonic() - self.loaded_at_monotonic >= cutoff
        )

    def encrypted_cutoff_drops(self, direction: Direction, data: bytes) -> bool:
        """Apply the packet-count cutoff only to encrypted TURN ChannelData."""
        limit = self.config.encrypted_packet_limit
        if (
            limit is None
            or not _matches_direction(
                self.config.encrypted_cutoff_direction,
                direction,
            )
            or not _is_encrypted_channel_data(data)
        ):
            return False
        self.counters.encrypted_packets_seen += 1
        if self.counters.encrypted_packets_forwarded >= limit:
            self.counters.encrypted_packets_dropped += 1
            self._publish()
            return True
        self.counters.encrypted_packets_forwarded += 1
        self._publish()
        return False


class UdpUpstreamProtocol(asyncio.DatagramProtocol):
    """Return one upstream TURN socket's datagrams to its original client."""

    def __init__(
        self,
        edge: TurnEdge,
        client_address: tuple[str, int],
    ) -> None:
        self._edge = edge
        self._client_address = client_address
        self.transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = cast(asyncio.DatagramTransport, transport)

    def datagram_received(
        self,
        data: bytes,
        addr: tuple[str | object, int],
    ) -> None:
        del addr
        asyncio.create_task(
            self._edge.forward_udp_to_client(data, self._client_address)
        )


class UdpListenerProtocol(asyncio.DatagramProtocol):
    """Accept client-side UDP traffic for forwarding to coturn."""

    def __init__(self, edge: TurnEdge) -> None:
        self._edge = edge
        self.transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = cast(asyncio.DatagramTransport, transport)

    def datagram_received(
        self,
        data: bytes,
        addr: tuple[str | object, int],
    ) -> None:
        if not isinstance(addr[0], str):
            return
        client_address = (addr[0], addr[1])
        asyncio.create_task(self._edge.forward_udp_to_turn(data, client_address))


class TurnEdge:
    """Own UDP sessions, TCP pumps, and one active fault policy."""

    def __init__(
        self,
        *,
        listen_host: str,
        listen_port: int,
        upstream_host: str,
        upstream_port: int,
        control_file: Path,
        status_file: Path,
    ) -> None:
        self._listen_host = listen_host
        self._listen_port = listen_port
        self._upstream_host = upstream_host
        self._upstream_port = upstream_port
        self._policy = EdgePolicy(control_file, status_file)
        self._udp_listener = UdpListenerProtocol(self)
        self._udp_sessions: dict[tuple[str, int], UdpUpstreamProtocol] = {}
        self._udp_session_lock = asyncio.Lock()
        self._udp_client_locks: dict[tuple[str, int], asyncio.Lock] = {}
        self._udp_return_locks: dict[tuple[str, int], asyncio.Lock] = {}

    async def run(self) -> None:
        """Serve both transports until cancelled or the control file is invalid."""
        loop = asyncio.get_running_loop()
        udp_transport, _ = await loop.create_datagram_endpoint(
            lambda: self._udp_listener,
            local_addr=(self._listen_host, self._listen_port),
        )
        tcp_server = await asyncio.start_server(
            self._handle_tcp_client,
            host=self._listen_host,
            port=self._listen_port,
        )
        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self._policy.watch())
                tasks.create_task(tcp_server.serve_forever())
        finally:
            tcp_server.close()
            await tcp_server.wait_closed()
            udp_transport.close()
            for session in self._udp_sessions.values():
                if session.transport is not None:
                    session.transport.close()

    async def _udp_session(
        self,
        client_address: tuple[str, int],
    ) -> UdpUpstreamProtocol | None:
        session = self._udp_sessions.get(client_address)
        if session is not None:
            return session
        async with self._udp_session_lock:
            session = self._udp_sessions.get(client_address)
            if session is not None:
                return session
            if len(self._udp_sessions) >= MAX_UDP_CLIENTS:
                return None
            loop = asyncio.get_running_loop()
            _, protocol = await loop.create_datagram_endpoint(
                lambda: UdpUpstreamProtocol(self, client_address),
                remote_addr=(self._upstream_host, self._upstream_port),
            )
            session = protocol
            self._udp_sessions[client_address] = session
            self._udp_client_locks[client_address] = asyncio.Lock()
            self._udp_return_locks[client_address] = asyncio.Lock()
            return session

    async def forward_udp_to_turn(
        self,
        data: bytes,
        client_address: tuple[str, int],
    ) -> None:
        """Forward one client datagram in order through its upstream socket."""
        session = await self._udp_session(client_address)
        if session is None or session.transport is None:
            self._policy.record_received("udp", "client_to_turn", data)
            self._policy.record_dropped("udp", "client_to_turn", data)
            return
        lock = self._udp_client_locks[client_address]
        async with lock:
            if await self._drop_or_delay("udp", "client_to_turn", data):
                return
            session.transport.sendto(data)
            self._policy.record_forwarded("udp", "client_to_turn", data)

    async def forward_udp_to_client(
        self,
        data: bytes,
        client_address: tuple[str, int],
    ) -> None:
        """Forward one coturn datagram back to its original client in order."""
        listener = self._udp_listener.transport
        if listener is None:
            return
        lock = self._udp_return_locks[client_address]
        async with lock:
            if await self._drop_or_delay("udp", "turn_to_client", data):
                return
            listener.sendto(data, client_address)
            self._policy.record_forwarded("udp", "turn_to_client", data)

    async def _drop_or_delay(
        self,
        protocol: Protocol,
        direction: Direction,
        data: bytes,
    ) -> bool:
        self._policy.record_received(protocol, direction, data)
        if (
            self._policy.is_blocked(protocol)
            or self._policy.is_stalled(direction)
            or self._policy.encrypted_cutoff_drops(direction, data)
        ):
            self._policy.record_dropped(protocol, direction, data)
            return True
        if protocol == "udp" and self._policy.config.delay_ms > 0:
            await asyncio.sleep(self._policy.config.delay_ms / 1000)
        return False

    async def _handle_tcp_client(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        blocked = self._policy.is_blocked("tcp")
        self._policy.record_tcp_connection(blocked=blocked)
        if blocked:
            client_writer.close()
            await client_writer.wait_closed()
            return
        delay_seconds = self._policy.config.delay_ms / 1000
        if delay_seconds > 0:
            await asyncio.sleep(delay_seconds)
        try:
            upstream_reader, upstream_writer = await asyncio.wait_for(
                asyncio.open_connection(self._upstream_host, self._upstream_port),
                timeout=5.0,
            )
        except (OSError, TimeoutError):
            client_writer.close()
            await client_writer.wait_closed()
            return

        pumps = (
            asyncio.create_task(
                self._pump_tcp(
                    client_reader,
                    upstream_writer,
                    "client_to_turn",
                )
            ),
            asyncio.create_task(
                self._pump_tcp(
                    upstream_reader,
                    client_writer,
                    "turn_to_client",
                )
            ),
        )
        try:
            _, pending = await asyncio.wait(
                pumps,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        finally:
            upstream_writer.close()
            client_writer.close()
            await asyncio.gather(
                upstream_writer.wait_closed(),
                client_writer.wait_closed(),
                return_exceptions=True,
            )

    async def _pump_tcp(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        direction: Direction,
    ) -> None:
        while data := await reader.read(65_536):
            if await self._drop_or_delay("tcp", direction, data):
                continue
            writer.write(data)
            await writer.drain()
            self._policy.record_forwarded("tcp", direction, data)


def _configure(args: argparse.Namespace) -> int:
    """Write one complete control revision for the running edge."""
    revision = cast(str | None, args.revision) or uuid.uuid4().hex
    config = EdgeConfig(
        revision=revision,
        block_udp=cast(bool, args.block_udp),
        block_tcp=cast(bool, args.block_tcp),
        delay_ms=cast(float, args.delay_ms),
        stall_after_seconds=cast(float | None, args.stall_after_seconds),
        stall_direction=cast(DirectionSelector, args.stall_direction),
        encrypted_packet_limit=cast(int | None, args.encrypted_packet_limit),
        encrypted_cutoff_direction=cast(
            DirectionSelector,
            args.encrypted_cutoff_direction,
        ),
    )
    _atomic_json_write(cast(Path, args.control_file), asdict(config))
    print(json.dumps(asdict(config), sort_keys=True), flush=True)
    return 0


def _status(args: argparse.Namespace) -> int:
    """Print the edge's last atomically published status."""
    status_file = cast(Path, args.status_file)
    if not status_file.exists():
        raise FileNotFoundError(f"edge status does not exist: {status_file}")
    print(status_file.read_text(encoding="utf-8"), end="", flush=True)
    return 0


def _serve(args: argparse.Namespace) -> int:
    """Run the forwarding service."""
    edge = TurnEdge(
        listen_host=cast(str, args.listen_host),
        listen_port=cast(int, args.listen_port),
        upstream_host=cast(str, args.upstream_host),
        upstream_port=cast(int, args.upstream_port),
        control_file=cast(Path, args.control_file),
        status_file=cast(Path, args.status_file),
    )
    asyncio.run(edge.run())
    return 0


def _parse_args() -> argparse.Namespace:
    """Parse bounded service and control commands."""
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve")
    serve.add_argument("--listen-host", default="0.0.0.0")
    serve.add_argument("--listen-port", type=int, default=3478)
    serve.add_argument("--upstream-host", default="coturn")
    serve.add_argument("--upstream-port", type=int, default=3478)
    serve.add_argument("--control-file", type=Path, default=DEFAULT_CONTROL_FILE)
    serve.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_FILE)

    configure = subparsers.add_parser("configure")
    configure.add_argument("--control-file", type=Path, default=DEFAULT_CONTROL_FILE)
    configure.add_argument("--revision")
    configure.add_argument("--block-udp", action="store_true")
    configure.add_argument("--block-tcp", action="store_true")
    configure.add_argument("--delay-ms", type=float, default=0.0)
    configure.add_argument("--stall-after-seconds", type=float)
    configure.add_argument(
        "--stall-direction",
        choices=("both", "client_to_turn", "turn_to_client"),
        default="both",
    )
    configure.add_argument("--encrypted-packet-limit", type=int)
    configure.add_argument(
        "--encrypted-cutoff-direction",
        choices=("both", "client_to_turn", "turn_to_client"),
        default="both",
    )

    status = subparsers.add_parser("status")
    status.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_FILE)

    args = parser.parse_args()
    for name in ("listen_port", "upstream_port"):
        value = getattr(args, name, None)
        if value is not None and not 1 <= value <= 65_535:
            parser.error(f"--{name.replace('_', '-')} must be between 1 and 65535")
    delay_ms = getattr(args, "delay_ms", 0.0)
    if not 0.0 <= delay_ms <= 60_000.0:
        parser.error("--delay-ms must be between 0 and 60000")
    stall_after = getattr(args, "stall_after_seconds", None)
    if stall_after is not None and not 0.0 <= stall_after <= 60.0:
        parser.error("--stall-after-seconds must be between 0 and 60")
    packet_limit = getattr(args, "encrypted_packet_limit", None)
    if packet_limit is not None and not 0 <= packet_limit <= 10_000:
        parser.error("--encrypted-packet-limit must be between 0 and 10000")
    return args


def main() -> int:
    """Dispatch the selected edge command."""
    args = _parse_args()
    command = cast(str, args.command)
    if command == "configure":
        return _configure(args)
    if command == "status":
        return _status(args)
    return _serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
