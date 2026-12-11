"""STUN protocol/readiness controls with fake sockets and clocks only."""

from __future__ import annotations

import json
import struct
from collections import deque
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def response(
    request: bytes,
    *,
    cookie: int = 0x2112A442,
    transaction: bytes | None = None,
    kind: int = 0x0101,
    body: bytes = b"",
    length: int | None = None,
) -> bytes:
    return (
        struct.pack(
            "!HHI12s",
            kind,
            len(body) if length is None else length,
            cookie,
            request[8:20] if transaction is None else transaction,
        )
        + body
    )


class FakeSocket:
    def __init__(
        self,
        builder: Callable[[bytes], list[bytes | Exception]],
        *,
        clock: Clock | None = None,
        read_delay: float = 0.0,
    ) -> None:
        self.builder = builder
        self.clock = clock
        self.read_delay = read_delay
        self.parts: deque[bytes | Exception] = deque()
        self.requests: list[bytes] = []
        self.address: tuple[str, int] | None = None
        self.timeouts: list[float] = []
        self.closed = 0
        self.recv_calls = 0

    def settimeout(self, value: float) -> None:
        self.timeouts.append(value)

    def connect(self, address: tuple[str, int]) -> None:
        self.address = address

    def send(self, packet: bytes) -> int:
        self.requests.append(packet)
        self.parts = deque(self.builder(packet))
        return len(packet)

    def sendall(self, packet: bytes) -> None:
        self.send(packet)

    def recv(self, size: int) -> bytes:
        self.recv_calls += 1
        if self.clock is not None:
            self.clock.now += self.read_delay
        part = self.parts.popleft() if self.parts else b""
        if isinstance(part, Exception):
            raise part
        if len(part) > size:
            self.parts.appendleft(part[size:])
        return part[:size]

    def close(self) -> None:
        self.closed += 1


def probe(
    protocol: str, fake: FakeSocket, *, clock: Clock | None = None, timeout: float = 1.0
) -> dict[str, Any]:
    from tests.scripts import probe_turn_readiness as module

    def factory(_family: int, _kind: int) -> Any:
        return fake

    return module.probe_endpoint(
        module.Endpoint(protocol, 3478),
        timeout_s=timeout,
        socket_factory=factory,
        clock=clock or Clock(),
        transaction_factory=lambda size: b"t" * size,
    )


@pytest.mark.parametrize("protocol", ["udp", "tcp"])
def test_one_binding_request_and_valid_fragmented_response_close_the_socket(
    protocol: str,
) -> None:
    def build(packet: bytes) -> list[bytes | Exception]:
        frame = response(packet, body=struct.pack("!HH", 0x8022, 1) + b"s\0\0\0")
        return (
            [frame]
            if protocol == "udp"
            else [frame[:3], frame[3:11], frame[11:22], frame[22:]]
        )

    fake = FakeSocket(build)
    result = probe(protocol, fake)
    assert result["ok"] is True, result
    assert all(value is True for value in result["checks"].values())
    assert result["error"] is None
    assert result["duration_ms"] is not None
    assert fake.closed == 1
    assert fake.address == ("127.0.0.1", 3478)
    assert len(fake.requests) == 1
    assert struct.unpack("!HHI12s", fake.requests[0]) == (
        0x0001,
        0,
        0x2112A442,
        b"t" * 12,
    )


@pytest.mark.parametrize(
    "bad",
    [
        "cookie",
        "transaction",
        "error-response",
        "request-type",
        "short-header",
        "truncated-body",
        "trailing-bytes",
        "unaligned-length",
        "bad-attribute",
        "oversized",
    ],
)
def test_malformed_or_unrelated_udp_response_is_failure_with_no_retry(bad: str) -> None:
    def build(packet: bytes) -> list[bytes | Exception]:
        variants = {
            "cookie": response(packet, cookie=0),
            "transaction": response(packet, transaction=b"x" * 12),
            "error-response": response(packet, kind=0x0111),
            "request-type": response(packet, kind=0x0001),
            "short-header": response(packet)[:19],
            "truncated-body": response(packet, length=4),
            "trailing-bytes": response(packet) + b"xxxx",
            "unaligned-length": response(packet, body=b"abc"),
            "bad-attribute": response(packet, body=struct.pack("!HH", 1, 8)),
            "oversized": response(packet) + b"x" * 65533,
        }
        return [variants[bad]]

    fake = FakeSocket(build)
    result = probe("udp", fake)
    assert result["ok"] is False, (bad, result)
    assert result["error"] is not None
    assert fake.closed == 1
    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    "failure", ["header-eof", "body-eof", "timeout", "oversized-header"]
)
def test_tcp_eof_timeout_and_oversized_declared_length_are_closed_failures(
    failure: str,
) -> None:
    def build(packet: bytes) -> list[bytes | Exception]:
        if failure == "header-eof":
            return [response(packet)[:7], b""]
        if failure == "body-eof":
            return [response(packet, length=4), b""]
        if failure == "timeout":
            return [TimeoutError("read deadline")]
        return [response(packet, length=65535)]

    fake = FakeSocket(build)
    result = probe("tcp", fake)
    assert result["ok"] is False, result
    assert result["error"] is not None
    assert fake.closed == 1
    assert len(fake.requests) == 1


def test_trickle_reads_cannot_reset_the_original_absolute_deadline() -> None:
    clock = Clock()

    def build(packet: bytes) -> list[bytes | Exception]:
        frame = response(packet, body=struct.pack("!HH", 0x8022, 0))
        return [frame[:20], frame[20:22], frame[22:]]

    fake = FakeSocket(build, clock=clock, read_delay=0.4)
    result = probe("tcp", fake, clock=clock, timeout=1.0)
    print(
        json.dumps(
            {
                "result": result,
                "elapsed_s": clock.now,
                "timeouts": fake.timeouts,
                "recv_calls": fake.recv_calls,
            },
            sort_keys=True,
        )
    )
    assert result["ok"] is False, result
    assert result["error"]["type"] == "TimeoutError"
    assert fake.recv_calls == 3
    assert min(fake.timeouts) < 0.3
    assert fake.closed == 1
    assert len(fake.requests) == 1


def test_socket_creation_failure_has_explicit_error_and_unobserved_checks() -> None:
    from tests.scripts import probe_turn_readiness as module

    def factory(_family: int, _kind: int) -> Any:
        raise OSError("socket unavailable")

    result = module.probe_endpoint(
        module.Endpoint("udp", 3478),
        socket_factory=factory,
        clock=Clock(),
        transaction_factory=lambda size: b"t" * size,
    )
    assert result["ok"] is False
    assert result["error"]["type"] == "OSError"
    assert result["checks"]["socket_closed"] is None
    assert result["checks"]["cookie"] is None


def test_close_failure_does_not_erase_the_primary_protocol_error() -> None:
    class BrokenClose(FakeSocket):
        def close(self) -> None:
            self.closed += 1
            raise OSError("close failed")

    fake = BrokenClose(lambda request: [response(request, cookie=0)])
    result = probe("udp", fake)
    assert result["ok"] is False
    assert result["error"]["type"] == "StunProtocolError"
    assert result["cleanup_error"]["type"] == "OSError"
    assert result["checks"]["socket_closed"] is False


def test_matrix_sends_once_to_all_four_endpoints_and_retains_failure() -> None:
    from tests.scripts import probe_turn_readiness as module

    sockets: list[FakeSocket] = []
    nonce_sizes: list[int] = []

    def nonce(size: int) -> bytes:
        nonce_sizes.append(size)
        return b"t" * size

    def factory(_family: int, _kind: int) -> Any:
        invalid = not sockets
        fake = FakeSocket(
            lambda request: [response(request, cookie=0 if invalid else 0x2112A442)]
        )
        sockets.append(fake)
        return fake

    payload = module.probe_matrix(
        socket_factory=factory, clock=Clock(), transaction_factory=nonce
    )
    assert payload["mode"] == "turn-readiness"
    assert payload["executed"] is True
    assert payload["host"] == "127.0.0.1"
    assert payload["ok"] is False
    assert [(r["protocol"], r["port"]) for r in payload["results"]] == [
        ("udp", 3478),
        ("tcp", 3478),
        ("udp", 3479),
        ("tcp", 3479),
    ]
    assert [r["ok"] for r in payload["results"]] == [False, True, True, True]
    assert nonce_sizes == [12] * 4
    assert [fake.address for fake in sockets] == [
        ("127.0.0.1", p) for p in (3478, 3478, 3479, 3479)
    ]
    assert all(len(fake.requests) == 1 and fake.closed == 1 for fake in sockets)


@pytest.mark.parametrize(
    "arguments", [[], ["--plan"], ["--execute", "--plan"], ["--help"]]
)
def test_default_plan_and_help_never_start_network_or_execution(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    from tests.scripts import probe_turn_readiness as module

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("non-executing CLI attempted network")

    monkeypatch.setattr(module, "probe_matrix", forbidden)
    monkeypatch.setattr(module, "socket", SimpleNamespace(socket=forbidden))
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=forbidden))
    monkeypatch.setattr(module, "_transaction_bytes", forbidden)
    if "--help" in arguments:
        with pytest.raises(SystemExit) as caught:
            module.main(arguments)
        assert caught.value.code == 0
    else:
        assert module.main(arguments) == 0
        payload = __import__("json").loads(capsys.readouterr().out)
        assert payload["executed"] is False
        assert len(payload["results"]) == 4
        assert payload["max_response_bytes"] == 65552


@pytest.mark.parametrize("ok", [True, False])
def test_explicit_execute_preserves_json_and_returns_nonzero_for_any_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ok: bool,
) -> None:
    import json

    from tests.scripts import probe_turn_readiness as module

    calls: list[float] = []
    payload = {
        "mode": "turn-readiness",
        "executed": True,
        "host": "127.0.0.1",
        "ok": ok,
        "results": [{"ok": ok}],
    }

    def execute(*, timeout_s: float) -> dict[str, Any]:
        calls.append(timeout_s)
        return payload

    monkeypatch.setattr(module, "probe_matrix", execute)
    assert module.main(["--execute", "--timeout-s", "1.25"]) == (0 if ok else 1)
    assert json.loads(capsys.readouterr().out) == payload
    assert calls == [1.25]


def test_unavailable_clock_remains_null_and_opens_no_socket() -> None:
    from tests.scripts import probe_turn_readiness as module

    def unavailable() -> float:
        raise RuntimeError("clock unavailable")

    def forbidden(_family: int, _kind: int) -> Any:
        raise AssertionError("socket opened without timing")

    result = module.probe_endpoint(
        module.Endpoint("udp", 3478), clock=unavailable, socket_factory=forbidden
    )
    assert result["ok"] is False
    assert result["duration_ms"] is None
    assert result["error"]["type"] == "RuntimeError"
    assert all(value is None for value in result["checks"].values())


def test_short_udp_send_is_not_retried() -> None:
    class ShortSend(FakeSocket):
        def send(self, packet: bytes) -> int:
            return super().send(packet) - 1

    fake = ShortSend(lambda packet: [response(packet)])
    result = probe("udp", fake)
    assert result["ok"] is False
    assert result["checks"]["request_sent"] is False
    assert len(fake.requests) == 1
    assert fake.recv_calls == 0
    assert fake.closed == 1


@pytest.mark.parametrize("stage", ["connect", "send"])
def test_connect_and_send_share_the_original_endpoint_deadline(stage: str) -> None:
    clock = Clock()

    class LateIO(FakeSocket):
        def connect(self, address: tuple[str, int]) -> None:
            super().connect(address)
            if stage == "connect":
                clock.now = 1.1

        def send(self, packet: bytes) -> int:
            sent = super().send(packet)
            if stage == "send":
                clock.now = 1.1
            return sent

    fake = LateIO(lambda packet: [response(packet)])
    result = probe("udp", fake, clock=clock, timeout=1)
    assert result["ok"] is False
    assert result["error"]["type"] == "TimeoutError"
    assert fake.recv_calls == 0
    assert fake.closed == 1
    assert len(fake.requests) == (0 if stage == "connect" else 1)


def test_largest_aligned_tcp_frame_is_accepted_and_each_read_is_bounded() -> None:
    sizes: list[int] = []

    class BoundedSocket(FakeSocket):
        def recv(self, size: int) -> bytes:
            sizes.append(size)
            return super().recv(size)

    body = struct.pack("!HH", 0x8022, 0) * 16383
    fake = BoundedSocket(lambda packet: [response(packet, body=body)])
    result = probe("tcp", fake)
    assert result["ok"] is True, result
    assert sizes == [20, 65532]
    assert fake.closed == 1


def test_completion_after_deadline_cannot_report_success_even_if_all_checks_passed() -> (
    None
):
    clock = Clock()

    class LateClose(FakeSocket):
        def close(self) -> None:
            super().close()
            clock.now = 1.1

    fake = LateClose(lambda packet: [response(packet)])
    result = probe("udp", fake, clock=clock, timeout=1)
    assert all(value is True for value in result["checks"].values())
    assert result["ok"] is False
    assert result["error"]["type"] == "TimeoutError"
    assert fake.closed == 1


def test_invalid_transaction_size_is_rejected_before_socket_creation() -> None:
    from tests.scripts import probe_turn_readiness as module

    def forbidden(_family: int, _kind: int) -> Any:
        raise AssertionError("socket opened for invalid request")

    result = module.probe_endpoint(
        module.Endpoint("udp", 3478),
        socket_factory=forbidden,
        clock=Clock(),
        transaction_factory=lambda _size: b"short",
    )
    assert result["ok"] is False
    assert result["error"]["type"] == "ValueError"
    assert result["checks"]["request_sent"] is None
