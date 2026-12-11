"""No test may reach a model provider or any other host."""

from __future__ import annotations

import os
import socket
import sys

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("THERAPY_TESTS_ALLOW_NETWORK") == "1",
    reason="this run was explicitly allowed to use the network",
)


def test_no_provider_setting_reaches_a_test() -> None:
    leaked = sorted(
        name
        for name in os.environ
        if name.startswith(("ANTHROPIC_", "OPENAI_", "OPENROUTER_"))
        and name != "ANTHROPIC_BASE_URL"
    )
    assert leaked == [], f"provider settings reached the test: {leaked}"
    assert os.environ["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9"


@pytest.mark.parametrize(
    ("family", "address"),
    [(socket.AF_INET, ("192.0.2.1", 443)), (socket.AF_INET6, ("2001:db8::1", 443, 0, 0))],
    ids=["ipv4", "ipv6"],
)
def test_a_connection_off_this_host_is_refused_before_it_is_made(
    family: socket.AddressFamily,
    address: tuple[object, ...],
    offhost_connections: list[str],
) -> None:
    # sys.audit runs the guard exactly as connect() would, without sending anything.
    with socket.socket(family) as sock, pytest.raises(PermissionError, match="tests stay on this host"):
        sys.audit("socket.connect", sock, address)
    assert offhost_connections == [f"socket.connect {address[0]}"]
    offhost_connections.clear()


def test_a_connection_to_this_host_is_allowed(offhost_connections: list[str]) -> None:
    with socket.socket() as sock:
        sys.audit("socket.connect", sock, ("127.0.0.1", 9))
    assert offhost_connections == []
