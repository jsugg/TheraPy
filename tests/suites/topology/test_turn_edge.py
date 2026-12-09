"""Deterministic TURN-edge fault injection over the isolated topology lane."""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from dataclasses import dataclass
from typing import cast

import pytest

from tests.suites.topology.test_one_sided_turn import (
    CHUNK_COUNT,
    ProbeResult,
    ProbeRun,
    parse_probe_result,
    run_probe,
)
from tests.suites.topology.topology_project import REPO_ROOT, ComposeProject

EDGE_TCP_URL = "turn:turn-edge:3478?transport=tcp"
EDGE_UDP_URL = "turn:turn-edge:3478?transport=udp"
TRANSFER_TIMEOUT = 15.0
SILENT_TIMEOUT = 45.0
HALF_OPEN_TIMEOUT = 8.0
TERMINAL_STATES = frozenset(("closed", "disconnected", "failed"))
HALF_OPEN_LIMIT_ENV = "THERAPY_TOPOLOGY_HALF_OPEN_PACKET_LIMIT"

pytestmark = [pytest.mark.topology, pytest.mark.topology_control]


@dataclass(frozen=True)
class DirectionCounters:
    """Validated counters for one edge protocol and direction."""

    received_packets: int
    received_bytes: int
    forwarded_packets: int
    forwarded_bytes: int
    dropped_packets: int
    dropped_bytes: int


@dataclass(frozen=True)
class EdgeStatus:
    """Validated active edge policy and transport evidence."""

    revision: str
    loaded_at_unix_seconds: float
    block_udp: bool
    block_tcp: bool
    tcp_connections: int
    encrypted_packets_seen: int
    encrypted_packets_forwarded: int
    encrypted_packets_dropped: int
    udp_client_to_turn: DirectionCounters
    udp_turn_to_client: DirectionCounters
    tcp_client_to_turn: DirectionCounters
    tcp_turn_to_client: DirectionCounters


@dataclass(frozen=True)
class RunningProbePair:
    """Both live probe processes for a host-triggered mid-session fault."""

    mode: str
    session: str
    timeout: float
    answerer: subprocess.Popen[str]
    offerer: subprocess.Popen[str]


def _object(payload: dict[str, object], name: str) -> dict[str, object]:
    """Read one JSON object with string keys."""
    value = payload.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    untyped = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in untyped):
        raise ValueError(f"{name} keys must be strings")
    return cast(dict[str, object], untyped)


def _string(payload: dict[str, object], name: str) -> str:
    """Read one required JSON string."""
    value = payload.get(name)
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _bool(payload: dict[str, object], name: str) -> bool:
    """Read one required JSON boolean."""
    value = payload.get(name)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _int(payload: dict[str, object], name: str) -> int:
    """Read one required JSON integer."""
    value = payload.get(name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return value


def _float(payload: dict[str, object], name: str) -> float:
    """Read one required finite JSON number."""
    value = payload.get(name)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not -float("inf") < number < float("inf"):
        raise ValueError(f"{name} must be finite")
    return number


def _direction_counters(
    counters: dict[str, object],
    name: str,
) -> DirectionCounters:
    """Validate one nested directional counter object."""
    payload = _object(counters, name)
    return DirectionCounters(
        received_packets=_int(payload, "received_packets"),
        received_bytes=_int(payload, "received_bytes"),
        forwarded_packets=_int(payload, "forwarded_packets"),
        forwarded_bytes=_int(payload, "forwarded_bytes"),
        dropped_packets=_int(payload, "dropped_packets"),
        dropped_bytes=_int(payload, "dropped_bytes"),
    )


def _parse_edge_status(output: str) -> EdgeStatus:
    """Validate status emitted by the edge instead of trusting container output."""
    raw: object = json.loads(output)
    if not isinstance(raw, dict):
        raise ValueError("edge status must be a JSON object")
    untyped = cast(dict[object, object], raw)
    if not all(isinstance(key, str) for key in untyped):
        raise ValueError("edge status keys must be strings")
    payload = cast(dict[str, object], untyped)
    config = _object(payload, "config")
    counters = _object(payload, "counters")
    return EdgeStatus(
        revision=_string(config, "revision"),
        loaded_at_unix_seconds=_float(payload, "loaded_at_unix_seconds"),
        block_udp=_bool(config, "block_udp"),
        block_tcp=_bool(config, "block_tcp"),
        tcp_connections=_int(counters, "tcp_connections"),
        encrypted_packets_seen=_int(counters, "encrypted_packets_seen"),
        encrypted_packets_forwarded=_int(
            counters,
            "encrypted_packets_forwarded",
        ),
        encrypted_packets_dropped=_int(counters, "encrypted_packets_dropped"),
        udp_client_to_turn=_direction_counters(
            counters,
            "udp_client_to_turn",
        ),
        udp_turn_to_client=_direction_counters(
            counters,
            "udp_turn_to_client",
        ),
        tcp_client_to_turn=_direction_counters(
            counters,
            "tcp_client_to_turn",
        ),
        tcp_turn_to_client=_direction_counters(
            counters,
            "tcp_turn_to_client",
        ),
    )


def _edge_status(project: ComposeProject) -> EdgeStatus:
    """Read the running edge's last atomic status document."""
    result = project.run(
        "exec",
        "-T",
        "turn-edge",
        "python",
        "/probe/turn_edge.py",
        "status",
        timeout=10.0,
    )
    if result.returncode != 0:
        pytest.fail(f"cannot read TURN edge status:\n{result.stdout}{result.stderr}")
    try:
        return _parse_edge_status(result.stdout)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        pytest.fail(f"invalid TURN edge status: {exc}\n{result.stdout}")


def _configure_edge(
    project: ComposeProject,
    *arguments: str,
) -> EdgeStatus:
    """Publish a fresh policy and wait until the running edge activates it."""
    revision = uuid.uuid4().hex
    result = project.run(
        "exec",
        "-T",
        "turn-edge",
        "python",
        "/probe/turn_edge.py",
        "configure",
        "--revision",
        revision,
        *arguments,
        timeout=10.0,
    )
    if result.returncode != 0:
        pytest.fail(f"cannot configure TURN edge:\n{result.stdout}{result.stderr}")

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        status = _edge_status(project)
        if status.revision == revision:
            return status
        time.sleep(0.05)
    pytest.fail(f"TURN edge did not activate control revision {revision}")


def _assert_bidirectional_transfer(run: ProbeRun) -> None:
    """Assert the real relayed channel opened and carried every chunk."""
    offerer = run.offerer
    answerer = run.answerer
    assert offerer.success
    assert answerer.success
    assert "relay" in offerer.offer_candidate_types
    assert offerer.selected_local_candidate_type == "relay"
    assert answerer.selected_remote_candidate_type == "relay"
    assert offerer.data_channel_opened
    assert answerer.data_channel_opened
    assert offerer.dtls_state == answerer.dtls_state == "connected"
    assert offerer.sctp_state == answerer.sctp_state == "connected"
    assert offerer.chunks_sent == CHUNK_COUNT
    assert answerer.chunks_received == CHUNK_COUNT
    assert offerer.acknowledgements_received == CHUNK_COUNT
    assert answerer.checksum_verified
    assert offerer.reply_checksum_verified


def _start_probe_pair(
    project: ComposeProject,
    *,
    mode: str,
    timeout: float,
    turn_url: str,
) -> RunningProbePair:
    """Start both peers without waiting so the host can trigger a live fault."""
    session = f"{mode}-{uuid.uuid4().hex}"
    common = (
        "--mode",
        mode,
        "--session",
        session,
        "--timeout",
        str(timeout),
        "--chunks",
        str(CHUNK_COUNT),
        "--turn-url",
        turn_url,
    )
    answerer = subprocess.Popen(
        project.exec_command(
            "server-probe",
            "python",
            "/probe/relay_probe.py",
            "answerer",
            *common,
        ),
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    offerer = subprocess.Popen(
        project.exec_command(
            "client-probe",
            "python",
            "/probe/relay_probe.py",
            "offerer",
            *common,
        ),
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return RunningProbePair(
        mode=mode,
        session=session,
        timeout=timeout,
        answerer=answerer,
        offerer=offerer,
    )


def _wait_for_peer_markers(
    project: ComposeProject,
    pair: RunningProbePair,
    *,
    suffix: str,
    timeout: float,
) -> None:
    """Wait until both real peers have published one lifecycle marker."""
    deadline = time.monotonic() + timeout
    missing = {"answerer", "offerer"}
    while missing and time.monotonic() < deadline:
        for role in tuple(missing):
            marker = project.run(
                "exec",
                "-T",
                "turn-edge",
                "test",
                "-f",
                f"/signaling/{pair.session}/{role}-{suffix}.json",
                timeout=5.0,
            )
            if marker.returncode == 0:
                missing.remove(role)
        if missing:
            time.sleep(0.05)
    if missing:
        pair.answerer.kill()
        pair.offerer.kill()
        answerer_stdout, answerer_stderr = pair.answerer.communicate()
        offerer_stdout, offerer_stderr = pair.offerer.communicate()
        pytest.fail(
            f"{pair.mode} peers did not publish {suffix!r} for "
            f"{sorted(missing)!r}\n"
            f"answerer:\n{answerer_stdout}{answerer_stderr}\n"
            f"offerer:\n{offerer_stdout}{offerer_stderr}"
        )


def _finish_probe_pair(pair: RunningProbePair) -> ProbeRun:
    """Collect and validate both live peer results after fault injection."""
    process_timeout = (pair.timeout * 2) + 15.0
    try:
        offerer_stdout, offerer_stderr = pair.offerer.communicate(
            timeout=process_timeout
        )
        answerer_stdout, answerer_stderr = pair.answerer.communicate(
            timeout=process_timeout
        )
    except subprocess.TimeoutExpired as exc:
        pair.answerer.kill()
        pair.offerer.kill()
        answerer_stdout, answerer_stderr = pair.answerer.communicate()
        offerer_stdout, offerer_stderr = pair.offerer.communicate()
        pytest.fail(
            f"{pair.mode} probes did not finish: {exc}\n"
            f"answerer:\n{answerer_stdout}{answerer_stderr}\n"
            f"offerer:\n{offerer_stdout}{offerer_stderr}"
        )

    offerer = parse_probe_result(offerer_stdout)
    answerer = parse_probe_result(answerer_stdout)
    if pair.offerer.returncode != 0 or pair.answerer.returncode != 0:
        pytest.fail(
            f"{pair.mode} probe failed\n"
            f"offerer rc={pair.offerer.returncode}:\n"
            f"{offerer_stdout}{offerer_stderr}\n"
            f"answerer rc={pair.answerer.returncode}:\n"
            f"{answerer_stdout}{answerer_stderr}"
        )
    return ProbeRun(offerer=offerer, answerer=answerer)


def _terminal_unix_seconds(result: ProbeResult) -> float | None:
    """Return the earliest observed terminal transport or channel transition."""
    candidates = [
        transition.unix_seconds
        for transition in (
            *result.ice_state_transitions,
            *result.connection_state_transitions,
            *result.data_channel_state_transitions,
        )
        if transition.state in TERMINAL_STATES
    ]
    return min(candidates, default=None)


def _half_open_packet_limit() -> int:
    """Return the calibrated cutoff, allowing explicit calibration overrides."""
    raw = os.environ.get(HALF_OPEN_LIMIT_ENV, "8")
    try:
        limit = int(raw)
    except ValueError as exc:
        raise ValueError(f"{HALF_OPEN_LIMIT_ENV} must be an integer") from exc
    if not 0 <= limit <= 10_000:
        raise ValueError(f"{HALF_OPEN_LIMIT_ENV} must be between 0 and 10000")
    return limit


def test_turn_over_tcp_carries_the_channel_when_udp_is_blocked(
    topology_project: ComposeProject,
) -> None:
    """TURN/TCP control must allocate a UDP relay and carry the real channel."""
    _configure_edge(topology_project, "--block-udp")
    run = run_probe(
        topology_project,
        "positive",
        TRANSFER_TIMEOUT,
        turn_url=EDGE_TCP_URL,
    )
    _assert_bidirectional_transfer(run)

    status = _edge_status(topology_project)
    assert status.block_udp
    assert not status.block_tcp
    assert status.tcp_connections >= 1
    assert status.tcp_client_to_turn.forwarded_bytes > 0
    assert status.tcp_turn_to_client.forwarded_bytes > 0
    assert status.udp_client_to_turn.forwarded_packets == 0
    assert status.udp_turn_to_client.forwarded_packets == 0


def test_udp_carries_the_channel_when_tcp_is_blocked(
    topology_project: ComposeProject,
) -> None:
    """TURN/UDP control must remain independent of a blocked TCP listener."""
    _configure_edge(topology_project, "--block-tcp")
    run = run_probe(
        topology_project,
        "positive",
        TRANSFER_TIMEOUT,
        turn_url=EDGE_UDP_URL,
    )
    _assert_bidirectional_transfer(run)

    status = _edge_status(topology_project)
    assert status.block_tcp
    assert not status.block_udp
    assert status.tcp_connections == 0
    assert status.udp_client_to_turn.forwarded_packets > 0
    assert status.udp_turn_to_client.forwarded_packets > 0


def test_a_relay_that_goes_silent_mid_session_is_detected_not_half_open(
    topology_project: ComposeProject,
) -> None:
    """After a live stall, aioice consent expiry must terminate both peers."""
    _configure_edge(topology_project)
    pair = _start_probe_pair(
        topology_project,
        mode="silent",
        timeout=SILENT_TIMEOUT,
        turn_url=EDGE_UDP_URL,
    )
    _wait_for_peer_markers(
        topology_project,
        pair,
        suffix="open",
        timeout=15.0,
    )
    stalled = _configure_edge(
        topology_project,
        "--stall-after-seconds",
        "0",
    )
    _wait_for_peer_markers(
        topology_project,
        pair,
        suffix="terminal",
        timeout=SILENT_TIMEOUT,
    )
    _configure_edge(topology_project)
    run = _finish_probe_pair(pair)

    assert run.offerer.success
    assert run.answerer.success
    assert run.offerer.data_channel_opened
    assert run.answerer.data_channel_opened
    offerer_terminal = _terminal_unix_seconds(run.offerer)
    answerer_terminal = _terminal_unix_seconds(run.answerer)
    assert offerer_terminal is not None
    assert answerer_terminal is not None
    latencies = (
        offerer_terminal - stalled.loaded_at_unix_seconds,
        answerer_terminal - stalled.loaded_at_unix_seconds,
    )
    assert all(0.0 <= latency <= SILENT_TIMEOUT for latency in latencies)
    print(
        "TOPOLOGY_EDGE_METRIC="
        + json.dumps(
            {
                "silent_detection_seconds": {
                    "offerer": round(latencies[0], 3),
                    "answerer": round(latencies[1], 3),
                }
            },
            sort_keys=True,
        )
    )


def test_a_stalled_edge_after_ice_leaves_the_channel_connecting(
    topology_project: ComposeProject,
) -> None:
    """Cut packet 8: ICE/DTLS/SCTP stayed up while DCEP kept connecting in 3/3.

    Calibration: limits 0-2 left DTLS connecting; 3-7 left SCTP connecting;
    limit 8 left SCTP connected and the channel connecting in three more runs.
    """
    packet_limit = _half_open_packet_limit()
    _configure_edge(
        topology_project,
        "--encrypted-packet-limit",
        str(packet_limit),
    )
    run = run_probe(
        topology_project,
        "half-open",
        HALF_OPEN_TIMEOUT,
        turn_url=EDGE_UDP_URL,
    )
    status = _edge_status(topology_project)
    offerer = run.offerer

    assert offerer.success
    assert "relay" in offerer.offer_candidate_types
    assert offerer.selected_local_candidate_type == "relay"
    assert "completed" in offerer.ice_states
    assert offerer.dtls_state == "connected"
    assert offerer.sctp_state == "connected"
    assert not offerer.data_channel_opened
    assert offerer.data_channel_state_transitions
    assert offerer.data_channel_state_transitions[-1].state == "connecting"
    assert status.encrypted_packets_seen > packet_limit
    assert status.encrypted_packets_forwarded == packet_limit
    assert status.encrypted_packets_dropped > 0
    print(
        "TOPOLOGY_EDGE_METRIC="
        + json.dumps(
            {
                "half_open_cutoff": packet_limit,
                "encrypted_seen": status.encrypted_packets_seen,
                "encrypted_dropped": status.encrypted_packets_dropped,
                "dtls_state": offerer.dtls_state,
                "sctp_state": offerer.sctp_state,
            },
            sort_keys=True,
        )
    )
