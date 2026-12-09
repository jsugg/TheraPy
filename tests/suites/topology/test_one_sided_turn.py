"""One-sided TURN topology controls.

Run explicitly from the host:
``uv run pytest tests/suites/topology/ -q``.

The repository's default ``testpaths = tests/suites`` deliberately leaves this
Docker-backed lane uncollected.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from dataclasses import dataclass
from typing import cast

import pytest

from tests.suites.topology.topology_project import REPO_ROOT, ComposeProject

RESULT_PREFIX = "TOPOLOGY_RESULT="
CHUNK_COUNT = 24
POSITIVE_TIMEOUT = 15.0
NEGATIVE_TIMEOUT = 6.0

pytestmark = [pytest.mark.topology, pytest.mark.topology_control]


@dataclass(frozen=True)
class StateTransition:
    """Validated timestamped state transition emitted by a probe."""

    state: str
    elapsed_seconds: float
    unix_seconds: float


@dataclass(frozen=True)
class ProbeResult:
    """Validated result emitted by one containerized aiortc peer."""

    role: str
    mode: str
    success: bool
    error: str | None
    offer_candidate_types: tuple[str, ...]
    selected_local_candidate_type: str | None
    selected_remote_candidate_type: str | None
    ice_states: tuple[str, ...]
    connection_states: tuple[str, ...]
    ice_state_transitions: tuple[StateTransition, ...]
    connection_state_transitions: tuple[StateTransition, ...]
    data_channel_state_transitions: tuple[StateTransition, ...]
    dtls_state: str | None
    sctp_state: str | None
    data_channel_opened: bool
    connected_within_window: bool
    chunks_sent: int
    chunks_received: int
    acknowledgements_received: int
    checksum_verified: bool
    reply_checksum_verified: bool


@dataclass(frozen=True)
class ProbeRun:
    """Results from both peers in one isolated session."""

    offerer: ProbeResult
    answerer: ProbeResult


def _required_string(payload: dict[str, object], name: str) -> str:
    """Read one required string from a probe result."""
    value = payload.get(name)
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _optional_string(payload: dict[str, object], name: str) -> str | None:
    """Read one nullable string from a probe result."""
    value = payload.get(name)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{name} must be a string or null")
    return value


def _required_bool(payload: dict[str, object], name: str) -> bool:
    """Read one required boolean from a probe result."""
    value = payload.get(name)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _required_int(payload: dict[str, object], name: str) -> int:
    """Read one required integer from a probe result."""
    value = payload.get(name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return value


def _required_float(payload: dict[str, object], name: str) -> float:
    """Read one required finite number from a probe result."""
    value = payload.get(name)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not -float("inf") < number < float("inf"):
        raise ValueError(f"{name} must be finite")
    return number


def _required_strings(
    payload: dict[str, object],
    name: str,
) -> tuple[str, ...]:
    """Read one required string list from a probe result."""
    value = payload.get(name)
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a string list")
    items = cast(list[object], value)
    if not all(isinstance(item, str) for item in items):
        raise ValueError(f"{name} must be a string list")
    return tuple(cast(list[str], items))


def _required_transitions(
    payload: dict[str, object],
    name: str,
) -> tuple[StateTransition, ...]:
    """Read one validated state-transition list from a probe result."""
    value = payload.get(name)
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a transition list")
    transitions: list[StateTransition] = []
    for item in cast(list[object], value):
        if not isinstance(item, dict):
            raise ValueError(f"{name} entries must be JSON objects")
        raw_item = cast(dict[object, object], item)
        if not all(isinstance(key, str) for key in raw_item):
            raise ValueError(f"{name} entry keys must be strings")
        transition = cast(dict[str, object], raw_item)
        transitions.append(
            StateTransition(
                state=_required_string(transition, "state"),
                elapsed_seconds=_required_float(
                    transition,
                    "elapsed_seconds",
                ),
                unix_seconds=_required_float(transition, "unix_seconds"),
            )
        )
    return tuple(transitions)


def parse_probe_result(output: str) -> ProbeResult:
    """Validate the probe's JSON result instead of trusting container output."""
    result_lines = [
        line.removeprefix(RESULT_PREFIX)
        for line in output.splitlines()
        if line.startswith(RESULT_PREFIX)
    ]
    if len(result_lines) != 1:
        raise ValueError(f"expected one probe result line, got: {output!r}")
    raw: object = json.loads(result_lines[0])
    if not isinstance(raw, dict):
        raise ValueError("probe result must be a JSON object with string keys")
    raw_payload = cast(dict[object, object], raw)
    if not all(isinstance(key, str) for key in raw_payload):
        raise ValueError("probe result must be a JSON object with string keys")
    payload = cast(dict[str, object], raw_payload)
    return ProbeResult(
        role=_required_string(payload, "role"),
        mode=_required_string(payload, "mode"),
        success=_required_bool(payload, "success"),
        error=_optional_string(payload, "error"),
        offer_candidate_types=_required_strings(
            payload,
            "offer_candidate_types",
        ),
        selected_local_candidate_type=_optional_string(
            payload,
            "selected_local_candidate_type",
        ),
        selected_remote_candidate_type=_optional_string(
            payload,
            "selected_remote_candidate_type",
        ),
        ice_states=_required_strings(payload, "ice_states"),
        connection_states=_required_strings(payload, "connection_states"),
        ice_state_transitions=_required_transitions(
            payload,
            "ice_state_transitions",
        ),
        connection_state_transitions=_required_transitions(
            payload,
            "connection_state_transitions",
        ),
        data_channel_state_transitions=_required_transitions(
            payload,
            "data_channel_state_transitions",
        ),
        dtls_state=_optional_string(payload, "dtls_state"),
        sctp_state=_optional_string(payload, "sctp_state"),
        data_channel_opened=_required_bool(payload, "data_channel_opened"),
        connected_within_window=_required_bool(
            payload,
            "connected_within_window",
        ),
        chunks_sent=_required_int(payload, "chunks_sent"),
        chunks_received=_required_int(payload, "chunks_received"),
        acknowledgements_received=_required_int(
            payload,
            "acknowledgements_received",
        ),
        checksum_verified=_required_bool(payload, "checksum_verified"),
        reply_checksum_verified=_required_bool(
            payload,
            "reply_checksum_verified",
        ),
    )


def run_probe(
    project: ComposeProject,
    mode: str,
    timeout: float,
    *,
    turn_url: str | None = None,
) -> ProbeRun:
    """Run both peers concurrently and return their validated evidence."""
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
    )
    if turn_url is not None:
        common = (*common, "--turn-url", turn_url)
    answerer_command = project.exec_command(
        "server-probe",
        "python",
        "/probe/relay_probe.py",
        "answerer",
        *common,
    )
    offerer_command = project.exec_command(
        "client-probe",
        "python",
        "/probe/relay_probe.py",
        "offerer",
        *common,
    )
    answerer = subprocess.Popen(
        answerer_command,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        offerer = subprocess.run(
            offerer_command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=(timeout * 2) + 15.0,
            check=False,
        )
        answerer_stdout, answerer_stderr = answerer.communicate(timeout=timeout + 15.0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        answerer.kill()
        answerer_stdout, answerer_stderr = answerer.communicate()
        pytest.fail(
            f"{mode} probe did not finish: {exc}\n"
            f"answerer stdout:\n{answerer_stdout}\n"
            f"answerer stderr:\n{answerer_stderr}"
        )

    offerer_result = parse_probe_result(offerer.stdout)
    answerer_result = parse_probe_result(answerer_stdout)
    if offerer.returncode != 0 or answerer.returncode != 0:
        pytest.fail(
            f"{mode} probe failed\n"
            f"offerer rc={offerer.returncode}:\n"
            f"{offerer.stdout}{offerer.stderr}\n"
            f"answerer rc={answerer.returncode}:\n"
            f"{answerer_stdout}{answerer_stderr}"
        )
    return ProbeRun(offerer=offerer_result, answerer=answerer_result)


@pytest.fixture(scope="session")
def positive_probe_run(topology_project: ComposeProject) -> ProbeRun:
    """Run the successful relayed path once for both positive assertions."""
    return run_probe(topology_project, "positive", POSITIVE_TIMEOUT)


def test_host_only_peer_is_unreachable_but_one_sided_turn_carries_both_directions(
    positive_probe_run: ProbeRun,
) -> None:
    """TURN relay must carry ICE, DTLS, DCEP, chunks, and acknowledgements."""
    offerer = positive_probe_run.offerer
    answerer = positive_probe_run.answerer

    assert offerer.success
    assert answerer.success
    assert "relay" in offerer.offer_candidate_types
    assert "completed" in offerer.ice_states
    assert "completed" in answerer.ice_states
    assert "connected" in offerer.connection_states
    assert "connected" in answerer.connection_states
    assert offerer.dtls_state == answerer.dtls_state == "connected"
    assert offerer.sctp_state == answerer.sctp_state == "connected"
    assert offerer.data_channel_opened
    assert answerer.data_channel_opened
    assert offerer.chunks_sent == CHUNK_COUNT
    assert answerer.chunks_received == CHUNK_COUNT
    assert offerer.acknowledgements_received == CHUNK_COUNT
    assert answerer.checksum_verified
    assert offerer.checksum_verified
    assert offerer.reply_checksum_verified
    assert offerer.selected_local_candidate_type == "relay"
    assert answerer.selected_remote_candidate_type == "relay"


def test_without_client_turn_the_host_only_answer_never_connects(
    topology_project: ComposeProject,
) -> None:
    """Two host-only peers on disjoint bridges must remain disconnected."""
    run = run_probe(topology_project, "negative", NEGATIVE_TIMEOUT)

    assert run.offerer.success
    assert run.answerer.success
    assert "relay" not in run.offerer.offer_candidate_types
    assert not run.offerer.connected_within_window
    assert not run.answerer.connected_within_window
    assert "connected" not in run.offerer.connection_states
    assert "connected" not in run.answerer.connection_states
    assert not run.offerer.data_channel_opened
    assert not run.answerer.data_channel_opened


@pytest.mark.topology_selfcheck
def test_topology_probe_cannot_pass_through_an_accidental_shared_network(
    topology_project: ComposeProject,
    positive_probe_run: ProbeRun,
) -> None:
    """Probe networks must be disjoint and the selected client path relayed."""
    server_networks = topology_project.networks("server-probe")
    client_networks = topology_project.networks("client-probe")
    turn_networks = topology_project.networks("coturn")

    assert len(server_networks) == 1
    assert len(client_networks) == 1
    assert server_networks.isdisjoint(client_networks)
    assert turn_networks == server_networks | client_networks
    assert positive_probe_run.offerer.selected_local_candidate_type == "relay"
