"""Check the native probe's post-release oracle against actual relay files."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest

from tests.utils.guest_relay_witness import resumed_guest_relay
from therapy.observability.stall_evidence import (
    GuestPulse,
    LoopPulse,
    read_guest_pulse,
    write_guest_pulse,
)

type RelayArm = Literal[
    "new-publication", "disabled", "stop-after-first-write", "same-sequence", "same-server-beat",
    "reused-inference-pid", "changed-server", "restarted-relay", "inference-ahead",
]


@pytest.mark.parametrize("arm", [
    "new-publication", "disabled", "stop-after-first-write", "same-sequence", "same-server-beat",
    "reused-inference-pid", "changed-server", "restarted-relay", "inference-ahead",
])
def test_guest_relay_witness_requires_a_new_publication_from_the_parked_identity(
    arm: RelayArm, tmp_path: Path,
) -> None:
    server_pid, inference_pid, observer_pid = 11, 22, 33
    # Consecutive synthetic ticks; the first publication already has ordered beats.
    first = 1
    server = LoopPulse((server_pid, first), first + 1, None)
    inference = LoopPulse((inference_pid, first), first, None)
    parked = GuestPulse(
        (observer_pid, first), first, server.beat_ns,
        {"inference": inference, "server": server}, None, None,
    )
    latest_server = replace(server, beat_ns=server.beat_ns + 1)
    latest_inference = inference
    if arm == "reused-inference-pid":
        latest_inference = replace(inference, identity=(inference_pid, first + 1))
    if arm == "changed-server":
        latest_server = replace(latest_server, identity=(server_pid, first + 1))
    if arm == "inference-ahead":
        latest_inference = replace(inference, beat_ns=latest_server.beat_ns)
    sample = replace(
        parked,
        identity=(observer_pid, first + 1) if arm == "restarted-relay" else parked.identity,
        sequence=parked.sequence if arm == "same-sequence" else parked.sequence + 1,
        observed_ns=latest_server.beat_ns,
        loops={"inference": latest_inference, "server": server if arm == "same-server-beat" else latest_server},
    )
    relay = tmp_path / "guest-relay.json"
    if arm != "disabled":
        write_guest_pulse(relay, parked)
        if arm != "stop-after-first-write":
            write_guest_pulse(relay, sample)

    accepted = resumed_guest_relay(parked, read_guest_pulse(relay), inference_pid=inference_pid)
    assert accepted == (arm == "new-publication"), f"resumed guest relay oracle disagreed for {arm}"
