"""Shared acceptance check for the parked guest-relay test."""

from therapy.observability.stall_evidence import GuestPulse


def resumed_guest_relay(parked: GuestPulse, sample: GuestPulse | None, *, inference_pid: int) -> bool:
    """Require a newer publication and server beat from the same processes."""
    if sample is None:
        return False
    parked_inference = parked.loops.get("inference")
    parked_server = parked.loops.get("server")
    inference = sample.loops.get("inference")
    server = sample.loops.get("server")
    return (
        parked_inference is not None and parked_server is not None
        and inference is not None and server is not None and inference.identity[0] == inference_pid
        and sample.identity == parked.identity
        and inference.identity == parked_inference.identity
        and server.identity == parked_server.identity
        and sample.sequence > parked.sequence
        and server.beat_ns > parked_server.beat_ns
        and inference.beat_ns < server.beat_ns <= sample.observed_ns
    )
