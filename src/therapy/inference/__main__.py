"""Command-line entry point for the local inference service."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from therapy.control_format import check_compatibility


def _die_with_parent() -> None:
    """Have the kernel kill this process when the server that started it dies.

    The service leads a process group of its own, so the server can kill it and
    everything it started at once; that also puts it out of reach of the
    supervisor's kill of the server's group. A server killed outright must not
    leave its models resident in an orphan. The parent named by the server is
    checked after the request, in case it was gone before this process asked.
    """
    from therapy.inference.supervisor import PARENT_PID_ENV
    from therapy.supervision import die_with_parent

    die_with_parent(PARENT_PID_ENV)


def main() -> int:
    """Configure process logging and run the inference service."""
    check_compatibility()
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--owned-socket-fd", type=int)
    parser.add_argument("--owned-socket-name")
    args = parser.parse_args()
    if (args.owned_socket_fd is None) != (args.owned_socket_name is None):
        parser.error("owned socket requires both directory descriptor and name")
    if args.owned_socket_fd is not None:
        from therapy.owned_sockets import OwnedSocket, OwnedSocketPath
        args.socket = OwnedSocketPath(args.socket, binding=OwnedSocket(args.owned_socket_fd, args.owned_socket_name))

    _die_with_parent()
    os.environ["THERAPY_INFERENCE_PROCESS"] = "1"
    from therapy import __version__
    from therapy.extensions import load_worker_policy_extensions
    from therapy.inference.service import (
        HangSettings,
        InferenceService,
        ScheduleSettings,
    )
    from therapy.observability.capture import open_supervisor_channel
    from therapy.observability.config import ObservabilityConfig
    from therapy.observability.logging import configure_stdout_json_logging
    from therapy.observability.loop_heartbeat import INFERENCE_LOOP

    # Validated before anything starts: a bad bound is a configuration error.
    hang = HangSettings.from_env()
    schedule = ScheduleSettings.from_env(hang)
    config = ObservabilityConfig.from_env()
    configure_stdout_json_logging(
        level=config.log_level,
        service_version=__version__,
        environment=config.environment,
    )
    load_worker_policy_extensions()
    # This loop's own heartbeat, beside the server's, at the server's cadence.
    beacon = open_supervisor_channel(INFERENCE_LOOP, component="inference")
    service = InferenceService(
        args.socket,
        beacon=beacon,
        heartbeat_interval_s=config.stall_poll_ms / 2000,
        state_heartbeat_s=float(
            os.environ.get("THERAPY_INFERENCE_STATE_HEARTBEAT_S", "5")
        ),
        hang=hang,
        schedule=schedule,
    )
    try:
        asyncio.run(service.run())
    finally:
        if beacon is not None:
            beacon.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
