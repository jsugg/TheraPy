"""Command-line entry point for one conversation worker."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys
import threading
import traceback
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Final

from therapy.control_format import check_compatibility

if TYPE_CHECKING:
    from therapy.voice.workers.host import WorkerHost
    from therapy.voice.workers.service import CommandExecutor, WorkerService

#: C2 §3, Restart: a worker exits within 2 s of losing main; this is the bound past
#: which nothing still unwinding (a thread in a store call) holds it. It counts from
#: when the loss is seen, so the parent poll's lag and the exit itself fit beside it.
_EXIT_WITHIN_S: Final = 1.5
#: How long the forced exit waits for its own report, inside the same 2 s.
_SAY_WITHIN_S: Final = 0.05
#: Set when main is lost: this process then ends without its interpreter's teardown.
_MAIN_IS_GONE: Final = threading.Event()


def build_parser() -> argparse.ArgumentParser:
    """The command line the supervisor spawns a worker with."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--boot-id", required=True)
    return parser


async def _serve_until_terminated(service: WorkerService, index: int) -> None:
    """Serve; a SIGTERM ends it the way a shutdown does, its conversations closed."""
    serving = asyncio.current_task()
    assert serving is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, serving.cancel)
    from therapy.voice.workers.stall_fault import (
        WORKER_STALL_FAULT_ENV,
        hold_when_requested,
    )

    hold = (
        asyncio.create_task(
            hold_when_requested(Path(os.environ["THERAPY_DATA_DIR"]), index),
            name="worker-e2e-stall-fault",
        )
        if os.environ.get(WORKER_STALL_FAULT_ENV) == "1"
        else None
    )
    try:
        from therapy.speech.usage_spool import start_tts_usage_spool_replay

        try:
            start_tts_usage_spool_replay()
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "tts usage spool startup replay skipped (%s)", type(exc).__name__
            )
        with suppress(asyncio.CancelledError):
            await service.run()
    finally:
        if hold is not None:
            hold.cancel()
            await asyncio.gather(hold, return_exceptions=True)
        from therapy.dialogue.llm_transport import close_llm_clients
        from therapy.integrations.pipecat.pipeline import drain_tts_usage_reports
        from therapy.speech import scribe
        from therapy.speech.providers import close_elevenlabs_transports

        await close_llm_clients()
        await close_elevenlabs_transports()
        await drain_tts_usage_reports()
        await scribe.drain_detached_closes()


def _parent_to_watch(parent_pid_env: str) -> int:
    """The server named at spawn, else whoever started this process (a test, a shell)."""
    named = os.environ.get(parent_pid_env)
    return int(named) if named else os.getppid()


def _say_the_exit_is_forced() -> None:
    """Best effort: a stdout nobody reads may block this, or a broken one raise."""
    from therapy.observability.logging import emit_event
    from therapy.voice.workers.service import MAIN_LOST_EVENT

    with suppress(Exception):
        emit_event(
            MAIN_LOST_EVENT,
            severity=logging.WARNING,
            component="worker",
            operation="control",
            outcome="exit_forced",
        )
        sys.stdout.flush()


def _exit_now() -> None:
    """Say why if that is quick, then exit, whatever saying it did."""
    try:
        saying = threading.Thread(
            target=_say_the_exit_is_forced, name="worker-exit-report", daemon=True
        )
        saying.start()
        saying.join(_SAY_WITHIN_S)
    finally:
        os._exit(0)


def _exit_by_the_bound() -> None:
    """Main is gone: the exit `run` is heading for happens by the bound regardless."""
    _MAIN_IS_GONE.set()
    timer = threading.Timer(_EXIT_WITHIN_S, _exit_now)
    timer.daemon = True
    timer.start()


def _exit_unwound(code: int) -> None:
    """Leave now, with everything this worker owned closed: no interpreter teardown.

    That teardown stops daemon threads first, the bound's timer among them, and then
    frees every loaded module with nothing left to bound it (3.7 s on a starved host).
    A stdout nobody reads may block the flush; the timer still runs here, and ends it.
    """
    from therapy.observability.logging import flush_logs

    with suppress(Exception):
        flush_logs()
    os._exit(code)


def _hosted(executor: CommandExecutor) -> WorkerHost:
    """The host, whose view of main's arbitration is this whole process's (LD22)."""
    from therapy.voice import foreground
    from therapy.voice.workers.host import WorkerHost

    host = WorkerHost(executor)
    foreground.install(host.arbiter)
    return host


def main() -> int:
    """Configure this process's logging and telemetry, then warm and serve."""
    check_compatibility()
    parser = build_parser()
    args = parser.parse_args()

    from therapy.supervision import die_with_parent
    from therapy.voice.workers.supervisor import PARENT_PID_ENV

    die_with_parent(PARENT_PID_ENV)

    from therapy import __version__
    from therapy.extensions import load_worker_policy_extensions
    from therapy.observability.capture import open_supervisor_channel
    from therapy.observability.config import ObservabilityConfig
    from therapy.observability.logging import configure_stdout_json_logging
    from therapy.observability.loop_heartbeat import worker_loop_role
    from therapy.observability.telemetry import initialize, shutdown
    from therapy.voice.workers.service import WorkerService
    from therapy.voice.workers.settings import voice_worker_count

    worker_count = voice_worker_count()
    if not 1 <= args.index <= worker_count:
        parser.error(f"--index must be between 1 and {worker_count}")
    config = ObservabilityConfig.from_env()
    configure_stdout_json_logging(
        level=config.log_level,
        service_version=__version__,
        environment=config.environment,
    )
    load_worker_policy_extensions()
    initialize(config, service_version=__version__, instrument_http=False)
    # This loop's own heartbeat, beside the server's, at the server's cadence.
    beacon = open_supervisor_channel(worker_loop_role(args.index), component="worker")
    service = WorkerService(
        args.socket,
        index=args.index,
        worker_count=worker_count,
        boot_id=args.boot_id,
        beacon=beacon,
        heartbeat_interval_s=config.stall_poll_ms / 2000,
        stall_threshold_s=config.stall_threshold_ms / 1000,
        capture=config,
        build_version=__version__,
        host=_hosted,
        main_lost=_exit_by_the_bound,
        parent_pid=_parent_to_watch(PARENT_PID_ENV),
    )
    try:
        asyncio.run(_serve_until_terminated(service, args.index))
    finally:
        if beacon is not None:
            beacon.close()
        shutdown()
        if _MAIN_IS_GONE.is_set():
            failed = sys.exception() is not None
            if failed:
                traceback.print_exc()
            _exit_unwound(1 if failed else 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
