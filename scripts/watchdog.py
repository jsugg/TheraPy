"""PID-1 HTTP watchdog for deployment reliability.

A wedged event loop can keep the server process alive while HTTP handling is
dead, so process-liveness checks alone are insufficient. Docker restart
policies only cover process exits; this supervisor restarts the app when the
health endpoint stops answering.

It also owns the out-of-process stall dump (`therapy.observability.stall_dump`):
when the server's loop heartbeat goes stale, and before any hang restart, every
thread of the server is dumped with `py-spy` from outside, where a GIL held by
native code cannot blind the observer. The inference service and each of the
`THERAPY_VOICE_WORKERS` conversation workers the server starts run loops of
their own, and are watched and dumped the same way.
"""

from __future__ import annotations

import http.client
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import FrameType
from typing import Literal

from therapy.accounts.scope import auth_required
from therapy.control_format import check_compatibility
from therapy.observability.stall_dump import (
    UNAVAILABLE_EVENT,
    JsonValue,
    StallDumpMonitors,
    StallDumps,
    StallDumpSettings,
    StallEvent,
)
from therapy.observability.stall_evidence import STALL_EVIDENCE_PATH_ENV
from therapy.voice.workers.settings import voice_worker_count

# `-m therapy.server` bootstraps JSON logging + the owned OTel provider
# BEFORE the FastAPI app imports.
DEFAULT_CMD = shlex.join([sys.executable, "-m", "therapy.server"])
DEFAULT_URL = "http://127.0.0.1:8000/health"
DEFAULT_INTERVAL = 15.0
DEFAULT_TIMEOUT = 10.0
DEFAULT_FAILURES = 3
DEFAULT_GRACE = 120.0
STOP_TIMEOUT = 15.0  # Leave five seconds of the Compose stop grace for the watchdog.
LOOP_SLEEP = 0.05

_SignalHandler = (
    Callable[[int, FrameType | None], object] | int | signal.Handlers | None
)
type Operation = Literal["start", "stop", "restart", "probe", "stall_dump"]
type Outcome = Literal["success", "error", "timeout", "stale"]
type Severity = Literal["INFO", "WARNING", "ERROR"]


def _service_version() -> str:
    """Return the installed build version without importing the application."""
    try:
        return version("therapy")
    except PackageNotFoundError:
        return "unknown"


SERVICE_VERSION = _service_version()
_EMIT_LOCK = threading.Lock()


def _log(
    event_name: str,
    *,
    operation: Operation,
    outcome: Outcome,
    severity: Severity = "INFO",
    duration_ms: float | None = None,
    error_type: str | None = None,
    retry_count: int | None = None,
    count: int | None = None,
    fields: Mapping[str, JsonValue] | None = None,
) -> None:
    """Write one fixed-schema watchdog record to container stdout.

    `fields` carries an event's own structured body (a stall dump's threads);
    it can add keys but never overwrite the fixed schema's.
    """
    try:
        created = time.time()
        payload: dict[str, JsonValue] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(created))
            + f".{int(created % 1 * 1000):03d}Z",
            "severity": severity,
            "event.name": event_name,
            "service.name": "therapy",
            "service.version": SERVICE_VERSION,
            "service.instance.id": f"watchdog-{os.getpid()}",
            "deployment.environment": _environment(),
            "component": "watchdog",
            "operation": operation,
            "outcome": outcome,
        }
        if duration_ms is not None:
            payload["duration_ms"] = duration_ms
        if error_type is not None:
            payload["error.type"] = error_type
        if retry_count is not None:
            payload["retry_count"] = retry_count
        if count is not None:
            payload["count"] = count
        for key, value in (fields or {}).items():
            payload.setdefault(key, value)
        line = json.dumps(payload, sort_keys=True)
        # The stall dump monitor logs from its own thread; one line per record.
        with _EMIT_LOCK:
            print(line, flush=True)
    except Exception:
        print(f"[watchdog] {event_name}", flush=True)


def log_stall_event(event: StallEvent) -> None:
    """Route the stall dump monitor's records through the fixed schema."""
    _log(
        event.name,
        operation="stall_dump",
        outcome=event.outcome,
        severity=event.severity,
        duration_ms=event.duration_ms,
        error_type=event.error_type,
        fields=event.fields,
    )


def _environment() -> str:
    """Return the bounded deployment environment used by broad telemetry."""
    environment = os.environ.get("THERAPY_ENVIRONMENT", "development")
    if environment in {"development", "test", "dogfood", "vps-test"}:
        return environment
    return "development"


def _exit_code(returncode: int | None) -> int:
    """Convert a subprocess returncode into a shell-style exit code."""
    if returncode is None:
        return 0
    if returncode < 0:
        return 128 + abs(returncode)
    return returncode


def probe(url: str, timeout: float) -> bool:
    """Return True iff one HTTP GET receives status 200."""
    try:
        uds = os.environ.get("WATCHDOG_UDS", "").strip() or os.environ.get("THERAPY_UDS", "").strip()
        if uds:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(timeout)
                sock.connect(uds)
                connection = http.client.HTTPConnection("localhost", timeout=timeout)
                connection.sock = sock
                connection.request("GET", "/health")
                with connection.getresponse() as response:
                    return response.status == 200
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


class Watchdog:
    """Supervise a child process with process and HTTP health checks."""

    def __init__(
        self,
        cmd: list[str],
        url: str,
        interval: float,
        timeout: float,
        max_failures: int,
        grace: float,
        stall_dumps: StallDumps | None = None,
    ) -> None:
        if not cmd:
            raise ValueError("cmd must contain at least one argument")
        if interval <= 0:
            raise ValueError("interval must be greater than 0")
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0")
        if max_failures < 1:
            raise ValueError("max_failures must be at least 1")
        if grace < 0:
            raise ValueError("grace must be greater than or equal to 0")

        self.cmd = cmd
        self.url = url
        self.interval = interval
        self.timeout = timeout
        self.max_failures = max_failures
        self.grace = grace
        self.child: subprocess.Popen[bytes] | None = None
        self.restart_count = 0
        self.stall_dumps = stall_dumps

        self._consecutive_failures = 0
        self._last_exit_code = 0
        self._last_start = 0.0
        self._last_success = 0.0
        self._next_probe = 0.0
        self._stop_requested = threading.Event()

    def request_stop(self) -> None:
        """Ask the run loop to stop without using process signals."""
        self._stop_requested.set()

    def start_child(self) -> None:
        """Start the supervised command in its own process session."""
        check_compatibility()
        env = self._child_env()
        try:
            self.child = subprocess.Popen(self.cmd, start_new_session=True, env=env)
        except OSError as exc:
            _log(
                "watchdog.child.start",
                operation="start",
                outcome="error",
                severity="ERROR",
                error_type=type(exc).__name__,
            )
            raise
        self._last_start = time.monotonic()
        self._last_success = self._last_start
        self._next_probe = self._last_start + self.grace
        self._consecutive_failures = 0
        if self.stall_dumps is not None:
            self.stall_dumps.child_started(self.child.pid)
        _log("watchdog.child.start", operation="start", outcome="success")

    def stop_child(self) -> None:
        """Terminate the child process group, escalating to SIGKILL if needed."""
        child = self.child
        if child is None:
            self._last_exit_code = 0
            return
        if self.stall_dumps is not None:
            self.stall_dumps.child_stopped()

        if child.poll() is not None:
            self._last_exit_code = _exit_code(child.returncode)
            self.child = None
            _log(
                "watchdog.child.stop",
                operation="stop",
                outcome="success",
                duration_ms=self._child_uptime_ms(),
            )
            return

        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

        try:
            child.wait(timeout=STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            _log(
                "watchdog.child.stop",
                operation="stop",
                outcome="timeout",
                severity="WARNING",
                duration_ms=self._child_uptime_ms(),
                error_type="TimeoutExpired",
            )
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()

        self._last_exit_code = _exit_code(child.returncode)
        self.child = None
        _log(
            "watchdog.child.stop",
            operation="stop",
            outcome="success",
            duration_ms=self._child_uptime_ms(),
        )

    def run_forever(self) -> int:
        """Run until a stop request or signal, returning the child exit code."""
        check_compatibility()
        previous_handlers = self._install_signal_handlers()
        if self.stall_dumps is not None:
            try:
                self.stall_dumps.start()
            except Exception as exc:  # noqa: BLE001 - a diagnostic never blocks the server
                self._disable_stall_dumps(exc)
        try:
            self.start_child()
            while not self._stop_requested.is_set():
                if self._restart_exited_child():
                    continue

                now = time.monotonic()
                if now >= self._next_probe:
                    if self._probe_failed():
                        continue
                    self._next_probe = time.monotonic() + self.interval

                sleep_for = max(0.0, min(LOOP_SLEEP, self._next_probe - now))
                self._stop_requested.wait(sleep_for)
        finally:
            self.stop_child()
            if self.stall_dumps is not None:
                self.stall_dumps.stop()
            self._restore_signal_handlers(previous_handlers)

        return self._last_exit_code

    def _child_env(self) -> dict[str, str] | None:
        """The child's environment, with the stall dump channel when it works."""
        if self.stall_dumps is None:
            return None
        try:
            return {**os.environ, **self.stall_dumps.child_env()}
        except Exception as exc:  # noqa: BLE001 - a diagnostic never blocks the server
            self._disable_stall_dumps(exc)
            return None

    def _disable_stall_dumps(self, exc: Exception) -> None:
        """Carry on without stall dumps, and say so loudly.

        The dump explains outages; it must never cause one. The supervisor's
        real job, keeping the server up, goes on without it.
        """
        _log(
            UNAVAILABLE_EVENT,
            operation="stall_dump",
            outcome="error",
            severity="ERROR",
            error_type=type(exc).__name__,
        )
        stall_dumps, self.stall_dumps = self.stall_dumps, None
        if stall_dumps is not None:
            try:
                stall_dumps.stop()
            except Exception:  # noqa: BLE001 - already reported as unavailable
                pass

    def _install_signal_handlers(self) -> list[tuple[int, _SignalHandler]]:
        """Install stop handlers when running in the main thread."""
        if threading.current_thread() is not threading.main_thread():
            return []

        previous_handlers: list[tuple[int, _SignalHandler]] = []

        def handle_stop(signum: int, _frame: FrameType | None) -> None:
            _log("watchdog.stop.requested", operation="stop", outcome="success")
            self.request_stop()

        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers.append((signum, signal.getsignal(signum)))
            signal.signal(signum, handle_stop)
        return previous_handlers

    def _restore_signal_handlers(
        self, previous_handlers: list[tuple[int, _SignalHandler]]
    ) -> None:
        """Restore signal handlers replaced by run_forever."""
        for signum, handler in previous_handlers:
            signal.signal(signum, handler)

    def _restart_exited_child(self) -> bool:
        """Restart after a process crash; return True when restarted."""
        child = self.child
        if child is None or child.poll() is None:
            return False

        uptime_ms = self._child_uptime_ms()
        self._last_exit_code = _exit_code(child.returncode)
        _log(
            "watchdog.child.exited",
            operation="restart",
            outcome="error",
            severity="WARNING",
            duration_ms=uptime_ms,
            retry_count=self.restart_count + 1,
        )
        self.child = None
        self.restart_count += 1
        try:
            self.start_child()
        except OSError as exc:
            _log(
                "watchdog.child.restart",
                operation="restart",
                outcome="error",
                severity="ERROR",
                duration_ms=uptime_ms,
                error_type=type(exc).__name__,
                retry_count=self.restart_count,
            )
            raise
        _log(
            "watchdog.child.restart",
            operation="restart",
            outcome="success",
            duration_ms=uptime_ms,
            retry_count=self.restart_count,
        )
        return True

    def _probe_failed(self) -> bool:
        """Probe health and restart the child after too many failures."""
        if probe(self.url, self.timeout):
            if self._consecutive_failures:
                _log(
                    "watchdog.probe.recovered",
                    operation="probe",
                    outcome="success",
                    duration_ms=self._since_last_success_ms(),
                    count=self._consecutive_failures,
                )
            self._consecutive_failures = 0
            self._last_success = time.monotonic()
            return False

        self._consecutive_failures += 1
        _log(
            "watchdog.probe.failed",
            operation="probe",
            outcome="error",
            severity="WARNING",
            duration_ms=self._since_last_success_ms(),
            count=self._consecutive_failures,
        )
        if self._consecutive_failures < self.max_failures:
            return False

        _log(
            "watchdog.probe.threshold",
            operation="probe",
            outcome="error",
            severity="ERROR",
            duration_ms=self._since_last_success_ms(),
            count=self._consecutive_failures,
        )
        uptime_ms = self._child_uptime_ms()
        # Last look at the hung server, while it is still the hung server.
        if self.stall_dumps is not None:
            self.stall_dumps.dump_before_restart()
        self.stop_child()
        self.restart_count += 1
        try:
            self.start_child()
        except OSError as exc:
            _log(
                "watchdog.child.restart",
                operation="restart",
                outcome="error",
                severity="ERROR",
                duration_ms=uptime_ms,
                error_type=type(exc).__name__,
                retry_count=self.restart_count,
            )
            raise
        _log(
            "watchdog.child.restart",
            operation="restart",
            outcome="success",
            duration_ms=uptime_ms,
            retry_count=self.restart_count,
        )
        return True

    def _child_uptime_ms(self) -> float:
        """Return current child uptime in milliseconds."""
        if not self._last_start:
            return 0.0
        return round((time.monotonic() - self._last_start) * 1000, 3)

    def _since_last_success_ms(self) -> float:
        """Return milliseconds since the last successful start or probe."""
        if not self._last_success:
            return 0.0
        return round((time.monotonic() - self._last_success) * 1000, 3)


def _float_env(name: str, default: float) -> float:
    """Parse a float environment variable."""
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float") from exc


def _int_env(name: str, default: int) -> int:
    """Parse an integer environment variable."""
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _watched_worker_count() -> int:
    """How many worker loops to watch: the server's setting, or none if invalid.

    The server degrades on the same invalid setting rather than refusing to
    start (it runs no workers then), so the supervisor does too: refusing would
    leave a container whose PID 1 never starts the server at all.
    """
    try:
        return voice_worker_count(os.environ)
    except ValueError as exc:
        _log(
            "watchdog.configuration.invalid",
            operation="start",
            outcome="error",
            severity="ERROR",
            error_type=type(exc).__name__,
        )
        return 0


def main() -> int:
    """Build a watchdog from environment variables and run it."""
    try:
        auth_required()
    except SystemExit as error:

        def stop(_signum: int, _frame: FrameType | None) -> None:
            raise SystemExit(0)

        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, stop)
        print(error, file=sys.stderr, flush=True)
        # Stay alive so Docker's restart policy does not repeat the error.
        while True:
            signal.pause()

    try:
        cmd = shlex.split(os.environ.get("WATCHDOG_CMD", DEFAULT_CMD))
        grace = _float_env("WATCHDOG_GRACE", DEFAULT_GRACE)
        settings = StallDumpSettings.from_env(os.environ)
        evidence_path = os.environ.get(STALL_EVIDENCE_PATH_ENV)
        watchdog = Watchdog(
            cmd=cmd,
            url=os.environ.get("WATCHDOG_URL", DEFAULT_URL),
            interval=_float_env("WATCHDOG_INTERVAL", DEFAULT_INTERVAL),
            timeout=_float_env("WATCHDOG_TIMEOUT", DEFAULT_TIMEOUT),
            max_failures=_int_env("WATCHDOG_FAILURES", DEFAULT_FAILURES),
            grace=grace,
            # The startup allowance the health probe already grants doubles as
            # the deadline for the first heartbeat.
            stall_dumps=(
                None
                if settings is None
                else StallDumpMonitors.for_each_loop(
                    settings,
                    emit=log_stall_event,
                    first_beat_s=grace,
                    worker_count=_watched_worker_count(),
                    guest_evidence_path=Path(evidence_path) if evidence_path else None,
                )
            ),
        )
    except ValueError as exc:
        _log(
            "watchdog.configuration.invalid",
            operation="start",
            outcome="error",
            severity="ERROR",
            error_type=type(exc).__name__,
        )
        return 2

    return watchdog.run_forever()


if __name__ == "__main__":
    raise SystemExit(main())
