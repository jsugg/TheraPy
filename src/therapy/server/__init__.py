"""FastAPI backend: serves the PWA, WebRTC signaling, review UI."""

import os
import sys
from time import monotonic
from uuid import uuid4

_STARTUP_ATTEMPT_ENV = "THERAPY_E2E_STARTUP_ATTEMPT"
E2E_WITNESS_HEADER = "X-Therapy-E2E-Startup"


def announce_e2e_startup() -> None:
    """Mint one identity per launcher invocation, inherited by Uvicorn workers."""
    if os.getenv("THERAPY_E2E_SERVER_ID"):
        os.environ[_STARTUP_ATTEMPT_ENV] = uuid4().hex


def e2e_startup_witness() -> str | None:
    """Return the marked attempt and a sample of the producer's monotonic clock."""
    marker, attempt = (
        os.getenv("THERAPY_E2E_SERVER_ID"),
        os.getenv(_STARTUP_ATTEMPT_ENV),
    )
    return f"{marker} {attempt} {monotonic()}" if marker and attempt else None


def e2e_http_witness() -> str | None:
    """Include the serving process so a Uvicorn worker replacement is visible."""
    witness = e2e_startup_witness()
    return f"{witness} {os.getpid()}" if witness else None


def report_e2e_boot_phase(phase: str) -> None:
    """Write an isolated-server milestone independently of the log level."""
    if marker := os.getenv("THERAPY_E2E_SERVER_ID"):
        if (path := os.getenv("THERAPY_E2E_PROGRESS_PATH")) and (
            witness := e2e_startup_witness()
        ):
            # An append keeps the first attempt visible even after replacement.
            try:
                with open(path, "a", encoding="utf-8") as progress:
                    progress.write(f"{witness} {phase}\n")
            except OSError as error:
                sys.stderr.write(
                    f"HARNESS: cannot append startup evidence ({type(error).__name__})\n"
                )
        sys.stderr.write(f"HARNESS: boot {marker} {phase}\n")
        sys.stderr.flush()


def report_e2e_warm_phase(phase: str) -> None:
    """Publish local warm-up progress only for isolated warm fixtures."""
    if os.getenv("THERAPY_E2E_WARM_PROGRESS") == "1":
        report_e2e_boot_phase(f"warm phase {phase}")


def report_e2e_warm_budgets() -> None:
    """Report the same warm settings the isolated server's work uses."""
    if not (
        os.getenv("THERAPY_E2E_SERVER_ID")
        and os.getenv("THERAPY_E2E_WARM_PROGRESS") == "1"
    ):
        return
    from therapy.dialogue.reply_warmth import LLM_PREWARM_TIMEOUT_S
    from therapy.inference.client import warm_timeout_s
    from therapy.voice.workers.settings import WorkerPoolSettings

    try:
        stt = warm_timeout_s()
        workers = WorkerPoolSettings.from_env()
    except ValueError:
        report_e2e_boot_phase("warm budgets invalid")
    else:
        report_e2e_boot_phase(
            f"warm budgets {LLM_PREWARM_TIMEOUT_S} {stt} "
            f"{workers.warm_timeout_s} {workers.worker_count}"
        )
