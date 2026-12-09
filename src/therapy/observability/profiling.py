"""Continuous profiling — the one instrument that runs inside what it measures.

Metrics say a stage was slow; a profile says what the process was doing while it
was. `therapy_turn_stage_duration_seconds{stage=...}` and this module are meant
to be read together, which is why the profile tags reuse dimensions that already
exist rather than inventing a parallel vocabulary.

Three properties this module owes the rest of the system, in order:

1. **Off unless asked for.** A sampler is measurable co-load on the process under
   test, and the voice lanes gate on per-AC timings. `THERAPY_PROFILING` is the
   switch, and it defaults to off on every deployment.
2. **Never fatal.** The SDK is an optional extra. A missing wheel, an unreachable
   server or a refusing sampler degrades to no profiling and a logged event; it
   never takes a start-up down.
3. **Free when disabled.** Call sites tag unconditionally, so the disabled path
   must not import the SDK or allocate.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from collections.abc import Generator

    from therapy.observability.config import ObservabilityConfig

#: Sampled at this rate the profiler is a diagnostic; well above it, it becomes
#: the thing being diagnosed. The default is deliberately below the 25 Hz native
#: py-spy recording the test harness already refuses to co-run with a gate.
DEFAULT_SAMPLE_HZ: Final = 20
MAX_SAMPLE_HZ: Final = 100

_APPLICATION_NAME: Final = "therapy"

_lock = threading.Lock()
_sdk: ModuleType | None = None


def _load_sdk() -> ModuleType | None:
    """Import the profiling SDK, or return None if it is not installed.

    Seam, not indirection: this is what the unit lane substitutes, and what keeps
    the optional extra genuinely optional on hosts that never profile.
    """
    try:
        import pyroscope
    except Exception:  # pragma: no cover - exercised by the missing-SDK test
        return None
    return pyroscope


def is_profiling() -> bool:
    """Whether a sampler is currently attached to this process."""
    return _sdk is not None


def start_profiling(config: ObservabilityConfig, *, build_version: str) -> bool:
    """Attach the sampler if configured; return whether it is running.

    Never raises. A caller that wants to know whether profiling is live reads the
    return value; a caller that does not care can ignore it and still start.
    """
    global _sdk

    from therapy.observability.telemetry import emit_event

    if not config.profiling_enabled or not config.profiling_endpoint:
        return False

    with _lock:
        if _sdk is not None:
            return True

        sdk = _load_sdk()
        if sdk is None:
            emit_event(
                "profiling.unavailable",
                severity=logging.WARNING,
                component="observability",
                operation="start_profiling",
                outcome="sdk_missing",
            )
            return False

        try:
            sdk.configure(
                application_name=_APPLICATION_NAME,
                server_address=config.profiling_endpoint,
                sample_rate=config.profiling_sample_hz,
                # The stages this campaign argues about — STT decode, TTS
                # synthesis — run in worker threads and spend most of their wall
                # clock blocked, not on CPU. A GIL-only, on-CPU profile shows an
                # idle process for exactly the interval worth explaining.
                oncpu=False,
                gil_only=False,
                report_pid=True,
                report_thread_id=True,
                tags={
                    "environment": config.environment,
                    "version": build_version,
                },
            )
        except Exception:
            emit_event(
                "profiling.unavailable",
                severity=logging.WARNING,
                component="observability",
                operation="start_profiling",
                outcome="configure_failed",
            )
            return False

        _sdk = sdk

    emit_event(
        "profiling.started",
        severity=logging.INFO,
        component="observability",
        operation="start_profiling",
        outcome="success",
        # `emit_event` carries a fixed field set; the sample rate rides `count`
        # because it is the only numeric slot, and it is the number you need to
        # know whether a recorded run's overhead is comparable to another's.
        count=config.profiling_sample_hz,
    )
    return True


def stop_profiling() -> None:
    """Detach the sampler if one is attached. Safe to call when none is."""
    global _sdk

    with _lock:
        sdk = _sdk
        _sdk = None

    if sdk is None:
        return
    try:
        sdk.shutdown()
    except Exception:  # pragma: no cover - shutdown is best effort by design
        pass


@contextmanager
def profiled(**tags: str) -> Generator[None]:
    """Tag every sample taken on this thread inside the block.

    Tags are thread-local in the SDK, which is what makes this usable at the
    executor seam: the worker thread carries the tag for exactly the work it is
    running. Keep the values bounded — a profile label has the same cardinality
    cost a metric label does.
    """
    sdk = _sdk
    if sdk is None:
        yield
        return
    try:
        wrapper: Any = sdk.tag_wrapper(dict(tags))
    except Exception:  # pragma: no cover - tagging never fails the caller's work
        yield
        return
    with wrapper:
        yield
