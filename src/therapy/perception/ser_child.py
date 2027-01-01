"""SER's analyser in its own process, run by TheraPy's SER adapter.

Run with SER's interpreter: `python ser_child.py '<json options>'`. It imports
nothing from TheraPy. One JSON line per message on each side: TheraPy sends
`{"id", "sample_rate_hz", "pcm16", "language"}` (base64, mono, 16-bit little-endian) and
gets back `{"id", "record"}` with SER's record unchanged, or `{"id", "error"}`.
The first line it writes says whether the model loaded. SER runs the model in
its own worker, which compiles numerical code into `cache_dir` while loading
and never becomes ready without a writable one.

SER loads at the priority this process was started with, because a load at
the lowest priority beside busy neighbours can miss its deadline; only one
child loads at a time per cache directory, so a second one finds the cache
warm. Once loaded, every other process in this process group (SER's workers)
drops to nice 19 and SCHED_IDLE, again after every answer in case SER started
a new one. This process stays where it was, so a worker SER starts again
loads at the same priority as the first.
"""

# pyright: reportMissingImports=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false

import base64
import ctypes
import fcntl
import inspect
import json
import os
import signal
import sys
from collections.abc import Callable
from typing import Any

_PR_SET_PDEATHSIG = 1


def arm_owner_death_signal(owner_pid: object, on_owner_loss: Callable[[], None] | None = None) -> None:
    """End this process group, SER's workers included, when TheraPy's process ends.

    The child leads its own process group so a timeout can end SER's workers
    with it; that also takes it out of reach of whoever ends TheraPy's group.
    """

    def end_group(signum: int, frame: object) -> None:
        try:
            if on_owner_loss is not None and signum == death_signal:
                on_owner_loss()
        finally:
            os.killpg(0, signal.SIGKILL)

    # Supervisor TERM also runs during a replacement. Only actual owner loss
    # releases the shared directory the next incarnation needs.
    death_signal = signal.SIGTERM if on_owner_loss is None else signal.SIGUSR1
    signal.signal(death_signal, end_group)
    if death_signal != signal.SIGTERM:
        signal.signal(signal.SIGTERM, end_group)
    try:
        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, death_signal)
    except (AttributeError, OSError):
        pass
    if isinstance(owner_pid, int) and os.getppid() != owner_pid:
        end_group(death_signal, None)


def _lower_the_workers() -> dict[str, int]:
    """Nice 19 and SCHED_IDLE for every thread of every other process in this group."""
    me, group = os.getpid(), os.getpgrp()
    lowered = idle = 0
    for stat in os.listdir("/proc"):
        if not stat.isdigit() or int(stat) == me:
            continue
        try:
            with open(f"/proc/{stat}/stat", encoding="ascii") as handle:
                fields = handle.read().rsplit(")", 1)[1].split()
            if int(fields[2]) != group or fields[0] == "Z":
                continue
            threads = [int(tid) for tid in os.listdir(f"/proc/{stat}/task")]
        except (OSError, ValueError, IndexError):
            continue
        lowered += 1
        for tid in threads:
            try:
                os.setpriority(os.PRIO_PROCESS, tid, 19)
                os.sched_setscheduler(tid, os.SCHED_IDLE, os.sched_param(0))
                idle += 1
            except (AttributeError, OSError):
                pass
    return {"lowered": lowered, "idle_threads": idle}


def main() -> int:
    options = json.loads(sys.argv[1])
    arm_owner_death_signal(options.get("owner_pid"))
    protocol = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)

    def send(message: dict[str, object]) -> None:
        protocol.write(json.dumps(message) + "\n")

    threads = str(options.get("max_threads", 2))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = threads
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cache_dir = options["cache_dir"]
    try:
        os.makedirs(cache_dir, exist_ok=True)
        if not os.access(cache_dir, os.W_OK):
            raise PermissionError(cache_dir)
        start_lock = os.open(os.path.join(cache_dir, ".start.lock"), os.O_RDWR | os.O_CREAT)
        fcntl.flock(start_lock, fcntl.LOCK_EX)
    except OSError:
        send({"ready": False, "error": "cache_dir"})
        return 3
    os.environ["NUMBA_CACHE_DIR"] = cache_dir
    try:
        import numpy as np
        from ser.api import (
            AnalysisConfig,
            AnalysisModelUnavailableError,
            AnalysisUsageError,
            UtteranceAnalyzer,
        )
    except ImportError:
        send({"ready": False, "error": "missing_dependency"})
        return 3
    try:
        config_kwargs: dict[str, Any] = {
            "min_duration_s": options["min_duration_s"],
            "max_duration_s": options["max_duration_s"],
            "timeout_floor_s": options["timeout_floor_s"],
            "timeout_per_audio_second": options["timeout_per_audio_second"],
            "isolation": "worker",
            "max_threads": options["max_threads"],
            "worker_nice": 0,
            "worker_start_timeout_s": options["start_timeout_s"],
        }
        params = inspect.signature(AnalysisConfig).parameters
        accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if accepts_kwargs or "schema_version" in params:
            config_kwargs["schema_version"] = "ser.utterance/v3"
        framing = {
            "frame_mode": options.get("frame_mode") or options.get("stream_frame_mode"),
            "silence_rms_dbfs": options.get("silence_rms_dbfs"),
            "phrase_pause_hops": options.get("phrase_pause_hops"),
            "phrase_min_active_hops": options.get("phrase_min_active_hops"),
            "phrase_max_hops": options.get("phrase_max_hops"),
        }
        for key, value in framing.items():
            if value is None:
                continue
            if not accepts_kwargs and key not in params:
                raise ValueError(f"Installed ser AnalysisConfig does not support {key!r}")
            config_kwargs[key] = value
        analyzer = UtteranceAnalyzer.load(
            profile=options["profile"],
            model_path=options.get("model_path"),
            expected_sha256=options.get("expected_sha256"),
            config=AnalysisConfig(**config_kwargs),
        )
    except AnalysisModelUnavailableError:
        send({"ready": False, "error": "model_unavailable"})
        return 3
    except Exception:
        send({"ready": False, "error": "model_load"})
        return 3
    finally:
        fcntl.flock(start_lock, fcntl.LOCK_UN)
    send({"ready": True, **_lower_the_workers()})
    for line in sys.stdin:
        request = json.loads(line)
        samples = (
            np.frombuffer(base64.b64decode(request["pcm16"]), dtype="<i2").astype(
                np.float32
            )
            / np.float32(32768.0)
        ).astype(np.float32)
        fcntl.flock(start_lock, fcntl.LOCK_EX)
        try:
            answer = {
                "record": dict(
                    analyzer.analyze(
                        samples,
                        sample_rate_hz=request["sample_rate_hz"],
                        language=request["language"],
                    )
                )
            }
        except AnalysisUsageError:
            answer = {"error": "usage"}
        except Exception as exc:
            answer = {"error": type(exc).__name__}
        record = answer.get("record", {})
        recycle = (
            isinstance(record, dict)
            and record.get("status") in ("timeout", "model_error")
        ) or ("error" in answer and answer["error"] != "usage")
        if not recycle:
            _lower_the_workers()
        send({"id": request["id"], **answer})
        if recycle:
            os.killpg(0, signal.SIGKILL)
        fcntl.flock(start_lock, fcntl.LOCK_UN)
    # The owner's pipe can close before the parent-death signal runs.
    os.killpg(0, signal.SIGKILL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
