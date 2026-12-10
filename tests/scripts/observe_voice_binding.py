#!/usr/bin/env python3
"""Plan or explicitly run one diagnostic. No models, preflight or child by default."""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, TextIO, cast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.utils.marker_processes import (
    _stat_fields,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.voice_binding_observer import (
    BindingObserver,
    method_source_identity,
    snapshot_resources,
)

_PHASES = ("binding_window", "fixed_work", "sleep", "gc_control")
_PYTEST_PHASES = ("pytest_window", "fixed_work", "sleep", "gc_control")
_SCRIPT = "/app/tests/scripts/observe_voice_binding.py"
_MAX_FRAME = 2 * 1024 * 1024


def verify_guest_identity(record: dict[str, Any], *, proc: Path = Path("/proc")) -> int:
    """Verify exactly one already-recorded PID, incarnation and parent. Never scan."""
    for field in ("pid", "ppid", "start_ticks", "parent_start_ticks"):
        value = record.get(field)
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < (2 if field in {"pid", "ppid"} else 1)
        ):
            raise ValueError(f"missing or unsafe guest {field}")
    token = record.get("identity")
    if not isinstance(token, str) or not token:
        raise ValueError("missing guest identity")
    pid, parent = record["pid"], record["ppid"]
    try:
        fields = _stat_fields(proc / str(pid))
        parent_fields = _stat_fields(proc / str(parent))
        argv = (proc / str(pid) / "cmdline").read_bytes().decode().split("\0")
        token_at = argv.index("--identity") + 1
        valid = (
            int(fields[1]) == parent
            and int(fields[19]) == record["start_ticks"]
            and int(parent_fields[19]) == record["parent_start_ticks"]
            and _SCRIPT in argv
            and "--guest" in argv
            and "--execute" in argv
            and argv[token_at] == token
        )
    except (OSError, ValueError, IndexError, UnicodeError) as error:
        raise ValueError("guest identity cannot be verified") from error
    if not valid:
        raise ValueError("guest PID, token, command or lineage changed")
    return pid


def _hello_valid(record: dict[str, Any], identity: str | None) -> bool:
    return (
        record.get("kind") == "hello"
        and isinstance(record.get("identity"), str)
        and bool(record["identity"])
        and (identity is None or record["identity"] == identity)
        and all(
            isinstance(record.get(k), int)
            and not isinstance(record[k], bool)
            and record[k] > (1 if k in {"pid", "ppid"} else 0)
            for k in ("pid", "ppid", "start_ticks", "parent_start_ticks")
        )
    )


def stop_verified_guest(record: dict[str, Any], *, proc: Path = Path("/proc")) -> int:
    """Pin one PID before verification; never use a reusable numeric PID to signal."""
    pid = record.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        raise ValueError("missing or unsafe guest pid")
    open_pidfd = getattr(os, "pidfd_open", None)
    send_pidfd = getattr(signal, "pidfd_send_signal", None)
    if not callable(open_pidfd) or not callable(send_pidfd):
        raise RuntimeError("pidfd unavailable; guest cleanup unresolved")
    fd = cast(Callable[[int, int], int], open_pidfd)(pid, 0)
    try:
        verified = verify_guest_identity(record, proc=proc)
        send_pidfd(fd, signal.SIGTERM, None, 0)
        return verified
    finally:
        os.close(fd)


def capture_transport(
    command: Sequence[str],
    output: Path,
    *,
    timeout_s: float,
    identity: str | None = None,
    stop_owned: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    phases: Sequence[str] = _PHASES,
) -> dict[str, Any]:
    """Own one child and a bounded JSON handshake. Fake guests use this same path.

    Close stdin first on failure, allowing a guest waiting for GO to stop normally.
    No missing/partial HELLO can authorize a signal. Unverified cleanup remains
    explicitly unresolved rather than claiming that a Docker client exit reaps a guest.
    """
    started_ns = time.monotonic_ns()
    deadline = time.monotonic() + timeout_s
    report: dict[str, Any] = {
        "hello": None,
        "host_windows": [],
        "result": None,
        "error": None,
        "cleanup": None,
        "process_reaped": False,
    }
    selector = selectors.DefaultSelector()
    with (output / "guest-stderr.log").open("wb") as stderr:
        process = subprocess.Popen(
            list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr
        )
        assert process.stdin is not None
        assert process.stdout is not None
        selector.register(process.stdout, selectors.EVENT_READ)
        buffer: bytes = b""
        phase_index = 0
        open_window: dict[str, Any] | None = None
        frames: list[dict[str, Any]] = []
        try:
            while report["result"] is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(max(0, remaining)):
                    raise TimeoutError("guest protocol deadline")
                chunk = os.read(process.stdout.fileno(), 4096)
                if not chunk:
                    raise ValueError("guest EOF before complete result")
                buffer += chunk
                if len(buffer) > _MAX_FRAME:
                    raise ValueError("guest frame exceeds bounded transport")
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    decoded: Any = json.loads(line)
                    if not isinstance(decoded, dict):
                        raise ValueError("guest frame is not an object")
                    record = cast(dict[str, Any], decoded)
                    if len(frames) >= 128:
                        raise ValueError("guest frame count exceeded")
                    frames.append(record)
                    if report["hello"] is None:
                        if not _hello_valid(record, identity):
                            raise ValueError("incomplete or unexpected guest HELLO")
                        report["hello"] = record
                    elif record.get("kind") == "ready":
                        if (
                            phase_index >= len(phases)
                            or open_window is not None
                            or record.get("phase") != phases[phase_index]
                        ):
                            raise ValueError("guest window order changed")
                        open_window = {
                            "phase": record["phase"],
                            "start_ns": time.monotonic_ns(),
                        }
                        process.stdin.write(
                            (json.dumps({"go": record["phase"]}) + "\n").encode()
                        )
                        process.stdin.flush()
                    elif record.get("kind") == "closed":
                        if (
                            open_window is None
                            or record.get("phase") != open_window["phase"]
                        ):
                            raise ValueError("guest closed an unowned window")
                        report["host_windows"].append(
                            {**open_window, "end_ns": time.monotonic_ns()}
                        )
                        open_window = None
                        phase_index += 1
                    elif (
                        record.get("kind") == "result"
                        and phase_index == len(phases)
                        and open_window is None
                    ):
                        if not isinstance(record.get("data"), dict):
                            raise ValueError("guest result is not an object")
                        report["result"] = record["data"]
                    else:
                        raise ValueError("unexpected guest protocol frame")
            process.stdin.close()
            report["exit"] = process.wait(
                timeout=max(0.01, deadline - time.monotonic())
            )
            report["process_reaped"] = True
        except (OSError, ValueError, TimeoutError, subprocess.TimeoutExpired) as error:
            report["error"] = f"{type(error).__name__}: {error}"
            if not process.stdin.closed:
                process.stdin.close()
            try:
                report["exit"] = process.wait(timeout=2.0)
                report["process_reaped"] = True
                report["cleanup"] = {"status": "normal EOF shutdown"}
            except subprocess.TimeoutExpired:
                hello = report["hello"]
                if hello is None or stop_owned is None:
                    report["cleanup"] = {
                        "status": "unresolved",
                        "reason": "no verified complete guest identity or cleanup capability",
                    }
                else:
                    try:
                        report["cleanup"] = stop_owned(hello)
                    except Exception as cleanup_error:
                        report["cleanup"] = {
                            "status": "unresolved",
                            "reason": type(cleanup_error).__name__,
                        }
                    try:
                        report["exit"] = process.wait(timeout=5.0)
                        report["process_reaped"] = True
                    except subprocess.TimeoutExpired:
                        report["cleanup"]["client_wait"] = "unresolved"
        finally:
            selector.close()
            process.stdout.close()
            report["host_entire_guest"] = {
                "start_ns": started_ns,
                "end_ns": time.monotonic_ns(),
            }
            report["partial_window"] = open_window
            report["frames"] = frames
    return report


def _phase(phase: str, call: Callable[[], Any], stream: TextIO) -> Any:
    print(json.dumps({"kind": "ready", "phase": phase}), file=stream, flush=True)
    line = sys.stdin.readline()
    if not line or json.loads(line) != {"go": phase}:
        raise RuntimeError("host closed or changed GO handshake")
    try:
        return call()
    finally:
        print(json.dumps({"kind": "closed", "phase": phase}), file=stream, flush=True)


def _source(path: str) -> dict[str, Any]:
    resolved = Path(path).resolve()
    return {
        "path": str(resolved),
        "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
    }


def execute_guest(identity: str, *, pytest_context: bool = False) -> int:
    """Real entry is reachable only via explicit --execute --guest. No tests call it."""
    pid, parent = os.getpid(), os.getppid()
    protocol = sys.stdout
    try:
        hello = {
            "kind": "hello",
            "identity": identity,
            "pid": pid,
            "ppid": parent,
            "start_ticks": int(_stat_fields(Path("/proc") / str(pid))[19]),
            "parent_start_ticks": int(_stat_fields(Path("/proc") / str(parent))[19]),
        }
        if not _hello_valid(hello, identity):
            raise ValueError("guest lineage is incomplete or unsafe")
    except (OSError, ValueError, IndexError) as error:
        print(
            json.dumps(
                {
                    "kind": "setup_error",
                    "identity": identity,
                    "pid": pid,
                    "ppid": parent,
                    "error": type(error).__name__,
                    "lineage": "unavailable; no observation or signalling authorized",
                }
            ),
            file=protocol,
            flush=True,
        )
        return 2
    print(json.dumps(hello), file=protocol, flush=True)
    if pytest_context:
        from tests.utils.voice_binding_pytest import observe_pytest_context

        code, payload = observe_pytest_context(
            lambda name, call: _phase(name, call, protocol)
        )
        payload["source"]["script"] = _source(__file__)
        print(
            json.dumps({"kind": "result", "data": payload}), file=protocol, flush=True
        )
        return code
    # Imports are outside the host binding bracket, but unlike pytest this is a
    # standalone heap. The observer is installed BEFORE normal model prewarm.
    with redirect_stdout(sys.stderr):
        import numpy.lib._npyio_impl as numpy_io
        from kokoro_onnx import Kokoro
        from kokoro_onnx.tokenizer import Tokenizer

        from therapy.inference import service
        from therapy.integrations.pipecat import pipeline

    vendor = {
        "kokoro": _source(inspect.getfile(Kokoro)),
        "tokenizer": _source(inspect.getfile(Tokenizer)),
        "numpy_style": method_source_identity(numpy_io.NpzFile, "__getitem__"),
        "pipeline": _source(inspect.getfile(pipeline)),
        "service": _source(inspect.getfile(service)),
        "observer": _source(
            __import__(BindingObserver.__module__, fromlist=["__file__"]).__file__
        ),
        "script": _source(__file__),
    }
    if not (
        Path(vendor["kokoro"]["path"]).is_relative_to(Path(sys.prefix))
        and Path(vendor["numpy_style"]["method"]["source"]["path"]).is_relative_to(
            Path(sys.prefix)
        )
        and Path(vendor["numpy_style"]["facade"]["path"]).is_relative_to(
            Path(sys.prefix)
        )
    ):
        raise RuntimeError(
            "vendor modules did not resolve inside installed environment"
        )
    observer = BindingObserver(Kokoro)
    reports: list[dict[str, Any]] = []
    report_overflow = 0
    original_emit = service.emit_event

    def emit(event: str, **fields: Any) -> Any:
        nonlocal report_overflow
        result = original_emit(event, **fields)
        if event == "tts.voice.load":
            if len(reports) < 128:
                reports.append(
                    {
                        key: value
                        for key, value in fields.items()
                        if isinstance(value, (str, int, float, bool)) or value is None
                    }
                )
            else:
                report_overflow += 1
        return result

    context = {
        "pid": pid,
        "tid": __import__("threading").get_native_id(),
        "prewarm_session_already_present": pipeline._kokoro_session is not None,  # pyright: ignore[reportPrivateUsage]
        "inference_process": os.environ.get("THERAPY_INFERENCE_PROCESS"),
        "uses_inference_service": pipeline._uses_inference_service(),  # pyright: ignore[reportPrivateUsage]
        "gc_enabled": gc.isenabled(),
        "gc_threshold": gc.get_threshold(),
        "gc_count": gc.get_count(),
        "resources_before_prewarm": snapshot_resources(),
        "clock_info": {
            name: vars(time.get_clock_info(name))
            for name in ("perf_counter", "thread_time", "monotonic")
        },
    }
    status: dict[str, Any] = {"binding_error": None}

    def bindings() -> None:
        try:
            with redirect_stdout(sys.stderr):
                synthesizer = observer.measure("prewarm", pipeline.load_tts_synthesizer)
                voice = pipeline.voice_for("en", None)
                status["voice"] = voice
                for _ in range(20):
                    # Match the budget test's discarded return lifetime.
                    observer.measure(
                        "binding",
                        lambda: service._bind_voice(  # pyright: ignore[reportPrivateUsage]
                            synthesizer, voice, uuid.uuid4().hex
                        ),
                        voice=voice,
                    )
        except Exception as error:
            status["binding_error"] = type(error).__name__

    def fixed_work() -> int:
        checksum = 0
        for index in range(250_000):
            checksum = (checksum * 33 + index) & 0xFFFFFFFF
        return checksum

    service.emit_event = emit
    try:
        with observer:
            _phase("binding_window", bindings, protocol)
            status["fixed_work_checksum"] = _phase(
                "fixed_work",
                lambda: observer.measure("fixed_work", fixed_work),
                protocol,
            )
            _phase(
                "sleep",
                lambda: observer.measure("sleep_control", lambda: time.sleep(0.05)),
                protocol,
            )
            status["collected_control"] = _phase(
                "gc_control",
                lambda: observer.measure("gc_control", gc.collect),
                protocol,
            )
    finally:
        service.emit_event = original_emit
    payload = {
        "context": context,
        "source": vendor,
        "observation": observer.report(),
        "service_reports": reports,
        "service_report_overflow": report_overflow,
        **status,
        "limits": [
            "Diagnostic only, no budget verdict or cause attribution.",
            "Standalone heap/import history differs from failed pytest process.",
            "Transparent wrappers and resource reads perturb measured operations.",
            "Host brackets include transport and cannot verify individual guest operation clocks.",
            "Service emit_event is transparently forwarded, unlike the failed test's collector-only replacement. Service duration stops before emit; outer binding includes emit and nested observer overhead, not just native work.",
        ],
    }
    print(json.dumps({"kind": "result", "data": payload}), file=protocol, flush=True)
    return 0 if status["binding_error"] is None else 1


def execute_host(
    output_root: Path, timeout_s: float, *, pytest_context: bool = False
) -> int:
    from tests.scripts import launch_context, run_canonical_gate

    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="voice-binding-", dir=output_root))
    os.chmod(output, 0o700)
    identity = uuid.uuid4().hex

    def stop_owned(hello: dict[str, Any]) -> dict[str, Any]:
        if hello.get("identity") != identity:
            return {"status": "unresolved", "reason": "unexpected identity"}
        command = [
            "docker",
            "compose",
            "exec",
            "-T",
            "therapy",
            "uv",
            "run",
            "--locked",
            "python",
            _SCRIPT,
            "--execute",
            "--stop-owned-guest",
        ]
        try:
            stopped = subprocess.run(
                command,
                input=json.dumps(hello),
                text=True,
                capture_output=True,
                timeout=10.0,
                check=False,
            )
            return {
                "status": "verified stop requested"
                if stopped.returncode == 0
                else "unresolved",
                "exit": stopped.returncode,
                "stdout": stopped.stdout[-4096:],
                "stderr": stopped.stderr[-4096:],
            }
        except (OSError, subprocess.TimeoutExpired) as error:
            return {"status": "unresolved", "reason": type(error).__name__}

    with run_canonical_gate.exclusive_gate_lock(
        run_canonical_gate.gate_lock_path()
    ) as held:
        if not held:
            (output / "outcome.json").write_text(
                json.dumps({"status": "blocked", "reason": "canonical gate lock held"})
                + "\n"
            )
            return 2
        with (
            (output / "preflight.log").open("w") as stream,
            redirect_stdout(stream),
            redirect_stderr(stream),
        ):
            launch_exit = launch_context.main()
            print(f"LAUNCH_CONTEXT_EXIT={launch_exit}", flush=True)
            preflight_exit = (
                run_canonical_gate.preflight.main() if launch_exit == 0 else None
            )
            print(f"PREFLIGHT_EXIT={preflight_exit}", flush=True)
        if launch_exit != 0:
            (output / "outcome.json").write_text(
                json.dumps({"status": "blocked", "launch_exit": launch_exit}) + "\n"
            )
            return launch_exit
        if preflight_exit != 0:
            (output / "outcome.json").write_text(
                json.dumps({"status": "blocked", "preflight_exit": preflight_exit})
                + "\n"
            )
            return preflight_exit if preflight_exit is not None else 2
        command = [
            "docker",
            "compose",
            "exec",
            "-T",
            "therapy",
            "uv",
            "run",
            "--locked",
            "python",
            _SCRIPT,
            "--execute",
            "--guest",
            "--identity",
            identity,
        ]
        if pytest_context:
            command.append("--pytest-context")
        result = capture_transport(
            command,
            output,
            timeout_s=timeout_s,
            identity=identity,
            stop_owned=stop_owned,
            phases=_PYTEST_PHASES if pytest_context else _PHASES,
        )
        (output / "outcome.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "artifact_directory": str(output.resolve()),
                "exit": result.get("exit"),
                "transport_error": result["error"],
            }
        )
    )
    return int(result.get("exit", 2)) if result["error"] is None else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="explicitly permit one actual diagnostic, including preflight and model loads",
    )
    parser.add_argument(
        "--plan", action="store_true", help="print the non-executing plan, the default"
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path(".e2e-tmp/voice-binding-observations")
    )
    parser.add_argument("--timeout-s", type=float, default=None)
    parser.add_argument(
        "--pytest-context",
        action="store_true",
        help="observe the unchanged two exclusive tests and preserve their pytest exit",
    )
    parser.add_argument("--guest", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--identity", default="")
    parser.add_argument(
        "--stop-owned-guest", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)
    if not args.execute or args.plan:
        print(
            json.dumps(
                {
                    "executes": False,
                    "mode": "pytest-context" if args.pytest_context else "standalone",
                    "binding_count": 20,
                    "phases": _PYTEST_PHASES if args.pytest_context else _PHASES,
                    "prewarm": "normal original test prewarm, no extra binding/style warmup",
                    "controls": "fixed250000 iterations, deliberate50ms sleep, GCpositive after both tests and fixture teardown"
                    if args.pytest_context
                    else "fixed250000 iterations, deliberate50ms sleep, GCpositive AFTERbindings",
                    "timeout_s": args.timeout_s
                    if args.timeout_s is not None
                    else (600.0 if args.pytest_context else 300.0),
                    "execution": "--execute takes canonical lock/preflight then one Docker guest; unique private artifacts",
                    "limits": "no certification; current instrumented pytest context and observer overhead; host times bound transport windows only"
                    if args.pytest_context
                    else "no certification; standalone heap and wrapper overhead; host times bound transport windows only",
                }
            )
        )
        return 0
    if args.stop_owned_guest:
        record = json.load(sys.stdin)
        try:
            pid = stop_verified_guest(record)
        except (OSError, ValueError, RuntimeError) as error:
            print(
                json.dumps({"status": "unresolved", "error": type(error).__name__}),
                flush=True,
            )
            return 2
        print(
            json.dumps(
                {
                    "verified_owned_pid": pid,
                    "identity": record["identity"],
                    "signal": "pidfd SIGTERM",
                }
            ),
            flush=True,
        )
        return 0
    if args.guest:
        if not args.identity:
            parser.error("guest requires an identity")
        if args.pytest_context:
            # The original pytest command does not set a service role flag.
            return execute_guest(args.identity, pytest_context=True)
        role = "THERAPY_INFERENCE_PROCESS"
        previous = os.environ.get(role)
        os.environ[role] = "1"
        try:
            return execute_guest(args.identity)
        finally:
            if previous is None:
                os.environ.pop(role, None)
            else:
                os.environ[role] = previous
    timeout_s = (
        args.timeout_s
        if args.timeout_s is not None
        else (600.0 if args.pytest_context else 300.0)
    )
    if not 0 < timeout_s <= 600:
        parser.error("timeout must be positive and at most600s")
    return execute_host(args.output_root, timeout_s, pytest_context=args.pytest_context)


if __name__ == "__main__":
    raise SystemExit(main())
