"""The server owns one socket, one warm SER process and its lifetime pipe."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import signal
import site
import stat
import sys
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from typing import Final

from therapy.observability import telemetry
from therapy.observability.health import ComponentState, registry
from therapy.observability.logging import emit_event
from therapy.observability.model import Component
from therapy.owned_sockets import OwnedSocket, OwnedSocketPath
from therapy.perception.ser_adapter import AnalyserSettings, analyser_settings
from therapy.perception.ser_switch import stream_limit
from therapy.supervision import (
    LivenessOutcome,
    LivenessProbe,
    LivenessSettings,
    WarmProcessSupervisor,
)

SOCKET_ENV: Final = "THERAPY_SER_SOCKET"


def report_state(state: ComponentState) -> None:
    registry().set_state(Component.SER, state)
    telemetry.record_metric("therapy_ser_sidecar_ready", int(state == ComponentState.READY))
    emit_event(
        "ser.sidecar_state",
        component="ser",
        severity=logging.WARNING if state is ComponentState.DEGRADED else logging.INFO,
        operation="supervision",
        outcome=state.value,
        rate_limited=True,
    )


class _Probe:
    def __init__(self, path: Path) -> None:
        self.path = path

    async def hello(self, *, deadline_s: float = 2) -> dict[str, object]:
        from therapy.perception.ser_wire import SerClient

        async with asyncio.timeout(deadline_s):
            return await SerClient(self.path).hello()

    async def close(self) -> None:
        pass


class SerSupervisor(WarmProcessSupervisor[_Probe]):
    @classmethod
    def from_environment(cls, env: Mapping[str, str]) -> SerSupervisor:
        settings = analyser_settings(env)
        if settings is None:
            raise ValueError("invalid SER interpreter or model settings")
        slots = stream_limit(env)
        raw_deadline = env.get("THERAPY_SER_NATIVE_DEADLINE_S")
        native_deadline = float(raw_deadline) if raw_deadline is not None else None
        if native_deadline is not None and not (math.isfinite(native_deadline) and native_deadline > 0):
            raise ValueError("invalid SER native deadline")
        liveness = LivenessSettings.from_env(env, prefix="THERAPY_SER")
        if not all(map(math.isfinite, (liveness.interval_s, liveness.deadline_s))):
            raise ValueError("invalid SER hello deadline or interval")
        return cls(settings, slots, liveness, env, native_deadline)

    def __init__(
        self, settings: AnalyserSettings, slots: int, liveness: LivenessSettings,
        env: Mapping[str, str], native_deadline: float | None,
    ) -> None:
        self._settings = settings
        self._slots = slots
        self._native_deadline = native_deadline
        self._env = dict(env)
        tmp = tempfile.gettempdir()
        if len(os.fsencode(tmp)) > 65:
            tmp = "/tmp"
        directory = Path(tempfile.mkdtemp(prefix="therapy-ser-", dir=tmp))
        self.socket_path = OwnedSocketPath(
            directory / "ser.sock",
            binding=OwnedSocket(os.open(directory, os.O_DIRECTORY | os.O_RDONLY), "ser.sock"),
        )
        self._published: ComponentState | None = None
        self._owner_pipe: int | None = None
        self._runner: asyncio.Task[None] | None = None
        super().__init__(
            state_changed=self._state, liveness=liveness,
            warm_deadline_s=settings.start_timeout_s + 2,
        )

    def _state(self, warm: bool) -> None:
        if not self.replacing:
            state = ComponentState.STOPPED
        elif warm:
            state = ComponentState.READY
        elif self.ever_warm or self.failed_to_warm:
            state = ComponentState.DEGRADED
        else:
            state = ComponentState.STARTING
        if state != self._published:
            self._published = state
            report_state(state)

    def _clear_child(self) -> None:
        if self._owner_pipe is not None:
            os.close(self._owner_pipe)
            self._owner_pipe = None
        binding = self.socket_path.owned_binding
        # The child may die between bind and its first warm hello. Only this
        # process and its child have access to this per-boot directory.
        if binding.identity is None:
            try:
                entry = os.stat(binding.name, dir_fd=binding.descriptor, follow_symlinks=False)
            except FileNotFoundError:
                return
            if not stat.S_ISSOCK(entry.st_mode):
                raise OSError("unexpected SER socket entry")
            binding.capture()
        binding.cleanup()
        binding.identity = None

    async def _spawn(self) -> asyncio.subprocess.Process:
        self._clear_child()
        owned = self.socket_path.owned_binding
        owned.require_absent()
        path = owned.bind_path if sys.platform.startswith("linux") else self.socket_path
        options = {
            **asdict(self._settings),
            "owner_pid": os.getpid(),
            "profile_configured": bool(self._env.get("THERAPY_SER_PROFILE")),
            "socket_path": str(path),
            "socket_directory": str(self.socket_path.parent),
            "directory_fd": owned.descriptor,
            "host_python_version": list(sys.version_info[:2]),
            "host_site_packages": site.getsitepackages(),
            "max_concurrent_streams": self._slots,
            "timeout_floor_s": 10.0,
            "timeout_per_audio_second": 2.0,
        }
        if self._native_deadline is not None:
            options["native_deadline_s"] = self._native_deadline
        env = self._env.copy()
        for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            env[variable] = str(self._settings.max_threads)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["ORT_DISABLE_TELEMETRY"] = "1"
        entrypoint = str(Path(__file__).with_name("ser_sidecar_entry.py"))
        from therapy.extensions import get_extensions

        for extension in get_extensions():
            if extension.ser_sidecar_entrypoint is not None:
                entrypoint = extension.ser_sidecar_entrypoint()
                break
        read_fd, write_fd = os.pipe()
        try:
            process = await asyncio.create_subprocess_exec(
                self._settings.python,
                entrypoint,
                json.dumps(options),
                stdin=read_fd, pass_fds=(owned.descriptor,), start_new_session=True,
                env=env,
            )
        except BaseException:
            os.close(write_fd)
            raise
        finally:
            os.close(read_fd)
        self._owner_pipe = write_fd
        return process

    async def _start_once(self) -> bool:
        try:
            return await super()._start_once()
        except OSError:
            await self._terminate()
            return False
        finally:
            process = self._process
            if process is not None and process.returncode is not None:
                # Native code can exit the group leader before its descendants.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)

    def _client(self) -> _Probe:
        return _Probe(self.socket_path)

    def _hello_is_warm(self, hello: dict[str, object]) -> bool:
        return hello.get("warm") is True and hello.get("native_healthy") is True

    def _accept_ready_hello(self, hello: dict[str, object]) -> None:
        self.socket_path.owned_binding.capture()

    def _liveness_hello_is_healthy(self, hello: dict[str, object]) -> bool:
        return self._hello_is_warm(hello)

    def _warmup_failed(self, hello: dict[str, object]) -> bool:
        return hello.get("native_healthy") is False

    def _unavailable_kind(self, exc: Exception) -> str | None:
        return "deadline" if isinstance(exc, TimeoutError) else "socket"

    def _report(
        self, misses: int, since_reply_s: float, outcome: LivenessOutcome, probe: LivenessProbe,
    ) -> None:
        pass  # _state publishes the first loss and recovery.

    def _report_hello(self, round_trip_s: float) -> None:
        pass

    async def run(self) -> None:
        self._runner = asyncio.current_task()
        await super().run()

    def draining(self) -> None:
        self.begin_stopping()
        self._state(False)

    async def stop(self) -> None:
        self.draining()
        await super().stop()
        if self._runner is not None:
            await asyncio.shield(self._runner)
        else:
            await self._cleanup()

    async def _cleanup(self) -> None:
        binding = self.socket_path.owned_binding
        if binding.descriptor < 0:
            return
        self._clear_child()
        directory = self.socket_path.parent
        try:
            if os.path.samestat(directory.lstat(), os.fstat(binding.descriptor)):
                directory.rmdir()
        finally:
            binding.close()
