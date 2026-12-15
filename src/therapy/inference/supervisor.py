"""Lifecycle supervision for the local inference child process."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final, TypedDict, cast

from therapy.inference.client import InferenceClient, InferenceUnavailable
from therapy.inference.protocol import PROTOCOL_VERSION, WEDGED_EXIT_STATUS
from therapy.observability import clock
from therapy.observability.logging import emit_event
from therapy.owned_sockets import OwnedSocketPath
from therapy.supervision import (
    ChildHealth,
    LivenessOutcome,
    LivenessProbe,
    LivenessSettings,
    WarmProcessSupervisor,
)

#: The server's pid, handed to the child so it can tell whether it outlived it.
PARENT_PID_ENV: Final = "THERAPY_INFERENCE_PARENT_PID"
UNRESPONSIVE_EVENT: Final = "inference.unresponsive"
#: One answered liveness `hello` and its round trip (C2 H3).
HELLO_EVENT: Final = "inference.hello"
REPLACED_EVENT: Final = "inference.replaced"

class _SpawnDescriptors(TypedDict, total=False):
    pass_fds: tuple[int, ...]


type InferenceHealth = ChildHealth


def _alias_root() -> Path:
    return Path(tempfile.gettempdir()) / "therapy-inference-sockets"


def remove_socket(socket_path: Path) -> None:
    """Remove the socket, and the short alias only if this module made one.

    The parent of a direct socket path is the data directory itself, which may
    well be a symbolic link; only an alias under `_alias_root()` is ours to drop.
    """
    owned = getattr(socket_path, "owned_binding", None)
    if owned is not None:
        owned.cleanup()
        return
    socket_path.unlink(missing_ok=True)
    parent = socket_path.parent
    if parent.parent == _alias_root() and parent.is_symlink():
        parent.unlink(missing_ok=True)


def socket_path_for(data_dir: Path) -> Path:
    """Return a bindable path whose socket entry lives in the data directory."""
    desired = data_dir / "inference.sock"
    if len(os.fsencode(desired)) <= 96:
        return desired
    data_dir.mkdir(parents=True, exist_ok=True)
    alias_root = _alias_root()
    alias_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = hashlib.sha256(os.fsencode(data_dir.resolve())).hexdigest()[:20]
    alias = alias_root / digest
    if alias.is_symlink():
        if alias.resolve() != data_dir.resolve():
            alias.unlink()
    elif alias.exists():
        raise RuntimeError("inference socket alias is not a symbolic link")
    if not alias.exists():
        alias.symlink_to(data_dir.resolve(), target_is_directory=True)
    return alias / desired.name


class InferenceSupervisor(WarmProcessSupervisor[InferenceClient]):
    """Start, monitor, restart, and stop one inference child process.

    The cadence, replacement and backoff are `WarmProcessSupervisor`'s. From a
    warm child's first unanswered `hello` readiness says the speech models are
    unavailable; a child that answers again before it is replaced is ready
    again. A child that ends itself as wedged (a native call outlived its hang
    bound) is replaced the same way, and the replacement says why.
    """

    def __init__(
        self,
        socket_path: Path,
        *,
        state_changed: Callable[[bool], None],
        liveness: LivenessSettings | None = None,
    ) -> None:
        self.socket_path = socket_path
        self._full_models_loaded = False
        self._owned_spawned = False
        super().__init__(
            state_changed=state_changed,
            liveness=liveness or LivenessSettings.from_env(),
        )

    async def _spawn(self) -> asyncio.subprocess.Process:
        socket_path = self.socket_path
        owned = socket_path.binding if isinstance(socket_path, OwnedSocketPath) else None
        arguments: list[str] = []
        descriptors: _SpawnDescriptors = {}
        if owned is not None:
            assert isinstance(socket_path, OwnedSocketPath)
            if self._owned_spawned:
                owned.cleanup()
                self.socket_path = socket_path.fresh()
                owned = self.socket_path.owned_binding
            owned.require_absent()
            arguments = ["--owned-socket-fd", str(owned.descriptor), "--owned-socket-name", owned.name]
            descriptors = {"pass_fds": (owned.descriptor,)}
            self._owned_spawned = True
        else:
            self.socket_path.parent.mkdir(parents=True, exist_ok=True)
            self.socket_path.unlink(missing_ok=True)
        environment = os.environ.copy()
        environment["THERAPY_INFERENCE_SOCKET"] = str(self.socket_path)
        environment[PARENT_PID_ENV] = str(os.getpid())
        # Its own group, so a replacement kills everything the child started.
        return await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "therapy.inference",
            "--socket",
            str(self.socket_path),
            *arguments,
            env=environment,
            **descriptors,
            start_new_session=True,
        )

    def _client(self) -> InferenceClient:
        owned = getattr(self.socket_path, "owned_binding", None)
        return InferenceClient(self.socket_path if owned is None else owned.bind_path, deadline_s=1.0)

    def _hello_is_warm(self, hello: dict[str, object]) -> bool:
        return hello.get("warm") is True

    @property
    def models_ready(self) -> bool:
        """Full readiness of this child, separate from speech availability."""
        return self.warm and self._full_models_loaded

    def _accept_ready_hello(self, hello: dict[str, object]) -> None:
        owned = getattr(self.socket_path, "owned_binding", None)
        if owned is not None:
            owned.capture()
        models = hello.get("models")
        if not isinstance(models, dict):
            self._full_models_loaded = False
            return
        states = cast(dict[object, object], models)
        self._full_models_loaded = all(
            states.get(name) == "ready" for name in ("stt", "tts", "recall")
        )

    def _warmup_failed(self, hello: dict[str, object]) -> bool:
        models = hello.get("models")
        if not isinstance(models, dict):
            return False
        model_states = cast(dict[object, object], models)
        return any(model_states.get(model) == "failed" for model in ("stt", "tts"))

    def _unavailable_kind(self, exc: Exception) -> str | None:
        return exc.kind if isinstance(exc, InferenceUnavailable) else None

    def _report(
        self,
        misses: int,
        since_reply_s: float,
        outcome: LivenessOutcome,
        probe: LivenessProbe,
    ) -> None:
        probe_s = clock.measure_between(0.0, probe.elapsed_s)
        since_s = clock.measure_between(0.0, since_reply_s)
        for measured in (probe_s, since_s):
            if measured is None:
                clock.record_clock_refusal()
        emit_event(
            UNRESPONSIVE_EVENT,
            severity=(
                logging.ERROR
                if outcome == "killed"
                else logging.INFO
                if outcome == "recovered"
                else logging.WARNING
            ),
            component="inference",
            operation="liveness",
            outcome=outcome,
            count=misses,
            # Since the last answered `hello` (or the child's warm-up).
            duration_ms=None if since_s is None else round(since_s * 1000, 3),
            # The question that decided this: whose child, how long, how it failed.
            pid=probe.pid,
            probe_ms=None if probe_s is None else probe_s * 1000,
            probe_end_ns=probe.ended_ns,
            error_type=probe.failure,
            monotonic_ns=time.monotonic_ns(),
        )

    def _report_hello(self, round_trip_s: float) -> None:
        emit_event(
            HELLO_EVENT,
            severity=logging.INFO,
            component="inference",
            operation="liveness",
            outcome="answered",
            duration_ms=round(round_trip_s * 1000, 3),
            # A success every interval would bury the misses: one line a window,
            # its tally of the rest, and any answer twice as slow as the last kept.
            rate_limited=True,
            rate_limit_escalation=True,
        )

    def _child_exited(self, returncode: int) -> None:
        if returncode != WEDGED_EXIT_STATUS:
            return
        emit_event(
            REPLACED_EVENT,
            severity=logging.WARNING,
            component="inference",
            operation="supervision",
            outcome="replacing",
            reason="wedged",
        )

    async def _cleanup(self) -> None:
        remove_socket(self.socket_path)


class ExternalInferenceObserver:
    """Read-only observer for an externally supervised inference socket.

    Exposes the same readiness properties as `InferenceSupervisor` without ever
    spawning, signalling, or unlinking the shared socket.
    """

    def __init__(
        self,
        socket_path: Path,
        *,
        state_changed: Callable[[bool], None],
        poll_interval_s: float = 1.0,
        expected_protocol_version: int = PROTOCOL_VERSION,
    ) -> None:
        self.socket_path = socket_path
        self._state_changed = state_changed
        self._poll_interval_s = max(0.05, poll_interval_s)
        self._expected_protocol_version = expected_protocol_version
        self._warm = False
        self._ever_warm = False
        self._full_models_loaded = False
        self._protocol_version: int | None = None
        self._protocol_compatible = True
        self._pid: int | None = None
        self._health: InferenceHealth = "starting"
        self._stop = asyncio.Event()
        self._warm_event = asyncio.Event()
        self._client = InferenceClient(socket_path, deadline_s=1.0)

    @property
    def warm(self) -> bool:
        return self._warm

    @property
    def pid(self) -> int | None:
        return self._pid

    @property
    def health(self) -> InferenceHealth:
        return self._health

    @property
    def unresponsive(self) -> bool:
        return self._health == "unresponsive"

    def begin_stopping(self) -> None:
        self._stop.set()

    @property
    def models_ready(self) -> bool:
        return self._warm and self._full_models_loaded

    @property
    def protocol_version(self) -> int | None:
        return self._protocol_version

    @property
    def protocol_compatible(self) -> bool:
        return self._protocol_compatible

    async def probe_once(self, *, deadline_s: float = 1.0) -> bool:
        """Query `hello` once and update readiness & protocol compatibility."""
        try:
            hello = await self._client.hello(deadline_s=deadline_s)
        except Exception:
            self._set_state(
                warm=False,
                full_models=False,
                health="unresponsive" if self._ever_warm else "starting",
            )
            return False
        raw_pid = hello.get("pid")
        self._pid = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
        raw_version = hello.get("protocol_version")
        if raw_version is None:
            self._protocol_version = None
            self._protocol_compatible = True
        elif isinstance(raw_version, int) and not isinstance(raw_version, bool):
            self._protocol_version = raw_version
            self._protocol_compatible = raw_version == self._expected_protocol_version
        else:
            self._protocol_version = None
            self._protocol_compatible = False
        warm = hello.get("warm") is True and self._protocol_compatible
        models = hello.get("models")
        full = False
        failed = False
        if isinstance(models, dict):
            states = cast(dict[object, object], models)
            full = all(states.get(name) == "ready" for name in ("stt", "tts", "recall"))
            failed = any(states.get(name) == "failed" for name in ("stt", "tts"))
        if warm:
            self._ever_warm = True
            health: InferenceHealth = "ready"
        elif failed or not self._protocol_compatible:
            health = "unresponsive"
        else:
            health = "restarting" if self._ever_warm else "starting"
        self._set_state(warm=warm, full_models=full, health=health)
        return warm

    def _set_state(
        self,
        *,
        warm: bool,
        full_models: bool,
        health: InferenceHealth,
    ) -> None:
        prev = self._warm
        self._warm = warm
        self._full_models_loaded = full_models
        self._health = health
        if warm:
            self._warm_event.set()
        else:
            self._warm_event.clear()
        if warm != prev:
            self._state_changed(warm)

    async def wait_warm(self) -> None:
        while not self._warm and not self._stop.is_set():
            if await self.probe_once():
                return
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=min(0.25, self._poll_interval_s))
            except TimeoutError:
                pass

    async def run(self) -> None:
        try:
            while not self._stop.is_set():
                await self.probe_once()
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self._poll_interval_s)
                except TimeoutError:
                    pass
        finally:
            await self._client.close()

    async def stop(self) -> None:
        self._stop.set()
        self._warm_event.set()
        await self._client.close()
