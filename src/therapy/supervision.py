"""Lifecycle mechanics shared by the server's warm child processes.

The inference service and every conversation worker are started, watched and
replaced the same way: a fresh interpreter in a process group of its own, a
`hello` handshake that says when it is warm, `hello` on a cadence afterwards to
tell a live loop from a frozen one, and bounded backoff between replacements.
What a `hello` must say to count as warm is each child's own business.
"""

from __future__ import annotations

import asyncio
import ctypes
import math
import os
import signal
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from therapy.observability import clock

#: How long a `hello` lost with its connection waits for the child's exit to
#: show, before it counts as a miss: a crash is not unresponsiveness.
_EXIT_GRACE_S: Final = 1.0
#: `prctl` option: the signal this process gets when its parent thread exits.
_PR_SET_PDEATHSIG: Final = 1

type ChildHealth = Literal["starting", "ready", "unresponsive", "restarting"]
type LivenessOutcome = Literal["missed", "recovered", "killed"]


@dataclass(frozen=True, slots=True)
class LivenessProbe:
    """The one `hello` behind a liveness report: whose child, how long, how it ended."""

    pid: int
    elapsed_s: float
    ended_ns: int
    #: The client's failure kind, `exited` or `unhealthy`; `None` when answered well.
    failure: str | None


def _env_number[T: (int, float)](
    environ: Mapping[str, str], name: str, default: T, parse: Callable[[str], T]
) -> T:
    raw = environ.get(name)
    if raw is None:
        return default
    try:
        return parse(raw)
    except ValueError as exc:
        kind = "an integer" if parse is int else "a float"
        raise ValueError(f"{name} must be {kind}") from exc


@dataclass(frozen=True, slots=True)
class LivenessSettings:
    """How a warm child is asked whether its loop still runs.

    One `hello` at a time, every `interval_s`, each with `deadline_s` to be
    answered; `misses` unanswered in a row and the child is replaced. With the
    defaults a frozen loop is replaced within 3 x 5 s of the first question it
    fails, plus up to one interval for that question to be asked.
    """

    interval_s: float = 2.0
    deadline_s: float = 5.0
    misses: int = 3

    def __post_init__(self) -> None:
        if self.interval_s <= 0 or self.deadline_s <= 0:
            raise ValueError("liveness intervals must be greater than 0")
        if self.misses < 1:
            raise ValueError("liveness needs at least one miss to act on")

    @property
    def killed_within_s(self) -> float:
        """The longest a warm child nobody can reach is watched before it is killed.

        From any moment (`WarmProcessSupervisor._watch`): the next `hello` is due within
        one interval; each fails within `deadline_s`, plus `_EXIT_GRACE_S` when its
        connection was lost rather than timed out (`_watch`); the next goes one interval
        after the last was asked, or at once; the `misses`-th failure kills it.
        """
        asked_s = self.deadline_s + _EXIT_GRACE_S
        return (
            self.interval_s
            + (self.misses - 1) * max(self.interval_s, asked_s)
            + asked_s
        )

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        prefix: str = "THERAPY_INFERENCE",
    ) -> LivenessSettings:
        """Settings from `{prefix}_HELLO_*`, defaulted where unset."""
        source = os.environ if environ is None else environ
        defaults = cls()
        return cls(
            interval_s=_env_number(
                source, f"{prefix}_HELLO_INTERVAL_S", defaults.interval_s, float
            ),
            deadline_s=_env_number(
                source, f"{prefix}_HELLO_DEADLINE_S", defaults.deadline_s, float
            ),
            misses=_env_number(source, f"{prefix}_HELLO_MISSES", defaults.misses, int),
        )


class HelloClient(Protocol):
    """The control connection a supervisor asks its child `hello` over."""

    async def hello(self, *, deadline_s: float = 2.0) -> dict[str, object]: ...

    async def close(self) -> None: ...


def signal_process_group(process: asyncio.subprocess.Process, signum: int) -> None:
    """Signal the child's whole group; it leads one, so its pid names it."""
    if process.returncode is not None:
        return
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signum)


def die_with_parent(parent_pid_env: str) -> None:
    """Have the kernel kill this process when the server that started it dies.

    A child leads a process group of its own, so the server can kill it and
    everything it started at once; that also puts it out of reach of the
    supervisor's kill of the server's group. A server killed outright must not
    leave a warm child resident as an orphan. The parent named in
    `parent_pid_env` is checked after the request, in case it was gone before
    this process asked.
    """
    expected = os.environ.get(parent_pid_env)
    if not expected or not sys.platform.startswith("linux"):
        return
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(
        ctypes.c_int(_PR_SET_PDEATHSIG),
        ctypes.c_ulong(signal.SIGKILL),
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
    )
    if os.getppid() != int(expected):
        raise SystemExit(1)


async def _end(process: asyncio.subprocess.Process) -> None:
    """TERM the child's group, then KILL it if it has not exited within 5 s."""
    signal_process_group(process, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), 5.0)
    except TimeoutError:
        signal_process_group(process, signal.SIGKILL)
        await process.wait()


class WarmProcessSupervisor[ClientT: HelloClient](ABC):
    """Start, monitor, restart, and stop one warm child process.

    A warm child is asked `hello` on a cadence (`LivenessSettings`). From the
    first unanswered one it is `unresponsive`; after `misses` in a row its
    process group is killed — failing every request in flight on its socket —
    and a replacement is started with the usual backoff. A child that answers
    again before then is ready again. Every answered `hello` is reported with its
    own round trip, so hello latency is recorded per role, not only its misses.

    `begin_stopping` only forbids replacements: the current child keeps
    running, and is watched, until `stop` terminates it. With a
    `warm_deadline_s`, a child that is not warm that long after it was started
    has failed its warm-up and is replaced like one that said so.
    """

    def __init__(
        self,
        *,
        state_changed: Callable[[bool], None],
        liveness: LivenessSettings,
        warm_deadline_s: float | None = None,
    ) -> None:
        self._state_changed = state_changed
        self._liveness = liveness
        self._warm_deadline_s = warm_deadline_s
        self._warm = asyncio.Event()
        self._stopping = False
        self._no_respawn = False
        self._process: asyncio.subprocess.Process | None = None
        self._health: ChildHealth = "starting"
        self._ever_warm = False
        self._unresponsive = False
        self._failed_to_warm = False
        self._ending: asyncio.Future[None] | None = None

    @property
    def health(self) -> ChildHealth:
        """The child's state as readiness reports it."""
        return self._health

    @property
    def unresponsive(self) -> bool:
        """From a warm child's first missed `hello` until a child is warm again."""
        return self._unresponsive

    @property
    def warm(self) -> bool:
        """Whether the current child has reported warm and still answers."""
        return self._warm.is_set()

    @property
    def ever_warm(self) -> bool:
        """Whether any child of this supervisor has been warm."""
        return self._ever_warm

    @property
    def failed_to_warm(self) -> bool:
        """The last child exited or failed its warm-up before it was ever warm.

        Cleared when a later child is warm. A child that is merely still
        warming has not failed.
        """
        return self._failed_to_warm

    @property
    def replacing(self) -> bool:
        """Whether a child that ends is still replaced."""
        return not (self._stopping or self._no_respawn)

    @property
    def pid(self) -> int | None:
        """The current child's pid, while it runs."""
        process = self._process
        return (
            None if process is None or process.returncode is not None else process.pid
        )

    async def wait_warm(self) -> None:
        """Wait until the current child reports warm."""
        await self._warm.wait()

    def _set_warm(self, warm: bool) -> None:
        if warm:
            self._warm.set()
        else:
            self._warm.clear()
        self._state_changed(warm)

    def _became_ready(self, hello: dict[str, object]) -> None:
        self._accept_ready_hello(hello)
        self._ever_warm = True
        self._failed_to_warm = False
        self._health = "ready"
        self._unresponsive = False
        self._set_warm(True)

    async def _terminate(self) -> None:
        """End the current child: TERM, and KILL if it is still there 5 s on.

        One ending at a time, which every caller waits out, and which no caller
        cancels by being cancelled itself: the handle is let go of as the ending
        begins, so one cut short would leave a child that ignored its TERM.
        """
        ending = self._ending
        if ending is None or ending.done():
            process, self._process = self._process, None
            if process is None or process.returncode is not None:
                return
            ending = self._ending = asyncio.ensure_future(_end(process))
        await asyncio.shield(ending)

    async def _start_process(self) -> asyncio.subprocess.Process | None:
        """Launch and publish the process before its watcher starts."""
        process = self._process = await self._spawn()
        return process

    async def _start_once(self) -> bool:
        process = await self._start_process()
        if process is None or self._stopping:
            return False
        client = self._client()
        deadline = (
            None
            if self._warm_deadline_s is None
            else time.monotonic() + self._warm_deadline_s
        )
        exited = asyncio.ensure_future(process.wait())
        try:
            while not self._stopping:
                if process.returncode is not None:
                    return False
                if deadline is not None and time.monotonic() >= deadline:
                    self._warm_deadline_passed(self._warm_deadline_s or 0.0)
                    await self._terminate()
                    return False
                # A start-up question is kept until the warm-up's own bound, or the
                # child's exit: its answer is nobody else's, so one given up on
                # sooner would leave a child slow to answer starting for ever.
                asking = asyncio.ensure_future(
                    client.hello(
                        deadline_s=math.inf
                        if deadline is None
                        else max(deadline - time.monotonic(), 0.001)
                    )
                )
                try:
                    await asyncio.wait(
                        {asking, exited}, return_when=asyncio.FIRST_COMPLETED
                    )
                finally:
                    if not asking.done():
                        asking.cancel()
                try:
                    hello = await asking
                except asyncio.CancelledError:
                    current = asyncio.current_task()
                    if current is not None and current.cancelling():
                        raise
                    if asking.cancelled() and exited.done():
                        continue  # the exit is the answer: the loop reads it
                    raise
                except Exception as exc:
                    kind = self._unavailable_kind(exc)
                    if kind is None:
                        raise
                    if kind == "version":
                        await self._terminate()
                        return False
                    await asyncio.sleep(0.05)
                    continue
                if self._hello_is_warm(hello):
                    self._became_ready(hello)
                    await self._watch(process, client)
                    if process.returncode is not None and self.replacing:
                        self._child_exited(process.returncode)
                    return True
                if self._warmup_failed(hello):
                    await self._terminate()
                    return False
                await asyncio.sleep(0.05)
            return False
        finally:
            exited.cancel()
            await client.close()

    async def _watch(
        self, process: asyncio.subprocess.Process, client: ClientT
    ) -> None:
        """Ask the warm child `hello` on its cadence until it exits or is killed.

        The next question goes one interval after the last was asked, or at
        once when its answer took longer than that.
        """
        liveness = self._liveness
        exited = asyncio.ensure_future(process.wait())
        misses = 0
        last_reply = time.monotonic()
        try:
            while not self._stopping:
                asked_ns = time.monotonic_ns()
                failure = await self._ask(client, exited)
                ended_ns = time.monotonic_ns()
                asked, answered = asked_ns / 1e9, ended_ns / 1e9
                probe = LivenessProbe(process.pid, (ended_ns - asked_ns) / 1e9, ended_ns, failure)
                if failure not in (None, "deadline", "exited", "unhealthy"):
                    await asyncio.wait({exited}, timeout=_EXIT_GRACE_S)
                # A stop lets go of the child before it exits; an answer landing
                # in between says nothing about whether the child was alive.
                if exited.done() or self._stopping:
                    return
                # Nor does a child being ended, which stops answering on the way.
                if self._ending is not None and not self._ending.done():
                    await exited
                    return
                now = time.monotonic()
                if failure is None:
                    if misses:
                        self._report(misses, now - last_reply, "recovered", probe)
                        self._health = "ready"
                        self._unresponsive = False
                        self._set_warm(True)
                    misses, last_reply = 0, now
                    self._hello_answered(asked, answered)
                else:
                    misses += 1
                    if misses >= liveness.misses:
                        self._health = "restarting"
                        self._unresponsive = True
                        self._report(misses, now - last_reply, "killed", probe)
                        signal_process_group(process, signal.SIGKILL)
                        await exited
                        return
                    self._report(misses, now - last_reply, "missed", probe)
                    if self._health != "unresponsive":
                        self._health = "unresponsive"
                        self._unresponsive = True
                        self._set_warm(False)
                remaining = asked + liveness.interval_s - time.monotonic()
                if remaining > 0:
                    await asyncio.wait({exited}, timeout=remaining)
                if exited.done():
                    return
        finally:
            exited.cancel()

    async def _ask(self, client: ClientT, exited: asyncio.Future[int]) -> str | None:
        """One `hello` within the deadline; how it failed, `None` if answered well."""
        hello = asyncio.ensure_future(
            client.hello(deadline_s=self._liveness.deadline_s)
        )
        try:
            await asyncio.wait({hello, exited}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not hello.done():
                hello.cancel()
                try:
                    await hello
                except asyncio.CancelledError:
                    current = asyncio.current_task()
                    if current is not None and current.cancelling():
                        raise
                except Exception as exc:
                    if self._unavailable_kind(exc) is None:
                        raise
        if exited.done():
            # The exit is the answer; a `hello` its socket's loss ended with it
            # is read here, not left for the loop to report as never retrieved.
            if hello.done() and not hello.cancelled():
                hello.exception()
            return "exited"
        try:
            response = hello.result()
        except Exception as exc:
            kind = self._unavailable_kind(exc)
            if kind is None:
                raise
            return kind
        return None if self._liveness_hello_is_healthy(response) else "unhealthy"

    def _hello_answered(self, asked: float, answered: float) -> None:
        """Report an answered `hello`'s own round trip; an unmeasurable one is counted."""
        round_trip_s = clock.measure_between(asked, answered)
        if round_trip_s is None:
            clock.record_clock_refusal()
            return
        self._report_hello(round_trip_s)

    async def run(self) -> None:
        """Restart failed children with bounded exponential backoff."""
        backoff = 0.1
        failure: BaseException | None = None
        try:
            while self.replacing:
                self._health = "restarting" if self._ever_warm else "starting"
                self._set_warm(False)
                was_warm = await self._start_once()
                if not self.replacing:
                    break
                self._failed_to_warm = not was_warm
                # From the child's end, not from its replacement's start: readiness
                # must not call a dead child ready through the backoff.
                self._health = "restarting" if self._ever_warm else "starting"
                self._set_warm(False)
                await asyncio.sleep(backoff)
                backoff = 0.1 if was_warm else min(backoff * 2.0, 5.0)
        except asyncio.CancelledError:
            pass
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                self._set_warm(False)
                await self._terminate()
                await self._cleanup()
            except Exception as cleanup:
                if failure is None:
                    raise
                if cleanup is not failure:
                    failure.add_note(f"supervisor final cleanup failed: {cleanup!r}")

    def begin_stopping(self) -> None:
        """Replace no child from now on; safe from a signal handler.

        Only that: the current child runs on, watched, until `stop`. Whatever
        ends it in the meantime — a signal that reached it first, or its
        liveness — is not answered with a replacement.
        """
        self._no_respawn = True

    async def stop(self) -> None:
        """Stop restart attempts and terminate the current child."""
        self._no_respawn = True
        self._stopping = True
        await self._terminate()

    def _accept_ready_hello(self, hello: dict[str, object]) -> None:
        """Record what the child's first warm `hello` said about itself."""
        del hello

    def _child_exited(self, returncode: int) -> None:
        """A warm child's process ended with `returncode`; it is replaced next."""
        del returncode

    def _liveness_hello_is_healthy(self, hello: dict[str, object]) -> bool:
        """Whether an answered liveness `hello` still counts as warm."""
        del hello
        return True

    async def _cleanup(self) -> None:
        """Release what the children shared, once the last one is gone."""
        return None

    def _warm_deadline_passed(self, deadline_s: float) -> None:
        """Report a child not warm within `deadline_s`; it is replaced next."""
        del deadline_s

    @abstractmethod
    async def _spawn(self) -> asyncio.subprocess.Process:
        """Start one child in a fresh interpreter and process group of its own."""

    @abstractmethod
    def _client(self) -> ClientT:
        """A control connection to the child just spawned."""

    @abstractmethod
    def _hello_is_warm(self, hello: dict[str, object]) -> bool:
        """Whether a start-up `hello` says the child is ready to serve."""

    @abstractmethod
    def _warmup_failed(self, hello: dict[str, object]) -> bool:
        """Whether a start-up `hello` says the warm-up cannot succeed."""

    @abstractmethod
    def _unavailable_kind(self, exc: Exception) -> str | None:
        """The failure kind if `exc` is the client's 'unavailable'; else `None`."""

    @abstractmethod
    def _report(
        self,
        misses: int,
        since_reply_s: float,
        outcome: LivenessOutcome,
        probe: LivenessProbe,
    ) -> None:
        """Report one liveness outcome, `since_reply_s` after the last answer;
        `probe` is the question that decided it."""

    @abstractmethod
    def _report_hello(self, round_trip_s: float) -> None:
        """Report one answered liveness `hello`, `round_trip_s` from asked to answered."""
