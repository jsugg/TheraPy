"""Wall-clock deadlines for tests that would otherwise hang.

Every way a test can stop making progress looks identical from inside it:
something that was going to happen has not happened yet. Without a deadline of
its own a lane waits for whatever outer limit exists — a CI job's, or nobody's —
and a CI timeout produces no per-test attribution at all. You get a wall of
nothing where one red node id belonged, and "one test is broken" reads exactly
like "the pipeline is broken".

Two mechanisms, because a limit has two lives:

- `fail_after` **enforces**. An alarm armed around a block, which fails the test
  in the test's own stack, saying how long it waited and for what. Used by the
  end-to-end lane, whose ceiling is measured and settled.
- `observe_deadline` / `observed_deadline` **observe**. They time the
  block and report an overrun as a warning without failing it. This is what a
  lane wears while its ceiling is still being measured: a ceiling picked from a
  single run is wrong for the slowest legitimate test on a loaded machine, and
  the way to not guess is to watch first and enforce second.

Observation deliberately does not use the alarm. An alarm that fires interrupts
the test it fires in — there is no such thing as a signal that only takes notes —
so observing is timing, and only enforcing is arming.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import signal
import threading
import time
import warnings
from collections.abc import Callable, Generator
from contextlib import contextmanager
from types import FrameType
from typing import Never, cast

import greenlet

from tests.scripts.e2e_process_state import publish_deadline, published_deadline
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.type_contracts import MarkerRequest


class DeadlineOverrun(UserWarning):
    """A test outran its lane's ceiling while that ceiling was only being watched.

    A category of its own so the observation pass can be read with
    `-W error::tests.utils.deadline.DeadlineOverrun` when someone wants the
    overruns to bite, and filtered out when they do not — without either choice
    touching the lane's code.
    """


class DeadlineExpired(AssertionError):
    """An enforced deadline expired."""

    def __init__(self, seconds: float, what: str) -> None:
        self.what = what
        super().__init__(
            f"waited {seconds:g}s for {what} and it never came — "
            "something stopped making progress rather than failing"
        )


class _LoopDeadlineInterrupt(KeyboardInterrupt):
    """Pass through asyncio's callback handler to the owning deadline scope."""


_reveal_terminal: Callable[[], None] | None = None


def configure_terminal_deadline_output(reveal: Callable[[], None]) -> None:
    """Let the runner expose its real stderr before a terminal deadline report."""
    global _reveal_terminal
    _reveal_terminal = reveal


def _abort_wedged_worker(error: DeadlineExpired) -> Never:
    # A wedged dispatcher cannot run finalizers; no later phase may reuse it.
    try:
        # Give diagnostics one browser-command timeout even if stderr blocks.
        backstop = threading.Timer(BROWSER_COMMAND_TIMEOUT_S, os._exit, (1,))
        backstop.daemon = True
        backstop.start()
        if _reveal_terminal is not None:
            _reveal_terminal()
        phase = os.environ.get("PYTEST_CURRENT_TEST", "unknown pytest node and phase")
        os.write(2, f"Watchdog could not unwind the Playwright command: {phase}: {error}\n".encode())
    finally:
        os._exit(1)


# A nonzero timer tick hands off an expired alarm without disarming it.
_TIMER_TICK_S = 0.001
_owned_handler: Callable[[int, FrameType | None], None] | None = None


@contextmanager
def fail_after(seconds: float, what: str) -> Generator[None]:
    """Fail this test after `seconds` if the block has not finished.

    Args:
        seconds: How long the block may take before it counts as hung.
        what: What the block is waiting for, in the words of whoever is
            waiting — this is the only part of the failure that still knows.

    Raises:
        RuntimeError: If called off the main thread, where SIGALRM cannot be
            delivered. This used to `yield` and return, which meant a caller
            asking for a deadline could silently get none — the failure mode a
            deadline exists to remove, reintroduced one level up. Under
            `-n 4 --dist loadfile` every xdist worker is its own process running
            tests on its own main thread (measured: `gw0`-`gw3` all report
            `main_thread=True`), so this is not a case the suite hits; if
            something ever does hit it, it needs to hear about it rather than
            run unprotected.

    A deadline already running outside this one is put back on the way out,
    less the time spent inside, so nesting narrows the wait rather than
    cancelling it.
    """
    global _owned_handler
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(
            f"fail_after({seconds:g}s, {what!r}) was asked for on thread "
            f"{threading.current_thread().name!r}, but SIGALRM is only delivered "
            f"to the main thread, so this deadline could never fire. Move the "
            f"wait onto the main thread, or bound it with a timeout the callee "
            f"honours — do not run this block with no deadline at all."
        )

    remaining, interval = signal.getitimer(signal.ITIMER_REAL)
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_owned = _owned_handler
    # Only another enforcing scope can substitute for this scope's deadline.
    if previous_owned is not None and previous_handler is previous_owned and 0 < remaining <= seconds:
        yield
        return

    error = DeadlineExpired(seconds, what)
    owner = greenlet.getcurrent()
    cancellation_token = object()
    expired = False
    awaiting: asyncio.Task[object] | None = None
    started = time.monotonic()
    due = started + seconds
    previous_due = started + remaining if remaining else float("inf")

    def arm() -> None:
        when = min(due, previous_due)
        signal.setitimer(signal.ITIMER_REAL, max(when - time.monotonic(), _TIMER_TICK_S))

    def _expired(signum: int, frame: FrameType | None) -> None:
        nonlocal awaiting, expired, due, previous_due
        if previous_due < due:
            previous_due = time.monotonic() + interval if interval else float("inf")
            arm()
            if callable(previous_handler):
                previous_handler(signum, frame)
            return

        expired = True
        here = greenlet.getcurrent()
        if here is owner:
            if _inside_event_loop(frame or inspect.currentframe()):
                raise _LoopDeadlineInterrupt(error)
            raise error
        # Elsewhere, the alarm has landed in a greenlet the owner is waiting
        # on: for a sync Playwright call, the dispatcher running the driver's
        # loop. Raised there it would kill that greenlet and wedge every later
        # browser call, so the failure is handed to the owner instead.
        call = _parked_sync_call(owner)
        if call is not None:
            # Cancelled, the call returns to its waiter as a cancellation that
            # the block below turns into this failure, and leaves nothing
            # pending to switch back in later. Scheduled through the self-pipe
            # because the select this signal interrupted retries with no
            # timeout and would otherwise sleep through it.
            def cancel_parked_call() -> None:
                if not call.done():
                    call.cancel(cancellation_token)

            if call is awaiting:
                _abort_wedged_worker(error)
            awaiting = call
            call.get_loop().call_soon_threadsafe(cancel_parked_call)
            # Watchdog policy: allow one Playwright action timeout for the handoff.
            due = time.monotonic() + BROWSER_COMMAND_TIMEOUT_S
            arm()
            return
        owner.throw(error)

    signal.signal(signal.SIGALRM, _expired)
    _owned_handler = _expired
    arm()
    try:
        yield
        if expired:
            # The call finished before its cancellation ran; it still overran.
            raise error
    except asyncio.CancelledError as cancelled:
        if _is_our_cancellation(cancelled, cancellation_token):
            raise error from None
        raise
    except _LoopDeadlineInterrupt as interrupted:
        if interrupted.args == (error,):
            raise error from None
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        _owned_handler = previous_owned
        if previous_due != float("inf"):
            signal.setitimer(
                signal.ITIMER_REAL, max(previous_due - time.monotonic(), _TIMER_TICK_S), interval
            )


@contextmanager
def declared_wait(seconds: float, what: str) -> Generator[None]:
    """A wait a test declares with its own bound, which may be longer than the alarm
    around it: that alarm is paused for the wait and put back with the time it had
    left, and the wait fails after `seconds` instead.

    The deadline published to the lane's supervisor follows the same rule: the
    wait's own while it lasts, then the enclosing phase's with the time it had left.
    """
    remaining, interval = signal.getitimer(signal.ITIMER_REAL)
    signal.setitimer(signal.ITIMER_REAL, 0)
    enclosing = published_deadline()
    started = time.monotonic()
    try:
        publish_deadline(seconds + 2 * BROWSER_COMMAND_TIMEOUT_S, what)
        with fail_after(seconds, what):
            yield
    finally:
        if enclosing is not None:
            due, phase = enclosing
            publish_deadline(max(due - started, 0.0), phase)
        if remaining:
            signal.setitimer(signal.ITIMER_REAL, remaining, interval)


def _inside_event_loop(frame: FrameType | None) -> bool:
    """Check this stack, not the loop pointer Playwright leaves installed."""
    while frame is not None:
        if frame.f_code.co_name == "_run_once" and isinstance(
            frame.f_locals.get("self"), asyncio.BaseEventLoop
        ):
            return True
        frame = frame.f_back
    return False


def _sync_task(frame: FrameType) -> asyncio.Task[object] | None:
    task = frame.f_locals.get("task") if frame.f_code.co_name == "_sync" else None
    return cast("asyncio.Task[object]", task) if isinstance(task, asyncio.Task) else None


def _is_our_cancellation(error: asyncio.CancelledError, token: object) -> bool:
    current: BaseException | None = error
    seen: set[int] = set()
    implicit = False
    while isinstance(current, asyncio.CancelledError) and id(current) not in seen:
        seen.add(id(current))
        tagged = bool(current.args and current.args[0] is token)
        if tagged and not implicit:
            return True
        if not tagged and current.__cause__ is not None:
            current = current.__cause__
            continue
        trace = current.__traceback__
        while trace is not None and _sync_task(trace.tb_frame) is None:
            trace = trace.tb_next
        # Implicit rewrapping must be outside the delivery boundary, not another task's cancellation.
        if tagged:
            return trace is not None
        if current.args or trace is not None:
            return False
        implicit = True
        current = current.__context__
    return False


def _parked_sync_call(waiter: greenlet.greenlet) -> asyncio.Task[object] | None:
    """Return the sync Playwright call `waiter` is suspended in, if any."""
    frame = waiter.gr_frame
    while frame is not None:
        task = _sync_task(frame)
        if task is not None:
            return task
        frame = frame.f_back
    return None


@contextmanager
def observe_deadline(seconds: float, what: str) -> Generator[None]:
    """Report, without failing, if the block takes longer than `seconds`.

    Args:
        seconds: The ceiling being watched — a proposal, not a verdict.
        what: What was being waited on, so the warning names it.

    The block always runs to completion. A test that overruns is reported and
    then left alone, because the number it overran is not yet known to be right:
    this is the measuring half of setting a ceiling, and a measurement that
    changes what it measures is not one.

    It is emitted as a warning rather than written to a file because pytest
    already attributes a warning to the node that raised it and already carries
    warnings from every xdist worker back to the controller's summary — which is
    exactly the per-test attribution the missing deadline was costing.

    This is not a retry, a skip, or a budget. Nothing about the test changes.
    """
    started = time.monotonic()
    try:
        yield
    finally:
        elapsed = time.monotonic() - started
        if elapsed > seconds:
            warnings.warn(
                f"{what} took {elapsed:.1f}s, past the {seconds:g}s ceiling this "
                f"lane is currently watching. Observed only: the test was not "
                f"failed and nothing was retried. This is the measurement the "
                f"enforced ceiling will be chosen from.",
                DeadlineOverrun,
                stacklevel=3,
            )


def observed_deadline(seconds: float) -> Callable[[MarkerRequest], Generator[None]]:
    """Build the body of a lane's autouse per-test deadline, observe-only.

    Args:
        seconds: The ceiling this lane is watching.

    Returns:
        A generator function to hand to `pytest.fixture(autouse=True, ...)` at a
        lane conftest's module level. Left undecorated so the lane's conftest is
        where `autouse` and the fixture's name are written — that is the file
        someone reads to find out what runs around every test in the lane, and a
        fixture registered somewhere else is a fixture nobody finds.

    A factory rather than a copied fixture because every lane wants the same
    behaviour and only the number differs, and a per-lane copy is how one number
    with a rationale becomes three without one.
    """

    def deadline(request: MarkerRequest) -> Generator[None]:
        with observe_deadline(seconds, request.node.name):
            yield

    deadline.__doc__ = (
        f"Watch, without enforcing, whether a test in this lane outruns "
        f"{seconds:g}s. See `tests.utils.deadline.observe_deadline`."
    )
    return deadline
