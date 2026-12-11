"""The one place that knows this app's monotonic clock is not monotonic.

`time.monotonic` is monotonic by the standard, and on the host this app runs on
it is not. The guest is offered `tsc` as its only clocksource, read per-vCPU
straight through the vDSO, and it is given neither `tsc_reliable` nor
`tsc_adjust` -- so two reads from two vCPUs can disagree, and a later read can
come back smaller than an earlier one.

Measured in the product container, 20 s x 8 threads per clock id:

===================== ============ ================ ==================
clock                 reads        backward steps   finest step
===================== ============ ================ ==================
``MONOTONIC``         177.5M       13               ~250 ns
``MONOTONIC_RAW``     ~115M        12               257 ns
``BOOTTIME``          ~115M        18               262 ns
``MONOTONIC_COARSE``  114.6M       **0**            **998 us**
===================== ============ ================ ==================

Two conclusions, and the second is why this module exists rather than a one-line
clock swap. Every clock with useful resolution here is incoherent, and the one
coherent clock ticks at a millisecond -- against stages this app times at ~292
us, which it would report as zero. **There is no fine-grained coherent clock in
this container**, so the incoherence cannot be fixed, only handled. The same run
pinned to a single vCPU gives 0 backward steps in 177M reads, which is what
attributes it to cross-vCPU desync rather than to anything in this process.

The worst backward step seen across ~470M reads is **1.556 ms**. That number is
the whole design input: it is negligible against a timeout and ruinous against a
sub-millisecond measurement, and those two uses therefore get two functions.

`now` is for deadline arithmetic -- "has the budget elapsed", "when should this
wake up". A 1.6 ms error in a 5 s deadline is not worth a branch, and a caller
that only ever compares readings cannot publish a negative anything.

`measure` is for a duration that will be PUBLISHED -- a histogram, a span, a
`duration_ms` on a log line. It returns `None` when the interval cannot be
measured, and the caller must decide what to do about it rather than being
handed a number that is wrong.

**`None` is not zero, and the difference is the point of this module.** Clamping
to zero is what the two call sites this replaces used to do, silently
(`telemetry.py` and `capture.py`), and it publishes "this took no time at all" --
a plausible-looking value that a dashboard cannot tell from work that really was
instant. An unmeasurable interval is unknown, and saying so is the only honest
option available, because the reading that would have made it knowable is gone.

Callers that publish should count the refusal (`record_clock_refusal`) so a
histogram missing observations cannot look complete. `TurnClock`
(`integrations/pipecat/pipeline.py`) is the worked example: it drops the stage,
counts it, and leaves its cursor on the last trustworthy reading so the NEXT
stage is not inflated by the interval it just discarded.
"""

from __future__ import annotations

import time

__all__ = [
    "INCOHERENCE_BOUND_S",
    "measure",
    "measure_between",
    "now",
    "record_clock_refusal",
]

INCOHERENCE_BOUND_S = 0.002
"""How far apart two readings of this clock have been measured to disagree.

The worst backward step seen across ~470M reads is 1.556 ms; this is that,
rounded up to a round number so nobody reads it as a precise constant. It is an
OBSERVED bound, not a guaranteed one -- nothing in the guest promises a ceiling
at all -- so use it to decide whether a discrepancy is small enough to be the
clock, never to correct one.

`measure` does not need it: a reading pair either disagrees on sign or it does
not. It is for callers that subtract something else from a measured interval and
have to tell "the arithmetic went slightly negative because of this clock" from
"the arithmetic went negative because the premise is wrong".
"""


def now() -> float:
    """Read the clock, for comparing against another reading of it.

    Use for deadlines, budgets and wake-up times, where the readings are only
    ever compared with each other and the worst measured incoherence (1.556 ms)
    is far inside the smallest interval this app waits on. Anything whose result
    is PUBLISHED wants `measure` instead.

    This is a plain `time.monotonic()` and deliberately not a ratcheted one. A
    process-wide ratchet would drag a thread reading from a lagging vCPU forward
    to the newest value any thread had seen, which shortens that thread's own
    next interval by the amount it was dragged -- turning a rare wrong sign into
    a routine wrong magnitude on exactly the short measurements that can least
    afford it.
    """
    return time.monotonic()


def measure(since: float) -> float | None:
    """Seconds from `since` until now, or `None` if the clock disagreed.

    `None` means the interval is UNKNOWN. It does not mean zero, and it must not
    be turned into zero on the way to an instrument: a published zero is a claim
    that the work was instant. Drop the observation and count it instead.
    """
    elapsed = time.monotonic() - since
    if elapsed < 0.0:
        return None
    return elapsed


def measure_between(since: float, until: float) -> float | None:
    """Seconds between two readings already taken, or `None` if they disagree.

    `measure` covers the common shape, where the end of the interval is now.
    This covers the other one: both ends were stamped earlier and stored, which
    is just as exposed to the incoherence -- more so, because two readings taken
    at different moments are more likely to have been taken on different vCPUs
    than a pair where one of them is the current thread's own `now`.

    `None` carries the same meaning as in `measure`, and the same prohibition:
    it is UNKNOWN, and it must not become zero on the way to an instrument.
    """
    elapsed = until - since
    if elapsed < 0.0:
        return None
    return elapsed


def record_clock_refusal() -> None:
    """Count one interval that could not be measured.

    Deliberately unlabelled. The useful question is "is this host's clock
    misbehaving, and by how much has it eaten my histograms" -- one series
    answers it, while a label per call site would put ~90 series in the store to
    answer nothing anyone asks.
    """
    from therapy.observability.telemetry import record_metric

    record_metric("therapy_clock_incoherent_reads_total", 1, {})
