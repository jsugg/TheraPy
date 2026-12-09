#!/usr/bin/env -S uv run python
"""Run the canonical 3x gate (make test x3 + make e2e x3) with quiet-host pre-flight.

One attempt per run — no retry-until-green (campaign policy: a red is evidence,
never re-rolled).

That policy is about EVIDENCE, and it used to be implemented as a single
`return` on the first non-zero exit, which quietly made it a SCHEDULING policy
too: one red ended the whole gate, including stages that had not run and could
not fail for the same reason. Those are different things. Not re-rolling a red
is non-negotiable; refusing to run the other checks has no evidence
justification at all, and it cost a campaign — every attempt died in the e2e
phase, so `make test` never once executed, and it was hiding eleven
deterministic failures, three of them production defects.

So the stages are ordered cheapest-and-most-deterministic first, and a red stops
its own stage rather than the ones after it. Ordering `test` before `e2e` is
better on both axes at once: time-to-first-signal on a broken build drops from
one ~25-minute e2e run to one ~7-minute test run, AND the slowest, flakiest
stage stops capping what the gate is able to observe.

A red is still never re-rolled. `--measure-flake` is not an exception to that:
it finishes a failed stage's remaining runs to record whether the failure is
1-of-3 or 3-of-3, which is the distinction between flaky and broken that a 3x
gate exists to measure. The first red is retained, the verdict is FAIL either
way, and no later green can change it.

Run: `python tests/scripts/run_canonical_gate.py [--measure-flake]`
"""

from __future__ import annotations

import argparse
import fcntl
import functools
import json
import os
import re
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

if __package__:
    from . import compose_test_env, e2e_disk_guard, run_e2e_shards
    from . import preflight_quiet_host as preflight
else:
    import compose_test_env
    import e2e_disk_guard
    import preflight_quiet_host as preflight
    import run_e2e_shards

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = Path.home() / ".claude" / "tmp"

#: Cheapest and most deterministic first. `test` is ~7 minutes and reproducible;
#: `e2e` is ~25 minutes and carries essentially all of this gate's variance (real
#: browser, real WebRTC, wall-clock budgets). Running the flakiest stage first
#: made every deterministic result downstream of a coin flip.
STAGES: tuple[str, ...] = ("test", "e2e")
RUNS: tuple[int, ...] = (1, 2, 3)
# A source-delivery VOID gate result requests a whole-gate rerun.
VOID_GATE_STATUS = 97
#: A VOID_SETUP gate result: re-run the gate whole once the setup cause it names
#: is repaired. Off every shard-runner status, so it never reads as the runner's.
VOID_SETUP_GATE_STATUS = 94
_VOID_STIMULUS_LINE = (
    "VOID, not failed — the stimulus did not reach the app (source-delivery witness):"
)
_STIMULUS_VOID_REASON = "stimulus not delivered"
#: Shard-runner exits that stop the lane on a setup fault, and only these: the
#: product was asked nothing, so the run is VOID, never red (spec G-2x: a VOID
#: is filled once its setup cause is repaired).
_E2E_SETUP_VOIDS: Final[Mapping[int, str]] = {
    e2e_disk_guard.VOID_DISK_STATUS: "host volume below the e2e disk floor",
    run_e2e_shards.VOID_MEMORY_STATUS: "a shard ran past the H8 memory budget",
    run_e2e_shards.VOID_INFRASTRUCTURE_STATUS: "the Docker daemon stopped answering",
}
#: `make e2e` exits 2 whatever its recipe returned, so the runner's own status is
#: the one make reports: `make: *** [test-e2e] Error 96` (3.81) or
#: `make: *** [Makefile:187: test-e2e] Error 96` (4.x).
_MAKE_RECIPE_STATUS = re.compile(
    r"^g?make(?:\[\d+\])?: \*\*\* \[[^\]]+\] Error (\d+)$", re.MULTILINE
)
#: The runner's own account of the stop; a setup VOID prints it as its evidence.
_RUNNER_VOID_LINE = re.compile(r"^E2E (?:runner|shard \d+/\d+): VOID.*$", re.MULTILINE)
#: The runner's line for a shard whose only failures were certified voids.
_DECLARED_VOID_LINE = re.compile(
    r"^E2E shard \d+/\d+: VOID, not failed — declared ([a-z, ]+): (.+)$", re.MULTILINE
)
#: `make test`'s half markers, and the plugin's line per certified void in them.
_MAKE_TEST_MARKER = re.compile(
    r"^=== make test: container=(\w+) host=(\w+) ===$", re.MULTILINE
)
_GATE_VOID_SIGNAL = re.compile(r"^GATE_VOID (\{.*\})$", re.MULTILINE)
#: pytest's exit, and so `make`'s recipe status, for a run whose only failures
#: were certified voids (spec ruling 2026-11-08 (3)).
_VOID_RECIPE_STATUS = 98

#: Inter-stage quiescence. `make test` finishes by running the host half under
#: xdist, which leaves the machine loaded; `make e2e` then measures things like a
#: 1500ms connect budget. Starting the timing-sensitive stage on a hot host would
#: trade the hidden-coverage bug this script just fixed for a
#: measurement-contamination one. Load average is a smoothed measure of exactly
#: the "has the machine settled" question, and needs no new dependency.
#:
#: Known gap, stated rather than papered over: this watches the HOST only. The
#: container half of `make test` leaves the therapy image warm too, and nothing
#: here waits on that.
#:
#: The ratio is measured, not picked. On this 16-core host the load after a gate
#: stage decayed 4.55 -> 3.39 -> 3.18 -> 2.84 over the following 60s, so a
#: ceiling of 0.4/cpu (6.4) would have returned instantly and waited for nothing
#: at all, while 0.25/cpu (4.0) waits out the tail of the previous stage without
#: stalling on a machine that is merely alive. Re-measure before trusting this on
#: different hardware; a ratio that never waits is worse than no check, because
#: it reads like one.
#: Retuned 2026-08-28 (owner ruling: "a condition like all of 1/5/15 < 3.0 is a
#: little aggressive... just waiting is not going to solve anything"). Two things
#: were wrong at once: the ratio was scaled by `os.cpu_count()` (16) instead of
#: the 8 real cores, and this host permanently carries ollama and Docker, so it
#: idles at ~2.3. The old effective ceiling of 4.0 was therefore unreachable in
#: practice — the barrier timed out on every run and stamped every gate
#: DEGRADED_ENVIRONMENT, which is indistinguishable from stamping none.
#:
#: 0.5/cpu (4.0 on 8 cores) says "the previous stage's storm has decayed to
#: background", which is this barrier's whole job, rather than "the machine is
#: pristine", which it can never be. It is a WAIT hint only: it no longer
#: qualifies any verdict — see CONTENTION_LOAD_PER_CPU for the measurement that
#: does.
QUIESCENCE_LOAD_PER_CPU = 0.5
QUIESCENCE_TIMEOUT_S = 180.0
QUIESCENCE_POLL_S = 5.0

#: Mid-run host-load sampling. The gate only ever looked at host load BETWEEN
#: runs (await_quiescence); a competitor that spins up AFTER the barrier — e.g.
#: the T2 emulator lane, which self-provisions its AVD — was invisible and every
#: timing red under it was a coin flip. Sample the host 1-min loadavg on a
#: background thread during the run and stamp the peak beside the verdict so a red
#: is classifiable instead of attributing to the SUT. `docker compose exec` is not
#: used here: the competitor runs on the HOST, not in the OrbStack guest, and the
#: guest loadavg is a different (decoupled) number (VERIFICATION DISCRIMINATOR).
HOST_LOAD_SAMPLE_S = 15.0

#: Expected mid-run load EXCESS over the baseline the run started from, as a
#: RANGE per physical CPU rather than a single number (owner ruling 2026-08-28).
#: Recording the peak was only half the job: nothing ever read it back, so a
#: stage could spend its whole window at load 58 on an 8-core host, finish
#: green, and print a clean `VERDICT: PASS`.
#:
#: A RANGE, because one number pretends the gate has one right answer for how
#: much load it should draw, and it does not: the two halves of `make test` run
#: concurrently with the host half under xdist, `make e2e` drives a real browser
#: and real inference, and ollama's draw depends on what it is asked.
#:
#: A DELTA over a live baseline, because the reference condition for this
#: project is the OBSERVABILITY STACK UP, not a quiet machine. This is a solo
#: MVP developed locally: development, testing and the owner exercising the app
#: by hand all happen with `collector`/`lgtm` (and often `phoenix`) resident
#: alongside ollama and Docker. A limit measured against a bare host models a
#: configuration that never occurs, and would spend its whole budget on the
#: stack the app is supposed to run with. Reading the floor live absorbs
#: whichever of those are up, so the band only ever measures what the RUN added.
#:
#: Relaxed on purpose. On 8 physical cores this is +8.00..+48.00 over baseline.
#: The gate's own draw (~+16) sits well inside; the pathological run on record
#: (peak 58 over a ~2 baseline: two gates plus review agents overlapping) is +56
#: and falls outside. That is the only discrimination loadavg can honestly
#: support -- it cannot separate the gate's own threads from a competitor's.
#:
#: This is an ANNOTATION, never a gate. Nothing here may pass or fail a run.
EXPECTED_EXCESS_PER_CPU: tuple[float, float] = (1.0, 6.0)

#: Compose services that make up the observability stack, by profile
#: (`observability`, `llm-observability`). Recorded per run, not required: a
#: load figure taken with these down is not comparable to one taken with them
#: up, and the stamp has to say which it was for the number to mean anything.
OBSERVABILITY_SERVICES: tuple[str, ...] = ("collector", "lgtm", "phoenix")


def observability_up() -> tuple[str, ...]:
    """Which observability services are running right now, in compose order."""
    try:
        raw = subprocess.run(
            ["docker", "compose", "ps", "--services", "--status", "running"],
            env=compose_test_env.test_compose_environment(cwd=REPO),
            capture_output=True,
            text=True,
            timeout=15,
            cwd=REPO,
        ).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return ()
    return tuple(name for name in OBSERVABILITY_SERVICES if name in raw)


def _physical_cpus() -> int | None:
    """Physical cores per the platform, or None if it will not say."""
    try:
        raw = subprocess.run(
            ["sysctl", "-n", "hw.physicalcpu"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return int(raw) if raw.isdigit() else None


@functools.cache
def cpu_budget() -> int:
    """CPUs a per-CPU load ceiling should be scaled by.

    Load average counts runnable threads, and SMT siblings do not add
    throughput, so `os.cpu_count()` (16 here, on 8 physical cores) silently
    doubled every ceiling derived from it — which is half of why the barrier
    above could never be satisfied.
    """
    return _physical_cpus() or os.cpu_count() or 1


#: Core count does not change while the gate runs; the sysctl behind it was
#: being paid per annotation.


def load_stamp(peak: float, baseline: float, obs: tuple[str, ...] = ()) -> str:
    stack = "+".join(obs) if obs else "none"
    return f" baseline=[{baseline:.2f}] host-load-peak=[{peak:.2f}] obs=[{stack}]"


def expected_excess_band() -> tuple[float, float]:
    """The load excess a run of this gate normally draws, low and high."""
    budget = cpu_budget()
    low, high = EXPECTED_EXCESS_PER_CPU
    return budget * low, budget * high


def contention_note(
    peak: float,
    baseline: float,
    obs_before: tuple[str, ...] = (),
    obs_after: tuple[str, ...] = (),
) -> str:
    """Annotate a run that drew far outside the expected band, else "".

    Below the band is not annotated: a quiet run is not a finding. Above it is,
    because that is the one case where whoever reads a red should know the host
    was doing something else at the time.

    A stack that came up mid-run is named rather than counted as contention.
    Its draw lands in `peak - baseline` through no fault of the run, and the
    observability containers are required machinery here, not a competitor.
    """
    low, high = expected_excess_band()
    excess = peak - baseline
    if excess <= high:
        return ""
    started = tuple(name for name in obs_after if name not in obs_before)
    cause = (
        f"; the {'+'.join(started)} observability service(s) came up inside the "
        "window, so part of this is required machinery, not competition"
        if started
        else ""
    )
    return (
        f"host-load peak {peak:.2f} = +{excess:.2f} over the {baseline:.2f} it "
        f"started from, outside the expected +{low:.2f}..+{high:.2f} band{cause}"
    )


def gate_lock_path() -> Path:
    """The gate exclusion lock, resolved per call and never bound at import.

    Gate exclusion exists because the contention that voided two runs was
    self-inflicted: two `make test` invocations, container probes and two review
    agents, all overlapping. Waiting for load to decay does not address that —
    the second gate is the load. Refuse rather than queue: a gate that silently
    waits its turn hides that someone asked for two, and the campaign needs runs
    sequenced one at a time, deliberately.

    Resolved per call because `OUT_DIR` is what a test redirects. A constant
    captured at import keeps pointing at the real host lock — which a running
    gate is itself holding by the time `make gate` reaches the tests that
    exercise this runner, making `make gate` structurally incapable of green.
    """
    return OUT_DIR / "canonical-gate.lock"


@contextmanager
def exclusive_gate_lock(path: Path) -> Generator[bool]:
    """Yield True if this process took the gate lock, False if another holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            # Held elsewhere. flock is released by the OS on close/exit, so a
            # crashed gate does not leave a stale lock behind for a human to
            # clear — which is why this is flock and not a pidfile.
            yield False
            return
        handle.write(f"{os.getpid()} {_timestamp()}\n")
        handle.flush()
        yield True
    finally:
        handle.close()


class _HostLoadProbe:
    """Background sampler of host loadavg; reports the run's peak on stop."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._peak = 0.0
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self) -> _HostLoadProbe:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _sample(self) -> None:
        # Sample once up front, then on each wait, so even a short run records
        # its starting load rather than waiting a full interval for the first one.
        while not self._stop.is_set():
            try:
                load = os.getloadavg()[0]
            except OSError:
                pass
            else:
                with self._lock:
                    self._peak = max(self._peak, load)
            self._stop.wait(HOST_LOAD_SAMPLE_S)

    def take_peak(self) -> float:
        """Return the peak since the last take, and start a new window.

        Per-RUN attribution, not per-stage: one stage-wide high-water mark
        blames all three runs for whatever competed with one of them, which is
        the opposite of classifiable.
        """
        with self._lock:
            peak = self._peak
            self._peak = 0.0
        return peak


@dataclass(frozen=True, slots=True)
class RunResult:
    """One stage-run's outcome, including the ones deliberately not run."""

    kind: str
    run: int
    #: `None` means the run never happened; `note` says why.
    exit_code: int | None
    note: str = ""
    #: Why the run is VOID -- neither a pass nor a red -- or "" when it is not.
    void: str = ""
    #: A VOID from a setup fault: the gate re-runs only once that is repaired.
    void_setup: bool = False
    #: The declared kinds behind a VOID, for the per-kind rate.
    void_kinds: tuple[str, ...] = ()
    #: What voided, kind and node (and reason where the log says it): the hole a
    #: caller's re-run cap compares across consecutive gates (ruling 2).
    void_holes: tuple[str, ...] = ()

    @property
    def is_red(self) -> bool:
        return self.exit_code is not None and self.exit_code != 0 and not self.void


def _e2e_log_is_void(log_path: Path) -> bool:
    """Whether the shard runner reported only source-delivery void failures."""
    try:
        output = log_path.read_text(encoding="utf-8")
    except OSError:
        return False
    return _VOID_STIMULUS_LINE in output and not any(
        line.startswith("E2E shard ") and ": FAILED " in line
        for line in output.splitlines()
    )


def _e2e_setup_void(log_path: Path) -> str | None:
    """Why the shard runner stopped the lane on a setup fault, else None.

    Both halves are required: the runner exited one of `_E2E_SETUP_VOIDS`, and
    it printed the VOID line that says why. A status alone is not evidence.
    """
    try:
        output = log_path.read_text(encoding="utf-8")
    except OSError:
        return None
    statuses = [int(match.group(1)) for match in _MAKE_RECIPE_STATUS.finditer(output)]
    evidence = [match.group(0) for match in _RUNNER_VOID_LINE.finditer(output)]
    label = _E2E_SETUP_VOIDS.get(statuses[-1]) if statuses else None
    if label is None or not evidence:
        return None
    return f"{label}, runner exit {statuses[-1]}: {evidence[-1]}"


def _recipe_status(output: str) -> int | None:
    statuses = [int(match.group(1)) for match in _MAKE_RECIPE_STATUS.finditer(output)]
    return statuses[-1] if statuses else None


def _declared_kinds(output: str) -> tuple[str, ...]:
    """The kinds the runner declared void, from its "declared <kinds>" lines."""
    return tuple(
        sorted(
            {
                kind.strip()
                for match in _DECLARED_VOID_LINE.finditer(output)
                for kind in match.group(1).split(",")
            }
        )
    )


def _declared_holes(output: str) -> tuple[str, ...]:
    """`<kinds> <node>` for every node the runner declared void."""
    return tuple(
        sorted(
            {
                f"{match.group(1)} {node.strip()}"
                for match in _DECLARED_VOID_LINE.finditer(output)
                for node in match.group(2).split(",")
            }
        )
    )


def _e2e_void(log_path: Path) -> tuple[str, bool, tuple[str, ...]]:
    """Why a failed e2e run is VOID, whether it is a setup VOID, and its kinds.

    An empty reason means the run is red. A declared void counts only beside the
    runner's own 98 and no failed shard: the line alone is not evidence.
    """
    try:
        output = log_path.read_text(encoding="utf-8")
    except OSError:
        return "", False, ()
    kinds = _declared_kinds(output)
    setup = _e2e_setup_void(log_path)
    if setup is not None:
        return setup, True, kinds
    if _e2e_log_is_void(log_path):
        return _STIMULUS_VOID_REASON, False, kinds or ("stimulus",)
    failed_shard = any(
        line.startswith("E2E shard ") and ": FAILED " in line
        for line in output.splitlines()
    )
    if kinds and not failed_shard and _recipe_status(output) == _VOID_RECIPE_STATUS:
        return f"declared {', '.join(kinds)}", False, kinds
    return "", False, ()


def _test_void(log_path: Path) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Why a failed `make test` run is VOID, its kinds and holes; empty when red.

    VOID only when no half failed, at least one half voided, make's recipe
    exited 98, and the plugin named what was declared.
    """
    try:
        output = log_path.read_text(encoding="utf-8")
    except OSError:
        return "", (), ()
    markers = _MAKE_TEST_MARKER.findall(output)
    if not markers or _recipe_status(output) != _VOID_RECIPE_STATUS:
        return "", (), ()
    container, host = markers[-1]
    halves = {container, host}
    kinds: set[str] = set()
    holes: set[str] = set()
    for match in _GATE_VOID_SIGNAL.finditer(output):
        try:
            signal: object = json.loads(match.group(1))
        except ValueError:
            return "", (), ()
        kind = (
            cast("dict[str, object]", signal).get("kind")
            if isinstance(signal, dict)
            else None
        )
        if not isinstance(kind, str):
            return "", (), ()
        fields = cast("dict[str, object]", signal)
        kinds.add(kind)
        holes.add(f"{kind} {fields.get('node')}: {fields.get('reason')}")
    if not halves <= {"PASS", "VOID"} or "VOID" not in halves or not kinds:
        return "", (), ()
    declared = ", ".join(sorted(kinds))
    reason = f"make test: container={container} host={host}; declared {declared}"
    return reason, tuple(sorted(kinds)), tuple(sorted(holes))


def run_gate_command(cmd: list[str], log_path: Path) -> int:
    """Run one gate while streaming its combined output to durable evidence."""
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            cmd,
            cwd=REPO,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log.write(f"\n=== EXIT {result.returncode} ===\n")
    return result.returncode


def _record_result(
    log_path: Path, result: RunResult, host_load_stamp: str = ""
) -> None:
    with log_path.open("a", encoding="utf-8") as log:
        exit_text = (
            "skipped" if result.exit_code is None else f"exit={result.exit_code}"
        )
        void = f" VOID ({result.void})" if result.void else ""
        suffix = f"  ({result.note})" if result.note else ""
        log.write(
            f"{result.kind} run {result.run} {exit_text}{void}{suffix}"
            f"{_guest_load()}{host_load_stamp}\n"
        )


def _guest_load() -> str:
    """Stamp the container's loadavg beside each verdict.

    Host loadavg says nothing about the OrbStack guest the server lives in
    (measured decoupling: VERIFICATION "DISCRIMINATOR RUN 1"), and every red
    classification so far has needed this number reconstructed after the fact.
    """
    try:
        raw = subprocess.run(
            [
                "docker",
                "compose",
                "exec",
                "-T",
                "therapy",
                "sh",
                "-c",
                "cat /proc/loadavg",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return f" guest-load=[{raw.split()[0]}]" if raw else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def await_quiescence() -> str:
    """Wait for host load to settle between stages; never block on it.

    Returns a one-line description of what happened, for the summary. A timeout
    is reported and then proceeded through on purpose: a host that stays busy is
    the pre-flight's business, and aborting here would suppress the next stage's
    result entirely — which is the exact failure mode this script was rewritten
    to stop committing.
    """
    ceiling = cpu_budget() * QUIESCENCE_LOAD_PER_CPU
    started = time.monotonic()
    while True:
        load = os.getloadavg()[0]
        waited = time.monotonic() - started
        if load <= ceiling:
            return f"settled at load {load:.2f} <= {ceiling:.2f} after {waited:.0f}s"
        if waited >= QUIESCENCE_TIMEOUT_S:
            # The number alone left a canonical gate unattributable: something
            # held the host at load ~20 through the whole wait and every timing
            # result under it was read as suspect with no way to name the cause.
            # Name the top consumers at the moment the wait gives up. The ps
            # call itself must not be able to abort the stage: on the loaded
            # host that reaches this branch, a hung ps is exactly what you get.
            try:
                top = subprocess.run(
                    ["ps", "-Ao", "pcpu,comm", "-r"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                ).stdout.splitlines()[1:4]
                top_note = f"; top cpu: {'; '.join(line.strip() for line in top)}"
            except (OSError, subprocess.TimeoutExpired):
                top_note = "; top cpu unavailable (ps failed or timed out)"
            return (
                f"NOT settled: load {load:.2f} > {ceiling:.2f} after "
                f"{waited:.0f}s — proceeding, annotation only{top_note}"
            )
        time.sleep(QUIESCENCE_POLL_S)


def _run_stage(
    kind: str,
    gates_log: Path,
    *,
    measure_flake: bool,
    quiescence: list[str],
) -> list[RunResult]:
    """Run one stage's three attempts, stopping at its own first red."""
    results: list[RunResult] = []
    stopped: RunResult | None = None
    # One probe spans the whole stage so the peak covers every run (including the
    # skipped ones after a red) — the competitor can start mid-stage, not only
    # mid-run, and the record must stay classifiable either way.
    with _HostLoadProbe() as host_probe:
        for run in RUNS:
            if stopped is not None:
                results.append(
                    RunResult(
                        kind,
                        run,
                        None,
                        f"stage already {'void' if stopped.void else 'red'} at run "
                        f"{stopped.run}; not re-rolled",
                    )
                )
                _record_result(
                    gates_log, results[-1], load_stamp(host_probe.take_peak(), 0.0)
                )
                continue

            # Barrier before EVERY run, not only between stages: the m1–m9 streak
            # showed each stage's own storm bleeding into the next run's timing
            # bounds and episodic network legs (VERIFICATION "G-1/G-2X LOADED-GATE
            # RELIEF PROPOSAL" P1). A host that will not settle degrades the run's
            # evidence rather than failing it silently.
            settled = await_quiescence()
            print(f"-- quiescence before {kind} run {run}: {settled}")
            # Pre-run guest-load beside the post-run stamp in _record_result: the
            # 1-min average decays slowly, so a post-run-only sample hides the
            # mid-run spike that caused a timing red.
            pre_load = _guest_load()
            print(f"-- guest-load before {kind} run {run}:{pre_load}")
            # Recorded, deliberately not scored. A reading taken before the
            # window cannot say what happened inside it, and this one cannot
            # settle on a host that always carries ollama and Docker.
            quiescence.append(f"before {kind} run {run} — {settled}{pre_load}")

            # The floor this run starts from — ollama, Docker, and whichever
            # containers this run needs up. Read after the barrier and before
            # the stage, so `peak - baseline` is what the RUN added.
            baseline = os.getloadavg()[0]
            obs_before = observability_up()
            host_probe.take_peak()  # discard the barrier's own window
            print(f"=== make {kind} run {run} @ {_timestamp()} ===")
            # The stage-level `_HostLoadProbe` (opened above) samples HOST
            # loadavg across this loop, so a competitor that starts after the
            # barrier (e.g. the T2 emulator lane) is captured and stamped on the
            # verdict instead of leaving timing reds unclassifiable.
            run_log = OUT_DIR / f"quiet-{kind}-run{run}.log"
            exit_code = run_gate_command(["make", kind], run_log)
            # Close this run's sampling window before composing the note, so the
            # peak belongs to the run that saw it and the next run starts clean.
            peak = host_probe.take_peak()
            obs_after = observability_up()
            note = contention_note(peak, baseline, obs_before, obs_after)
            void, void_setup = "", False
            void_kinds: tuple[str, ...] = ()
            void_holes: tuple[str, ...] = ()
            if exit_code != 0 and kind == "e2e":
                void, void_setup, void_kinds = _e2e_void(run_log)
                if void:
                    void_holes = _declared_holes(run_log.read_text(encoding="utf-8"))
            elif exit_code != 0 and kind == "test":
                void, void_kinds, void_holes = _test_void(run_log)
            results.append(
                RunResult(
                    kind,
                    run,
                    exit_code,
                    note,
                    void=void,
                    void_setup=void_setup,
                    void_kinds=void_kinds,
                    void_holes=void_holes,
                )
            )
            _record_result(
                gates_log, results[-1], load_stamp(peak, baseline, obs_after)
            )

            if exit_code != 0:
                outcome = f"VOID ({void})" if void else "RED"
                if measure_flake:
                    print(
                        f"=== {kind} run {run} {outcome}: retained. --measure-flake, "
                        "so the remaining runs continue to size the failure ==="
                    )
                else:
                    print(
                        f"=== {kind} run {run} {outcome}: retained; no re-roll of this "
                        "stage ==="
                    )
                    stopped = results[-1]
    return results


def _print_summary(results: list[RunResult], quiescence: list[str]) -> None:
    print("=== SUMMARY ===")
    for result in results:
        if result.exit_code is None:
            print(f"  {result.kind} run {result.run} skipped — {result.note}")
        else:
            # Host load ANNOTATES a result; it never decides one. A green under
            # contention is not suspect (a bound that only holds on a quiet
            # machine is a defective bound, which is the AC's problem, not the
            # harness's) and a red under it is not excused. It is here so that
            # whoever RCAs a red can attribute it without going to the log.
            annotation = f" — {result.note}" if result.note else ""
            void = f" VOID ({result.void})" if result.void else ""
            print(
                f"  {result.kind} run {result.run} exit={result.exit_code}"
                f"{void}{annotation}"
            )
    for line in quiescence:
        print(f"  quiescence: {line}")
    # The gate has no VOID cap; it reports how often each kind voided instead.
    executed = sum(1 for result in results if result.exit_code is not None)
    rates = Counter(kind for result in results for kind in result.void_kinds)
    if rates:
        per_kind = ", ".join(
            f"{kind} {count}/{executed} runs" for kind, count in sorted(rates.items())
        )
        print(f"  VOID rate per kind: {per_kind}")
    for hole in sorted({hole for result in results for hole in result.void_holes}):
        print(f"  VOID hole: {hole}")

    reds = [r for r in results if r.is_red]
    voids = [r for r in results if r.void]
    if not reds and not voids:
        print("=== VERDICT: PASS ===")
        return
    if not reds:
        if setup := [result for result in voids if result.void_setup]:
            detail = "; ".join(f"{r.kind} run {r.run}: {r.void}" for r in setup)
            print(
                f"=== VERDICT: VOID_SETUP — {detail}; repair it, then re-run the "
                "gate whole ==="
            )
            return
        detail = ", ".join(f"{result.kind} run {result.run} void" for result in voids)
        print(f"=== VERDICT: VOID — {detail}; re-run the gate whole ===")
        return
    by_stage = {kind: sum(1 for r in reds if r.kind == kind) for kind in STAGES}
    detail = ", ".join(
        f"{kind} {count}/{len(RUNS)} red" for kind, count in by_stage.items() if count
    )
    print(f"=== VERDICT: FAIL — {detail} ===")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measure-flake",
        action="store_true",
        help=(
            "on a red, finish that stage's remaining runs to record whether it "
            "fails 1-of-3 or 3-of-3. Not a re-roll: the first red is retained "
            "and the verdict stays FAIL whatever the later runs do."
        ),
    )
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lock_path = gate_lock_path()
    with exclusive_gate_lock(lock_path) as held:
        if not held:
            print(
                f"=== ABORT: another canonical gate holds {lock_path}. Two gates on "
                "one host contend for it; sequence them. ==="
            )
            return 2
        return _run_gate(args.measure_flake)


def _run_gate(measure_flake: bool) -> int:
    print("=== running pre-flight ===")
    if preflight.main() != 0:
        # The one abort that stays global. A blocked pre-flight does not mean a
        # check failed, it means the INSTRUMENT is untrustworthy — so no result
        # taken now is worth having, and running more of them adds nothing.
        print("=== ABORT: pre-flight blocked. Do not run gate under contention. ===")
        return 2

    print(f"=== START canonical gate @ {_timestamp()} ===")
    gates_log = OUT_DIR / "quiet-gates.out"
    gates_log.write_text("", encoding="utf-8")

    results: list[RunResult] = []
    quiescence: list[str] = []
    for kind in STAGES:
        results.extend(
            _run_stage(
                kind, gates_log, measure_flake=measure_flake, quiescence=quiescence
            )
        )

    print(f"=== DONE canonical gate @ {_timestamp()} ===")
    _print_summary(results, quiescence)

    first_red = next((r for r in results if r.is_red), None)
    if first_red is not None:
        return first_red.exit_code or 1
    if any(result.void_setup for result in results):
        return VOID_SETUP_GATE_STATUS
    return VOID_GATE_STATUS if any(result.void for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
