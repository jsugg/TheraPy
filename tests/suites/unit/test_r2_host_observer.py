"""The R2 host observer says what reached it, so a blind one never reads as a quiet one."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from tests.utils import container_files
from tests.utils.r2_evidence import HostStallObserver
from therapy.observability.stall_evidence import GuestPulse, write_guest_pulse

_POLL_S = 0.02
_PULSE = GuestPulse((6, 19), 1, 10_000_000_000, {}, None, None)


def _until(observer: HostStallObserver, met: Callable[[], bool], what: str) -> None:
    """Wait up to 5 s for an observer update, far past any healthy delivery."""
    assert observer.wait_until(met, 5.0), f"never observed: {what}"


@pytest.fixture
def observed(tmp_path: Path) -> Iterator[tuple[HostStallObserver, Path]]:
    relay = tmp_path / "guest-stall-evidence.json"
    observer = HostStallObserver(relay, guest_poll_s=_POLL_S, history_s=60.0)
    try:
        yield observer, relay
    finally:
        observer.close()


def test_an_observer_that_was_handed_nothing_reports_no_pulse(
    observed: tuple[HostStallObserver, Path],
) -> None:
    observer, _ = observed
    observer.start()
    _until(observer,
        lambda: len(observer.evidence([])) == 0 and _polled(observer) >= 3,
        "three polls",
    )

    assert observer.relay(0) == {"pulses": 0, "consecutive": 0}


def _polled(observer: HostStallObserver) -> int:
    return observer.reading_count()


def test_each_guest_pulse_is_counted_once_with_both_clocks_intervals(
    observed: tuple[HostStallObserver, Path],
) -> None:
    observer, relay = observed
    write_guest_pulse(relay, _PULSE)
    observer.start()
    _until(observer, lambda: observer.relay(0)["pulses"] == 1, "the first pulse")
    polls = _polled(observer)
    _until(observer, lambda: _polled(observer) >= polls + 3, "three polls of an unchanged pulse")
    write_guest_pulse(relay, replace(_PULSE, sequence=2, observed_ns=10_250_000_000))
    _until(observer, lambda: observer.relay(0)["pulses"] == 2, "the second pulse")

    report = observer.relay(0)

    assert report["consecutive"] == 1
    assert report["guest_interval_ms"] == {"min": 250.0, "median": 250.0, "max": 250.0}
    assert observer.relay(time.monotonic_ns()) == {"pulses": 0, "consecutive": 0}


def test_a_relay_closed_to_the_host_is_still_delivered(
    observed: tuple[HostStallObserver, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RED at 9b29d1d: on native Docker the relay is root's 0600, so `pulses` stayed 0.

    The relay here is the test user's own 0000 file; `seen` is the same file as
    the container's root reads it. Window: 5 s from the write. Mutation: never
    follow a closed relay -> RED, `never observed: a delivered pulse`.
    """
    observer, relay = observed
    seen = tmp_path / "as-root-sees-it.json"
    write_guest_pulse(relay, _PULSE)
    relay.chmod(0o000)

    def follow(path: Path, pause_s: float, beat_s: float) -> list[str]:
        assert path == relay
        script = container_files._FOLLOW  # pyright: ignore[reportPrivateUsage]
        return [
            sys.executable,
            "-I",
            "-c",
            script,
            str(seen),
            str(pause_s),
            "30",
            str(beat_s),
        ]

    monkeypatch.setattr(container_files, "_follow_command", follow)
    try:
        observer.start()
        write_guest_pulse(seen, _PULSE)
        _until(observer, lambda: observer.relay(0)["pulses"] == 1, "a delivered pulse")
        write_guest_pulse(seen, replace(_PULSE, sequence=2, observed_ns=10_250_000_000))
        _until(observer, lambda: observer.relay(0)["pulses"] == 2, "the next delivered pulse")
    finally:
        relay.chmod(0o600)

    assert observer.relay(0)["guest_interval_ms"] == {
        "min": 250.0,
        "median": 250.0,
        "max": 250.0,
    }


_GAP_S = 3 * _POLL_S


def _write_pulses(relay: Path, first: int, count: int) -> None:
    """`count` guest pulses, one every poll, starting at sequence `first`."""
    for sequence in range(first, first + count):
        write_guest_pulse(
            relay,
            replace(_PULSE, sequence=sequence, observed_ns=sequence * 250_000_000),
        )
        time.sleep(_POLL_S)


def test_pulses_arriving_across_the_window_cover_it(
    observed: tuple[HostStallObserver, Path],
) -> None:
    observer, relay = observed
    write_guest_pulse(relay, _PULSE)
    observer.start()
    _until(observer,
        lambda: observer.relay(0)["pulses"] == 1, "the pulse written before the window"
    )

    since = time.monotonic_ns()
    _write_pulses(relay, 2, 10)
    until = time.monotonic_ns()
    watched = observer.coverage(since, until, allowed_gap_s=_GAP_S * 4)

    assert watched["failures"] == []
    assert watched["covered"], watched
    assert cast("int", watched["fresh_pulses"]) >= 5, watched


def test_one_pulse_written_before_the_window_does_not_cover_it(
    observed: tuple[HostStallObserver, Path],
) -> None:
    """RED at 951089a: the gate was `pulses >= 1`, and a stale pulse was one.

    The relay holds a pulse when the observer starts and the guest writes
    nothing more. Mutation: count the first pulse seen as watched -> RED.
    """
    observer, relay = observed
    write_guest_pulse(relay, _PULSE)
    since = time.monotonic_ns()
    observer.start()
    _until(observer, lambda: observer.relay(since)["pulses"] == 1, "the stale pulse")
    _until(observer, lambda: _polled(observer) >= 10, "ten polls of an unchanged relay")
    until = time.monotonic_ns()

    watched = observer.coverage(since, until, allowed_gap_s=_GAP_S)

    assert (watched["fresh_pulses"], watched["covered"]) == (0, False)
    assert watched["failures"] == [], "the instrument was alive; the guest was not seen"


def test_pulses_that_stop_part_way_do_not_cover_the_window(
    observed: tuple[HostStallObserver, Path],
) -> None:
    """Mutation: judge the window by its pulse count alone -> RED, it reads as covered."""
    observer, relay = observed
    write_guest_pulse(relay, _PULSE)
    observer.start()
    _until(observer, lambda: observer.relay(0)["pulses"] == 1, "the first pulse")
    since = time.monotonic_ns()
    _write_pulses(relay, 2, 5)
    polls = _polled(observer)
    _until(observer, lambda: _polled(observer) >= polls + 20, "twenty polls with no new pulse")
    until = time.monotonic_ns()

    watched = observer.coverage(since, until, allowed_gap_s=_GAP_S * 4)

    assert cast("int", watched["fresh_pulses"]) >= 2
    assert not watched["covered"]
    assert cast("float", watched["largest_gap_ms"]) > cast(
        "float", watched["allowed_gap_ms"]
    )
    assert watched["failures"] == []


def _followed(
    monkeypatch: pytest.MonkeyPatch, relay: Path, target: Path, lifetime_s: float = 30.0
) -> None:
    """Follow `target` in place of the closed `relay`, with the follower's own script."""

    def follow(path: Path, pause_s: float, beat_s: float) -> list[str]:
        assert path == relay
        script = container_files._FOLLOW  # pyright: ignore[reportPrivateUsage]
        arguments = [str(target), str(pause_s), str(lifetime_s), str(beat_s)]
        return [sys.executable, "-I", "-c", script, *arguments]

    monkeypatch.setattr(container_files, "_follow_command", follow)


def test_a_follower_that_cannot_read_the_relay_is_a_failed_instrument(
    observed: tuple[HostStallObserver, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED at 951089a: the follower stayed silent, which read as a guest writing nothing.

    Mutation: let a follower swallow what it cannot read -> RED, no failure is reported.
    """
    observer, relay = observed
    write_guest_pulse(relay, _PULSE)
    relay.chmod(0o000)
    _followed(monkeypatch, relay, relay)
    since = time.monotonic_ns()
    try:
        observer.start()
        _until(observer,
            lambda: bool(
                observer.coverage(since, time.monotonic_ns(), allowed_gap_s=5.0)[
                    "failures"
                ]
            ),
            "the follower's failure",
        )
    finally:
        relay.chmod(0o600)

    watched = observer.coverage(since, time.monotonic_ns(), allowed_gap_s=5.0)
    assert watched["failures"] == [
        "the follower could not read the relay: PermissionError"
    ]
    assert not watched["covered"]


def test_a_follower_that_ended_leaves_the_guest_unknown_and_says_so(
    observed: tuple[HostStallObserver, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation: keep reporting the last pulse of a follower that is gone -> RED."""
    observer, relay = observed
    seen = tmp_path / "as-root-sees-it.json"
    write_guest_pulse(relay, _PULSE)
    write_guest_pulse(seen, _PULSE)
    relay.chmod(0o000)
    _followed(monkeypatch, relay, seen, lifetime_s=0.2)
    since = time.monotonic_ns()
    try:
        observer.start()
        _until(observer, lambda: observer.relay(since)["pulses"] == 1, "its one pulse")
        _until(observer,
            lambda: observer._follower is not None and observer._follower.ended,  # pyright: ignore[reportPrivateUsage]
            "the follower's end",
        )
        polls = _polled(observer)
        _until(observer, lambda: _polled(observer) >= polls + 2, "two polls after it ended")
    finally:
        relay.chmod(0o600)

    assert observer._readings[-1].guest is None  # pyright: ignore[reportPrivateUsage]
    watched = observer.coverage(since, time.monotonic_ns(), allowed_gap_s=5.0)
    assert watched["failures"] == [
        "the follower ended while the relay was being watched"
    ]


def test_a_collector_that_dies_is_a_failed_instrument(
    observed: tuple[HostStallObserver, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: let the collector's thread die unrecorded -> RED, no failure is reported."""
    from tests.utils import r2_evidence

    def unreadable(path: Path) -> GuestPulse | None:
        raise ValueError("a relay nobody can parse")

    observer, _ = observed
    monkeypatch.setattr(r2_evidence, "read_guest_pulse", unreadable)
    since = time.monotonic_ns()
    observer.start()
    _until(observer,
        lambda: bool(
            observer.coverage(since, time.monotonic_ns(), allowed_gap_s=5.0)["failures"]
        ),
        "the collector's failure",
    )

    watched = observer.coverage(since, time.monotonic_ns(), allowed_gap_s=5.0)
    assert watched["failures"] == [
        "the collector stopped: ValueError: a relay nobody can parse"
    ]
