"""Evidence from a missing witness is not evidence of what stopped it."""

from pathlib import Path
from typing import Literal

import pytest

from therapy.observability import stalls


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        ("inference", "inference_heartbeat_gap"),
        ("guest", "guest_heartbeat_unavailable"),
        ("relay", "relay_gap_guest_advancing"),
        ("witness", "confirmed_host_vm_stall"),
        ("replacement", "unknown"),
    ],
)
def test_evidence_says_only_what_each_observer_saw(
    phase: Literal["inference", "guest", "relay", "witness", "replacement"],
    expected: str,
) -> None:
    from therapy.observability.stall_evidence import (
        GuestPulse,
        HostReading,
        HostSchedulingWindow,
        LoopPulse,
        classify_stall,
    )

    previous = GuestPulse(
        (6, 19), 8, 10_000_000_000,
        {"inference": LoopPulse((7, 20), 9_900_000_000, (10, 20)),
         "server": LoopPulse((8, 21), 9_950_000_000, None)},
        {0: 0, 1: 14, 2: 8}, (4, 1_000),
    )
    later = GuestPulse(
        (6, 19), 12, 11_000_000_000,
        {"inference": LoopPulse(
            (7, 99) if phase == "replacement" else (7, 20),
            9_900_000_000 if phase == "inference" else 10_950_000_000,
            (20, 100)),
         "server": LoopPulse((8, 21), 10_970_000_000, None)},
        {0: 0, 1: 13, 3: 2}, (5, 1_250),
    )
    if phase in {"guest", "witness"}:
        received = previous
    else:
        received = later
    # Independent clocks deliberately have different epochs.
    host_before = HostReading(40_000_000_000, previous)
    host_after = HostReading(
        43_000_000_000 if phase in {"guest", "relay", "witness"} else 41_000_000_000,
        received,
    )
    witness = HostSchedulingWindow(39_000_000_000, 44_000_000_000) if phase == "witness" else None
    evidence = classify_stall(host_before, host_after, expected_ns=750_000_000, witness=witness)
    assert evidence.label == expected
    if phase in {"guest", "witness"}:
        assert evidence.guest_heartbeat_unavailable_ms == 3_000
        assert evidence.guest_watchdog_gap_ms is None
        assert evidence.steal_ticks is None
    else:
        assert evidence.guest_watchdog_gap_ms == 1_000
        assert evidence.steal_ticks == {0: 0, 1: None, 2: None, 3: None}
        assert evidence.throttle_delta == (1, 250)
        assert evidence.inference_scheduler_delta == (
            None if phase == "replacement" else (10, 80)
        )
        if phase == "inference":
            assert evidence.inference_heartbeat_age_ms == 1_100


def test_guest_relay_preserves_sequence_identity_and_unknown_counters(tmp_path: Path) -> None:
    from therapy.observability.stall_evidence import (
        GuestPulse,
        LoopPulse,
        parse_steal,
        read_guest_pulse,
        write_guest_pulse,
    )

    steal = parse_steal(
        "cpu 1 2 3 4 5 6 7 8\n"
        "cpu0 1 2 3 4 5 6 7 0\n"
        "cpu1 1 2 3 4 5 6 7\n"
        "cpu2 1 2 3 4 5 6 7 -4\n"
        "cpu4 1 2 3 4 5 6 7 30\n"
    )
    assert steal == {0: 0, 1: None, 2: None, 4: 30}
    pulse = GuestPulse((6, 19), 9, 32, {"inference": LoopPulse((7, 20), 30, None)}, steal, None)
    path = tmp_path / "pulse.json"
    assert read_guest_pulse(path) is None
    write_guest_pulse(path, pulse)
    assert read_guest_pulse(path) == pulse
    path.write_text('{"identity":[true,12],"sequence":7}', encoding="utf-8")
    assert read_guest_pulse(path) is None


def test_host_pairs_only_samples_about_the_probed_inference_process() -> None:
    from tests.utils.r2_evidence import probe_evidence
    from therapy.observability.stall_evidence import GuestPulse, HostReading, LoopPulse

    def pulse(seq: int, guest_ns: int) -> GuestPulse:
        return GuestPulse(
            (6, 19), seq, guest_ns, {"inference": LoopPulse((7, 20), 100, (10, 20))},
            {0: 0}, (0, 0),
        )

    readings = [HostReading(10_100, pulse(1, 100)), HostReading(12_100, pulse(2, 2_100))]
    misses: list[dict[str, object]] = [
        {"event.name": "inference.unresponsive", "pid": 7, "probe_end_ns": 2_100, "probe_ms": 0.002},
        {"event.name": "inference.unresponsive", "pid": 4, "probe_end_ns": 2_100, "probe_ms": 0.002},
    ]
    matching, unrelated = probe_evidence(misses, readings, expected_ns=500)
    assert matching["pid"] == 7
    assert matching["label"] == "inference_heartbeat_gap"
    assert matching["steal_ticks"] == {0: 0}
    assert unrelated == {"label": "unknown", "pid": 4}


def test_local_counter_reset_is_not_read_as_negative_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watcher = stalls._StallWatcher(  # pyright: ignore[reportPrivateUsage]
        loop_thread_id=1, loop_native_id=2, threshold_s=1, poll_s=1, on_stall=lambda _: None
    )
    monkeypatch.setattr(watcher, "_entry_schedstat", (10.0, 30.0))
    monkeypatch.setattr(watcher, "_entry_throttle", (4, 150.0))
    def reset(_pid: int) -> tuple[float, float]:
        return (11.0, 5.0)

    monkeypatch.setattr(stalls, "read_schedstat", reset)
    monkeypatch.setattr(stalls, "read_cpu_throttle", lambda: (1, 150.0))
    assert watcher._schedstat_delta() == (None, None, None)  # pyright: ignore[reportPrivateUsage]
    assert watcher._throttle_delta() == (None, None)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("relay_vanishes", [False, True])
def test_post_probe_relay_gap_is_not_attributed_to_an_earlier_miss(
    relay_vanishes: bool,
) -> None:
    from tests.utils.r2_evidence import probe_evidence
    from therapy.observability.stall_evidence import GuestPulse, HostReading, LoopPulse

    pulse = GuestPulse(
        (1, 10), 1, 5_000_000_000, {"inference": LoopPulse((7, 20), 5_000_000_000, None)},
        None, None,
    )
    miss: dict[str, object] = {
        "event.name": "inference.unresponsive", "pid": 7,
        "probe_end_ns": 7_000_000_000, "probe_ms": 2_000,
    }
    in_window = [HostReading(30_000_000_000, pulse), HostReading(32_000_000_000, pulse)]
    later_gap = HostReading(92_000_000_000, None if relay_vanishes else pulse)
    baseline = probe_evidence([miss], in_window, expected_ns=500_000_000)
    assert baseline[0]["guest_heartbeat_unavailable_ms"] == 2_000
    assert probe_evidence([miss], [*in_window, later_gap], expected_ns=500_000_000) == baseline


def test_unreadable_relay_does_not_prove_unavailable_heartbeat(tmp_path: Path) -> None:
    from therapy.observability.stall_evidence import (
        GuestPulse,
        HostReading,
        classify_stall,
        read_guest_pulse,
        write_guest_pulse,
    )

    path = tmp_path / "relay.json"
    write_guest_pulse(path, GuestPulse((1, 10), 1, 5_000, {}, None, None))
    before = HostReading(20_000, read_guest_pulse(path))
    assert before.guest is not None
    path.write_text('{"incomplete":', encoding="utf-8")
    after = HostReading(40_000, read_guest_pulse(path))
    result = classify_stall(before, after, expected_ns=500)
    assert result.label == "unknown"
    assert result.guest_heartbeat_unavailable_ms is None


@pytest.mark.parametrize("unreadable", [False, True], ids=["continuous", "unreadable-gap"])
def test_r2_relay_unavailability_requires_continuous_readability(unreadable: bool) -> None:
    from tests.utils.r2_evidence import probe_evidence, r2_findings
    from therapy.observability.stall_evidence import GuestPulse, HostReading, LoopPulse

    pulse = GuestPulse((6, 19), 1, 100, {"inference": LoopPulse((7, 20), 100, None)}, None, None)
    readings = [HostReading(10_100, pulse)]
    if unreadable:
        readings.append(HostReading(10_800, None))
    readings.append(HostReading(12_100, pulse))
    miss: dict[str, object] = {
        "event.name": "inference.unresponsive", "pid": 7, "probe_end_ns": 2_100,
        "monotonic_ns": 2_100, "probe_ms": 0.002,
    }
    findings = r2_findings([miss], evidence=probe_evidence([miss], readings, expected_ns=500))
    [evidence] = findings.evidence
    expected = "unknown" if unreadable else "guest_heartbeat_unavailable"
    assert evidence["label"] == expected, "unreadable relay was bridged as unchanged"
    assert findings.misses == [miss]
    assert not findings.clear


@pytest.mark.parametrize(
    ("received", "has_endpoint", "label"),
    [
        pytest.param(12_600, True, "relay_gap_guest_advancing", id="at-host-cutoff"),
        pytest.param(12_601, True, "unknown", id="past-host-cutoff"),
        pytest.param(12_600, False, "unknown", id="report-clock-only"),
    ],
)
def test_r2_changed_sample_must_arrive_inside_the_host_cutoff(
    received: int, has_endpoint: bool, label: str,
) -> None:
    from tests.utils.r2_evidence import probe_evidence, r2_findings
    from therapy.observability.stall_evidence import GuestPulse, HostReading, LoopPulse

    def pulse(sequence: int, observed: int) -> GuestPulse:
        return GuestPulse(
            (6, 19), sequence, observed,
            {"inference": LoopPulse((7, 20), observed, None)}, None, None,
        )

    # The guest endpoint is 2100; the paired host epoch is 10000 ns later.
    # Add only the shared 500 ns sampling allowance on either clock.
    readings = [HostReading(10_100, pulse(1, 100)), HostReading(received, pulse(5, 2_100))]
    miss: dict[str, object] = {
        "event.name": "inference.unresponsive", "pid": 7, "monotonic_ns": 2_100, "probe_ms": 0.002,
    }
    if has_endpoint:
        miss["probe_end_ns"] = 2_100
    findings = r2_findings([miss], evidence=probe_evidence([miss], readings, expected_ns=500))
    [evidence] = findings.evidence
    assert evidence["label"] == label, "report-only evidence or a late changed relay entered the probe"
    assert findings.misses == [miss]
    assert not findings.clear


@pytest.mark.parametrize(
    "label",
    ["unknown", "inference_heartbeat_gap", "guest_heartbeat_unavailable",
     "relay_gap_guest_advancing", "confirmed_host_vm_stall"],
)
def test_r2_never_excuses_any_unresponsive_event(label: str) -> None:
    from tests.utils.r2_evidence import r2_findings

    records: list[dict[str, object]] = [
        {"event.name": "inference.wedged", "outcome": "replaced"},
        {"event.name": "inference.unresponsive", "outcome": "missed"},
        {"event.name": "inference.unresponsive", "outcome": "recovered"},
    ]
    findings = r2_findings(records, evidence=[{"label": label}])
    assert findings.misses == records[1:]
    assert findings.evidence == [{"label": label}]
    assert not findings.clear
    assert r2_findings(records[:1], evidence=[{"label": label}]).clear


@pytest.mark.parametrize("unreadable", [False, True], ids=["continuous", "read-gap"])
def test_r2_rejected_late_samples_cannot_reopen_the_probe_window(unreadable: bool) -> None:
    """The first host anchor closes at 12600, regardless of later publications."""
    from tests.utils.r2_evidence import probe_evidence, r2_findings
    from therapy.observability.stall_evidence import GuestPulse, HostReading, LoopPulse

    def pulse(sequence: int, observed: int) -> GuestPulse:
        return GuestPulse(
            (6, 19), sequence, observed,
            {"inference": LoopPulse((7, 20), observed, None)}, None, None,
        )

    readings = [HostReading(10_100, pulse(1, 100))]
    if unreadable:
        readings.append(HostReading(10_800, None))
    readings.extend([HostReading(13_000, pulse(5, 2_000)), HostReading(13_550, pulse(6, 2_100))])
    miss: dict[str, object] = {
        "event.name": "inference.unresponsive", "pid": 7,
        "probe_end_ns": 2_100, "probe_ms": 0.002,
    }
    findings = r2_findings([miss], evidence=probe_evidence([miss], readings, expected_ns=500))
    print(f"R2_CLOSED_WINDOW unreadable={unreadable} cutoff=12600 reads=13000,13550 evidence={findings.evidence}")
    assert findings.evidence == [{"label": "unknown", "pid": 7}], "late publications reopened the probe window"
    assert findings.misses == [miss]
    assert not findings.clear
