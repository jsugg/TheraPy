"""The re-press tests' ramp reader sees every sample between a turn's ends."""

from __future__ import annotations

from tests.suites.dom.ramp_microphone import ramp_span


def _ramp(start: int, end: int) -> list[int]:
    return [-(index + 1) for index in range(start, end)]


def test_an_unbroken_ramp_reads_as_unbroken() -> None:
    assert ramp_span([0, 0, *_ramp(10, 20), 0]) == (11, 20, True)


def test_a_zero_insert_between_ramp_samples_breaks_the_span() -> None:
    samples = [*_ramp(0, 160), *([0] * 160), *_ramp(160, 320)]
    assert ramp_span(samples) == (1, 320, False)


def test_a_foreign_positive_sample_inside_the_span_breaks_it() -> None:
    samples = [*_ramp(0, 10), 7, *_ramp(10, 20)]
    assert ramp_span(samples) == (1, 20, False)


def test_a_turn_with_no_ramp_reads_as_broken() -> None:
    assert ramp_span([0, 0, 5]) == (0, 0, False)
