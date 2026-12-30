"""The re-press tests' ramp reader sees every sample between a turn's ends."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import ramp_span, void_a_lost_block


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


@pytest.mark.parametrize(("kept", "stored"), [(4_500, False), (4_500, True), (8_000, False)])
def test_a_release_requires_the_whole_recording_even_when_labelled_partial(kept: int, stored: bool) -> None:
    app = Mock(spec=AppHarness)
    app.page = Mock()
    app.sent_on_every_peer.return_value = []
    app.page.evaluate.return_value = {
        "runs": [[1, 4_000], [4_001, 9_000]],
        "holes": [{"at": 4_000, "after": 4_000, "next": 4_001, "lostMs": 22}],
        "gestures": [
            {"type": "arm", "id": "A", "heard": 0, "rampIndex": 0},
            {"type": "release", "id": "A", "heard": 8_000, "rampIndex": 8_000},
        ],
        "kept": [{"id": "A", "reason": "producer_drop", "disposition": "unsent-partial", "pcm": _ramp(0, kept)}],
        "speechBand": False, "held": ["A"] if stored else [], "posted": [],
    }
    try:
        with pytest.raises(AssertionError, match="RED, not VOID_STIMULUS"):
            void_a_lost_block(app, AssertionError("missing recording"))
    except pytest.fail.Exception:
        pytest.fail("a missing recording was classified as a microphone gap")
