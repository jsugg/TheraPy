"""The re-press tests' ramp reader sees every sample between a turn's ends."""

from __future__ import annotations

from array import array
from itertools import chain, repeat
from unittest.mock import Mock

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    MissingLiveAudio,
    ramp_span,
    void_a_lost_block,
)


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


def _gap(kept: int = 8_000, *, stored: bool = False, defect: str | None = None) -> Mock:
    app = Mock(spec=AppHarness)
    app.page = Mock()
    app.sent_on_every_peer.return_value = []
    app.page.requests.return_value = []
    recording = {"id": "A", "session": "one", "pcm": _ramp(0, kept)}
    evidence = {
        "runs": [[1, 4_000], [4_001, 9_000]],
        "holes": [{"at": 4_000, "after": 4_000, "next": 4_001, "lostMs": 22}],
        "gestures": [
            {"type": "arm", "id": "A", "heard": 0, "rampIndex": 0},
            {"type": "release", "id": "A", "heard": 8_000, "rampIndex": 8_000},
        ],
        "kept": [{**recording, "reason": "producer_drop", "disposition": "unsent-partial"}],
        "speechBand": False,
    }
    if defect:
        recording[defect] = _ramp(0, 7_999) if defect == "pcm" else "other"
    app.page.evaluate.side_effect = chain([evidence], repeat([recording] if stored else []))
    return app


@pytest.mark.parametrize(("kept", "stored"), [(4_500, False), (4_500, True), (8_000, False)])
def test_a_release_requires_the_whole_recording_even_when_labelled_partial(kept: int, stored: bool) -> None:
    app = _gap(kept, stored=stored)
    try:
        with pytest.raises(AssertionError, match="RED, not VOID_STIMULUS"):
            void_a_lost_block(app, MissingLiveAudio("one", "A"))
    except pytest.fail.Exception:
        pytest.fail("a missing recording was classified as a microphone gap")


@pytest.mark.parametrize("failure", [
    MissingLiveAudio("two", "A"), MissingLiveAudio("one", "B"), AssertionError("unrelated failure"),
])
def test_a_gap_cannot_excuse_another_failure(failure: Exception) -> None:
    void_a_lost_block(_gap(stored=True), failure)


@pytest.mark.parametrize("defect", ["method", "session", "id", "body", "pending", "rejected"])
def test_a_resource_url_alone_cannot_prove_delivery(defect: str) -> None:
    app = _gap()
    session = "two" if defect == "session" else "one"
    turn = "B" if defect == "id" else "A"
    upload = Mock(
        method="GET" if defect == "method" else "POST",
        url=f"http://localhost/api/sessions/{session}/voice-turns/{turn}?existing=1",
        post_data_buffer=array("h", _ramp(0, 7_999 if defect == "body" else 8_000)).tobytes(),
        existing_response=None if defect == "pending" else Mock(ok=defect != "rejected"),
    )
    app.page.requests.return_value = [upload]
    with pytest.raises(AssertionError, match="the same recording was accepted or saved"):
        void_a_lost_block(app, MissingLiveAudio("one", "A"))


@pytest.mark.parametrize("defect", ["id", "session", "pcm"])
def test_the_saved_copy_must_match_the_recording(defect: str) -> None:
    app = _gap(stored=True, defect=defect)
    with pytest.raises(AssertionError, match="the same recording was accepted or saved"):
        void_a_lost_block(app, MissingLiveAudio("one", "A"))


def test_a_matching_upload_can_finish_after_the_first_observation() -> None:
    app = _gap()
    upload = Mock(
        method="POST", url="http://localhost/api/sessions/one/voice-turns/A",
        post_data_buffer=array("h", _ramp(0, 8_000)).tobytes(), existing_response=Mock(ok=True),
    )
    pending = Mock(existing_response=None, method="POST", url=upload.url, post_data_buffer=upload.post_data_buffer)
    app.page.requests.side_effect = [[pending], [upload]]
    with pytest.raises(pytest.fail.Exception, match="VOID_STIMULUS"):
        void_a_lost_block(app, MissingLiveAudio("one", "A"))
