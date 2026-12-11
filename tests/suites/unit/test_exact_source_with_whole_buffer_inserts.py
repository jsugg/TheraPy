"""Speech-arm AC-1 exactness: the source, exactly, except whole 10 ms inserts."""

from __future__ import annotations

from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

SPEECH = [((index * 37) % 2000) - 1000 or 1 for index in range(3_000)]
#: Lead silence, speech, an internal pause, speech, a tail.
SOURCE = [0] * 400 + SPEECH + [0] * 500 + SPEECH + [0] * 300


def test_an_exact_capture_is_located_with_no_inserts() -> None:
    reading = locate_with_whole_buffer_inserts([0] * 96 + SOURCE + [0] * 50, SOURCE)
    assert reading == {"location": 96, "inserts": [], "drops": [], "mismatch": None}


def test_one_buffer_of_zeros_mid_speech_is_reported() -> None:
    captured = SOURCE[:3_000] + [0] * 160 + SOURCE[3_000:]
    reading = locate_with_whole_buffer_inserts(captured, SOURCE)
    assert reading["location"] == 0
    assert reading["inserts"] == ["160@3000"]
    assert reading["mismatch"] is None


def test_two_whole_buffers_of_inserted_silence_are_reported_not_failed() -> None:
    captured = SOURCE[:3_000] + [0] * 320 + SOURCE[3_000:]
    reading = locate_with_whole_buffer_inserts(captured, SOURCE)
    assert reading["location"] == 0
    assert reading["inserts"] == ["320@3000"]
    assert reading["mismatch"] is None


def test_three_whole_buffers_of_inserted_silence_are_a_mismatch() -> None:
    captured = SOURCE[:3_000] + [0] * 480 + SOURCE[3_000:]
    reading = locate_with_whole_buffer_inserts(captured, SOURCE)
    assert reading["location"] == -1
    assert reading["mismatch"] == 3_000


def test_one_buffer_inserted_inside_a_pause_is_reported_where_speech_resumes() -> None:
    pause = 400 + 3_000
    captured = SOURCE[: pause + 200] + [0] * 160 + SOURCE[pause + 200 :]
    assert locate_with_whole_buffer_inserts(captured, SOURCE)["inserts"] == [
        f"160@{pause + 500}"
    ]


def test_a_partial_buffer_insert_is_a_mismatch() -> None:
    captured = SOURCE[:3_000] + [0] * 200 + SOURCE[3_000:]
    reading = locate_with_whole_buffer_inserts(captured, SOURCE)
    assert reading["location"] == -1
    assert reading["mismatch"] == 3_000


def test_two_inserted_buffers_followed_by_a_wrong_sample_are_a_mismatch() -> None:
    captured = SOURCE[:3_000] + [0] * 320 + [321] + SOURCE[3_000:]
    reading = locate_with_whole_buffer_inserts(captured, SOURCE)
    assert reading["location"] == -1
    assert reading["mismatch"] == 3_000


def test_dropped_samples_are_a_mismatch() -> None:
    captured = SOURCE[:3_000] + SOURCE[3_050:]
    reading = locate_with_whole_buffer_inserts(captured, SOURCE)
    assert reading["location"] == -1
    assert reading["mismatch"] == 3_000


def test_one_160_sample_drop_mid_stream_is_reported_not_failed() -> None:
    captured = SOURCE[:3_000] + SOURCE[3_160:]

    reading = locate_with_whole_buffer_inserts(captured, SOURCE)

    assert reading["location"] == 0
    assert reading["drops"] == ["drop160@3000"]
    assert reading["mismatch"] is None


def test_a_320_sample_drop_is_a_mismatch() -> None:
    captured = SOURCE[:3_000] + SOURCE[3_320:]

    reading = locate_with_whole_buffer_inserts(captured, SOURCE)

    assert reading["location"] == -1
    assert reading["mismatch"] == 3_000


def test_two_separate_160_sample_drops_are_a_mismatch() -> None:
    captured = SOURCE[:3_000] + SOURCE[3_160:5_000] + SOURCE[5_160:]

    reading = locate_with_whole_buffer_inserts(captured, SOURCE)

    assert reading["location"] == -1
    assert reading["drops"] == ["drop160@3000"]
    assert reading["mismatch"] == 5_000


def test_a_dropped_buffer_with_zeros_substituted_is_a_mismatch() -> None:
    captured = SOURCE[:3_000] + [0] * 160 + SOURCE[3_160:]

    reading = locate_with_whole_buffer_inserts(captured, SOURCE)

    assert reading["location"] == -1
    assert reading["mismatch"] == 3_000


def test_one_drop_and_one_insert_are_independently_reported() -> None:
    captured = SOURCE[:3_000] + SOURCE[3_160:5_000] + [0] * 160 + SOURCE[5_000:]

    reading = locate_with_whole_buffer_inserts(captured, SOURCE)

    assert reading["location"] == 0
    assert reading["drops"] == ["drop160@3000"]
    assert reading["inserts"] == ["160@5000"]
    assert reading["mismatch"] is None


def test_a_truncated_capture_is_a_mismatch() -> None:
    reading = locate_with_whole_buffer_inserts(SOURCE[:-500], SOURCE)
    assert reading["location"] == -1
