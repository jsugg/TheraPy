"""The AC-1 oracle (spec Decisions 2026-10-09/27 and 2026-10-29)."""

from __future__ import annotations

from typing import cast

import pytest

from tests.utils.ramp_clips import mstp_startup_extension, startup_oracle

A, B_OFFSET, B = 16_000, 20_000, 8_064


def _ramp(start: int, end: int) -> list[int]:
    return [-(index + 1) for index in range(start, end)]


def _run(*a_pieces: list[int], b: list[int] | None = None) -> list[int]:
    run = [0] * 288
    for piece in a_pieces:
        run += piece
    run += [0] * 1_600
    run += _ramp(B_OFFSET, B_OFFSET + B) if b is None else b
    return run + [0] * 500


def _failed(reading: dict[str, object]) -> list[str]:
    conjuncts = cast("dict[str, bool]", reading["conjuncts"])
    return [name for name, ok in conjuncts.items() if not ok]


def test_an_exact_recording_passes() -> None:
    assert startup_oracle(_run(_ramp(0, A)), A, B_OFFSET, B)["passed"] is True


def test_a_prefix_lost_inside_the_startup_window_passes() -> None:
    reading = startup_oracle(_run(_ramp(384, A)), A, B_OFFSET, B)
    assert reading["passed"] is True
    assert reading["prefix_lost"] == 384


def test_a_prefix_lost_beyond_the_startup_window_fails_on_the_prefix() -> None:
    reading = startup_oracle(
        _run(_ramp(900, A)), A, B_OFFSET, B, startup_extension_samples=0
    )
    assert _failed(reading) == ["prefix_within_startup"]


def test_a_prefix_inside_the_extended_startup_window_passes() -> None:
    reading = startup_oracle(
        _run(_ramp(900, A)), A, B_OFFSET, B, startup_extension_samples=200
    )

    assert reading["passed"] is True
    assert reading["base_window_samples"] == 800
    assert reading["startup_extension_samples"] == 200
    assert reading["window_samples"] == 1_000


def test_a_prefix_beyond_the_extended_startup_window_fails() -> None:
    reading = startup_oracle(
        _run(_ramp(1_100, A)), A, B_OFFSET, B, startup_extension_samples=200
    )

    assert _failed(reading) == ["prefix_within_startup"]


def test_a_negative_startup_extension_is_rejected() -> None:
    with pytest.raises(
        ValueError, match="startup_extension_samples must be non-negative"
    ):
        startup_oracle(
            _run(_ramp(0, A)),
            A,
            B_OFFSET,
            B,
            startup_extension_samples=-1,
        )


def test_an_extension_only_changes_the_prefix_judgement() -> None:
    run = _run(
        _ramp(900, 2_000),
        [0] * 200,
        _ramp(2_000, 5_000),
        _ramp(5_100, A),
    )

    base = startup_oracle(run, A, B_OFFSET, B, startup_extension_samples=0)
    extended = startup_oracle(run, A, B_OFFSET, B, startup_extension_samples=2_000)

    for key in ("bad_inserts", "reported_inserts", "dropped", "reported_drops"):
        assert extended[key] == base[key]
    base_conjuncts = cast("dict[str, bool]", base["conjuncts"])
    extended_conjuncts = cast("dict[str, bool]", extended["conjuncts"])
    assert base_conjuncts["prefix_within_startup"] is False
    assert extended_conjuncts["prefix_within_startup"] is True
    assert {
        key: value
        for key, value in extended_conjuncts.items()
        if key != "prefix_within_startup"
    } == {
        key: value
        for key, value in base_conjuncts.items()
        if key != "prefix_within_startup"
    }


def _extension_event(construction_ms: object = 61.2) -> dict[str, object]:
    return {
        "ordinal": 14,
        "kind": "source-created",
        "performanceNow": 1_387.8,
        "sourceId": "source-2",
        "trackIds": ["track-1"],
        "constructionMs": construction_ms,
    }


def _extension_run(
    *,
    source_ids: object = None,
    dropped_at_start: object = 0,
    first_timestamp_us: object = 1_766_101_098_053,
    source_timestamps_us: object = None,
) -> dict[str, object]:
    return {
        "id": "run-1",
        "sourceIdsAtStart": ["source-2"] if source_ids is None else source_ids,
        "samples": 30_880,
        "startReport": {
            "droppedAtStart": dropped_at_start,
            "firstRecord": {
                "mappedEndUs": 1_793_644_061_912_681,
                "timestampUs": first_timestamp_us,
            },
            "sourceFirstTimestampsUs": (
                [1_766_101_098_053, 1_766_101_107_327]
                if source_timestamps_us is None
                else source_timestamps_us
            ),
            "startAt": 1_793_644_061_907.7,
        },
    }


def test_mstp_startup_extension_grants_the_measured_constructor_time() -> None:
    extension = mstp_startup_extension([_extension_event()], _extension_run())

    assert extension == {
        "samples": 980,
        "construction_ms": 61.2,
        "source_id": "source-2",
        "reason": "granted",
    }


@pytest.mark.parametrize("source_ids", [[], ["source-1", "source-2"], [7]])
def test_mstp_startup_extension_requires_exactly_one_named_source(
    source_ids: object,
) -> None:
    extension = mstp_startup_extension(
        [_extension_event()], _extension_run(source_ids=source_ids)
    )

    assert extension["samples"] == 0
    assert extension["reason"] == "run_does_not_name_exactly_one_source_at_start"


def test_mstp_startup_extension_requires_the_source_creation_event() -> None:
    extension = mstp_startup_extension([], _extension_run())

    assert extension["samples"] == 0
    assert extension["reason"] == "source_created_event_missing"


@pytest.mark.parametrize("construction_ms", [None, -0.1, float("inf"), True, "61.2"])
def test_mstp_startup_extension_requires_a_finite_nonnegative_duration(
    construction_ms: object,
) -> None:
    extension = mstp_startup_extension(
        [_extension_event(construction_ms)], _extension_run()
    )

    assert extension["samples"] == 0
    assert extension["reason"] == "construction_ms_invalid"


def test_mstp_startup_extension_requires_no_worker_start_drop() -> None:
    extension = mstp_startup_extension(
        [_extension_event()], _extension_run(dropped_at_start=1)
    )

    assert extension["samples"] == 0
    assert extension["reason"] == "worker_dropped_at_start"


def test_mstp_startup_extension_requires_the_first_source_frame() -> None:
    extension = mstp_startup_extension(
        [_extension_event()],
        _extension_run(source_timestamps_us=[1_766_101_098_054]),
    )

    assert extension["samples"] == 0
    assert extension["reason"] == "first_record_is_not_source_first_frame"


def test_a_whole_buffer_inserted_at_startup_passes() -> None:
    run = _run(_ramp(0, 640), [0] * 160, _ramp(640, A))
    assert startup_oracle(run, A, B_OFFSET, B)["passed"] is True


def test_one_buffer_inserted_after_the_startup_window_is_reported_not_failed() -> None:
    run = _run(_ramp(0, 13_184), [0] * 160, _ramp(13_184, A))
    reading = startup_oracle(run, A, B_OFFSET, B)
    assert reading["passed"] is True
    assert reading["reported_inserts"] == ["160@13184"]


def test_two_whole_buffers_of_inserted_silence_are_reported_not_failed() -> None:
    run = _run(_ramp(0, 13_184), [0] * 320, _ramp(13_184, A))
    reading = startup_oracle(run, A, B_OFFSET, B)
    assert reading["passed"] is True
    assert reading["reported_inserts"] == ["320@13184"]


def test_three_whole_buffers_of_inserted_silence_fail_on_the_insert() -> None:
    run = _run(_ramp(0, 13_184), [0] * 480, _ramp(13_184, A))
    assert _failed(startup_oracle(run, A, B_OFFSET, B)) == ["inserts_whole_buffers"]


def test_a_partial_buffer_insert_fails_on_the_insert() -> None:
    run = _run(_ramp(0, 300), [0] * 200, _ramp(300, A))
    assert _failed(startup_oracle(run, A, B_OFFSET, B)) == ["inserts_whole_buffers"]


def test_two_inserted_buffers_followed_by_a_wrong_sample_fail() -> None:
    run = _run(
        _ramp(0, 13_184),
        [0] * 320,
        [-(14_000 + 1)],
        _ramp(13_184, A),
    )
    assert startup_oracle(run, A, B_OFFSET, B)["passed"] is False


def test_one_buffer_inserted_inside_b_is_reported_not_failed() -> None:
    b = (
        _ramp(B_OFFSET, B_OFFSET + 1_248)
        + [0] * 160
        + _ramp(B_OFFSET + 1_248, B_OFFSET + B)
    )
    reading = startup_oracle(_run(_ramp(0, A), b=b), A, B_OFFSET, B)
    assert reading["passed"] is True
    assert reading["reported_inserts"] == [f"160@{B_OFFSET + 1_248}"]


def test_one_buffer_dropped_mid_stream_is_reported_not_failed() -> None:
    run = _run(_ramp(0, 5_000), _ramp(5_160, A))

    reading = startup_oracle(run, A, B_OFFSET, B)

    assert reading["passed"] is True
    assert reading["reported_drops"] == ["160@5000"]


def test_one_buffer_dropped_inside_b_is_reported_not_failed() -> None:
    b = _ramp(B_OFFSET, B_OFFSET + 1_248) + _ramp(B_OFFSET + 1_408, B_OFFSET + B)

    reading = startup_oracle(_run(_ramp(0, A), b=b), A, B_OFFSET, B)

    assert reading["passed"] is True
    assert reading["reported_drops"] == [f"160@{B_OFFSET + 1_248}"]


def test_a_320_sample_drop_fails() -> None:
    run = _run(_ramp(0, 5_000), _ramp(5_320, A))

    reading = startup_oracle(run, A, B_OFFSET, B)

    assert reading["passed"] is False
    assert reading["reported_drops"] == []


def test_two_separate_160_sample_drops_fail() -> None:
    run = _run(
        _ramp(0, 5_000),
        _ramp(5_160, 9_000),
        _ramp(9_160, A),
    )

    reading = startup_oracle(run, A, B_OFFSET, B)

    assert reading["passed"] is False
    assert reading["reported_drops"] == ["160@5000"]
    assert reading["dropped"] == ["9000->9160"]


def test_one_drop_in_a_and_one_drop_in_b_fail_the_shared_limit() -> None:
    b = _ramp(B_OFFSET, B_OFFSET + 1_248) + _ramp(B_OFFSET + 1_408, B_OFFSET + B)
    run = _run(_ramp(0, 5_000), _ramp(5_160, A), b=b)

    reading = startup_oracle(run, A, B_OFFSET, B)

    assert reading["passed"] is False
    assert reading["reported_drops"] == ["160@5000"]


def test_a_dropped_buffer_with_zeros_substituted_fails_as_an_alteration() -> None:
    run = _run(_ramp(0, 5_000), [0] * 160, _ramp(5_160, A))

    reading = startup_oracle(run, A, B_OFFSET, B)

    assert reading["passed"] is False
    assert reading["reported_drops"] == []


def test_a_drop_inside_the_startup_window_is_not_reportable() -> None:
    run = _run(_ramp(0, 640), _ramp(800, A))

    reading = startup_oracle(run, A, B_OFFSET, B)

    assert reading["passed"] is False
    assert reading["reported_drops"] == []


def test_one_drop_and_one_insert_are_independently_reported() -> None:
    run = _run(
        _ramp(0, 5_000),
        _ramp(5_160, 9_000),
        [0] * 160,
        _ramp(9_000, A),
    )

    reading = startup_oracle(run, A, B_OFFSET, B)

    assert reading["passed"] is True
    assert reading["reported_drops"] == ["160@5000"]
    assert reading["reported_inserts"] == ["160@9000"]


def test_samples_dropped_inside_b_fail_on_b() -> None:
    b = (
        _ramp(B_OFFSET, B_OFFSET + 1_248)
        + [0] * 160
        + _ramp(B_OFFSET + 1_300, B_OFFSET + B)
    )
    assert _failed(startup_oracle(_run(_ramp(0, A), b=b), A, B_OFFSET, B)) == [
        "b_exact_with_reported_inserts"
    ]


def test_dropped_samples_inside_a_fail_on_the_drop() -> None:
    run = _run(_ramp(0, 5_000), _ramp(5_100, A))
    assert _failed(startup_oracle(run, A, B_OFFSET, B)) == ["nothing_dropped_in_a"]


def test_a_truncated_a_fails_on_its_end() -> None:
    run = _run(_ramp(0, A - 64))
    assert _failed(startup_oracle(run, A, B_OFFSET, B)) == ["a_reaches_its_end"]


def test_a_broken_b_fails_on_b() -> None:
    run = _run(_ramp(0, A), b=_ramp(B_OFFSET, B_OFFSET + B - 1))
    assert _failed(startup_oracle(run, A, B_OFFSET, B)) == [
        "b_exact_with_reported_inserts"
    ]
