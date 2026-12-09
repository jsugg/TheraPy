"""The inference scheduler's settings (SW2 R3, D8): read and checked at startup.

W, W_dep, each suspect time S and the slot count come from `THERAPY_INFERENCE_*`;
a value out of contract stops the service before it serves, as a bad hang bound
does. A suspect time defaults to the design's (D4: TTS 20 s, a decode 20 s + 2 s
per audio second) and to the same fraction of its hang bound H for prepare and
recall; it never reaches H, so a hung call is suspect before it is judged hung.
"""

from __future__ import annotations

import math

import pytest

#: Spelled here rather than imported from what they configure.
_SLOTS = "THERAPY_INFERENCE_SLOTS"
_WAIT_LIVE = "THERAPY_INFERENCE_WAIT_LIVE_S"
_WAIT_DEPARTING = "THERAPY_INFERENCE_WAIT_DEPARTING_S"
_SUSPECT_SYNTHESIS = "THERAPY_INFERENCE_SUSPECT_SYNTHESIS_S"
_SUSPECT_PREPARE = "THERAPY_INFERENCE_SUSPECT_PREPARE_S"
_SUSPECT_RECALL = "THERAPY_INFERENCE_SUSPECT_RECALL_S"
_SUSPECT_DECODE = "THERAPY_INFERENCE_SUSPECT_DECODE_S"
_SUSPECT_DECODE_PER_AUDIO = "THERAPY_INFERENCE_SUSPECT_DECODE_PER_AUDIO_S"
#: The design's suspect fraction of a hang bound: TTS S 20 s of H 45 s.
_SUSPECT_FRACTION = 20.0 / 45.0


def test_the_defaults_are_the_designs() -> None:
    from therapy.inference.service import HangSettings, ScheduleSettings

    settings = ScheduleSettings.from_env(HangSettings(), {})

    assert settings.slots == 1
    assert settings.live_wait_s == 6.0
    assert settings.departing_wait_s == 20.0
    assert settings.suspect_synthesis_s == 20.0
    assert settings.decode_suspect_s(3.0) == 26.0
    assert math.isclose(settings.suspect_prepare_s, 15.0 * _SUSPECT_FRACTION), (
        settings.suspect_prepare_s
    )
    assert math.isclose(settings.suspect_recall_s, 30.0 * _SUSPECT_FRACTION), (
        settings.suspect_recall_s
    )


def test_a_lowered_hang_bound_lowers_its_suspect_time_and_a_raised_one_keeps_it() -> (
    None
):
    from therapy.inference.service import HangSettings, ScheduleSettings

    hang = HangSettings(
        synthesis_s=0.5,
        prepare_s=60.0,
        recall_s=3.0,
        decode_s=90.0,
        decode_per_audio_s=1.0,
    )

    settings = ScheduleSettings.from_env(hang, {})

    assert math.isclose(settings.suspect_synthesis_s, 0.5 * _SUSPECT_FRACTION), (
        settings.suspect_synthesis_s
    )
    assert math.isclose(settings.suspect_prepare_s, 15.0 * _SUSPECT_FRACTION), (
        settings.suspect_prepare_s
    )
    assert math.isclose(settings.suspect_recall_s, 3.0 * _SUSPECT_FRACTION), (
        settings.suspect_recall_s
    )
    assert settings.suspect_decode_s == 20.0
    assert settings.suspect_decode_per_audio_s == 0.5


def test_each_setting_is_read_from_its_environment_variable() -> None:
    from therapy.inference.service import HangSettings, ScheduleSettings

    settings = ScheduleSettings.from_env(
        HangSettings(),
        {
            _SLOTS: "2",
            _WAIT_LIVE: "4.5",
            _WAIT_DEPARTING: "30",
            _SUSPECT_SYNTHESIS: "12",
            _SUSPECT_PREPARE: "3",
            _SUSPECT_RECALL: "9",
            _SUSPECT_DECODE: "15",
            _SUSPECT_DECODE_PER_AUDIO: "1.5",
        },
    )

    assert (
        settings.slots,
        settings.live_wait_s,
        settings.departing_wait_s,
        settings.suspect_synthesis_s,
        settings.suspect_prepare_s,
        settings.suspect_recall_s,
        settings.decode_suspect_s(2.0),
    ) == (2, 4.5, 30.0, 12.0, 3.0, 9.0, 18.0)


@pytest.mark.parametrize(
    "environ",
    [
        {_SLOTS: "0"},
        {_SLOTS: "1.5"},
        {_SLOTS: "two"},
        {_WAIT_LIVE: "0"},
        {_WAIT_LIVE: "-1"},
        {_WAIT_LIVE: "nan"},
        {_WAIT_DEPARTING: "inf"},
        {_WAIT_DEPARTING: "soon"},
        {_SUSPECT_SYNTHESIS: "0"},
        {_SUSPECT_SYNTHESIS: "45"},
        {_SUSPECT_PREPARE: "16"},
        {_SUSPECT_RECALL: "-3"},
        {_SUSPECT_DECODE: "45"},
        {_SUSPECT_DECODE_PER_AUDIO: "4.5"},
        {_SUSPECT_DECODE_PER_AUDIO: "-1"},
    ],
    ids=[
        "no-slot",
        "fractional-slots",
        "worded-slots",
        "zero-wait",
        "negative-wait",
        "nan-wait",
        "infinite-departing-wait",
        "worded-departing-wait",
        "zero-suspect",
        "suspect-at-its-hang-bound",
        "suspect-past-its-hang-bound",
        "negative-suspect",
        "decode-suspect-at-its-hang-bound",
        "decode-suspect-per-audio-past-its-hang-bound",
        "negative-decode-suspect-per-audio",
    ],
)
def test_a_setting_out_of_contract_stops_the_service_before_it_serves(
    environ: dict[str, str],
) -> None:
    from therapy.inference.service import HangSettings, ScheduleSettings

    with pytest.raises(ValueError, match="THERAPY_INFERENCE_|inference"):
        ScheduleSettings.from_env(HangSettings(), environ)
