"""Validate evaluation decoder settings without suppressing spoken repetition.

Compression ratio triggers decoder fallback, never transcript deletion. These
settings are an evaluation policy; the live pipeline does not consume them.
"""

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import cast


def _number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def validate_whisper_options(options: Mapping[str, object]) -> dict[str, object]:
    """Merge a candidate arm over the current greedy baseline; reject unsafe options."""
    result: dict[str, object] = {
        "beam_size": 1,
        "best_of": 1,
        "condition_on_previous_text": False,
        "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        "compression_ratio_threshold": 2.4,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
    }
    for key, value in options.items():
        if key not in result:
            raise ValueError(f"unknown decoder option: {key}")
        result[key] = value
    for key in ("beam_size", "best_of"):
        value = result[key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if result["condition_on_previous_text"] is not False:
        raise ValueError("condition_on_previous_text must be False")
    penalty = result["repetition_penalty"]
    if not _number(penalty) or penalty != 1.0:
        raise ValueError("repetition_penalty must be 1.0 to preserve emphasis")
    ngram = result["no_repeat_ngram_size"]
    if type(ngram) is not int or ngram != 0:
        raise ValueError("no_repeat_ngram_size must be 0 to preserve emphasis")
    ratio = result["compression_ratio_threshold"]
    if not _number(ratio) or not isinstance(ratio, (int, float)) or ratio <= 0:
        raise ValueError("compression_ratio_threshold must be finite and positive")
    temperatures = result["temperature"]
    if isinstance(temperatures, (int, float)):
        values: Sequence[object] = (temperatures,)
    elif isinstance(temperatures, (tuple, list)):
        values = cast(Sequence[object], temperatures)
    else:
        raise ValueError("temperature must be a number or a nonempty sequence")
    if not values or any(
        not _number(value) or not isinstance(value, (int, float)) or value < 0
        for value in values
    ):
        raise ValueError("temperature must contain finite nonnegative numbers")
    return result
