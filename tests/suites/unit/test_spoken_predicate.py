from importlib import import_module

import pytest

from therapy.speech.spoken_text import spoken_text


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("\u200d", False),
        ("\ufe0f", False),
        ("#", False),
        ("!!!", False),
        (" \n.!?\t", False),
        ("© ™ ↔", False),
        ("\U0001fffd", False),
        ("Hello ©", True),
        ("١", True),
        ("字", True),
        ("é", True),
        ("Ⅳ", True),
    ],
)
def test_speech_requires_a_unicode_letter_or_number(text: str, spoken: bool) -> None:
    predicate = import_module("therapy.speech.spoken_text").has_spoken_words
    assert predicate(text) is spoken


@pytest.mark.parametrize("text", ["🎉🎉!!!", " \n🎉 * .!?\t"])
def test_preserved_punctuation_is_not_spoken(text: str) -> None:
    predicate = import_module("therapy.speech.spoken_text").has_spoken_words
    assert predicate(spoken_text(text)) is False
