import pytest

from therapy.speech.spoken_text import has_spoken_words, spoken_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Plain café 中文 123 → text.", "Plain café 中文 123 → text."),
        ("Hello 🌞!", "Hello!"),
        ("A 👨‍👩‍👧‍👦 family.", "A family."),
        ("Well done 👍🏽 today.", "Well done today."),
        ("Visit 🇵🇹 now.", "Visit now."),
        ("Step 1️⃣ next.", "Step 1 next."),
        ("Item #️⃣ next.", "Item # next."),
        ("*️⃣", ""),
        ("*word*", "word"),
        ("**word**", "word"),
        ("* bullet\n* another", " bullet\n another"),
        ("3 * 4", "3 4"),
        ("*", ""),
        ("one 🌞 two", "one two"),
        ("Good 🌞.", "Good."),
        ("Good 🌞 , 🌞 ! 🌞 ? 🌞 ; 🌞 :", "Good,!?;:"),
        ("🎉🎉", ""),
        ("🎉🎉!!!", "!!!"),
        (" \n🎉 * .!?\t", " \n.!?\t"),
        ("© ™ →", "© ™ →"),
        ("heart ♥︎ and ❤️", "heart and"),
        (
            "flag 🏴\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f end",
            "flag end",
        ),
        (
            "Use _italics_ `code` https://example.test/a?b=1",
            "Use _italics_ code https://example.test/a?b=1",
        ),
        ("Hello !\nKeep\tthis.", "Hello !\nKeep\tthis."),
        ("a\u200db → c", "ab → c"),
        ("1  #  23", "1  #  23"),
        ("Good *morning* 🌞! **Ready**?", "Good morning! Ready?"),
    ],
)
def test_spoken_text(text: str, expected: str) -> None:
    assert spoken_text(text) == expected
    assert spoken_text(spoken_text(text)) == expected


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
    assert has_spoken_words(text) is spoken


@pytest.mark.parametrize("text", ["🎉🎉!!!", " \n🎉 * .!?\t"])
def test_preserved_punctuation_is_not_spoken(text: str) -> None:
    assert has_spoken_words(spoken_text(text)) is False
