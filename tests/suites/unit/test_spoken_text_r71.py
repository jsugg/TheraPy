import gc
from time import thread_time

import pytest

from therapy.speech.spoken_text import spoken_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("🎉\u200d", ""),
        ("🏽\ufe0f", ""),
        ("🏽\ufe0e", ""),
        ("🇪\ufe0e", ""),
        ("🎉\u200d\U000e007f", ""),
        ("\ufe0f", ""),
        ("\u200d", ""),
        ("\U000e0067", ""),
        ("\U000e0001", ""),
        ("🇪", ""),
        ("🇪🇸🇵", ""),
        ("ک\u200dتاب", "کتاب"),
        ("字\U000e0100", "字"),
        ("a\ufe0e", "a"),
        ("a\ufe0f", "a"),
        ("1\ufe0e", "1"),
        ("#\ufe0e", "#"),
        (
            "Copyright © 2026, ®, ACME™ and left ↔ right.",
            "Copyright © 2026, ®, ACME™ and left ↔ right.",
        ),
        ("©︎ ®︎ ™︎ ↔︎", "© ® ™ ↔"),
        ("©️ ®️ ™️ ↔️", "© ® ™ ↔"),
        ("#️⃣", "#"),
        ("#", "#"),
        ("...", "..."),
        ("1⃣ #⃣ *⃣", "1 #"),
        ("中文 🌞 ，好 🌞 。", "中文，好。"),
        ("نعم 🌞 ؟", "نعم؟"),
        ("Olá  !", "Olá  !"),
        ("A  🌞  B", "A B"),
        ("A  B", "A  B"),
        ("A 🌞 …", "A…"),
        ("A 🌞 ？！", "A？！"),
        ("A 🌞 ،B", "A،B"),
        ("A 🌞 )", "A)"),
        ("A 🌞 ¿B? A 🌞 ¡B!", "A ¿B? A ¡B!"),
        ("A\t🌞\t! B\n🌞\n.", "A\t\t! B\n\n."),
        ("x\U0001fffdx", "xx"),
    ],
)
def test_reviewer_filter_inputs(text: str, expected: str) -> None:
    assert spoken_text(text) == expected
    assert spoken_text(spoken_text(text)) == expected


@pytest.mark.parametrize("base", list("☝⛹✌✍🏋🏌🕴🕵🖐"))
@pytest.mark.parametrize("modifier", list("🏻🏼🏽🏾🏿"))
def test_text_default_modifier_sequences_are_emoji(base: str, modifier: str) -> None:
    assert spoken_text(base) == ""
    assert spoken_text(base + modifier) == ""
    assert spoken_text("a" + base + modifier + "b") == "ab"


@pytest.mark.parametrize("marks", ["👩🏽‍🚀", "*"])
def test_mark_runs_scale_linearly(marks: str) -> None:
    def elapsed_growth() -> tuple[float, float, float]:
        values = marks * 500, marks * 4000, marks * 32000
        for value in values:
            spoken_text(value)
        repetitions = (262, 32, 4)
        samples: list[list[float]] = [[], [], []]
        for _ in range(7):
            cpu = [0.0, 0.0, 0.0]
            enabled = gc.isenabled()
            gc.disable()
            try:
                # Compare sizes within the same CPU window under contention.
                for group in range(32):
                    batch = (8 + (group < 6), 1, 1)
                    order = (1, 0) if group % 2 else (0, 1)
                    if group % 8 == 0:
                        order = (2, *order) if (group // 8) % 2 else (*order, 2)
                    for size in order:
                        value = values[size]
                        started = thread_time()
                        for _ in range(batch[size]):
                            assert spoken_text(value) == ""
                        cpu[size] += thread_time() - started
            finally:
                if enabled:
                    gc.enable()
            for size, calls in enumerate(repetitions):
                samples[size].append(cpu[size] / calls)
        return min(samples[0]), min(samples[1]), min(samples[2])

    def elapsed_pair() -> tuple[float, float]:
        values = marks * 8000, marks * 16000
        for value in values:
            spoken_text(value)
        short_samples: list[float] = []
        long_samples: list[float] = []
        for _ in range(7):
            cpu = [0.0, 0.0]
            enabled = gc.isenabled()
            gc.disable()
            try:
                for group in range(8):
                    order = (1, 0, 0) if group % 2 else (0, 0, 1)
                    for size in order:
                        started = thread_time()
                        assert spoken_text(values[size]) == ""
                        cpu[size] += thread_time() - started
            finally:
                if enabled:
                    gc.enable()
            short_samples.append(cpu[0] / 16)
            long_samples.append(cpu[1] / 8)
        return min(short_samples), min(long_samples)

    small, middle, third = elapsed_growth()
    assert middle <= small * 12
    assert third <= middle * 12
    large, twice = elapsed_pair()
    assert large < 0.11
    assert twice < 0.21
    assert twice <= large * 2.5
