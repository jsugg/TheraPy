import ast
import gc
import inspect
import json
import random
import sys
import unicodedata
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from time import thread_time

import pytest

from therapy.speech.spoken_text import spoken_text


def reference(text: str) -> str:
    output: list[str] = []
    combining = False
    for char in text:
        kind, scalar = unicodedata.category(char), ord(char)
        if 0xFE00 <= scalar <= 0xFE0F or 0xE0100 <= scalar <= 0xE01EF:
            continue
        if (
            kind[0] in "LN"
            or char.isspace()
            or (kind[0] == "P" and char != "*")
            or kind in ("Sc", "Sm")
            or char in "©®™°"
            or (combining and kind in ("Mn", "Mc"))
        ):
            output.append(char)
            combining = kind[0] == "L" or kind in ("Mn", "Mc")
    return "".join(output)


def test_spoken_text_imports_only_the_standard_library() -> None:
    module = import_module("therapy.speech.spoken_text")
    tree = ast.parse(inspect.getsource(module))
    assert all(
        node.level == 0 for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    )
    roots = {
        alias.name.partition(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.partition(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert roots <= sys.stdlib_module_names


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a👩🏽‍🚀b", "ab"),
        ("x👨‍👨‍👧‍👦y", "xy"),
        ("x🇪🇸y", "xy"),
        ("🇪🇸🇵", ""),
        ("x🏴\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007fy", "xy"),
        ("🎉\u200d\U000e007f", ""),
        ("0️⃣", "0"),
        ("#️⃣", "#"),
        ("*️⃣", ""),
        ("1⃣ #⃣ *⃣", "1 #"),
        (
            "Copyright © 2026, ®, ACME™ and left ↔ right.",
            "Copyright © 2026, ®, ACME™ and left ↔ right.",
        ),
        ("©︎ ®︎ ™︎ ↔︎", "© ® ™ ↔"),
        ("©️ ®️ ™️ ↔️", "© ® ™ ↔"),
        ("a\ufe0e", "a"),
        ("\ufe0f", ""),
        ("🏿", ""),
        ("🎉\u200d", ""),
        ("ک\u200dتاب", "کتاب"),
        ("字\U000e0100", "字"),
        ("#", "#"),
        ("...", "..."),
        ("[1]*", "[1]"),
        (
            "*Uno* **dos** ***tres*** a*b 3 * 4 https://e.test/a*b",
            "Uno dos tres ab 3 4 https://e.test/ab",
        ),
        ("* uno\n* dois", " uno\n dois"),
        (
            "Olá  ! ¡Hola 🌞 ! 中文 🌞 ，好 🌞 。 نعم 🌞 ؟",
            "Olá  ! ¡Hola! 中文，好。 نعم؟",
        ),
        ("A\t🌞\t! B\n🌞\n.", "A\t\t! B\n\n."),
        ("¿Qué tal? Ação e café. 你好。 שלום!", "¿Qué tal? Ação e café. 你好。 שלום!"),
        ("a🩷b", "ab"),
        ("x\U0001fffdx", "xx"),
        ("A🎉B", "AB"),
        ("🎉", ""),
        ("🏽️", ""),
        ("©︎", "©"),
        ("1️⃣", "1"),
        ("©", "©"),
        ("?", "?"),
        ("🎉️", ""),
        ("Hi.", "Hi."),
        ("*", ""),
        ("🇪", ""),
        ("\U0001fffd\u200d🏴\U000e0061\U000e007f", ""),
        ("x⌚\ufe0e©\ufe0f7\ufe0fy", "x©7y"),
        ("#⃣7️⃣#", "#7#"),
        ('🌞"Hi 🌞" 🌞', '"Hi"'),
        ("\U0001fffd\ufe0f\u200dA", "A"),
        ("\ufe0f\u200dA", "A"),
        ("\U0001fffd\ufe0e\u200dA", "A"),
        ("🌞\ufe0e\u200dA", "A"),
        ("A\ufe0f\u200dB", "AB"),
        ("\U0001fffd\U000e0100\u200dA", "A"),
        ("\U0001fffd\u200d", ""),
        ("7\ufe0f", "7"),
        ("2026", "2026"),
        ("字", "字"),
        ("🏴\U000e0061\U000e007f", ""),
        ("7️⃣", "7"),
        ("The *weather* is lovely 🌞 today.", "The weather is lovely today."),
        ("Hoy estoy *aquí* para escucharte 🌞.", "Hoy estoy aquí para escucharte."),
        (
            "Hoje estou *aqui* para conversar com você 🌞.",
            "Hoje estou aqui para conversar com você.",
        ),
        ("A", "A"),
        ("https://example.test/a*b?x=1", "https://example.test/ab?x=1"),
        ("?!", "?!"),
        ("🎉! Speak now.", "! Speak now."),
        ("Speak now.", "Speak now."),
        ("e\u0323\u0302", "e\u0323\u0302"),
        ("7\u0323\u0302", "7"),
        ("\u0323\u0302e", "e"),
        ("क\u093e\u0301", "क\u093e\u0301"),
        ("a\ufe0f\u0301", "a\u0301"),
        ("x\ud800\ue000\U0010ffffy", "xy"),
        ("$€£¥+−=↔→©®™°", "$€£¥+−=↔→©®™°"),
        ("☝♥⌚", ""),
        ('A 🌞 "B', 'A "B'),
        ('A 🌞 "!', 'A"!'),
        ("A 🌞 '", "A'"),
        ('A "', 'A "'),
        ("A  ", "A  "),
        ("A 🌞  ", "A"),
        ("Hoje é um bom dia. " * 4000, "Hoje é um bom dia. " * 4000),
        ("A" + " " * 512 + "B", "A" + " " * 512 + "B"),
    ],
    ids=lambda value: f"long-{len(value)}" if len(value) > 1000 else None,
)
def test_reviewer_keep_inputs(text: str, expected: str) -> None:
    assert spoken_text(text) == expected
    assert spoken_text(expected) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Hoje é um bom dia. " * n, "Hoje é um bom dia. " * n) for n in (250, 1000, 4000)]
    + [("*" * n, "") for n in (64, 128, 256, 512)]
    + [("A" + " " * n + "B", "A" + " " * n + "B") for n in (64, 128, 256, 512)]
    + [("👩🏽‍🚀" * n, "") for n in (32, 64, 128, 256)]
    + [("a" + "*?!" * n + "b", "a" + "?!" * n + "b") for n in (4000, 8000, 16000)]
    + [
        ("a" + "*?!" * n + "🇦" * n + "b", "a" + "?!" * n + "b")
        for n in (4000, 8000, 16000)
    ],
    ids=lambda value: f"length-{len(value)}",
)
def test_reviewer_generated_inputs(text: str, expected: str) -> None:
    assert spoken_text(text) == expected
    assert spoken_text(expected) == expected


@pytest.mark.parametrize("embedded", [False, True])
def test_rgi_corpus_matches_independent_keep_reference(embedded: bool) -> None:
    corpus = json.loads(
        (Path(__file__).parents[2] / "fixtures/rgi_emoji.json").read_text()
    )
    assert corpus["unicode"] == "17.0.0"
    assert len(corpus["entries"]) == 3782
    for entry in corpus["entries"]:
        text = "a" + entry + "b" if embedded else entry
        assert spoken_text(text) == reference(text), ascii(text)


def test_keep_properties_for_100000_random_unicode_strings() -> None:
    pools: dict[str, list[str]] = defaultdict(list)
    for scalar in range(0x110000):
        char = chr(scalar)
        pools[unicodedata.category(char)].append(char)
    categories = sorted(pools)
    seen: set[str] = set()
    astral = False
    rng = random.Random(0x715)
    for _ in range(100000):
        chars: list[str] = []
        for _ in range(rng.randrange(25)):
            kind = rng.choice(categories)
            char = rng.choice(pools[kind])
            chars.append(char)
            seen.add(kind)
            astral |= ord(char) > 0xFFFF
        text = "".join(chars)
        output = spoken_text(text)
        assert reference(output) == output, ascii(text)
        remaining = iter(text)
        assert all(any(raw == char for raw in remaining) for char in output), ascii(
            text
        )
        assert spoken_text(output) == output, ascii(text)
    assert seen == set(categories)
    assert astral


def test_pathological_token_scales_linearly() -> None:
    times: list[float] = []
    for count in (8000, 16000, 32000):
        text = "a" + "*?!" * count + "🇦" * count + "b"
        expected = "a" + "?!" * count + "b"
        samples: list[float] = []
        for _ in range(7):
            enabled = gc.isenabled()
            gc.disable()
            try:
                started = thread_time()
                actual = spoken_text(text)
                elapsed = thread_time() - started
            finally:
                if enabled:
                    gc.enable()
            assert actual == expected
            samples.append(elapsed)
        times.append(min(samples))
    assert times[1] <= times[0] * 2.5
    assert times[2] <= times[1] * 2.5
