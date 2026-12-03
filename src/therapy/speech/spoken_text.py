"""Text preparation confined to speech synthesis."""

import unicodedata


def spoken_text(text: str) -> str:
    parts: list[str] = []
    gaps = bytearray()
    combining = False
    dropped = False
    for char in text:
        category = unicodedata.category(char)
        scalar = ord(char)
        variation = 0xFE00 <= scalar <= 0xFE0F or 0xE0100 <= scalar <= 0xE01EF
        keep = not variation and (
            category[0] in "LN"
            or char.isspace()
            or (category[0] == "P" and char != "*")
            or category in ("Sc", "Sm")
            or char in "©®™°"
            or (combining and category in ("Mn", "Mc"))
        )
        if keep:
            parts.append(char)
            gaps.append(dropped)
            combining = category[0] == "L" or category in ("Mn", "Mc")
            dropped = False
        else:
            dropped = True

    # Sentence and clause terminators for English, Spanish, Portuguese and review cases.
    terminal = frozenset(".,!?;:…‼⁇⁈⁉。，、！？；：؟،؛۔")
    result: list[str] = []
    spaces = 0
    removed = False
    for index, char in enumerate(parts):
        removed = removed or gaps[index] != 0
        if char == " ":
            spaces += 1
            continue
        if spaces:
            quote = (
                char in "\"'"
                and bool(result)
                and not result[-1].isspace()
                and (
                    index + 1 == len(parts)
                    or parts[index + 1].isspace()
                    or unicodedata.category(parts[index + 1])[0] == "P"
                )
            )
            if not removed:
                result.append(" " * spaces)
            elif char in "¿¡" or (
                not quote
                and unicodedata.category(char) not in ("Pe", "Pf")
                and char not in terminal
            ):
                result.append(" ")
        result.append(char)
        spaces = 0
        removed = False
    if spaces and not (removed or dropped):
        result.append(" " * spaces)
    return "".join(result)


def has_spoken_words(text: str) -> bool:
    return any(unicodedata.category(char)[0] in "LN" for char in text)
