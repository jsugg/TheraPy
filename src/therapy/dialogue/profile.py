"""What the person likes to be called, their birthday, and what follows from them."""

from __future__ import annotations

import json
import re
import unicodedata
from calendar import month_name
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from typing import Literal

NAME_MAX_CHARS = 40
_OLDEST_YEARS = 120
_AROUND = timedelta(days=3)
_DAY = timedelta(days=1)
#: The furthest ahead of UTC any local date gets.
_EARLIEST_ZONE = timedelta(hours=14)


@dataclass(frozen=True, slots=True)
class Profile:
    name: str | None = None
    birthday: date | None = None
    celebrate: bool = True


#: What a reply on the birthday may do: say it, know it was said, or hear nothing of it.
type Standing = Literal["say", "said", "held"]


def clean_name(value: str) -> str:
    name = " ".join("".join(char if char.isprintable() else " " for char in value).split())
    if not 1 <= len(name) <= NAME_MAX_CHARS:
        raise ValueError(f"name must have 1 to {NAME_MAX_CHARS} characters")
    return name


def _in_year(birthday: date, year: int) -> date:
    try:
        return birthday.replace(year=year)
    except ValueError:
        return date(year, 2, 28)


def parse_birthday(value: str, *, now: datetime | None = None) -> date:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value, re.ASCII):
        raise ValueError("birthday must be YYYY-MM-DD")
    birthday = date.fromisoformat(value)
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    if birthday > (moment + _EARLIEST_ZONE).date():
        raise ValueError("birthday is in the future")
    if birthday < _in_year(moment.date(), moment.year - _OLDEST_YEARS):
        raise ValueError(f"birthday is more than {_OLDEST_YEARS} years ago")
    return birthday


def age_on(birthday: date, today: date) -> int:
    return today.year - birthday.year - (today < _in_year(birthday, today.year))


def is_birthday(birthday: date, today: date) -> bool:
    return today == _in_year(birthday, today.year)


def birthday_week(birthday: date, zone: tzinfo, now: datetime) -> tuple[str, str]:
    """The birthday week under way, or the next one, as UTC instants. The end is excluded."""
    today = now.astimezone(zone).date()
    day = next(
        day
        for year in (today.year - 1, today.year, today.year + 1)
        if (day := _in_year(birthday, year)) + _AROUND >= today
    )

    def midnight(local: date) -> str:
        return datetime.combine(local, time(), zone).astimezone(UTC).isoformat()

    return midnight(day - _AROUND), midnight(day + _AROUND + _DAY)


_WISH = re.compile(
    r"\bhappy (?:\w+ ){0,2}(?:birthday|bday)\b"
    r"|\bfeliz (?:\w+ ){0,2}(?:cumple(?:anos)?|aniversario)\b"
    r"|\b(?:felicidades|parabens)\b[^.!?\n]*\b(?:cumple(?:anos)?|aniversario|seu dia|tu dia)\b"
)


def _plain(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(char for char in folded if not unicodedata.combining(char)).split())


def wishes_happy_birthday(text: str) -> bool:
    return _WISH.search(_plain(text)) is not None


def names_birthdays(topic: str) -> bool:
    return re.search(r"\bbirthdays?\b|\bcumple|\baniversario", _plain(topic)) is not None


_STANDING_LINES: dict[Standing, str] = {
    "say": (
        "Today is their birthday. If it suits what they have just said and how they are, wish them a "
        "happy birthday as a brief part of this reply, once, with the usual words of the reply's "
        "language: \"happy birthday\", \"feliz cumpleaños\" or \"feliz aniversário\". It never "
        "replaces your answer. If they are sad, grieving, afraid, angry, in pain or in a crisis, or do "
        "not enjoy birthdays, answer that, leave it out and do not mention that today is their birthday. "
        "Once they have clearly brightened, it is welcome again."
    ),
    "said": "Today is their birthday and you have already wished them a happy one. Do not say it again.",
    "held": "",
}


def person_note(profile: Profile, today: date, standing: Standing = "held") -> str:
    """What the companion is told about the person. With the celebration off, no date.

    `standing` counts only on the birthday.
    """
    lines: list[str] = []
    if profile.name:
        lines.append(
            f"They like to be called {json.dumps(profile.name, ensure_ascii=False)}. "
            "Call them that when it comes naturally, not in every reply."
        )
    if profile.birthday:
        lines.append(
            f"They are {age_on(profile.birthday, today)} years old. Let your words, examples and "
            "references suit that. Never bring up their age yourself."
        )
        if profile.celebrate:
            lines.append(
                _STANDING_LINES[standing] if is_birthday(profile.birthday, today)
                else f"They were born on {profile.birthday.day} {month_name[profile.birthday.month]}. "
                "Never bring that up yourself."
            )
    return "\n".join(["# The person you are talking with", *filter(None, lines)]) if lines else ""
