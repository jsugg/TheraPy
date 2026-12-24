"""The birthday's calendar, and what the companion is told about the person."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from therapy.dialogue.profile import (
    Profile,
    age_on,
    birthday_week,
    is_birthday,
    parse_birthday,
    person_note,
    wishes_happy_birthday,
)

pytestmark = pytest.mark.unit

ZONES = [
    "UTC", "America/Sao_Paulo", "America/Los_Angeles", "Asia/Kolkata",
    "Pacific/Kiritimati", "Pacific/Pago_Pago", "Europe/Madrid", "Australia/Lord_Howe",
]
MINUTE = timedelta(minutes=1)


def _week_in(birthday: date, zone: str, year: int) -> tuple[datetime, datetime]:
    """The first and last local minutes of the week around that year's birthday, in UTC."""
    where = ZoneInfo(zone)
    day = date(year, birthday.month, birthday.day)
    first = datetime.combine(day - timedelta(days=3), datetime.min.time(), where)
    last = datetime.combine(day + timedelta(days=3), datetime.min.time(), where).replace(hour=23, minute=59)
    return first.astimezone(UTC), last.astimezone(UTC)


@pytest.mark.parametrize("zone", ZONES)
@pytest.mark.parametrize("birthday", [date(1990, 5, 17), date(1990, 1, 1), date(1990, 12, 31), date(1990, 3, 8)])
def test_the_week_runs_from_three_days_before_to_three_days_after(zone: str, birthday: date) -> None:
    first, last = _week_in(birthday, zone, 2027)
    for moment, inside in ((first - MINUTE, False), (first, True), (last, True), (last + MINUTE, False)):
        start, end = birthday_week(birthday, ZoneInfo(zone), moment)
        assert (datetime.fromisoformat(start) <= moment < datetime.fromisoformat(end)) is inside, moment


@pytest.mark.parametrize(("year", "day"), [(2027, date(2027, 2, 28)), (2028, date(2028, 2, 29))])
def test_29_february_is_celebrated_on_the_28th_in_other_years(year: int, day: date) -> None:
    born = date(1992, 2, 29)
    assert is_birthday(born, day)
    assert not is_birthday(born, day - timedelta(days=1))
    assert not is_birthday(born, day + timedelta(days=1))
    assert birthday_week(born, UTC, datetime(day.year, day.month, day.day, 12, tzinfo=UTC)) == (
        datetime.combine(day - timedelta(days=3), datetime.min.time(), UTC).isoformat(),
        datetime.combine(day + timedelta(days=4), datetime.min.time(), UTC).isoformat(),
    )
    assert age_on(born, day) == year - 1992
    assert age_on(born, day - timedelta(days=1)) == year - 1993


@pytest.mark.parametrize(("today", "age"), [
    (date(2026, 5, 16), 35), (date(2026, 5, 17), 36), (date(2026, 12, 31), 36), (date(2027, 1, 1), 36),
])
def test_the_age_changes_on_the_birthday(today: date, age: int) -> None:
    assert age_on(date(1990, 5, 17), today) == age


@pytest.mark.parametrize("text", [
    "2027-05-17", "1906-05-16", "1990-02-30", "1990-13-01", "17-05-1990", "1990-5-7", "", "--05-17", "1990-05-17T00:00",
])
def test_an_impossible_birthday_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="birthday|day|month"):
        parse_birthday(text, now=datetime(2026, 5, 17, 12, tzinfo=UTC))


@pytest.mark.parametrize("text", ["2026-05-17", "1906-05-17", "2020-01-01", "1992-02-29"])
def test_any_possible_birthday_is_taken_whatever_the_age(text: str) -> None:
    assert parse_birthday(text, now=datetime(2026, 5, 17, 12, tzinfo=UTC)).isoformat() == text


ANA = Profile("Ana", date(1990, 5, 17))
BIRTHDAY = date(2026, 5, 17)


def test_the_companion_is_told_the_name_the_age_and_the_date() -> None:
    note = person_note(ANA, date(2026, 5, 20))
    assert '"Ana"' in note
    assert "36 years old" in note
    assert "17 May" in note
    assert "1990" not in note


def test_with_the_celebration_off_the_companion_never_hears_the_date() -> None:
    off = Profile("Ana", date(1990, 5, 17), celebrate=False)
    for today in (date(2026, 5, 20), BIRTHDAY):
        note = person_note(off, today)
        assert "36 years old" in note
        assert "birthday" not in note
        assert "May" not in note


def test_on_the_day_only_one_reply_is_asked_to_say_it_and_a_held_one_hears_nothing() -> None:
    asked, said, held = (person_note(ANA, BIRTHDAY, standing) for standing in ("say", "said", "held"))
    assert "Today is their birthday" in asked
    assert "leave it out" in asked
    assert "already" in said
    assert "leave it out" not in said
    assert "birthday" not in held
    assert "17 May" not in held
    for note in (asked, said, held):
        assert '"Ana"' in note
        assert "36 years old" in note


def test_nothing_is_said_about_a_person_who_has_not_answered() -> None:
    assert person_note(Profile(), BIRTHDAY) == ""


@pytest.mark.parametrize("text", [
    "Happy birthday, Ana!", "HAPPY BIRTHDAY!", "And happy 36th birthday, by the way.", "Happy bday!",
    "¡Feliz cumpleaños, Ana!", "¡Feliz cumple!", "Felicidades por tu cumpleaños.", "¡Feliz cumplean\u0303os!",
    "Feliz aniversário, Ana!", "Parabéns pelo seu aniversário!", "feliz aniversario", "Parabéns pelo seu dia, Ana!",
])
def test_a_birthday_wish_is_recognised_in_the_three_languages(text: str) -> None:
    assert wishes_happy_birthday(text)


@pytest.mark.parametrize("text", [
    "I'm happy to hear that.", "What are you doing for your birthday?", "Parabéns pelo novo emprego!",
    "Felicidades por el trabajo. ¿Y tu cumpleaños?", "Que dia feliz! Foi o aniversário da sua mãe?", "",
])
def test_other_words_are_no_birthday_wish(text: str) -> None:
    assert not wishes_happy_birthday(text)
