"""Opt-in daily routines and low-pressure executive-function prompts.

State lasts for this planner's lifetime. Callers own persistence and delivery;
selection reserves a prompt once, so polling never repeats an unanswered nudge.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import ceil
from re import fullmatch
from threading import RLock
from typing import Literal, Protocol
from unicodedata import normalize
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from therapy.dialogue.proactive import (
    CHECK_IN,
    ChannelConfig,
    ProactivityConfig,
    QuietHours,
    should_fire,
)

type PromptKind = Literal["transition", "routine", "decompression"]
type PromptKey = tuple[str, date, PromptKind]
type SettingsReader = Callable[[], Mapping[str, object]]


class UserBoundaries(Protocol):
    def never_store_topics(self) -> list[str]: ...

    def never_initiate_topics(self) -> list[str]: ...


def _minutes(value: int, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


@dataclass(frozen=True)
class Routine:
    id: str
    label: str
    start: time
    timezone: str
    steps: tuple[str, ...]
    duration_minutes: int = 20
    transition_minutes: int = 5
    decompression_minutes: int = 10
    weekdays: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
    language: str = "en"
    enabled: bool = False

    def __post_init__(self) -> None:
        if any(type(v) is not str or not v.strip() for v in (self.id, self.label)):
            raise ValueError("Routine id and label must be nonempty text")
        if (
            type(self.start) is not time
            or self.start.tzinfo is not None
            or self.start.second
            or self.start.microsecond
        ):
            raise ValueError("Routine start must be a local time at minute precision")
        if type(self.timezone) is not str:
            raise ValueError("Invalid routine timezone")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError("Invalid routine timezone") from error
        if (
            type(self.steps) is not tuple
            or not self.steps
            or any(type(step) is not str or not step.strip() for step in self.steps)
        ):
            raise ValueError("Routine steps must be a nonempty tuple of text")
        if not (
            _minutes(self.duration_minutes, 1, 1440)
            and _minutes(self.transition_minutes, 0, 60)
            and _minutes(self.decompression_minutes, 0, 180)
        ):
            raise ValueError("Invalid routine duration or prompt offset")
        if (
            type(self.weekdays) is not tuple
            or not self.weekdays
            or any(type(day) is not int or not 0 <= day <= 6 for day in self.weekdays)
            or len(set(self.weekdays)) != len(self.weekdays)
        ):
            raise ValueError("Weekdays must be unique integers from 0 to 6")
        if self.language not in ("en", "es", "pt") or type(self.enabled) is not bool:
            raise ValueError("Invalid routine language or consent")


@dataclass(frozen=True)
class Prompt:
    routine_id: str
    occurrence: date
    kind: PromptKind
    scheduled_at: datetime
    language: str
    text: str

    @property
    def key(self) -> PromptKey:
        return self.routine_id, self.occurrence, self.kind


_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "resumed_transition": "When you're ready for {label}, choose one small next step. You can skip this.",
        "transition": "If it helps, {label} starts in {minutes} {unit}. You can pause what you're doing and choose one small next step. You can skip this.",
        "routine": "If it helps, here's {label}: {steps}. Choose only what fits today. You can skip this.",
        "decompression": "If it helps after {label}, would quiet, less sensory input, or a rest feel useful? No answer needed.",
        "skip": "Skipped. No need to catch up.",
        "snooze": "Later is fine.",
        "opt_out": "Routine prompts are off.",
    },
    "es": {
        "resumed_transition": "Cuando quieras pasar a {label}, elige un pequeño paso. Puedes omitir este aviso.",
        "transition": "Si te ayuda, {label} empieza en {minutes} {unit}. Puedes pausar lo que haces y elegir un pequeño paso. Puedes omitir este aviso.",
        "routine": "Si te ayuda, esta es la rutina {label}: {steps}. Elige solo lo que te sirva hoy. Puedes omitirla.",
        "decompression": "Si te ayuda después de {label}, ¿te vendría bien silencio, menos estímulos o un descanso? No hace falta responder.",
        "skip": "Omitido. No hace falta recuperar nada.",
        "snooze": "Más tarde está bien.",
        "opt_out": "Los avisos de la rutina están desactivados.",
    },
    "pt": {
        "resumed_transition": "Quando quiser passar para {label}, escolha um pequeno passo. Pode pular este aviso.",
        "transition": "Se ajudar, {label} começa em {minutes} {unit}. Você pode pausar o que está fazendo e escolher um pequeno passo. Pode pular este aviso.",
        "routine": "Se ajudar, aqui está a rotina {label}: {steps}. Escolha só o que fizer sentido hoje. Pode pular.",
        "decompression": "Se ajudar depois de {label}, silêncio, menos estímulos ou uma pausa seriam úteis? Não precisa responder.",
        "skip": "Pulado. Não precisa compensar.",
        "snooze": "Mais tarde está bem.",
        "opt_out": "Os lembretes da rotina estão desativados.",
    },
}


def _aware(when: datetime) -> datetime:
    if when.tzinfo is None or when.utcoffset() is None:
        raise ValueError("An aware datetime is required")
    return when.astimezone(UTC)


def _normalized(text: str) -> str:
    return normalize("NFC", text).casefold()


def _blocked(text: str, boundaries: list[str]) -> bool:
    return any(_normalized(boundary) in _normalized(text) for boundary in boundaries)


def _clock(value: object) -> int:
    if not isinstance(value, str) or fullmatch(r"[0-9]{2}:[0-9]{2}", value) is None:
        raise ValueError("Invalid quiet clock")
    hour, minute = map(int, value.split(":"))
    if hour > 23 or minute > 59:
        raise ValueError("Invalid quiet clock")
    return hour * 60 + minute


class DailyStructure:
    """Pass an outreach check-in settings reader for the owner's current clock.

    The legacy ProactivityConfig input uses UTC and whole-hour quiet endpoints.
    """

    def __init__(
        self,
        model: UserBoundaries,
        proactivity: ProactivityConfig | SettingsReader,
    ) -> None:
        self._lock = RLock()
        self._model = model
        self._proactivity = proactivity
        self._routines: dict[str, Routine] = {}
        self._seen: set[PromptKey] = set()
        self._issued: dict[PromptKey, Prompt] = {}
        self._snoozed: dict[PromptKey, datetime] = {}
        self._skipped: set[tuple[str, date]] = set()
        self._delays: dict[tuple[str, date], timedelta] = {}
        self._disabled: set[str] = set()

    def define(self, routine: Routine) -> None:
        with self._lock:
            storage = self._purge()
            if routine.id in self._routines:
                raise ValueError("Routine already defined")
            if _blocked(self._content(routine), storage):
                raise ValueError("Routine conflicts with a storage boundary")
            self._routines[routine.id] = routine

    @staticmethod
    def _content(routine: Routine) -> str:
        return " ".join((routine.id, routine.label, *routine.steps))

    def _forget(self, routine_id: str, day: date | None = None) -> None:
        def keep(key: tuple[str, date] | PromptKey) -> bool:
            return key[0] != routine_id or (day is not None and key[1] != day)

        self._seen = {key for key in self._seen if keep(key)}
        self._issued = {key: value for key, value in self._issued.items() if keep(key)}
        self._snoozed = {
            key: value for key, value in self._snoozed.items() if keep(key)
        }
        self._skipped = {key for key in self._skipped if keep(key)}
        self._delays = {key: value for key, value in self._delays.items() if keep(key)}

    def _drop(self, routine_id: str) -> None:
        self._routines.pop(routine_id, None)
        self._disabled.discard(routine_id)
        self._forget(routine_id)

    def _purge(self) -> list[str]:
        storage = self._model.never_store_topics()
        for routine in tuple(self._routines.values()):
            stored = [self._content(routine)]
            stored.extend(
                p.text for p in self._issued.values() if p.routine_id == routine.id
            )
            if any(_blocked(text, storage) for text in stored):
                self._drop(routine.id)
        return storage

    def _policy(self, now: datetime) -> tuple[ProactivityConfig, datetime] | None:
        if isinstance(self._proactivity, ProactivityConfig):
            channel = self._proactivity.for_channel(CHECK_IN)
            enabled = channel.enabled
            quiet = channel.quiet_hours
            if type(quiet) is not QuietHours:
                return None
            start, end = quiet.start, quiet.end
            if (
                enabled is not True
                or not _minutes(start, 0, 23)
                or not _minutes(end, 0, 23)
            ):
                return None
            return ProactivityConfig(
                channels={CHECK_IN: ChannelConfig(enabled, QuietHours(start, end))}
            ), now
        settings = self._proactivity()
        if settings.get("enabled") is not True:
            return None
        try:
            zone = settings.get("timezone")
            if not isinstance(zone, str):
                return None
            local = now.astimezone(ZoneInfo(zone))
            start = _clock(settings.get("quiet_start"))
            end = _clock(settings.get("quiet_end"))
        except (ValueError, ZoneInfoNotFoundError):
            return None
        minute = local.hour * 60 + local.minute
        quiet_now = (
            start <= minute < end
            if start < end
            else start != end and (minute >= start or minute < end)
        )
        if quiet_now:
            return None
        return ProactivityConfig(
            channels={CHECK_IN: ChannelConfig(True, QuietHours(0, 0))}
        ), local

    def _events(
        self, routine: Routine, day: date
    ) -> tuple[tuple[PromptKind, datetime], ...]:
        zone = ZoneInfo(routine.timezone)
        start = datetime.combine(day, routine.start, zone).astimezone(UTC)
        if start.astimezone(zone).replace(tzinfo=None) != datetime.combine(
            day, routine.start
        ):
            return ()
        start += self._delays.get((routine.id, day), timedelta())
        events: list[tuple[PromptKind, datetime]] = []
        if routine.transition_minutes:
            events.append(
                ("transition", start - timedelta(minutes=routine.transition_minutes))
            )
        events.extend(
            [
                ("routine", start),
                (
                    "decompression",
                    start
                    + timedelta(
                        minutes=routine.duration_minutes + routine.decompression_minutes
                    ),
                ),
            ]
        )
        return tuple(events)

    @staticmethod
    def _expiry(
        events: tuple[tuple[PromptKind, datetime], ...], index: int
    ) -> datetime:
        expiry = events[index][1] + timedelta(minutes=15)
        if index + 1 < len(events):
            expiry = min(expiry, events[index + 1][1])
        return expiry

    def _retire(self, now: datetime) -> None:
        occurrences = {
            (key[0], key[1])
            for key in self._seen | self._issued.keys() | self._snoozed.keys()
        }
        occurrences.update(self._delays)
        occurrences.update(self._skipped)
        for routine_id, day in occurrences:
            events = self._events(self._routines[routine_id], day)
            if not events or now >= events[-1][1] + timedelta(minutes=15):
                self._forget(routine_id, day)
                continue
            for index, (kind, _) in enumerate(events):
                if now >= self._expiry(events, index):
                    key = (routine_id, day, kind)
                    self._issued.pop(key, None)
                    self._snoozed.pop(key, None)

    def due_prompts(self, when: datetime) -> tuple[Prompt, ...]:
        now = _aware(when)
        with self._lock:
            return self._due_prompts(now)

    def _due_prompts(self, now: datetime) -> tuple[Prompt, ...]:
        storage = self._purge()
        self._retire(now)
        policy = self._policy(now)
        if policy is None:
            return ()
        config, owner_time = policy
        initiation = self._model.never_initiate_topics()
        selected: list[Prompt] = []
        for routine in tuple(self._routines.values()):
            if not routine.enabled or routine.id in self._disabled:
                continue
            local = now.astimezone(ZoneInfo(routine.timezone))
            days = {local.date() + timedelta(days=offset) for offset in (-2, -1, 0, 1)}
            days.update(key[1] for key in self._delays if key[0] == routine.id)
            for day in sorted(days):
                if (
                    day.weekday() not in routine.weekdays
                    or (routine.id, day) in self._skipped
                ):
                    continue
                events = self._events(routine, day)
                for index, (kind, due) in enumerate(events):
                    key = (routine.id, day, kind)
                    deferred = self._snoozed.get(key)
                    if key in self._seen and deferred is None:
                        continue
                    if not due <= now < self._expiry(events, index):
                        continue
                    template = (
                        "resumed_transition"
                        if kind == "transition" and deferred
                        else kind
                    )
                    start = next(
                        event_time
                        for event_kind, event_time in events
                        if event_kind == "routine"
                    )
                    minutes = max(1, ceil((start - now).total_seconds() / 60))
                    singular, plural = {
                        "en": ("minute", "minutes"),
                        "es": ("minuto", "minutos"),
                        "pt": ("minuto", "minutos"),
                    }[routine.language]
                    text = _TEMPLATES[routine.language][template].format(
                        label=routine.label,
                        steps="; ".join(routine.steps),
                        minutes=minutes,
                        unit=singular if minutes == 1 else plural,
                    )
                    content = self._content(routine) + " " + text
                    if _blocked(content, storage):
                        self._drop(routine.id)
                        break
                    if not should_fire(
                        CHECK_IN,
                        owner_time,
                        config,
                        topic=_normalized(content),
                        never_initiate=[_normalized(value) for value in initiation],
                    ):
                        continue
                    prompt = Prompt(routine.id, day, kind, due, routine.language, text)
                    self._seen.add(key)
                    self._snoozed.pop(key, None)
                    self._issued[key] = prompt
                    selected.append(prompt)
                if routine.id not in self._routines:
                    break
        return tuple(
            sorted(selected, key=lambda prompt: (prompt.scheduled_at, prompt.key))
        )

    def opt_out(self, routine_id: str) -> str:
        with self._lock:
            self._purge()
            routine = self._routines.get(routine_id)
            if routine is None:
                raise ValueError("Unknown routine")
            self._forget(routine_id)
            self._disabled.add(routine_id)
            return _TEMPLATES[routine.language]["opt_out"]

    def respond(
        self,
        prompt: Prompt,
        action: str,
        when: datetime,
        *,
        snooze_minutes: int = 10,
    ) -> str:
        now = _aware(when)
        with self._lock:
            self._purge()
            self._retire(now)
            if action not in ("skip", "snooze", "opt_out"):
                raise ValueError("Unknown routine response")
            if action == "opt_out":
                return self.opt_out(prompt.routine_id)
            if action == "snooze" and not _minutes(snooze_minutes, 1, 1440):
                raise ValueError("Snooze must be 1 to 1440 minutes")
            if self._issued.get(prompt.key) != prompt or now < prompt.scheduled_at:
                raise ValueError("Prompt is not awaiting a response")
            self._issued.pop(prompt.key)
            if action == "skip":
                self._forget(prompt.routine_id, prompt.occurrence)
                self._skipped.add((prompt.routine_id, prompt.occurrence))
            else:
                kinds: tuple[PromptKind, ...] = (
                    "transition",
                    "routine",
                    "decompression",
                )
                for kind in kinds:
                    self._seen.add((prompt.routine_id, prompt.occurrence, kind))
                    if kind == prompt.kind:
                        break
                deferred = now + timedelta(minutes=snooze_minutes)
                occurrence = (prompt.routine_id, prompt.occurrence)
                self._delays[occurrence] = (
                    self._delays.get(occurrence, timedelta())
                    + deferred
                    - prompt.scheduled_at
                )
                self._snoozed[prompt.key] = deferred
            return _TEMPLATES[prompt.language][action]
