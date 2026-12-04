from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from threading import Barrier, BrokenBarrierError, Event
from typing import Any, cast
from unicodedata import normalize

import pytest

from therapy.dialogue import daily_structure as daily
from therapy.dialogue.proactive import (
    CHECK_IN,
    ChannelConfig,
    ProactivityConfig,
    QuietHours,
    should_fire,
)


@dataclass
class Boundaries:
    storage: list[str] = field(default_factory=list[str])
    initiation: list[str] = field(default_factory=list[str])

    def never_store_topics(self) -> list[str]:
        return self.storage

    def never_initiate_topics(self) -> list[str]:
        return self.initiation


def at(hour: int = 17, minute: int = 0) -> datetime:
    return datetime(2026, 12, 2, hour, minute, tzinfo=UTC)


def routine(**changes: Any) -> daily.Routine:
    values: dict[str, Any] = {
        "id": "evening",
        "label": "Arrive home",
        "start": time(17),
        "timezone": "UTC",
        "steps": ("Put down your bag", "Choose a quiet space"),
        "duration_minutes": 20,
        "transition_minutes": 5,
        "decompression_minutes": 10,
        "enabled": True,
    }
    return daily.Routine(**(values | changes))


def planner(
    *,
    model: Boundaries | None = None,
    config: ProactivityConfig | None = None,
) -> daily.DailyStructure:
    return daily.DailyStructure(
        model or Boundaries(),
        config or ProactivityConfig(channels={CHECK_IN: ChannelConfig(enabled=True)}),
    )


def test_daily_structure_is_available() -> None:
    assert callable(getattr(daily, "Routine", None))
    assert callable(getattr(daily, "DailyStructure", None))


def test_schedules_transition_routine_and_decompression_once() -> None:
    plan = planner()
    plan.define(routine())
    assert plan.due_prompts(at(16, 54)) == ()
    (transition,) = plan.due_prompts(at(16, 55))
    assert transition.kind == "transition"
    assert "5" in transition.text
    assert "Arrive home" in transition.text
    assert plan.due_prompts(at(16, 55)) == ()
    (start,) = plan.due_prompts(at())
    assert start.kind == "routine"
    assert "Put down your bag" in start.text
    assert "Choose a quiet space" in start.text
    assert plan.due_prompts(at(17, 29)) == ()
    (decompression,) = plan.due_prompts(at(17, 30))
    assert decompression.kind == "decompression"
    assert "quiet" in decompression.text
    assert plan.due_prompts(at(17, 30)) == ()
    assert len(plan.due_prompts(at() + timedelta(days=1))) == 1


def test_routine_and_channel_both_require_opt_in() -> None:
    plan = planner(config=ProactivityConfig())
    plan.define(routine())
    assert plan.due_prompts(at()) == ()
    plan = planner()
    plan.define(routine(enabled=False))
    assert plan.due_prompts(at()) == ()
    assert daily.Routine("off", "Rest", time(17), "UTC", ("Sit",)).enabled is False


def test_schedule_uses_local_timezone_and_weekday() -> None:
    plan = planner()
    plan.define(routine(start=time(14), timezone="America/Sao_Paulo", weekdays=(2,)))
    assert plan.due_prompts(at(14)) == ()
    assert len(plan.due_prompts(at(17))) == 1
    assert plan.due_prompts(at(17) + timedelta(days=1)) == ()


def test_transition_crosses_midnight_and_keeps_occurrence_weekday() -> None:
    plan = planner(
        config=ProactivityConfig(
            channels={CHECK_IN: ChannelConfig(True, QuietHours(0, 0))}
        )
    )
    plan.define(routine(start=time(0, 3), weekdays=(3,)))
    (prompt,) = plan.due_prompts(at(23, 58))
    assert prompt.kind == "transition"
    assert prompt.occurrence.isoformat() == "2026-12-03"


@pytest.mark.parametrize(("hour", "minute"), [(23, 30), (2, 30)])
def test_decompression_respects_overnight_quiet_hours(hour: int, minute: int) -> None:
    plan = planner()
    plan.define(routine(start=time(hour), transition_minutes=0))
    assert plan.due_prompts(at(hour, minute)) == ()


def test_quiet_hours_use_owner_clock_instead_of_routine_clock() -> None:
    settings: dict[str, Any] = {
        "enabled": True,
        "timezone": "America/New_York",
        "quiet_start": "22:00",
        "quiet_end": "08:00",
    }
    plan = daily.DailyStructure(Boundaries(), lambda: settings)
    plan.define(routine(start=time(13), timezone="Asia/Tokyo"))
    assert plan.due_prompts(at(4)) == ()
    settings["timezone"] = "UTC"
    settings["quiet_start"] = "00:00"
    settings["quiet_end"] = "00:00"
    assert len(plan.due_prompts(at(4))) == 1


@pytest.mark.parametrize("field_name", ["label", "steps"])
def test_model_boundary_blocks_all_prompt_content(field_name: str) -> None:
    model = Boundaries(initiation=["WORK"])
    plan = planner(model=model)
    changes: dict[str, Any] = {
        field_name: "Work" if field_name == "label" else ("Work",)
    }
    plan.define(routine(**changes))
    assert plan.due_prompts(at()) == ()
    assert plan.due_prompts(at(17, 30)) == ()


def test_updated_model_boundaries_apply_to_already_defined_routines() -> None:
    model = Boundaries()
    plan = planner(model=model)
    plan.define(routine())
    model.initiation.append("home")
    assert plan.due_prompts(at()) == ()
    model.initiation.clear()
    model.storage.append("quiet")
    assert plan.due_prompts(at(17, 30)) == ()


def test_never_store_rejects_definition() -> None:
    plan = planner(model=Boundaries(storage=["bag"]))
    with pytest.raises(ValueError, match="boundary"):
        plan.define(routine())
    assert plan.due_prompts(at()) == ()


def test_skip_silences_rest_of_occurrence_but_not_tomorrow() -> None:
    plan = planner()
    plan.define(routine())
    (prompt,) = plan.due_prompts(at(16, 55))
    assert plan.respond(prompt, "skip", at(16, 55)) == "Skipped. No need to catch up."
    assert plan.due_prompts(at()) == ()
    assert plan.due_prompts(at(17, 30)) == ()
    assert len(plan.due_prompts(at() + timedelta(days=1))) == 1


def test_snooze_defers_prompt_without_guilt_and_rechecks_consent() -> None:
    model = Boundaries()
    plan = planner(model=model)
    plan.define(routine())
    (prompt,) = plan.due_prompts(at())
    assert plan.respond(prompt, "snooze", at(), snooze_minutes=10) == "Later is fine."
    assert plan.due_prompts(at(17, 9)) == ()
    model.initiation.append("home")
    assert plan.due_prompts(at(17, 10)) == ()
    model.initiation.clear()
    (resumed,) = plan.due_prompts(at(17, 11))
    assert resumed.kind == "routine"
    assert resumed.text == prompt.text
    assert plan.due_prompts(at(17, 11)) == ()


def test_opt_out_disables_every_future_prompt() -> None:
    plan = planner()
    plan.define(routine())
    (prompt,) = plan.due_prompts(at())
    assert plan.respond(prompt, "opt_out", at()) == "Routine prompts are off."
    assert plan.due_prompts(at(17, 30)) == ()
    assert plan.due_prompts(at() + timedelta(days=1)) == ()


@pytest.mark.parametrize(
    ("language", "phrase", "skip", "snooze", "opt_out"),
    [
        (
            "en",
            "If it helps",
            "Skipped. No need to catch up.",
            "Later is fine.",
            "Routine prompts are off.",
        ),
        (
            "es",
            "Si te ayuda",
            "Omitido. No hace falta recuperar nada.",
            "Más tarde está bien.",
            "Los avisos de la rutina están desactivados.",
        ),
        (
            "pt",
            "Se ajudar",
            "Pulado. Não precisa compensar.",
            "Mais tarde está bem.",
            "Os lembretes da rotina estão desativados.",
        ),
    ],
)
def test_localized_prompts_and_responses(
    language: str,
    phrase: str,
    skip: str,
    snooze: str,
    opt_out: str,
) -> None:
    for action, response in (("skip", skip), ("snooze", snooze), ("opt_out", opt_out)):
        plan = planner()
        plan.define(routine(language=language))
        (prompt,) = plan.due_prompts(at(16, 55))
        assert phrase in prompt.text
        assert plan.respond(prompt, action, at(16, 55)) == response
    plan = planner()
    plan.define(routine(language=language))
    for when in (at(), at(17, 30)):
        (prompt,) = plan.due_prompts(when)
        assert phrase in prompt.text
        assert prompt.language == language


@pytest.mark.parametrize(
    "changes",
    [
        {"id": ""},
        {"label": " "},
        {"steps": ()},
        {"steps": (" ",)},
        {"steps": ["Rest"]},
        {"timezone": "Mars/Olympus"},
        {"language": "fr"},
        {"start": "17:00"},
        {"start": time(17, tzinfo=UTC)},
        {"start": time(17, 0, 1)},
        {"duration_minutes": 0},
        {"duration_minutes": True},
        {"duration_minutes": 1441},
        {"transition_minutes": -1},
        {"transition_minutes": 61},
        {"decompression_minutes": -1},
        {"decompression_minutes": 181},
        {"weekdays": ()},
        {"weekdays": (7,)},
        {"weekdays": (True,)},
        {"weekdays": (2, 2)},
        {"enabled": "yes"},
    ],
)
def test_invalid_routine_configs_fail_closed(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="[Rr]outine|[Ww]eekdays"):
        routine(**changes)


def test_duplicate_definitions_do_not_reset_consent_or_delivery_state() -> None:
    plan = planner()
    plan.define(routine())
    with pytest.raises(ValueError, match="already"):
        plan.define(routine())


def test_missed_prompts_expire_without_a_catchup_burst() -> None:
    plan = planner()
    plan.define(routine())
    assert plan.due_prompts(at(18)) == ()


def test_naive_clock_is_rejected() -> None:
    plan = planner()
    plan.define(routine())
    with pytest.raises(ValueError, match="aware"):
        plan.due_prompts(datetime(2026, 12, 2, 17))


@pytest.mark.parametrize(
    ("action", "minutes"),
    [("invalid", 10), ("snooze", 0), ("snooze", True), ("snooze", 1441)],
)
def test_invalid_responses_leave_prompt_state_unchanged(
    action: str, minutes: int
) -> None:
    plan = planner()
    plan.define(routine())
    (prompt,) = plan.due_prompts(at())
    with pytest.raises(ValueError, match="Unknown routine response|Snooze"):
        plan.respond(prompt, action, at(), snooze_minutes=minutes)
    assert len(plan.due_prompts(at(17, 30))) == 1


@pytest.mark.parametrize(
    ("language", "phrase"),
    [("en", "When you're ready"), ("es", "Cuando quieras"), ("pt", "Quando quiser")],
)
def test_snoozed_transition_does_not_claim_start_is_still_in_future(
    language: str, phrase: str
) -> None:
    plan = planner()
    plan.define(routine(language=language))
    (prompt,) = plan.due_prompts(at(16, 55))
    plan.respond(prompt, "snooze", at(16, 55), snooze_minutes=10)
    prompts = plan.due_prompts(at(17, 5))
    (resumed,) = (prompt for prompt in prompts if prompt.kind == "transition")
    assert phrase in resumed.text


def test_snoozed_prompt_rechecks_channel_consent() -> None:
    config = ProactivityConfig(channels={CHECK_IN: ChannelConfig(enabled=True)})
    plan = planner(config=config)
    plan.define(routine())
    (prompt,) = plan.due_prompts(at())
    plan.respond(prompt, "snooze", at())
    config.channels[CHECK_IN].enabled = False
    assert plan.due_prompts(at(17, 10)) == ()


def test_snoozed_prompt_rechecks_quiet_hours() -> None:
    plan = planner()
    plan.define(routine(start=time(21, 55)))
    (prompt,) = plan.due_prompts(at(21, 55))
    plan.respond(prompt, "snooze", at(21, 55))
    assert plan.due_prompts(at(22, 5)) == ()


def test_boundary_matching_uses_unicode_casefold() -> None:
    plan = planner(model=Boundaries(initiation=["STRASSE"]))
    plan.define(routine(label="Straße"))
    assert plan.due_prompts(at()) == ()


def test_nonexistent_dst_start_is_not_shifted_into_another_time() -> None:
    plan = planner(
        config=ProactivityConfig(
            channels={CHECK_IN: ChannelConfig(True, QuietHours(0, 0))}
        )
    )
    plan.define(routine(start=time(2, 30), timezone="America/New_York"))
    assert plan.due_prompts(datetime(2026, 3, 8, 7, 30, tzinfo=UTC)) == ()


def test_fall_back_dst_start_emits_once() -> None:
    plan = planner(
        config=ProactivityConfig(
            channels={CHECK_IN: ChannelConfig(True, QuietHours(0, 0))}
        )
    )
    plan.define(routine(start=time(1, 30), timezone="America/New_York"))
    assert len(plan.due_prompts(datetime(2026, 11, 1, 5, 30, tzinfo=UTC))) == 1
    assert plan.due_prompts(datetime(2026, 11, 1, 6, 30, tzinfo=UTC)) == ()


def test_snooze_moves_later_prompts_in_the_same_occurrence() -> None:
    plan = planner()
    plan.define(routine())
    (prompt,) = plan.due_prompts(at())
    plan.respond(prompt, "snooze", at(), snooze_minutes=60)
    assert plan.due_prompts(at(17, 30)) == ()
    (resumed,) = plan.due_prompts(at(18))
    assert resumed.kind == "routine"
    (recovery,) = plan.due_prompts(at(18, 30))
    assert recovery.kind == "decompression"


def test_snoozed_transition_postpones_the_routine_start() -> None:
    plan = planner()
    plan.define(routine())
    (prompt,) = plan.due_prompts(at(16, 55))
    plan.respond(prompt, "snooze", at(16, 55), snooze_minutes=10)
    assert plan.due_prompts(at()) == ()
    (resumed,) = plan.due_prompts(at(17, 5))
    assert resumed.kind == "transition"
    (start,) = plan.due_prompts(at(17, 10))
    assert start.kind == "routine"


@pytest.mark.parametrize("enabled", ["false", 1, None])
def test_r129_channel_requires_boolean_consent_after_preference_edits(
    enabled: Any,
) -> None:
    config = ProactivityConfig(channels={CHECK_IN: ChannelConfig(True)})
    plan = planner(config=config)
    plan.define(routine())
    config.channels[CHECK_IN].enabled = enabled
    assert plan.due_prompts(at()) == ()


@pytest.mark.parametrize(
    "quiet",
    [
        QuietHours(25, 25),
        QuietHours(-1, 8),
        QuietHours(True, 8),
        QuietHours(22, cast(Any, "8")),
    ],
)
def test_r129_invalid_quiet_hours_fail_closed(quiet: Any) -> None:
    plan = planner(
        config=ProactivityConfig(channels={CHECK_IN: ChannelConfig(True, quiet)})
    )
    plan.define(routine(start=time(23)))
    assert plan.due_prompts(at(23)) == ()


def test_r129_owner_minute_quiet_hours_and_updates() -> None:
    settings: dict[str, Any] = {
        "enabled": True,
        "timezone": "UTC",
        "quiet_start": "17:01",
        "quiet_end": "17:03",
    }
    plan = daily.DailyStructure(Boundaries(), lambda: settings)
    plan.define(routine(start=time(17, 1)))
    assert plan.due_prompts(at(17, 2)) == ()
    assert len(plan.due_prompts(at(17, 3))) == 1
    settings["enabled"] = "false"
    assert plan.due_prompts(at(17, 3) + timedelta(days=1)) == ()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timezone", "Mars/Olympus"),
        ("quiet_start", "25:00"),
        ("quiet_end", "08:00:01"),
        ("quiet_start", True),
    ],
)
def test_r129_invalid_persisted_settings_fail_closed(field: str, value: Any) -> None:
    settings: dict[str, Any] = {
        "enabled": True,
        "timezone": "UTC",
        "quiet_start": "22:00",
        "quiet_end": "08:00",
    }
    settings[field] = value
    plan = daily.DailyStructure(Boundaries(), lambda: settings)
    plan.define(routine())
    assert plan.due_prompts(at()) == ()


@pytest.mark.parametrize("tier", ["storage", "initiation"])
@pytest.mark.parametrize(
    ("boundary", "label"),
    [("café", normalize("NFD", "café")), (normalize("NFD", "café"), "CAFÉ")],
)
def test_r129_canonical_unicode_boundaries(
    tier: str, boundary: str, label: str
) -> None:
    model = Boundaries()
    getattr(model, tier).append(boundary)
    plan = planner(model=model)
    if tier == "storage":
        with pytest.raises(ValueError, match="boundary"):
            plan.define(routine(label=label))
    else:
        plan.define(routine(label=label))
        assert plan.due_prompts(at()) == ()


def test_r129_new_storage_exclusion_purges_all_owned_content_and_state() -> None:
    model = Boundaries()
    plan = planner(model=model)
    plan.define(routine(label="Private café"))
    (prompt,) = plan.due_prompts(at())
    plan.respond(prompt, "snooze", at())
    model.storage.append("café")
    assert plan.due_prompts(at(17, 10)) == ()
    assert not vars(plan)["_routines"]
    assert not vars(plan)["_issued"]
    assert not vars(plan)["_seen"]
    assert not vars(plan)["_snoozed"]
    assert not vars(plan)["_skipped"]
    assert not vars(plan)["_delays"]
    assert not vars(plan)["_disabled"]
    model.storage.clear()
    assert plan.due_prompts(at() + timedelta(days=1)) == ()
    plan.define(routine(label="Private café"))
    assert len(plan.due_prompts(at() + timedelta(days=1))) == 1


def test_r129_new_storage_exclusion_purges_issued_template_text_even_when_disabled() -> (
    None
):
    model = Boundaries()
    config = ProactivityConfig(channels={CHECK_IN: ChannelConfig(True)})
    plan = planner(model=model, config=config)
    plan.define(routine())
    plan.due_prompts(at())
    config.channels[CHECK_IN].enabled = False
    model.storage.append("Choose only what fits today")
    assert plan.due_prompts(at(18)) == ()
    assert not vars(plan)["_routines"]
    assert not vars(plan)["_issued"]
    assert not vars(plan)["_disabled"]


@pytest.mark.parametrize("tier", ["storage", "initiation"])
def test_r129_boundaries_match_only_rendered_prompt_text(tier: str) -> None:
    model = Boundaries()
    plan = planner(model=model)
    plan.define(routine(label="Rest", steps=("Sit",)))
    getattr(model, tier).append("less sensory input")
    assert plan.due_prompts(at(17, 30)) == ()


def test_r129_first_poll_at_snoozed_start_emits_only_start() -> None:
    plan = planner()
    plan.define(routine())
    (prompt,) = plan.due_prompts(at(16, 55))
    plan.respond(prompt, "snooze", at(16, 55))
    assert [p.kind for p in plan.due_prompts(at(17, 10))] == ["routine"]


def test_r129_first_poll_after_short_routine_emits_only_recovery() -> None:
    plan = planner()
    plan.define(routine(duration_minutes=3, decompression_minutes=0))
    assert [p.kind for p in plan.due_prompts(at(17, 3))] == ["decompression"]


def test_r129_superseded_response_cannot_revive_transition() -> None:
    plan = planner()
    plan.define(routine())
    (transition,) = plan.due_prompts(at(16, 55))
    plan.due_prompts(at())
    plan.due_prompts(at(17, 30))
    with pytest.raises(ValueError, match="awaiting"):
        plan.respond(transition, "snooze", at(17, 31))
    assert plan.due_prompts(at(17, 41)) == ()


def test_r129_expired_response_rejected_without_an_intervening_poll() -> None:
    plan = planner()
    plan.define(routine())
    (transition,) = plan.due_prompts(at(16, 55))
    with pytest.raises(ValueError, match="awaiting"):
        plan.respond(transition, "snooze", at(17, 31))


def test_r129_completed_occurrence_state_does_not_accumulate() -> None:
    plan = planner()
    plan.define(routine())
    for day in range(100):
        now = at() + timedelta(days=day)
        (prompt,) = plan.due_prompts(now)
        plan.respond(prompt, "snooze", now)
        plan.due_prompts(now + timedelta(minutes=10))
        plan.due_prompts(now + timedelta(minutes=40))
        plan.due_prompts(now + timedelta(minutes=55))
    assert not vars(plan)["_issued"]
    assert not vars(plan)["_snoozed"]
    assert not vars(plan)["_delays"]
    assert not vars(plan)["_seen"]
    assert not vars(plan)["_skipped"]


def test_r129_opt_out_by_id_is_idempotent_without_an_issued_prompt() -> None:
    plan = planner()
    plan.define(routine())
    (prompt,) = plan.due_prompts(at())
    plan.respond(prompt, "snooze", at())
    assert plan.opt_out("evening") == "Routine prompts are off."
    assert plan.opt_out("evening") == "Routine prompts are off."
    assert plan.due_prompts(at(17, 10)) == ()
    assert plan.due_prompts(at() + timedelta(days=1)) == ()


@pytest.mark.parametrize(
    ("language", "phrase"),
    [("en", "1 minute."), ("es", "1 minuto."), ("pt", "1 minuto.")],
)
def test_r129_late_transition_uses_remaining_minutes_and_singular(
    language: str, phrase: str
) -> None:
    plan = planner()
    plan.define(routine(language=language))
    (prompt,) = plan.due_prompts(at(16, 59))
    assert phrase in prompt.text


def test_r129_concurrent_polls_reserve_one_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    barrier = Barrier(2)

    def coordinated_gate(
        channel: str,
        when: datetime,
        config: ProactivityConfig,
        *,
        topic: str | None = None,
        never_initiate: list[str] | None = None,
    ) -> bool:
        allowed = should_fire(
            channel, when, config, topic=topic, never_initiate=never_initiate
        )
        try:
            barrier.wait(timeout=1)
        except BrokenBarrierError:
            pass
        return allowed

    monkeypatch.setattr(daily, "should_fire", coordinated_gate)
    plan = planner()
    plan.define(routine())
    with ThreadPoolExecutor(2) as pool:
        reservations = list(pool.map(plan.due_prompts, (at(), at())))
    assert sum(len(prompts) for prompts in reservations) == 1


def test_r129_owner_zone_can_allow_contact_while_utc_is_quiet() -> None:
    settings: dict[str, Any] = {
        "enabled": True,
        "timezone": "America/New_York",
        "quiet_start": "22:00",
        "quiet_end": "08:00",
    }
    plan = daily.DailyStructure(Boundaries(), lambda: settings)
    plan.define(routine(start=time(10), timezone="Asia/Tokyo"))
    assert len(plan.due_prompts(at(1))) == 1


@pytest.mark.parametrize("edit", ["replace", "mutate"])
def test_r129b_channel_edit_cannot_mix_two_suppressed_settings(edit: str) -> None:
    before = ChannelConfig(True, QuietHours(22, 8))
    after = ChannelConfig(cast(Any, "false"), QuietHours(0, 0))
    for setting in (before, after):
        plan = planner(config=ProactivityConfig(channels={CHECK_IN: setting}))
        plan.define(routine(start=time(23)))
        assert plan.due_prompts(at(23)) == ()

    policy_read = Event()
    changed = Event()

    class ConcurrentBoundaries(Boundaries):
        def never_initiate_topics(self) -> list[str]:
            policy_read.set()
            assert changed.wait(5), "Preference edit did not finish"
            return []

    config = ProactivityConfig(channels={CHECK_IN: before})
    plan = planner(model=ConcurrentBoundaries(), config=config)
    plan.define(routine(start=time(23)))
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(plan.due_prompts, at(23))
        try:
            assert policy_read.wait(5), "Poll did not read its policy"
            if edit == "replace":
                config.channels[CHECK_IN] = after
            else:
                before.enabled = after.enabled
                before.quiet_hours = after.quiet_hours
        finally:
            changed.set()
        assert result.result(timeout=5) == ()
