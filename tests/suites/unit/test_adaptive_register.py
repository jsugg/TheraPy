from __future__ import annotations

from dataclasses import replace
from importlib.util import find_spec
from typing import TYPE_CHECKING, cast

import pytest

from therapy.dialogue.policy import build_system_prompt
from therapy.perception.emotion import EmotionFrame
from therapy.perception.emotion_adapter import TurnEmotion, from_record
from therapy.perception.emotion_mapping import LABEL_SET_8, EmotionMapping
from therapy.voice import protocol

if TYPE_CHECKING:
    from therapy.dialogue.register import AdaptiveRegister, Register


LABELS = ("angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised")


def service() -> AdaptiveRegister:
    assert find_spec("therapy.dialogue.register") is not None, (
        "register service missing"
    )
    from therapy.dialogue.register import AdaptiveRegister

    return AdaptiveRegister(EmotionMapping.load())


def reading(label: str, *, confidence: float = 0.9) -> TurnEmotion:
    return from_record(
        "turn",
        0,
        1,
        {
            "status": "ok",
            "ser_version": "fixture",
            "label_set_id": LABEL_SET_8,
            "labels": {name: 0.9 if name == label else 0.01 for name in LABELS},
            "top_label": label,
            "confidence": confidence,
        },
    )


@pytest.mark.parametrize("label", ["angry", "fearful", "sad", "disgust"])
def test_distressed_voice_reduces_challenge_immediately(label: str) -> None:
    adapter = service()
    assert adapter.update(emotion=reading("happy"), grounded=True) == "neutral"
    assert adapter.update(emotion=reading("happy"), grounded=True) == "direct"
    assert adapter.update(emotion=reading(label), grounded=True) == "supportive"


@pytest.mark.parametrize(
    "text",
    [
        "I'm overwhelmed.",
        "I feel exhausted.",
        "I can't cope.",
        "Please slow down.",
        "Estoy desbordado.",
        "Me siento agotada.",
        "Estou sobrecarregado.",
        "Não consigo lidar com isto.",
    ],
)
def test_distress_text_wins_over_positive_prosody(text: str) -> None:
    assert (
        service().update(text=text, emotion=reading("happy"), grounded=True)
        == "supportive"
    )


@pytest.mark.parametrize(
    "text",
    [
        "I'm ready.",
        "I feel grounded.",
        "Estoy preparado.",
        "Estou pronta.",
    ],
)
def test_grounded_text_can_adapt_without_ser(text: str) -> None:
    adapter = service()
    assert adapter.update(text=text, grounded=True) == "neutral"
    assert adapter.update(text=text, grounded=True) == "direct"


@pytest.mark.parametrize("label", ["calm", "happy"])
def test_positive_prosody_needs_sustained_grounding(label: str) -> None:
    adapter = service()
    assert adapter.update(emotion=reading(label), grounded=True) == "neutral"
    assert adapter.update(emotion=reading(label), grounded=True) == "direct"


def test_happiness_does_not_establish_stable_ground_by_itself() -> None:
    adapter = service()
    for _ in range(3):
        assert adapter.update(text="I'm ready.", emotion=reading("happy")) == "neutral"


def test_losing_stable_ground_removes_challenge_immediately() -> None:
    adapter = service()
    adapter.update(emotion=reading("happy"), grounded=True)
    assert adapter.update(emotion=reading("happy"), grounded=True) == "direct"
    assert adapter.update(emotion=reading("happy"), grounded=False) == "neutral"


@pytest.mark.parametrize(
    "emotion",
    [
        None,
        TurnEmotion("turn", "disabled"),
        TurnEmotion("turn", "low_confidence"),
        TurnEmotion("turn", "timeout"),
        TurnEmotion("turn", "unusable"),
        reading("happy", confidence=0.4),
        reading("sad", confidence=0.4),
    ],
)
def test_unusable_ser_falls_back_and_clears_stale_challenge(
    emotion: TurnEmotion | None,
) -> None:
    adapter = service()
    adapter.update(emotion=reading("happy"), grounded=True)
    adapter.update(emotion=reading("happy"), grounded=True)
    assert adapter.update(emotion=emotion, grounded=True) == "neutral"
    assert adapter.update(emotion=reading("happy"), grounded=True) == "neutral"


def test_unmapped_taxonomy_does_not_enable_challenge() -> None:
    adapter = service()
    unsupported = from_record(
        "turn",
        0,
        1,
        {
            "status": "ok",
            "ser_version": "new",
            "label_set_id": "unknown",
            "labels": {"calm": 1.0},
            "top_label": "calm",
            "confidence": 1.0,
        },
    )
    for _ in range(3):
        assert adapter.update(emotion=unsupported, grounded=True) == "neutral"


def test_disabled_ser_still_allows_explicit_text_request_for_support() -> None:
    assert (
        service().update(text="I'm overwhelmed.", emotion=TurnEmotion("t", "disabled"))
        == "supportive"
    )


def test_single_positive_voice_turn_cannot_break_supportive_register() -> None:
    adapter = service()
    assert adapter.update(emotion=reading("sad")) == "supportive"
    assert adapter.update(emotion=reading("happy"), grounded=True) == "supportive"
    assert adapter.update(emotion=reading("sad")) == "supportive"
    assert adapter.update(emotion=reading("happy"), grounded=True) == "supportive"
    assert adapter.update(emotion=reading("happy"), grounded=True) == "direct"


def test_single_neutral_voice_turn_does_not_thrash_established_register() -> None:
    adapter = service()
    adapter.update(emotion=reading("sad"))
    assert adapter.update(emotion=reading("neutral")) == "supportive"
    assert adapter.update(emotion=reading("sad")) == "supportive"
    assert adapter.update(emotion=reading("neutral")) == "supportive"
    assert adapter.update(emotion=reading("neutral")) == "neutral"


def test_interrupted_readiness_does_not_accumulate() -> None:
    adapter = service()
    for _ in range(3):
        assert adapter.update(emotion=reading("happy"), grounded=True) == "neutral"
        assert adapter.update(emotion=reading("neutral"), grounded=True) == "neutral"


def test_register_history_is_owned_by_one_conversation() -> None:
    first, second = service(), service()
    first.update(emotion=reading("happy"), grounded=True)
    assert first.update(emotion=reading("happy"), grounded=True) == "direct"
    assert second.update(emotion=reading("happy"), grounded=True) == "neutral"


@pytest.mark.parametrize(
    "text",
    [
        "I'm not ready.",
        "I don't feel grounded.",
        "I'm not overwhelmed.",
        "My colleague is overwhelmed.",
        "A happy ending to the story.",
    ],
)
def test_negated_or_third_person_words_are_not_self_reports(text: str) -> None:
    adapter = service()
    for _ in range(3):
        assert adapter.update(text=text, grounded=True) == "neutral"


@pytest.mark.parametrize(
    ("register", "pace", "challenge", "avatar"),
    [
        ("supportive", "slow", "none", "supportive"),
        ("neutral", "steady", "low", "neutral"),
        ("direct", "brisk", "moderate", "engaged"),
    ],
)
def test_prompt_and_avatar_share_register_without_changing_persona(
    register: Register,
    pace: str,
    challenge: str,
    avatar: str,
) -> None:
    service()
    from therapy.dialogue.register import register_profile

    profile = register_profile(register)
    assert profile.pace == pace
    assert profile.challenge == challenge
    assert profile.avatar_state == avatar
    assert f"{pace} pace" in profile.instruction
    if challenge == "none":
        assert "do not challenge or confront" in profile.instruction
    elif challenge == "moderate":
        assert "moderate challenge tied to the user's own goals" in profile.instruction
    prompt = build_system_prompt("nico", register=register)
    assert profile.instruction in prompt
    assert "You are Nico." in prompt
    assert "Luna" not in prompt
    assert "never diagnose" in prompt
    assert "stop all coaching immediately" in prompt
    assert "Never use Markdown syntax" in prompt
    assert "Spanish, English, and Portuguese" in prompt
    assert "uncertain" in profile.instruction
    assert protocol.register_message(register) == {
        "type": "register",
        "register": register,
        "avatar_state": avatar,
    }
    assert protocol.presence_message("thinking") == {
        "type": "presence",
        "state": "thinking",
    }


def test_default_prompt_uses_neutral_register() -> None:
    service()
    from therapy.dialogue.register import register_profile

    assert register_profile("neutral").instruction in build_system_prompt()


@pytest.mark.parametrize(
    "text",
    [
        "I'm not ready.",
        "I don't feel ready.",
        "No estoy preparado.",
        "Não estou pronta.",
    ],
)
def test_explicit_lack_of_readiness_overrides_positive_prosody(text: str) -> None:
    adapter = service()
    adapter.update(emotion=reading("happy"), grounded=True)
    assert adapter.update(emotion=reading("happy"), grounded=True) == "direct"
    assert (
        adapter.update(text=text, emotion=reading("happy"), grounded=True) == "neutral"
    )


@pytest.mark.parametrize("text", ["I feel low.", "I'm ready but overwhelmed."])
def test_explicit_low_or_mixed_state_never_enables_challenge(text: str) -> None:
    adapter = service()
    for _ in range(2):
        assert (
            adapter.update(text=text, emotion=reading("happy"), grounded=True)
            == "supportive"
        )


@pytest.mark.parametrize(
    "text",
    [
        "I'm ready, but overwhelmed.",
        "I'm ready,but overwhelmed.",
        "I'm grounded; and overwhelmed.",
        "I feel energized, but exhausted.",
    ],
)
def test_clause_punctuation_does_not_hide_overload_from_direct_mode(text: str) -> None:
    adapter = service()
    adapter.update(emotion=reading("happy"), grounded=True)
    assert adapter.update(emotion=reading("happy"), grounded=True) == "direct"
    assert (
        adapter.update(text=text, emotion=reading("happy"), grounded=True)
        == "supportive"
    )


@pytest.mark.parametrize("text", ["I do not feel ready.", "I do not feel grounded."])
def test_expanded_readiness_negation_vetoes_positive_voice(text: str) -> None:
    adapter = service()
    adapter.update(emotion=reading("happy"), grounded=True)
    assert adapter.update(emotion=reading("happy"), grounded=True) == "direct"
    assert (
        adapter.update(text=text, emotion=reading("happy"), grounded=True) == "neutral"
    )


def contradictory_reading() -> TurnEmotion:
    return from_record(
        "turn",
        0,
        1,
        {
            "status": "ok",
            "ser_version": "fixture",
            "label_set_id": LABEL_SET_8,
            "labels": {name: 0.93 if name == "sad" else 0.01 for name in LABELS},
            "top_label": "happy",
            "confidence": 0.93,
        },
    )


def test_contradictory_ser_winner_cannot_establish_direct_mode() -> None:
    adapter = service()
    for _ in range(2):
        assert (
            adapter.update(emotion=contradictory_reading(), grounded=True) == "neutral"
        )


def test_contradictory_ser_winner_clears_current_and_pending_challenge() -> None:
    for established in (False, True):
        adapter = service()
        adapter.update(emotion=reading("happy"), grounded=True)
        if established:
            assert adapter.update(emotion=reading("happy"), grounded=True) == "direct"
        assert (
            adapter.update(emotion=contradictory_reading(), grounded=True) == "neutral"
        )
        assert adapter.update(emotion=reading("happy"), grounded=True) == "neutral"


@pytest.mark.parametrize("grounded", ["false", "true", 1, [True]])
def test_only_boolean_grounding_can_establish_direct_mode(grounded: object) -> None:
    adapter = service()
    for _ in range(2):
        assert (
            adapter.update(text="I'm ready.", grounded=cast(bool, grounded))
            == "neutral"
        )


@pytest.mark.parametrize("grounded", ["false", "true", 1, [True]])
def test_malformed_grounding_clears_existing_challenge(grounded: object) -> None:
    adapter = service()
    adapter.update(emotion=reading("happy"), grounded=True)
    assert adapter.update(emotion=reading("happy"), grounded=True) == "direct"
    assert (
        adapter.update(emotion=reading("happy"), grounded=cast(bool, grounded))
        == "neutral"
    )
    assert adapter.update(emotion=reading("happy"), grounded=True) == "neutral"


@pytest.mark.parametrize("text", [None, 42, ["I'm ready"], {"text": "I'm ready"}])
@pytest.mark.parametrize("established", [False, True])
def test_malformed_text_clears_current_and_pending_challenge(
    text: object,
    established: bool,
) -> None:
    adapter = service()
    adapter.update(emotion=reading("happy"), grounded=True)
    if established:
        assert adapter.update(emotion=reading("happy"), grounded=True) == "direct"
    assert adapter.update(text=cast(str, text), grounded=True) == "neutral"
    assert adapter.update(emotion=reading("neutral"), grounded=True) == "neutral"
    assert adapter.update(emotion=reading("happy"), grounded=True) == "neutral"


def malformed_emotions() -> list[object]:
    valid = reading("happy")
    assert valid.frame is not None
    assert valid.record is not None
    return [
        {"status": "ok"},
        replace(valid, record=cast(dict[str, object], [])),
        replace(valid, frame=cast(EmotionFrame, {"raw_labels": {"happy": 1.0}})),
        replace(valid, record={**valid.record, "labels": ["happy"]}),
        replace(valid, record={**valid.record, "top_label": ["happy"]}),
        replace(
            valid, frame=replace(valid.frame, raw_labels=cast(dict[str, float], []))
        ),
    ]


@pytest.mark.parametrize("emotion", malformed_emotions())
@pytest.mark.parametrize("established", [False, True])
def test_malformed_emotion_clears_current_and_pending_challenge(
    emotion: object,
    established: bool,
) -> None:
    adapter = service()
    adapter.update(emotion=reading("happy"), grounded=True)
    if established:
        assert adapter.update(emotion=reading("happy"), grounded=True) == "direct"
    assert (
        adapter.update(emotion=cast(TurnEmotion, emotion), grounded=True) == "neutral"
    )
    assert adapter.update(emotion=reading("neutral"), grounded=True) == "neutral"
    assert adapter.update(emotion=reading("happy"), grounded=True) == "neutral"


@pytest.mark.parametrize("emotion", malformed_emotions())
def test_malformed_emotion_preserves_independent_text_support(emotion: object) -> None:
    assert (
        service().update(text="I'm overwhelmed.", emotion=cast(TurnEmotion, emotion))
        == "supportive"
    )


def test_malformed_emotion_preserves_independent_grounded_text_readiness() -> None:
    adapter = service()
    for expected in ("neutral", "direct"):
        assert (
            adapter.update(
                text="I'm ready.",
                emotion=cast(TurnEmotion, {}),
                grounded=True,
            )
            == expected
        )


def test_malformed_text_preserves_independent_voice_support() -> None:
    assert (
        service().update(text=cast(str, None), emotion=reading("sad")) == "supportive"
    )


def test_malformed_text_preserves_independent_grounded_voice_readiness() -> None:
    adapter = service()
    for expected in ("neutral", "direct"):
        assert (
            adapter.update(
                text=cast(str, None),
                emotion=reading("happy"),
                grounded=True,
            )
            == expected
        )


def _v3_dist(**overrides: float) -> dict[str, float]:
    missing = [lbl for lbl in LABELS if lbl not in overrides]
    each = (1.0 - sum(overrides.values())) / len(missing) if missing else 0.0
    scores = {lbl: overrides.get(lbl, each) for lbl in LABELS}
    top = max(scores, key=lambda lbl: scores[lbl])
    scores[top] += 1.0 - sum(scores.values())
    return scores


def _v3_reading(
    frames_spec: list[tuple[float, float, dict[str, float], dict[str, float]]],
) -> TurnEmotion:
    weights = [end - start for start, end, _, _ in frames_spec]
    total_w = sum(weights)
    labels = {
        lbl: sum(w * sc[lbl] for w, (_, _, sc, _) in zip(weights, frames_spec, strict=True)) / total_w
        for lbl in LABELS
    }
    top = max(LABELS, key=lambda lbl: labels[lbl])
    labels[top] += 1.0 - sum(labels.values())
    dims = {
        ax: sum(w * d[ax] for w, (_, _, _, d) in zip(weights, frames_spec, strict=True)) / total_w
        for ax in ("valence", "arousal", "dominance")
    }
    ranked = sorted(labels.values(), reverse=True)
    record: dict[str, object] = {
        "schema_version": "ser.utterance/v3",
        "ser_version": "1.8.1",
        "model_id": "v181-parakeet-nocons-env-nat-dynint8",
        "model_sha256": "320a9b6ce2f7571f944579fc3135f8cbd965f500a04f136e56ccbd73b1148627",
        "label_set_id": LABEL_SET_8,
        "status": "ok",
        "labels": labels,
        "top_label": top,
        "confidence": labels[top],
        "confidence_floor": 0.30,
        "dimensions": dims,
        "uncertainty": {
            "entropy": 1.2,
            "normalized_entropy": 0.58,
            "top2_margin": ranked[0] - ranked[1],
        },
        "frames": [
            {"start_s": start, "end_s": end, "labels": sc, "dimensions": d}
            for start, end, sc, d in frames_spec
        ],
    }
    result = from_record("turn-v3", 0.0, frames_spec[-1][1], record)
    assert result.status == "ok"
    return result


def test_v3_split_negative_and_late_shift_soften_register_below_legacy_0_7_gate() -> None:
    adapter = service()
    # Two clear_pos v3 turns (~0.45 happy confidence, below legacy 0.70 gate) establish direct mode when grounded.
    pos_scores = _v3_dist(happy=0.45, surprised=0.05, neutral=0.30, calm=0.12)
    pos_dims = {"valence": 0.30, "arousal": -0.25, "dominance": 0.08}
    assert adapter.update(emotion=_v3_reading([(0.0, 2.0, pos_scores, pos_dims)]), grounded=True) == "neutral"
    assert adapter.update(emotion=_v3_reading([(0.0, 2.0, pos_scores, pos_dims)]), grounded=True) == "direct"

    # Split-negative v3 reading where top_label is neutral (0.35) but p_neg=0.57 -> softens immediately to supportive.
    split_neg = _v3_reading(
        [
            (
                0.0,
                2.5,
                _v3_dist(neutral=0.35, sad=0.28, angry=0.21, fearful=0.05, disgust=0.03, calm=0.04),
                {"valence": -0.28, "arousal": -0.55, "dominance": -0.04},
            )
        ]
    )
    assert adapter.update(emotion=split_neg, grounded=True) == "supportive"

    # Re-establish direct, then send a mostly steady turn with a late heavy sad shift -> softens immediately.
    adapter.update(emotion=_v3_reading([(0.0, 2.0, pos_scores, pos_dims)]), grounded=True)
    assert adapter.update(emotion=_v3_reading([(0.0, 2.0, pos_scores, pos_dims)]), grounded=True) == "direct"
    steady_sc = _v3_dist(neutral=0.46, calm=0.34)
    steady_d = {"valence": 0.02, "arousal": -0.38, "dominance": 0.02}
    late_sad = _v3_reading(
        [
            (0.0, 3.0, steady_sc, steady_d),
            (3.2, 6.2, steady_sc, steady_d),
            (
                6.5,
                8.5,
                _v3_dist(sad=0.46, angry=0.10, fearful=0.05, disgust=0.02, neutral=0.22, calm=0.10),
                {"valence": -0.34, "arousal": -0.60, "dominance": -0.05},
            ),
        ]
    )
    assert adapter.update(emotion=late_sad, grounded=True) == "supportive"

    # Leaving supportive requires two consecutive steady turns (hysteresis), and steady never enters direct.
    steady_turn = _v3_reading([(0.0, 2.5, steady_sc, steady_d)])
    assert adapter.update(emotion=steady_turn, grounded=True) == "supportive"
    assert adapter.update(emotion=steady_turn, grounded=True) == "neutral"
    assert adapter.update(emotion=steady_turn, grounded=True) == "neutral"
