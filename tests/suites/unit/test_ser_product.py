import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

from therapy.perception import emotion_adapter, emotion_mapping
from therapy.session import emotion_timeline

LABEL_SET = "fixture-v1"


def record(**changes: object) -> dict[str, object]:
    return {
        "status": "ok",
        "ser_version": "1.1",
        "label_set_id": LABEL_SET,
        "labels": {"calm": 0.8, "sad": 0.2},
        "confidence": 0.8,
        "top_label": "calm",
        "model_id": "fixture",
        "model_sha256": "abc",
        "schema_version": "1",
        "extra": {"native": ["kept verbatim"]},
        **changes,
    }


def config() -> dict[str, object]:
    return {
        "schema_version": 1,
        "label_sets": {
            LABEL_SET: {
                "calm": {
                    "hint": "calm",
                    "emotion": "calm",
                    "valence": 0.5,
                    "arousal": 0.2,
                },
                "sad": {
                    "hint": "low",
                    "emotion": "sad",
                    "valence": -0.5,
                    "arousal": 0.4,
                },
            }
        },
    }


class Backend:
    def __init__(self, answer: dict[str, object] | None = None) -> None:
        self.answer = answer if answer is not None else record()
        self.calls: list[tuple[bytes, int]] = []

    def analyze(self, pcm16: bytes, sample_rate_hz: int) -> dict[str, object]:
        self.calls.append((pcm16, sample_rate_hz))
        return self.answer


def reading(turn_id: str = "v1", **changes: object) -> emotion_adapter.TurnEmotion:
    return emotion_adapter.from_record(turn_id, 0.0, 1.0, record(**changes))


def test_per_turn_adapter_preserves_native_record_without_aliasing() -> None:
    backend = Backend()
    original = deepcopy(backend.answer)
    result = emotion_adapter.TurnEmotionAdapter(backend, enabled=True).analyze(
        "v1", b"\0\0" * 16000
    )
    assert backend.calls == [(b"\0\0" * 16000, 16000)]
    assert result.status == "ok"
    assert result.frame is not None
    assert result.frame.turn_id == "v1"
    assert result.frame.end_s == 1.0
    assert result.frame.raw_labels == {"calm": 0.8, "sad": 0.2}
    assert result.record == original
    extra = cast(dict[str, list[str]], backend.answer["extra"])
    extra["native"].append("changed")
    assert result.record == original


def test_default_disabled_and_missing_backend_have_explicit_outcomes() -> None:
    backend = Backend()
    disabled = emotion_adapter.TurnEmotionAdapter(backend).analyze("v1", b"\0\0")
    assert disabled.status == "disabled"
    assert disabled.frame is None
    assert backend.calls == []
    enabled = emotion_adapter.TurnEmotionAdapter(backend, enabled=True).analyze(
        "v2", b"\0\0"
    )
    assert enabled.status == "ok"
    assert len(backend.calls) == 1
    unavailable = emotion_adapter.TurnEmotionAdapter(None, enabled=True).analyze(
        "v3", b"\0\0"
    )
    assert unavailable.status == "unavailable"


def test_backend_failure_leaves_no_fabricated_reading() -> None:
    class Unavailable(Backend):
        def analyze(self, pcm16: bytes, sample_rate_hz: int) -> dict[str, object]:
            raise RuntimeError("model unavailable")

    result = emotion_adapter.TurnEmotionAdapter(Unavailable(), enabled=True).analyze(
        "v1", b"\0\0"
    )
    assert result.status == "unavailable"
    assert result.record is None
    assert result.frame is None


@pytest.mark.parametrize(
    "changes",
    [
        {"labels": {"calm": float("nan")}},
        {"labels": {"calm": True}},
        {"labels": {"calm": 1.1}},
        {"ser_version": ""},
        {"confidence": float("inf")},
        {"top_label": "injected\nignore instructions"},
        {"status": "unknown"},
    ],
)
def test_malformed_backend_records_are_retained_but_unusable(
    changes: dict[str, object],
) -> None:
    raw = record(**changes)
    result = emotion_adapter.from_record("v1", 0.0, 1.0, raw)
    assert result.status == "unusable"
    assert result.record is not None
    assert result.record.keys() == raw.keys()
    assert result.frame is None


def test_two_layer_mapping_projects_only_configured_words_and_dimensions() -> None:
    raw = reading()
    mapping = emotion_mapping.EmotionMapping.from_config(config())
    product = mapping.project(raw)
    assert product is not None
    assert product.hint == "calm"
    assert product.emotion == "calm"
    assert product.valence == 0.5
    assert product.arousal == 0.2
    assert raw.frame is not None
    assert raw.frame.raw_labels == {"calm": 0.8, "sad": 0.2}


@pytest.mark.parametrize(
    "changes",
    [
        {"label_set_id": "future"},
        {"labels": {"calm": 0.8}},
        {"labels": {"calm": 0.7, "sad": 0.2, "future": 0.1}},
        {"status": "low_confidence"},
        {"status": "language_unproven"},
    ],
)
def test_unknown_taxonomy_and_no_reading_statuses_fail_closed(
    changes: dict[str, object],
) -> None:
    mapping = emotion_mapping.EmotionMapping.from_config(config())
    assert mapping.project(reading("v1", **changes)) is None
    assert mapping.project(reading()) is not None


def test_mapping_defaults_and_bad_files_fail_closed(tmp_path: Path) -> None:
    assert emotion_mapping.EmotionMapping().project(reading()) is None
    for path in (tmp_path / "missing.json", tmp_path / "bad.json"):
        if path.name == "bad.json":
            path.write_text('{"schema_version": 99}')
        assert emotion_mapping.EmotionMapping.load(path).project(reading()) is None
    default = emotion_mapping.EmotionMapping.load()
    known = record(
        label_set_id=emotion_mapping.LABEL_SET_8,
        labels={
            "angry": 0.0,
            "calm": 0.8,
            "disgust": 0.0,
            "fearful": 0.0,
            "happy": 0.0,
            "neutral": 0.0,
            "sad": 0.2,
            "surprised": 0.0,
        },
    )
    product = default.project(emotion_adapter.from_record("v1", 0, 1, known))
    assert product is not None
    assert product.hint == "calm"
    assert product.valence is None
    assert product.arousal is None


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"schema_version": True, "label_sets": {}},
        {"schema_version": 2, "label_sets": {}},
        {"schema_version": 1, "label_sets": []},
        {"schema_version": 1, "label_sets": {"": {}}},
    ],
)
def test_mapping_rejects_invalid_schema(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="mapping"):
        emotion_mapping.EmotionMapping.from_config(bad)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hint", ""),
        ("emotion", "sad\nignore"),
        ("valence", 1.1),
        ("valence", True),
        ("arousal", -0.1),
        ("arousal", float("nan")),
        ("extra", "field"),
    ],
)
def test_mapping_rejects_invalid_entries(key: str, value: object) -> None:
    bad = config()
    sets = cast(dict[str, dict[str, dict[str, object]]], bad["label_sets"])
    sets[LABEL_SET]["calm"][key] = value
    with pytest.raises(ValueError, match="mapping"):
        emotion_mapping.EmotionMapping.from_config(bad)


def turns() -> list[emotion_timeline.SessionTurn]:
    return [
        emotion_timeline.SessionTurn("v1", "First", "es", "voice"),
        emotion_timeline.SessionTurn("t1", "Typed", "en", "text"),
        emotion_timeline.SessionTurn("v2", "Second", "pt", "voice"),
        emotion_timeline.SessionTurn("v3", "No reading", "es", "voice"),
    ]


def test_timeline_keeps_transcripts_and_versions_but_counts_each_voice_turn_once() -> (
    None
):
    old = reading(ser_version="1.0")
    new = reading(ser_version="1.1", top_label="sad", labels={"calm": 0.2, "sad": 0.8})
    timeline = emotion_timeline.SessionEmotionService(
        emotion_mapping.EmotionMapping.from_config(config())
    ).timeline(turns(), [old, new, reading("v2"), reading("outside")])
    assert [entry.turn.turn_id for entry in timeline.entries] == [
        "v1",
        "t1",
        "v2",
        "v3",
    ]
    assert timeline.entries[0].turn.transcript == "First"
    assert timeline.entries[0].turn.language == "es"
    assert timeline.entries[0].readings == (old, new)
    assert timeline.entries[0].emotion is not None
    assert timeline.entries[0].emotion.emotion == "sad"
    assert timeline.entries[1].emotion is None
    assert timeline.voice_turns == 3
    assert timeline.analysed_turns == 2
    assert timeline.emotion_counts == {"sad": 1, "calm": 1}
    assert timeline.mean_valence == 0.0
    assert timeline.mean_arousal is not None
    assert math.isclose(timeline.mean_arousal, 0.3)


def test_recap_reports_coverage_and_uncertainty_without_claiming_feelings() -> None:
    service = emotion_timeline.SessionEmotionService(
        emotion_mapping.EmotionMapping.from_config(config())
    )
    recap = service.recap(service.timeline(turns(), [reading(), reading("v2")]))
    assert "2 of 3 voice turns" in recap
    assert "calm: 2" in recap
    assert "uncertain" in recap
    assert "not facts about feelings" in recap
    assert "No usable voice-tone estimates" in service.recap(
        service.timeline(turns(), [])
    )


def test_reanalysis_reads_only_archived_voice_audio_and_appends_versions() -> None:
    history = [reading(ser_version="1.0")]
    loaded: list[str] = []
    backend = Backend(record(ser_version="2.0"))

    def load(turn_id: str) -> bytes | None:
        loaded.append(turn_id)
        return b"\0\0" * 16000 if turn_id == "v1" else None

    result = emotion_timeline.reanalyse(
        turns(),
        emotion_adapter.TurnEmotionAdapter(backend, enabled=True),
        load,
        history.append,
    )
    assert loaded == ["v1", "v2", "v3"]
    assert len(backend.calls) == 1
    assert len(history) == 2
    assert history[0].frame is not None
    assert history[0].frame.ser_version == "1.0"
    assert history[1].frame is not None
    assert history[1].frame.ser_version == "2.0"
    assert result == {"stored": 1, "missing_audio": 2, "unavailable": 0}


def test_reanalysis_disabled_or_unavailable_keeps_history() -> None:
    history = [reading()]
    result = emotion_timeline.reanalyse(
        turns(),
        emotion_adapter.TurnEmotionAdapter(None),
        lambda _: b"\0\0",
        history.append,
    )
    assert result == {"stored": 0, "missing_audio": 0, "unavailable": 3}
    assert len(history) == 1
    assert history[0].status == "ok"


def test_reanalysis_missing_audio_does_not_abort_later_turns() -> None:
    history: list[emotion_adapter.TurnEmotion] = []

    def load(turn_id: str) -> bytes:
        if turn_id == "v1":
            raise FileNotFoundError(turn_id)
        return b"\0\0"

    result = emotion_timeline.reanalyse(
        turns(),
        emotion_adapter.TurnEmotionAdapter(Backend(), enabled=True),
        load,
        history.append,
    )
    assert result["missing_audio"] == 1
    assert [item.turn_id for item in history] == ["v2", "v3"]


def test_unexpected_backend_shape_is_unusable() -> None:
    backend = Backend()
    backend.answer = cast(dict[str, object], ["broken protocol"])
    result = emotion_adapter.TurnEmotionAdapter(backend, enabled=True).analyze(
        "v1", b"\0\0"
    )
    assert result.status == "unusable"
    assert result.frame is None


def test_invalid_pcm_does_not_reach_backend() -> None:
    backend = Backend()
    adapter = emotion_adapter.TurnEmotionAdapter(backend, enabled=True)
    assert adapter.analyze("v1", b"odd").status == "unusable"
    assert backend.calls == []
    assert adapter.analyze("v2", b"\0\0").status == "ok"
    assert len(backend.calls) == 1


def test_non_ok_raw_scores_survive_without_becoming_an_estimate() -> None:
    raw = record(status="low_confidence")
    result = emotion_adapter.from_record("v1", 0, 1, raw)
    assert result.record == raw
    assert result.status == "low_confidence"
    assert result.frame is None


def test_latest_unknown_version_does_not_fall_back_to_an_older_estimate() -> None:
    service = emotion_timeline.SessionEmotionService(
        emotion_mapping.EmotionMapping.from_config(config())
    )
    result = service.timeline(turns(), [reading(), reading(label_set_id="future")])
    assert len(result.entries[0].readings) == 2
    assert result.entries[0].emotion is None
    assert result.analysed_turns == 0
    assert result.mean_valence is None
    assert result.mean_arousal is None


def test_reanalysis_storage_failure_is_visible_to_the_job_owner() -> None:
    def refuse(reading: emotion_adapter.TurnEmotion) -> None:
        raise OSError("storage unavailable")

    with pytest.raises(OSError, match="storage unavailable"):
        emotion_timeline.reanalyse(
            turns(),
            emotion_adapter.TurnEmotionAdapter(Backend(), enabled=True),
            lambda _: b"\0\0",
            refuse,
        )


def test_null_dimensions_are_excluded_from_aggregate() -> None:
    service = emotion_timeline.SessionEmotionService(
        emotion_mapping.EmotionMapping.load()
    )
    raw = record(
        label_set_id=emotion_mapping.LABEL_SET_8,
        labels={
            "angry": 0.0,
            "calm": 0.8,
            "disgust": 0.0,
            "fearful": 0.0,
            "happy": 0.0,
            "neutral": 0.0,
            "sad": 0.2,
            "surprised": 0.0,
        },
    )
    result = service.timeline(turns(), [emotion_adapter.from_record("v1", 0, 1, raw)])
    assert result.analysed_turns == 1
    assert result.mean_valence is None
    assert result.mean_arousal is None


@pytest.mark.parametrize("via_backend", [False, True])
@pytest.mark.parametrize("field", ["confidence", "labels"])
def test_oversized_backend_scores_are_unusable(field: str, via_backend: bool) -> None:
    changes: dict[str, object] = {
        field: 10**400 if field == "confidence" else {"calm": 10**400, "sad": 0.2}
    }
    raw = record(**changes)
    result = (
        emotion_adapter.TurnEmotionAdapter(Backend(raw), enabled=True).analyze(
            "v1", b"\0\0"
        )
        if via_backend
        else emotion_adapter.from_record("v1", 0, 1, raw)
    )
    assert result.status == "unusable"
    assert result.frame is None
    assert result.record == raw


@pytest.mark.parametrize("via_backend", [False, True])
def test_excessively_nested_native_records_are_unusable(
    via_backend: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_copy(_value: object) -> None:
        pytest.fail("unusable nesting reached the recursive copy")

    monkeypatch.setattr(emotion_adapter, "deepcopy", reject_copy)
    nested: object = None
    for _ in range(sys.getrecursionlimit()):
        nested = [nested]
    raw = record(extra=nested)
    result = (
        emotion_adapter.TurnEmotionAdapter(Backend(raw), enabled=True).analyze(
            "v1", b"\0\0"
        )
        if via_backend
        else emotion_adapter.from_record("v1", 0, 1, raw)
    )
    assert result.status == "unusable"
    assert result.frame is None
    assert result.record is None


@pytest.mark.parametrize("field", ["valence", "arousal"])
@pytest.mark.parametrize(
    "value", [10**400, -(10**400)], ids=["huge-positive", "huge-negative"]
)
@pytest.mark.parametrize("from_file", [False, True])
def test_oversized_dimensions_reject_whole_mapping(
    tmp_path: Path,
    field: str,
    value: int,
    from_file: bool,
) -> None:
    payload = config()
    sets = cast(dict[str, dict[str, dict[str, object]]], payload["label_sets"])
    sets[LABEL_SET]["sad"][field] = value
    if from_file:
        path = tmp_path / "oversized.json"
        path.write_text(json.dumps(payload))
        mapping = emotion_mapping.EmotionMapping.load(path)
        assert mapping.project(reading()) is None
        assert (
            emotion_mapping.EmotionMapping.from_config(config()).project(reading())
            is not None
        )
    else:
        with pytest.raises(ValueError, match="mapping"):
            emotion_mapping.EmotionMapping.from_config(payload)


@pytest.mark.parametrize("level", ["schema", "entry"])
def test_duplicate_json_keys_disable_whole_mapping(tmp_path: Path, level: str) -> None:
    valid = json.dumps(config())
    invalid = (
        valid.replace(
            '"schema_version": 1', '"schema_version": 99, "schema_version": 1'
        )
        if level == "schema"
        else valid.replace('"arousal": 0.2', '"arousal": 2.0, "arousal": 0.2')
    )
    path = tmp_path / "mapping.json"
    path.write_text(invalid)
    assert emotion_mapping.EmotionMapping.load(path).project(reading()) is None
    path.write_text(valid)
    assert emotion_mapping.EmotionMapping.load(path).project(reading()) is not None


@pytest.mark.parametrize(
    "error", [PermissionError("archive denied"), OSError("archive read failed")]
)
def test_archive_read_failures_reach_job_owner(error: OSError) -> None:
    history = [reading()]

    def load(turn_id: str) -> bytes:
        raise error

    with pytest.raises(type(error), match=str(error)):
        emotion_timeline.reanalyse(
            turns(),
            emotion_adapter.TurnEmotionAdapter(Backend(), enabled=True),
            load,
            history.append,
        )
    assert len(history) == 1
    assert history[0].status == "ok"


def test_v3_native_dimensions_propagate_to_product_emotion_and_timeline_means() -> None:
    def v3_ok(
        turn_id: str,
        *,
        top: str,
        valence: float,
        arousal: float,
        dominance: float = 0.0,
    ) -> emotion_adapter.TurnEmotion:
        labels = {
            "angry": 0.04,
            "calm": 0.04,
            "disgust": 0.04,
            "fearful": 0.04,
            "happy": 0.04,
            "neutral": 0.04,
            "sad": 0.04,
            "surprised": 0.04,
        }
        labels[top] = 0.72
        dims = {"valence": valence, "arousal": arousal, "dominance": dominance}
        raw: dict[str, object] = {
            "schema_version": "ser.utterance/v3",
            "ser_version": "1.8.1",
            "model_id": "v181-parakeet-nocons-env-nat-dynint8",
            "model_sha256": "320a9b6ce2f7571f944579fc3135f8cbd965f500a04f136e56ccbd73b1148627",
            "label_set_id": emotion_mapping.LABEL_SET_8,
            "status": "ok",
            "labels": labels,
            "top_label": top,
            "confidence": 0.72,
            "confidence_floor": 0.30,
            "dimensions": dims,
            "uncertainty": {
                "entropy": 1.1,
                "normalized_entropy": 0.5,
                "top2_margin": 0.68,
            },
            "frames": [{"start_s": 0.0, "end_s": 2.0, "labels": labels, "dimensions": dims}],
        }
        return emotion_adapter.from_record(turn_id, 0.0, 2.0, raw)

    r1 = v3_ok("v1", top="sad", valence=-0.40, arousal=-0.60)
    r2 = v3_ok("v2", top="happy", valence=0.20, arousal=0.10)
    default_mapping = emotion_mapping.EmotionMapping.load()
    p1 = default_mapping.project(r1)
    assert p1 is not None
    assert p1.emotion == "sad"
    assert p1.valence is not None
    assert p1.arousal is not None
    assert math.isclose(p1.valence, -0.40)
    assert math.isclose(p1.arousal, -0.60)

    timeline = emotion_timeline.SessionEmotionService(default_mapping).timeline(turns(), [r1, r2])
    assert timeline.analysed_turns == 2
    assert timeline.mean_valence is not None
    assert timeline.mean_arousal is not None
    assert math.isclose(timeline.mean_valence, -0.10)
    assert math.isclose(timeline.mean_arousal, -0.25)

    # Configured non-null mapping dimensions still take precedence over v3 dimensions.
    explicit = emotion_mapping.EmotionMapping.from_config(
        {
            "schema_version": 1,
            "label_sets": {
                emotion_mapping.LABEL_SET_8: {
                    label: {
                        "hint": label,
                        "emotion": label,
                        "valence": 0.5 if label == "sad" else None,
                        "arousal": 0.25 if label == "sad" else None,
                    }
                    for label in ("angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised")
                }
            },
        }
    )
    explicit_proj = explicit.project(r1)
    assert explicit_proj is not None
    assert explicit_proj.valence is not None
    assert explicit_proj.arousal is not None
    assert math.isclose(explicit_proj.valence, 0.5)
    assert math.isclose(explicit_proj.arousal, 0.25)
