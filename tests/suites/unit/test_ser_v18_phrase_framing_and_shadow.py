"""Unit tests for SER v1.8 phrase-framing StreamConfig wiring and staging shadow harness."""

from __future__ import annotations

import json
import sqlite3
import sys
import types
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest

from tests.utils.fake_ser import ser_record
from therapy.perception import ser_adapter, ser_streaming, ser_supervisor
from therapy.perception.ser_shadow import (
    DEFAULT_SHADOW_STREAM_CONFIG,
    ShadowTurnInput,
    compare_models_on_audio,
    format_shadow_report,
    read_turn_audio_manifest,
    run_shadow_comparison,
    steady_bucket,
    summarize_record,
)
from therapy.perception.ser_streaming import (
    _final_record,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.unit


@dataclass(frozen=True)
class _V18StreamConfig:
    min_duration_s: float = 0.3
    max_duration_s: float = 120.0
    silence_rms_dbfs: float = -60.0
    max_concurrent_streams: int = 4
    isolation: str = "inline"
    max_threads: int = 2
    frame_mode: str = "hop"
    phrase_pause_hops: int = 2
    phrase_min_active_hops: int = 4
    phrase_max_hops: int = 20


@dataclass(frozen=True)
class _LegacyStreamConfig:
    min_duration_s: float = 0.3
    max_duration_s: float = 120.0
    silence_rms_dbfs: float = -60.0
    max_concurrent_streams: int = 4
    isolation: str = "inline"
    max_threads: int = 2


class _RecordingSession:
    def __init__(self, record_factory: Any) -> None:
        self._record_factory = record_factory
        self.samples: list[int] = []
        self.closed = False

    def push_pcm(self, samples: npt.NDArray[np.float32], *, sample_rate_hz: int) -> None:
        del sample_rate_hz
        self.samples.append(int(samples.size))

    def finalize(self, *, reset: bool = False, language: str | None = None) -> dict[str, object]:
        del reset
        return {"record": self._record_factory(language, sum(self.samples))}

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _RecordingAnalyzer:
    def __init__(self, config: object, record_factory: Any) -> None:
        self.config = config
        self._record_factory = record_factory
        self.closed = False
        self.sessions: list[_RecordingSession] = []

    def open_stream(self, *, language: str | None) -> _RecordingSession:
        del language
        session = _RecordingSession(self._record_factory)
        self.sessions.append(session)
        return session

    def close(self) -> None:
        self.closed = True


def _write_wav(path: Path, samples: npt.NDArray[np.int16], *, rate: int = 16_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())


def test_analyser_settings_defaults_keep_phrase_options_unset_and_validate_opt_in(
    tmp_path: Path,
) -> None:
    base_env = {
        "THERAPY_SER_PYTHON": sys.executable,
        "THERAPY_SER_PROFILE": "medium",
        "THERAPY_SER_CACHE_DIR": str(tmp_path / "cache"),
        "THERAPY_DATA_DIR": str(tmp_path / "data"),
    }
    defaults = ser_adapter.analyser_settings(base_env)
    assert defaults is not None
    assert defaults.stream_frame_mode is None
    assert defaults.silence_rms_dbfs is None
    assert defaults.phrase_pause_hops is None
    assert defaults.phrase_min_active_hops is None
    assert defaults.phrase_max_hops is None

    opted_in = ser_adapter.analyser_settings(
        {
            **base_env,
            "THERAPY_SER_FRAME_MODE": "phrase",
            "THERAPY_SER_SILENCE_RMS_DBFS": "-45.0",
            "THERAPY_SER_PHRASE_PAUSE_HOPS": "2",
            "THERAPY_SER_PHRASE_MIN_ACTIVE_HOPS": "4",
            "THERAPY_SER_PHRASE_MAX_HOPS": "20",
        }
    )
    assert opted_in is not None
    assert opted_in.stream_frame_mode == "phrase"
    assert opted_in.silence_rms_dbfs == -45.0
    assert opted_in.phrase_pause_hops == 2
    assert opted_in.phrase_min_active_hops == 4
    assert opted_in.phrase_max_hops == 20


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("THERAPY_SER_FRAME_MODE", "utterance"),
        ("THERAPY_SER_SILENCE_RMS_DBFS", "1.5"),
        ("THERAPY_SER_SILENCE_RMS_DBFS", "nan"),
        ("THERAPY_SER_SILENCE_RMS_DBFS", "-inf"),
        ("THERAPY_SER_PHRASE_PAUSE_HOPS", "0"),
        ("THERAPY_SER_PHRASE_PAUSE_HOPS", "two"),
        ("THERAPY_SER_PHRASE_MIN_ACTIVE_HOPS", "0"),
        ("THERAPY_SER_PHRASE_MAX_HOPS", "0"),
    ],
)
def test_analyser_settings_rejects_invalid_phrase_framing_values(
    tmp_path: Path, key: str, value: str
) -> None:
    env = {
        "THERAPY_SER_PYTHON": sys.executable,
        "THERAPY_SER_PROFILE": "medium",
        "THERAPY_SER_CACHE_DIR": str(tmp_path / "cache"),
        "THERAPY_DATA_DIR": str(tmp_path / "data"),
        key: value,
    }
    assert ser_adapter.analyser_settings(env) is None


def test_analyser_settings_rejects_phrase_max_below_min_active_hops(tmp_path: Path) -> None:
    env = {
        "THERAPY_SER_PYTHON": sys.executable,
        "THERAPY_SER_PROFILE": "medium",
        "THERAPY_SER_CACHE_DIR": str(tmp_path / "cache"),
        "THERAPY_DATA_DIR": str(tmp_path / "data"),
        "THERAPY_SER_FRAME_MODE": "phrase",
        "THERAPY_SER_PHRASE_MIN_ACTIVE_HOPS": "6",
        "THERAPY_SER_PHRASE_MAX_HOPS": "4",
    }
    assert ser_adapter.analyser_settings(env) is None
    with pytest.raises(ValueError, match="invalid SER"):
        ser_supervisor.SerSupervisor.from_environment(env)


def test_load_ser_analyzers_forwards_phrase_framing_and_fails_closed_on_legacy_ser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_configs: list[object] = []

    def _unproven_factory(_lang: str | None, _n: int) -> dict[str, object]:
        return ser_record("language_unproven")

    class FakeStreamingAnalyzer:
        @staticmethod
        def load(*, config: object, **_kwargs: object) -> _RecordingAnalyzer:
            seen_configs.append(config)
            return _RecordingAnalyzer(config, _unproven_factory)

    fake_v18 = types.SimpleNamespace(
        StreamingAnalyzer=FakeStreamingAnalyzer,
        StreamConfig=_V18StreamConfig,
    )

    def _import_v18(name: str) -> object:
        return fake_v18 if name == "ser.api" else None

    monkeypatch.setattr(ser_streaming.importlib, "import_module", _import_v18)
    monkeypatch.setattr(
        "therapy.observability.inference_loads.install_inference_session_observer",
        lambda: None,
    )

    # 1. Opt-in phrase mode forwards all 5 validated fields into StreamConfig.
    model, batch, close_fn = ser_streaming.load_ser_analyzers(
        {
            "profile": "medium",
            "model_path": "/models/v18.ser",
            "stream_frame_mode": "phrase",
            "silence_rms_dbfs": -45.0,
            "phrase_pause_hops": 2,
            "phrase_min_active_hops": 4,
            "phrase_max_hops": 20,
        }
    )
    assert model is not None
    assert batch is None
    cfg = seen_configs[-1]
    assert isinstance(cfg, _V18StreamConfig)
    assert cfg.frame_mode == "phrase"
    assert cfg.silence_rms_dbfs == -45.0
    assert cfg.phrase_pause_hops == 2
    assert cfg.phrase_min_active_hops == 4
    assert cfg.phrase_max_hops == 20
    close_fn()

    # 2. Default (unset) stays backward-compatible with older ser.api.StreamConfig lacking frame_mode.
    fake_legacy = types.SimpleNamespace(
        StreamingAnalyzer=FakeStreamingAnalyzer,
        StreamConfig=_LegacyStreamConfig,
    )

    def _import_legacy(name: str) -> object:
        return fake_legacy if name == "ser.api" else None

    monkeypatch.setattr(ser_streaming.importlib, "import_module", _import_legacy)
    model_legacy, _, close_legacy = ser_streaming.load_ser_analyzers(
        {"profile": "medium", "model_path": "/models/v17.ser"}
    )
    assert model_legacy is not None
    assert isinstance(seen_configs[-1], _LegacyStreamConfig)
    close_legacy()

    # 3. Explicitly requesting phrase mode against legacy ser lacking frame_mode MUST fail closed.
    with pytest.raises(ValueError, match="frame_mode"):
        ser_streaming.load_ser_analyzers(
            {
                "profile": "medium",
                "model_path": "/models/v18.ser",
                "stream_frame_mode": "phrase",
            }
        )


def test_shadow_harness_compares_baseline_and_candidate_side_by_side_with_steady_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build two synthetic mono 16 kHz WAVs and a read-only SQLite turns DB.
    t = np.arange(16_000, dtype=np.float32) / 16_000.0
    voiced = (0.15 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    wav1 = tmp_path / "audio" / "turn1.wav"
    wav2 = tmp_path / "audio" / "turn2.wav"
    _write_wav(wav1, voiced)
    _write_wav(wav2, voiced)

    db_path = tmp_path / "therapy-v2.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE turns (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, "
            "language TEXT, audio_path TEXT)"
        )
        conn.execute(
            "INSERT INTO turns (id, session_id, role, language, audio_path) VALUES "
            "(1, 's1', 'user', 'pt', ?), (2, 's1', 'user', 'en', ?), "
            "(3, 's1', 'assistant', 'en', ?)",
            (str(wav1), str(wav2), str(wav1)),
        )

    manifest = read_turn_audio_manifest(db_path, data_dir=tmp_path)
    assert [(row.turn_id, row.language, row.audio_path) for row in manifest] == [
        (1, "pt", wav1),
        (2, "en", wav2),
    ]

    # Fake ser.api with distinct baseline (v1.7.0 calm-voice sad false alarm) vs candidate (v1.8 steady/happy).
    loaded_models: list[tuple[str, _V18StreamConfig]] = []

    def _v3_record(top: str, conf: float, frames_labels: list[str]) -> dict[str, object]:
        rec: dict[str, Any] = ser_record("ok", top_label=top, confidence=conf)
        rec["schema_version"] = "ser.utterance/v3"
        rec["confidence_floor"] = 0.3
        dims = {"valence": 0.1, "arousal": 0.0, "dominance": 0.1}
        rec["dimensions"] = dims
        rec["uncertainty"] = {"entropy": 1.1, "normalized_entropy": 0.5, "top2_margin": 0.25}
        rec["frames"] = [
            {
                "start_s": float(idx),
                "end_s": float(idx + 1),
                "labels": dict(
                    cast(dict[str, float], ser_record("ok", top_label=lbl, confidence=conf)["labels"])
                ),
                "dimensions": dims,
            }
            for idx, lbl in enumerate(frames_labels)
        ]
        return rec

    class FakeShadowStreamingAnalyzer:
        @staticmethod
        def load(
            *,
            profile: str,
            model_path: str,
            expected_sha256: str | None,
            config: _V18StreamConfig,
        ) -> _RecordingAnalyzer:
            del profile, expected_sha256
            loaded_models.append((model_path, config))
            is_candidate = "v18" in model_path

            def make_record(language: str | None, _samples: int) -> dict[str, object]:
                if not is_candidate:
                    return _v3_record("sad", 0.55, ["sad", "fearful"])
                if language == "pt":
                    return _v3_record("neutral", 0.72, ["calm", "neutral"])
                return _v3_record("happy", 0.81, ["neutral", "happy"])

            return _RecordingAnalyzer(config, make_record)

    fake_api = types.SimpleNamespace(
        StreamingAnalyzer=FakeShadowStreamingAnalyzer,
        StreamConfig=_V18StreamConfig,
    )

    def _import_shadow(name: str) -> object:
        return fake_api if name == "ser.api" else None

    monkeypatch.setattr("therapy.perception.ser_shadow.importlib.import_module", _import_shadow)

    baseline_path = tmp_path / "v170.ser"
    candidate_path = tmp_path / "v18d.ser"
    baseline_path.write_bytes(b"v170")
    candidate_path.write_bytes(b"v18d")

    report = run_shadow_comparison(
        manifest,
        baseline_model=baseline_path,
        candidate_model=candidate_path,
    )

    assert len(loaded_models) == 2
    assert loaded_models[0][1].frame_mode == "phrase"
    assert loaded_models[0][1].silence_rms_dbfs == DEFAULT_SHADOW_STREAM_CONFIG.silence_rms_dbfs
    assert loaded_models[1][1].phrase_max_hops == DEFAULT_SHADOW_STREAM_CONFIG.phrase_max_hops

    baseline_agg = cast(dict[str, object], report["baseline"])
    candidate_agg = cast(dict[str, object], report["candidate"])
    agreement = cast(dict[str, object], report["agreement"])
    turns = cast(list[dict[str, object]], report["turns"])

    assert report["turns_evaluated"] == 2
    assert baseline_agg["label_counts"] == {"sad": 2}
    assert candidate_agg["label_counts"] == {"neutral": 1, "happy": 1}
    assert candidate_agg["steady_bucket_counts"] == {"steady": 1, "happy": 1}
    assert baseline_agg["sad_fear_rate"] == 1.0
    assert candidate_agg["sad_fear_rate"] == 0.0
    assert agreement["steady_bucket_rate"] == 0.0
    assert len(turns) == 2
    assert cast(dict[str, object], turns[0]["candidate"])["validated_status"] == "ok"
    assert cast(dict[str, object], turns[0]["candidate"])["phrase_count"] == 2
    assert cast(dict[str, object], turns[1]["candidate"])["phrase_trajectory"] == ["steady", "happy"]

    rendered = format_shadow_report(report)
    assert "v18d.ser" in rendered
    assert "steady" in rendered
    assert json.dumps(report)

    # Sanity-check steady_bucket helper directly.
    assert steady_bucket("calm") == "steady"
    assert steady_bucket("neutral") == "steady"
    assert steady_bucket("sad") == "sad"
    assert steady_bucket(None) is None

    # Validate compare_models_on_audio handles low_confidence withheld scores without crashing.
    low_rec = summarize_record(
        {
            "schema_version": "ser.utterance/v3",
            "status": "low_confidence",
            "ser_version": "1.7.1",
            "model_id": "v18",
            "model_sha256": "0" * 64,
            "label_set_id": ser_adapter.LABEL_SET_8,
            "dimensions": {"valence": 0.0, "arousal": 0.0, "dominance": 0.0},
            "uncertainty": None,
            "unaccepted_model_output": {
                "scores": dict(
                    cast(dict[str, float], ser_record("ok", top_label="calm", confidence=0.4)["labels"])
                ),
                "confidence": 0.4,
                "language": "en",
                "dimensions": {"valence": 0.0, "arousal": 0.0, "dominance": 0.0},
            },
        }
    )
    assert low_rec["status"] == "low_confidence"
    assert low_rec["top_label"] is None
    assert low_rec["withheld_top_label"] == "calm"
    assert low_rec["withheld_bucket"] == "steady"


@pytest.mark.parametrize(
    ("status", "language"), [("low_confidence", "en"), ("language_unproven", "es")]
)
def test_withheld_phrase_scores_survive_finalize_without_becoming_accepted_labels(
    tmp_path: Path, status: str, language: str
) -> None:
    record: dict[str, Any] = ser_record(status, top_label="calm", confidence=0.75)
    dims = {"valence": 0.2, "arousal": 0.0, "dominance": 0.1}
    record.update(
        schema_version="ser.utterance/v3",
        confidence_floor=0.76,
        dimensions=dims if status == "low_confidence" else None,
        uncertainty=None,
    )
    record["unaccepted_model_output"]["dimensions"] = dims

    def finalize_record(lang: str | None, _samples: int) -> dict[str, object]:
        assert lang == language
        return record

    analyzer = _RecordingAnalyzer(DEFAULT_SHADOW_STREAM_CONFIG, finalize_record)
    session = analyzer.open_stream(language=None)
    assert _final_record(session, language, None) == record
    wav = tmp_path / "turn.wav"
    _write_wav(wav, np.ones(16_000, dtype=np.int16))
    report = compare_models_on_audio(
        [ShadowTurnInput(1, "s1", language, wav)],
        baseline_analyzer=analyzer,
        candidate_analyzer=analyzer,
        baseline_label="baseline",
        candidate_label="candidate",
    )
    turn = cast(list[dict[str, Any]], report["turns"])[0]
    summary = turn["candidate"]
    assert summary["validated_status"] == status
    assert summary["top_label"] is None
    assert summary["phrase_count"] == 0
    assert summary["phrase_trajectory"] == []
    assert summary["withheld_bucket"] == "steady"
    assert summary["withheld_confidence"] == 0.75
    assert cast(dict[str, object], report["candidate"])["label_counts"] == {}
    assert cast(dict[str, object], report["agreement"])["both_ok_turns"] == 0
