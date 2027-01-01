"""Unit tests for SER v1.8 phrase-framing StreamConfig wiring and staging shadow harness."""

from __future__ import annotations

import importlib
import io
import json
import os
import sqlite3
import sys
import types
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest

from tests.utils.fake_ser import ser_record
from therapy.perception import (
    ser_adapter,
    ser_child,
    ser_shadow,
    ser_streaming,
    ser_supervisor,
)
from therapy.perception.ser_shadow import (
    DEFAULT_SHADOW_STREAM_CONFIG,
    ShadowStreamConfig,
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


@dataclass(frozen=True)
class _LegacyAnalysisConfig:
    min_duration_s: float
    max_duration_s: float
    isolation: str
    max_threads: int
    timeout_floor_s: float = 10.0
    timeout_per_audio_second: float = 2.0
    worker_start_timeout_s: float = 60.0
    worker_nice: int = 5
    silence_rms_dbfs: float = -60.0


_PHRASE: dict[str, Any] = {
    "frame_mode": "phrase",
    "silence_rms_dbfs": -45.0,
    "phrase_pause_hops": 2,
    "phrase_min_active_hops": 4,
    "phrase_max_hops": 20,
}


def _analysis_config(**kwargs: object) -> dict[str, object]:
    return kwargs


def _child_options(tmp_path: Path, **options: object) -> dict[str, Any]:
    env = {
        "THERAPY_SER_PYTHON": sys.executable,
        "THERAPY_SER_CACHE_DIR": str(tmp_path / "cache"),
        "THERAPY_DATA_DIR": str(tmp_path / "data"),
        **{f"THERAPY_SER_{key.upper()}": str(value) for key, value in options.items()},
    }
    analyser = ser_adapter.analyser_from_environment(env)
    assert isinstance(analyser, ser_adapter.SubprocessAnalyser)
    return json.loads(analyser._command[-1])  # pyright: ignore[reportPrivateUsage]


def test_analyser_explicit_options_override_environment(tmp_path: Path) -> None:
    analyser = ser_adapter.analyser_from_environment(
        {
            "THERAPY_SER_PYTHON": sys.executable,
            "THERAPY_SER_CACHE_DIR": str(tmp_path / "cache"),
            "THERAPY_SER_FRAME_MODE": "window",
        },
        **_PHRASE,
    )
    assert isinstance(analyser, ser_adapter.SubprocessAnalyser)
    options = json.loads(analyser._command[-1])  # pyright: ignore[reportPrivateUsage]
    assert {key: options[key] for key in _PHRASE} == _PHRASE


def test_window_setting_reaches_child(tmp_path: Path) -> None:
    assert _child_options(tmp_path, frame_mode="window")["frame_mode"] == "window"


def test_subprocess_phrase_options_are_opt_in(tmp_path: Path) -> None:
    defaults = _child_options(tmp_path)
    assert not defaults.keys() & _PHRASE.keys()
    assert _child_options(tmp_path, **_PHRASE) == {**defaults, **_PHRASE}


@pytest.mark.parametrize("mode_key", ["frame_mode", "stream_frame_mode", "legacy"])
def test_ser_child_phrase_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode_key: str
) -> None:
    options = {**_child_options(tmp_path), **_PHRASE}
    if mode_key == "stream_frame_mode":
        options[mode_key] = options.pop("frame_mode")
    load = Mock()
    api = types.SimpleNamespace(
        AnalysisConfig=_LegacyAnalysisConfig
        if mode_key == "legacy"
        else _analysis_config,
        AnalysisModelUnavailableError=LookupError,
        AnalysisUsageError=ValueError,
        UtteranceAnalyzer=types.SimpleNamespace(load=load),
    )
    monkeypatch.setitem(sys.modules, "ser.api", api)
    protocol = io.StringIO()
    child_os = types.SimpleNamespace(**vars(os))
    child_os.environ = {}
    child_os.dup = Mock()
    child_os.dup2 = Mock()
    child_os.fdopen = Mock(return_value=protocol)
    child_os.killpg = Mock()
    monkeypatch.setattr(ser_child, "os", child_os)
    monkeypatch.setattr(
        ser_child,
        "sys",
        types.SimpleNamespace(
            argv=["ser_child.py", json.dumps(options)], stdin=io.StringIO()
        ),
    )
    monkeypatch.setattr(ser_child, "arm_owner_death_signal", Mock())
    monkeypatch.setattr(ser_child, "_lower_the_workers", Mock(return_value={}))
    with (tmp_path / "lock").open("wb") as lock:
        child_os.open = Mock(return_value=lock.fileno())
        result = ser_child.main()
    if mode_key == "legacy":
        assert result == 3
        assert json.loads(protocol.getvalue()) == {
            "ready": False,
            "error": "model_load",
        }
        load.assert_not_called()
    else:
        assert result == 0
        config = load.call_args.kwargs["config"]
        assert {key: config[key] for key in _PHRASE} == _PHRASE
        assert config["schema_version"] == "ser.utterance/v3"


class _ModelLoadError(Exception):
    pass


@pytest.fixture
def parakeet_api(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    api = types.SimpleNamespace(
        AnalysisModelLoadError=_ModelLoadError,
        StreamConfig=_V18StreamConfig,
        StreamingAnalyzer=types.SimpleNamespace(
            load=Mock(
                side_effect=_ModelLoadError(
                    "StreamingAnalyzer requires a streaming model artifact (got onnx-fastconformer-int8)"
                )
            )
        ),
        AnalysisConfig=_analysis_config,
        UtteranceAnalyzer=types.SimpleNamespace(load=Mock()),
    )
    monkeypatch.setitem(sys.modules, "ser.api", api)
    monkeypatch.setattr(
        "therapy.observability.inference_loads.install_inference_session_observer",
        lambda: None,
    )
    monkeypatch.delenv("SER_STREAM_FRONTEND_ONNX_PATH", raising=False)
    monkeypatch.delenv("SER_STREAM_STEP_ONNX_PATH", raising=False)
    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", "original.onnx")
    return api


def test_parakeet_fallback_preserves_phrase_config(
    parakeet_api: types.SimpleNamespace,
) -> None:
    options = {**_PHRASE, "model_path": "parakeet.ser", "start_timeout_s": 41}
    options["stream_frame_mode"] = options.pop("frame_mode")
    stream, batch, close = ser_streaming.load_ser_analyzers(options)
    assert stream is None
    assert batch is not None
    close()
    parakeet_api.StreamingAnalyzer.load.assert_called_once()
    config = parakeet_api.UtteranceAnalyzer.load.call_args.kwargs["config"]
    assert {key: config[key] for key in _PHRASE} == _PHRASE
    assert config["schema_version"] == "ser.utterance/v3"
    assert config["worker_start_timeout_s"] == 41


class ModelProfileMismatch(_ModelLoadError):
    pass


@pytest.mark.parametrize("pin", ["environment", "options", "stream", "default"])
def test_implicit_fast_retries_parakeet_with_medium_pin(
    parakeet_api: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch, pin: str
) -> None:
    monkeypatch.delenv("THERAPY_SER_MODEL_SHA256", raising=False)
    fast_sha = ser_adapter._FAST_MODEL_SHA256  # pyright: ignore[reportPrivateUsage]
    expected = None if pin == "default" else "a" * 64
    options = {
        "profile": "fast",
        "profile_configured": False,
        "model_path": "parakeet.ser",
        "expected_sha256": expected if pin in ("environment", "options") else fast_sha,
        "stream_frame_mode": "phrase",
    }
    if pin == "environment":
        monkeypatch.setenv("THERAPY_SER_MODEL_SHA256", "a" * 64)
    if pin == "stream":
        options["stream_expected_sha256"] = expected

    def load(*, profile: str, expected_sha256: str | None, **kwargs: Any) -> Mock:
        if expected_sha256 == fast_sha:
            raise _ModelLoadError("The model digest does not match.")
        if profile == "fast":
            raise ModelProfileMismatch()
        assert expected_sha256 == expected
        assert kwargs["config"]["frame_mode"] == "phrase"
        return Mock(spec=["analyze", "close"])

    batch_load = parakeet_api.UtteranceAnalyzer.load
    batch_load.side_effect = load
    stream, batch, close = ser_streaming.load_ser_analyzers(options)
    assert stream is None
    assert batch is not None
    close()
    assert [call.kwargs["profile"] for call in batch_load.call_args_list] == ["fast", "medium"]


def test_implicit_fast_artifact_keeps_default_pin(
    parakeet_api: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_SER_MODEL_SHA256", raising=False)
    parakeet_api.StreamingAnalyzer.load.side_effect = ModelProfileMismatch()
    fast_sha = ser_adapter._FAST_MODEL_SHA256  # pyright: ignore[reportPrivateUsage]
    _, batch, close = ser_streaming.load_ser_analyzers(
        {
            "profile": "fast",
            "profile_configured": False,
            "model_path": "fast.ser",
            "expected_sha256": fast_sha,
        }
    )
    assert batch is not None
    close()
    batch_load = parakeet_api.UtteranceAnalyzer.load
    batch_load.assert_called_once()
    assert batch_load.call_args.kwargs["profile"] == "fast"
    assert batch_load.call_args.kwargs["expected_sha256"] == fast_sha


def test_explicit_fast_rejects_parakeet(parakeet_api: types.SimpleNamespace) -> None:
    batch_load = parakeet_api.UtteranceAnalyzer.load
    batch_load.side_effect = ModelProfileMismatch()
    with pytest.raises(ModelProfileMismatch):
        ser_streaming.load_ser_analyzers(
            {"profile": "fast", "profile_configured": True, "model_path": "parakeet.ser"}
        )
    batch_load.assert_called_once()
    assert batch_load.call_args.kwargs["profile"] == "fast"


def test_window_skips_streaming(
    parakeet_api: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    options = {"model_path": "parakeet.ser", "stream_frame_mode": "window"}
    _, batch, close = ser_streaming.load_ser_analyzers(options)
    assert batch is not None
    close()
    parakeet_api.StreamingAnalyzer.load.assert_not_called()
    assert (
        parakeet_api.UtteranceAnalyzer.load.call_args.kwargs["config"]["frame_mode"]
        == "window"
    )
    monkeypatch.setenv("SER_STREAM_STEP_ONNX_PATH", "step.onnx")
    with pytest.raises(ValueError, match="only valid for UtteranceAnalyzer"):
        ser_streaming.load_ser_analyzers(options)


def test_batch_rejects_hop_mode(parakeet_api: types.SimpleNamespace) -> None:
    with pytest.raises(ValueError, match="hop"):
        ser_streaming.load_ser_analyzers({"stream_frame_mode": "hop"})
    parakeet_api.UtteranceAnalyzer.load.assert_not_called()


def test_legacy_batch_rejects_explicit_phrase_mode(
    parakeet_api: types.SimpleNamespace,
) -> None:
    parakeet_api.AnalysisConfig = _LegacyAnalysisConfig
    with pytest.raises(ValueError, match="frame_mode"):
        ser_streaming.load_ser_analyzers({"stream_frame_mode": "phrase"})
    with pytest.raises(ValueError, match="frame_mode"):
        run_shadow_comparison(
            [], baseline_model=Path("a.ser"), candidate_model=Path("b.ser")
        )
    parakeet_api.UtteranceAnalyzer.load.assert_not_called()


@pytest.mark.parametrize("mode", ["phrase", "window", "hop"])
def test_shadow_mixed_analyzers(
    tmp_path: Path, parakeet_api: types.SimpleNamespace, mode: Literal["phrase", "window", "hop"]
) -> None:
    pcm = np.tile(np.array([-32768, 0, 16384, 32767], dtype=np.int16), 4000)
    wav = tmp_path / "turn.wav"
    _write_wav(wav, pcm)
    turns = [ShadowTurnInput(i, "s", lang, wav) for i, lang in enumerate(("pt", "en"))]
    baseline = _RecordingAnalyzer(None, Mock(return_value=ser_record()))
    stream_load = parakeet_api.StreamingAnalyzer.load
    stream_load.side_effect = [baseline, stream_load.side_effect]
    candidate = Mock(spec=["analyze", "close"])
    candidate.analyze.return_value = ser_record(top_label="happy")
    stream_mode = "phrase" if mode == "phrase" else "hop"
    batch_mode = "phrase" if mode == "phrase" else "window"

    def load(**kwargs: Any) -> object:
        if kwargs["model_path"] == "stream.ser":
            raise _ModelLoadError("UtteranceAnalyzer cannot load a streaming artifact")
        assert os.environ["SER_MEDIUM_ONNX_PATH"] == "dyn.onnx"
        assert kwargs["expected_sha256"] == "b" * 64
        config = kwargs["config"]
        assert {key: config[key] for key in _PHRASE} == {**_PHRASE, "frame_mode": batch_mode}
        assert config["schema_version"] == "ser.utterance/v3"
        assert config["isolation"] == "inline"
        return candidate

    parakeet_api.UtteranceAnalyzer.load.side_effect = load
    report = run_shadow_comparison(
        turns,
        baseline_model=Path("stream.ser"),
        candidate_model=Path("parakeet.ser"),
        candidate_onnx_path=Path("dyn.onnx"),
        candidate_sha256="b" * 64,
        stream_config=ShadowStreamConfig(frame_mode=mode),
    )
    assert os.environ["SER_MEDIUM_ONNX_PATH"] == "original.onnx"
    assert [call.kwargs["config"].frame_mode for call in stream_load.call_args_list] == [
        stream_mode,
        stream_mode,
    ]
    assert cast(dict[str, object], report["stream_config"])["frame_mode"] == mode
    assert report["baseline_analyzer_kind"] == "streaming"
    assert report["candidate_analyzer_kind"] == "utterance"
    assert report["baseline_effective_frame_mode"] == stream_mode
    assert report["candidate_effective_frame_mode"] == batch_mode
    assert cast(dict[str, object], report["agreement"])["both_ok_turns"] == 2
    assert cast(dict[str, object], report["candidate"])["label_counts"] == {"happy": 2}
    rendered = format_shadow_report(report)
    assert f"`stream.ser` (streaming, frame_mode={stream_mode})" in rendered
    assert f"`parakeet.ser` (utterance, frame_mode={batch_mode})" in rendered
    assert baseline.closed
    assert len(baseline.sessions) == 2
    candidate.close.assert_called_once()
    assert candidate.analyze.call_count == 2
    for call, turn in zip(candidate.analyze.call_args_list, turns, strict=True):
        assert call.kwargs == {"sample_rate_hz": 16_000, "language": turn.language}
        assert call.args[0].dtype == np.float32
        np.testing.assert_array_equal(
            call.args[0], pcm.astype(np.float32) / np.float32(32768)
        )


@pytest.mark.parametrize(
    ("side", "status"), [("baseline", "low_confidence"), ("candidate", "unusable")]
)
def test_shadow_excludes_raw_ok_rejected_by_core(tmp_path: Path, side: str, status: str) -> None:
    wav = tmp_path / "turn.wav"
    _write_wav(wav, np.ones(16_000, dtype=np.int16))
    record: dict[str, Any] = ser_record(confidence=0.45)
    record.update(
        schema_version="ser.utterance/v3",
        confidence_floor=None,
        uncertainty={"entropy": 1.1, "normalized_entropy": 0.5, "top2_margin": 0.25},
    )
    record["frames"][0]["dimensions"] = None
    if status == "unusable":
        record["model_sha256"] = "invalid"
    rejected = _RecordingAnalyzer(None, Mock(return_value=record))
    accepted = _RecordingAnalyzer(None, Mock(return_value=ser_record()))
    report = compare_models_on_audio(
        [ShadowTurnInput(1, "s", "en", wav)],
        baseline_analyzer=rejected if side == "baseline" else accepted,
        candidate_analyzer=rejected if side == "candidate" else accepted,
        baseline_label="baseline",
        candidate_label="candidate",
    )
    summary = cast(dict[str, object], report[side])
    assert summary["ok_turns"] == 0
    assert summary["status_counts"] == {status: 1}
    assert summary["raw_status_counts"] == {"ok": 1}
    assert summary["label_counts"] == {}
    assert summary["steady_bucket_counts"] == {}
    assert summary["sad_fear_rate"] == 0.0
    assert report["agreement"] == {
        "both_ok_turns": 0,
        "raw_label_rate": 0.0,
        "steady_bucket_rate": 0.0,
    }


@pytest.mark.parametrize("mode", ["window", "phrase"])
def test_shadow_restores_unset_path_on_load_failure(
    parakeet_api: types.SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["window", "phrase"],
) -> None:
    monkeypatch.delenv("SER_MEDIUM_ONNX_PATH")

    def fail(**kwargs: Any) -> None:
        assert os.environ["SER_MEDIUM_ONNX_PATH"] == "base.onnx"
        assert kwargs["config"]["frame_mode"] == mode
        raise _ModelLoadError("bad digest")

    parakeet_api.UtteranceAnalyzer.load.side_effect = fail
    with pytest.raises(_ModelLoadError, match="bad digest"):
        run_shadow_comparison(
            [],
            baseline_model=Path("base.ser"),
            candidate_model=Path("candidate.ser"),
            baseline_onnx_path=Path("base.onnx"),
            stream_config=ShadowStreamConfig(frame_mode=mode),
        )
    assert "SER_MEDIUM_ONNX_PATH" not in os.environ
    parakeet_api.StreamingAnalyzer.load.assert_called_once()


def test_shadow_cli_window_and_onnx_paths(
    monkeypatch: pytest.MonkeyPatch, parakeet_api: types.SimpleNamespace
) -> None:
    paths: list[str] = []

    def load(**kwargs: Any) -> object:
        assert kwargs["config"]["frame_mode"] == "window"
        paths.append(os.environ["SER_MEDIUM_ONNX_PATH"])
        return Mock(spec=["analyze", "close"])

    parakeet_api.UtteranceAnalyzer.load.side_effect = load
    monkeypatch.setattr(ser_shadow, "read_turn_audio_manifest", Mock(return_value=[]))
    assert (
        ser_shadow._main(  # pyright: ignore[reportPrivateUsage]
            [
                "--db",
                "turns.db",
                "--frame-mode",
                "window",
                "--baseline-model",
                "base.ser",
                "--candidate-model",
                "candidate.ser",
                "--baseline-onnx-path",
                "base.onnx",
                "--candidate-onnx-path",
                "candidate.onnx",
            ]
        )
        == 0
    )
    assert paths == ["base.onnx", "candidate.onnx"]
    assert os.environ["SER_MEDIUM_ONNX_PATH"] == "original.onnx"
    assert parakeet_api.StreamingAnalyzer.load.call_count == 2


def test_shadow_hop_maps_to_window_without_streaming_api(
    parakeet_api: types.SimpleNamespace,
) -> None:
    parakeet_api.StreamingAnalyzer = None
    parakeet_api.UtteranceAnalyzer.load.return_value = Mock(spec=["analyze", "close"])
    report = run_shadow_comparison(
        [],
        baseline_model=Path("a.ser"),
        candidate_model=Path("b.ser"),
        stream_config=ShadowStreamConfig(frame_mode="hop"),
    )
    assert (
        report["baseline_analyzer_kind"]
        == report["candidate_analyzer_kind"]
        == "utterance"
    )
    assert (
        parakeet_api.UtteranceAnalyzer.load.call_args.kwargs["config"]["frame_mode"]
        == "window"
    )


def test_shadow_propagates_stream_digest_error(
    parakeet_api: types.SimpleNamespace,
) -> None:
    parakeet_api.StreamingAnalyzer.load.side_effect = _ModelLoadError("bad digest")
    with pytest.raises(_ModelLoadError, match="bad digest"):
        run_shadow_comparison(
            [],
            baseline_model=Path("a.ser"),
            candidate_model=Path("b.ser"),
            baseline_onnx_path=Path("base.onnx"),
        )
    parakeet_api.UtteranceAnalyzer.load.assert_not_called()
    assert os.environ["SER_MEDIUM_ONNX_PATH"] == "original.onnx"


def test_installed_ser_parakeet_phrase_contract() -> None:
    pytest.importorskip("ser", reason="requires the emotion extra")
    api = importlib.import_module("ser.api")
    config = api.AnalysisConfig(**_PHRASE)
    assert {key: getattr(config, key) for key in _PHRASE} == _PHRASE
    graphs = importlib.import_module("ser._internal.repr.onnx_fastconformer")
    assert any(
        graph.sha256
        == "4e20e4f7d6f038672a797f7e900189bc6fe7cbc91d2d52d87b8b80d56eceb741"
        for group in graphs.PINNED_FASTCONFORMER_ONNX_ALTERNATES.values()
        for graph in group
    )
