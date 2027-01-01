"""Read-only staging comparison of streaming and utterance SER models on archived WAV turns."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sqlite3
import time
import wave
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from therapy.perception.ser_adapter import (
    _status,  # pyright: ignore[reportPrivateUsage]
    _validated_ok_scores,  # pyright: ignore[reportPrivateUsage]
)
from therapy.perception.ser_streaming import (
    _is_non_streaming_artifact_error,  # pyright: ignore[reportPrivateUsage]
)
from therapy.perception.ser_trajectory import (
    LABEL_SET_8,
    V181_PARAKEET_NAT_SHA256,
    project_v181_operating_points,
    summarize_v3_vocal_tone,
)
from therapy.perception.ser_wire import FIRST_HOP_BYTES, HOP_BYTES, RATE

STEADY_LABELS: frozenset[str] = frozenset({"calm", "neutral"})
SAD_FEAR_LABELS: frozenset[str] = frozenset({"sad", "fearful"})


@dataclass(frozen=True, slots=True)
class ShadowStreamConfig:
    """SER parameters used by the staging shadow comparator."""

    frame_mode: Literal["hop", "window", "phrase"] = "phrase"
    silence_rms_dbfs: float = -45.0
    phrase_pause_hops: int = 2
    phrase_min_active_hops: int = 4
    phrase_max_hops: int = 20
    max_threads: int = 2
    min_duration_s: float = 0.3
    max_duration_s: float = 120.0


DEFAULT_SHADOW_STREAM_CONFIG = ShadowStreamConfig()


@dataclass(frozen=True, slots=True)
class ShadowTurnInput:
    """One archived user voice turn scheduled for read-only shadow scoring."""

    turn_id: int
    session_id: str
    language: str | None
    audio_path: Path


def steady_bucket(label: str | None) -> str | None:
    """Collapse ``calm`` and ``neutral`` into one ``steady`` baseline bucket."""
    if label is None:
        return None
    normalized = label.strip().lower()
    if not normalized:
        return None
    return "steady" if normalized in STEADY_LABELS else normalized


def _top_label_from_scores(scores: object) -> tuple[str | None, float | None]:
    if not isinstance(scores, Mapping) or not scores:
        return None, None
    best_label: str | None = None
    best_score = -1.0
    for key, raw_val in cast(Mapping[object, object], scores).items():
        if not isinstance(key, str) or isinstance(raw_val, bool) or not isinstance(raw_val, int | float):
            continue
        score = float(raw_val)
        if score > best_score:
            best_label, best_score = key, score
    return best_label, (round(best_score, 4) if best_label is not None else None)


def summarize_record(record: Mapping[str, object]) -> dict[str, object]:
    """Extract compact, content-free summary fields from one SER v2/v3 record."""
    validated_status = _status(record)
    raw_status = str(record.get("status") or "unknown")
    raw_top = record.get("top_label")
    top_label = raw_top if isinstance(raw_top, str) else None
    raw_conf = record.get("confidence")
    confidence = (
        round(float(raw_conf), 4)
        if isinstance(raw_conf, int | float) and not isinstance(raw_conf, bool)
        else None
    )

    withheld = record.get("unaccepted_model_output")
    withheld_top: str | None = None
    withheld_conf: float | None = None
    if isinstance(withheld, Mapping):
        withheld_top, withheld_conf = _top_label_from_scores(
            cast(Mapping[object, object], withheld).get("scores")
        )

    phrase_trajectory: list[str] = []
    raw_frames = record.get("frames")
    if isinstance(raw_frames, list):
        for frame in cast(list[object], raw_frames):
            if not isinstance(frame, Mapping):
                continue
            frame_top, _ = _top_label_from_scores(
                cast(Mapping[object, object], frame).get("labels")
            )
            bucket = steady_bucket(frame_top)
            if bucket is not None:
                phrase_trajectory.append(bucket)

    vocal_tier: str | None = None
    vocal_shift: str | None = None
    vocal_phrase: str | None = None
    if (
        validated_status == "ok"
        and record.get("schema_version") == "ser.utterance/v3"
        and record.get("label_set_id") == LABEL_SET_8
        and record.get("dimensions") is not None
    ):
        validated = _validated_ok_scores(record)
        if validated is not None:
            fields, _, _, valid_top, valid_scores = validated
            summary = summarize_v3_vocal_tone(
                valid_scores,
                top_label=valid_top,
                dimensions=cast(Mapping[str, float], fields["dimensions"]),
                frames=cast(list[Mapping[str, object]] | None, fields.get("frames")),
            )
            vocal_tier = summary.tier
            vocal_shift = summary.shift
            vocal_phrase = summary.phrase

    operating_point_shadow = (
        project_v181_operating_points(record)
        if validated_status in ("ok", "low_confidence")
        else None
    )

    return {
        "status": raw_status,
        "validated_status": validated_status,
        "top_label": top_label,
        "steady_bucket": steady_bucket(top_label),
        "confidence": confidence,
        "withheld_top_label": withheld_top,
        "withheld_bucket": steady_bucket(withheld_top),
        "withheld_confidence": withheld_conf,
        "phrase_count": len(phrase_trajectory),
        "phrase_trajectory": phrase_trajectory,
        "vocal_tier": vocal_tier,
        "vocal_shift": vocal_shift,
        "vocal_phrase": vocal_phrase,
        "operating_point_shadow": operating_point_shadow,
    }


def read_turn_audio_manifest(
    db_path: Path,
    *,
    data_dir: Path | None = None,
    limit: int | None = None,
) -> list[ShadowTurnInput]:
    """Read archived user WAV turn paths strictly read-only (`?mode=ro`) from SQLite."""
    root = (data_dir or db_path.parent).resolve()
    uri = f"file:{db_path.resolve()}?mode=ro"
    sql = (
        "SELECT id, session_id, language, audio_path FROM turns "
        "WHERE role = 'user' AND audio_path IS NOT NULL AND TRIM(audio_path) != '' "
        "ORDER BY id ASC"
    )
    params: tuple[object, ...] = ()
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        sql += " LIMIT ?"
        params = (limit,)

    entries: list[ShadowTurnInput] = []
    with sqlite3.connect(uri, uri=True) as conn:
        rows = conn.execute(sql, params).fetchall()
    for turn_id, session_id, language, raw_path in rows:
        candidate = Path(str(raw_path))
        if not candidate.is_absolute():
            candidate = (root / candidate).resolve()
        if not candidate.is_file():
            continue
        lang = str(language).strip().lower() if isinstance(language, str) and language.strip() else None
        entries.append(
            ShadowTurnInput(
                turn_id=int(turn_id),
                session_id=str(session_id),
                language=lang,
                audio_path=candidate,
            )
        )
    return entries


def _load_wav_pcm16_16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV ({path}), got sample width {width}")
    pcm = np.frombuffer(raw, dtype="<i2")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1).astype("<i2")
    if rate != RATE:
        # Linear resample fallback if an archive clip was stored at another rate.
        target_len = max(1, int(round(pcm.size * RATE / float(rate))))
        src_x = np.linspace(0.0, 1.0, num=pcm.size, endpoint=False)
        dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        pcm = np.interp(dst_x, src_x, pcm.astype(np.float32)).round().clip(-32768, 32767).astype("<i2")
    return pcm.tobytes()


def _stream_score_pcm(
    analyzer: Any,
    pcm: bytes,
    *,
    language: str | None,
) -> tuple[dict[str, object], float]:
    """Push 16 kHz PCM16 through StreamingAnalyzer in production hop sizes."""
    started = time.perf_counter()
    session = analyzer.open_stream(language=language)
    try:
        cursor = 0
        size = FIRST_HOP_BYTES
        while len(pcm) - cursor >= size:
            chunk: npt.NDArray[np.float32] = (
                np.frombuffer(pcm[cursor : cursor + size], dtype="<i2").astype(np.float32)
                / np.float32(32768.0)
            )
            session.push_pcm(chunk, sample_rate_hz=RATE)
            cursor += size
            size = HOP_BYTES
        if cursor < len(pcm):
            tail: npt.NDArray[np.float32] = (
                np.frombuffer(pcm[cursor:], dtype="<i2").astype(np.float32)
                / np.float32(32768.0)
            )
            session.push_pcm(tail, sample_rate_hz=RATE)
        finalize = session.finalize
        if "language" in inspect.signature(finalize).parameters:
            event = finalize(reset=False, language=language)
        else:
            event = finalize(reset=False)
        record = cast(dict[str, object], event["record"])
    finally:
        session.close()
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return record, elapsed_ms


def _utterance_score_pcm(
    analyzer: Any, pcm: bytes, *, language: str | None
) -> tuple[dict[str, object], float]:
    started = time.perf_counter()
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768.0)
    record = dict(analyzer.analyze(samples, sample_rate_hz=RATE, language=language))
    return record, round((time.perf_counter() - started) * 1000.0, 2)


def _score_pcm(
    analyzer: Any, pcm: bytes, *, language: str | None
) -> tuple[dict[str, object], float]:
    score = _stream_score_pcm if hasattr(analyzer, "open_stream") else _utterance_score_pcm
    return score(analyzer, pcm, language=language)


def _effective_frame_mode(
    analyzer_kind: Literal["streaming", "utterance"], cfg: ShadowStreamConfig
) -> Literal["hop", "window", "phrase"]:
    if cfg.frame_mode == "phrase":
        return "phrase"
    return "hop" if analyzer_kind == "streaming" else "window"


def _build_stream_config(api: Any, cfg: ShadowStreamConfig) -> object:
    return _build_config(
        api.StreamConfig, cfg,
        frame_mode=_effective_frame_mode("streaming", cfg),
        max_concurrent_streams=1,
    )


def _build_analysis_config(api: Any, cfg: ShadowStreamConfig) -> object:
    return _build_config(
        api.AnalysisConfig, cfg,
        frame_mode=_effective_frame_mode("utterance", cfg),
        schema_version="ser.utterance/v3",
    )


def _build_config(config_cls: Any, cfg: ShadowStreamConfig, **options: object) -> object:
    sig = inspect.signature(config_cls)
    accepts_var_kw = any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )
    desired: dict[str, object] = {
        "min_duration_s": cfg.min_duration_s,
        "max_duration_s": cfg.max_duration_s,
        "silence_rms_dbfs": cfg.silence_rms_dbfs,
        "isolation": "inline",
        "max_threads": cfg.max_threads,
        **options,
        "phrase_pause_hops": cfg.phrase_pause_hops,
        "phrase_min_active_hops": cfg.phrase_min_active_hops,
        "phrase_max_hops": cfg.phrase_max_hops,
    }
    if not accepts_var_kw and cfg.frame_mode == "phrase" and "frame_mode" not in sig.parameters:
        raise ValueError(f"Installed ser {config_cls.__name__} does not support frame_mode='phrase'")
    filtered = {
        k: v for k, v in desired.items() if accepts_var_kw or k in sig.parameters
    }
    return config_cls(**filtered)


def _aggregate_model_summaries(
    summaries: Sequence[Mapping[str, object]],
    latencies_ms: Sequence[float],
) -> dict[str, object]:
    status_counts: Counter[str] = Counter()
    raw_status_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    phrase_counts: list[int] = []
    ok_total = 0
    sad_fear_total = 0

    for item in summaries:
        validated_status = str(item.get("validated_status") or item["status"])
        status_counts[validated_status] += 1
        raw_status_counts[str(item["status"])] += 1
        top = item.get("top_label")
        bucket = item.get("steady_bucket")
        if validated_status == "ok" and isinstance(top, str):
            ok_total += 1
            label_counts[top] += 1
            if isinstance(bucket, str):
                bucket_counts[bucket] += 1
            if top in SAD_FEAR_LABELS:
                sad_fear_total += 1
        pcount = item.get("phrase_count")
        if isinstance(pcount, int):
            phrase_counts.append(pcount)

    ordered_lat = sorted(latencies_ms)
    p50_ms = ordered_lat[len(ordered_lat) // 2] if ordered_lat else 0.0
    p95_idx = min(len(ordered_lat) - 1, int(round(0.95 * (len(ordered_lat) - 1)))) if ordered_lat else 0
    p95_ms = ordered_lat[p95_idx] if ordered_lat else 0.0

    return {
        "status_counts": dict(status_counts),
        "raw_status_counts": dict(raw_status_counts),
        "label_counts": dict(label_counts),
        "steady_bucket_counts": dict(bucket_counts),
        "ok_turns": ok_total,
        "sad_fear_rate": round(sad_fear_total / ok_total, 4) if ok_total else 0.0,
        "mean_phrases_per_turn": round(sum(phrase_counts) / len(phrase_counts), 2) if phrase_counts else 0.0,
        "latency_ms_p50": round(p50_ms, 2),
        "latency_ms_p95": round(p95_ms, 2),
    }


def compare_models_on_audio(
    turns: Sequence[ShadowTurnInput],
    *,
    baseline_analyzer: Any,
    candidate_analyzer: Any,
    baseline_label: str,
    candidate_label: str,
    stream_config: ShadowStreamConfig = DEFAULT_SHADOW_STREAM_CONFIG,
) -> dict[str, object]:
    """Score every turn with both pre-loaded analyzers and compute shadow parity metrics."""
    base_summaries: list[dict[str, object]] = []
    cand_summaries: list[dict[str, object]] = []
    base_latencies: list[float] = []
    cand_latencies: list[float] = []
    per_turn: list[dict[str, object]] = []

    raw_agree = 0
    bucket_agree = 0
    both_ok = 0

    for item in turns:
        pcm = _load_wav_pcm16_16k(item.audio_path)
        duration_s = round(len(pcm) / (2.0 * RATE), 2)
        base_rec, base_ms = _score_pcm(baseline_analyzer, pcm, language=item.language)
        cand_rec, cand_ms = _score_pcm(candidate_analyzer, pcm, language=item.language)
        base_sum = summarize_record(base_rec)
        cand_sum = summarize_record(cand_rec)
        base_summaries.append(base_sum)
        cand_summaries.append(cand_sum)
        base_latencies.append(base_ms)
        cand_latencies.append(cand_ms)

        if base_sum["validated_status"] == "ok" and cand_sum["validated_status"] == "ok":
            both_ok += 1
            if base_sum["top_label"] == cand_sum["top_label"]:
                raw_agree += 1
            if base_sum["steady_bucket"] == cand_sum["steady_bucket"]:
                bucket_agree += 1

        per_turn.append(
            {
                "turn_id": item.turn_id,
                "session_id": item.session_id,
                "language": item.language,
                "duration_s": duration_s,
                "baseline_ms": base_ms,
                "candidate_ms": cand_ms,
                "baseline": base_sum,
                "candidate": cand_sum,
            }
        )

    baseline_kind = "streaming" if hasattr(baseline_analyzer, "open_stream") else "utterance"
    candidate_kind = "streaming" if hasattr(candidate_analyzer, "open_stream") else "utterance"
    return {
        "mode": "staging_shadow_readonly",
        "baseline_model": baseline_label,
        "candidate_model": candidate_label,
        "baseline_analyzer_kind": baseline_kind,
        "candidate_analyzer_kind": candidate_kind,
        "baseline_effective_frame_mode": _effective_frame_mode(baseline_kind, stream_config),
        "candidate_effective_frame_mode": _effective_frame_mode(candidate_kind, stream_config),
        "stream_config": {
            "frame_mode": stream_config.frame_mode,
            "silence_rms_dbfs": stream_config.silence_rms_dbfs,
            "phrase_pause_hops": stream_config.phrase_pause_hops,
            "phrase_min_active_hops": stream_config.phrase_min_active_hops,
            "phrase_max_hops": stream_config.phrase_max_hops,
            "max_threads": stream_config.max_threads,
        },
        "turns_evaluated": len(turns),
        "baseline": _aggregate_model_summaries(base_summaries, base_latencies),
        "candidate": _aggregate_model_summaries(cand_summaries, cand_latencies),
        "agreement": {
            "both_ok_turns": both_ok,
            "raw_label_rate": round(raw_agree / both_ok, 4) if both_ok else 0.0,
            "steady_bucket_rate": round(bucket_agree / both_ok, 4) if both_ok else 0.0,
        },
        "turns": per_turn,
    }


def _load_shadow_analyzer(
    api: Any,
    *,
    model_path: Path,
    expected_sha256: str | None,
    cfg: ShadowStreamConfig,
    onnx_path: Path | None = None,
) -> Any:
    args = {
        "profile": "medium",
        "model_path": str(model_path),
        "expected_sha256": expected_sha256,
    }
    previous = os.environ.get("SER_MEDIUM_ONNX_PATH")
    if onnx_path is not None:
        os.environ["SER_MEDIUM_ONNX_PATH"] = str(onnx_path)
    try:
        if (
            getattr(api, "StreamingAnalyzer", None) is not None
            and getattr(api, "StreamConfig", None) is not None
        ):
            try:
                return api.StreamingAnalyzer.load(**args, config=_build_stream_config(api, cfg))
            except Exception as exc:
                if not _is_non_streaming_artifact_error(api, exc):
                    raise
        return api.UtteranceAnalyzer.load(**args, config=_build_analysis_config(api, cfg))
    finally:
        if onnx_path is not None:
            if previous is None:
                os.environ.pop("SER_MEDIUM_ONNX_PATH", None)
            else:
                os.environ["SER_MEDIUM_ONNX_PATH"] = previous


def run_shadow_comparison(
    turns: Sequence[ShadowTurnInput],
    *,
    baseline_model: Path,
    candidate_model: Path,
    baseline_sha256: str | None = None,
    candidate_sha256: str | None = None,
    baseline_onnx_path: Path | None = None,
    candidate_onnx_path: Path | None = None,
    stream_config: ShadowStreamConfig = DEFAULT_SHADOW_STREAM_CONFIG,
) -> dict[str, object]:
    """Load each model with its own ONNX path and compare the same turns."""
    api = importlib.import_module("ser.api")
    baseline = _load_shadow_analyzer(
        api, model_path=baseline_model, expected_sha256=baseline_sha256,
        cfg=stream_config, onnx_path=baseline_onnx_path,
    )
    try:
        candidate = _load_shadow_analyzer(
            api, model_path=candidate_model, expected_sha256=candidate_sha256,
            cfg=stream_config, onnx_path=candidate_onnx_path,
        )
        try:
            return compare_models_on_audio(
                turns,
                baseline_analyzer=baseline,
                candidate_analyzer=candidate,
                baseline_label=baseline_model.name,
                candidate_label=candidate_model.name,
                stream_config=stream_config,
            )
        finally:
            candidate.close()
    finally:
        baseline.close()


def format_shadow_report(report: Mapping[str, object]) -> str:
    """Render a compact Markdown comparison summary suitable for staging sign-off."""
    base = cast(Mapping[str, object], report["baseline"])
    cand = cast(Mapping[str, object], report["candidate"])
    agree = cast(Mapping[str, object], report["agreement"])
    cfg = cast(Mapping[str, object], report["stream_config"])
    lines = [
        "# SER Staging Shadow Comparison (Read-Only)",
        "",
        f"- **Baseline:** `{report['baseline_model']}` "
        f"({report['baseline_analyzer_kind']}, frame_mode={report['baseline_effective_frame_mode']})",
        f"- **Candidate:** `{report['candidate_model']}` "
        f"({report['candidate_analyzer_kind']}, frame_mode={report['candidate_effective_frame_mode']})",
        (
            f"- **Framing:** `frame_mode={cfg['frame_mode']}`, "
            f"`silence_rms_dbfs={cfg['silence_rms_dbfs']}`, "
            f"`pause={cfg['phrase_pause_hops']}`, "
            f"`min_active={cfg['phrase_min_active_hops']}`, "
            f"`max_hops={cfg['phrase_max_hops']}`, "
            f"`max_threads={cfg['max_threads']}`"
        ),
        f"- **Turns evaluated:** `{report['turns_evaluated']}` (`both_ok={agree['both_ok_turns']}`)",
        "",
        "| Metric | Baseline | Candidate |",
        "|---|---:|---:|",
        f"| `ok` turns | `{base['ok_turns']}` | `{cand['ok_turns']}` |",
        f"| `sad + fearful` share (of `ok`) | `{base['sad_fear_rate']}` | `{cand['sad_fear_rate']}` |",
        f"| Mean phrases / turn | `{base['mean_phrases_per_turn']}` | `{cand['mean_phrases_per_turn']}` |",
        f"| Scoring latency p50 / p95 (ms) | `{base['latency_ms_p50']} / {base['latency_ms_p95']}` | `{cand['latency_ms_p50']} / {cand['latency_ms_p95']}` |",
        f"| Raw labels | `{base['label_counts']}` | `{cand['label_counts']}` |",
        f"| Steady-bucket (`calm+neutral -> steady`) | `{base['steady_bucket_counts']}` | `{cand['steady_bucket_counts']}` |",
        "",
        (
            f"- **Agreement (on `both_ok`):** raw `{agree['raw_label_rate']}`, "
            f"steady-bucket `{agree['steady_bucket_rate']}`"
        ),
    ]
    return "\n".join(lines)


def _aggregate_operating_point_entries(
    entries: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    status_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    shift_counts: Counter[str] = Counter()
    ok_total = 0
    low_conf_total = 0
    approx_total = 0
    for item in entries:
        status = str(item["status"])
        status_counts[status] += 1
        if item.get("approx") is True:
            approx_total += 1
        if status == "low_confidence":
            low_conf_total += 1
        if status != "ok":
            continue
        ok_total += 1
        top = item.get("top_label")
        if isinstance(top, str):
            label_counts[top] += 1
            bucket = steady_bucket(top)
            if bucket is not None:
                bucket_counts[bucket] += 1
        tier = item.get("tier")
        if isinstance(tier, str):
            tier_counts[tier] += 1
        shift = item.get("shift")
        if isinstance(shift, str):
            shift_counts[shift] += 1
    return {
        "ok_turns": ok_total,
        "low_confidence_turns": low_conf_total,
        "approx_turns": approx_total,
        "status_counts": dict(status_counts),
        "label_counts": dict(label_counts),
        "steady_bucket_counts": dict(bucket_counts),
        "tier_counts": dict(tier_counts),
        "shift_counts": dict(shift_counts),
    }


def _pairwise_operating_point_agreement(
    nat_entries: Sequence[Mapping[str, object]],
    other_entries: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    both_ok = 0
    raw_agree = 0
    bucket_agree = 0
    tier_agree = 0
    for nat_item, other_item in zip(nat_entries, other_entries, strict=True):
        if nat_item["status"] != "ok" or other_item["status"] != "ok":
            continue
        both_ok += 1
        if nat_item.get("top_label") == other_item.get("top_label"):
            raw_agree += 1
        if steady_bucket(cast(str | None, nat_item.get("top_label"))) == steady_bucket(
            cast(str | None, other_item.get("top_label"))
        ):
            bucket_agree += 1
        if nat_item.get("tier") == other_item.get("tier"):
            tier_agree += 1
    return {
        "both_ok_turns": both_ok,
        "raw_label_rate": round(raw_agree / both_ok, 4) if both_ok else 0.0,
        "steady_bucket_rate": round(bucket_agree / both_ok, 4) if both_ok else 0.0,
        "tier_rate": round(tier_agree / both_ok, 4) if both_ok else 0.0,
    }


def replay_stored_operating_points(
    db_path: Path,
    *,
    limit: int | None = None,
) -> dict[str, object]:
    """Replay stored v1.8.1 `nat` readings analytically onto `conv04` and `raw` (read-only)."""
    uri = f"file:{db_path.resolve()}?mode=ro"
    sql = (
        "SELECT id, turn_id, record FROM turn_emotion_reading "
        "WHERE model_sha256 = ? ORDER BY id ASC"
    )
    params: tuple[object, ...] = (V181_PARAKEET_NAT_SHA256,)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        sql += " LIMIT ?"
        params = (V181_PARAKEET_NAT_SHA256, limit)

    rows: list[tuple[object, object, object]] = []
    with sqlite3.connect(uri, uri=True) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'turn_emotion_reading'"
        ).fetchone()
        if exists is not None:
            rows = conn.execute(sql, params).fetchall()

    nat_entries: list[dict[str, object]] = []
    conv04_entries: list[dict[str, object]] = []
    raw_entries: list[dict[str, object]] = []
    per_turn: list[dict[str, object]] = []

    for reading_id, turn_id, raw_json in rows:
        if not isinstance(raw_json, str):
            continue
        try:
            decoded: object = json.loads(raw_json)
        except ValueError:
            continue
        if not isinstance(decoded, Mapping):
            continue
        record = cast(Mapping[str, object], decoded)
        summary = summarize_record(record)
        shadow = summary.get("operating_point_shadow")
        if not isinstance(shadow, Mapping):
            continue
        shadow_map = cast(Mapping[str, Mapping[str, object]], shadow)
        nat_item: dict[str, object] = {
            "status": summary["validated_status"],
            "top_label": summary["top_label"],
            "confidence": summary["confidence"],
            "tier": summary["vocal_tier"],
            "shift": summary["vocal_shift"],
            "approx": False,
        }
        conv04_item = dict(shadow_map["conv04"])
        raw_item = dict(shadow_map["raw"])
        nat_entries.append(nat_item)
        conv04_entries.append(conv04_item)
        raw_entries.append(raw_item)
        per_turn.append(
            {
                "reading_id": int(cast(int, reading_id)),
                "turn_id": int(cast(int, turn_id)),
                "phrase_count": summary["phrase_count"],
                "nat": nat_item,
                "conv04": conv04_item,
                "raw": raw_item,
            }
        )

    return {
        "mode": "v181_analytical_operating_point_replay",
        "model_sha256": V181_PARAKEET_NAT_SHA256,
        "readings_evaluated": len(per_turn),
        "nat": _aggregate_operating_point_entries(nat_entries),
        "conv04": _aggregate_operating_point_entries(conv04_entries),
        "raw": _aggregate_operating_point_entries(raw_entries),
        "agreement": {
            "nat_vs_conv04": _pairwise_operating_point_agreement(nat_entries, conv04_entries),
            "nat_vs_raw": _pairwise_operating_point_agreement(nat_entries, raw_entries),
        },
        "turns": per_turn,
    }


def format_operating_point_replay_report(report: Mapping[str, object]) -> str:
    """Render a compact Markdown table comparing live `nat` vs analytical `conv04` & `raw`."""
    nat = cast(Mapping[str, object], report["nat"])
    conv04 = cast(Mapping[str, object], report["conv04"])
    raw = cast(Mapping[str, object], report["raw"])
    agree = cast(Mapping[str, Mapping[str, object]], report["agreement"])
    nat_conv04 = agree["nat_vs_conv04"]
    nat_raw = agree["nat_vs_raw"]
    lines = [
        "# SER v1.8.1 Analytical Operating-Point Shadow Replay",
        "",
        f"- **Model SHA-256 (`nat`):** `{report['model_sha256']}`",
        f"- **Readings evaluated:** `{report['readings_evaluated']}`",
        "",
        "| Metric | `nat` (live) | `conv04` (analytical) | `raw` (analytical) |",
        "|---|---:|---:|---:|",
        f"| `ok` turns | `{nat['ok_turns']}` | `{conv04['ok_turns']}` | `{raw['ok_turns']}` |",
        f"| `low_confidence` turns | `{nat['low_confidence_turns']}` | `{conv04['low_confidence_turns']}` | `{raw['low_confidence_turns']}` |",
        f"| `approx` projections | `{nat['approx_turns']}` | `{conv04['approx_turns']}` | `{raw['approx_turns']}` |",
        f"| Vocal tiers | `{nat['tier_counts']}` | `{conv04['tier_counts']}` | `{raw['tier_counts']}` |",
        f"| Phrase shifts | `{nat['shift_counts']}` | `{conv04['shift_counts']}` | `{raw['shift_counts']}` |",
        f"| Raw labels | `{nat['label_counts']}` | `{conv04['label_counts']}` | `{raw['label_counts']}` |",
        "",
        (
            f"- **Agreement (`nat` vs `conv04` on `{nat_conv04['both_ok_turns']}` `both_ok`):** "
            f"tier `{nat_conv04['tier_rate']}`, steady-bucket `{nat_conv04['steady_bucket_rate']}`, "
            f"raw `{nat_conv04['raw_label_rate']}`"
        ),
        (
            f"- **Agreement (`nat` vs `raw` on `{nat_raw['both_ok_turns']}` `both_ok`):** "
            f"tier `{nat_raw['tier_rate']}`, steady-bucket `{nat_raw['steady_bucket_rate']}`, "
            f"raw `{nat_raw['raw_label_rate']}`"
        ),
    ]
    return "\n".join(lines)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only staging shadow comparison of two SER .ser models or stored v1.8.1 replay."
    )
    parser.add_argument("--db", type=Path, required=True, help="Path to therapy-v2.db (opened read-only).")
    parser.add_argument(
        "--replay-operating-points",
        action="store_true",
        help="Analytically replay stored v1.8.1 nat readings onto conv04 and raw (0 ms, no audio).",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Base dir for relative audio_path rows.")
    parser.add_argument("--baseline-model", type=Path, default=None, help="Baseline .ser artifact path.")
    parser.add_argument("--baseline-onnx-path", type=Path)
    parser.add_argument("--baseline-sha256", default=None, help="Optional expected SHA-256 for baseline.")
    parser.add_argument("--candidate-model", type=Path, default=None, help="Candidate .ser artifact path.")
    parser.add_argument("--candidate-onnx-path", type=Path)
    parser.add_argument("--candidate-sha256", default=None, help="Optional expected SHA-256 for candidate.")
    parser.add_argument("--frame-mode", choices=("hop", "window", "phrase"), default="phrase")
    parser.add_argument("--silence-rms-dbfs", type=float, default=-45.0)
    parser.add_argument("--phrase-pause-hops", type=int, default=2)
    parser.add_argument("--phrase-min-active-hops", type=int, default=4)
    parser.add_argument("--phrase-max-hops", type=int, default=20)
    parser.add_argument("--max-threads", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="Max archived user turns/readings to evaluate.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args(argv)

    if args.replay_operating_points:
        replay = replay_stored_operating_points(args.db, limit=args.limit)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
        print(format_operating_point_replay_report(replay))
        return 0

    if args.baseline_model is None or args.candidate_model is None:
        parser.error("--baseline-model and --candidate-model are required unless --replay-operating-points is set")

    cfg = ShadowStreamConfig(
        frame_mode=args.frame_mode,
        silence_rms_dbfs=args.silence_rms_dbfs,
        phrase_pause_hops=args.phrase_pause_hops,
        phrase_min_active_hops=args.phrase_min_active_hops,
        phrase_max_hops=args.phrase_max_hops,
        max_threads=args.max_threads,
    )
    turns = read_turn_audio_manifest(args.db, data_dir=args.data_dir, limit=args.limit)
    report = run_shadow_comparison(
        turns,
        baseline_model=args.baseline_model,
        candidate_model=args.candidate_model,
        baseline_sha256=args.baseline_sha256,
        baseline_onnx_path=args.baseline_onnx_path,
        candidate_sha256=args.candidate_sha256,
        candidate_onnx_path=args.candidate_onnx_path,
        stream_config=cfg,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_shadow_report(report))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
