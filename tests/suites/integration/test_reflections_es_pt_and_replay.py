"""Regression tests for PR 1B: quote-masked reflection validation, trim cascade, ES/PT surfacing, and distill-replay CLI."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from therapy.extensions import ProviderQuotaOrAuthError
from therapy.knowledge import distill
from therapy.knowledge.insight import DeliveredInsight, reflection_surfaced_in_reply
from therapy.knowledge.reflection_writer import (
    MAX_RENDERED_WORDS,
    ReflectionPayload,
    build_deterministic_reflection,
    render_reflection,
    validate_reflection_payload,
    verify_reflection_with_llm,
)
from therapy.knowledge.user_model import UserModel
from therapy.memory import __main__ as memory_cli
from therapy.memory.store import MemoryStore


def test_reflection_validator_masks_verbatim_user_quotes_in_opening_question() -> None:
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    evidence = [
        {
            "id": "ev-1",
            "quote_text": "Siento que tienes que parar todo cuando vuelve la depresión.",
            "language": "es",
            "observed_at": (now - timedelta(days=5)).isoformat(),
            "source_session_id": "s1",
            "source_state": "active",
        },
        {
            "id": "ev-2",
            "quote_text": "Me dicen que deberías descansar más pero no consigo.",
            "language": "es",
            "observed_at": (now - timedelta(days=1)).isoformat(),
            "source_session_id": "s2",
            "source_state": "active",
        },
    ]
    payload = build_deterministic_reflection(
        claim_kind="node",
        claim_id=1,
        node_type="thread",
        evidence=evidence,
        language="es",
        persona="luna",
    )
    assert payload is not None
    assert validate_reflection_payload(payload, evidence, now=now) == []

    # Companion-authored diagnosis or directive in opening_question MUST STILL FAIL!
    bad_diag: ReflectionPayload = {**payload, "opening_question": 'Tienes depresión; dijiste "Siento que tienes que parar todo cuando vuelve la depresión."'}
    assert any("diagnosis" in e for e in validate_reflection_payload(bad_diag, evidence, now=now))
    bad_dir: ReflectionPayload = {**payload, "opening_question": 'Deberías dejar el trabajo; dijiste "Me dicen que deberías descansar más pero no consigo."'}
    assert any("directive" in e for e in validate_reflection_payload(bad_dir, evidence, now=now))


def test_deterministic_reflection_trims_long_es_pt_voice_quotes_instead_of_returning_none() -> None:
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    long_q1 = (
        "La verdad es que llevo toda la semana trabajando sin parar con muchos equipos distintos "
        "y siento que nunca consigo separar un momento tranquilo para mí mismo"
    )
    long_q2 = (
        "Otra vez terminé dedicando todo mi tiempo libre a resolver pendientes urgentes del trabajo "
        "y de la aplicación en lugar de descansar un rato"
    )
    long_q3 = (
        "Cuando pienso en el fin de semana solo extraño quedarme solo tocando la guitarra "
        "y durmiendo sin compromisos ni agendas apretadas"
    )
    long_rel = (
        "Mi guitarra está en el otro departamento así que casi nunca logro agarrarla entre semana"
    )
    evidence = [
        {"id": "e1", "quote_text": long_q1, "language": "es", "observed_at": (now - timedelta(days=7)).isoformat(), "source_session_id": "s1", "source_state": "active"},
        {"id": "e2", "quote_text": long_q2, "language": "es", "observed_at": (now - timedelta(days=4)).isoformat(), "source_session_id": "s2", "source_state": "active"},
        {"id": "e3", "quote_text": long_q3, "language": "es", "observed_at": (now - timedelta(days=1)).isoformat(), "source_session_id": "s3", "source_state": "active"},
    ]
    related = [
        {"id": "r1", "quote_text": long_rel, "language": "es", "observed_at": (now - timedelta(days=2)).isoformat(), "source_session_id": "s2", "source_state": "active"},
    ]
    payload = build_deterministic_reflection(
        claim_kind="node",
        claim_id=10,
        node_type="pattern",
        evidence=evidence,
        language="es",
        persona="luna",
        related_edge_type="conflicts_with",
        related_claim_id=20,
        related_evidence=related,
    )
    assert payload is not None
    rendered = render_reflection(payload, now=now)
    assert len(rendered.split()) <= MAX_RENDERED_WORDS
    assert validate_reflection_payload(payload, [*evidence, *related], now=now) == []


def test_verify_reflection_with_llm_handles_thinking_block_and_uses_128_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_max: list[object] = []

    async def fake_complete(_system: str, _body: str, **kwargs: object) -> str:
        seen_max.append(kwargs.get("max_tokens"))
        return "<think>Grounded and warm, no diagnosis.</think>\nYES"

    monkeypatch.setattr("therapy.knowledge.reflection_writer.complete", fake_complete)
    payload = build_deterministic_reflection(
        claim_kind="node",
        claim_id=1,
        node_type="pattern",
        evidence=[{"id": "e1", "quote_text": "I skip lunch when busy.", "language": "en", "observed_at": "2026-12-24T12:00:00+00:00", "source_session_id": "s1", "source_state": "active"}],
    )
    assert payload is not None
    ok = asyncio.run(verify_reflection_with_llm(payload, render_reflection(payload)))
    assert ok is True
    assert seen_max == [128]


def test_reflection_surfaced_in_reply_detects_es_pt_conjugated_weaving_only_with_framing() -> None:
    class _SemanticStubEmbedder:
        def embed_query(self, text: str) -> list[float]:
            low = text.casefold()
            if any(w in low for w in ("dorm", "duerm", "sueñ", "sleep", "descans", "sono")):
                return [0.95, 0.05, 0.0, 0.0]
            return [0.0, 0.0, 0.95, 0.05]

    insight: DeliveredInsight = {
        "insight_id": "ins-es-1",
        "delivery_token": "tok-1",
        "claim_kind": "node",
        "claim_id": 7,
        "reflection": "brief",
        "statement_snapshot": "The user struggles to get restorative sleep.",
        "rendered_text": "rendered",
        "quotes": ["no puedo dormir bien"],
    }
    embedder = _SemanticStubEmbedder()
    # Natural Spanish 2nd-person conjugated reflection with prior-mention framing -> True!
    woven_es = "Antes mencionaste que te costaba conciliar el sueño profundo por las noches."
    assert reflection_surfaced_in_reply(woven_es, insight, embedder=embedder) is True

    # Natural Portuguese 2nd-person conjugated reflection with framing -> True!
    woven_pt = "Você falou que tem sentido falta de sono reparador ultimamente."
    assert reflection_surfaced_in_reply(woven_pt, insight, embedder=embedder) is True

    # Plain topical reply WITHOUT reflective/prior-mention framing MUST stay False!
    plain_topical = "Dormir bien ayuda mucho con la energía de la semana."
    assert reflection_surfaced_in_reply(plain_topical, insight, embedder=embedder) is False

    # Contradicted polarity or third-person subject MUST stay False even with framing & high cosine similarity!
    affirm_insight: DeliveredInsight = {
        **insight,
        "statement_snapshot": "The user gets restful sleep.",
        "quotes": ["descanso tranquilo cada madrugada"],
    }
    negated_es = "Antes mencionaste que no duermes bien por las noches."
    assert reflection_surfaced_in_reply(negated_es, affirm_insight, embedder=embedder) is False
    third_person_es = "Antes mencionaste que tu hermano sueña profundo por las noches."
    assert reflection_surfaced_in_reply(third_person_es, affirm_insight, embedder=embedder) is False


def test_distill_replay_cli_dry_run_preserves_dates_and_stops_on_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "0")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)

    now = datetime.now(UTC)
    s1_ts = (now - timedelta(days=20)).isoformat()
    s2_ts = (now - timedelta(days=2)).isoformat()
    old_ts = (now - timedelta(days=45)).isoformat()

    for sid, ts, text in (
        ("s-too-old", old_ts, "Old session outside 30-day window."),
        ("s-day20", s1_ts, "I miss quiet solo weekends."),
        ("s-day2", s2_ts, "I still miss quiet solo weekends."),
    ):
        with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute(
                "INSERT INTO sessions (id, started_at, ended_at, persona) VALUES (?, ?, ?, 'luna')",
                (sid, ts, ts),
            )
        store.add_turn(sid, "user", "text", "en", text)
        with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute("UPDATE turns SET ts = ? WHERE session_id = ?", (ts, sid))
        # Mark older extractor version as succeeded (what staging has).
        run_id = model.start_distillation_run(sid, "phase4-distill-v2")
        model.apply_distillation(
            session_id=sid,
            extractor_version="phase4-distill-v2",
            candidates=[],
            inbox_ids=[],
            expected_run_id=run_id,
        )

    # 1. Dry-run lists oldest-first within 30 days and writes nothing.
    rc = memory_cli.main(["distill-replay", "--days", "30", "--dry-run"])
    assert rc == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True
    assert [s["session_id"] for s in dry_out["sessions"]] == ["s-day20", "s-day2"]
    assert model.nodes() == []

    # 2. Real replay preserves historical observed_at timestamps.
    async def fake_extract(transcript: str, _obs: list[str]) -> list[distill.RawCandidate]:
        quote = "I miss quiet solo weekends." if "I miss quiet" in transcript else "I still miss quiet solo weekends."
        return [
            {
                "kind": "node",
                "type": "preference",
                "statement": "The user misses quiet solo weekends.",
                "quotes": [{"text": quote}],
            }
        ]

    # Simulate a previously failed distillation state (like a quota failure on staging)
    # and confirm replay clears it to 'succeeded' under the new extractor version.
    store.record_artifact_state("s-day20", "distill", "failed", increment_attempts=True, extractor_version="phase4-distill-v2")

    report = memory_cli.run_distill_replay(
        tmp_path, days=30, limit=1, dry_run=False, extractor=fake_extract
    )
    assert report["processed"] == ["s-day20"]
    nodes = model.nodes()
    assert len(nodes) == 1
    assert nodes[0]["first_seen"] == s1_ts
    assert nodes[0]["last_seen"] == s1_ts
    distill_state = store.artifact_states("s-day20")["distill"]
    assert distill_state["status"] == "succeeded"
    assert distill_state["extractor_version"] == distill.EXTRACTOR_VERSION

    # 3. Quota denial on remaining session stops cleanly without burning attempts.
    async def quota_extract(_t: str, _o: list[str]) -> list[distill.RawCandidate]:
        raise ProviderQuotaOrAuthError(402)

    q_report = memory_cli.run_distill_replay(
        tmp_path, days=30, dry_run=False, extractor=quota_extract
    )
    assert q_report["stopped_reason"] == "ProviderQuotaOrAuthError"
    assert q_report["processed"] == []
    assert q_report["eligible_count"] == 1


def test_distill_replay_loads_worker_policy_extensions_only_for_live_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy import extensions

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    store = MemoryStore(tmp_path)
    ts = datetime.now(UTC).isoformat()
    with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute(
            "INSERT INTO sessions (id, started_at, ended_at, persona) VALUES ('s-ext', ?, ?, 'luna')",
            (ts, ts),
        )
    store.add_turn("s-ext", "user", "text", "en", "I enjoy quiet mornings.")

    loads: list[bool] = []

    def fake_load() -> tuple[extensions.WorkerPolicy, ...]:
        loads.append(True)
        return ()

    monkeypatch.setattr(extensions, "worker_policies", lambda: ())
    monkeypatch.setattr(extensions, "load_worker_policy_extensions", fake_load)

    # Dry-run never loads worker policy extensions.
    dry = memory_cli.run_distill_replay(tmp_path, days=30, dry_run=True)
    assert dry["eligible_count"] == 1
    assert loads == []

    # Live run with default LLM stages loads worker policy extensions so Care routing activates.
    async def empty_extract(_t: str, _o: list[str]) -> list[distill.RawCandidate]:
        return []

    live = memory_cli.run_distill_replay(
        tmp_path, days=30, dry_run=False, extractor=empty_extract
    )
    assert live["processed"] == ["s-ext"]
    assert loads == [True]
