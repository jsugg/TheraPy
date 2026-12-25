"""Regression tests for PR 1A: Prompt v3, surgical evidence gate fixes, judge hardening, and exact-match parity."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from therapy.knowledge import distill
from therapy.knowledge.user_model import UserModel


def _turn(text: str, language: str, turn_id: int = 1, ts: str = "2026-12-24T23:50:49+00:00") -> dict[str, object]:
    return {"role": "user", "id": turn_id, "language": language, "ts": ts, "text": text}


def _node(quote: str, statement: str, node_type: str = "preference") -> distill.RawCandidate:
    return {
        "kind": "node",
        "type": node_type,
        "statement": statement,
        "quotes": [{"text": quote}],
        "aliases": [],
        "never_initiate": False,
    }


def test_session2_whisper_split_quote_survives_unrelated_earlier_negations() -> None:
    text = (
        "La, la verdad es que no lo sé, pero probablemente voy a llegar allá y vamos a salir "
        "rápidamente para la casa. De su madrina. De hecho, probablemente ella ya está nerviosa "
        "porque no he llegado aún. Ah, extraño descansar, estar solo, dormir y pasar un fin de "
        "semana tranquilo. Conmigo."
    )
    quote = "extraño descansar, estar solo, dormir y pasar un fin de semana tranquilo. Conmigo."
    stmt = "The user values and misses solitary rest: being alone, sleeping, and having a quiet weekend."
    sel = distill.select_candidates([_node(quote, stmt)], [_turn(text, "es")], "s2")
    assert len(sel.kept) == 1
    assert sel.kept[0]["statement"] == stmt
    assert not sel.dropped


@pytest.mark.parametrize(
    ("language", "text", "quote", "statement", "expected_reason"),
    [
        # Reversal leaks closed: positive source + negative/privative statement MUST reject.
        ("es", "Puedo descansar los domingos.", "Puedo descansar los domingos.", "The user cannot rest on Sundays.", "evidence_polarity"),
        ("en", "I enjoy painting.", "I enjoy painting.", "The user stopped enjoying painting.", "evidence_polarity"),
        ("en", "I enjoy painting.", "I enjoy painting.", "The user rarely enjoys painting.", "evidence_polarity"),
        ("en", "I enjoy painting.", "I enjoy painting.", "The user lacks interest in painting.", "evidence_polarity"),
        ("en", "I enjoy painting.", "I enjoy painting.", "The user is unable to enjoy painting.", "evidence_polarity"),
        # BR-PT trailing negation MUST remain rejected for positive statement.
        ("pt", "Gosto de correr não.", "Gosto de correr", "The user likes running.", "evidence_polarity"),
        # Antecedent-only and counterfactual conditionals MUST stay rejected.
        ("es", "Si me gusta pintar, compro un pincel.", "me gusta pintar", "The user enjoys painting.", "evidence_condition"),
        ("en", "If I liked painting, I would buy a brush.", "If I liked painting, I would buy a brush.", "The user buys a brush when liking painting.", "evidence_condition"),
        # Past-tense bare "antes" MUST stay rejected as qualifier loss.
        ("es", "Antes me gustaba pintar, pero ya no.", "me gustaba pintar", "The user likes painting.", "evidence_qualifier"),
        # Questions MUST stay rejected with specific reason.
        ("pt", "Em qual plataforma a gente pode achar ela aqui no Brasil?", "aqui no Brasil", "The user is located in Brazil.", "evidence_question"),
        # Scenario intro on preceding clause MUST still reject.
        ("en", "Let's role-play. Painting helps me sleep.", "Painting helps me sleep", "The user finds painting helps them sleep.", "evidence_scenario"),
    ],
)
def test_evidence_gate_rejects_leaks_and_reports_specific_drop_reasons(
    language: str, text: str, quote: str, statement: str, expected_reason: str,
) -> None:
    sel = distill.select_candidates([_node(quote, statement)], [_turn(text, language)], "s")
    assert sel.kept == []
    assert sel.dropped[("node", expected_reason)] == 1  # type: ignore[index]


@pytest.mark.parametrize(
    ("language", "text", "quote", "statement"),
    [
        # Negated source + extended grammatical negator statement now passes.
        ("es", "No puedo descansar los domingos.", "No puedo descansar los domingos.", "The user cannot rest on Sundays."),
        # Temporal preposition "antes de/das" no longer trips _PAST.
        ("es", "Me despierto antes de las seis.", "Me despierto antes de las seis.", "The user wakes up before six."),
        ("pt", "Acordo antes das seis.", "Acordo antes das seis.", "The user wakes up before six."),
        # Closed clause-initial discourse negations and tag questions no longer flip polarity.
        ("es", "No sé, me encanta tocar guitarra.", "me encanta tocar guitarra.", "The user loves playing guitar."),
        ("pt", "Não sei, adoro pintar.", "adoro pintar.", "The user loves painting."),
        ("en", "I don't know, I really love hiking.", "I really love hiking.", "The user loves hiking."),
        ("es", "No, me encanta tocar guitarra.", "me encanta tocar guitarra.", "The user loves playing guitar."),
        ("es", "Me encanta tocar guitarra, ¿no?", "Me encanta tocar guitarra", "The user loves playing guitar."),
        # Whole-sentence indicative habitual conditional with conditional framing passes.
        ("es", "Si el trabajo se acumula, me salto el almuerzo.", "Si el trabajo se acumula, me salto el almuerzo.", "The user skips lunch when work piles up."),
    ],
)
def test_evidence_gate_preserves_valid_real_world_assertions(
    language: str, text: str, quote: str, statement: str,
) -> None:
    sel = distill.select_candidates([_node(quote, statement)], [_turn(text, language)], "s")
    assert len(sel.kept) == 1
    assert not sel.dropped


def test_judge_hardening_max_tokens_timestamps_and_non_sticky_empty_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = UserModel(tmp_path)
    t1 = "2026-12-20T10:00:00+00:00"
    t2 = "2026-12-22T11:00:00+00:00"
    t3 = "2026-12-24T12:00:00+00:00"
    nid = model.upsert_node(
        "thread",
        "The user feels exhausted from heavy workweeks.",
        source="conversation",
        session_id="s1",
        quotes=[{"text": "Estoy muy cansado esta semana.", "language": "es", "session_id": "s1", "turn_id": 1, "observed_at": t1}],
    )
    model.upsert_node(
        "thread",
        "The user feels exhausted from heavy workweeks.",
        source="conversation",
        session_id="s2",
        quotes=[{"text": "Sigo agotado por el trabajo.", "language": "es", "session_id": "s2", "turn_id": 2, "observed_at": t2}],
    )
    model.upsert_node(
        "thread",
        "The user feels exhausted from heavy workweeks.",
        source="conversation",
        session_id="s3",
        quotes=[{"text": "Trabajé demasiado otra vez.", "language": "es", "session_id": "s3", "turn_id": 3, "observed_at": t3}],
    )
    assert nid is not None

    seen_calls: list[tuple[dict[str, object], object]] = []
    # Call 1: empty output (adaptive thinking truncation); Call 2: unclosed <think>; Call 3: YES.
    answers = ["", "<think>Thinking about timestamps", "YES"]

    async def fake_complete(_system: str, body: str, **kwargs: object) -> str:
        seen_calls.append((json.loads(body), kwargs.get("max_tokens")))
        return answers.pop(0)

    monkeypatch.setattr(distill, "complete", fake_complete)

    # 1. Empty output -> no_verdict: NOT proposed AND NOT stickily deferred!
    p1, _ = asyncio.run(distill.graduate(model))
    assert p1 == []
    assert model.judgment_needed("node", nid) is True

    # 2. Unclosed <think> truncation -> no_verdict: still NOT stickily deferred!
    p2, _ = asyncio.run(distill.graduate(model))
    assert p2 == []
    assert model.judgment_needed("node", nid) is True

    # 3. Real YES verdict now succeeds and proposes the node!
    p3, _ = asyncio.run(distill.graduate(model))
    assert p3 == [nid]

    assert len(seen_calls) == 3
    payload, max_toks = seen_calls[0]
    assert max_toks == 128
    assert isinstance(payload["quotes"], list)
    assert "first_seen" in payload
    assert "last_seen" in payload
    assert payload.get("quote_dates") == [t1, t2, t3]


def test_exact_match_reopens_decayed_observation_and_drops_rejected_on_distill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    model = UserModel(tmp_path)
    old_ts = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    recent_ts = (datetime.now(UTC) - timedelta(days=1)).isoformat()

    # 1. Seed a decayed thread observation (never proposed/confirmed/rejected).
    decayed_id = model.upsert_node(
        "thread",
        "The user feels stretched thin by evening meetings.",
        source="conversation",
        session_id="s-old",
        quotes=[{"text": "Evening meetings leave me drained.", "language": "en", "session_id": "s-old", "turn_id": 1, "observed_at": old_ts}],
    )
    assert decayed_id is not None
    with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute(
            "UPDATE nodes SET status = 'needs_revalidation', revalidation_due_at = ? WHERE id = ?",
            (old_ts, decayed_id),
        )

    # 2. Seed a rejected node (proposed then rejected via normal lifecycle).
    rej_id = model.upsert_node(
        "pattern",
        "The user avoids phone calls.",
        source="conversation",
        session_id="s-old",
        quotes=[{"text": "I hate answering the phone.", "language": "en", "session_id": "s-old", "turn_id": 2, "observed_at": old_ts}],
    )
    assert rej_id is not None
    model.upsert_node(
        "pattern",
        "The user avoids phone calls.",
        source="conversation",
        session_id="s-old-2",
        quotes=[
            {"text": "Phone calls stress me out.", "language": "en", "session_id": "s-old-2", "turn_id": 3, "observed_at": old_ts},
            {"text": "I avoid answering calls.", "language": "en", "session_id": "s-old-2", "turn_id": 4, "observed_at": old_ts},
        ],
    )
    assert model.propose(rej_id) is True
    assert model.reject_node(rej_id) is True

    turns = [
        _turn("Evening meetings drain me again.", "en", turn_id=10, ts=recent_ts),
        _turn("I really hate answering the phone.", "en", turn_id=11, ts=recent_ts),
    ]

    async def fake_extract(_t: str, _o: list[str]) -> list[distill.RawCandidate]:
        return [
            _node("Evening meetings drain me again.", "The user feels stretched thin by evening meetings.", node_type="thread"),
            _node("I really hate answering the phone.", "The user avoids phone calls.", node_type="pattern"),
        ]

    async def always_no(_kind: object, _claim: object) -> bool:
        return False

    res = asyncio.run(
        distill.distill_session(
            model, turns, "s-new", extractor=fake_extract, judger=always_no
        )
    )
    assert decayed_id in res.promoted_nodes
    assert rej_id not in res.promoted_nodes

    decayed_after = model.get_node(decayed_id)
    assert decayed_after is not None
    assert decayed_after["status"] == "observation"

    rej_after = model.get_node(rej_id)
    assert rej_after is not None
    assert rej_after["status"] == "rejected"
    assert rej_after["n_auditable_occurrences"] == 3


def test_preserve_observed_at_keeps_historical_dates_and_avoids_reopening_expired_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "0")
    model = UserModel(tmp_path)
    old_ts = (datetime.now(UTC) - timedelta(days=25)).isoformat()
    turns = [_turn("I was exhausted from work back then.", "en", turn_id=1, ts=old_ts)]

    async def fake_extract(_t: str, _o: list[str]) -> list[distill.RawCandidate]:
        return [_node("I was exhausted from work back then.", "The user feels exhausted from work.", node_type="thread")]

    res = asyncio.run(
        distill.distill_session(
            model,
            turns,
            "s-replay",
            extractor=fake_extract,
            preserve_observed_at=True,
        )
    )
    assert len(res.promoted_nodes) == 1
    node = model.get_node(res.promoted_nodes[0])
    assert node is not None
    assert node["first_seen"] == old_ts
    assert node["last_seen"] == old_ts
    # Since thread decay is 14 days and old_ts is 25 days ago, revalidation_due_at is in the past.
    model.revalidate_stale()
    stale = model.get_node(res.promoted_nodes[0])
    assert stale is not None
    assert stale["status"] == "needs_revalidation"
