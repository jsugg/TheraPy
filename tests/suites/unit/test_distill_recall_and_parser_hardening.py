"""Unit tests for experiential thought_record resolution, modal qualifiers, and strict JSON parsing."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest

from therapy.knowledge import distill
from therapy.knowledge.schema import (
    EXPERIENTIAL_NODE_TYPES,
    compatible_resolution_types,
)
from therapy.knowledge.user_model import UserModel
from therapy.knowledge.wording import lost_qualifier
from therapy.memory.store import MemoryStore

pytestmark = pytest.mark.unit


def _as_int(value: object) -> int:
    assert isinstance(value, int)
    assert not isinstance(value, bool)
    return value


def _make_session(
    store: MemoryStore,
    user_texts: Sequence[str],
    *,
    language: str = "en",
) -> tuple[str, list[dict[str, object]]]:
    session_id = store.create_session()
    turns: list[dict[str, object]] = []
    for text in user_texts:
        tid = store.add_turn(session_id, "user", "text", language, text)
        turns.append({"id": tid, "role": "user", "text": text, "language": language})
    return session_id, turns


def test_thought_record_joins_experiential_resolution_while_structural_types_stay_isolated() -> None:
    assert "thought_record" in EXPERIENTIAL_NODE_TYPES
    assert "thought_record" in compatible_resolution_types("preference")
    assert "preference" in compatible_resolution_types("thought_record")
    assert "thought_record" in distill.RESOLUTION_PROMPT

    for isolated in ("person", "identity_fact", "boundary", "strategy", "strength"):
        assert isolated not in EXPERIENTIAL_NODE_TYPES
        assert compatible_resolution_types(isolated) == (isolated,)


def test_thought_record_resolves_cross_type_onto_existing_preference_and_respects_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)

    s1, t1 = _make_session(store, ["I feel like I always have to earn rest."])
    pref_id = model.upsert_node(
        "preference",
        "The user feels that rest must be earned first.",
        source="conversation",
        quotes=[
            {
                "text": "I feel like I always have to earn rest.",
                "session_id": s1,
                "language": "en",
                "turn_id": _as_int(t1[0]["id"]),
            }
        ],
        session_id=s1,
    )
    assert pref_id is not None

    seen_shortlists: list[list[dict[str, object]]] = []

    async def resolver(
        items: Sequence[Mapping[str, object]],
    ) -> dict[int, dict[str, object]]:
        decisions: dict[int, dict[str, object]] = {}
        for item in items:
            raw_sl = item["shortlist"]
            assert isinstance(raw_sl, list)
            sl: list[dict[str, object]] = [
                cast(dict[str, object], entry)
                for entry in cast(list[object], raw_sl)
                if isinstance(entry, dict)
            ]
            seen_shortlists.append(sl)
            if sl:
                decisions[_as_int(item["index"])] = {
                    "matches": [_as_int(sl[0]["id"])],
                    "opposites": [],
                }
        return decisions

    s2, t2 = _make_session(store, ["Rest only feels allowed after I finish everything."])

    async def extract_tr(_t: str, _o: list[str]) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "thought_record",
                "statement": "The user believes rest must be earned by finishing work first.",
                "quotes": [{"text": "Rest only feels allowed after I finish everything."}],
            }
        ]

    res = asyncio.run(
        distill.distill_session(
            model, t2, s2, extractor=extract_tr, resolver=resolver
        )
    )
    assert len(seen_shortlists) == 1
    assert [entry["id"] for entry in seen_shortlists[0]] == [pref_id]
    assert res.promoted_nodes == [pref_id]
    nodes = model.nodes(include_evidence=False)
    assert len(nodes) == 1
    assert nodes[0]["type"] == "preference"
    assert nodes[0]["n_auditable_sessions"] == 2

    # Rejecting the preference must also block a thought_record paraphrase from reviving it.
    with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute("UPDATE nodes SET status = 'rejected' WHERE id = ?", (pref_id,))

    s3, t3 = _make_session(store, ["I still think I must earn rest before stopping."])

    async def extract_tr_again(_t: str, _o: list[str]) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "thought_record",
                "statement": "The user thinks rest must be earned before stopping.",
                "quotes": [{"text": "I still think I must earn rest before stopping."}],
            }
        ]

    res_rejected = asyncio.run(
        distill.distill_session(
            model, t3, s3, extractor=extract_tr_again, resolver=resolver
        )
    )
    assert res_rejected.promoted_nodes == []
    assert len(model.nodes(include_evidence=False)) == 1


@pytest.mark.parametrize(
    ("source", "rendered"),
    [
        ("Maybe I feel overwhelmed by work.", "The user may feel overwhelmed by work."),
        ("Perhaps I need more quiet time.", "The user may need more quiet time."),
        ("Maybe I want to slow down.", "The user may want to slow down."),
        ("Possibly I prefer working alone.", "The user may prefer working alone."),
        ("Maybe I struggle with boundaries.", "The user may struggle with boundaries."),
        ("Perhaps I worry too much about deadlines.", "The user may worry about deadlines."),
        ("Maybe I find late calls draining.", "The user may find late calls draining."),
        ("Maybe I miss quiet weekends.", "The user may miss quiet weekends."),
        ("Perhaps I tend to overcommit.", "The user may tend to overcommit."),
        ("Maybe I experience burnout after travel.", "The user may experience burnout after travel."),
    ],
)
def test_possible_qualifier_recognizes_common_modal_verbs(
    source: str, rendered: str
) -> None:
    assert not lost_qualifier(source, rendered)
    selection = distill.select_candidates(
        [
            {
                "kind": "node",
                "type": "pattern",
                "statement": rendered,
                "quotes": [{"text": source}],
            }
        ],
        [{"id": 1, "role": "user", "language": "en", "text": source}],
        "s1",
    )
    assert len(selection.kept) == 1
    assert selection.dropped == {}


def test_possible_qualifier_still_rejects_dropped_tentativeness_and_month_may() -> None:
    # Dropping the tentative qualifier must still be rejected.
    assert lost_qualifier("Maybe I feel overwhelmed by work.", "The user feels overwhelmed by work.")
    # Calendar month "May" must NOT count as a tentative modal qualifier.
    assert lost_qualifier("Maybe I travel in May.", "The user travels in May.")
    assert lost_qualifier("Perhaps I move on May 15.", "The user moves on May 15.")
    assert lost_qualifier("Maybe May is busy.", "May is busy for the user.")


@pytest.mark.parametrize(
    "raw",
    [
        "```json []```",
        "```[]```",
        "```json\n[]```",
        "```json []\n```",
        "\ufeff[]",
        '\ufeff```json\n[{"kind":"node","type":"pattern","statement":"The user skips lunch.","quotes":["skip lunch"]}]\n```',
        '```json [{"kind":"node","type":"pattern","statement":"The user skips lunch.","quotes":["skip lunch"]}]```',
        '{"candidates": [{"kind":"node","type":"pattern","statement":"The user skips lunch.","quotes":["skip lunch"]}]}',
        '```json\n{"claims": [{"kind":"node","type":"pattern","statement":"The user skips lunch.","quotes":["skip lunch"]}]}\n```',
        '{"observations": []}',
        '{"items": []}',
    ],
)
def test_parse_candidates_accepts_compact_fences_bom_and_container_wrappers(
    raw: str,
) -> None:
    parsed = distill.parse_candidates(raw)
    assert isinstance(parsed, list)
    validated = distill.validate_candidates(parsed)
    assert all(item["kind"] == "node" for item in validated)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "prefix [] suffix",
        'Here they are: {"kind":"node","type":"pattern","statement":"A."}',
        'Here they are:\n```json\n[]\n```',
        "```json\n[]",
        "```",
        "```json\n```",
        "```json\n[]\n```\n```json\n[]\n```",
        "```json\n[]\n```\nNote: nothing else.",
        '{"candidates": "not-a-list"}',
        '{"candidates": [1, 2]}',
        '{"candidates": [], "extra": 1}',
    ],
)
def test_parse_candidates_keeps_strict_rejection_for_prose_and_broken_fences(
    raw: str,
) -> None:
    with pytest.raises(distill.CandidateValidationError):
        distill.validate_candidates(distill.parse_candidates(raw))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('```json [{"index": 0, "matches": [7], "opposites": []}]```', {0: {"matches": [7], "opposites": []}}),
        ('```json\n[{"index": 0, "matches": [7], "opposites": []}]```', {0: {"matches": [7], "opposites": []}}),
        ('\ufeff{"results": [{"index": 0, "matches": [7], "opposites": []}]}', {0: {"matches": [7], "opposites": []}}),
        ('{"decisions": [{"index": 1, "matches": [], "opposites": [4]}]}', {1: {"matches": [], "opposites": [4]}}),
        ('{"resolutions": []}', {}),
    ],
)
def test_parse_resolution_output_accepts_compact_fences_bom_and_wrappers(
    raw: str, expected: dict[int, dict[str, list[int]]]
) -> None:
    parsed = distill._parse_resolution_output(raw)  # pyright: ignore[reportPrivateUsage]
    assert parsed == expected


def test_parse_resolution_output_rejects_unterminated_and_extra_prose() -> None:
    for bad in ("```json\n[]", "```json\n[]\n```\nextra", json.dumps({"unknown": []})):
        with pytest.raises(distill.CandidateValidationError):
            distill._parse_resolution_output(bad)  # pyright: ignore[reportPrivateUsage]
