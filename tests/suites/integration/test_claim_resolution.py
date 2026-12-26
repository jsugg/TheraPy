"""Integration tests for candidate-to-claim resolution during distillation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, cast

import pytest

from therapy.knowledge.distill import (
    RawCandidate,
    distill_session,
    graduate,
    judge_candidate,
)
from therapy.knowledge.user_model import UserModel
from therapy.memory.store import MemoryStore


def _as_int(value: object) -> int:
    assert isinstance(value, int)
    assert not isinstance(value, bool)
    return value


def _make_session(
    store: MemoryStore,
    session_id: str,
    user_texts: Sequence[str],
    *,
    day_offset: int = 0,
) -> list[dict[str, object]]:
    started = (datetime(2026, 12, 1, 10, 0, tzinfo=UTC) + timedelta(days=day_offset)).isoformat()
    with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute(
            "INSERT OR IGNORE INTO sessions (id, started_at, ended_at) VALUES (?, ?, ?)",
            (session_id, started, started),
        )
    turns: list[dict[str, object]] = []
    for index, text in enumerate(user_texts):
        turn_id = store.add_turn(session_id, "user", "text", "en", text)
        turns.append(
            {
                "id": turn_id,
                "session_id": session_id,
                "role": "user",
                "language": "en",
                "text": text,
                "ts": (
                    datetime(2026, 12, 1, 10, index, tzinfo=UTC) + timedelta(days=day_offset)
                ).isoformat(),
            }
        )
    return turns


def test_paraphrased_recurring_theme_merges_and_graduates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)

    sessions_data = [
        (
            "s1",
            ["I always accept extra weekend shifts when asked."],
            "User repeatedly accepts extra weekend work shifts",
            "I always accept extra weekend shifts when asked.",
        ),
        (
            "s2",
            ["I took on extra weekend hours even though I was exhausted."],
            "User agrees to take extra weekend work hours",
            "I took on extra weekend hours even though I was exhausted.",
        ),
        (
            "s3",
            ["I ended up agreeing to cover Saturday again."],
            "User repeatedly agrees to cover weekend shifts",
            "I ended up agreeing to cover Saturday again.",
        ),
    ]

    async def confirm_match(
        items: Sequence[Mapping[str, object]],
    ) -> dict[int, dict[str, object]]:
        decisions: dict[int, dict[str, object]] = {}
        for item in items:
            idx = _as_int(item["index"])
            shortlist = item["shortlist"]
            assert isinstance(shortlist, list)
            if shortlist:
                decisions[idx] = {"matches": [_as_int(cast(dict[str, object], shortlist[0])["id"])], "opposites": []}
        return decisions

    async def always_yes(_kind: Literal["node", "edge"], _claim: Mapping[str, object]) -> bool:
        return True

    proposed_all: list[int] = []
    for offset, (sid, texts, statement, quote) in enumerate(sessions_data):
        turns = _make_session(store, sid, texts, day_offset=offset)

        async def extractor(
            _transcript: str, _obs: list[str], stmt: str = statement, q: str = quote
        ) -> list[RawCandidate]:
            return [
                {
                    "kind": "node",
                    "type": "pattern",
                    "statement": stmt,
                    "quotes": [{"text": q}],
                    "aliases": [{"text": "extra weekend alias", "language": "en"}],
                    "never_initiate": False,
                }
            ]

        result = asyncio.run(
            distill_session(
                model,
                turns,
                sid,
                extractor=extractor,
                judger=always_yes,
                resolver=confirm_match,
            )
        )
        proposed_all.extend(result.proposed_nodes)

    nodes = model.nodes(include_evidence=True)
    assert len(nodes) == 1
    node = nodes[0]
    assert node["status"] == "proposed"
    assert node["statement"] == "User repeatedly accepts extra weekend work shifts"
    assert node["n_auditable_sessions"] == 3
    assert node["n_auditable_occurrences"] == 3
    assert proposed_all == [node["id"]]
    # Candidate wording from merged sessions must NOT be persisted as aliases.
    with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
        aliases = {
            row["alias"]
            for row in db.execute(
                "SELECT alias FROM node_aliases WHERE node_id = ?", (node["id"],)
            ).fetchall()
        }
    assert "User agrees to take extra weekend work hours" not in aliases
    assert "I took on extra weekend hours even though I was exhausted." not in aliases


def test_flag_off_keeps_paraphrased_claims_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "0")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)

    async def always_yes(_kind: Literal["node", "edge"], _claim: Mapping[str, object]) -> bool:
        return True

    for offset, (sid, text, stmt) in enumerate(
        [
            ("s1", "I always accept extra weekend shifts.", "User accepts extra weekend shifts"),
            ("s2", "I accepted another Saturday shift.", "User agrees to extra Saturday shifts"),
            ("s3", "I gave up my Sunday for work again.", "User gives up Sundays for work"),
        ]
    ):
        turns = _make_session(store, sid, [text], day_offset=offset)

        async def extractor(
            _transcript: str, _obs: list[str], s: str = stmt, q: str = text
        ) -> list[RawCandidate]:
            return [{"kind": "node", "type": "pattern", "statement": s, "quotes": [{"text": q}]}]

        result = asyncio.run(distill_session(model, turns, sid, extractor=extractor, judger=always_yes))
        assert result.proposed_nodes == []

    assert len(model.nodes(include_evidence=False)) == 3


def test_paraphrase_of_rejected_claim_is_dropped_even_with_live_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    turns1 = _make_session(store, "s1", ["I overwork on weekends."], day_offset=0)
    rejected_id = model.upsert_node(
        "pattern",
        "User overworks on weekends",
        source="conversation",
        quotes=[{"text": "I overwork on weekends.", "session_id": "s1", "language": "en", "turn_id": _as_int(turns1[0]["id"])}],
        session_id="s1",
    )
    assert rejected_id is not None
    with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute("UPDATE nodes SET status = 'rejected' WHERE id = ?", (rejected_id,))

    turns2 = _make_session(store, "s2", ["I work too many hours on Saturdays."], day_offset=1)
    live_id = model.upsert_node(
        "pattern",
        "User works long hours on Saturdays",
        source="conversation",
        quotes=[{"text": "I work too many hours on Saturdays.", "session_id": "s2", "language": "en", "turn_id": _as_int(turns2[0]["id"])}],
        session_id="s2",
    )
    assert live_id is not None

    turns3 = _make_session(store, "s3", ["I never rest on weekends."], day_offset=2)

    async def extractor(_transcript: str, _obs: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "User skips weekend rest for work",
                "quotes": [{"text": "I never rest on weekends."}],
            }
        ]

    async def resolver(items: Sequence[Mapping[str, object]]) -> dict[int, dict[str, object]]:
        # Both live sibling and rejected claim match -> must drop candidate entirely.
        return {_as_int(items[0]["index"]): {"matches": [live_id, rejected_id], "opposites": []}}

    result = asyncio.run(
        distill_session(model, turns3, "s3", extractor=extractor, resolver=resolver)
    )
    assert result.promoted_nodes == []
    statements = {n["statement"] for n in model.nodes(include_evidence=False)}
    assert "User skips weekend rest for work" not in statements
    live_node = model.get_node(live_id)
    assert live_node is not None
    assert live_node["n_auditable_sessions"] == 1


def test_opposite_contradiction_holds_observation_and_leaves_confirmed_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    t1 = _make_session(store, "s1", ["I never enjoy morning walks.", "I hate waking up early."])
    obs_id = model.upsert_node(
        "pattern",
        "User avoids morning walks",
        source="conversation",
        quotes=[{"text": "I never enjoy morning walks.", "session_id": "s1", "language": "en", "turn_id": _as_int(t1[0]["id"])}],
        session_id="s1",
    )
    conf_id = model.add_user_statement(
        "pattern",
        "User dislikes waking up early",
        session_id="s1",
        quote={"text": "I hate waking up early.", "session_id": "s1", "language": "en", "turn_id": _as_int(t1[1]["id"])},
    )
    assert obs_id is not None
    assert conf_id is not None

    t2 = _make_session(store, "s2", ["Morning walks are my favorite part of the day now."], day_offset=2)

    async def extractor(_transcript: str, _obs: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "User loves morning walks",
                "quotes": [{"text": "Morning walks are my favorite part of the day now."}],
            }
        ]

    async def resolver(items: Sequence[Mapping[str, object]]) -> dict[int, dict[str, object]]:
        return {_as_int(items[0]["index"]): {"matches": [], "opposites": [obs_id, conf_id]}}

    asyncio.run(distill_session(model, t2, "s2", extractor=extractor, resolver=resolver))
    obs_node = model.get_node(obs_id)
    conf_node = model.get_node(conf_id)
    assert obs_node is not None
    assert obs_node["status"] == "needs_revalidation"
    assert conf_node is not None
    assert conf_node["status"] == "confirmed"
    statements = {n["statement"] for n in model.nodes(include_evidence=False)}
    assert "User loves morning walks" in statements


def test_stale_observation_reopens_when_matched_and_edges_attach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    t1 = _make_session(store, "s1", ["I am worried about the quarterly launch."], day_offset=0)
    thread_id = model.upsert_node(
        "thread",
        "User is stressed about quarterly launch",
        source="conversation",
        quotes=[{"text": "I am worried about the quarterly launch.", "session_id": "s1", "language": "en", "turn_id": _as_int(t1[0]["id"])}],
        session_id="s1",
    )
    assert thread_id is not None
    # Make it stale (15 days past) so revalidate_stale marks it needs_revalidation.
    past = (datetime.now(UTC) - timedelta(days=15)).isoformat()
    with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute("UPDATE nodes SET revalidation_due_at = ? WHERE id = ?", (past, thread_id))

    t2 = _make_session(
        store,
        "s2",
        ["The product launch deadline is keeping me up.", "Deep breathing calms my launch nerves."],
        day_offset=15,
    )

    async def extractor(_transcript: str, _obs: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "thread",
                "statement": "User feels anxious about launch deadline",
                "quotes": [{"text": "The product launch deadline is keeping me up."}],
            },
            {
                "kind": "node",
                "type": "strategy",
                "statement": "Deep breathing helps user calm down",
                "quotes": [{"text": "Deep breathing calms my launch nerves."}],
            },
            {
                "kind": "edge",
                "type": "soothes",
                "src": "Deep breathing helps user calm down",
                "dst": "User feels anxious about launch deadline",
                "statement": "Deep breathing soothes launch anxiety",
                "quotes": [{"text": "Deep breathing calms my launch nerves."}],
            },
        ]

    async def resolver(items: Sequence[Mapping[str, object]]) -> dict[int, dict[str, object]]:
        decisions: dict[int, dict[str, object]] = {}
        for item in items:
            if item["type"] == "thread":
                decisions[_as_int(item["index"])] = {"matches": [thread_id], "opposites": []}
        return decisions

    result = asyncio.run(
        distill_session(model, t2, "s2", extractor=extractor, resolver=resolver)
    )
    reopened = model.get_node(thread_id)
    assert reopened is not None
    assert reopened["status"] == "observation"
    assert reopened["n_auditable_sessions"] == 2
    assert len(result.promoted_edges) == 1
    edge = model.get_edge(result.promoted_edges[0])
    assert edge is not None
    assert edge["dst"] == thread_id


def test_graduate_skips_identity_fact_person_and_boundary(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    for node_type, stmt in (
        ("identity_fact", "User lives in Buenos Aires"),
        ("person", "User has a sister who is a psychologist"),
        ("boundary", "User prefers not to discuss politics"),
        ("pattern", "User feels calmer after morning walks"),
    ):
        for offset, sid in enumerate(("s1", "s2", "s3")):
            quote = f"{stmt} occurrence {offset}"
            turns = _make_session(store, f"{node_type}_{sid}", [quote], day_offset=offset)
            model.upsert_node(
                node_type,
                stmt,
                source="conversation",
                quotes=[{"text": quote, "session_id": f"{node_type}_{sid}", "language": "en", "turn_id": _as_int(turns[0]["id"])}],
                session_id=f"{node_type}_{sid}",
            )

    async def always_yes(_kind: Literal["node", "edge"], _claim: Mapping[str, object]) -> bool:
        return True

    proposed_nodes, _ = asyncio.run(graduate(model, judger=always_yes))
    proposed_types = {
        node["type"] for node in model.nodes(include_evidence=False) if node["id"] in proposed_nodes
    }
    assert proposed_types == {"pattern"}


def test_delete_session_clears_matching_node_aliases(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    secret_quote = "I hate my Tuesday morning commute"
    t1 = _make_session(store, "s1", [secret_quote], day_offset=0)
    t2 = _make_session(store, "s2", ["Traffic drains my energy"], day_offset=1)
    node_id = model.upsert_node(
        "pattern",
        "Commuting drains user's energy",
        source="conversation",
        quotes=[{"text": secret_quote, "session_id": "s1", "language": "en", "turn_id": _as_int(t1[0]["id"])}],
        session_id="s1",
    )
    assert node_id is not None
    with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute(
            "INSERT OR IGNORE INTO node_aliases (node_id, alias, alias_key, language, created_at) "
            "VALUES (?, ?, ?, 'en', ?)",
            (node_id, secret_quote, secret_quote.casefold(), datetime.now(UTC).isoformat()),
        )
    model.upsert_node(
        "pattern",
        "Commuting drains user's energy",
        source="conversation",
        quotes=[{"text": "Traffic drains my energy", "session_id": "s2", "language": "en", "turn_id": _as_int(t2[0]["id"])}],
        session_id="s2",
    )

    model.delete_session_evidence("s1", remove_derived=False)
    with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
        remaining_aliases = [
            row["alias"]
            for row in db.execute(
                "SELECT alias FROM node_aliases WHERE node_id = ?", (node_id,)
            ).fetchall()
        ]
    assert secret_quote not in remaining_aliases


def test_judge_candidate_samples_at_least_one_quote_per_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payload: list[dict[str, object]] = []

    async def fake_complete(_system: str, body: str, **_kwargs: object) -> str:
        captured_payload.append(json.loads(body))
        return "YES"

    monkeypatch.setattr("therapy.knowledge.distill.complete", fake_complete)
    claim: dict[str, object] = {
        "statement": "User feels grounded after morning walks",
        "n_auditable_occurrences": 4,
        "n_auditable_sessions": 2,
        "source": "conversation",
        "quotes": [
            {"session_id": "s1", "language": "en", "turn_id": 1, "text": "Walk 1 in session 1"},
            {"session_id": "s1", "language": "en", "turn_id": 2, "text": "Walk 2 in session 1"},
            {"session_id": "s1", "language": "en", "turn_id": 3, "text": "Walk 3 in session 1"},
            {"session_id": "s2", "language": "en", "turn_id": 4, "text": "Walk 4 in session 2"},
        ],
    }
    assert asyncio.run(judge_candidate("node", claim)) is True
    assert captured_payload
    quotes = captured_payload[0]["quotes"]
    assert isinstance(quotes, list)
    assert "Walk 4 in session 2" in quotes


def test_target_edited_during_resolution_fails_closed_without_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    t1 = _make_session(store, "s1", ["I skip lunch when busy."], day_offset=0)
    target_id = model.upsert_node(
        "pattern",
        "User skips lunch when busy",
        source="conversation",
        quotes=[{"text": "I skip lunch when busy.", "session_id": "s1", "language": "en", "turn_id": _as_int(t1[0]["id"])}],
        session_id="s1",
    )
    assert target_id is not None

    t2 = _make_session(store, "s2", ["I forgot to eat midday because of meetings."], day_offset=1)

    async def extractor(_transcript: str, _obs: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "User misses midday meals during busy workdays",
                "quotes": [{"text": "I forgot to eat midday because of meetings."}],
            }
        ]

    async def resolver_mutating_target(
        items: Sequence[Mapping[str, object]],
    ) -> dict[int, dict[str, object]]:
        # Simulate user editing the target statement concurrently while confirm call ran.
        with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute(
                "UPDATE nodes SET statement = ?, statement_key = ? WHERE id = ?",
                ("User eats lunch late on busy days", "user eats lunch late on busy days", target_id),
            )
        return {_as_int(items[0]["index"]): {"matches": [target_id], "opposites": []}}

    result = asyncio.run(
        distill_session(model, t2, "s2", extractor=extractor, resolver=resolver_mutating_target)
    )
    assert result.promoted_nodes == []
    assert len(model.nodes(include_evidence=False)) == 1
    loaded = model.get_node(target_id)
    assert loaded is not None
    assert loaded["n_auditable_sessions"] == 1


def test_polarity_gate_rejects_opposite_polarity_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    t1 = _make_session(store, "s1", ["I do not enjoy running outdoors."], day_offset=0)
    target_id = model.upsert_node(
        "preference",
        "User dislikes running outdoors",
        source="conversation",
        quotes=[{"text": "I do not enjoy running outdoors.", "session_id": "s1", "language": "en", "turn_id": _as_int(t1[0]["id"])}],
        session_id="s1",
    )
    assert target_id is not None

    t2 = _make_session(store, "s2", ["I love running outdoors in the park."], day_offset=1)

    async def extractor(_transcript: str, _obs: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "preference",
                "statement": "User enjoys running outdoors",
                "quotes": [{"text": "I love running outdoors in the park."}],
            }
        ]

    async def wrong_resolver(items: Sequence[Mapping[str, object]]) -> dict[int, dict[str, object]]:
        return {_as_int(items[0]["index"]): {"matches": [target_id], "opposites": []}}

    asyncio.run(distill_session(model, t2, "s2", extractor=extractor, resolver=wrong_resolver))
    # Must NOT have merged positive quote onto negative claim!
    target = model.get_node(target_id)
    assert target is not None
    assert target["n_auditable_sessions"] == 1


def test_cross_type_experiential_resolution_merges_graduates_and_queues_insight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Experiential claims labeled preference/thread/goal across 3 sessions merge onto the oldest node and graduate."""
    from therapy.knowledge.insight import InsightService

    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)

    sessions_data = [
        (
            "s1",
            "preference",
            "Ah, extraño descansar, estar solo, dormir y pasar un fin de semana tranquilo.",
            "The user misses and wants unstructured rest time: a weekend resting and playing guitar.",
        ),
        (
            "s2",
            "thread",
            "extraño un fin de semana solo, descansando, sin hacer nada más que descansar y tocar guitarra",
            "The user misses having a weekend alone, just resting and playing guitar.",
        ),
        (
            "s3",
            "goal",
            "But yeah, I mi- I miss a little me time, playing the guitar, doing... Nothing.",
            "The user wants me time for himself to rest and play guitar.",
        ),
    ]

    seen_shortlists: list[list[dict[str, object]]] = []

    async def confirm_cross_type(
        items: Sequence[Mapping[str, object]],
    ) -> dict[int, dict[str, object]]:
        decisions: dict[int, dict[str, object]] = {}
        for item in items:
            idx = _as_int(item["index"])
            shortlist = item["shortlist"]
            assert isinstance(shortlist, list)
            seen_shortlists.append(cast(list[dict[str, object]], shortlist))
            if shortlist:
                decisions[idx] = {
                    "matches": [_as_int(cast(dict[str, object], shortlist[0])["id"])],
                    "opposites": [],
                }
        return decisions

    async def always_yes(_kind: Literal["node", "edge"], _claim: Mapping[str, object]) -> bool:
        return True

    proposed_all: list[int] = []
    for offset, (sid, node_type, text, stmt) in enumerate(sessions_data):
        turns = _make_session(store, sid, [text], day_offset=offset)

        async def extractor(
            _transcript: str,
            _obs: list[str],
            nt: str = node_type,
            s: str = stmt,
            q: str = text,
        ) -> list[RawCandidate]:
            return [{"kind": "node", "type": nt, "statement": s, "quotes": [{"text": q}]}]

        res = asyncio.run(
            distill_session(
                model,
                turns,
                sid,
                extractor=extractor,
                judger=always_yes,
                resolver=confirm_cross_type,
            )
        )
        proposed_all.extend(res.proposed_nodes)

    # Resolver received existing preference node (with its type label) when s2/s3 emitted thread/goal.
    assert len(seen_shortlists) == 2
    assert all(entry.get("type") == "preference" for sl in seen_shortlists for entry in sl)

    nodes = model.nodes(include_evidence=True)
    assert len(nodes) == 1
    node = nodes[0]
    assert node["type"] == "preference"
    assert node["status"] == "proposed"
    assert node["n_auditable_occurrences"] == 3
    assert node["n_auditable_sessions"] == 3
    assert proposed_all == [node["id"]]

    insights = InsightService(model).list()
    assert len(insights) == 1
    assert insights[0]["claim_id"] == node["id"]
    assert insights[0]["state"] == "queued"


def test_non_experiential_types_stay_strictly_isolated_in_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Entity and hard structural types never enter experiential shortlists or merge cross-type."""
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)

    t1 = _make_session(
        store,
        "s1",
        [
            "Juliana brought breakfast in bed.",
            "My guitar is in my apartment.",
            "Deep breathing helps me calm down.",
            "I stay calm under pressure.",
        ],
    )
    person_id = model.upsert_node(
        "person",
        "The user has a close person named Juliana.",
        source="conversation",
        quotes=[{"text": "Juliana brought breakfast in bed.", "session_id": "s1", "language": "en", "turn_id": _as_int(t1[0]["id"])}],
        session_id="s1",
    )
    fact_id = model.upsert_node(
        "identity_fact",
        "The user keeps his guitar in his apartment.",
        source="conversation",
        quotes=[{"text": "My guitar is in my apartment.", "session_id": "s1", "language": "en", "turn_id": _as_int(t1[1]["id"])}],
        session_id="s1",
    )
    strategy_id = model.upsert_node(
        "strategy",
        "Deep breathing helps the user calm down.",
        source="conversation",
        quotes=[{"text": "Deep breathing helps me calm down.", "session_id": "s1", "language": "en", "turn_id": _as_int(t1[2]["id"])}],
        session_id="s1",
    )
    strength_id = model.upsert_node(
        "strength",
        "The user stays calm under pressure.",
        source="conversation",
        quotes=[{"text": "I stay calm under pressure.", "session_id": "s1", "language": "en", "turn_id": _as_int(t1[3]["id"])}],
        session_id="s1",
    )
    assert all(x is not None for x in (person_id, fact_id, strategy_id, strength_id))

    # None of person/identity_fact/strategy/strength may appear in experiential shortlists.
    assert model.resolution_candidates("thread") == []
    assert model.resolution_candidates("preference") == []
    assert [r["id"] for r in model.resolution_candidates("person")] == [person_id]
    assert [r["id"] for r in model.resolution_candidates("identity_fact")] == [fact_id]
    assert [r["id"] for r in model.resolution_candidates("strategy")] == [strategy_id]
    assert [r["id"] for r in model.resolution_candidates("strength")] == [strength_id]

    # Fail-closed guard inside _merge_resolved_node_tx rejects incompatible cross-type merge.
    assert fact_id is not None
    with model._connect() as conn, conn:  # pyright: ignore[reportPrivateUsage]
        merged_id, outcome = model._merge_resolved_node_tx(  # pyright: ignore[reportPrivateUsage]
            conn,
            target_id=fact_id,
            expected_statement="The user keeps his guitar in his apartment.",
            candidate_type="thread",
            candidate_statement="The user misses having his guitar nearby.",
            quotes=[{"text": "My guitar is in my apartment.", "session_id": "s2", "language": "en"}],
            session_id="s2",
            never_initiate=False,
            extractor_version="phase4-distill-v4",
            evidence_key="test:incompatible",
            appended=False,
        )
    assert merged_id is None
    assert outcome == "dropped_changed"


def test_cross_type_exact_match_merges_and_respects_rejection_and_tombstone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)

    # 1. Cross-type exact match merges onto existing preference node instead of creating a thread duplicate.
    t1 = _make_session(store, "s1", ["I miss quiet weekends alone."], day_offset=0)
    pref_id = model.upsert_node(
        "preference",
        "The user misses quiet weekends alone.",
        source="conversation",
        quotes=[{"text": "I miss quiet weekends alone.", "session_id": "s1", "language": "en", "turn_id": _as_int(t1[0]["id"])}],
        session_id="s1",
    )
    assert pref_id is not None

    t2 = _make_session(store, "s2", ["I still miss quiet weekends alone."], day_offset=1)

    async def extract_thread(_t: str, _o: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "thread",
                "statement": "The user misses quiet weekends alone.",
                "quotes": [{"text": "I still miss quiet weekends alone."}],
            }
        ]

    res = asyncio.run(distill_session(model, t2, "s2", extractor=extract_thread))
    assert res.promoted_nodes == [pref_id]
    assert len(model.nodes(include_evidence=False)) == 1
    merged = model.get_node(pref_id)
    assert merged is not None
    assert merged["type"] == "preference"
    assert merged["n_auditable_sessions"] == 2

    # 2. Rejected cross-type exact match drops the candidate without reviving or duplicating.
    with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute("UPDATE nodes SET status = 'rejected' WHERE id = ?", (pref_id,))
    t3 = _make_session(store, "s3", ["I miss quiet weekends alone again."], day_offset=2)

    async def extract_pattern(_t: str, _o: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "The user misses quiet weekends alone.",
                "quotes": [{"text": "I miss quiet weekends alone again."}],
            }
        ]

    res_rej = asyncio.run(distill_session(model, t3, "s3", extractor=extract_pattern))
    assert res_rej.promoted_nodes == []
    assert len(model.nodes(include_evidence=False)) == 1

    # 3. Tombstoning (deleting) a preference blocks resurrecting exact statement under thread.
    t4 = _make_session(store, "s4", ["I love late night silence."], day_offset=3)
    del_id = model.upsert_node(
        "preference",
        "The user loves late night silence.",
        source="conversation",
        quotes=[{"text": "I love late night silence.", "session_id": "s4", "language": "en", "turn_id": _as_int(t4[0]["id"])}],
        session_id="s4",
    )
    assert del_id is not None
    assert model.delete_node(del_id) is True

    t5 = _make_session(store, "s5", ["I really love late night silence."], day_offset=4)

    async def extract_tombstoned_as_thread(_t: str, _o: list[str]) -> list[RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "thread",
                "statement": "The user loves late night silence.",
                "quotes": [{"text": "I really love late night silence."}],
            }
        ]

    res_del = asyncio.run(
        distill_session(model, t5, "s5", extractor=extract_tombstoned_as_thread)
    )
    assert res_del.promoted_nodes == []
    assert all(
        n["statement"] != "The user loves late night silence."
        for n in model.nodes(include_evidence=False)
    )

