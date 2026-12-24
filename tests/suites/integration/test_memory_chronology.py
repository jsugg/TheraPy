"""Recovered memories must retain the user's chronology and evidence."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path

import pytest

from therapy.knowledge import distill
from therapy.knowledge.user_model import UserModel, render_context
from therapy.memory import summarizer


def test_recovered_observation_uses_source_date_without_quoting_the_turn(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    for sid, day in (("later-session", "09"), ("recovered-session", "03")):
        distill.promote(
            model,
            [
                {
                    "kind": "node",
                    "type": "thread",
                    "statement": "Preparing a recital tomorrow.",
                    "quotes": ["private source words"],
                }
            ],
            sid,
            turns=[
                {
                    "role": "user",
                    "id": 12,
                    "ts": f"2021-01-{day}T18:12:00+00:00",
                    "text": "private source words",
                }
            ],
        )
    graph = model.assemble_context("What do you remember about my recital?")
    note = render_context(graph)
    assert note is not None
    assert "Relevant now" not in note
    assert "[2021-01-09]" in note
    assert "recital" in note
    assert "pending" in note
    assert "correction" in note
    assert "private source words" not in note
    assert "later-session" not in note
    assert graph["walk_nodes"][0].get("latest_source_session_id") == "later-session"
    assert not graph["walk_nodes"][0]["quotes"]
    assert not graph["walk_nodes"][0]["sessions"]


def test_two_spans_of_one_turn_are_one_occasion_even_after_recovery(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    judgments: list[int] = []

    async def accept(_kind: str, claim: Mapping[str, object]) -> bool:
        judgments.append(int(str(claim["n_auditable_occurrences"])))
        return True

    async def extract(_transcript: str, _obs: list[str]) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Prefers walking home.",
                "quotes": ["walk home", "after class"],
            }
        ]

    for sid in ("one", "two", "three"):
        result = asyncio.run(
            distill.distill_session(
                model,
                [{"role": "user", "id": 7, "text": "I walk home after class."}],
                sid,
                extractor=extract,
                judger=accept,
            )
        )
        claim = model.nodes()[0]
        expected = {"one": 1, "two": 2, "three": 3}[sid]
        assert len(claim["quotes"]) == 2 * expected
        assert claim["n_occurrences"] == claim["n_auditable_occurrences"] == expected
        assert result.proposed_nodes == ([claim["id"]] if sid == "three" else [])
    assert judgments == [3]


@pytest.mark.parametrize(
    ("language", "correction"),
    [
        ("en", "That already happened."),
        ("es", "Eso ya pasó."),
        ("pt", "Isso já aconteceu."),
    ],
)
def test_offline_memory_inputs_use_only_dated_user_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str, correction: str
) -> None:
    turns: list[dict[str, object]] = [
        {"id": 1, "role": "assistant", "text": "Is the recital still tomorrow?"},
        {
            "id": 2,
            "role": "user",
            "language": language,
            "modality": "voice",
            "text": correction,
            "ts": "2021-01-10T02:00:00+00:00",
        },
    ]
    inputs: list[str] = []

    async def complete(_system: str, user: str, **_kwargs: object) -> str:
        inputs.append(user)
        return "The user corrected a past date."

    async def extract(transcript: str, _obs: list[str]) -> list[distill.RawCandidate]:
        inputs.append(transcript)
        return []

    monkeypatch.setattr(summarizer, "complete", complete)
    asyncio.run(summarizer.LLMSummarizer().summarize(turns))
    asyncio.run(
        distill.distill_session(UserModel(tmp_path), turns, "s", extractor=extract)
    )
    assert len(inputs) == 2
    for transcript in inputs:
        # Phase 2 provides labelled companion turns as context alongside dated user turns.
        assert "assistant (unknown): Is the recital still tomorrow?" in transcript
        assert "2021-01-10" in transcript
        assert correction in transcript


def test_legacy_span_counts_cannot_trigger_a_new_proposal(tmp_path: Path) -> None:
    import sqlite3

    model = UserModel(tmp_path)
    for sid in ("one", "two"):
        model.upsert_node(
            "pattern",
            "Walking helps.",
            session_id=sid,
            quotes=[
                {"text": "walking", "language": "en", "turn_id": 17},
                {"text": "helps", "language": "en", "turn_id": 17},
            ],
        )
    with sqlite3.connect(tmp_path / "therapy-v2.db") as db:
        db.execute("UPDATE nodes SET n_occurrences = 4, n_auditable_occurrences = 4")

    async def never_judge(_kind: str, _claim: Mapping[str, object]) -> bool:
        pytest.fail("Two turns are below the longitudinal evidence floor")

    claim = model.nodes()[0]
    assert claim["n_auditable_occurrences"] == claim["n_occurrences"] == 2
    assert asyncio.run(distill.graduate(model, judger=never_judge)) == ([], [])
    assert not model.propose(claim["id"])


def test_longitudinal_judge_sees_independent_quotes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    bodies: list[str] = []

    async def complete(_system: str, body: str, **_kwargs: object) -> str:
        bodies.append(body)
        return "NO"

    monkeypatch.setattr(distill, "complete", complete)
    asyncio.run(
        distill.judge_candidate(
            "node",
            {
                "statement": "Prefers walking home.",
                "source": "conversation",
                "n_auditable_occurrences": 3,
                "n_auditable_sessions": 2,
                "quotes": [
                    {"text": "walk home", "session_id": "one", "turn_id": 1},
                    {"text": "after class", "session_id": "one", "turn_id": 1},
                    {"text": "on foot", "session_id": "one", "turn_id": 2},
                    {"text": "instead of driving", "session_id": "two", "turn_id": 1},
                ],
            },
        )
    )
    assert json.loads(bodies[0])["quotes"] == [
        "walk home",
        "on foot",
        "instead of driving",
    ]


def test_missing_turn_time_never_becomes_a_processing_date(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    model.upsert_node(
        "thread",
        "Preparing a recital tomorrow.",
        session_id="legacy",
        quotes=[{"text": "recital", "turn_id": 8, "language": "en"}],
    )
    graph = model.assemble_context("recital")
    note = render_context(graph)
    assert note is not None
    assert "recital" in note
    assert not graph["walk_nodes"][0].get("latest_source_at")
    assert "[" not in note


def test_timing_correction_keeps_later_recall_dated_even_when_clipped(
    tmp_path: Path,
) -> None:
    from tests.suites.integration.test_context import SemanticTestEmbedder
    from therapy.knowledge.context import ContextAssembler, ContextBudget
    from therapy.memory import MemoryStore

    model = UserModel(tmp_path)
    store = MemoryStore(tmp_path)
    prior = store.create_session()
    model.upsert_node(
        "thread",
        "Recital tomorrow. " + "Planning details. " * 40,
        session_id=prior,
        quotes=[
            {
                "turn_id": 15,
                "language": "en",
                "text": "my recital",
                "observed_at": "2021-05-15T17:00:00+00:00",
            }
        ],
    )
    store.end_session(prior, "The user planned a recital.")
    context = ContextAssembler(
        model,
        store,
        embedder=SemanticTestEmbedder(),
        budget=ContextBudget(max_tokens=115),
    )
    for correction, request in (
        ("That recital already happened.", "Do you remember my recital?"),
        ("Ese recital ya pasó.", "¿Te acuerdas de mi recital?"),
        ("O recital já aconteceu.", "Você lembra do meu recital?"),
    ):
        assert (
            "recital"
            not in (context.assemble(correction, "live")["note"] or "").lower()
        )
        assert (
            "recital" not in (context.assemble("Hello", "next")["note"] or "").lower()
        )
        result = context.assemble(request, "next")
        assert not result["episodes"]
        note = result["note"] or ""
        assert "[2021-05-15] (observation) Recital tomorrow." in note
        assert "pending" in note
        assert "correction" in note
        assert note.endswith("[Context clipped to token budget]")
    model.add_boundary("never_store", "recital")
    assert (
        "recital"
        not in (
            context.assemble("Do you remember my recital?", "next")["note"] or ""
        ).lower()
    )


@pytest.mark.parametrize("state", ["new", "edited", "proposed"])
def test_appended_evidence_uses_each_claims_source_interval_and_preserves_newer_edits(
    tmp_path: Path, state: str,
) -> None:
    import sqlite3
    from datetime import UTC, datetime, timedelta

    from therapy.memory import MemoryStore

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    earlier = datetime.now(UTC) - timedelta(days=70)
    later = earlier + timedelta(days=4)
    reading = "Reads before bed."
    rest = "Sleeps well."
    link = "Reading helps sleep."
    calls: list[list[str]] = []

    async def extract(_transcript: str, observations: list[str]) -> list[distill.RawCandidate]:
        calls.append(observations)
        if observations == ["Hello"]:
            return []
        return [
            {"kind": "node", "type": "pattern", "statement": reading,
             "quotes": ["another book", "reading before bed"]},
            {"kind": "node", "type": "preference", "statement": rest,
             "quotes": ["slept well"]},
            {"kind": "edge", "type": "supports", "src": reading, "dst": rest,
             "statement": link, "quotes": ["reading before bed"]},
        ]

    def run() -> distill.DistillResult:
        return asyncio.run(distill.distill_session(
            model, store.session_turns(sid), sid, extractor=extract, lease_g=store.session_lease(sid),
        ))

    store.add_turn(sid, "user", "voice", "en", "Hello", pending_observation=True)
    model.drain_pending_turn_observations()
    first = run()
    saved = None
    relation = None
    if state != "new":
        dst = model.add_user_statement("preference", rest)
        assert dst is not None
        if state == "edited":
            src = model.upsert_node("pattern", "Old wording.")
            assert src is not None
            assert model.edit_node(src, statement=reading, never_initiate=True)
            edge_id = model.upsert_edge(src, dst, "supports", statement="Earlier wording.")
            assert edge_id is not None
            assert model.edit_edge(edge_id, statement=link)
        else:
            src = edge_id = None
            for session_id in ("one", "two", "three"):
                src = model.upsert_node("pattern", reading, session_id=session_id)
                assert src is not None
                edge_id = model.upsert_edge(src, dst, "supports", statement=link, session_id=session_id)
            assert src is not None
            assert edge_id is not None
            assert model.propose(src)
            assert model.propose_edge(edge_id)
        saved = model.get_node(src)
        relation = model.get_edge(edge_id)
    texts = ["I like reading before bed and slept well.", "I started another book."]
    for text, when in zip(texts, (earlier, later), strict=True):
        tid = store.add_turn(sid, "user", "voice", "en", text, pending_observation=True)
        with sqlite3.connect(tmp_path / "therapy-v2.db") as db:
            db.execute("UPDATE turns SET ts = ? WHERE id = ?", (when.isoformat(), tid))
    model.drain_pending_turn_observations()
    store.end_session(sid, "Reading")
    assert run().run_id == run().run_id == first.run_id
    assert calls == [["Hello"], texts]
    by_statement = {n["statement"]: n for n in model.nodes()}
    node = by_statement[reading]
    [edge] = model.edges()
    assert {q.get("observed_at") for q in node["quotes"]} == {earlier.isoformat(), later.isoformat()}
    assert [q.get("observed_at") for q in edge["quotes"]] == [earlier.isoformat()]
    if state != "new":
        assert saved is not None
        assert relation is not None
        assert node["never_initiate"] == saved["never_initiate"]
        for key in ("last_seen", "revalidation_due_at", "status", "source", "user_edited"):
            assert node[key] == saved[key]
            assert edge[key] == relation[key]
        if state == "edited":
            assert node["first_seen"] == saved["first_seen"]
            assert edge["first_seen"] == relation["first_seen"]
        else:
            assert node["first_seen"] == edge["first_seen"] == earlier.isoformat()
    else:
        assert node["first_seen"] == edge["first_seen"] == edge["last_seen"] == earlier.isoformat()
        assert node["last_seen"] == later.isoformat()
        assert by_statement[rest]["last_seen"] == earlier.isoformat()
        assert node["revalidation_due_at"] == (later + timedelta(days=56)).isoformat()
        assert edge["revalidation_due_at"] == (earlier + timedelta(days=56)).isoformat()
        assert node["status"] == edge["status"] == "needs_revalidation"


@pytest.mark.parametrize(("source", "asserted"), [
    ("Let's role-play. I enjoy painting.", "I play tennis."),
    ("Vamos fingir. Eu gosto de pintar.", "Eu jogo tênis."),
    ("Imagina esto. Me gusta pintar.", "Juego al tenis."),
])
def test_episode_input_excludes_fiction_before_inference(
    source: str, asserted: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[str] = []

    async def complete(system: str, transcript: str, **kwargs: object) -> str:
        sent.append(transcript)
        return "Plays tennis."

    monkeypatch.setattr(summarizer, "complete", complete)
    service = summarizer.LLMSummarizer()
    turns: list[dict[str, object]] = [{"role": "user", "text": source}]
    assert asyncio.run(service.summarize(turns)) == ""
    assert not sent
    turns.append({"role": "user", "text": asserted})
    assert asyncio.run(service.summarize(turns)) == "Plays tennis."
    assert len(sent) == 1
    assert asserted in sent[0]
    assert source.split(". ")[1] not in sent[0]


def test_summary_preserves_chat_content_without_reviving_withheld_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[str] = []

    async def complete(system: str, transcript: str, **kwargs: object) -> str:
        sent.append(transcript)
        return "Plays tennis."

    monkeypatch.setattr(summarizer, "complete", complete)
    turns: list[dict[str, object]] = [
        {"role": "assistant", "content": "Do you play chess?"},
        {"role": "user", "content": "Imagine this. I play chess."},
        {"role": "user", "content": [{"text": "I play chess."}]},
        {"role": "user", "text": "", "content": "Withheld."},
        {"role": "user", "text": None, "content": "Withheld."},
    ]
    service = summarizer.LLMSummarizer()
    assert asyncio.run(service.summarize(turns)) == ""
    assert not sent
    turns.extend([
        {"role": "user", "content": "Juego al tenis.", "language": "es",
         "modality": "text", "ts": "2026-12-18T13:10:00Z"},
        {"role": "user", "text": "On Fridays.", "content": "On Tuesdays."},
    ])
    assert asyncio.run(service.summarize(turns)) == "Plays tennis."
    assert sent == [
        "assistant (unknown): Do you play chess?\n"
        "[2026-12-18] user (es, text): Juego al tenis.\n"
        "user (unknown, unknown): On Fridays."
    ]
