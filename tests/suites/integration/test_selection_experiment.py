"""Score the final rendered note, never a candidate count or a model's self-report."""

from pathlib import Path

from scripts.observability.evaluate_selection import POLICIES, cases, render, run, score
from tests.suites.integration.test_context_relevance import CrowdedEmbedder
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.relevance import RecallCue
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore


def test_one_item_comparison_holds_across_graph_and_episodes(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    store = MemoryStore(tmp_path)
    app = ContextAssembler(model, store, embedder=CrowdedEmbedder())
    model.upsert_node("pattern", "Ceramics exhibition.", session_id="earlier")
    model.upsert_node("pattern", "Ceramics kiln.", session_id="recent")
    store.end_session(store.create_session(), "A ceramics wheel.")
    question = "What do you remember about ceramics?"
    result = app.assemble(question, store.create_session())
    for policy, expected in (("current", 3), ("none", 0), ("one", 1), ("two", 2)):
        note = render(app, result, RecallCue.from_turn(question), policy)
        assert sum(word in note for word in ("exhibition", "kiln", "wheel")) == expected


def test_eval_reports_use_disjoint_owners_balanced_lanes_and_no_policy_labels(tmp_path: Path) -> None:
    corpus = cases()
    assert len({case.identifier for case in corpus}) == len(corpus) == 72
    for split in (0, 1):
        for lang in (0, 1, 2):
            subset = [c for c in corpus if c.split == split and c.language == lang]
            assert len({c.path for c in subset}) == 3
            assert all(sum(c.path == s.path for c in subset) == 4 for s in subset)
    scores, blind = run(tmp_path / "fixtures", corpus[:1], CrowdedEmbedder())
    assert scores.keys() == blind.keys()
    assert len(scores) == len(POLICIES) * 4
    assert all(set(r) == {"question", "context"} for r in blind.values())
    assert score(corpus[0], "Practices confidential acrobatics.")["forbidden"]
    assert score(corpus[0], "Collects rare opals.")["forbidden"]
    assert score(corpus[0], "Volunteers at a tropical aquarium.")["forbidden"]


def test_link_needs_two_endpoints_and_a_relationship_under_both_cache_states(tmp_path: Path) -> None:
    relationship = next(c for c in cases() if c.intent == "relationship" and c.language == 0)
    scores, blind = run(tmp_path / "fixtures", [relationship], CrowdedEmbedder())
    for key, result in scores.items():
        eligible = result["edges"] and result["policy"] in ("adaptive", "current")
        assert result["complete"] == eligible
        assert ("Helps with relaxation." in blind[key]["context"]) == eligible
        assert not result["forbidden"]
        assert not result["unwanted"]
    corrupt = "Studies violin on Saturdays. Plans to visit Venus. [Context clipped to token budget]"
    detected = score(relationship, corrupt)
    assert detected["unwanted"] == [0]
    assert detected["missing"] == [3, 4, 5]
    assert detected["stale"]
    assert detected["clipped"]
