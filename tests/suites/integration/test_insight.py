"""Durable insight delivery and conversational resolution tests (Phase 4 D)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.utils.type_contracts import MetricCall
from therapy.knowledge import insight
from therapy.knowledge.user_model import GraphNode, UserModel


def _proposed_node(model: UserModel, statement: str = "Skips lunch when busy.") -> int:
    node_id: int | None = None
    for session_id in ("s1", "s1", "s2"):
        node_id = model.upsert_node("pattern", statement, session_id=session_id)
    assert node_id is not None
    assert model.propose(node_id)
    return node_id


def _node(model: UserModel, node_id: int) -> GraphNode:
    """Return one required graph node for assertions."""
    node = model.get_node(node_id)
    assert node is not None
    return node


def test_explicit_model_directory_overrides_process_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "unrelated-default"))
    model = UserModel(tmp_path)
    service = insight.InsightService(model)

    assert service.sync_proposals() == 0
    assert service.data_dir == tmp_path


def test_cross_session_patterns_rank_auditable_and_hide_private(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    _proposed_node(model)
    model.upsert_node("pattern", "Watched a film once.", session_id="s1")
    private = model.upsert_node(
        "thread", "A private recurring worry.", never_initiate=True, session_id="s1"
    )
    model.upsert_node("thread", "A private recurring worry.", session_id="s2")
    assert private is not None

    statements = [node["statement"] for node in insight.cross_session_patterns(model)]

    assert "Skips lunch when busy." in statements
    assert "Watched a film once." not in statements
    assert "A private recurring worry." not in statements


def test_queue_records_snapshot_delivery_and_exact_confirmation(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    model = UserModel(tmp_path)
    node_id = _proposed_node(model)
    service = insight.InsightService(model)
    metric_calls.clear()

    assert service.sync_proposals() == 1
    queued = service.list(state="queued")
    assert len(queued) == 1
    assert queued[0]["evidence_snapshot"]["auditable_sessions"] == 2
    assert service.resolve_conversational("session", "yes") is None

    delivered = service.next_for_topic("lunch and meals", "session")
    assert delivered is not None
    assert "Skips lunch when busy." in delivered["reflection"]
    assert service.next_for_topic("lunch", "session") is None
    assert service.resolve_conversational("session", "maybe") is None
    # Spoken/typed "yes" never auto-confirms a theme; explicit control resolves it.
    assert service.resolve_conversational("session", "Yes, that fits.") is None
    assert _node(model, node_id)["status"] == "proposed"

    resolved = service.resolve(delivered["insight_id"], "confirmed", session_id="session")
    assert resolved is not None
    assert resolved["state"] == "confirmed"
    assert _node(model, node_id)["status"] == "confirmed"
    assert [event["event_type"] for event in service.history(resolved["id"])] == [
        "delivered",
        "confirmed",
    ]
    transitions = [
        attrs["state"]
        for name, _, attrs in metric_calls
        if name == "therapy_insight_transitions_total"
    ]
    assert transitions == ["proposed", "shown", "confirmed"]
    assert [
        value
        for name, value, attrs in metric_calls
        if name == "therapy_insight_queue_depth" and attrs == {}
    ] == [1, 0, 0]


def test_rejection_updates_only_claim_just_delivered(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    model = UserModel(tmp_path)
    first = _proposed_node(model, "Skips lunch when busy.")
    second = _proposed_node(model, "Skips breaks when busy.")
    service = insight.InsightService(model)
    service.sync_proposals()
    metric_calls.clear()

    delivered = service.next_for_topic("lunch", "session")
    assert delivered is not None
    # Spoken/typed "Não" never auto-rejects; explicit resolution targets only that insight.
    assert service.resolve_conversational("session", "Não") is None
    assert _node(model, first)["status"] == "proposed"
    resolved = service.resolve(delivered["insight_id"], "rejected", session_id="session")

    assert resolved is not None
    assert resolved["claim_id"] == first
    assert _node(model, first)["status"] == "rejected"
    assert _node(model, second)["status"] == "proposed"
    assert (
        "therapy_insight_transitions_total",
        1,
        {"state": "rejected"},
    ) in metric_calls
    assert (
        "therapy_insight_queue_depth",
        1,
        {},
    ) in metric_calls


def test_snooze_and_dismiss_preserve_graph_proposal(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    model = UserModel(tmp_path)
    node_id = _proposed_node(model)
    service = insight.InsightService(model)
    service.sync_proposals()
    queued = service.list(state="queued")[0]

    assert service.snooze(queued["id"], days=2)
    assert service.list(state="snoozed")[0]["snoozed_until"] is not None
    assert _node(model, node_id)["status"] == "proposed"
    assert service.dismiss(queued["id"])
    assert service.list(state="dismissed")[0]["resolved_at"] is not None
    assert _node(model, node_id)["status"] == "proposed"
    states = [
        attrs["state"]
        for name, _, attrs in metric_calls
        if name == "therapy_insight_transitions_total"
    ]
    assert states[-2:] == ["snoozed", "dismissed"]


def test_session_recap_uses_injected_recapper() -> None:
    async def recapper(transcript: str) -> str:
        return f"recap of {len(transcript)} chars"

    turns = [{"role": "user", "text": "hi", "language": "en", "modality": "text"}]
    result = asyncio.run(insight.session_recap(turns, recapper=recapper))
    assert result.startswith("recap of")
    assert asyncio.run(insight.session_recap([], recapper=recapper)) == ""


def test_direct_resolution_and_claim_dismissal_emit_bounded_states(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    model = UserModel(tmp_path)
    confirmed = _proposed_node(model, "Checks a private schedule.")
    dismissed = _proposed_node(model, "Reviews a private checklist.")
    service = insight.InsightService(model)
    metric_calls.clear()

    assert service.resolve_claim("node", confirmed, "confirmed")
    assert service.dismiss_claim("node", dismissed) == 1

    transitions = [
        attrs
        for name, _, attrs in metric_calls
        if name == "therapy_insight_transitions_total"
    ]
    assert {attrs["state"] for attrs in transitions} == {
        "proposed",
        "confirmed",
        "dismissed",
    }
    assert all(set(attrs) == {"state"} for attrs in transitions)
    assert all(
        attrs["state"]
        in {
            "proposed",
            "delivered",
            "snoozed",
            "dismissed",
            "confirmed",
            "rejected",
        }
        for attrs in transitions
    )
    gauges = [
        (value, attrs)
        for name, value, attrs in metric_calls
        if name == "therapy_insight_queue_depth"
    ]
    assert gauges
    assert all(attrs == {} and value >= 0 for value, attrs in gauges)
    encoded = repr(metric_calls).casefold()
    assert "private schedule" not in encoded
    assert "private checklist" not in encoded


def test_insight_expected_failure_emits_no_false_transition(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    service = insight.InsightService(UserModel(tmp_path))
    metric_calls.clear()

    assert service.snooze("missing-insight") is False
    assert service.resolve("missing-insight", "rejected") is None
    assert service.dismiss("missing-insight") is False

    assert not any(
        name in {"therapy_insight_transitions_total", "therapy_insight_queue_depth"}
        for name, _, _ in metric_calls
    )


def test_insight_unexpected_exception_does_not_emit_content_or_false_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
) -> None:
    model = UserModel(tmp_path)
    service = insight.InsightService(model)
    metric_calls.clear()

    def fail(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        raise RuntimeError("private topic, claim 42, insight secret-id")

    monkeypatch.setattr(model, "lifecycle_events", fail)
    with pytest.raises(RuntimeError, match="private topic"):
        service.sync_proposals()

    assert metric_calls == []


def test_spanish_si_confirms_insight_never_initiate_blocks_queue_and_recap_targets_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = UserModel(tmp_path)
    service = insight.InsightService(model)

    # 1. Spanish "¡Sí!" must NOT auto-confirm; explicit Spanish "Ahora no" snoozes hands-free.
    lunch_id: int | None = None
    for sid in ("s1", "s1", "s2"):
        lunch_id = model.upsert_node("pattern", "Skips lunch when busy.", session_id=sid)
    assert lunch_id is not None
    assert model.propose(lunch_id)
    delivered = service.next_for_topic("lunch busy", "es-session")
    assert delivered is not None
    assert service.resolve_conversational("es-session", "¡Sí!") is None
    snoozed = service.resolve_conversational("es-session", "¡Ahora no!")
    assert snoozed is not None
    assert snoozed["state"] == "snoozed"
    node = model.get_node(lunch_id)
    assert node is not None
    assert node["status"] == "proposed"

    # 2. Queued insight matching an unraised never_initiate boundary (or node flag)
    # must NOT be delivered via lexical overlap.
    model.add_boundary("never_initiate", "salary")
    priv_id: int | None = None
    for sid in ("s3", "s3", "s4"):
        priv_id = model.upsert_node(
            "pattern", "Worries about salary negotiations at work.", session_id=sid
        )
    assert priv_id is not None
    assert model.propose(priv_id)
    blocked = service.next_for_topic("work negotiations stress", "priv-session")
    assert blocked is None, "never_initiate topic leaked through queued insight lexical overlap"

    # 3. session_recap targets the dominant user language (Spanish / Portuguese).
    prompts: list[str] = []

    async def fake_complete(system: str, _user: str, **_kwargs: object) -> str:
        prompts.append(system)
        return "Hablamos sobre el trabajo."

    monkeypatch.setattr(insight, "complete", fake_complete)
    recap = asyncio.run(
        insight.session_recap(
            [
                {"role": "user", "language": "es", "text": "Hoy tuve mucho trabajo."},
                {"role": "assistant", "language": "es", "text": "Te escucho."},
            ]
        )
    )
    assert recap == "Hablamos sobre el trabajo."
    assert "Spanish" in prompts[0]


def test_edge_insight_typed_identity_privacy_status_and_node_only_explicit_raise(
    tmp_path: Path,
) -> None:
    """Finding #11: typed claim IDs, edge endpoint/status guards, and node-only explicit raise."""
    from tests.suites.integration.test_context import SemanticTestEmbedder
    from therapy.knowledge.context import ContextAssembler
    from therapy.knowledge.insight import InsightService
    from therapy.memory import MemoryStore

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    service = InsightService(model)

    # Node 1 is confirmed and walked on "garden"; edge 1 is proposed between nodes 2 & 3 on unrelated "violin".
    n1 = model.add_user_statement("pattern", "Enjoys tending the garden.")
    n2 = model.add_user_statement("pattern", "Practices violin scales.")
    n3 = model.add_user_statement("pattern", "Feels calm after recitals.")
    assert n1 == 1
    assert n2 is not None
    assert n3 is not None
    e1: int | None = None
    for sid in ("s1", "s1", "s2"):
        e1 = model.upsert_edge(
            n2, n3, "supports", statement="Violin practice builds recital calm.", session_id=sid
        )
    assert e1 == 1
    assert model.propose_edge(e1)
    service.sync_proposals()

    assembler = ContextAssembler(
        model, store, embedder=SemanticTestEmbedder(), insight_service=service
    )
    walk = assembler.assemble("tending the garden", "garden-session")
    assert any(n["id"] == 1 for n in walk["graph"]["walk_nodes"])
    assert walk["insight"] is None, "node 1 in walk collided with unrelated edge 1"

    # Edge with a private endpoint must not be delivered unless raised.
    model.edit_node(n2, never_initiate=True)
    assert service.next_for_topic("recital calm", "priv-edge-session") is None

    # Degrade edge to needs_revalidation -> must not be delivered.
    model.edit_node(n2, never_initiate=False)
    model.delete_session_evidence("s2")
    assert model.get_edge(e1)["status"] == "needs_revalidation"  # type: ignore[index]
    assert service.next_for_topic("violin recital calm", "stale-edge-session") is None

    # Node-only never_initiate (no global topic rule): ineligible on unrelated topic,
    # eligible when user explicitly raises its words.
    pnode: int | None = None
    for sid in ("s3", "s3", "s4"):
        pnode = model.upsert_node(
            "pattern", "Gets anxious before dentist appointments.", session_id=sid
        )
    assert pnode is not None
    assert model.propose(pnode)
    model.edit_node(pnode, never_initiate=True)
    service.sync_proposals()
    assert service.next_for_topic("weekend plans", "node-only-1") is None
    raised = service.next_for_topic("dentist appointments", "node-only-2")
    assert raised is not None
    assert raised["claim_id"] == pnode
