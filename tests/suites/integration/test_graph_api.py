"""Owner sovereignty API: graph lifecycle, corpus, proactivity, and crisis."""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.utils.broad_log import capture_broad_log
from tests.utils.type_contracts import HttpTestClient
from therapy.knowledge.embeddings import EmbeddingMetadata
from therapy.knowledge.research import IngestResult, ResearchKB
from therapy.knowledge.research_ingest import OCRBackend, OCRBlock
from therapy.knowledge.user_model import UserModel

if TYPE_CHECKING:
    from PIL.Image import Image


class APIEmbedder:
    @property
    def metadata(self) -> EmbeddingMetadata:
        return EmbeddingMetadata("api-test", "v1", 2)

    @staticmethod
    def _vector(text: str) -> np.ndarray:
        folded = text.casefold()
        vector = np.asarray(
            [
                float(any(word in folded for word in ("task", "start", "initiation"))),
                0.1,
            ],
            dtype=np.float32,
        )
        return vector / np.linalg.norm(vector)

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


class APIOCR:
    @property
    def metadata(self) -> dict[str, object]:
        return {"engine": "api-local", "version": "1", "languages": ["eng"]}

    def recognize(self, image: Image) -> list[OCRBlock]:
        del image
        return [
            OCRBlock("A visible first step supports task initiation.", 0.96),
            OCRBlock("uncertain wrd", 0.42),
        ]


class APIResearchKB(ResearchKB):
    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        declared_type: str | None,
        *,
        source_title: str | None = None,
        source_ref: str | None = None,
        force: bool = False,
        ocr_backend: OCRBackend | None = None,
    ) -> IngestResult:
        return super().ingest_bytes(
            data,
            filename,
            declared_type,
            source_title=source_title,
            source_ref=source_ref,
            force=force,
            ocr_backend=ocr_backend or APIOCR(),
        )


def _proposed_node(model: UserModel, statement: str = "Runs after lunch.") -> int:
    node_id: int | None = None
    for index in range(3):
        node_id = model.upsert_node(
            "pattern",
            statement,
            session_id=f"node-session-{index}",
            evidence_key=f"node-evidence-{index}",
        )
    assert node_id is not None
    assert model.propose(node_id)
    return node_id


def _proposed_edge(model: UserModel) -> int:
    source = model.add_user_statement("pattern", "Late meetings happen.")
    target = model.add_user_statement("pattern", "Energy drops afterward.")
    assert source is not None
    assert target is not None
    edge_id: int | None = None
    for index in range(3):
        edge_id = model.upsert_edge(
            source,
            target,
            "triggers",
            statement="Late meetings trigger an energy drop.",
            session_id=f"edge-session-{index}",
            evidence_key=f"edge-evidence-{index}",
        )
    assert edge_id is not None
    assert model.propose_edge(edge_id)
    return edge_id


def test_graph_endpoint_filters_and_returns_exact_registries(
    data_dir: Path, client: HttpTestClient
) -> None:
    model = UserModel(data_dir)
    model.add_user_statement("identity_fact", "Is a teacher.")
    model.add_user_statement("goal", "Finish the portfolio.")
    model.add_boundary("never_initiate", "my ex")

    payload = client.get(
        "/api/graph", params={"node_type": "identity_fact", "source": "user-stated"}
    ).json()

    assert [node["statement"] for node in payload["nodes"]] == ["Is a teacher."]
    assert payload["boundaries"][0]["value"] == "my ex"
    assert client.get("/api/graph", params={"status": "invented"}).status_code == 422


def test_graph_endpoint_accepts_ser_source_filter_and_returns_only_ser_claims(
    data_dir: Path, client: HttpTestClient
) -> None:
    model = UserModel(data_dir)
    model.add_user_statement("identity_fact", "Is a teacher.")
    model.upsert_node("pattern", "Voice sounded tense during morning check-ins.", source="ser")
    model.upsert_node("pattern", "Mentions afternoon slump.", source="conversation")

    ser_response = client.get("/api/graph", params={"source": "ser"})
    assert ser_response.status_code == 200
    ser_nodes = ser_response.json()["nodes"]
    assert [node["statement"] for node in ser_nodes] == [
        "Voice sounded tense during morning check-ins."
    ]
    assert [node["source"] for node in ser_nodes] == ["ser"]
    assert client.get("/api/graph", params={"source": "bogus"}).status_code == 422


def test_observation_confirmation_conflicts_but_proposal_can_confirm_edit_and_delete(
    data_dir: Path, client: HttpTestClient
) -> None:
    model = UserModel(data_dir)
    observation = model.upsert_node("pattern", "Runs on Tuesdays.")
    assert client.post(f"/api/graph/nodes/{observation}/confirm").status_code == 409
    node_id = _proposed_node(model)

    confirmed = client.post(f"/api/graph/nodes/{node_id}/confirm")
    assert confirmed.status_code == 200
    assert confirmed.json()["node"]["status"] == "confirmed"
    queue = client.get("/api/graph/pending").json()["pending_insights"]
    assert (
        next(item for item in queue if item["claim_id"] == node_id)["state"]
        == "confirmed"
    )
    edited = client.patch(
        f"/api/graph/nodes/{node_id}", json={"statement": "Runs on Wednesdays."}
    ).json()
    assert edited["node"]["statement"] == "Runs on Wednesdays."
    assert edited["node"]["user_edited"] is True
    assert (
        client.patch(f"/api/graph/nodes/{node_id}", json={"extra": 1}).status_code
        == 422
    )

    detail = client.get(f"/api/graph/nodes/{node_id}").json()
    assert len(detail["evidence"]) == 5
    assert any(event["event_type"] == "owner_edit" for event in detail["lifecycle"])
    assert client.delete(f"/api/graph/nodes/{node_id}").json() == {"deleted": node_id}


def test_edge_has_equal_edit_confirm_reject_delete_and_audit_api(
    data_dir: Path, client: HttpTestClient
) -> None:
    model = UserModel(data_dir)
    edge_id = _proposed_edge(model)

    confirmed = client.post(f"/api/graph/edges/{edge_id}/confirm").json()
    assert confirmed["edge"]["status"] == "confirmed"
    queue = client.get("/api/graph/pending").json()["pending_insights"]
    assert (
        next(item for item in queue if item["claim_id"] == edge_id)["state"]
        == "confirmed"
    )
    edited = client.patch(
        f"/api/graph/edges/{edge_id}",
        json={"statement": "Long late meetings reliably drain energy."},
    ).json()
    assert edited["edge"]["user_edited"] is True
    detail = client.get(f"/api/graph/edges/{edge_id}").json()
    assert detail["evidence"]
    assert detail["lifecycle"]
    assert client.delete(f"/api/graph/edges/{edge_id}").status_code == 200


def test_pending_insight_queue_resolves_exact_selected_claim(
    data_dir: Path, client: HttpTestClient
) -> None:
    model = UserModel(data_dir)
    first = _proposed_node(model, "Skips lunch under deadline pressure.")
    second = _proposed_node(model, "Planning aloud reduces friction.")
    queued = client.get("/api/graph/pending").json()["pending_insights"]
    selected = next(item for item in queued if item["claim_id"] == second)

    response = client.post(f"/api/insights/{selected['id']}/confirm")

    assert response.status_code == 200
    second_node = model.get_node(second)
    first_node = model.get_node(first)
    assert second_node is not None
    assert first_node is not None
    assert second_node["status"] == "confirmed"
    assert first_node["status"] == "proposed"
    history = client.get(f"/api/insights/{selected['id']}/history").json()["history"]
    assert history[-1]["event_type"] == "confirmed"

    edited_id = _proposed_node(model, "Starts planning with a visible first step.")
    assert (
        client.patch(
            f"/api/graph/nodes/{edited_id}",
            json={"statement": "Starts planning from one visible step."},
        ).status_code
        == 200
    )
    edited_queue = client.get("/api/graph/pending").json()["pending_insights"]
    assert (
        next(item for item in edited_queue if item["claim_id"] == edited_id)["state"]
        == "dismissed"
    )


def test_boundaries_are_strictly_validated_and_removable(
    client: HttpTestClient,
) -> None:
    added = client.post(
        "/api/graph/boundaries", json={"kind": "never_store", "value": "salary"}
    )
    assert added.status_code == 200
    assert (
        client.post(
            "/api/graph/boundaries", json={"kind": "made_up", "value": "x"}
        ).status_code
        == 422
    )
    removed = client.request(
        "DELETE",
        "/api/graph/boundaries",
        json={"kind": "never_store", "value": "salary"},
    )
    assert removed.status_code == 200
    assert removed.json()["boundaries"] == []


def test_research_upload_query_preview_reindex_and_delete(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.server import app as app_module

    kb = ResearchKB(data_dir, embedder=APIEmbedder())
    monkeypatch.setattr(app_module, "_research", lambda: kb)
    uploaded = client.post(
        "/api/research/ingest",
        files={
            "file": (
                "guide.md",
                b"# Starting\n\nA visible step supports task initiation.",
                "text/markdown",
            )
        },
        data={"source_title": "Starting guide", "source_ref": "Brown 2026"},
    )
    assert uploaded.status_code == 200
    document_id = uploaded.json()["ingest"]["document_id"]

    query = client.get("/api/research/query", params={"q": "start task"}).json()
    assert query["sources"][0]["anchor"] == "section-starting-block-1"
    assert "Brown 2026" == query["sources"][0]["ref"]
    detail = client.get(f"/api/research/{document_id}").json()["document"]
    assert detail["blocks"][0]["heading"] == "Starting"
    assert client.post(f"/api/research/{document_id}/reindex").status_code == 200
    token = client.get(f"/api/research/{document_id}").json()["document"]["edit_token"]
    assert client.delete(
        f"/api/research/{document_id}", params={"expected_document_token": token}
    ).json() == {"deleted": document_id}


def test_research_api_accepts_full_source_matrix_with_ocr_review_and_citations(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.server import app as app_module

    image_module = pytest.importorskip("PIL.Image")
    pymupdf = pytest.importorskip("pymupdf")
    image = image_module.new("RGB", (160, 80), "white")
    image_buffer = io.BytesIO()
    image.save(image_buffer, format="PNG")
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "A visible first step supports task initiation.")
    pdf_payload = pdf.tobytes()
    pdf.close()
    sources = (
        (
            "notes.txt",
            b"A visible first step supports task initiation.",
            "text/plain",
            "text",
        ),
        (
            "guide.md",
            b"# Starting tasks\n\nA visible first step supports task initiation.",
            "text/markdown",
            "markdown",
        ),
        (
            "guide.html",
            b"<h2>Starting tasks</h2><p>A visible first step supports task initiation.</p>",
            "text/html",
            "html",
        ),
        ("paper.pdf", pdf_payload, "application/pdf", "pdf"),
        ("scan.png", image_buffer.getvalue(), "image/png", "image"),
    )
    kb = APIResearchKB(data_dir, embedder=APIEmbedder())
    monkeypatch.setattr(app_module, "_research", lambda: kb)
    document_ids: list[int] = []

    for filename, payload, media_type, expected_format in sources:
        uploaded = client.post(
            "/api/research/ingest",
            files={"file": (filename, payload, media_type)},
            data={"source_title": filename, "source_ref": f"Owner {filename}"},
        )
        assert uploaded.status_code == 200, uploaded.text
        document = uploaded.json()["document"]
        document_id = int(document["id"])
        document_ids.append(document_id)
        assert document["format"] == expected_format
        sources_payload = client.get(
            "/api/research/query",
            params={"q": "start task", "k": 20, "threshold": 0},
        ).json()["sources"]
        citation = next(
            item for item in sources_payload if item["document_id"] == document_id
        )
        assert citation["anchor"]
        assert f"#{citation['anchor']}" in citation["citation"]

    image_document = client.get(f"/api/research/{document_ids[-1]}").json()["document"]
    assert image_document["status"] == "review_required"
    assert image_document["ocr_metadata"]["engine"] == "api-local"
    review_block = next(
        block for block in image_document["blocks"] if block["needs_review"]
    )
    corrected = client.patch(
        f"/api/research/{document_ids[-1]}/blocks/{review_block['anchor']}",
        json={"text": "A planning checklist supports task initiation."},
    )
    assert corrected.status_code == 200
    assert corrected.json()["document"]["status"] == "indexed"


def test_proactivity_api_defaults_off_and_validates_timezone(
    client: HttpTestClient,
) -> None:
    channels = client.get("/api/proactivity").json()["channels"]
    assert [channel["enabled"] for channel in channels] == [False] * 4
    body = {
        "enabled": True,
        "timezone": "America/Sao_Paulo",
        "quiet_start": "22:00",
        "quiet_end": "08:00",
        "schedule_time": "18:30",
        "schedule_day": 6,
        "frequency": "weekly",
        "topic": "weekly planning",
    }
    assert client.put("/api/proactivity/check_in", json=body).status_code == 200
    body["timezone"] = "No/Such_Zone"
    assert client.put("/api/proactivity/check_in", json=body).status_code == 422


def test_crisis_resources_config_endpoint(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "THERAPY_CRISIS_CONTACTS", '[{"label": "Línea 135", "value": "135"}]'
    )
    payload = client.get("/api/crisis-resources").json()
    assert payload["contacts"][0]["value"] == "135"
    assert "135" in payload["resources"]

    monkeypatch.setenv("THERAPY_CRISIS_CONTACTS", "not-json")
    malformed = client.get("/api/crisis-resources")
    assert malformed.status_code == 503
    assert "invalid JSON" in malformed.json()["detail"]


def test_owner_audit_emits_terminal_bounded_outcomes(
    client: HttpTestClient,
) -> None:
    """Rejected destructive calls must never be audited as success."""
    import json

    with capture_broad_log() as stream:
        assert client.delete("/api/graph/nodes/999999").status_code == 404
        assert (
            client.post(
                "/api/graph/boundaries", json={"kind": "never_store", "value": "probe"}
            ).status_code
            == 200
        )
        assert (
            client.request(
                "DELETE",
                "/api/graph/boundaries",
                json={"kind": "never_store", "value": "probe"},
            ).status_code
            == 200
        )

    audits = [
        event
        for event in map(json.loads, stream.getvalue().splitlines())
        if event.get("event.name") == "owner.audit"
    ]
    by_operation = {event["operation"]: event["outcome"] for event in audits}
    assert by_operation["delete_node"] == "rejected"
    assert by_operation["remove_boundary"] == "success"


def test_boundary_preview_api_stale_count_409_and_needs_revalidation_confirm_api(
    client: HttpTestClient, data_dir: Path
) -> None:
    from datetime import UTC, datetime, timedelta

    model = UserModel(data_dir)
    node_id = model.add_user_statement("person", "My ex lives nearby.")
    safe_id = model.add_user_statement("person", "Alex lives nearby.")
    thread_id = model.add_user_statement("thread", "Moving apartments soon.")
    assert node_id is not None
    assert safe_id is not None
    assert thread_id is not None

    preview = client.post(
        "/api/graph/boundaries/preview",
        json={"kind": "never_store", "value": "ex"},
    )
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["preview"]["graph_claims"] == 1
    assert body["preview"]["total"] == 1
    assert "My ex lives nearby." in body["preview"]["sample_statements"]

    # Stale expected_total must fail 409 with a fresh preview without deleting anything.
    stale = client.post(
        "/api/graph/boundaries",
        json={"kind": "never_store", "value": "ex", "expected_total": 0},
    )
    assert stale.status_code == 409, stale.text
    assert stale.json()["detail"]["preview"]["total"] == 1
    assert model.get_node(node_id) is not None

    # Missing approval_token on a destructive match must also fail 409 without deleting.
    missing_token = client.post(
        "/api/graph/boundaries",
        json={"kind": "never_store", "value": "ex", "expected_total": 1},
    )
    assert missing_token.status_code == 409, missing_token.text
    assert model.get_node(node_id) is not None

    # Exact approval_token succeeds and spares "Alex"; first add sets created=True.
    ok = client.post(
        "/api/graph/boundaries",
        json={
            "kind": "never_store",
            "value": "ex",
            "expected_total": 1,
            "expected_research_documents": 0,
            "expected_approval_token": body["preview"]["approval_token"],
        },
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["created"] is True
    assert model.get_node(node_id) is None
    assert model.get_node(safe_id) is not None

    # Duplicate add reports created=False so the UI never offers Undo to delete an existing rule.
    dup = client.post(
        "/api/graph/boundaries",
        json={"kind": "never_store", "value": "ex", "expected_total": 0},
    )
    assert dup.status_code == 200, dup.text
    assert dup.json()["created"] is False

    # Expire thread_id -> needs_revalidation -> confirm via API restores confirmed,
    # and rejecting a second expired thread transitions it cleanly to rejected.
    discard_thread_id = model.add_user_statement("thread", "Old temporary sprint.")
    assert discard_thread_id is not None
    assert model.revalidate_stale(datetime.now(UTC) + timedelta(days=30)) >= 2
    reconfirmed = client.post(f"/api/graph/nodes/{thread_id}/confirm")
    assert reconfirmed.status_code == 200, reconfirmed.text
    assert reconfirmed.json()["node"]["status"] == "confirmed"
    rejected_due = client.post(f"/api/graph/nodes/{discard_thread_id}/reject")
    assert rejected_due.status_code == 200, rejected_due.text
    assert rejected_due.json()["node"]["status"] == "rejected"


@pytest.mark.parametrize(
    ("decision", "status"), [("save", "confirmed"), ("decline", "rejected")]
)
def test_review_only_the_observation_shown(
    data_dir: Path, client: HttpTestClient, decision: str, status: str
) -> None:
    model = UserModel(data_dir)
    statement = "Runs on Tuesdays."
    node = model.upsert_node("pattern", statement)
    path = f"/api/graph/nodes/{node}/review"
    body = {"decision": decision, "statement": statement}
    assert client.post(path, json={**body, "statement": "Old"}).status_code == 409
    assert client.post(path, json=body).status_code == 200
    assert client.get(f"/api/graph/nodes/{node}").json()["node"]["status"] == status
    assert client.post(path, json=body).status_code == 409


@pytest.mark.parametrize("collection", ["nodes", "edges"])
def test_deferred_edit_cannot_replace_a_newer_decision(
    data_dir: Path, client: HttpTestClient, collection: str
) -> None:
    model = UserModel(data_dir)
    statement = "My morning routine."
    if collection == "nodes":
        claim = model.upsert_node("pattern", statement)
    else:
        src = model.add_user_statement("pattern", "Wake early.")
        dst = model.add_user_statement("pattern", "Take a walk.")
        assert src is not None
        assert dst is not None
        claim = model.upsert_edge(src, dst, "triggers", statement=statement)
    path = f"/api/graph/{collection}/{claim}"
    key = collection[:-1]
    version = client.get(path).json()[key]["last_seen"]
    decision = {"statement": statement, "decision": "decline"}
    assert client.post(f"{path}/review", json=decision).status_code == 200
    edit = {"statement": "Edited earlier.", "expected_last_seen": version}
    assert client.patch(path, json=edit).status_code == 409
    current = client.get(path).json()[key]
    assert current["statement"] == statement
    assert current["status"] == "rejected"


@pytest.mark.parametrize("collection", ["nodes", "edges"])
@pytest.mark.parametrize("action", ["confirm", "reject", "edit", "delete"])
@pytest.mark.parametrize("changed", ["statement", "last_seen"])
def test_old_card_cannot_change_new_claim(
    data_dir: Path, client: HttpTestClient, collection: str, action: str, changed: str,
) -> None:
    model = UserModel(data_dir)
    claim_id = _proposed_node(model) if collection == "nodes" else _proposed_edge(model)
    url = f"/api/graph/{collection}/{claim_id}"
    key = collection[:-1]
    original = client.get(url).json()[key]
    body = {"expected_statement": original["statement"], "expected_last_seen": original["last_seen"]}
    method = {"edit": "PATCH", "delete": "DELETE"}.get(action, "POST")
    route = f"{url}/{action}" if method == "POST" else url
    if action == "edit":
        body["statement"] = "Toco violino aos domingos."
    stale = {**body, f"expected_{changed}": "older"}
    assert client.request(method, route, json=stale).status_code == 409
    assert client.get(url).json()[key] == original
    assert client.request(method, route, json=body).status_code == 200
    result = client.get(url)
    if action == "delete":
        assert result.status_code == 404
    elif action == "edit":
        assert result.json()[key]["statement"] == body["statement"]
    else:
        assert result.json()[key]["status"] == action + "ed"


def test_review_rejects_reused_text_after_new_evidence(
    data_dir: Path, client: HttpTestClient,
) -> None:
    model = UserModel(data_dir)
    statement = "I study violin."
    node = model.upsert_node("pattern", statement, session_id="s1")
    url = f"/api/graph/nodes/{node}"
    seen = client.get(url).json()["node"]["last_seen"]
    body = {"decision": "save", "statement": statement, "expected_last_seen": seen}
    assert model.upsert_node("pattern", statement, session_id="s2") == node
    assert client.post(url + "/review", json=body).status_code == 409
    current = client.get(url).json()["node"]
    assert current["status"] == "observation"
    body["expected_last_seen"] = current["last_seen"]
    assert client.post(url + "/review", json=body).status_code == 200


def test_switched_account_cannot_read_translate_or_review(
    data_dir: Path, client: HttpTestClient,
) -> None:
    model = UserModel(data_dir)
    node = _proposed_node(model)
    headers = {"X-Therapy-Account": "other"}
    assert client.get("/api/graph", headers=headers).status_code == 403
    body = {"language": "pt", "items": [{"kind": "node", "id": node, "statement": "stale"}]}
    assert client.post("/api/graph/translations", json=body, headers=headers).status_code == 403
    assert client.post(f"/api/graph/nodes/{node}/confirm", headers=headers).status_code == 403
    pending = client.get("/api/graph").json()["pending_insights"][0]
    assert client.post(f"/api/insights/{pending['id']}/reject", headers=headers).status_code == 403
    assert client.get(f"/api/graph/nodes/{node}").json()["node"]["status"] == "proposed"


def test_pending_review_uses_the_displayed_snapshot(data_dir: Path, client: HttpTestClient) -> None:
    model = UserModel(data_dir)
    node = _proposed_node(model)
    item = client.get("/api/graph").json()["pending_insights"][0]
    url = f"/api/insights/{item['id']}/confirm"
    assert client.post(url, json={"expected_statement": "Different."}).status_code == 409
    assert client.get(f"/api/graph/nodes/{node}").json()["node"]["status"] == "proposed"
    assert client.post(url, json={"expected_statement": item["statement_snapshot"]}).status_code == 200


@pytest.mark.parametrize("edge", [False, True])
def test_duplicate_edit_leaves_no_queue_changes(data_dir: Path, client: HttpTestClient, edge: bool) -> None:
    from therapy.knowledge.insight import InsightService

    model = UserModel(data_dir)
    if edge:
        claim = _proposed_edge(model)
        row = model.get_edge(claim)
        assert row
        model.upsert_edge(row["src"], row["dst"], "triggers", statement="Other wording", session_id="d")
    else:
        claim = _proposed_node(model)
        model.upsert_node("pattern", "Other wording", session_id="d")
    collection = "edges" if edge else "nodes"
    url = f"/api/graph/{collection}/{claim}"
    before = model.export_all()
    stale = client.patch(url, json={"statement": "OTHER   wording", "expected_statement": "Old wording"})
    assert stale.status_code == 409
    assert stale.json().get("code") != "duplicate_claim"
    result = client.patch(url, json={"statement": "OTHER   wording"})
    assert result.status_code == 409
    assert result.json()["code"] == "duplicate_claim"
    assert not InsightService(model).list()
    assert model.export_all() == before


@pytest.mark.parametrize("edge", [False, True])
@pytest.mark.parametrize("remove", [False, True])
def test_decline_survives_source_loss(tmp_path: Path, edge: bool, remove: bool) -> None:
    model = UserModel(tmp_path)
    if edge:
        claim = _proposed_edge(model)
        assert model.reject_edge(claim)
    else:
        claim = _proposed_node(model)
        assert model.reject_node(claim)
    model.delete_session_evidence(("edge" if edge else "node") + "-session-0", remove_derived=remove)
    result = model.get_edge(claim) if edge else model.get_node(claim)
    assert result
    assert result["status"] == "rejected"


def test_explanation_requires_explicit_acknowledgement(data_dir: Path, client: HttpTestClient) -> None:
    from therapy.knowledge.insight import InsightService

    model = UserModel(data_dir)
    claim = None
    for i in range(3):
        claim = model.upsert_node("pattern", "Running helps", session_id=f"s{i}",
                                  quotes=[{"language": "en", "text": "I like running", "rationale": "My manager"}])
    assert claim
    assert model.propose(claim)
    service = InsightService(model)
    service.sync_proposals()
    service.ensure_reflection_payloads()
    [item] = service.list()
    assert service.dismiss(item["id"])
    boundary = {"kind": "never_store", "value": "manager"}
    url = "/api/graph/boundaries"
    preview = client.post(url + "/preview", json=boundary).json()["preview"]
    assert preview["total"] == 0
    body = {**boundary, "expected_total": 0, "expected_approval_token": preview["approval_token"]}
    old = client.post(url, json=body)
    assert old.status_code == 409
    assert isinstance(old.json()["detail"], str)
    assert model.never_store_topics() == []
    assert preview["cleanup"]["explanations"] == 3
    assert client.post(url, json={**body, "expected_cleanup": preview["cleanup"]}).status_code == 200
    service.sync_proposals()
    [remaining] = service.list()
    assert remaining["state"] == "dismissed"
    assert remaining["id"] == item["id"]
    assert "manager" not in str(remaining).lower()
    assert all(not row.get("rationale") and row["quote_text"] for row in model.evidence("node", claim))


@pytest.mark.parametrize("before", [False, True])
def test_explanation_cleared_without_losing_quote_or_memory(tmp_path: Path, before: bool) -> None:
    model = UserModel(tmp_path)
    if before:
        model.add_boundary("never_store", "manager")
    claim = model.upsert_node("goal", "Run more", session_id="s",
                              quotes=[{"text": "Go running", "language": "en", "rationale": "My manager"}])
    assert claim
    if not before:
        model.delete_session_evidence("s")
    [row] = model.evidence("node", claim)
    assert row.get("rationale") is None
    assert row["quote_text"] == ("Go running" if before else None)


def test_recovery_inventory_read_only(tmp_path: Path) -> None:
    from therapy.knowledge import recovery

    model = UserModel(tmp_path)
    with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
        before = list(db.iterdump())
        assert recovery.inventory(tmp_path)["unlinked"] == 0
        assert list(db.iterdump()) == before


def test_async_payload_cannot_publish_after_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from therapy.knowledge import insight

    model = UserModel(tmp_path)
    node = None
    for i in range(3):
        node = model.upsert_node("pattern", "I like exercise", session_id=f"s{i}",
                                 quotes=[{"text": f"Run {i}", "language": "en", "rationale": "manager"}])
    assert node
    assert model.propose(node)
    service = insight.InsightService(model)
    service.sync_proposals()

    async def interrupt(**kwargs: object) -> None:
        model.add_boundary("never_store", "manager")

    monkeypatch.setattr(insight, "write_reflection_with_llm", interrupt)
    assert asyncio.run(service.ensure_reflection_payloads_async(use_llm=True)) == 0
    assert "manager" not in str(service.list())


def test_judgment_cannot_cross_a_rationale_purge(tmp_path: Path) -> None:
    import asyncio
    from collections.abc import Mapping

    from therapy.knowledge.distill import graduate

    model = UserModel(tmp_path)
    for i in range(3):
        model.upsert_node("pattern", "I like exercise", session_id=f"s{i}",
                          quotes=[{"text": f"Run {i}", "language": "en", "rationale": "manager"}])

    async def withdraw(kind: str, claim: Mapping[str, object]) -> bool:
        model.add_boundary("never_store", "manager")
        return True

    assert asyncio.run(graduate(model, judger=withdraw)) == ([], [])


@pytest.mark.parametrize("later", [False, True])
def test_legacy_decisions_repaired_once_on_restore(tmp_path: Path, later: bool) -> None:
    import sqlite3

    from therapy.data import DataSovereignty

    data = DataSovereignty(tmp_path)
    node = _proposed_node(data.model)
    assert data.model.reject_node(node)
    with sqlite3.connect(data.db_path) as db:
        db.execute("UPDATE nodes SET status='needs_revalidation' WHERE id=?", (node,))
        db.execute("""INSERT INTO lifecycle_events(claim_kind,claim_id,from_status,to_status,event_type,created_at)
                     VALUES('node',?,'rejected','needs_revalidation','source_deleted','2026-05-01')""", (node,))
        if later:
            db.execute("""INSERT INTO lifecycle_events(claim_kind,claim_id,from_status,to_status,event_type,created_at)
                         VALUES('node',?,'confirmed','needs_revalidation','decay','2026-05-01')""", (node,))
    archive = data.export_snapshot()
    data.restore_snapshot(archive)
    for model in (data.model, UserModel(tmp_path)):
        record = model.get_node(node)
        assert record
        assert record["status"] == ("needs_revalidation" if later else "rejected")
        with sqlite3.connect(data.db_path) as db:
            assert db.execute("SELECT count(*) FROM lifecycle_events WHERE event_type='source_deletion_repaired'").fetchone() == (int(not later),)


def test_payload_metadata_is_not_a_memory_match(tmp_path: Path) -> None:
    from therapy.knowledge.insight import InsightService

    model = UserModel(tmp_path)
    claim = None
    for i in range(3):
        claim = model.upsert_node("pattern", "Walking helps", session_id=f"s{i}",
                                  quotes=[{"text": f"Walking near park {i}", "language": "en"}])
    assert claim
    assert model.propose(claim)
    service = InsightService(model)
    service.sync_proposals()
    assert service.ensure_reflection_payloads() == 1
    assert model.preview_boundary("never_store", "node")["cleanup"]["copies"] == 0


@pytest.mark.parametrize("action", ["delete", "restore", "upgrade"])
def test_uncited_rationale_cannot_survive_in_a_saved_opening(tmp_path: Path, action: str) -> None:
    import json
    import sqlite3

    from therapy.data import DataSovereignty
    from therapy.knowledge.insight import InsightService

    data = DataSovereignty(tmp_path)
    model = data.model
    node = None
    for index in range(4):
        node = model.upsert_node("pattern", "Running helps", session_id=f"s{index}", quotes=[{
            "text": f"Morning run {index}", "language": "en",
            "rationale": None if index else "Reunião secreta",
        }])
    assert node
    assert model.propose(node)
    service = InsightService(model)
    service.sync_proposals()
    assert service.ensure_reflection_payloads() == 1
    [item] = service.list()
    note = item.get("note_payload")
    assert note
    assert "Reunião" in note["opening_question"]
    assert "Morning run 0" not in str(note["quotes"])
    assert service.snooze(item["id"])
    with sqlite3.connect(data.db_path) as db:
        db.execute("UPDATE pending_insights SET note_payload_json=?", (json.dumps(note, ensure_ascii=True),))
    if action == "delete":
        model.delete_session_evidence("s0")
    elif action == "restore":
        archive = data.export_snapshot()
        model.add_boundary("never_store", "reunião")
        data.restore_snapshot(archive)
    else:
        with sqlite3.connect(data.db_path) as db:
            db.execute("INSERT INTO boundaries(kind,value,created_at) VALUES ('never_store','reunião','now')")
        UserModel(tmp_path)
    service.sync_proposals()
    [retained] = service.list()
    assert retained["id"] == item["id"]
    assert retained["state"] == "snoozed"
    assert retained.get("note_payload") is None
    assert service.ensure_reflection_payloads() == 1
    assert "reunião" not in str(service.list()).casefold()
    assert not any(row.get("rationale") for row in model.evidence("node", node))
    assert len(model.evidence("node", node)) == 4


@pytest.mark.parametrize("action", ["review", "confirm"])
@pytest.mark.parametrize("rejected", [False, True])
def test_owner_edge_decision_after_thread_decay(
    client: HttpTestClient, data_dir: Path, action: str, rejected: bool,
) -> None:
    from datetime import UTC, datetime, timedelta

    model = UserModel(data_dir)
    thread = model.add_user_statement("thread", "Moving apartments soon.")
    pattern = model.add_user_statement("pattern", "I plan ahead.")
    assert thread is not None
    assert pattern is not None
    statement = "Moving prompts planning."
    edge_id = None
    for i in range(3 if action == "confirm" else 1):
        edge_id = model.upsert_edge(
            thread, pattern, "triggers", statement=statement,
            session_id=f"move-{i}", evidence_key=f"planning-{i}",
        )
    assert edge_id is not None
    if action == "confirm":
        assert model.propose_edge(edge_id)
    assert model.revalidate_stale(datetime.now(UTC) + timedelta(days=15)) == 1
    if rejected:
        assert model.reject_node(thread)
    edge = model.get_edge(edge_id)
    assert edge is not None
    assert edge["status"] == ("proposed" if action == "confirm" else "observation")
    if action == "confirm":
        pending = client.get("/api/graph/pending").json()["pending_insights"]
        assert len(pending) == 1
        assert pending[0]["state"] == "queued"
        assert client.post(f"/api/insights/{pending[0]['id']}/confirm").status_code == 409
        body = {"expected_statement": statement, "expected_last_seen": edge["last_seen"]}
    else:
        body = {"statement": statement, "decision": "save", "expected_last_seen": edge["last_seen"]}
    path = f"/api/graph/edges/{edge_id}/{action}"
    response = client.post(path, json=body)
    current = model.get_edge(edge_id)
    assert current is not None
    if rejected:
        assert response.status_code == 409
        assert response.json() == {
            "code": "endpoint_unavailable", "detail": "Connected memory is no longer active",
        }
        assert current["status"] == edge["status"]
    else:
        assert response.status_code == 200, response.text
        assert current["status"] == "confirmed"
    node = model.get_node(thread)
    assert node is not None
    assert node["status"] == ("rejected" if rejected else "needs_revalidation")
    if action == "confirm":
        queue = client.get("/api/graph/pending").json()["pending_insights"]
        assert queue[0]["state"] == ("queued" if rejected else "confirmed")
