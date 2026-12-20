"""Transactional, auditable distillation integration tests (Phase 4 B)."""

from __future__ import annotations

import asyncio
import json
import random
import string
from collections import Counter
from collections.abc import Coroutine, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Literal, cast

import pytest

from tests.utils.type_contracts import MetricCall
from therapy.knowledge import distill
from therapy.knowledge.user_model import UserModel
from therapy.observability.interactions import require_json_object


def _run[T](awaitable: Coroutine[object, object, T]) -> T:
    return asyncio.run(awaitable)


def _turns(session: str = "s1") -> list[dict[str, object]]:
    return [
        {
            "id": 1,
            "session_id": session,
            "ts": "2026-07-15T12:00:00+00:00",
            "role": "user",
            "modality": "text",
            "language": "pt",
            "text": "Eu pulo o almoço quando o trabalho fica corrido.",
        }
    ]


async def _accept(_kind: str, _claim: Mapping[str, object]) -> bool:
    return True


def test_candidate_parser_and_schema_reject_partial_or_authoritative_output() -> None:
    parsed = distill.parse_candidates(
        '```json\n[{"kind":"node","type":"pattern","statement":"A."}]\n```'
    )
    assert parsed[0]["statement"] == "A."
    with pytest.raises(distill.CandidateValidationError):
        distill.parse_candidates("prefix [] suffix")
    with pytest.raises(distill.CandidateValidationError):
        distill.validate_candidates(
            [
                {
                    "kind": "node",
                    "type": "pattern",
                    "statement": "A.",
                    "source": "user-stated",
                }
            ]
        )
    with pytest.raises(distill.CandidateValidationError):
        distill.validate_candidates(
            [
                {
                    "kind": "edge",
                    "type": "triggers",
                    "src": "A",
                    "dst": "B",
                    "statement": "",
                }
            ]
        )


def test_candidate_parser_accepts_the_local_model_near_misses() -> None:
    node = '{"kind":"node","type":"pattern","statement":"Skips lunch when busy.","quotes":["pulo o almoço"]}'
    edge = (
        '{"kind":"edge","type":"triggers","src":"A","dst":"B","statement":"A leads to B.",'
        '"quotes":[],"aliases":[],"never_initiate":false}'
    )
    for raw in (f"{node}\n{edge}", f"{node},\n{edge}", f"```json\n{node}\n{edge}\n```"):
        validated = distill.validate_candidates(distill.parse_candidates(raw))
        assert [candidate["kind"] for candidate in validated] == ["node", "edge"]
    verified = distill.verify_quotes(validated[:1], _turns(), "s1")
    assert verified[0]["quotes"][0]["text"] == "pulo o almoço"
    with pytest.raises(distill.CandidateValidationError):
        distill.parse_candidates(f"Here they are: {node}")
    with pytest.raises(distill.CandidateValidationError):
        distill.validate_candidates(
            distill.parse_candidates(
                edge.replace('"never_initiate":false', '"never_initiate":true')
            )
        )


def test_candidate_parser_fuzz_has_only_typed_failures_or_bounded_output() -> None:
    rng = random.Random(20260715)
    alphabet = string.ascii_letters + string.digits + '[]{}:,`\n" '
    scalar_values: list[object] = [None, True, False, 0, 1.5, "text", [], {}]

    for _ in range(1_000):
        if rng.random() < 0.5:
            raw = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 300)))
        else:
            candidates = [
                {
                    "".join(
                        rng.choice(string.ascii_lowercase) for _ in range(5)
                    ): rng.choice(scalar_values)
                    for _ in range(rng.randrange(0, 8))
                }
                for _ in range(rng.randrange(0, distill.MAX_CANDIDATES + 3))
            ]
            raw = json.dumps(candidates)
            if rng.random() < 0.3:
                raw = f"```json\n{raw}\n```"
        try:
            parsed = distill.parse_candidates(raw)
            validated = distill.validate_candidates(parsed)
        except distill.CandidateValidationError:
            continue
        assert len(parsed) <= distill.MAX_CANDIDATES
        assert all(candidate["kind"] in {"node", "edge"} for candidate in validated)


def test_quotes_must_match_user_turn_and_take_actual_provenance() -> None:
    raw = distill.validate_candidates(
        [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch when busy.",
                "quotes": [{"text": "pulo o almoço", "language": "en"}],
            }
        ]
    )
    verified = distill.verify_quotes(raw, _turns(), "s1")
    quote = verified[0]["quotes"][0]
    assert quote == {
        "text": "pulo o almoço",
        "language": "pt",
        "session_id": "s1",
        "turn_id": 1,
        "observed_at": "2026-07-15T12:00:00+00:00",
    }
    raw[0]["raw_quotes"] = ["invented quote"]
    with pytest.raises(distill.CandidateValidationError, match="not verbatim"):
        distill.verify_quotes(raw, _turns(), "s1")


def test_distillation_is_session_scoped_atomic_and_idempotent(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    model = UserModel(tmp_path)
    own = model.add_observation("session one observation", session_id="s1")
    other = model.add_observation("session two observation", session_id="s2")
    assert own is not None
    assert other is not None
    calls = 0

    async def extractor(
        _transcript: str, observations: list[str]
    ) -> list[distill.RawCandidate]:
        nonlocal calls
        calls += 1
        assert observations == ["session one observation"]
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch when busy.",
                "quotes": [{"text": "pulo o almoço"}],
            }
        ]

    first = _run(
        distill.distill_session(
            model,
            _turns(),
            "s1",
            extractor=extractor,
            judger=_accept,
            extractor_version="test-v1",
        )
    )
    second = _run(
        distill.distill_session(
            model,
            _turns(),
            "s1",
            extractor=extractor,
            judger=_accept,
            extractor_version="test-v1",
        )
    )

    assert first.run_id == second.run_id
    assert first.promoted_nodes == second.promoted_nodes
    assert calls == 1
    first_node = model.get_node(first.promoted_nodes[0])
    assert first_node is not None
    assert first_node["n_occurrences"] == 1
    assert model.pending_observations("s1") == []
    assert [row["id"] for row in model.pending_observations("s2")] == [other]
    attempts = [
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_attempts_total"
    ]
    assert attempts == ["success"]
    runs = [
        attrs
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_runs_total"
    ]
    assert runs == [
        {"outcome": "success", "idempotent": "false"},
        {"outcome": "success", "idempotent": "true"},
    ]
    assert all(set(attrs) == {"outcome", "idempotent"} for attrs in runs)
    assert [
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_seconds"
    ] == ["success", "success"]


def test_overlapping_finalizers_commit_one_idempotent_run(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    assert model.add_observation("overlapping observation", session_id="s1") is not None
    both_extractors_started = asyncio.Event()
    extractor_calls = 0

    async def extractor(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        nonlocal extractor_calls
        extractor_calls += 1
        if extractor_calls == 2:
            both_extractors_started.set()
        await asyncio.wait_for(both_extractors_started.wait(), timeout=2)
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch when busy.",
                "quotes": [{"text": "pulo o almoço"}],
            }
        ]

    async def finalize_twice():
        return await asyncio.gather(
            *(
                distill.distill_session(
                    model,
                    _turns(),
                    "s1",
                    extractor=extractor,
                    judger=_accept,
                    extractor_version="overlap-v1",
                )
                for _ in range(2)
            )
        )

    first, second = _run(finalize_twice())

    assert extractor_calls == 2
    assert first.run_id == second.run_id
    assert first.promoted_nodes == second.promoted_nodes
    node = model.get_node(first.promoted_nodes[0])
    assert node is not None
    assert node["n_occurrences"] == 1
    assert model.pending_observations("s1") == []
    runs = model.export_all()["distillation_runs"]
    assert isinstance(runs, list)
    typed_runs = cast(list[object], runs)
    assert len(typed_runs) == 1
    run_value = typed_runs[0]
    run = require_json_object(run_value, "distillation_runs[0]")
    assert run["state"] == "succeeded"


def test_validation_failure_retries_then_keeps_inbox_unconsumed(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    model = UserModel(tmp_path)
    inbox_id = model.add_observation("keep me", session_id="s1")
    attempts = 0

    async def invalid(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        nonlocal attempts
        attempts += 1
        return [{"kind": "node", "type": "bogus", "statement": "No."}]

    with pytest.raises(distill.CandidateValidationError):
        _run(
            distill.distill_session(
                model,
                _turns(),
                "s1",
                extractor=invalid,
                extractor_version="invalid-v1",
            )
        )

    assert attempts == distill.MAX_EXTRACTION_ATTEMPTS
    assert [row["id"] for row in model.pending_observations("s1")] == [inbox_id]
    runs = model.export_all()["distillation_runs"]
    assert isinstance(runs, list)
    typed_runs = cast(list[object], runs)
    run_value = typed_runs[0]
    run = require_json_object(run_value, "distillation_runs[0]")
    assert run["state"] == "failed"
    error = run.get("error")
    assert isinstance(error, str)
    assert "CandidateValidationError" in error
    assert [
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_attempts_total"
    ] == ["invalid"] * distill.MAX_EXTRACTION_ATTEMPTS
    assert (
        "therapy_distillation_runs_total",
        1,
        {"outcome": "error", "idempotent": "false"},
    ) in metric_calls
    assert [
        attrs["category"]
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_validation_failures_total"
    ] == ["schema"] * distill.MAX_EXTRACTION_ATTEMPTS
    assert any(
        name == "therapy_distillation_seconds" and attrs == {"outcome": "error"}
        for name, _, attrs in metric_calls
    )


def _dropped(metric_calls: list[MetricCall]) -> dict[tuple[str, str], float]:
    counts: dict[tuple[str, str], float] = {}
    for name, value, attrs in metric_calls:
        if name == "therapy_distillation_dropped_candidates_total":
            key = (attrs["kind"], attrs["reason"])
            counts[key] = counts.get(key, 0) + value
    return counts


def test_one_bad_candidate_does_not_sink_three_good_ones(
    tmp_path: Path,
    metric_calls: list[MetricCall],
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = UserModel(tmp_path)
    model.add_observation("busy week", session_id="s1")
    paraphrase = "I skip lunch whenever work is hectic"

    async def extractor(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "thread",
                "statement": "Work becomes busy.",
                "quotes": ["trabalho fica corrido"],
            },
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch.",
                "quotes": ["pulo o almoço"],
            },
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch when work is hectic.",
                "quotes": [paraphrase],
            },
            {
                "kind": "edge",
                "type": "triggers",
                "src": "Work becomes busy.",
                "dst": "Skips lunch.",
                "statement": "Busy work leads to skipped lunch.",
                "quotes": ["pulo o almoço"],
            },
        ]

    with caplog.at_level("INFO", logger="therapy.knowledge.distill"):
        result = _run(
            distill.distill_session(
                model,
                _turns(),
                "s1",
                extractor=extractor,
                extractor_version="partial-v1",
            )
        )

    assert sorted(node["statement"] for node in model.nodes()) == [
        "Skips lunch.",
        "Work becomes busy.",
    ]
    assert len(result.promoted_edges) == 1
    assert model.pending_observations("s1") == []
    assert _dropped(metric_calls) == {("node", "quote_not_verbatim"): 1}
    assert [
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_attempts_total"
    ] == ["success"]
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert "quote_not_verbatim" in logged
    assert paraphrase not in logged
    assert "Skips lunch" not in logged


def test_an_edge_goes_with_a_dropped_or_missing_endpoint(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    model = UserModel(tmp_path)

    async def extractor(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch.",
                "quotes": ["pulo o almoço"],
            },
            {"kind": "node", "type": "bogus", "statement": "Work is busy."},
            {
                "kind": "edge",
                "type": "triggers",
                "src": "Work is busy.",
                "dst": "Skips lunch.",
                "statement": "Busy work leads to skipped lunch.",
                "quotes": ["pulo o almoço"],
            },
            {
                "kind": "edge",
                "type": "triggers",
                "src": "Skips lunch.",
                "dst": None,
                "statement": "Skipped lunch leads somewhere.",
                "quotes": ["pulo o almoço"],
            },
            {
                "kind": "edge",
                "type": "triggers",
                "src": "Unknown endpoint",
                "dst": "Skips lunch.",
                "statement": "Something leads to skipped lunch.",
                "quotes": ["pulo o almoço"],
            },
            {
                "kind": "edge",
                "type": "trigger",
                "src": "Skips lunch.",
                "dst": "Skips lunch.",
                "statement": "Not a registered edge type.",
                "quotes": ["pulo o almoço"],
            },
        ]

    result = _run(
        distill.distill_session(
            model, _turns(), "s1", extractor=extractor, extractor_version="edges-v1"
        )
    )

    assert [node["statement"] for node in model.nodes()] == ["Skips lunch."]
    assert result.promoted_edges == []
    assert model.edges() == []
    assert _dropped(metric_calls) == {
        ("node", "unknown_type"): 1,
        ("edge", "endpoint_dropped"): 1,
        ("edge", "endpoint_missing"): 1,
        ("edge", "endpoint_unresolved"): 1,
        ("edge", "unknown_type"): 1,
    }


def test_an_all_bad_batch_still_retries_and_consumes_nothing(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    model = UserModel(tmp_path)
    inbox_id = model.add_observation("keep me", session_id="s1")
    attempts = 0

    async def invalid(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        nonlocal attempts
        attempts += 1
        return [
            {"kind": "node", "type": "bogus", "statement": "No."},
            {
                "kind": "edge",
                "type": "triggers",
                "src": "No.",
                "dst": "Skips lunch.",
                "statement": "No leads to skipped lunch.",
                "quotes": ["pulo o almoço"],
            },
        ]

    with pytest.raises(distill.CandidateValidationError):
        _run(
            distill.distill_session(
                model, _turns(), "s1", extractor=invalid, extractor_version="bad-v1"
            )
        )

    assert attempts == distill.MAX_EXTRACTION_ATTEMPTS
    assert model.nodes() == []
    assert [row["id"] for row in model.pending_observations("s1")] == [inbox_id]
    assert [
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_attempts_total"
    ] == ["invalid"] * distill.MAX_EXTRACTION_ATTEMPTS
    assert _dropped(metric_calls) == {
        ("node", "unknown_type"): distill.MAX_EXTRACTION_ATTEMPTS,
        ("edge", "endpoint_dropped"): distill.MAX_EXTRACTION_ATTEMPTS,
    }


def test_unresolved_edge_rolls_back_nodes_evidence_and_inbox(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    inbox_id = model.add_observation("edge observation", session_id="s1")

    async def extractor(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "edge",
                "type": "triggers",
                "src": "Unknown endpoint",
                "dst": "Another unknown endpoint",
                "statement": "Pressure triggers skipped lunch.",
                "quotes": ["pulo o almoço"],
            },
        ]

    with pytest.raises(ValueError, match="unresolved"):
        _run(
            distill.distill_session(
                model,
                _turns(),
                "s1",
                extractor=extractor,
                extractor_version="rollback-v1",
            )
        )

    assert model.nodes() == []
    assert model.edges() == []
    assert [row["id"] for row in model.pending_observations("s1")] == [inbox_id]


def test_edge_resolves_existing_multilingual_alias_and_gets_evidence(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)

    async def first_extractor(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "thread",
                "statement": "Work becomes busy.",
                "quotes": [{"text": "trabalho fica corrido"}],
            },
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch.",
                "quotes": [{"text": "pulo o almoço"}],
            },
        ]

    _run(
        distill.distill_session(
            model,
            _turns(),
            "s1",
            extractor=first_extractor,
            extractor_version="alias-nodes",
        )
    )

    async def edge_extractor(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "edge",
                "type": "triggers",
                "src": "trabalho fica corrido",
                "dst": "pulo o almoço",
                "statement": "Busy work triggers skipped lunch.",
                "quotes": [{"text": "pulo o almoço quando o trabalho fica corrido"}],
            }
        ]

    result = _run(
        distill.distill_session(
            model,
            _turns("s2"),
            "s2",
            extractor=edge_extractor,
            extractor_version="alias-edge",
        )
    )

    assert len(result.promoted_edges) == 1
    edge = model.get_edge(result.promoted_edges[0])
    assert edge is not None
    assert edge["type"] == "triggers"
    evidence = model.evidence("edge", edge["id"])
    assert evidence[0]["language"] == "pt"
    assert evidence[0]["quote_text"] == "pulo o almoço quando o trabalho fica corrido"


def test_judgment_is_separate_and_negative_snapshot_is_not_reasked(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    node_id: int | None = None
    for session_id in ("s1", "s1", "s2"):
        node_id = model.upsert_node(
            "pattern", "Checks email early.", session_id=session_id
        )
    assert node_id is not None
    judgments = 0

    async def reject(_kind: str, _claim: Mapping[str, object]) -> bool:
        nonlocal judgments
        judgments += 1
        return False

    assert _run(distill.graduate(model, judger=reject)) == ([], [])
    assert _run(distill.graduate(model, judger=reject)) == ([], [])
    assert judgments == 1
    node = model.get_node(node_id)
    assert node is not None
    assert node["status"] == "observation"

    model.upsert_node("pattern", "Checks email early.", session_id="s3")
    assert _run(distill.graduate(model, judger=reject)) == ([], [])
    assert judgments == 2


def test_node_and_edge_both_graduate_only_after_judgment(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    src = model.add_user_statement("thread", "Busy workdays.")
    dst = model.add_user_statement("pattern", "Skips lunch.")
    assert src is not None
    assert dst is not None
    edge_id: int | None = None
    for session_id in ("s1", "s1", "s2"):
        edge_id = model.upsert_edge(
            src,
            dst,
            "triggers",
            statement="Busy workdays trigger skipped lunch.",
            session_id=session_id,
        )
    assert edge_id is not None

    nodes, edges = _run(distill.graduate(model, judger=_accept))

    assert nodes == []
    assert edges == [edge_id]
    edge = model.get_edge(edge_id)
    assert edge is not None
    assert edge["status"] == "proposed"


def test_distillation_candidate_dispositions_are_bounded_and_content_free(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    model = UserModel(tmp_path)
    for session_id in ("s1", "s1", "s2"):
        model.upsert_node(
            "pattern", "Checks private mail early.", session_id=session_id
        )
    metric_calls.clear()

    async def extractor(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Checks private mail early.",
                "quotes": ["pulo o almoço"],
            }
        ]

    async def reject(_kind: str, _claim: Mapping[str, object]) -> bool:
        return False

    _run(
        distill.distill_session(
            model,
            _turns("s3"),
            "s3",
            extractor=extractor,
            judger=reject,
            extractor_version="disposition-deferred",
        )
    )
    _run(
        distill.distill_session(
            model,
            _turns("s4"),
            "s4",
            extractor=extractor,
            judger=_accept,
            extractor_version="disposition-proposed",
        )
    )

    dispositions = [
        attrs
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_candidates_total"
    ]
    assert {attrs["disposition"] for attrs in dispositions} == {
        "candidate",
        "promoted",
        "proposed",
        "deferred",
    }
    assert all(set(attrs) == {"disposition"} for attrs in dispositions)
    candidate_histograms = [
        attrs["disposition"]
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_candidate_count"
    ]
    assert set(candidate_histograms) == {
        "candidate",
        "promoted",
        "proposed",
        "deferred",
    }
    assert all(
        attrs["disposition"] in {"candidate", "promoted", "proposed", "deferred"}
        for attrs in dispositions
    )
    assert "private mail" not in json.dumps(metric_calls).casefold()
    assert "disposition-deferred" not in json.dumps(metric_calls)


def test_distillation_retryable_attempt_and_unexpected_error_outcomes(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    model = UserModel(tmp_path)
    attempts = 0

    async def retry_once(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("restricted timeout detail")
        return []

    _run(
        distill.distill_session(
            model,
            _turns(),
            "retry-session",
            extractor=retry_once,
            extractor_version="retry-v1",
        )
    )
    assert [
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_attempts_total"
    ] == ["retry", "success"]

    metric_calls.clear()

    async def fail_hard(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        raise RuntimeError("private completion and session 42")

    with pytest.raises(RuntimeError, match="private completion"):
        _run(
            distill.distill_session(
                model,
                _turns("hard-error-session"),
                "hard-error-session",
                extractor=fail_hard,
                extractor_version="hard-error-v1",
            )
        )

    assert (
        "therapy_distillation_attempts_total",
        1,
        {"outcome": "error"},
    ) in metric_calls
    assert (
        "therapy_distillation_runs_total",
        1,
        {"outcome": "error", "idempotent": "false"},
    ) in metric_calls
    attempt_attrs = [
        attrs
        for name, _, attrs in metric_calls
        if name == "therapy_distillation_attempts_total"
    ]
    assert all(
        attrs["outcome"] in {"success", "invalid", "retry", "error"}
        for attrs in attempt_attrs
    )
    encoded = json.dumps(metric_calls).casefold()
    assert "private completion" not in encoded
    assert "hard-error-session" not in encoded


def test_inferred_node_requires_at_least_one_verbatim_user_quote(tmp_path: Path) -> None:
    model = UserModel(tmp_path)
    turns = [
        {"id": 1, "role": "user", "language": "pt", "text": "Sempre pulo o almoço."},
        {
            "id": 2,
            "role": "assistant",
            "language": "pt",
            "text": "Parece que você se sente abandonado no trabalho.",
        },
    ]

    async def extractor(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Feels abandoned at work.",
                "quotes": [],
            },
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Assistant speculation laundered as quote.",
                "quotes": ["se sente abandonado no trabalho"],
            },
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch.",
                "quotes": ["pulo o almoço"],
            },
        ]

    result = _run(
        distill.distill_session(
            model, turns, "s-no-launder", extractor=extractor, extractor_version="quote-v1"
        )
    )
    assert len(result.promoted_nodes) == 1
    assert [node["statement"] for node in model.nodes()] == ["Skips lunch."]


def test_judge_candidate_parses_local_variants_safely_and_passes_quotes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_bodies: list[str] = []
    responses: list[str] = [
        "YES",
        "Yes.",
        "Yes!",
        "<think>clearly recurring</think>\nYes.",
        "NO",
        "No, one-off.",
        "Not yes",
        "Maybe yes",
        "Yes, unsupported",
        "Yes, I disagree",
        "Yes, insufficient evidence",
        "YES or NO",
        "",
    ]

    async def fake_complete(
        _system: str, body: str, **_kwargs: object
    ) -> str:
        captured_bodies.append(body)
        return responses.pop(0)

    monkeypatch.setattr(distill, "complete", fake_complete)
    claim: dict[str, object] = {
        "statement": "Skips lunch when busy.",
        "n_auditable_occurrences": 3,
        "n_auditable_sessions": 2,
        "source": "conversation",
        "quotes": [{"text": "pulo o almoço"}, {"text": "skipped lunch again"}],
    }
    verdicts = [_run(distill.judge_candidate("node", claim)) for _ in range(13)]
    assert verdicts == [
        True, True, True, True,
        False, False, False, False, False, False, False, False, False,
    ]
    first_payload = json.loads(captured_bodies[0])
    assert first_payload["quotes"] == ["pulo o almoço", "skipped lunch again"]


def test_extract_candidates_omits_observations_already_present_in_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    async def fake_complete(_system: str, body: str, **_kwargs: object) -> str:
        captured.append(body)
        return "[]"

    monkeypatch.setattr(distill, "complete", fake_complete)
    transcript = "user: Sempre pulo o almoço quando o trabalho fica corrido."
    _run(
        distill.extract_candidates(
            transcript,
            [
                "Sempre pulo o almoço quando o trabalho fica corrido.",
                "Extra standalone note not in transcript.",
            ],
        )
    )
    assert len(captured) == 1
    assert captured[0].count("Sempre pulo o almoço quando o trabalho fica corrido.") == 1
    assert "Extra standalone note not in transcript." in captured[0]


def test_idempotent_distillation_retry_completes_interrupted_graduation(
    tmp_path: Path,
) -> None:
    model = UserModel(tmp_path)
    for session_id in ("s1", "s1"):
        model.upsert_node("pattern", "Skips lunch when busy.", session_id=session_id)

    async def extractor(
        _transcript: str, _observations: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch when busy.",
                "quotes": ["pulo o almoço"],
            }
        ]

    async def crash_judge(_kind: str, _claim: Mapping[str, object]) -> bool:
        raise RuntimeError("judge interrupted after apply_distillation")

    with pytest.raises(RuntimeError, match="judge interrupted"):
        _run(
            distill.distill_session(
                model,
                _turns("s2"),
                "s2",
                extractor=extractor,
                judger=crash_judge,
                extractor_version="grad-split-v1",
            )
        )
    node_after_crash = model.nodes()[0]
    assert node_after_crash["status"] == "observation"
    assert node_after_crash["n_auditable_occurrences"] == 3

    # Retry on the already-succeeded extraction run must NOT double-count evidence,
    # and MUST still run graduation so the eligible claim becomes proposed.
    retry_result = _run(
        distill.distill_session(
            model,
            _turns("s2"),
            "s2",
            extractor=extractor,
            judger=_accept,
            extractor_version="grad-split-v1",
        )
    )
    node_after_retry = model.nodes()[0]
    assert node_after_retry["n_auditable_occurrences"] == 3
    assert node_after_retry["status"] == "proposed"
    assert retry_result.proposed_nodes == [node_after_retry["id"]]


def test_catch_up_retries_failed_distillation_and_missing_summary_after_end_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.knowledge import insight as insight_mod
    from therapy.memory import MemoryStore, finalizer, summarizer

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "pt", "Sempre pulo o almoço.")
    store.add_turn(session_id, "assistant", "text", "pt", "Entendi.")
    model.add_observation("Sempre pulo o almoço.", session_id=session_id, language="pt")

    # Simulate a previous finalization pass where summary and distillation both failed,
    # leaving the session closed with summary=None and distillation_runs.state='failed'.
    run_id = model.start_distillation_run(session_id, distill.EXTRACTOR_VERSION)
    model.fail_distillation_run(run_id, RuntimeError("transient provider outage"))
    assert store.end_session(session_id, None)

    async def fake_complete(
        _system: str, _user: str, *, operation: object = None, **_kwargs: object
    ) -> str:
        from therapy.observability.model import InteractionOperation

        if operation is InteractionOperation.DISTILL:
            return json.dumps(
                [
                    {
                        "kind": "node",
                        "type": "pattern",
                        "statement": "Skips lunch.",
                        "quotes": ["pulo o almoço"],
                    }
                ]
            )
        if operation is InteractionOperation.SUMMARY:
            return "The user mentioned skipping lunch."
        if operation is InteractionOperation.RECAP:
            return "Você comentou sobre pular o almoço."
        if operation is InteractionOperation.TITLE:
            return "Almoço corrido"
        return "YES"

    monkeypatch.setattr(summarizer, "complete", fake_complete)
    monkeypatch.setattr(distill, "complete", fake_complete)
    monkeypatch.setattr(insight_mod, "complete", fake_complete)

    caught_up = _run(
        finalizer.finish_what_the_last_run_left(store, user_model=model, test_mode=False)
    )
    assert session_id in caught_up
    saved = store.session(session_id)
    assert saved is not None
    assert saved["summary"] == "The user mentioned skipping lunch."
    assert [node["statement"] for node in model.nodes()] == ["Skips lunch."]
    run_after = model.distillation_run(run_id)
    assert run_after is not None
    assert run_after["state"] == "succeeded"


def test_finalizer_filters_never_store_turns_and_fences_in_flight_outputs(
    tmp_path: Path,
) -> None:
    from therapy.memory import finalizer

    model = UserModel(tmp_path)
    model.add_boundary("never_store", "salary")
    turns = [
        {"id": 1, "role": "user", "language": "en", "text": "My salary is confidential."},
        {"id": 2, "role": "user", "language": "en", "text": "I slept well last night."},
        {"id": 3, "role": "assistant", "language": "en", "text": "Glad to hear that."},
    ]
    seen_summary_texts: list[str] = []

    async def fake_summarize(input_turns: Sequence[Mapping[str, object]]) -> str:
        seen_summary_texts.extend(str(t["text"]) for t in input_turns)
        # Simulate a concurrent never_store boundary added mid-flight before write!
        model.add_boundary("never_store", "migraine")
        return "The user talked about a migraine."

    async def fake_distill(
        _model: UserModel, input_turns: Sequence[Mapping[str, object]], _sid: str
    ) -> distill.DistillResult:
        assert all("salary" not in str(t["text"]).lower() for t in input_turns)
        return distill.DistillResult(run_id="ok")

    async def fake_recap(_input_turns: Sequence[Mapping[str, object]]) -> str:
        return "You mentioned a migraine today."

    async def fake_title(_input_turns: Sequence[Mapping[str, object]]) -> str:
        return "Migraine check-in"

    artifacts = _run(
        finalizer.generate_session_artifacts(
            turns,
            model,
            "s-fence",
            summarize=fake_summarize,
            distill=fake_distill,
            recap=fake_recap,
            title=fake_title,
        )
    )
    assert all("salary" not in text.lower() for text in seen_summary_texts)
    assert any("slept well" in text.lower() for text in seen_summary_texts)
    # In-flight boundary "migraine" added during summarize must fence all outputs.
    assert artifacts.summary is None
    assert artifacts.recap is None
    assert artifacts.title is None


def test_finalizer_refilters_per_stage_and_fences_provisional_and_post_gen_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding #4: refilter before every stage, fence post-generation writes, fence provisional titles."""
    from therapy.memory import MemoryStore, finalizer

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)

    # 1. Active never_store blocks provisional titles on both add_turn and accept_http_turn.
    model.add_boundary("never_store", "salary")
    s_voice = store.create_session()
    store.add_turn(s_voice, "user", "voice", "en", "I want to talk about my salary today.")
    saved_voice = store.session(s_voice)
    assert saved_voice is not None
    assert saved_voice["title"] is None
    gen = store.transcript_generation()
    s_http, _written, _txt, _lang = store.accept_http_turn(
        None,
        "Negotiating salary at work",
        "en",
        submission_id="sub-1",
        expected_generation=gen,
    )
    saved_http = store.session(s_http)
    assert saved_http is not None
    assert saved_http["title"] is None

    # 2. Rule added DURING summarize prevents blocked turns from reaching distill, recap, and title.
    d2 = tmp_path / "mid_stage"
    d2.mkdir()
    model2 = UserModel(d2)
    turns = [
        {"id": 1, "role": "user", "language": "en", "text": "My salary negotiations are stressful."},
        {"id": 2, "role": "user", "language": "en", "text": "I walked in the park today."},
    ]
    seen_by_stage: dict[str, list[str]] = {"distill": [], "recap": [], "title": []}

    async def fake_summarize(_turns: Sequence[Mapping[str, object]]) -> str:
        model2.add_boundary("never_store", "salary")
        return "Walked in the park."

    async def fake_distill(
        _model: UserModel, stage_turns: Sequence[Mapping[str, object]], _sid: str
    ) -> distill.DistillResult:
        seen_by_stage["distill"] = [str(t["text"]) for t in stage_turns]
        return distill.DistillResult(run_id="r1")

    async def fake_recap(stage_turns: Sequence[Mapping[str, object]]) -> str:
        seen_by_stage["recap"] = [str(t["text"]) for t in stage_turns]
        return "You enjoyed a walk."

    async def fake_title(stage_turns: Sequence[Mapping[str, object]]) -> str:
        seen_by_stage["title"] = [str(t["text"]) for t in stage_turns]
        return "Park walk"

    artifacts = _run(
        finalizer.generate_session_artifacts(
            turns,
            model2,
            "s-mid",
            summarize=fake_summarize,
            distill=fake_distill,
            recap=fake_recap,
            title=fake_title,
        )
    )
    for stage, texts in seen_by_stage.items():
        assert all("salary" not in t.lower() for t in texts), f"salary leaked to {stage}"
    assert artifacts.summary == "Walked in the park."

    # 3. Rule added AFTER generate_session_artifacts returns blocks title, recap, and summary writes.
    d3 = tmp_path / "post_gen"
    d3.mkdir()
    store3 = MemoryStore(d3)
    model3 = UserModel(d3)
    s3 = store3.create_session()
    store3.add_turn(s3, "user", "text", "en", "I want to discuss a salary change.")
    original_generate = finalizer.generate_session_artifacts

    async def generate_salary(_turns: Sequence[Mapping[str, object]]) -> str:
        return "Salary increase"

    async def noop_distill(
        _m: UserModel, _t: Sequence[Mapping[str, object]], _s: str
    ) -> distill.DistillResult:
        return distill.DistillResult(run_id="r3")

    async def wrapped_generate(
        in_turns: Sequence[Mapping[str, object]],
        in_model: UserModel,
        in_sid: str,
        **kwargs: object,
    ) -> object:
        del kwargs
        res = await original_generate(
            in_turns,
            in_model,
            in_sid,
            summarize=generate_salary,
            recap=generate_salary,
            title=generate_salary,
            distill=noop_distill,
        )
        in_model.add_boundary("never_store", "salary")
        return res

    monkeypatch.setattr(finalizer, "generate_session_artifacts", wrapped_generate)
    _run(finalizer.finish_what_the_last_run_left(store3, user_model=model3, test_mode=False))
    saved3 = store3.session(s3)
    assert saved3 is not None
    assert [saved3["summary"], saved3["recap"], saved3["title"]] == [None, None, None]


def test_retry_skips_purged_and_old_versions_and_recovers_graduation_and_recap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Findings #6 & #7: suppressed sessions stay suppressed; old failures ignored; graduation/recap retried."""
    from therapy.knowledge import insight as insight_mod
    from therapy.memory import MemoryStore, finalizer, summarizer

    # 1. Purged summary is NOT startup debt, even after rule removal, and max_attempts=0 returns [].
    d1 = tmp_path / "purged"
    d1.mkdir()
    store1 = MemoryStore(d1)
    model1 = UserModel(d1)
    s1 = store1.create_session()
    store1.add_turn(s1, "user", "text", "en", "Salary is on my mind.")
    store1.end_session(s1, "The user discussed salary.")
    model1.add_boundary("never_store", "salary")
    assert store1.sessions_needing_artifact_retry(max_attempts=0) == []
    assert s1 not in store1.sessions_needing_artifact_retry()
    model1.remove_boundary("never_store", "salary")
    assert s1 not in store1.sessions_needing_artifact_retry()

    async def fail_if_called(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("erased summary must never be regenerated")

    monkeypatch.setattr(summarizer, "complete", fail_if_called)
    _run(finalizer.finish_what_the_last_run_left(store1, user_model=model1, test_mode=False))
    saved1 = store1.session(s1)
    assert saved1 is not None
    assert saved1["summary"] is None

    # 2. Failed run from an older extractor_version is ignored once current version succeeds.
    d2 = tmp_path / "old_ver"
    d2.mkdir()
    store2 = MemoryStore(d2)
    model2 = UserModel(d2)
    s2 = store2.create_session()
    store2.add_turn(s2, "user", "text", "en", "Walked in the park.")
    store2.end_session(s2, "Walked in the park.")
    old_run = model2.start_distillation_run(s2, "legacy-v0")
    model2.fail_distillation_run(old_run, RuntimeError("old failure"))
    model2.apply_distillation(
        session_id=s2,
        extractor_version=distill.EXTRACTOR_VERSION,
        candidates=[],
        inbox_ids=[],
    )
    model2.mark_distillation_graduated(s2, extractor_version=distill.EXTRACTOR_VERSION)
    assert s2 not in store2.sessions_needing_artifact_retry()

    # 3. Interrupted graduation after apply_distillation with valid summary IS recovered automatically.
    d3 = tmp_path / "interrupted_grad"
    d3.mkdir()
    store3 = MemoryStore(d3)
    model3 = UserModel(d3)
    for sid in ("prior-a", "prior-a"):
        model3.upsert_node("pattern", "Skips lunch.", session_id=sid)
    s3 = store3.create_session()
    store3.add_turn(s3, "user", "text", "pt", "Sempre pulo o almoço.")
    store3.end_session(s3, "The user talked about skipping lunch.")

    async def extractor_lunch(
        _t: str, _o: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch.",
                "quotes": ["pulo o almoço"],
            }
        ]

    async def crash_judge(
        _k: Literal["node", "edge"], _c: Mapping[str, object]
    ) -> bool:
        raise RuntimeError("judge crashed mid-graduation")

    with pytest.raises(RuntimeError, match="judge crashed"):
        _run(
            distill.distill_session(
                model3,
                store3.session_turns(s3),
                s3,
                extractor=extractor_lunch,
                judger=crash_judge,
            )
        )
    assert model3.nodes()[0]["status"] == "observation"
    assert s3 in store3.sessions_needing_artifact_retry()

    async def approve_complete(
        _s: str, _u: str, *, operation: object = None, **_kw: object
    ) -> str:
        from therapy.observability.model import InteractionOperation

        if operation is InteractionOperation.JUDGE:
            return "YES"
        return "Done"

    monkeypatch.setattr(summarizer, "complete", approve_complete)
    monkeypatch.setattr(distill, "complete", approve_complete)
    monkeypatch.setattr(insight_mod, "complete", approve_complete)
    recovered = _run(
        finalizer.finish_what_the_last_run_left(store3, user_model=model3, test_mode=False)
    )
    assert s3 in recovered
    assert model3.nodes()[0]["status"] == "proposed"
    assert model3.nodes()[0]["n_auditable_occurrences"] == 3
    assert s3 not in store3.sessions_needing_artifact_retry()

    # 4. Failed recap with valid summary/distill is retried and bounded by max_attempts.
    d4 = tmp_path / "recap_fail"
    d4.mkdir()
    store4 = MemoryStore(d4)
    s4 = store4.create_session()
    store4.add_turn(s4, "user", "text", "en", "I rested well.")
    store4.end_session(s4, "Rested well.")
    store4.record_artifact_state(s4, "summary", "succeeded")
    store4.record_artifact_state(s4, "distill", "succeeded")
    store4.record_artifact_state(s4, "title", "succeeded")
    store4.record_artifact_state(s4, "recap", "failed", increment_attempts=True)
    assert s4 in store4.sessions_needing_artifact_retry(max_attempts=3)
    store4.record_artifact_state(s4, "recap", "failed", increment_attempts=True)
    store4.record_artifact_state(s4, "recap", "failed", increment_attempts=True)
    assert s4 not in store4.sessions_needing_artifact_retry(max_attempts=3)


def test_inferred_evidence_floor_dedup_judge_parser_and_revision_binding(
    tmp_path: Path,
) -> None:
    """Findings #8 & #9: no quote-free inferred claims, dedup repeated quotes, strict judge & revision binding."""
    model = UserModel(tmp_path)
    n1 = model.add_user_statement("thread", "Busy work.")
    n2 = model.add_user_statement("pattern", "Skips lunch.")
    assert n1 is not None
    assert n2 is not None

    # 1. Quote-free inferred edge rejected in distill_session.
    async def quote_free_edge(
        _t: str, _o: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "edge",
                "type": "triggers",
                "src": "Busy work.",
                "dst": "Skips lunch.",
                "statement": "Busy work triggers skipped lunch.",
                "quotes": [],
            }
        ]

    with pytest.raises(distill.CandidateValidationError):
        _run(
            distill.distill_session(
                model,
                [{"id": 1, "role": "user", "language": "en", "text": "Hello!"}],
                "hello-1",
                extractor=quote_free_edge,
                extractor_version="edge-floor-v1",
            )
        )
    assert model.edges() == []

    # 2. Quote-free inferred node rejected by promote() and apply_distillation().
    with pytest.raises(distill.CandidateValidationError):
        distill.promote(
            model,
            [{"kind": "node", "type": "pattern", "statement": "Invented.", "quotes": []}],
            "promo-1",
        )
    with pytest.raises(ValueError, match="verbatim quote"):
        model.apply_distillation(
            session_id="direct-apply-1",
            extractor_version="apply-floor-v1",
            candidates=[{"kind": "node", "type": "pattern", "statement": "Invented."}],
            inbox_ids=[],
        )

    # 3. Repeating an identical quote twice in one candidate does NOT inflate occurrences to 3.
    async def dup_quote_extractor(
        _t: str, _o: list[str]
    ) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Drinks tea at night.",
                "quotes": ["tea at night", "tea at night"],
            }
        ]

    _run(
        distill.distill_session(
            model,
            [{"id": 10, "role": "user", "language": "en", "text": "I drink tea at night."}],
            "tea-1",
            extractor=dup_quote_extractor,
            extractor_version="dedup-v1",
        )
    )
    _run(
        distill.distill_session(
            model,
            [{"id": 20, "role": "user", "language": "en", "text": "Had tea at night again."}],
            "tea-2",
            extractor=dup_quote_extractor,
            extractor_version="dedup-v1",
        )
    )
    tea_node = next(n for n in model.nodes() if n["statement"] == "Drinks tea at night.")
    assert tea_node["n_auditable_occurrences"] == 2

    # 4. Strict judge verdict parser rejects contradictory & malformed tokens.
    assert distill._parse_judge_verdict("YES") is True  # pyright: ignore[reportPrivateUsage]
    assert distill._parse_judge_verdict("Yes.") is True  # pyright: ignore[reportPrivateUsage]
    assert distill._parse_judge_verdict("<think>no</think>YES") is True  # pyright: ignore[reportPrivateUsage]
    assert distill._parse_judge_verdict("Yes, actually no") is False  # pyright: ignore[reportPrivateUsage]
    assert distill._parse_judge_verdict("YES2") is False  # pyright: ignore[reportPrivateUsage]
    assert distill._parse_judge_verdict("yesé") is False  # pyright: ignore[reportPrivateUsage]
    assert distill._parse_judge_verdict("No, yes") is False  # pyright: ignore[reportPrivateUsage]
    assert distill._parse_judge_verdict("Not yes") is False  # pyright: ignore[reportPrivateUsage]

    # 5. Negative judgment binds to observed evidence count (3), not concurrent 4th observation.
    raced: int | None = None
    for sid in ("r1", "r1", "r2"):
        raced = model.upsert_node("pattern", "Journaling helps clarity.", session_id=sid)
    assert raced is not None

    async def racing_negative_judge(
        _kind: Literal["node", "edge"], claim: Mapping[str, object]
    ) -> bool:
        assert claim["n_auditable_occurrences"] == 3
        model.upsert_node("pattern", "Journaling helps clarity.", session_id="r3")
        return False

    _run(distill.graduate(model, judger=racing_negative_judge))
    refreshed = model.get_node(raced)
    assert refreshed is not None
    assert refreshed["n_auditable_occurrences"] == 4
    assert model.judgment_needed("node", raced) is True


@pytest.mark.parametrize("ended", [False, True])
def test_resumed_distillation_uses_only_new_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ended: bool
) -> None:
    from therapy.memory import MemoryStore, finalizer

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    calls: list[list[str]] = []

    async def extract(
        transcript: str, observations: list[str]
    ) -> list[distill.RawCandidate]:
        calls.append(observations)
        assert transcript.count("Skipping lunch") == 1
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch.",
                "quotes": ["Skipping lunch"],
            }
        ]

    monkeypatch.setattr(distill, "extract_candidates", extract)
    ids: list[int] = []
    for modality in ("text", "voice"):
        ids.append(
            store.add_turn(
                sid, "user", modality, "en", "Skipping lunch", pending_observation=True
            )
        )
        model.drain_pending_turn_observations()
        if len(ids) == 2 and ended:
            store.end_session(sid, "Lunch")
            store.ensure_recap(sid, "Lunch")
            assert sid in store.sessions_needing_artifact_retry()
            _run(
                finalizer.finish_what_the_last_run_left(
                    store, user_model=model, test_mode=False
                )
            )
        else:
            _run(
                distill.distill_session(
                    model, store.session_turns(sid), sid, judger=_accept
                )
            )
        assert not model.pending_observations(sid)
    _run(distill.distill_session(model, store.session_turns(sid), sid, judger=_accept))
    assert calls == [["Skipping lunch"], ["Skipping lunch"]]
    (node,) = model.nodes()
    assert Counter(
        e["source_turn_id"] for e in model.evidence("node", node["id"])
    ) == Counter(ids)
    assert sid not in store.sessions_needing_artifact_retry()


@pytest.mark.parametrize("malformed_leaf", [True, False])
def test_malformed_extraction_isolates_bad_source(
    tmp_path: Path, malformed_leaf: bool
) -> None:
    from therapy.memory import MemoryStore

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    for text in ("Skipping lunch", "Bad input"):
        store.add_turn(sid, "user", "text", "en", text, pending_observation=True)
    model.drain_pending_turn_observations()
    calls: list[list[str]] = []
    broken = True

    async def extract(
        transcript: str, observations: list[str]
    ) -> list[distill.RawCandidate]:
        calls.append(observations)
        if "Bad input" in transcript:
            if broken and not malformed_leaf and observations == ["Bad input"]:
                return [{"kind": "node", "type": "bogus"}]
            return distill.parse_candidates("[oops]") if broken else []
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "Skips lunch.",
                "quotes": ["Skipping lunch"],
            }
        ]

    def run() -> distill.DistillResult:
        return _run(
            distill.distill_session(
                model, store.session_turns(sid), sid, extractor=extract, judger=_accept
            )
        )

    with pytest.raises(distill.CandidateValidationError):
        run()
    assert [row["text"] for row in model.pending_observations(sid)] == ["Bad input"]
    assert len(calls) <= 3 * distill.MAX_EXTRACTION_ATTEMPTS
    broken = False
    run()
    run()
    assert calls[-1] == ["Bad input"]
    assert not model.pending_observations(sid)
    (node,) = model.nodes()
    assert len(model.evidence("node", node["id"])) == 1


def test_resumed_empty_results_skip_unlinked_rows_and_fence_lease(
    tmp_path: Path,
) -> None:
    from therapy.knowledge.user_model import SessionLeaseRevokedError
    from therapy.memory import MemoryStore

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    calls: list[list[str]] = []

    async def extract(
        _transcript: str, observations: list[str]
    ) -> list[distill.RawCandidate]:
        calls.append(observations)
        if len(calls) == 2:
            assert store.commit_session_lease(sid, 1)
        return []

    def run() -> None:
        _run(
            distill.distill_session(
                model,
                store.session_turns(sid),
                sid,
                extractor=extract,
                judger=_accept,
                lease_g=store.session_lease(sid),
            )
        )

    store.add_turn(sid, "user", "text", "en", "Prior", pending_observation=True)
    model.drain_pending_turn_observations()
    run()
    store.add_turn(sid, "user", "text", "en", "Next", pending_observation=True)
    model.drain_pending_turn_observations()
    orphan = model.add_observation("Unlinked", session_id=sid)
    with pytest.raises(SessionLeaseRevokedError):
        run()
    assert len(model.pending_observations(sid)) == 2
    run()
    run()
    assert calls == [["Prior"], ["Next"], ["Next"]]
    assert [row["id"] for row in model.pending_observations(sid)] == [orphan]
    store.end_session(sid, "Lunch")
    assert sid not in store.sessions_needing_artifact_retry()


def test_exhausted_resumed_distillation_replays_only_pending_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.memory import MemoryStore, finalizer

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    calls: list[list[str]] = []
    broken = False

    async def extract(
        transcript: str, observations: list[str]
    ) -> list[distill.RawCandidate]:
        calls.append(observations)
        if broken:
            return distill.parse_candidates("truncated")
        if "Lunch" in transcript:
            assert "Earlier" not in transcript
            return [
                {
                    "kind": "node",
                    "type": "pattern",
                    "statement": "Skips lunch.",
                    "quotes": ["Lunch"],
                }
            ]
        return []

    monkeypatch.setattr(distill, "extract_candidates", extract)
    store.add_turn(sid, "user", "text", "en", "Earlier", pending_observation=True)
    model.drain_pending_turn_observations()
    _run(distill.distill_session(model, store.session_turns(sid), sid, judger=_accept))
    tid = store.add_turn(sid, "user", "voice", "en", "Lunch", pending_observation=True)
    model.drain_pending_turn_observations()
    store.end_session(sid, "Lunch")
    store.ensure_recap(sid, "Lunch")
    broken = True
    for attempt in range(3):
        assert sid in store.sessions_needing_artifact_retry()
        _run(
            finalizer.finish_what_the_last_run_left(
                store, user_model=model, test_mode=False
            )
        )
        assert store.artifact_states(sid)["distill"]["attempts"] == attempt + 1
    assert sid not in store.sessions_needing_artifact_retry()
    assert calls == [["Earlier"]] + [["Lunch"]] * (3 * distill.MAX_EXTRACTION_ATTEMPTS)

    lease = store.session_lease(sid)
    pending = model.pending_observations(sid, include_pending_sources=True)
    assert [row["source_turn_id"] for row in pending] == [tid]
    broken = False
    replay = _run(
        finalizer.generate_session_artifacts(
            [t for t in store.session_turns(sid) if t["id"] == tid],
            model,
            sid,
            distill=partial(distill.distill_session, lease_g=lease),
            skip_artifacts=frozenset({"summary", "recap", "title"}),
        )
    )
    assert replay.distill_outcome == "succeeded"
    assert not model.pending_observations(sid)
    (node,) = model.nodes()
    (evidence,) = model.evidence("node", node["id"])
    assert evidence["source_turn_id"] == tid
