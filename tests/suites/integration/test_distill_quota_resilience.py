"""Tests for PR 0: Anthropic HTTP 400 quota -> 402 classification and zero attempt-burn."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from therapy.dialogue.llm_transport import (
    denial_from_body,
    denial_from_exception,
    denial_from_response,
    open_completion_stream,
)
from therapy.extensions import InferenceRouteUnavailable, ProviderQuotaOrAuthError
from therapy.knowledge import distill
from therapy.knowledge.user_model import UserModel
from therapy.memory import finalizer, summarizer
from therapy.memory.store import MemoryStore


def test_denial_from_response_classifies_anthropic_400_usage_limits_and_low_credits() -> None:
    workspace_body = json.dumps(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": (
                    "You have reached your specified workspace API usage limits. "
                    "You will regain access on 2027-01-01 at 00:00 UTC."
                ),
            },
        }
    ).encode()
    org_limit_body = json.dumps(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "You have reached your specified API usage limits.",
            },
        }
    ).encode()
    low_credit_body = json.dumps(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "Your credit balance is too low to access the Anthropic API.",
            },
        }
    ).encode()
    ordinary_400 = json.dumps(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "messages: field required",
            },
        }
    ).encode()

    for body in (workspace_body, org_limit_body, low_credit_body):
        resp = httpx.Response(400, content=body)
        denial = denial_from_response(resp)
        assert isinstance(denial, ProviderQuotaOrAuthError)
        assert denial.status == 402

    assert denial_from_response(httpx.Response(400, content=ordinary_400)) is None
    assert denial_from_body(400, {"error": {"type": "other_error", "message": "credit balance is too low"}}) is None

    # Unread streaming response must NOT raise httpx.ResponseNotRead.
    class _UnreadStream(httpx.SyncByteStream):
        def __iter__(self):
            yield workspace_body

    unread = httpx.Response(400, stream=_UnreadStream())
    assert denial_from_response(unread) is None


def test_denial_from_exception_handles_sdk_error_without_response() -> None:
    class _FakeSDKError(RuntimeError):
        status_code = 400
        body = {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "You have reached your specified workspace API usage limits.",
            },
        }

    denial = denial_from_exception(_FakeSDKError("bad request"))
    assert isinstance(denial, ProviderQuotaOrAuthError)
    assert denial.status == 402


def test_open_completion_stream_reads_400_body_and_raises_402(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reported: list[tuple[object, ...]] = []

    def _capture_report(*args: object) -> None:
        reported.append(args)

    monkeypatch.setattr("therapy.dialogue.llm_transport.report_provider_status", _capture_report)

    body = json.dumps(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": (
                    "You have reached your specified workspace API usage limits. "
                    "You will regain access on 2027-01-01 at 00:00 UTC."
                ),
            },
        }
    ).encode()

    class _AsyncStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield body

    async def _fake_handle(_self: object, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, stream=_AsyncStream())

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _fake_handle)

    async def _run() -> None:
        async with open_completion_stream(
            "https://synthetic.example.test/v1/messages",
            {"model": "claude-opus-5-5", "messages": []},
            headers={},
            route=None,
        ):
            pass

    with pytest.raises(ProviderQuotaOrAuthError) as exc_info:
        asyncio.run(_run())
    assert exc_info.value.status == 402
    assert len(reported) == 1


def test_resolver_propagates_quota_and_route_unavailable_without_forking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = UserModel(tmp_path)
    model.upsert_node("pattern", "The user skips lunch when work gets busy.", source="conversation")
    turns = [{"role": "user", "id": 1, "language": "en", "ts": "2026-12-24T12:00:00+00:00", "text": "Work got hectic so I did not eat lunch."}]

    async def _extractor(_transcript: str, _obs: list[str]) -> list[distill.RawCandidate]:
        return [
            {
                "kind": "node",
                "type": "pattern",
                "statement": "The user does not eat lunch when work is hectic.",
                "quotes": [{"text": "Work got hectic so I did not eat lunch."}],
            }
        ]

    async def _quota_complete(*_args: object, **_kwargs: object) -> str:
        raise ProviderQuotaOrAuthError(402)

    monkeypatch.setattr(distill, "complete", _quota_complete)
    monkeypatch.setenv("THERAPY_DISTILL_RESOLVE_CLAIMS", "1")

    with pytest.raises(ProviderQuotaOrAuthError) as exc_info:
        asyncio.run(distill.distill_session(model, turns, "s-quota", extractor=_extractor))
    assert exc_info.value.status == 402

    # Must NOT have forked a duplicate sibling node!
    assert len(model.nodes()) == 1
    # Must NOT have marked the distillation run as failed (so retries don't burn attempt_count).
    with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
        row = db.execute(
            "SELECT state, attempt_count FROM distillation_runs WHERE session_id = ?",
            ("s-quota",),
        ).fetchone()
    assert row is not None
    assert row["state"] == "running"
    assert row["attempt_count"] == 1

    # Retrying after another quota outage keeps attempt_count == 1 (never burns budget).
    with pytest.raises(ProviderQuotaOrAuthError):
        asyncio.run(distill.distill_session(model, turns, "s-quota", extractor=_extractor))
    with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
        row2 = db.execute(
            "SELECT state, attempt_count FROM distillation_runs WHERE session_id = ?",
            ("s-quota",),
        ).fetchone()
    assert row2 is not None
    assert row2["state"] == "running"
    assert row2["attempt_count"] == 1


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: ProviderQuotaOrAuthError(402),
        lambda: InferenceRouteUnavailable("credential_unavailable"),
    ],
)
def test_finalizer_does_not_burn_retry_attempts_on_quota_or_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_factory: object,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "en", "I worked too hard all week and feel exhausted.")

    async def _raise_unavailable(*_args: object, **_kwargs: object) -> str:
        assert callable(exc_factory)
        raise exc_factory()  # type: ignore[misc]

    monkeypatch.setattr(summarizer, "complete", _raise_unavailable)
    monkeypatch.setattr(distill, "complete", _raise_unavailable)

    # Simulate 4 separate finalization / catch-up passes during a quota outage.
    for _ in range(4):
        owner = finalizer.live.claim(sid)
        try:
            asyncio.run(
                finalizer._finalize_under_one_lease(  # pyright: ignore[reportPrivateUsage]
                    sid,
                    store=store,
                    user_model=model,
                    owner=owner,
                    test_mode=False,
                    is_hosted=lambda _s: False,
                )
            )
        finally:
            finalizer.live.release(sid, owner)
        states = store.artifact_states(sid)
        for art in ("summary", "distill", "recap"):
            assert states[art]["status"] == "failed"
            assert states[art]["attempts"] == 0
        # Session remains eligible for retry even after 4 outage passes!
        assert sid in store.sessions_needing_artifact_retry(
            extractor_version=distill.EXTRACTOR_VERSION
        )
