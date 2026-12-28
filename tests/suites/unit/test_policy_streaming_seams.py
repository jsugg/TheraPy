"""Unit tests for policy streaming seams, dispatch updates, and stream_policy_reply."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from typing import Literal, cast

import httpx
import pytest

from therapy import extensions
from therapy.dialogue.dispatch import (
    ProviderNotAdmitted,
    ReplyDispatch,
    ReplyDispatchRefresh,
    abort_draft_prefix,
    invoke_dispatch_refresh,
    qualified_reply_outcome,
    qualify_reply_prefix,
    reply_dispatch_scope,
    resolve_reply_dispatch,
)
from therapy.dialogue.llm_transport import llm_request_scope
from therapy.dialogue.policy_completion import (
    ProviderRequestFailed,
    check_completion_policy,
    stream_complete_with_metadata,
)
from therapy.dialogue.responder import complete_policy_reply, stream_policy_reply
from therapy.extensions import (
    CapturePolicy,
    Extension,
    LLMRoute,
    LLMUsageReport,
    ProviderIdentity,
    ReplyDraft,
    ReplyPolicyContext,
    ReplyPolicyOverride,
    ReplyQualification,
    TTSUsageReport,
    WorkerPolicy,
)

pytestmark = pytest.mark.unit


def _context(
    *,
    attempt: Literal[1, 2] = 1,
    continuation_prefix: str | None = None,
) -> ReplyPolicyContext:
    return ReplyPolicyContext(
        account_id="acct-1",
        session_id="sess-1",
        locale="en",
        country=None,
        style="standard",
        style_user_set=False,
        user_text="Can we slow down?",
        capture_mode="manual",
        attempt=attempt,
        continuation_prefix=continuation_prefix,
    )


class _ChunkedByteStream(httpx.AsyncByteStream):
    """Stream SSE chunks asynchronously with optional per-chunk barriers."""

    def __init__(
        self,
        chunks: list[tuple[bytes, asyncio.Event | None]],
        *,
        on_chunk_yielded: list[int] | None = None,
    ) -> None:
        self._chunks = chunks
        self._on_chunk_yielded = on_chunk_yielded
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, (chunk, gate) in enumerate(self._chunks):
            if gate is not None:
                await gate.wait()
            if self._on_chunk_yielded is not None:
                self._on_chunk_yielded.append(idx)
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def _sse_data(payload: object) -> bytes:
    if isinstance(payload, str):
        return f"data: {payload}\n\n".encode()
    return f"data: {json.dumps(payload)}\n\n".encode()


def _anthropic_sse(events: list[dict[str, object]]) -> bytes:
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Extension contract defaults & kw-only fields
# ---------------------------------------------------------------------------


def test_extension_contract_defaults_are_fail_closed() -> None:
    ctx = ReplyPolicyContext("acct", "sess", "en", None, "standard", False)
    assert ctx.attempt == 1
    assert ctx.continuation_prefix is None

    ctx2 = replace(ctx, attempt=2, continuation_prefix="First sentence.")
    assert ctx2.attempt == 2
    assert ctx2.continuation_prefix == "First sentence."

    override = ReplyPolicyOverride()
    assert override.direct_reply is None
    assert override.requires_draft_qualification is True
    assert override.egress_gate_mode == "whole"
    assert override.allow_speculative_tts is False

    report = TTSUsageReport(
        account_id="acct",
        attempt_id="att-1",
        provider="elevenlabs",
        model="m1",
        credential_ref="ref-1",
        route_id="r-1",
        route_stamp="stamp-1",
        characters=42,
    )
    assert report.disposition == "delivered"

    spec_report = replace(report, disposition="speculative_discarded")
    assert spec_report.disposition == "speculative_discarded"

    policy = WorkerPolicy(
        abort_draft_prefix=lambda _ctx, text: "STOP" in text,
        qualify_reply_prefix=lambda draft: "BAD" not in draft.text,
    )
    ext = Extension(
        abort_draft_prefix=policy.abort_draft_prefix,
        qualify_reply_prefix=policy.qualify_reply_prefix,
    )
    assert ext.abort_draft_prefix is policy.abort_draft_prefix
    assert ext.qualify_reply_prefix is policy.qualify_reply_prefix


# ---------------------------------------------------------------------------
# 2. resolve_reply_dispatch multi-hook & fail-closed normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("legacy", [False, True])
def test_resolve_reply_dispatch_forces_qualification_and_whole_when_hooks_disagree(
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
) -> None:
    async def second_qualifier(_draft: ReplyDraft) -> bool:
        return True

    primary = WorkerPolicy(
        reply_policy=lambda _ctx: ReplyPolicyOverride(
            requires_draft_qualification=not legacy,
            allow_speculative_tts=legacy,
            allow_s1_speculative_tts=True,
            allow_s2_speculative_tts=True,
            egress_gate_mode="prefix_g2" if legacy else "whole",
        ),
    )
    unoverridden = WorkerPolicy(qualify_reply=second_qualifier)
    monkeypatch.setattr(extensions, "worker_policies", lambda: (primary, unoverridden))

    dispatch = resolve_reply_dispatch(_context())
    assert dispatch is not None
    assert dispatch.override.requires_draft_qualification is True
    assert dispatch.override.allow_speculative_tts is False
    assert dispatch.override.allow_s1_speculative_tts is False
    assert dispatch.override.allow_s2_speculative_tts is False
    assert dispatch.override.egress_gate_mode == "whole"


@pytest.mark.parametrize("legacy", [False, True])
def test_resolve_reply_dispatch_disables_speculation_and_prefix_g2_on_direct_reply(
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
) -> None:
    async def qualify(_draft: ReplyDraft) -> bool:
        return True

    policy = WorkerPolicy(
        reply_policy=lambda _ctx: ReplyPolicyOverride(
            direct_reply="Deterministic response.",
            allow_speculative_tts=legacy,
            allow_s1_speculative_tts=True,
            allow_s2_speculative_tts=True,
            egress_gate_mode="prefix_g2" if legacy else "whole",
        ),
        qualify_reply=qualify,
        qualify_reply_prefix=qualify,
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: (policy,))

    dispatch = resolve_reply_dispatch(_context())
    assert dispatch is not None
    assert dispatch.override.direct_reply == "Deterministic response."
    assert dispatch.override.allow_speculative_tts is False
    assert dispatch.override.allow_s1_speculative_tts is False
    assert dispatch.override.allow_s2_speculative_tts is False
    assert dispatch.override.egress_gate_mode == "whole"


def test_resolve_reply_dispatch_requires_prefix_qualifier_for_prefix_g2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def qualify(_draft: ReplyDraft) -> bool:
        return True

    without_prefix = WorkerPolicy(
        reply_policy=lambda _ctx: ReplyPolicyOverride(
            allow_speculative_tts=True,
            egress_gate_mode="prefix_g2",
        ),
        qualify_reply=qualify,
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: (without_prefix,))
    dispatch_whole = resolve_reply_dispatch(_context())
    assert dispatch_whole is not None
    assert dispatch_whole.override.egress_gate_mode == "whole"
    assert dispatch_whole.override.allow_speculative_tts is True

    with_prefix = WorkerPolicy(
        reply_policy=lambda _ctx: ReplyPolicyOverride(
            allow_speculative_tts=True,
            egress_gate_mode="prefix_g2",
        ),
        qualify_reply=qualify,
        qualify_reply_prefix=lambda draft: bool(draft.text.strip()),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: (with_prefix,))
    dispatch_g2 = resolve_reply_dispatch(_context())
    assert dispatch_g2 is not None
    assert dispatch_g2.override.egress_gate_mode == "prefix_g2"
    assert dispatch_g2.override.allow_speculative_tts is True


def test_dispatch_prefix_helpers_handle_sync_and_async_hooks() -> None:
    async def async_prefix(draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(approved="OK" in draft.text, safety_action="SAFE" in draft.text)

    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(egress_gate_mode="prefix_g2"),
        (
            WorkerPolicy(
                abort_draft_prefix=lambda _ctx, text: "ABORT_TOKEN" in text,
                qualify_reply_prefix=lambda draft: "BLOCK" not in draft.text,
            ),
            WorkerPolicy(qualify_reply_prefix=async_prefix),
        ),
    )
    assert abort_draft_prefix(dispatch, "fine text") is False
    assert abort_draft_prefix(dispatch, "has ABORT_TOKEN here") is True

    approved = asyncio.run(qualify_reply_prefix(dispatch, "OK SAFE prefix.", "tok-1", 1))
    assert approved == ReplyQualification(True, safety_action=True)

    rejected = asyncio.run(qualify_reply_prefix(dispatch, "OK BLOCK prefix.", "tok-2", 1))
    assert rejected.approved is False


# ---------------------------------------------------------------------------
# 3. qualified_reply_outcome: direct_reply & attempt=2 refresh
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("verdict", "expected_text", "expected_safety"),
    [
        (ReplyQualification(True, safety_action=True), "Precomputed guidance.", True),
        (ReplyQualification(False, replacement="Replaced guidance.", safety_action=True), "Replaced guidance.", True),
        (ReplyQualification(False), "Safe fallback.", False),
    ],
)
def test_direct_reply_skips_llm_and_still_qualifies(
    verdict: ReplyQualification,
    expected_text: str,
    expected_safety: bool,
) -> None:
    llm_calls = 0
    qualified_drafts: list[ReplyDraft] = []

    async def generate(_dispatch: ReplyDispatch) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return "LLM should never be called."

    async def qualify(draft: ReplyDraft) -> ReplyQualification:
        qualified_drafts.append(draft)
        return verdict

    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            direct_reply="Precomputed guidance.",
            requires_draft_qualification=True,
            fallback_reply="Safe fallback.",
        ),
        (WorkerPolicy(qualify_reply=qualify),),
    )

    async def run() -> tuple[str, bool]:
        deadline = asyncio.get_running_loop().time() + 5.0
        outcome = await qualified_reply_outcome(
            dispatch, generate, lambda: dispatch, deadline=deadline
        )
        return outcome.text, outcome.safety_action

    text, safety_action = asyncio.run(run())
    assert llm_calls == 0
    assert len(qualified_drafts) == 1
    assert qualified_drafts[0].text == "Precomputed guidance."
    assert text == expected_text
    assert safety_action is expected_safety


def test_direct_reply_without_qualification_skips_llm_and_qualifier() -> None:
    llm_calls = 0
    qualify_calls = 0

    async def generate(_dispatch: ReplyDispatch) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return "LLM output."

    async def qualify(_draft: ReplyDraft) -> bool:
        nonlocal qualify_calls
        qualify_calls += 1
        return False

    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            direct_reply="Direct unverified copy.",
            requires_draft_qualification=False,
        ),
        (WorkerPolicy(qualify_reply=qualify),),
    )

    async def run() -> str:
        deadline = asyncio.get_running_loop().time() + 5.0
        outcome = await qualified_reply_outcome(
            dispatch, generate, lambda: dispatch, deadline=deadline
        )
        return outcome.text

    assert asyncio.run(run()) == "Direct unverified copy."
    assert llm_calls == 0
    assert qualify_calls == 0


def test_qualified_reply_outcome_passes_attempt_2_to_refresh() -> None:
    seen_refresh_attempts: list[int] = []
    seen_generate_attempts: list[int] = []

    async def qualify(draft: ReplyDraft) -> bool:
        return draft.attempt == 2 and draft.context.attempt == 2

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        return ReplyDispatch(
            _context(attempt=attempt),
            ReplyPolicyOverride(
                extra_prompt_sections=("retry-clean",) if attempt == 2 else ("initial",),
            ),
            (WorkerPolicy(qualify_reply=qualify),),
        )

    async def refresh(attempt: Literal[1, 2]) -> ReplyDispatch:
        seen_refresh_attempts.append(attempt)
        return make_dispatch(attempt)

    async def generate(effective: ReplyDispatch) -> str:
        seen_generate_attempts.append(effective.context.attempt)
        return f"Draft from attempt {effective.context.attempt}."

    async def run() -> str:
        deadline = asyncio.get_running_loop().time() + 5.0
        outcome = await qualified_reply_outcome(
            make_dispatch(1), generate, refresh, deadline=deadline
        )
        return outcome.text

    assert asyncio.run(run()) == "Draft from attempt 2."
    assert seen_generate_attempts == [1, 2]
    assert seen_refresh_attempts == [2, 2]


# ---------------------------------------------------------------------------
# 4. OpenRouter ZDR SSE fail-closed verification
# ---------------------------------------------------------------------------


def _openrouter_route(
    *,
    model: str = "maker/model:exact",
    tag: str = "azure",
    provider_name: str | None = None,
) -> LLMRoute:
    return LLMRoute(
        provider="openrouter",
        model=model,
        model_revision=model,
        api_key="or-synthetic-key",
        credential_ref="or-ref",
        credential_generation="gen-1",
        retention_policy="zero_retention",
        provider_tag=tag,
        provider_name=provider_name,
        allow_opaque_failover=False,
        route_id="route-or",
        route_stamp="or:1:gen-1:1",
    )


def _openrouter_dispatch(
    route: LLMRoute,
    *,
    usage_reports: list[LLMUsageReport] | None = None,
) -> ReplyDispatch:
    def admit(_ctx: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        return (
            identity.gateway_pinned
            and identity.pinned_backend == route.provider_tag
            and identity.resolved_model_revision == route.model_revision
        )

    return ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            capture_policy=CapturePolicy(metadata_only=True, template_id="private"),
            policy_revision="rev-1",
            allow_opaque_failover=False,
        ),
        (
            WorkerPolicy(
                admit_provider=admit,
                record_llm_usage=usage_reports.append if usage_reports is not None else None,
            ),
        ),
    )


def test_openrouter_sse_early_confirmation_streams_live_before_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route()
    usage_reports: list[LLMUsageReport] = []
    dispatch = _openrouter_dispatch(route, usage_reports=usage_reports)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    sent_requests: list[httpx.Request] = []
    created_streams: list[_ChunkedByteStream] = []
    release_chunk_2 = asyncio.Event()

    async def handle(
        _transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        sent_requests.append(request)
        stream = _ChunkedByteStream(
            [
                (b": OPENROUTER PROCESSING\n\n", None),
                (
                    _sse_data(
                        {
                            "id": "gen-100",
                            "model": "maker/model:exact",
                            "provider": "Azure",
                            "choices": [{"delta": {"content": "Hello "}}],
                        }
                    ),
                    None,
                ),
                (
                    _sse_data(
                        {
                            "id": "gen-100",
                            "choices": [{"delta": {"content": "world."}}],
                            "usage": {
                                "prompt_tokens": 20,
                                "completion_tokens": 5,
                                "cost": 0.0012,
                            },
                        }
                    ),
                    release_chunk_2,
                ),
                (_sse_data("[DONE]"), None),
            ]
        )
        created_streams.append(stream)
        return httpx.Response(
            200, stream=stream, headers={"content-type": "text/event-stream"}
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    received: list[str] = []

    async def run() -> None:
        with (
            reply_dispatch_scope(dispatch),
            llm_request_scope("acct-1", "chat"),
        ):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                received.append(delta)
                if len(received) == 1:
                    # First delta arrived while chunk 2 is still gated!
                    assert not release_chunk_2.is_set()
                    release_chunk_2.set()

    asyncio.run(run())
    assert received == ["Hello ", "world."]
    assert len(created_streams) == 1
    assert created_streams[0].closed is True
    [req] = sent_requests
    body = json.loads(req.content)
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["usage"] == {"include": True}
    assert body["provider"] == {
        "only": ["azure"],
        "order": ["azure"],
        "allow_fallbacks": False,
        "require_parameters": True,
        "data_collection": "deny",
        "zdr": True,
    }
    assert "models" not in body
    assert "route" not in body
    assert req.headers.get("x-openrouter-metadata") == "enabled"
    assert len(usage_reports) == 1
    assert usage_reports[0].input_tokens == 20
    assert usage_reports[0].output_tokens == 5
    assert usage_reports[0].reported_cost_usd is not None
    assert abs(usage_reports[0].reported_cost_usd - 0.0012) < 1e-9


def test_openrouter_sse_late_confirmation_buffers_until_metadata_chunk_then_flushes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route(tag="amazon-bedrock/global")
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    yielded_source_chunks: list[int] = []

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        stream = _ChunkedByteStream(
            [
                (
                    _sse_data(
                        {
                            "id": "gen-200",
                            "model": "maker/model:exact",
                            "choices": [{"delta": {"content": "Part one. "}}],
                        }
                    ),
                    None,
                ),
                (
                    _sse_data(
                        {
                            "id": "gen-200",
                            "choices": [{"delta": {"content": "Part two."}}],
                        }
                    ),
                    None,
                ),
                (
                    _sse_data(
                        {
                            "id": "gen-200",
                            "choices": [],
                            "openrouter_metadata": {
                                "selected": {
                                    "model": "maker/model:exact",
                                    "provider": "Amazon Bedrock",
                                },
                                "attempts": [
                                    {
                                        "model": "maker/model:exact",
                                        "provider": "Amazon Bedrock",
                                        "status": "succeeded",
                                    }
                                ],
                            },
                        }
                    ),
                    None,
                ),
                (_sse_data("[DONE]"), None),
            ],
            on_chunk_yielded=yielded_source_chunks,
        )
        return httpx.Response(
            200, stream=stream, headers={"content-type": "text/event-stream"}
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    observed_source_count_at_first_yield: list[int] = []
    received: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                if not received:
                    observed_source_count_at_first_yield.append(len(yielded_source_chunks))
                received.append(delta)

    asyncio.run(run())
    assert received == ["Part one. ", "Part two."]
    # Chunks 0, 1, and 2 (final metadata chunk) were all read BEFORE first yield!
    assert observed_source_count_at_first_yield == [3]


@pytest.mark.parametrize(
    ("case", "chunks", "expected_exc"),
    [
        (
            "missing_provider",
            [
                _sse_data({"id": "g1", "model": "maker/model:exact", "choices": [{"delta": {"content": "secret"}}]}),
                _sse_data("[DONE]"),
            ],
            ProviderNotAdmitted,
        ),
        (
            "missing_model",
            [
                _sse_data({"id": "g1", "provider": "Azure", "choices": [{"delta": {"content": "secret"}}]}),
                _sse_data("[DONE]"),
            ],
            ProviderNotAdmitted,
        ),
        (
            "requested_only_metadata_insufficient",
            [
                _sse_data({"id": "g1", "model": "maker/model:exact", "choices": [{"delta": {"content": "secret"}}]}),
                _sse_data(
                    {
                        "id": "g1",
                        "choices": [],
                        "openrouter_metadata": {
                            "requested": "maker/model:exact",
                            "summary": "Azure",
                            "candidates": [{"provider": "Azure"}],
                        },
                    }
                ),
                _sse_data("[DONE]"),
            ],
            ProviderNotAdmitted,
        ),
        (
            "conflicting_attempt_in_metadata",
            [
                _sse_data({"id": "g1", "model": "maker/model:exact", "choices": [{"delta": {"content": "secret"}}]}),
                _sse_data(
                    {
                        "id": "g1",
                        "choices": [],
                        "openrouter_metadata": {
                            "selected": {"model": "maker/model:exact", "provider": "Azure"},
                            "attempts": [
                                {"model": "maker/model:exact", "provider": "OtherBackend", "status": "failed"},
                                {"model": "maker/model:exact", "provider": "Azure", "status": "succeeded"},
                            ],
                        },
                    }
                ),
                _sse_data("[DONE]"),
            ],
            ProviderNotAdmitted,
        ),
        (
            "mismatched_model",
            [
                _sse_data({"id": "g1", "model": "other/model", "provider": "Azure", "choices": [{"delta": {"content": "bad"}}]}),
                _sse_data("[DONE]"),
            ],
            ProviderNotAdmitted,
        ),
        (
            "mismatched_provider",
            [
                _sse_data({"id": "g1", "model": "maker/model:exact", "provider": "WrongBackend", "choices": [{"delta": {"content": "bad"}}]}),
                _sse_data("[DONE]"),
            ],
            ProviderNotAdmitted,
        ),
        (
            "generation_id_switch",
            [
                _sse_data({"id": "g1", "model": "maker/model:exact", "choices": [{"delta": {"content": "part1"}}]}),
                _sse_data({"id": "g2", "model": "maker/model:exact", "provider": "Azure", "choices": [{"delta": {"content": "part2"}}]}),
                _sse_data("[DONE]"),
            ],
            ProviderNotAdmitted,
        ),
        (
            "error_chunk",
            [
                _sse_data({"id": "g1", "model": "maker/model:exact", "choices": [{"delta": {"content": "part1"}}]}),
                _sse_data({"error": {"code": 502, "message": "upstream failure"}}),
            ],
            ProviderRequestFailed,
        ),
    ],
)
def test_openrouter_sse_fails_closed_with_zero_unconfirmed_deltas(
    case: str,
    chunks: list[bytes],
    expected_exc: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del case
    route = _openrouter_route()
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(chunk, None) for chunk in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    with pytest.raises(expected_exc):
        asyncio.run(run())
    assert emitted == []


def test_openrouter_sse_aborts_on_midstream_provider_drift_before_bad_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route()
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        chunks = [
            _sse_data({"id": "g1", "model": "maker/model:exact", "provider": "Azure", "choices": [{"delta": {"content": "good "}}]}),
            _sse_data({"id": "g1", "model": "maker/model:exact", "provider": "Other", "choices": [{"delta": {"content": "bad"}}]}),
            _sse_data("[DONE]"),
        ]
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(run())
    assert emitted == ["good "]


def test_openrouter_sse_enforces_unconfirmed_buffer_byte_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route()
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    endpoint = "https://openrouter.ai/api/v1/chat/completions"

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        chunks = [
            _sse_data({"id": "g1", "model": "maker/model:exact", "choices": [{"delta": {"content": "x" * 64}}]}),
            _sse_data({"id": "g1", "model": "maker/model:exact", "provider": "Azure", "choices": [{"delta": {"content": "y"}}]}),
            _sse_data("[DONE]"),
        ]
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            check_completion_policy(endpoint, route, api_key=route.api_key)
            async for delta in stream_complete_with_metadata(
                endpoint,
                {"messages": [{"role": "user", "content": "Hi"}]},
                headers={"Authorization": f"Bearer {route.api_key}"},
                route=route,
                max_unconfirmed_bytes=32,
            ):
                emitted.append(delta)

    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(run())
    assert emitted == []


def test_non_pinned_route_streams_without_provider_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = LLMRoute(
        provider="openai_compatible",
        model="compat-model",
        model_revision="compat-model",
        api_key="compat-key",
        base_url="https://compat.invalid/v1",
        credential_ref="compat-ref",
        credential_generation="g1",
        retention_policy="zero_retention",
    )
    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            capture_policy=CapturePolicy(metadata_only=True, template_id="compat"),
            policy_revision="r1",
        ),
        (
            WorkerPolicy(
                admit_provider=lambda _ctx, ident: ident.endpoint == "https://compat.invalid/v1/chat/completions",
            ),
        ),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        chunks = [
            _sse_data({"id": "c1", "model": "compat-model", "choices": [{"delta": {"content": "Hi "}}]}),
            _sse_data({"id": "c1", "choices": [{"delta": {"content": "there."}}]}),
            _sse_data("[DONE]"),
        ]
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hello"}], route
            ):
                emitted.append(delta)

    asyncio.run(run())
    assert emitted == ["Hi ", "there."]


# ---------------------------------------------------------------------------
# 5. Anthropic direct SSE & effort: "low" parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("thinking_mode", "expect_effort_low"),
    [("default", True), ("off", True), ("adaptive", False)],
)
def test_anthropic_complete_and_stream_policy_reply_set_effort_low_parity(
    thinking_mode: Literal["default", "off", "adaptive"],
    expect_effort_low: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "claude-opus-5-5"
    route = LLMRoute(
        provider="anthropic",
        model=model,
        model_revision=model,
        api_key="ant-key",
        base_url="https://anthropic.invalid",
        credential_ref="ant-ref",
        credential_generation="g1",
        retention_policy="zero_retention",
        thinking_mode=thinking_mode,
    )
    usage_reports: list[LLMUsageReport] = []
    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            capture_policy=CapturePolicy(metadata_only=True, template_id="ant"),
            policy_revision="r1",
        ),
        (
            WorkerPolicy(
                admit_provider=lambda _ctx, ident: ident.resolved_model_revision == model,
                record_llm_usage=usage_reports.append,
            ),
        ),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    sent_bodies: list[dict[str, object]] = []

    async def handle(
        _transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        body = json.loads(request.content)
        sent_bodies.append(body)
        if body.get("stream"):
            sse = _anthropic_sse(
                [
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "model": model,
                            "content": [],
                            "usage": {
                                "input_tokens": 30,
                                "cache_creation_input_tokens": 4,
                                "cache_read_input_tokens": 6,
                                "output_tokens": 0,
                            },
                        },
                    },
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "thinking_delta", "thinking": "private chain"},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "signature_delta", "signature": "sig-123"},
                    },
                    {"type": "content_block_stop", "index": 0},
                    {
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": {"type": "text", "text": ""},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {"type": "text_delta", "text": "Calm "},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {"type": "text_delta", "text": "reply."},
                    },
                    {"type": "content_block_stop", "index": 1},
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 12},
                    },
                    {"type": "message_stop"},
                ]
            )
            return httpx.Response(
                200,
                stream=_ChunkedByteStream([(sse, None)]),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "model": model,
                "content": [{"type": "text", "text": "Calm reply."}],
                "usage": {"input_tokens": 30, "output_tokens": 12},
            },
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    streamed: list[str] = []

    async def run() -> str:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            completed = await complete_policy_reply(
                lambda: [
                    {"role": "system", "content": "Be calm."},
                    {"role": "user", "content": "Hello"},
                ],
                route,
            )
            async for delta in stream_policy_reply(
                lambda: [
                    {"role": "system", "content": "Be calm."},
                    {"role": "user", "content": "Hello"},
                ],
                route,
            ):
                streamed.append(delta)
            return completed

    assert asyncio.run(run()) == "Calm reply."
    assert streamed == ["Calm ", "reply."]
    assert len(sent_bodies) == 2
    for body in sent_bodies:
        assert body["thinking"] == {"type": "adaptive"}
        if expect_effort_low:
            assert body.get("output_config") == {"effort": "low"}
        else:
            assert "output_config" not in body
    assert sent_bodies[1]["stream"] is True
    # Usage recorded from message_start + message_delta on streaming call
    stream_usage = usage_reports[-1]
    assert stream_usage.input_tokens == 30
    assert stream_usage.output_tokens == 12
    assert stream_usage.cache_creation_tokens == 4
    assert stream_usage.cache_read_tokens == 6


@pytest.mark.parametrize(
    ("case", "events", "expected_exc"),
    [
        (
            "wrong_model_in_message_start",
            [
                {"type": "message_start", "message": {"id": "m1", "model": "claude-other"}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "no"}},
                {"type": "message_stop"},
            ],
            ProviderNotAdmitted,
        ),
        (
            "delta_before_message_start",
            [
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "no"}},
                {"type": "message_stop"},
            ],
            ProviderNotAdmitted,
        ),
        (
            "truncated_without_message_stop",
            [
                {"type": "message_start", "message": {"id": "m1", "model": "claude-opus-5-5"}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}},
            ],
            ProviderRequestFailed,
        ),
        (
            "error_event",
            [
                {"type": "message_start", "message": {"id": "m1", "model": "claude-opus-5-5"}},
                {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
            ],
            ProviderRequestFailed,
        ),
    ],
)
def test_anthropic_sse_fails_closed_on_model_mismatch_or_truncation(
    case: str,
    events: list[dict[str, object]],
    expected_exc: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "claude-opus-5-5"
    route = LLMRoute(
        provider="anthropic",
        model=model,
        model_revision=model,
        api_key="ant-key",
        base_url="https://anthropic.invalid",
        credential_ref="ant-ref",
        credential_generation="g1",
        retention_policy="zero_retention",
    )
    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            capture_policy=CapturePolicy(metadata_only=True, template_id="ant"),
            policy_revision="r1",
        ),
        (WorkerPolicy(admit_provider=lambda _ctx, ident: ident.resolved_model_revision == model),),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(_anthropic_sse(events), None)]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hello"}], route
            ):
                emitted.append(delta)

    with pytest.raises(expected_exc):
        asyncio.run(run())
    if case in ("wrong_model_in_message_start", "delta_before_message_start"):
        assert emitted == []


def test_stream_policy_reply_blocks_revoked_route_before_http_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.extensions import InferenceRouteUnavailable

    route = _openrouter_route()
    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            capture_policy=CapturePolicy(metadata_only=True, template_id="private"),
            policy_revision="rev-1",
            allow_opaque_failover=False,
        ),
        (
            WorkerPolicy(
                admit_provider=lambda _ctx, _ident: True,
                is_route_current=lambda _acct, _slot, _stamp: False,
            ),
        ),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    sent: list[httpx.Request] = []

    async def handle(
        _transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, text="data: [DONE]\n\n")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for _delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                pass

    with pytest.raises(InferenceRouteUnavailable, match="route_revoked"):
        asyncio.run(run())
    assert sent == []


# ---------------------------------------------------------------------------
# 6. Prompt aclose, live OpenRouter metadata, Anthropic ordering, direct reply
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_stream_policy_reply_aclose_closes_http_response_promptly(
    provider: Literal["openrouter", "anthropic"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_streams: list[_ChunkedByteStream] = []
    block_chunk_2 = asyncio.Event()

    if provider == "openrouter":
        route = _openrouter_route()
        dispatch = _openrouter_dispatch(route)
        first_chunk = _sse_data(
            {
                "id": "gen-close-1",
                "model": "maker/model:exact",
                "provider": "Azure",
                "choices": [{"delta": {"content": "First "}}],
            }
        )
        second_chunk = _sse_data("[DONE]")
    else:
        model = "claude-opus-5-5"
        route = LLMRoute(
            provider="anthropic",
            model=model,
            model_revision=model,
            api_key="ant-key",
            base_url="https://anthropic.invalid",
            credential_ref="ant-ref",
            credential_generation="g1",
            retention_policy="zero_retention",
        )
        dispatch = ReplyDispatch(
            _context(),
            ReplyPolicyOverride(
                capture_policy=CapturePolicy(metadata_only=True, template_id="ant"),
                policy_revision="r1",
            ),
            (WorkerPolicy(admit_provider=lambda _ctx, ident: ident.resolved_model_revision == model),),
        )
        first_chunk = _anthropic_sse(
            [
                {"type": "message_start", "message": {"id": "m1", "model": model}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "First "}},
            ]
        )
        second_chunk = _anthropic_sse([{"type": "message_stop"}])

    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        stream = _ChunkedByteStream([(first_chunk, None), (second_chunk, block_chunk_2)])
        created_streams.append(stream)
        return httpx.Response(
            200, stream=stream, headers={"content-type": "text/event-stream"}
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            gen = stream_policy_reply(lambda: [{"role": "user", "content": "Hi"}], route)
            first = await anext(gen)
            assert first == "First "
            assert len(created_streams) == 1
            assert created_streams[0].closed is False
            await gen.aclose()
            assert created_streams[0].closed is True

    asyncio.run(run())


def test_openrouter_sse_accepts_exact_live_selected_endpoint_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route(
        model="anthropic/claude-haiku-4.5",
        tag="amazon-bedrock/global",
        provider_name="Amazon Bedrock",
    )
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    chunks = [
        _sse_data(
            {
                "id": "gen-live-1",
                "model": "anthropic/claude-haiku-4.5",
                "provider": "Amazon Bedrock",
                "choices": [{"delta": {"content": "Hello live."}}],
            }
        ),
        _sse_data(
            {
                "id": "gen-live-1",
                "openrouter_metadata": {
                    "requested": "anthropic/claude-haiku-4.5",
                    "attempt": 1,
                    "endpoints": {
                        "available": [
                            {
                                "provider": "Anthropic",
                                "model": "anthropic/claude-4.5-haiku-20251001",
                                "selected": False,
                            },
                            {
                                "provider": "Amazon Bedrock",
                                "model": "anthropic/claude-4.5-haiku-20251001",
                                "selected": True,
                            },
                        ]
                    },
                }
            }
        ),
        _sse_data("[DONE]"),
    ]

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    received: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                received.append(delta)

    asyncio.run(run())
    assert received == ["Hello live."]


def test_openrouter_sse_confirms_provider_from_selected_endpoint_when_top_level_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route(
        model="anthropic/claude-haiku-4.5",
        tag="amazon-bedrock/global",
        provider_name="Amazon Bedrock",
    )
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    yielded_indices: list[int] = []

    chunks = [
        _sse_data(
            {
                "id": "gen-live-2",
                "model": "anthropic/claude-haiku-4.5",
                "choices": [{"delta": {"content": "Buffered hello."}}],
            }
        ),
        _sse_data(
            {
                "id": "gen-live-2",
                "openrouter_metadata": {
                    "requested": "anthropic/claude-haiku-4.5",
                    "attempt": 1,
                    "endpoints": {
                        "available": [
                            {
                                "provider": "Amazon Bedrock",
                                "model": "anthropic/claude-4.5-haiku-20251001",
                                "selected": True,
                            }
                        ]
                    },
                }
            }
        ),
        _sse_data("[DONE]"),
    ]

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks], on_chunk_yielded=yielded_indices),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    received: list[str] = []
    source_count_at_first_yield: list[int] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                if not received:
                    source_count_at_first_yield.append(len(yielded_indices))
                received.append(delta)

    asyncio.run(run())
    assert received == ["Buffered hello."]
    assert source_count_at_first_yield == [2]


@pytest.mark.parametrize(
    ("case", "chunks", "expect_zero_deltas"),
    [
        (
            "selected_provider_mismatch",
            [
                _sse_data(
                    {
                        "id": "gen-bad-1",
                        "model": "anthropic/claude-haiku-4.5",
                        "provider": "Amazon Bedrock",
                        "choices": [{"delta": {"content": "Hi"}}],
                    }
                ),
                _sse_data(
                    {
                        "id": "gen-bad-1",
                        "openrouter_metadata": {
                            "requested": "anthropic/claude-haiku-4.5",
                            "attempt": 1,
                            "endpoints": {
                                "available": [
                                    {
                                        "provider": "Google Vertex",
                                        "model": "anthropic/claude-4.5-haiku-20251001",
                                        "selected": True,
                                    }
                                ]
                            },
                        }
                    }
                ),
                _sse_data("[DONE]"),
            ],
            False,
        ),
        (
            "conflicting_multiple_selected_providers",
            [
                _sse_data(
                    {
                        "id": "gen-bad-2",
                        "model": "anthropic/claude-haiku-4.5",
                        "provider": "Amazon Bedrock",
                        "choices": [{"delta": {"content": "Hi"}}],
                    }
                ),
                _sse_data(
                    {
                        "id": "gen-bad-2",
                        "openrouter_metadata": {
                            "requested": "anthropic/claude-haiku-4.5",
                            "attempt": 1,
                            "endpoints": {
                                "available": [
                                    {
                                        "provider": "Amazon Bedrock",
                                        "model": "anthropic/claude-4.5-haiku-20251001",
                                        "selected": True,
                                    },
                                    {
                                        "provider": "Anthropic",
                                        "model": "anthropic/claude-4.5-haiku-20251001",
                                        "selected": True,
                                    },
                                ]
                            },
                        }
                    }
                ),
                _sse_data("[DONE]"),
            ],
            False,
        ),
        (
            "unselected_only_cannot_confirm_provider",
            [
                _sse_data(
                    {
                        "id": "gen-bad-3",
                        "model": "anthropic/claude-haiku-4.5",
                        "choices": [{"delta": {"content": "Hi"}}],
                    }
                ),
                _sse_data(
                    {
                        "id": "gen-bad-3",
                        "openrouter_metadata": {
                            "requested": "anthropic/claude-haiku-4.5",
                            "attempt": 1,
                            "endpoints": {
                                "available": [
                                    {
                                        "provider": "Amazon Bedrock",
                                        "model": "anthropic/claude-4.5-haiku-20251001",
                                        "selected": False,
                                    }
                                ]
                            },
                        }
                    }
                ),
                _sse_data("[DONE]"),
            ],
            True,
        ),
        (
            "selected_snapshot_model_cannot_confirm_missing_top_level_model",
            [
                _sse_data(
                    {
                        "id": "gen-bad-4",
                        "choices": [{"delta": {"content": "Hi"}}],
                    }
                ),
                _sse_data(
                    {
                        "id": "gen-bad-4",
                        "openrouter_metadata": {
                            "requested": "anthropic/claude-haiku-4.5",
                            "attempt": 1,
                            "endpoints": {
                                "available": [
                                    {
                                        "provider": "Amazon Bedrock",
                                        "model": "anthropic/claude-4.5-haiku-20251001",
                                        "selected": True,
                                    }
                                ]
                            },
                        }
                    }
                ),
                _sse_data("[DONE]"),
            ],
            True,
        ),
        (
            "selected_model_unrelated_vendor_or_family",
            [
                _sse_data(
                    {
                        "id": "gen-bad-5",
                        "model": "anthropic/claude-haiku-4.5",
                        "provider": "Amazon Bedrock",
                        "choices": [{"delta": {"content": "Hi"}}],
                    }
                ),
                _sse_data(
                    {
                        "id": "gen-bad-5",
                        "openrouter_metadata": {
                            "requested": "anthropic/claude-haiku-4.5",
                            "attempt": 1,
                            "endpoints": {
                                "available": [
                                    {
                                        "provider": "Amazon Bedrock",
                                        "model": "openai/gpt-4o-mini",
                                        "selected": True,
                                    }
                                ]
                            },
                        }
                    }
                ),
                _sse_data("[DONE]"),
            ],
            False,
        ),
        (
            "unexpected_attempt_count",
            [
                _sse_data(
                    {
                        "id": "gen-bad-6",
                        "model": "anthropic/claude-haiku-4.5",
                        "provider": "Amazon Bedrock",
                        "choices": [{"delta": {"content": "Hi"}}],
                    }
                ),
                _sse_data(
                    {
                        "id": "gen-bad-6",
                        "openrouter_metadata": {
                            "requested": "anthropic/claude-haiku-4.5",
                            "attempt": 2,
                            "endpoints": {
                                "available": [
                                    {
                                        "provider": "Amazon Bedrock",
                                        "model": "anthropic/claude-4.5-haiku-20251001",
                                        "selected": True,
                                    }
                                ]
                            },
                        }
                    }
                ),
                _sse_data("[DONE]"),
            ],
            False,
        ),
    ],
)
def test_openrouter_sse_rejects_invalid_selected_endpoint_metadata(
    case: str,
    chunks: list[bytes],
    expect_zero_deltas: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del case
    route = _openrouter_route(
        model="anthropic/claude-haiku-4.5",
        tag="amazon-bedrock/global",
        provider_name="Amazon Bedrock",
    )
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(run())
    if expect_zero_deltas:
        assert emitted == []


def test_anthropic_sse_rejects_message_stop_before_message_start_and_stops_on_message_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "claude-opus-5-5"
    route = LLMRoute(
        provider="anthropic",
        model=model,
        model_revision=model,
        api_key="ant-key",
        base_url="https://anthropic.invalid",
        credential_ref="ant-ref",
        credential_generation="g1",
        retention_policy="zero_retention",
    )
    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            capture_policy=CapturePolicy(metadata_only=True, template_id="ant"),
            policy_revision="r1",
        ),
        (WorkerPolicy(admit_provider=lambda _ctx, ident: ident.resolved_model_revision == model),),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    # 1. message_stop before message_start, followed by text and EOF -> fails closed, zero deltas
    out_of_order = _anthropic_sse(
        [
            {"type": "message_stop"},
            {"type": "message_start", "message": {"id": "m1", "model": model}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "bad"}},
        ]
    )

    async def handle_ooo(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(out_of_order, None)]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_ooo)
    emitted: list[str] = []

    async def run_ooo() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    with pytest.raises(ProviderRequestFailed):
        asyncio.run(run_ooo())
    assert emitted == []

    # 2. message_stop after valid message_start stops and closes immediately, ignoring trailing deltas
    never_set = asyncio.Event()
    post_stop_streams: list[_ChunkedByteStream] = []
    valid_then_trailing = _anthropic_sse(
        [
            {"type": "message_start", "message": {"id": "m2", "model": model}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "message_stop"},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "trailing"}},
        ]
    )

    async def handle_trailing(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        stream = _ChunkedByteStream([(valid_then_trailing, None), (b"", never_set)])
        post_stop_streams.append(stream)
        return httpx.Response(
            200, stream=stream, headers={"content-type": "text/event-stream"}
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_trailing)
    emitted_valid: list[str] = []

    async def run_trailing() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted_valid.append(delta)

    asyncio.run(asyncio.wait_for(run_trailing(), timeout=1.0))
    assert emitted_valid == ["ok"]
    assert len(post_stop_streams) == 1
    assert post_stop_streams[0].closed is True


def test_direct_reply_refresh_verifier_swap_blocks_release() -> None:
    llm_calls = 0

    async def generate(_dispatch: ReplyDispatch) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return "LLM output."

    async def approve(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(True)

    async def reject(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(False, safety_action=True)

    override = ReplyPolicyOverride(
        direct_reply="Precomputed guidance.",
        requires_draft_qualification=True,
        fallback_reply="Safe fallback.",
        policy_revision="rev-1",
    )
    initial = ReplyDispatch(_context(), override, (WorkerPolicy(qualify_reply=approve),))
    refreshed = ReplyDispatch(_context(), override, (WorkerPolicy(qualify_reply=reject),))

    async def run() -> tuple[str, bool]:
        deadline = asyncio.get_running_loop().time() + 5.0
        outcome = await qualified_reply_outcome(
            initial, generate, lambda: refreshed, deadline=deadline
        )
        return outcome.text, outcome.safety_action

    text, safety = asyncio.run(run())
    assert llm_calls == 0
    assert text == "Safe fallback."
    assert safety is True


def test_direct_reply_refresh_removing_direct_reply_falls_back_without_llm() -> None:
    llm_calls = 0

    async def generate(_dispatch: ReplyDispatch) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return "LLM must not run."

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    initial = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            direct_reply="Precomputed guidance.",
            requires_draft_qualification=True,
            fallback_reply="Initial fallback.",
            policy_revision="rev-1",
        ),
        (WorkerPolicy(qualify_reply=approve),),
    )
    dropped = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            direct_reply=None,
            requires_draft_qualification=True,
            fallback_reply="Updated fallback.",
            policy_revision="rev-2",
        ),
        (WorkerPolicy(qualify_reply=approve),),
    )

    async def run() -> str:
        deadline = asyncio.get_running_loop().time() + 5.0
        outcome = await qualified_reply_outcome(
            initial, generate, lambda: dropped, deadline=deadline
        )
        return outcome.text

    assert asyncio.run(run()) == "Updated fallback."
    assert llm_calls == 0


def test_direct_reply_refresh_altering_direct_reply_requalifies_new_candidate() -> None:
    llm_calls = 0
    seen_texts: list[str] = []

    async def generate(_dispatch: ReplyDispatch) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return "LLM must not run."

    async def qualify(draft: ReplyDraft) -> bool:
        seen_texts.append(draft.text)
        return draft.text == "Updated direct."

    initial = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            direct_reply="Initial direct.",
            requires_draft_qualification=True,
            fallback_reply="Fallback.",
            policy_revision="rev-1",
        ),
        (WorkerPolicy(qualify_reply=qualify),),
    )
    altered = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            direct_reply="Updated direct.",
            requires_draft_qualification=True,
            fallback_reply="Fallback.",
            policy_revision="rev-2",
        ),
        (WorkerPolicy(qualify_reply=qualify),),
    )

    async def run() -> str:
        deadline = asyncio.get_running_loop().time() + 5.0
        outcome = await qualified_reply_outcome(
            initial, generate, lambda: altered, deadline=deadline
        )
        return outcome.text

    assert asyncio.run(run()) == "Updated direct."
    assert llm_calls == 0
    assert seen_texts == ["Initial direct.", "Updated direct."]


def test_direct_reply_rejection_preserves_safety_action_on_fallback() -> None:
    async def generate(_dispatch: ReplyDispatch) -> str:
        raise AssertionError("generate must not be called")

    async def reject(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(False, safety_action=True)

    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            direct_reply="Precomputed guidance.",
            requires_draft_qualification=True,
            fallback_reply="Safety fallback.",
        ),
        (WorkerPolicy(qualify_reply=reject),),
    )

    async def run() -> tuple[str, bool]:
        deadline = asyncio.get_running_loop().time() + 5.0
        outcome = await qualified_reply_outcome(
            dispatch, generate, lambda: dispatch, deadline=deadline
        )
        return outcome.text, outcome.safety_action

    assert asyncio.run(run()) == ("Safety fallback.", True)


@pytest.mark.parametrize("legacy", [False, True])
def test_resolve_reply_dispatch_safety_action_and_missing_prefix_verifier_force_whole(
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
) -> None:
    safety_policy = WorkerPolicy(
        reply_policy=lambda _ctx: ReplyPolicyOverride(
            egress_gate_mode="prefix_g2" if legacy else "whole",
            safety_action=True,
            allow_speculative_tts=legacy,
            allow_s1_speculative_tts=True,
            allow_s2_speculative_tts=True,
        ),
        qualify_reply=lambda _d: asyncio.sleep(0, result=True),
        qualify_reply_prefix=lambda _d: True,
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: (safety_policy,))
    safety_dispatch = resolve_reply_dispatch(_context())
    assert safety_dispatch is not None
    assert safety_dispatch.override.egress_gate_mode == "whole"
    assert safety_dispatch.override.allow_speculative_tts is False
    assert safety_dispatch.override.allow_s1_speculative_tts is False
    assert safety_dispatch.override.allow_s2_speculative_tts is False

    no_prefix_policy = WorkerPolicy(
        reply_policy=lambda _ctx: ReplyPolicyOverride(
            egress_gate_mode="prefix_g2",
            requires_draft_qualification=True,
        ),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: (no_prefix_policy,))
    no_prefix_dispatch = resolve_reply_dispatch(_context())
    assert no_prefix_dispatch is not None
    assert no_prefix_dispatch.override.egress_gate_mode == "whole"
    prefix_verdict = asyncio.run(qualify_reply_prefix(no_prefix_dispatch, "Hello.", "tok-1", 1))
    assert prefix_verdict.approved is False


def test_invoke_dispatch_refresh_handles_required_positional_before_kwargs() -> None:
    dispatch = ReplyDispatch(_context(), ReplyPolicyOverride(), ())
    calls: list[tuple[object, dict[str, object]]] = []

    def refresh_pos_kwargs(index: int, **kwargs: object) -> ReplyDispatch:
        calls.append((index, kwargs))
        return dispatch

    def refresh_default_kwargs(index: int = 1, **kwargs: object) -> ReplyDispatch:
        calls.append((index, kwargs))
        return dispatch

    def refresh_only_kwargs(**kwargs: object) -> ReplyDispatch:
        calls.append((None, kwargs))
        return dispatch

    async def run() -> None:
        assert await invoke_dispatch_refresh(cast(ReplyDispatchRefresh, refresh_pos_kwargs), 2) is dispatch
        assert await invoke_dispatch_refresh(cast(ReplyDispatchRefresh, refresh_default_kwargs), 2) is dispatch
        assert await invoke_dispatch_refresh(cast(ReplyDispatchRefresh, refresh_only_kwargs), 2) is dispatch

    asyncio.run(run())
    assert calls == [
        (2, {}),
        (1, {"attempt": 2}),
        (None, {"attempt": 2}),
    ]


def test_invoke_dispatch_refresh_ignores_varargs_named_attempt() -> None:
    dispatch = ReplyDispatch(_context(), ReplyPolicyOverride(), ())
    calls: list[tuple[object, object]] = []

    def refresh_pos_varkw(index: int, **attempt: object) -> ReplyDispatch:
        calls.append((index, attempt))
        return dispatch

    def refresh_default_varkw(index: int = 1, **attempt: object) -> ReplyDispatch:
        calls.append((index, attempt))
        return dispatch

    def refresh_only_varpos(*attempt: object) -> ReplyDispatch:
        calls.append(("varpos", attempt))
        return dispatch

    def refresh_pos_varpos(index: int, *attempt: object) -> ReplyDispatch:
        calls.append((index, attempt))
        return dispatch

    async def run() -> None:
        assert await invoke_dispatch_refresh(cast(ReplyDispatchRefresh, refresh_pos_varkw), 2) is dispatch
        assert await invoke_dispatch_refresh(cast(ReplyDispatchRefresh, refresh_default_varkw), 2) is dispatch
        assert await invoke_dispatch_refresh(cast(ReplyDispatchRefresh, refresh_only_varpos), 2) is dispatch
        assert await invoke_dispatch_refresh(cast(ReplyDispatchRefresh, refresh_pos_varpos), 2) is dispatch

    asyncio.run(run())
    assert calls == [
        (2, {}),
        (1, {"attempt": 2}),
        ("varpos", (2,)),
        (2, ()),
    ]


@pytest.mark.parametrize(
    "case",
    [
        "initial_empty",
        "rev_change_drops_hooks",
        "rev_change_drops_hooks_and_flag",
        "attempt_2_refresh_drops_hooks",
    ],
)
def test_direct_reply_fails_closed_when_initial_or_revision_change_drops_qualifiers(
    case: Literal[
        "initial_empty",
        "rev_change_drops_hooks",
        "rev_change_drops_hooks_and_flag",
        "attempt_2_refresh_drops_hooks",
    ],
) -> None:
    llm_calls = 0

    async def generate(_dispatch: ReplyDispatch) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return "LLM must not run."

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    initial = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            direct_reply="Precomputed guidance.",
            requires_draft_qualification=True,
            fallback_reply="Safe fallback.",
            policy_revision="rev-1",
        ),
        () if case == "initial_empty" else (WorkerPolicy(qualify_reply=approve),),
    )
    refreshed_rev2 = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            direct_reply="Precomputed guidance.",
            requires_draft_qualification=(case != "rev_change_drops_hooks_and_flag"),
            fallback_reply="Safe fallback.",
            policy_revision="rev-2",
        ),
        (
            (WorkerPolicy(qualify_reply=approve),)
            if case == "attempt_2_refresh_drops_hooks"
            else ()
        ),
    )
    dropped_attempt2 = ReplyDispatch(
        _context(attempt=2),
        ReplyPolicyOverride(
            direct_reply="Precomputed guidance.",
            requires_draft_qualification=True,
            fallback_reply="Safe fallback.",
            policy_revision="rev-2",
        ),
        (),
    )

    def refresh(attempt: Literal[1, 2]) -> ReplyDispatch:
        if case == "attempt_2_refresh_drops_hooks" and attempt == 2:
            return dropped_attempt2
        return refreshed_rev2

    async def run() -> str:
        deadline = asyncio.get_running_loop().time() + 5.0
        outcome = await qualified_reply_outcome(initial, generate, refresh, deadline=deadline)
        return outcome.text

    assert asyncio.run(run()) == "Safe fallback."
    assert llm_calls == 0


def test_openrouter_sse_rejects_incompatible_selected_backend_model_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route(
        model="anthropic/claude-opus-4",
        tag="amazon-bedrock/global",
        provider_name="Amazon Bedrock",
    )
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    chunks = [
        _sse_data(
            {
                "id": "gen-opus-mismatch",
                "model": "anthropic/claude-opus-4",
                "choices": [{"delta": {"content": "Must not leak."}}],
            }
        ),
        _sse_data(
            {
                "id": "gen-opus-mismatch",
                "openrouter_metadata": {
                    "requested": "anthropic/claude-opus-4",
                    "attempt": 1,
                    "endpoints": {
                        "available": [
                            {
                                "provider": "Amazon Bedrock",
                                "model": "anthropic/claude-opus-4-5-20251101",
                                "selected": True,
                            }
                        ]
                    },
                }
            }
        ),
        _sse_data("[DONE]"),
    ]

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(run())
    assert emitted == []


@pytest.mark.parametrize(
    ("expected_model", "backend_model", "compatible"),
    [
        ("anthropic/claude-haiku-4.5", "anthropic/claude-4.5-haiku-20251001", True),
        ("anthropic/claude-haiku-4.5", "anthropic/claude-haiku-4-5-20251001", True),
        ("anthropic/claude-haiku-4.5", "us.anthropic.claude-haiku-4-5-20251001-v1:0", True),
        ("anthropic/claude-haiku-4.5", "publishers/anthropic/models/claude-haiku-4-5@20251001", True),
        ("anthropic/claude-opus-4", "anthropic/claude-opus-4-20250514", True),
        ("anthropic/claude-opus-4", "anthropic/claude-4-opus-20250514", True),
        ("anthropic/claude-opus-4", "anthropic.claude-opus-4-20250514-v1:0", True),
        ("openai/gpt-4o", "openai/gpt-4o-2024-11-20", True),
        ("anthropic/claude-opus-4", "anthropic/claude-opus-4-5-20251101", False),
        ("anthropic/claude-opus-4", "anthropic/claude-opus-4-1-20250805", False),
        ("anthropic/claude-opus-4", "us.anthropic.claude-opus-4-5-20251101-v1:0", False),
        ("anthropic/claude-opus-4", "anthropic/claude-sonnet-4-20250514", False),
        ("anthropic/claude-opus-4", "anthropic/claude-opus-4-thinking-20250514", False),
        ("anthropic/claude-haiku-4.5", "anthropic/claude-haiku-4-20251001", False),
        ("anthropic/claude-haiku-4.5", "anthropic/claude-haiku-5-4-20251001", False),
        ("anthropic/claude-haiku-4.5", "anthropic/claude-haiku-4-50-20251001", False),
        ("openai/gpt-4", "openai/gpt-4o-mini", False),
        ("openai/gpt-4.1", "openai/gpt-4.1-mini", False),
        ("anthropic/claude-3-5-sonnet-20241022", "anthropic/claude-3-5-sonnet-20240620", False),
        ("anthropic/claude-haiku-4.5", "Anthropic/claude-4.5-haiku-20251001", True),
        ("anthropic/claude-haiku-4.5", "anthropic-unrelated/claude-4.5-haiku-20251001", False),
        ("meta-llama/llama-3.3-70b-instruct", "meta-llama/llama-3.3-70b-instruct", True),
        ("meta-llama/llama-3.3-70b-instruct", "meta-unrelated/llama-3.3-70b-instruct", False),
    ],
)
def test_backend_model_compatible_matches_exact_family_and_version(
    expected_model: str,
    backend_model: str,
    compatible: bool,
) -> None:
    from therapy.dialogue import policy_completion as policy_completion_mod

    identity = ProviderIdentity(
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        resolved_model_revision=expected_model,
        retention_policy="zero_retention",
        pinned_backend="amazon-bedrock/global",
        gateway_pinned=True,
        pinned_provider_name="Amazon Bedrock",
    )
    assert (
        policy_completion_mod._backend_model_compatible(  # pyright: ignore[reportPrivateUsage]
            backend_model, identity
        )
        is compatible
    )


@pytest.mark.parametrize(
    "attempt_field",
    [None, "omit", True, False, 0, 2, "1", 1.0],
)
def test_openrouter_sse_requires_explicit_int_attempt_one_for_selected_endpoint(
    attempt_field: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route(
        model="anthropic/claude-haiku-4.5",
        tag="amazon-bedrock/global",
        provider_name="Amazon Bedrock",
    )
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    metadata: dict[str, object] = {
        "requested": "anthropic/claude-haiku-4.5",
        "endpoints": {
            "available": [
                {
                    "provider": "Amazon Bedrock",
                    "model": "anthropic/claude-4.5-haiku-20251001",
                    "selected": True,
                }
            ]
        },
    }
    if attempt_field != "omit":
        metadata["attempt"] = attempt_field

    chunks = [
        _sse_data(
            {
                "id": "gen-attempt-check",
                "model": "anthropic/claude-haiku-4.5",
                "choices": [{"delta": {"content": "Must not leak."}}],
            }
        ),
        _sse_data({"id": "gen-attempt-check", "openrouter_metadata": metadata}),
        _sse_data("[DONE]"),
    ]

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(run())
    assert emitted == []


@pytest.mark.parametrize("attempt2_text", ["Blocked direct.", "Blocked direct. "])
@pytest.mark.parametrize("same_revision", [True, False])
def test_round3_qualified_reply_direct_reply_cannot_bypass_when_flag_cleared(
    attempt2_text: str,
    same_revision: bool,
) -> None:
    llm_calls = 0
    reject_calls = 0

    async def generate(_dispatch: ReplyDispatch) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return "LLM must not run."

    async def reject(_draft: ReplyDraft) -> ReplyQualification:
        nonlocal reject_calls
        reject_calls += 1
        return ReplyQualification(approved=False, safety_action=(reject_calls == 1))

    initial = ReplyDispatch(
        _context(attempt=1),
        ReplyPolicyOverride(
            direct_reply="Blocked direct.",
            requires_draft_qualification=True,
            fallback_reply="Safe fallback.",
            policy_revision="rev-1",
        ),
        (WorkerPolicy(qualify_reply=reject),),
    )
    attempt2 = ReplyDispatch(
        _context(attempt=2),
        ReplyPolicyOverride(
            direct_reply=attempt2_text,
            requires_draft_qualification=False,
            fallback_reply="Safe fallback.",
            policy_revision="rev-1" if same_revision else "rev-2",
        ),
        (WorkerPolicy(qualify_reply=reject),),
    )

    async def run() -> tuple[str, bool]:
        outcome = await qualified_reply_outcome(
            initial,
            generate,
            lambda _attempt: attempt2,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return outcome.text, outcome.safety_action

    text, safety_action = asyncio.run(run())
    assert text == "Safe fallback."
    assert safety_action is True
    assert llm_calls == 0
    assert reject_calls == 2


def test_round3_qualified_reply_direct_reply_mid_attempt2_verifier_swap_with_flag_cleared() -> None:
    refresh_calls = 0
    reject_calls = 0

    async def generate(_dispatch: ReplyDispatch) -> str:
        raise AssertionError("generate must not run")

    async def reject(_draft: ReplyDraft) -> bool:
        nonlocal reject_calls
        reject_calls += 1
        return False

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    initial = ReplyDispatch(
        _context(attempt=1),
        ReplyPolicyOverride(
            direct_reply="Blocked direct.",
            requires_draft_qualification=True,
            fallback_reply="Safe fallback.",
            policy_revision="rev-1",
        ),
        (WorkerPolicy(qualify_reply=reject),),
    )
    cleared_approve = ReplyDispatch(
        _context(attempt=2),
        ReplyPolicyOverride(
            direct_reply="Blocked direct.",
            requires_draft_qualification=False,
            fallback_reply="Safe fallback.",
            policy_revision="rev-2",
        ),
        (WorkerPolicy(qualify_reply=approve),),
    )
    cleared_reject = ReplyDispatch(
        _context(attempt=2),
        cleared_approve.override,
        (WorkerPolicy(qualify_reply=reject),),
    )

    def refresh(_attempt: Literal[1, 2]) -> ReplyDispatch:
        nonlocal refresh_calls
        refresh_calls += 1
        return cleared_approve if refresh_calls <= 2 else cleared_reject

    async def run() -> str:
        outcome = await qualified_reply_outcome(
            initial,
            generate,
            refresh,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return outcome.text

    assert asyncio.run(run()) == "Safe fallback."
    assert reject_calls == 2


@pytest.mark.parametrize(
    "spoofed_model",
    [
        "anthropic-unrelated/claude-4.5-haiku-20251001",
        "fake-anthropic/claude-4.5-haiku-20251001",
        "anthropic2/claude-4.5-haiku-20251001",
        "anthropic_other/claude-4.5-haiku-20251001",
        "us.anthropic-unrelated.claude-haiku-4-5-20251001-v1:0",
        "publishers/anthropic-unrelated/models/claude-haiku-4-5@20251001",
        "amazon-bedrock/claude-4.5-haiku-20251001",
    ],
)
def test_round3_openrouter_sse_rejects_vendor_prefix_spoof(
    spoofed_model: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route(
        model="anthropic/claude-haiku-4.5",
        tag="amazon-bedrock/global",
        provider_name="Amazon Bedrock",
    )
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    chunks = [
        _sse_data(
            {
                "id": "gen-vendor-spoof",
                "model": "anthropic/claude-haiku-4.5",
                "choices": [{"delta": {"content": "Must not flush."}}],
            }
        ),
        _sse_data(
            {
                "id": "gen-vendor-spoof",
                "openrouter_metadata": {
                    "requested": "anthropic/claude-haiku-4.5",
                    "attempt": 1,
                    "endpoints": {
                        "available": [
                            {
                                "provider": "Amazon Bedrock",
                                "model": spoofed_model,
                                "selected": True,
                            }
                        ]
                    },
                }
            }
        ),
        _sse_data("[DONE]"),
    ]

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(run())
    assert emitted == []


# ---------------------------------------------------------------------------
# 7. Round-4 hardening regressions (findings 1, 2, 3, 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "gen_to_direct_flag_cleared",
        "gen_to_direct_hooks_dropped",
        "gen_to_gen_flag_cleared",
        "gen_to_gen_hooks_dropped_flag_true",
        "gen_to_gen_hooks_dropped_flag_false",
        "gen_to_gen_mid_attempt2_swap_flag_cleared",
        "direct_to_different_direct_flag_cleared",
        "qualifier_only_attempt1_to_direct_empty",
        "unguarded_turn_remains_allowed",
    ],
)
def test_round4_qualified_reply_outcome_latches_qualification_across_retry_and_reply_types(
    case: Literal[
        "gen_to_direct_flag_cleared",
        "gen_to_direct_hooks_dropped",
        "gen_to_gen_flag_cleared",
        "gen_to_gen_hooks_dropped_flag_true",
        "gen_to_gen_hooks_dropped_flag_false",
        "gen_to_gen_mid_attempt2_swap_flag_cleared",
        "direct_to_different_direct_flag_cleared",
        "qualifier_only_attempt1_to_direct_empty",
        "unguarded_turn_remains_allowed",
    ],
) -> None:
    gen_calls = 0
    reject_calls = 0
    refresh_calls = 0

    async def generate(_dispatch: ReplyDispatch) -> str:
        nonlocal gen_calls
        gen_calls += 1
        return f"Unsafe draft {gen_calls}."

    async def reject(_draft: ReplyDraft) -> ReplyQualification:
        nonlocal reject_calls
        reject_calls += 1
        return ReplyQualification(approved=False, safety_action=(reject_calls == 1))

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    if case == "direct_to_different_direct_flag_cleared":
        attempt1 = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                direct_reply="First blocked direct.",
                requires_draft_qualification=True,
                fallback_reply="Safe fallback.",
                policy_revision="rev-1",
            ),
            (WorkerPolicy(qualify_reply=reject),),
        )
        attempt2 = ReplyDispatch(
            _context(attempt=2),
            ReplyPolicyOverride(
                direct_reply="Second blocked direct.",
                requires_draft_qualification=False,
                fallback_reply="Safe fallback.",
                policy_revision="rev-2",
            ),
            (WorkerPolicy(qualify_reply=reject),),
        )
    elif case == "qualifier_only_attempt1_to_direct_empty":
        attempt1 = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                requires_draft_qualification=False,
                fallback_reply="Safe fallback.",
                policy_revision="rev-1",
            ),
            (WorkerPolicy(qualify_reply=approve),),
        )
        attempt2 = ReplyDispatch(
            _context(attempt=2),
            ReplyPolicyOverride(
                direct_reply="Bypass direct.",
                requires_draft_qualification=False,
                fallback_reply="Safe fallback.",
                policy_revision="rev-2",
            ),
            (),
        )
    elif case == "unguarded_turn_remains_allowed":
        attempt1 = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                requires_draft_qualification=False,
                policy_revision="rev-1",
            ),
            (),
        )
        attempt2 = ReplyDispatch(
            _context(attempt=2),
            ReplyPolicyOverride(
                direct_reply="Unguarded direct.",
                requires_draft_qualification=False,
                policy_revision="rev-2",
            ),
            (),
        )
    else:
        attempt1 = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                requires_draft_qualification=True,
                fallback_reply="Safe fallback.",
                policy_revision="rev-1",
            ),
            (WorkerPolicy(qualify_reply=reject),),
        )
        direct2 = "Unsafe draft 1." if case.startswith("gen_to_direct") else None
        req2 = case == "gen_to_gen_hooks_dropped_flag_true"
        if case in (
            "gen_to_direct_hooks_dropped",
            "gen_to_gen_hooks_dropped_flag_true",
            "gen_to_gen_hooks_dropped_flag_false",
        ):
            hooks2: tuple[WorkerPolicy, ...] = ()
        elif case == "gen_to_gen_mid_attempt2_swap_flag_cleared":
            hooks2 = (WorkerPolicy(qualify_reply=approve),)
        else:
            hooks2 = (WorkerPolicy(qualify_reply=reject),)
        attempt2 = ReplyDispatch(
            _context(attempt=2),
            ReplyPolicyOverride(
                direct_reply=direct2,
                requires_draft_qualification=req2,
                fallback_reply="Safe fallback.",
                policy_revision="rev-2",
            ),
            hooks2,
        )

    swapped_reject = ReplyDispatch(
        attempt2.context,
        attempt2.override,
        (WorkerPolicy(qualify_reply=reject),),
    )

    def refresh(_attempt: Literal[1, 2]) -> ReplyDispatch:
        nonlocal refresh_calls
        refresh_calls += 1
        if case == "gen_to_gen_mid_attempt2_swap_flag_cleared" and refresh_calls >= 2:
            return swapped_reject
        return attempt2

    async def run() -> tuple[str, bool]:
        outcome = await qualified_reply_outcome(
            attempt1,
            generate,
            refresh,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return outcome.text, outcome.safety_action

    text, safety_action = asyncio.run(run())
    if case == "unguarded_turn_remains_allowed":
        assert text == "Unguarded direct."
        assert safety_action is False
        assert gen_calls == 1
        return

    assert text == "Safe fallback."
    if case == "qualifier_only_attempt1_to_direct_empty":
        assert gen_calls == 1
        return
    assert safety_action is True
    if case in (
        "gen_to_direct_flag_cleared",
        "gen_to_gen_flag_cleared",
        "gen_to_gen_mid_attempt2_swap_flag_cleared",
        "direct_to_different_direct_flag_cleared",
    ):
        assert reject_calls == 2
    if case in (
        "gen_to_direct_hooks_dropped",
        "gen_to_gen_hooks_dropped_flag_true",
        "gen_to_gen_hooks_dropped_flag_false",
    ):
        assert gen_calls == 1


def test_round4_open_completion_stream_aclose_grace_is_bounded_and_handles_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.dialogue import llm_transport as llm_transport_mod

    monkeypatch.setattr(llm_transport_mod, "_STREAM_CLOSE_GRACE_S", 0.05, raising=False)
    monkeypatch.setattr(llm_transport_mod, "outbound_tls_context", lambda: False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    hang_entered = asyncio.Event()
    hang_cancelled = False

    class _HangingCloseStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse_data({"choices": [{"delta": {"content": "Hi"}}]})
            yield _sse_data("[DONE]")

        async def aclose(self) -> None:
            nonlocal hang_cancelled
            hang_entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                hang_cancelled = True
                raise

    route = LLMRoute(
        provider="openai_compatible",
        model="compat-model",
        model_revision="compat-model",
        api_key="compat-key",
        base_url="https://compat.invalid/v1",
        credential_ref="compat-ref",
        credential_generation="g1",
        retention_policy="zero_retention",
    )
    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            capture_policy=CapturePolicy(metadata_only=True, template_id="compat"),
            policy_revision="r1",
        ),
        (WorkerPolicy(admit_provider=lambda _ctx, _ident: True),),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)

    async def handle_hang(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_HangingCloseStream(),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_hang)

    async def run_bounded() -> float:
        try:
            with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
                async def consume() -> None:
                    async for _delta in stream_policy_reply(
                        lambda: [{"role": "user", "content": "Hi"}], route
                    ):
                        pass

                task = asyncio.create_task(consume())
                await asyncio.wait_for(hang_entered.wait(), timeout=1.0)
                started = asyncio.get_running_loop().time()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=1.0)
                return asyncio.get_running_loop().time() - started
        finally:
            await llm_transport_mod.close_llm_clients()

    elapsed = asyncio.run(run_bounded())
    assert hang_cancelled is True
    assert elapsed >= 0.04
    assert elapsed < 0.4

    eof_entered = asyncio.Event()
    eof_finished = asyncio.Event()
    eof_cancelled = False

    class _SlowEofCloseStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse_data({"choices": [{"delta": {"content": "Hi"}}]})
            yield b"data: [DONE]"

        async def aclose(self) -> None:
            nonlocal eof_cancelled
            eof_entered.set()
            try:
                await asyncio.sleep(0.03)
            except asyncio.CancelledError:
                eof_cancelled = True
                raise
            eof_finished.set()

    monkeypatch.setattr(llm_transport_mod, "_STREAM_CLOSE_GRACE_S", 0.3, raising=False)

    async def handle_eof(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_SlowEofCloseStream(),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_eof)

    async def run_eof() -> None:
        try:
            with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
                async def consume() -> None:
                    async for _delta in stream_policy_reply(
                        lambda: [{"role": "user", "content": "Hi"}], route
                    ):
                        pass

                task = asyncio.create_task(consume())
                await asyncio.wait_for(eof_entered.wait(), timeout=1.0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=1.0)
        finally:
            await llm_transport_mod.close_llm_clients()

    asyncio.run(run_eof())
    assert eof_finished.is_set() is True
    assert eof_cancelled is False


@pytest.mark.parametrize(
    ("case", "chunks", "expected_emitted"),
    [
        (
            "all_chunks_omit_id",
            [
                _sse_data(
                    {
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [{"delta": {"content": "unbound"}}],
                    }
                ),
                _sse_data("[DONE]"),
            ],
            [],
        ),
        (
            "anonymous_content_before_identified_chunk",
            [
                _sse_data({"choices": [{"delta": {"content": "anon "}}]}),
                _sse_data(
                    {
                        "id": "gen-1",
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [{"delta": {"content": "ok"}}],
                    }
                ),
                _sse_data("[DONE]"),
            ],
            [],
        ),
        (
            "anonymous_content_after_buffered_identified_chunk",
            [
                _sse_data(
                    {
                        "id": "gen-1",
                        "model": "maker/model:exact",
                        "choices": [{"delta": {"content": "buffered "}}],
                    }
                ),
                _sse_data(
                    {
                        "provider": "Azure",
                        "choices": [{"delta": {"content": "anon"}}],
                    }
                ),
                _sse_data("[DONE]"),
            ],
            [],
        ),
        (
            "anonymous_content_after_confirmed_identified_chunk",
            [
                _sse_data(
                    {
                        "id": "gen-1",
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [{"delta": {"content": "ok "}}],
                    }
                ),
                _sse_data({"choices": [{"delta": {"content": "anon"}}]}),
                _sse_data("[DONE]"),
            ],
            ["ok "],
        ),
        (
            "null_id_on_content",
            [
                _sse_data(
                    {
                        "id": None,
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [{"delta": {"content": "unbound"}}],
                    }
                ),
                _sse_data("[DONE]"),
            ],
            [],
        ),
        (
            "empty_id_on_content",
            [
                _sse_data(
                    {
                        "id": "",
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [{"delta": {"content": "unbound"}}],
                    }
                ),
                _sse_data("[DONE]"),
            ],
            [],
        ),
        (
            "blank_whitespace_id_on_content",
            [
                _sse_data(
                    {
                        "id": "   ",
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [{"delta": {"content": "unbound"}}],
                    }
                ),
                _sse_data("[DONE]"),
            ],
            [],
        ),
        (
            "non_string_id_on_content",
            [
                _sse_data(
                    {
                        "id": 42,
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [{"delta": {"content": "unbound"}}],
                    }
                ),
                _sse_data("[DONE]"),
            ],
            [],
        ),
        (
            "mismatched_id_on_metadata_chunk",
            [
                _sse_data(
                    {
                        "id": "gen-1",
                        "model": "maker/model:exact",
                        "choices": [{"delta": {"content": "buffered"}}],
                    }
                ),
                _sse_data(
                    {
                        "id": "gen-2",
                        "choices": [],
                        "openrouter_metadata": {
                            "selected": {"model": "maker/model:exact", "provider": "Azure"},
                        },
                    }
                ),
                _sse_data("[DONE]"),
            ],
            [],
        ),
        (
            "zero_id_empty_stream",
            [
                _sse_data(
                    {
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [],
                    }
                ),
                _sse_data("[DONE]"),
            ],
            [],
        ),
    ],
)
def test_round4_pinned_openrouter_rejects_missing_or_blank_generation_id_on_content(
    case: str,
    chunks: list[bytes],
    expected_emitted: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del case
    route = _openrouter_route()
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(run())
    assert emitted == expected_emitted


def test_round4_pinned_openrouter_accepts_live_haiku_matching_generation_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route(
        model="anthropic/claude-haiku-4.5",
        tag="amazon-bedrock/global",
        provider_name="Amazon Bedrock",
    )
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    chunks = [
        _sse_data(
            {
                "id": "gen-live-haiku-1",
                "model": "anthropic/claude-haiku-4.5",
                "provider": "Amazon Bedrock",
                "choices": [{"delta": {"role": "assistant", "content": "Hello."}}],
            }
        ),
        _sse_data(
            {
                "id": "gen-live-haiku-1",
                "model": "anthropic/claude-haiku-4.5",
                "provider": "Amazon Bedrock",
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                "openrouter_metadata": {
                    "requested": "anthropic/claude-haiku-4.5",
                    "attempt": 1,
                    "endpoints": {
                        "available": [
                            {
                                "provider": "Amazon Bedrock",
                                "model": "anthropic/claude-4.5-haiku-20251001",
                                "selected": True,
                            }
                        ]
                    },
                },
            }
        ),
        _sse_data("[DONE]"),
    ]

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    asyncio.run(run())
    assert emitted == ["Hello."]


@pytest.mark.parametrize(
    ("expected_model", "backend_model", "compatible"),
    [
        ("anthropic/claude-haiku-4.5", "claude-4.5-haiku-20251001", False),
        ("anthropic/claude-haiku-4.5", "claude-haiku-4-5-20251001", False),
        ("anthropic/claude-haiku-4.5", "claude-haiku-4.5", False),
        ("anthropic/claude-haiku-4.5:beta", "claude-4.5-haiku-20251001", False),
        ("openai/gpt-4o", "gpt-4o-2024-11-20", False),
        ("anthropic/claude-haiku-4.5", "us.claude-haiku-4-5-20251001-v1:0", False),
        ("anthropic/claude-haiku-4.5", "anthropic/claude-4.5-haiku-20251001", True),
        ("anthropic/claude-haiku-4.5", "global.anthropic.claude-haiku-4-5-20251001-v1:0", True),
        ("claude-haiku-4.5", "claude-4.5-haiku-20251001", True),
        ("/claude-haiku-4.5", "claude-4.5-haiku-20251001", False),
    ],
)
def test_round4_backend_model_compatible_rejects_omitted_vendor(
    expected_model: str,
    backend_model: str,
    compatible: bool,
) -> None:
    from therapy.dialogue import policy_completion as policy_completion_mod

    identity = ProviderIdentity(
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        resolved_model_revision=expected_model,
        retention_policy="zero_retention",
        pinned_backend="amazon-bedrock/global",
        gateway_pinned=True,
        pinned_provider_name="Amazon Bedrock",
    )
    assert (
        policy_completion_mod._backend_model_compatible(  # pyright: ignore[reportPrivateUsage]
            backend_model, identity
        )
        is compatible
    )


def test_round4_openrouter_sse_rejects_unvendored_selected_backend_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _openrouter_route(
        model="anthropic/claude-haiku-4.5",
        tag="amazon-bedrock/global",
        provider_name="Amazon Bedrock",
    )
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    chunks = [
        _sse_data(
            {
                "id": "gen-bare-slug",
                "model": "anthropic/claude-haiku-4.5",
                "choices": [{"delta": {"content": "Must not flush."}}],
            }
        ),
        _sse_data(
            {
                "id": "gen-bare-slug",
                "openrouter_metadata": {
                    "requested": "anthropic/claude-haiku-4.5",
                    "attempt": 1,
                    "endpoints": {
                        "available": [
                            {
                                "provider": "Amazon Bedrock",
                                "model": "claude-4.5-haiku-20251001",
                                "selected": True,
                            }
                        ]
                    },
                },
            }
        ),
        _sse_data("[DONE]"),
    ]

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(run())
    assert emitted == []


# ---------------------------------------------------------------------------
# 8. Round-5 hardening regressions (findings 1, 2, 3, 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "chunks"),
    [
        (
            "anon_model_provider_before_identified_content",
            [
                _sse_data(
                    {
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [],
                    }
                ),
                _sse_data(
                    {
                        "id": "gen-1",
                        "choices": [{"delta": {"content": "leaked"}}],
                    }
                ),
                _sse_data("[DONE]"),
            ],
        ),
        (
            "anon_model_provider_after_identified_content",
            [
                _sse_data(
                    {
                        "id": "gen-1",
                        "choices": [{"delta": {"content": "buffered"}}],
                    }
                ),
                _sse_data(
                    {
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [],
                    }
                ),
                _sse_data("[DONE]"),
            ],
        ),
        (
            "anon_provider_after_identified_model_content",
            [
                _sse_data(
                    {
                        "id": "gen-1",
                        "model": "maker/model:exact",
                        "choices": [{"delta": {"content": "buffered"}}],
                    }
                ),
                _sse_data(
                    {
                        "provider": "Azure",
                        "choices": [],
                    }
                ),
                _sse_data("[DONE]"),
            ],
        ),
        (
            "anon_model_after_identified_provider_content",
            [
                _sse_data(
                    {
                        "id": "gen-1",
                        "provider": "Azure",
                        "choices": [{"delta": {"content": "buffered"}}],
                    }
                ),
                _sse_data(
                    {
                        "model": "maker/model:exact",
                        "choices": [],
                    }
                ),
                _sse_data("[DONE]"),
            ],
        ),
        (
            "anon_metadata_selected_before_identified_content",
            [
                _sse_data(
                    {
                        "choices": [],
                        "openrouter_metadata": {
                            "selected": {
                                "model": "maker/model:exact",
                                "provider": "Azure",
                            },
                        },
                    }
                ),
                _sse_data(
                    {
                        "id": "gen-1",
                        "choices": [{"delta": {"content": "leaked"}}],
                    }
                ),
                _sse_data("[DONE]"),
            ],
        ),
        (
            "anon_metadata_selected_after_identified_content",
            [
                _sse_data(
                    {
                        "id": "gen-1",
                        "choices": [{"delta": {"content": "buffered"}}],
                    }
                ),
                _sse_data(
                    {
                        "choices": [],
                        "openrouter_metadata": {
                            "selected": {
                                "model": "maker/model:exact",
                                "provider": "Azure",
                            },
                        },
                    }
                ),
                _sse_data("[DONE]"),
            ],
        ),
        (
            "anon_metadata_endpoints_after_identified_model_content",
            [
                _sse_data(
                    {
                        "id": "gen-1",
                        "model": "maker/model:exact",
                        "choices": [{"delta": {"content": "buffered"}}],
                    }
                ),
                _sse_data(
                    {
                        "choices": [],
                        "openrouter_metadata": {
                            "requested": "maker/model:exact",
                            "attempt": 1,
                            "endpoints": {
                                "available": [
                                    {
                                        "provider": "Azure",
                                        "model": "maker/model:exact",
                                        "selected": True,
                                    }
                                ]
                            },
                        },
                    }
                ),
                _sse_data("[DONE]"),
            ],
        ),
        (
            "null_id_on_routing_metadata_before_identified_content",
            [
                _sse_data(
                    {
                        "id": None,
                        "model": "maker/model:exact",
                        "provider": "Azure",
                        "choices": [],
                    }
                ),
                _sse_data(
                    {
                        "id": "gen-1",
                        "choices": [{"delta": {"content": "leaked"}}],
                    }
                ),
                _sse_data("[DONE]"),
            ],
        ),
    ],
)
def test_round5_pinned_openrouter_rejects_anonymous_routing_evidence(
    case: str,
    chunks: list[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del case
    route = _openrouter_route()
    dispatch = _openrouter_dispatch(route)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(run())
    assert emitted == []


def test_round5_pinned_openrouter_accepts_id_free_usage_only_chunk_after_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage_reports: list[LLMUsageReport] = []
    route = _openrouter_route()
    dispatch = _openrouter_dispatch(route, usage_reports=usage_reports)
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    chunks = [
        _sse_data(
            {
                "id": "gen-usage-1",
                "model": "maker/model:exact",
                "provider": "Azure",
                "choices": [{"delta": {"content": "Verified."}}],
            }
        ),
        _sse_data(
            {
                "choices": [],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4},
            }
        ),
        _sse_data("[DONE]"),
    ]

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_ChunkedByteStream([(c, None) for c in chunks]),
            headers={"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    emitted: list[str] = []

    async def run() -> None:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            async for delta in stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route
            ):
                emitted.append(delta)

    asyncio.run(run())
    assert emitted == ["Verified."]
    assert len(usage_reports) == 1
    assert usage_reports[0].input_tokens == 11
    assert usage_reports[0].output_tokens == 4


@pytest.mark.parametrize(
    "case",
    [
        "direct_dispatch_flag_true",
        "resolved_policy_flag_true",
        "prefix_only_without_whole_verifier",
        "mid_attempt1_refresh_drops_verifier",
    ],
)
def test_round5_qualified_reply_outcome_attempt1_missing_verifier_fails_closed(
    case: Literal[
        "direct_dispatch_flag_true",
        "resolved_policy_flag_true",
        "prefix_only_without_whole_verifier",
        "mid_attempt1_refresh_drops_verifier",
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gen_calls = 0

    async def generate(_dispatch: ReplyDispatch) -> str:
        nonlocal gen_calls
        gen_calls += 1
        return "Unverified generated draft."

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    if case == "direct_dispatch_flag_true":
        dispatch = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                requires_draft_qualification=True,
                fallback_reply="Safe fallback.",
                safety_action=True,
                policy_revision="rev-1",
            ),
            (),
        )
        refreshed = dispatch
    elif case == "resolved_policy_flag_true":
        monkeypatch.setattr(
            extensions,
            "worker_policies",
            lambda: (
                WorkerPolicy(
                    reply_policy=lambda _ctx: ReplyPolicyOverride(
                        requires_draft_qualification=True,
                        fallback_reply="Safe fallback.",
                        policy_revision="rev-1",
                    ),
                ),
            ),
        )
        resolved = resolve_reply_dispatch(_context(attempt=1))
        assert resolved is not None
        dispatch = resolved
        refreshed = resolved
    elif case == "prefix_only_without_whole_verifier":
        dispatch = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                requires_draft_qualification=False,
                fallback_reply="Safe fallback.",
                policy_revision="rev-1",
            ),
            (WorkerPolicy(qualify_reply_prefix=lambda _d: True),),
        )
        refreshed = dispatch
    else:
        dispatch = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                requires_draft_qualification=True,
                fallback_reply="Safe fallback.",
                policy_revision="rev-1",
            ),
            (WorkerPolicy(qualify_reply=approve),),
        )
        refreshed = ReplyDispatch(
            dispatch.context,
            dispatch.override,
            (),
        )

    async def run() -> tuple[str, bool]:
        outcome = await qualified_reply_outcome(
            dispatch,
            generate,
            lambda _attempt: refreshed,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return outcome.text, outcome.safety_action

    text, safety_action = asyncio.run(run())
    assert text == "Safe fallback."
    if case == "direct_dispatch_flag_true":
        assert safety_action is True
    if case == "mid_attempt1_refresh_drops_verifier":
        assert gen_calls == 1
    else:
        assert gen_calls == 0


def test_round5_resolve_reply_dispatch_admit_only_does_not_require_nonexistent_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        extensions,
        "worker_policies",
        lambda: (WorkerPolicy(admit_provider=lambda _ctx, _ident: True),),
    )
    admit_only = resolve_reply_dispatch(_context(attempt=1))
    assert admit_only is not None
    assert admit_only.override.requires_draft_qualification is False

    async def generate(_dispatch: ReplyDispatch) -> str:
        return "Admitted draft."

    async def run() -> str:
        outcome = await qualified_reply_outcome(
            admit_only,
            generate,
            lambda _attempt: admit_only,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return outcome.text

    assert asyncio.run(run()) == "Admitted draft."

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    monkeypatch.setattr(
        extensions,
        "worker_policies",
        lambda: (WorkerPolicy(qualify_reply=approve),),
    )
    qual_only = resolve_reply_dispatch(_context(attempt=1))
    assert qual_only is not None
    assert qual_only.override.requires_draft_qualification is True


@pytest.mark.parametrize(
    "case",
    [
        "generated_vetoed_then_direct_retry_vetoed",
        "generated_vetoed_then_direct_retry_drops_aborter",
        "initial_direct_vetoed",
    ],
)
def test_round5_qualified_reply_outcome_enforces_lexical_veto_on_direct_and_generated(
    case: Literal[
        "generated_vetoed_then_direct_retry_vetoed",
        "generated_vetoed_then_direct_retry_drops_aborter",
        "initial_direct_vetoed",
    ],
) -> None:
    def veto(_ctx: ReplyPolicyContext, text: str) -> bool:
        return "FORBIDDEN" in text

    async def generate(_dispatch: ReplyDispatch) -> str:
        return "FORBIDDEN generated draft."

    if case == "initial_direct_vetoed":
        attempt1 = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                direct_reply="FORBIDDEN direct.",
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
                policy_revision="rev-1",
            ),
            (WorkerPolicy(abort_draft_prefix=veto),),
        )
        attempt2 = attempt1
    else:
        attempt1 = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
                policy_revision="rev-1",
            ),
            (WorkerPolicy(abort_draft_prefix=veto),),
        )
        attempt2 = ReplyDispatch(
            _context(attempt=2),
            ReplyPolicyOverride(
                direct_reply="FORBIDDEN generated draft.",
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
                policy_revision="rev-2",
            ),
            () if case == "generated_vetoed_then_direct_retry_drops_aborter" else (
                WorkerPolicy(abort_draft_prefix=veto),
            ),
        )

    async def run() -> str:
        outcome = await qualified_reply_outcome(
            attempt1,
            generate,
            lambda attempt: attempt1 if attempt == 1 else attempt2,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return outcome.text

    assert asyncio.run(run()) == "Lexical fallback."


@pytest.fixture
def other_client_loop() -> Iterator[asyncio.AbstractEventLoop]:
    """A live pool on a different loop forces the unpooled close path."""
    with asyncio.Runner() as runner:
        yield runner.get_loop()


@pytest.mark.parametrize("pooled", [True, False])
@pytest.mark.parametrize("trigger", ["midstream_cancel", "eof_cancel"])
def test_round5_http_stream_aclose_suspending_in_finally_is_bounded_and_preserves_client_order(
    pooled: bool,
    trigger: Literal["midstream_cancel", "eof_cancel"],
    other_client_loop: asyncio.AbstractEventLoop,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import TracebackType

    from therapy.dialogue import llm_transport as llm_transport_mod

    if not pooled:
        monkeypatch.setattr(llm_transport_mod, "_client_loop", other_client_loop)
    monkeypatch.setattr(llm_transport_mod, "_STREAM_CLOSE_GRACE_S", 0.05, raising=False)
    monkeypatch.setattr(llm_transport_mod, "outbound_tls_context", lambda: False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    aclose_entered = asyncio.Event()
    finally_entered = asyncio.Event()
    unblock_finally = asyncio.Event()
    client_closed = asyncio.Event()
    close_order: list[str] = []

    class _FinallySuspendingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse_data({"choices": [{"delta": {"content": "Hi"}}]})
            if trigger == "eof_cancel":
                yield b"data: [DONE]"
            else:
                await asyncio.Event().wait()

        async def aclose(self) -> None:
            aclose_entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                pass
            finally:
                finally_entered.set()
                await unblock_finally.wait()
                close_order.append("response")

    real_aexit = httpx.AsyncHTTPTransport.__aexit__
    real_aclose = httpx.AsyncHTTPTransport.aclose

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_FinallySuspendingStream(),
            headers={"content-type": "text/event-stream"},
        )

    async def tracked_aexit(
        transport: httpx.AsyncHTTPTransport,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        assert "response" in close_order
        await real_aexit(transport, exc_type, exc_value, traceback)
        close_order.append("client")
        client_closed.set()

    async def tracked_aclose(transport: httpx.AsyncHTTPTransport) -> None:
        assert "response" in close_order
        await real_aclose(transport)
        close_order.append("client")
        client_closed.set()

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__aexit__", tracked_aexit)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "aclose", tracked_aclose)

    route = LLMRoute(
        provider="openai_compatible",
        model="compat-model",
        model_revision="compat-model",
        api_key="compat-key",
        base_url="https://compat.invalid/v1",
        credential_ref="compat-ref" if pooled else None,
        credential_generation="g1" if pooled else "",
        retention_policy="zero_retention",
    )
    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            capture_policy=CapturePolicy(metadata_only=True, template_id="compat"),
            policy_revision="r1",
            requires_draft_qualification=False,
        ),
        (WorkerPolicy(admit_provider=lambda _ctx, _ident: True),),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)

    async def run() -> float:
        try:
            with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
                first_delta = asyncio.Event()

                async def consume() -> None:
                    async for _delta in stream_policy_reply(
                        lambda: [{"role": "user", "content": "Hi"}], route
                    ):
                        first_delta.set()

                task = asyncio.create_task(consume())
                if trigger == "eof_cancel":
                    await asyncio.wait_for(aclose_entered.wait(), timeout=1.0)
                else:
                    await asyncio.wait_for(first_delta.wait(), timeout=1.0)
                started = asyncio.get_running_loop().time()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=0.4)
                elapsed = asyncio.get_running_loop().time() - started
                assert finally_entered.is_set() is True
                assert close_order == []
                if pooled:
                    await asyncio.wait_for(llm_transport_mod.close_llm_clients(), timeout=0.2)
                    assert close_order == []
                unblock_finally.set()
                await asyncio.wait_for(client_closed.wait(), timeout=0.5)
                assert close_order == ["response", "client"]
                return elapsed
        finally:
            unblock_finally.set()
            await llm_transport_mod.close_llm_clients()

    elapsed = asyncio.run(run())
    assert elapsed >= 0.04
    assert elapsed < 0.35


# ---------------------------------------------------------------------------
# Round-6 hardening regressions (partial aborter removal, replacement/stateful
# lexical veto, and explicit HTTP stream aclose grace on entry)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "generated_vetoed_direct_retry_keeps_unrelated",
        "generated_vetoed_generated_retry_keeps_unrelated",
        "initial_direct_vetoed_retry_keeps_unrelated",
        "refresh_adds_then_drops_aborter_keeps_unrelated",
        "unhashable_aborter_partial_removal",
    ],
)
def test_round6_qualified_reply_partial_aborter_removal_fails_closed(
    case: Literal[
        "generated_vetoed_direct_retry_keeps_unrelated",
        "generated_vetoed_generated_retry_keeps_unrelated",
        "initial_direct_vetoed_retry_keeps_unrelated",
        "refresh_adds_then_drops_aborter_keeps_unrelated",
        "unhashable_aborter_partial_removal",
    ],
) -> None:
    from dataclasses import dataclass

    def blocking(_ctx: ReplyPolicyContext, text: str) -> bool:
        return "FORBIDDEN" in text

    def unrelated(_ctx: ReplyPolicyContext, _text: str) -> bool:
        return False

    @dataclass
    class _UnhashableAborter:
        token: str

        def __call__(self, _ctx: ReplyPolicyContext, text: str) -> bool:
            return bool(self.token) and self.token in text

    blocking_dc = _UnhashableAborter("FORBIDDEN")
    unrelated_dc = _UnhashableAborter("")
    gen_calls = 0

    async def generate(_dispatch: ReplyDispatch) -> str:
        nonlocal gen_calls
        gen_calls += 1
        return "FORBIDDEN draft."

    if case == "initial_direct_vetoed_retry_keeps_unrelated":
        attempt1 = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                direct_reply="FORBIDDEN direct.",
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
                policy_revision="rev-1",
            ),
            (WorkerPolicy(abort_draft_prefix=blocking), WorkerPolicy(abort_draft_prefix=unrelated)),
        )
        attempt2 = ReplyDispatch(
            _context(attempt=2),
            ReplyPolicyOverride(
                direct_reply="FORBIDDEN direct.",
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
                policy_revision="rev-2",
            ),
            (WorkerPolicy(abort_draft_prefix=unrelated),),
        )
        first_refresh = attempt1
    elif case == "refresh_adds_then_drops_aborter_keeps_unrelated":
        attempt1 = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
                policy_revision="rev-1",
            ),
            (WorkerPolicy(abort_draft_prefix=unrelated),),
        )
        first_refresh = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
                policy_revision="rev-2",
            ),
            (WorkerPolicy(abort_draft_prefix=unrelated), WorkerPolicy(abort_draft_prefix=blocking)),
        )
        attempt2 = ReplyDispatch(
            _context(attempt=2),
            ReplyPolicyOverride(
                direct_reply="FORBIDDEN draft.",
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
                policy_revision="rev-3",
            ),
            (WorkerPolicy(abort_draft_prefix=unrelated),),
        )
    else:
        first_hooks = (
            (
                WorkerPolicy(abort_draft_prefix=blocking_dc),
                WorkerPolicy(abort_draft_prefix=unrelated_dc),
            )
            if case == "unhashable_aborter_partial_removal"
            else (
                WorkerPolicy(abort_draft_prefix=blocking),
                WorkerPolicy(abort_draft_prefix=unrelated),
            )
        )
        second_hooks = (
            (WorkerPolicy(abort_draft_prefix=unrelated_dc),)
            if case == "unhashable_aborter_partial_removal"
            else (WorkerPolicy(abort_draft_prefix=unrelated),)
        )
        retry_direct = (
            None
            if case == "generated_vetoed_generated_retry_keeps_unrelated"
            else "FORBIDDEN draft."
        )
        attempt1 = ReplyDispatch(
            _context(attempt=1),
            ReplyPolicyOverride(
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
                policy_revision="rev-1",
            ),
            first_hooks,
        )
        attempt2 = ReplyDispatch(
            _context(attempt=2),
            ReplyPolicyOverride(
                direct_reply=retry_direct,
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
                policy_revision="rev-2",
            ),
            second_hooks,
        )
        first_refresh = attempt1

    def refresh_fn(attempt: Literal[1, 2]) -> ReplyDispatch:
        return first_refresh if attempt == 1 else attempt2

    async def run() -> str:
        outcome = await qualified_reply_outcome(
            attempt1,
            generate,
            refresh_fn,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return outcome.text

    assert asyncio.run(run()) == "Lexical fallback."
    if case == "generated_vetoed_generated_retry_keeps_unrelated":
        assert gen_calls == 1


@pytest.mark.parametrize(
    "case",
    [
        "direct_replacement_vetoed_fallback",
        "direct_replacement_vetoed_retry_clean",
        "generated_replacement_vetoed_fallback",
        "generated_replacement_vetoed_retry_clean",
        "generated_stateful_aborter_flip_before_release",
    ],
)
def test_round6_qualified_reply_replacement_and_stateful_aborter_vetoed(
    case: Literal[
        "direct_replacement_vetoed_fallback",
        "direct_replacement_vetoed_retry_clean",
        "generated_replacement_vetoed_fallback",
        "generated_replacement_vetoed_retry_clean",
        "generated_stateful_aborter_flip_before_release",
    ],
) -> None:
    reject_state = {"flipped": False}

    def aborter(_ctx: ReplyPolicyContext, text: str) -> bool:
        if "FORBIDDEN_REPL" in text:
            return True
        return reject_state["flipped"] and "FLIP_ME" in text

    async def qualify(draft: ReplyDraft) -> ReplyQualification:
        if "CLEAN" in draft.text:
            return ReplyQualification(approved=True)
        return ReplyQualification(
            approved=False,
            replacement="FORBIDDEN_REPL",
            safety_action=True,
        )

    is_direct = case.startswith("direct_")
    is_retry_clean = case.endswith("_retry_clean")
    is_flip = case == "generated_stateful_aborter_flip_before_release"

    hooks = (
        (WorkerPolicy(abort_draft_prefix=aborter),)
        if is_flip
        else (WorkerPolicy(abort_draft_prefix=aborter, qualify_reply=qualify),)
    )
    attempt1 = ReplyDispatch(
        _context(attempt=1),
        ReplyPolicyOverride(
            direct_reply="Initial direct." if is_direct else None,
            requires_draft_qualification=not is_flip,
            fallback_reply="Safe fallback.",
            policy_revision="rev-1",
        ),
        hooks,
    )
    attempt2 = ReplyDispatch(
        _context(attempt=2),
        ReplyPolicyOverride(
            direct_reply=("CLEAN direct." if is_retry_clean else "Initial direct.")
            if is_direct
            else None,
            requires_draft_qualification=not is_flip,
            fallback_reply="Safe fallback.",
            policy_revision="rev-1",
        ),
        hooks,
    )
    gen_calls = 0

    async def generate(dispatch: ReplyDispatch) -> str:
        nonlocal gen_calls
        gen_calls += 1
        if is_flip:
            return "FLIP_ME draft."
        if dispatch.context.attempt == 2 and is_retry_clean:
            return "CLEAN generated."
        return "Initial generated."

    def refresh(attempt: Literal[1, 2]) -> ReplyDispatch:
        if is_flip:
            reject_state["flipped"] = True
        return attempt1 if attempt == 1 else attempt2

    async def run() -> tuple[str, bool]:
        outcome = await qualified_reply_outcome(
            attempt1,
            generate,
            refresh,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return outcome.text, outcome.safety_action

    text, safety_action = asyncio.run(run())
    if is_retry_clean:
        assert text == ("CLEAN direct." if is_direct else "CLEAN generated.")
        assert safety_action is True
    else:
        assert text == "Safe fallback."
        if not is_flip:
            assert safety_action is True
    if not is_direct and not is_flip:
        assert gen_calls == 2


@pytest.mark.parametrize("pooled", [True, False])
@pytest.mark.parametrize("close_kind", ["hang_cancel", "catch_and_suspend_finally"])
@pytest.mark.parametrize("entry", ["generator_aclose", "response_aclose"])
def test_round6_explicit_http_stream_aclose_bounded_without_caller_cancel(
    pooled: bool,
    close_kind: Literal["hang_cancel", "catch_and_suspend_finally"],
    entry: Literal["generator_aclose", "response_aclose"],
    other_client_loop: asyncio.AbstractEventLoop,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import TracebackType

    from therapy.dialogue import llm_transport as llm_transport_mod

    if not pooled:
        monkeypatch.setattr(llm_transport_mod, "_client_loop", other_client_loop)
    monkeypatch.setattr(llm_transport_mod, "_STREAM_CLOSE_GRACE_S", 0.05, raising=False)
    monkeypatch.setattr(llm_transport_mod, "outbound_tls_context", lambda: False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    finally_entered = asyncio.Event()
    unblock_finally = asyncio.Event()
    client_closed = asyncio.Event()
    inner_cancelled = False
    close_order: list[str] = []

    class _SlowCloseStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse_data({"choices": [{"delta": {"content": "Hi"}}]})
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            nonlocal inner_cancelled
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                inner_cancelled = True
                if close_kind == "hang_cancel":
                    close_order.append("response")
                    raise
            if close_kind == "catch_and_suspend_finally":
                try:
                    return
                finally:
                    finally_entered.set()
                    await unblock_finally.wait()
                    close_order.append("response")

    real_aexit = httpx.AsyncHTTPTransport.__aexit__
    real_aclose = httpx.AsyncHTTPTransport.aclose

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_SlowCloseStream(),
            headers={"content-type": "text/event-stream"},
        )

    async def tracked_aexit(
        transport: httpx.AsyncHTTPTransport,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        assert "response" in close_order
        await real_aexit(transport, exc_type, exc_value, traceback)
        close_order.append("client")
        client_closed.set()

    async def tracked_aclose(transport: httpx.AsyncHTTPTransport) -> None:
        assert "response" in close_order
        await real_aclose(transport)
        close_order.append("client")
        client_closed.set()

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__aexit__", tracked_aexit)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "aclose", tracked_aclose)

    route = LLMRoute(
        provider="openai_compatible",
        model="compat-model",
        model_revision="compat-model",
        api_key="compat-key",
        base_url="https://compat.invalid/v1",
        credential_ref="compat-ref" if pooled else None,
        credential_generation="g1" if pooled else "",
        retention_policy="zero_retention",
    )
    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            capture_policy=CapturePolicy(metadata_only=True, template_id="compat"),
            policy_revision="r1",
            requires_draft_qualification=False,
        ),
        (WorkerPolicy(admit_provider=lambda _ctx, _ident: True),),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)

    async def run() -> float:
        try:
            with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
                if entry == "generator_aclose":
                    stream = stream_policy_reply(
                        lambda: [{"role": "user", "content": "Hi"}], route,
                    )
                    first = await anext(stream)
                    assert first == "Hi"
                    started = asyncio.get_running_loop().time()
                    await asyncio.wait_for(stream.aclose(), timeout=0.4)
                    elapsed = asyncio.get_running_loop().time() - started
                else:
                    async with llm_transport_mod.open_completion_stream(
                        "https://compat.invalid/v1/chat/completions",
                        {"model": "compat-model", "stream": True},
                        None,
                        route=route,
                    ) as response:
                        started = asyncio.get_running_loop().time()
                        await asyncio.wait_for(response.aclose(), timeout=0.4)
                        elapsed = asyncio.get_running_loop().time() - started
                assert inner_cancelled is True
                if close_kind == "catch_and_suspend_finally":
                    assert finally_entered.is_set() is True
                    assert close_order == []
                    if pooled:
                        await asyncio.wait_for(llm_transport_mod.close_llm_clients(), timeout=0.2)
                        assert close_order == []
                    unblock_finally.set()
                    await asyncio.wait_for(client_closed.wait(), timeout=0.5)
                    assert close_order == ["response", "client"]
                else:
                    if pooled:
                        await asyncio.wait_for(llm_transport_mod.close_llm_clients(), timeout=0.2)
                    await asyncio.wait_for(client_closed.wait(), timeout=0.5)
                    assert close_order == ["response", "client"]
                return elapsed
        finally:
            unblock_finally.set()
            await llm_transport_mod.close_llm_clients()

    elapsed = asyncio.run(run())
    assert elapsed >= 0.04
    assert elapsed < 0.35


def test_round7_explicit_aclose_shares_single_grace_across_response_and_unpooled_client(
    other_client_loop: asyncio.AbstractEventLoop,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit `stream_policy_reply().aclose()` must share one grace deadline across
    a stalled response close and a stalled unpooled client close instead of spending
    two consecutive grace periods, while keeping response-before-client close order."""
    from types import TracebackType

    from therapy.dialogue import llm_transport as llm_transport_mod

    grace_s = 0.10
    monkeypatch.setattr(llm_transport_mod, "_client_loop", other_client_loop)
    monkeypatch.setattr(llm_transport_mod, "_STREAM_CLOSE_GRACE_S", grace_s, raising=False)
    monkeypatch.setattr(llm_transport_mod, "outbound_tls_context", lambda: False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    close_order: list[str] = []
    client_cancelled = False

    class _StalledResponseStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse_data({"choices": [{"delta": {"content": "Hi"}}]})
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                close_order.append("response")
                raise

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_StalledResponseStream(),
            headers={"content-type": "text/event-stream"},
        )

    async def stalled_client_aexit(
        _transport: httpx.AsyncHTTPTransport,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> None:
        nonlocal client_cancelled
        assert close_order == ["response"], f"client closed before response: {close_order}"
        close_order.append("client_start")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            client_cancelled = True
            close_order.append("client_cancelled")
            raise

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__aexit__", stalled_client_aexit)

    route = LLMRoute(
        provider="openai_compatible",
        model="compat-model",
        model_revision="compat-model",
        api_key="compat-key",
        base_url="https://compat.invalid/v1",
        credential_ref=None,
        credential_generation="",
        retention_policy="zero_retention",
    )
    dispatch = ReplyDispatch(
        _context(),
        ReplyPolicyOverride(
            capture_policy=CapturePolicy(metadata_only=True, template_id="compat"),
            policy_revision="r1",
            requires_draft_qualification=False,
        ),
        (WorkerPolicy(admit_provider=lambda _ctx, _ident: True),),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: dispatch.hooks)

    async def run() -> float:
        with reply_dispatch_scope(dispatch), llm_request_scope("acct-1", "chat"):
            stream = stream_policy_reply(
                lambda: [{"role": "user", "content": "Hi"}], route,
            )
            assert await anext(stream) == "Hi"
            started = asyncio.get_running_loop().time()
            await asyncio.wait_for(stream.aclose(), timeout=1.0)
            return asyncio.get_running_loop().time() - started

    elapsed = asyncio.run(run())
    assert elapsed >= 0.08
    assert elapsed < 0.17, (
        f"stream.aclose() spent {elapsed:.3f}s (two grace periods instead of one {grace_s:.2f}s deadline)"
    )
    assert close_order[0] == "response"
    assert "client_start" in close_order
    assert client_cancelled is True


def test_round8_ollama_fallback_retry_gets_fresh_shared_close_deadline(
    other_client_loop: asyncio.AbstractEventLoop,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Ollama compat retries after a 400 rejecting `reasoning_effort`, closing
    the 400 body during `aread()` must not consume the retry close grace deadline,
    and the retry response and eventual unpooled client close must share one exact
    fresh deadline (not two independent grace periods)."""
    from types import TracebackType

    from therapy.dialogue import llm_transport as llm_transport_mod

    grace_s = 0.12
    retry_close_s = 0.06
    monkeypatch.setattr(llm_transport_mod, "_client_loop", other_client_loop)
    monkeypatch.setattr(llm_transport_mod, "_STREAM_CLOSE_GRACE_S", grace_s, raising=False)
    monkeypatch.setattr(llm_transport_mod, "outbound_tls_context", lambda: False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    calls = 0
    retry_close_completed = False
    retry_close_cancelled = False
    close_order: list[str] = []
    client_wait_s = -1.0
    recorded_deadlines: list[tuple[bool, float | None]] = []

    orig_await_close = llm_transport_mod._await_shielded_close  # pyright: ignore[reportPrivateUsage]

    async def spy_await_close(
        awaitable: object,
        *,
        grace_s: float | None = None,
        close_deadline: list[float | None] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> object:
        is_client_close = client is None
        try:
            return await orig_await_close(
                awaitable,  # type: ignore[arg-type]
                grace_s=grace_s,
                close_deadline=close_deadline,
                client=client,
            )
        finally:
            recorded_deadlines.append(
                (is_client_close, None if close_deadline is None else close_deadline[0])
            )

    monkeypatch.setattr(llm_transport_mod, "_await_shielded_close", spy_await_close)

    class _RetryStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse_data({"choices": [{"delta": {"content": "Ok"}}]})

        async def aclose(self) -> None:
            nonlocal retry_close_completed, retry_close_cancelled
            try:
                await asyncio.sleep(retry_close_s)
                retry_close_completed = True
                close_order.append("retry_response")
            except asyncio.CancelledError:
                retry_close_cancelled = True
                raise

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            class _ErrStream(httpx.AsyncByteStream):
                async def __aiter__(self) -> AsyncIterator[bytes]:
                    yield b'{"error": {"message": "unknown field: reasoning_effort"}}'

                async def aclose(self) -> None:
                    await asyncio.sleep(0)

            return httpx.Response(
                400,
                stream=_ErrStream(),
                headers={"content-type": "application/json"},
            )
        return httpx.Response(
            200,
            stream=_RetryStream(),
            headers={"content-type": "text/event-stream"},
        )

    async def tracked_aexit(
        transport: httpx.AsyncHTTPTransport,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        nonlocal client_wait_s
        del transport, exc_type, exc_value, traceback
        close_order.append("client")
        entered = asyncio.get_running_loop().time()
        try:
            await asyncio.Event().wait()
        finally:
            client_wait_s = asyncio.get_running_loop().time() - entered

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__aexit__", tracked_aexit)

    route = LLMRoute(
        provider="ollama",
        model="llama3.2",
        model_revision="llama3.2",
        api_key="",
        base_url="http://127.0.0.1:11434/v1",
        credential_ref=None,
        credential_generation="",
    )

    async def run() -> float:
        with llm_request_scope("acct-1", "chat"):
            async with llm_transport_mod.open_completion_stream(
                "http://127.0.0.1:11434/v1/chat/completions",
                {"model": "llama3.2", "stream": True, "reasoning_effort": "low"},
                None,
                route=route,
                ollama_compat=True,
            ) as response:
                # Stream longer than the original 400 close grace window.
                await asyncio.sleep(0.15)
                close_started = asyncio.get_running_loop().time()
                data = await response.aread()
                assert b"Ok" in data
            return asyncio.get_running_loop().time() - close_started

    total_close_elapsed = asyncio.run(run())
    assert calls == 2
    assert retry_close_completed is True, (
        f"retry close was cancelled (cancelled={retry_close_cancelled})"
    )
    assert retry_close_cancelled is False
    assert close_order == ["retry_response", "client"]
    # Initial 400 close established an earlier deadline; retry stream + client close
    # must share one strictly newer deadline.
    initial_deadline = recorded_deadlines[0][1]
    assert initial_deadline is not None
    client_deadlines = [dl for is_client, dl in recorded_deadlines if is_client]
    assert len(client_deadlines) == 1
    client_deadline = client_deadlines[0]
    assert client_deadline is not None
    assert client_deadline > initial_deadline
    retry_deadlines = [dl for is_client, dl in recorded_deadlines[1:] if not is_client]
    assert retry_deadlines
    assert all(dl == client_deadline for dl in retry_deadlines), recorded_deadlines
    assert 0.0 <= client_wait_s < 0.10, (
        f"unpooled client close got independent grace: {client_wait_s:.3f}s (grace={grace_s:.2f}s)"
    )
    assert total_close_elapsed < 0.165, (
        f"retry + unpooled client close exceeded single {grace_s:.2f}s grace: {total_close_elapsed:.3f}s"
    )


@pytest.mark.parametrize(
    ("provider", "retention", "logging_disabled", "fallback", "expected"),
    [
        ("kokoro", None, False, False, True),
        (None, None, False, False, False),
        (None, None, False, True, True),
        ("elevenlabs", None, True, True, False),
        ("elevenlabs", "standard", True, True, False),
        ("elevenlabs", "zero_retention", False, True, False),
        ("elevenlabs", "zero_retention", True, False, True),
        ("elevenlabs", "zero_retention_cache_approved", True, False, True),
        ("custom", "zero_retention", True, True, False),
    ],
)
def test_voice_speculation_requires_local_or_enforced_zero_retention(
    provider: str | None, retention: str | None, logging_disabled: bool,
    fallback: bool, expected: bool,
) -> None:
    from typing import cast

    from therapy.extensions import RetentionPolicy, TTSRoute
    from therapy.integrations.pipecat import pipeline
    from therapy.speech.providers import ElevenLabsProvider, SpeechProvider

    speech: SpeechProvider | None = None
    route: TTSRoute | None = None
    if provider == "kokoro":
        route = TTSRoute("kokoro", allow_local_fallback=fallback)
    elif provider in ("elevenlabs", "custom"):
        speech = (
            ElevenLabsProvider("stub", zero_retention_params={"enable_logging": not logging_disabled})
            if provider == "elevenlabs" else cast(SpeechProvider, object())
        )
        if retention is not None:
            route = TTSRoute(
                "elevenlabs", retention_policy=cast(RetentionPolicy, retention),
                allow_local_fallback=fallback,
            )
    assert pipeline.tts_route_is_zdr_or_local(
        route, speech, allow_local_fallback=fallback, language="en", persona="luna",
    ) is expected


@pytest.mark.parametrize("language", ["en", "es", "pt"])
def test_continuation_instruction_identifies_words_already_heard(language: str) -> None:
    from therapy.dialogue.policy import continuation_prompt_note

    prefix = "I hear you."
    note = continuation_prompt_note(prefix, language)
    assert note.count(prefix) == 1
    assert note != prefix
    if language != "en":
        assert note != continuation_prompt_note(prefix)


def test_interruption_mapping_covers_every_gate_truncation_reason() -> None:
    import ast
    import inspect

    from therapy.dialogue import egress_gate
    from therapy.integrations.pipecat import pipeline

    reasons: set[str] = set()
    for node in ast.walk(ast.parse(inspect.getsource(egress_gate))):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "ReleaseComplete":
            continue
        args = {arg.arg: arg.value for arg in node.keywords}
        truncated = args.get("truncated")
        if not isinstance(truncated, ast.Constant) or truncated.value is not True:
            continue
        reasons.update(
            value.value for value in ast.walk(args["reason"])
            if isinstance(value, ast.Constant) and isinstance(value.value, str)
        )

    mapping = pipeline._GATE_TRUNCATION_INTERRUPTED_REASON  # pyright: ignore[reportPrivateUsage]
    assert mapping.keys() == reasons
    assert {reason: value for reason, value in mapping.items() if value is not None} == {
        "deadline_exceeded": "deadline", "provider_unavailable": "error",
        "tail_failed": "error", "tail_regen_failed": "error", "gate_failed": "error",
    }
