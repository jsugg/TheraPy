from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from typing import Any, cast

import httpx
import pytest

from therapy import extensions
from therapy import inference_routing as routing
from therapy.dialogue import llm_transport, responder
from therapy.dialogue.dispatch import ReplyDispatch, reply_dispatch_scope
from therapy.dialogue.llm_transport import denial_from_response, llm_request_scope
from therapy.extensions import (
    InferenceRouteUnavailable,
    LLMRoute,
    LLMUsageReport,
    ProviderIdentity,
    ProviderQuotaOrAuthError,
    ReplyPolicyContext,
    ReplyPolicyOverride,
    WorkerPolicy,
)
from therapy.integrations.pipecat.observability import (
    MetricsFrameAdapter,
    _provider_denial,  # pyright: ignore[reportPrivateUsage]
)
from therapy.integrations.pipecat.pipeline import make_llm_service
from therapy.memory import summarizer

_ANTHROPIC_LOW_CREDIT_BODY = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": (
            "Your credit balance is too low to access the Anthropic API. "
            "Please go to Plans & Billing to upgrade or purchase credits."
        ),
    },
}


def _anthropic_route(
    ref: str,
    api_key: str,
    *,
    generation: str = "gen1",
    stamp: str = "stamp1",
    pool: bool = True,
) -> LLMRoute:
    return LLMRoute(
        "anthropic",
        "claude-opus-5-5",
        api_key=api_key,
        credential_ref=ref,
        credential_generation=generation,
        base_url="https://api.anthropic.com",
        retention_policy="standard",
        allow_opaque_failover=False,
        route_id="juliana-chat",
        route_revision="1",
        route_stamp=stamp,
        credential_pool=pool,
    )


def _reply_dispatch(policy: WorkerPolicy, account: str = "owner") -> ReplyDispatch:
    return ReplyDispatch(
        ReplyPolicyContext(
            account_id=account,
            session_id="sess-1",
            locale="en",
            country=None,
            style="standard",
            style_user_set=False,
        ),
        ReplyPolicyOverride(allow_opaque_failover=False),
        (policy,),
    )


def test_llm_alternate_keeps_route_invariants_and_rechecks_both_stamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1")
    alternate = replace(
        original,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    valid = {"s1", "s2"}
    paused: set[str] = set()
    policy = WorkerPolicy(
        is_route_current=lambda account, slot, stamp: account == "owner" and slot == "chat" and stamp in valid,
        is_credential_available=lambda slot, ref, gen: slot == "llm" and ref not in paused,
    )
    monkeypatch.setattr(routing.extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(routing.extensions, "_extensions", ())

    for candidate in (
        alternate,
        original,
        replace(alternate, model="claude-sonnet-5-5"),
        replace(alternate, base_url="https://other.example"),
        replace(alternate, retention_policy="zero_retention"),
        replace(alternate, credential_pool=False),
        replace(alternate, api_key=None),
        replace(alternate, route_id="different-chat"),
        replace(alternate, allow_opaque_failover=True),
    ):
        def _resolve(_account: str, _purpose: str, value: LLMRoute = candidate) -> LLMRoute:
            return value

        monkeypatch.setattr(routing, "resolve_llm", _resolve)
        result = routing.alternate_llm_route("owner", "chat", original)
        assert result is (alternate if candidate is alternate else None)

    def _resolve_alternate(_account: str, _purpose: str) -> LLMRoute:
        return alternate

    monkeypatch.setattr(routing, "resolve_llm", _resolve_alternate)
    assert routing.alternate_llm_route("someone-else", "chat", original) is None
    assert routing.alternate_llm_route("owner", "background", original) is None
    assert routing.alternate_llm_route("owner", "chat", replace(original, credential_pool=False)) is None
    assert routing.alternate_llm_route("owner", "chat", original, tried={("org2-outlook", "g2")}) is None

    paused.add("org2-outlook")
    assert routing.alternate_llm_route("owner", "chat", original) is None
    paused.clear()

    for stamp in ("s1", "s2"):
        valid.remove(stamp)
        assert routing.alternate_llm_route("owner", "chat", original) is None
        valid.add(stamp)


def test_same_pooled_llm_route_accepts_only_pooled_credential_swap() -> None:
    first = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1")
    second = replace(
        first,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    assert routing.same_pooled_llm_route(first, second)
    assert not routing.same_pooled_llm_route(first, replace(second, model="claude-sonnet-5-5"))
    assert not routing.same_pooled_llm_route(first, replace(second, retention_policy="zero_retention"))
    assert not routing.same_pooled_llm_route(first, replace(second, credential_pool=False))
    assert not routing.same_pooled_llm_route(
        replace(first, credential_pool=False), replace(second, credential_pool=False)
    )


def test_anthropic_400_credit_balance_classified_as_402_denial() -> None:
    low_credit = httpx.Response(400, json=_ANTHROPIC_LOW_CREDIT_BODY)
    denial = denial_from_response(low_credit)
    assert denial is not None
    assert denial.status == 402
    assert "credit balance" not in str(denial).casefold()

    workspace_limit = httpx.Response(
        400,
        json={
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": (
                    "You have reached your specified workspace API usage limits. "
                    "You will regain access on 2027-01-01 at 00:00 UTC."
                ),
            },
        },
    )
    ws_denial = denial_from_response(workspace_limit)
    assert ws_denial is not None
    assert ws_denial.status == 402
    assert "usage limits" not in str(ws_denial).casefold()

    ordinary_400 = httpx.Response(
        400,
        json={"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens must be positive"}},
    )
    assert denial_from_response(ordinary_400) is None

    from pipecat.frames.frames import ErrorFrame

    class _FakeBadRequest(Exception):
        status_code = 400
        body = _ANTHROPIC_LOW_CREDIT_BODY
        response = low_credit

    frame_denial = _provider_denial(ErrorFrame(error="BadRequest", exception=_FakeBadRequest()))
    assert isinstance(frame_denial, ProviderQuotaOrAuthError)
    assert frame_denial.status == 402


def test_anthropic_complete_fails_over_on_400_low_credit_and_bills_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1")
    reserve = replace(
        primary,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    paused: set[str] = set()
    reported: list[tuple[str, str, str, int]] = []
    admitted: list[str | None] = []
    usage_reports: list[LLMUsageReport] = []
    sent_keys: list[str] = []

    def resolve_llm(_account: str, _purpose: str) -> LLMRoute:
        return primary if primary.credential_ref not in paused else reserve

    def report_status(slot: str, ref: str, gen: str, status: int, _retry: float | None) -> None:
        reported.append((slot, ref, gen, status))
        paused.add(ref)

    def admit(_ctx: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        admitted.append(identity.credential_ref)
        expected = primary if identity.credential_ref == primary.credential_ref else reserve
        assert expected.api_key is not None
        return bool(identity.credential_matches and identity.credential_matches(expected.api_key.encode()))

    policy = WorkerPolicy(
        resolve_llm=resolve_llm,
        admit_provider=admit,
        is_route_current=lambda _a, _s, stamp: stamp in {"s1", "s2"},
        is_credential_available=lambda _s, ref, _g: ref not in paused,
        report_provider_status=report_status,
        record_llm_usage=usage_reports.append,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.headers.get("x-api-key", "")
        sent_keys.append(key)
        if key == "sk-ant-org1":
            return httpx.Response(400, json=_ANTHROPIC_LOW_CREDIT_BODY)
        return httpx.Response(
            200,
            json={
                "id": "msg_ok",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "Hello from org 2"}],
                "usage": {"input_tokens": 12, "output_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_transport, "_new_client", lambda: httpx.AsyncClient(transport=transport))

    async def scenario() -> str:
        await llm_transport.close_llm_clients()
        try:
            with reply_dispatch_scope(_reply_dispatch(policy)), llm_request_scope("owner", "chat"):
                return await responder.complete_policy_reply(
                    lambda: [{"role": "user", "content": "Hi"}],
                    primary,
                )
        finally:
            await llm_transport.close_llm_clients()

    reply = asyncio.run(scenario())
    assert reply == "Hello from org 2"
    assert sent_keys == ["sk-ant-org1", "sk-ant-org2"]
    assert reported == [("llm", "org1-juliana", "g1", 402)]
    assert admitted == ["org1-juliana", "org2-outlook"]
    assert len(usage_reports) == 1
    assert usage_reports[0].credential_ref == "org2-outlook"
    assert usage_reports[0].input_tokens == 12
    assert usage_reports[0].output_tokens == 5


def test_anthropic_complete_fails_over_when_primary_paused_before_send_and_stops_when_all_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1")
    reserve = replace(
        primary,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    paused: set[str] = {"org1-juliana"}
    sent_keys: list[str] = []

    policy = WorkerPolicy(
        resolve_llm=lambda _a, _p: primary if "org1-juliana" not in paused else reserve,
        admit_provider=lambda _ctx, ident: ident.credential_ref in {"org1-juliana", "org2-outlook"},
        is_route_current=lambda _a, _s, stamp: stamp in {"s1", "s2"},
        is_credential_available=lambda _s, ref, _g: ref not in paused,
        report_provider_status=lambda _s, ref, _g, _st, _r: paused.add(ref),
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())

    def handler(request: httpx.Request) -> httpx.Response:
        sent_keys.append(request.headers.get("x-api-key", ""))
        return httpx.Response(400, json=_ANTHROPIC_LOW_CREDIT_BODY)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_transport, "_new_client", lambda: httpx.AsyncClient(transport=transport))

    async def scenario() -> None:
        await llm_transport.close_llm_clients()
        try:
            with reply_dispatch_scope(_reply_dispatch(policy)), llm_request_scope("owner", "chat"):
                await responder.complete_policy_reply(
                    lambda: [{"role": "user", "content": "Hi"}],
                    primary,
                )
        finally:
            await llm_transport.close_llm_clients()

    with pytest.raises(ProviderQuotaOrAuthError) as exc_info:
        asyncio.run(scenario())
    assert exc_info.value.status == 402
    assert sent_keys == ["sk-ant-org2"]
    assert paused == {"org1-juliana", "org2-outlook"}


def test_anthropic_stream_fails_over_on_400_low_credit_before_first_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1")
    reserve = replace(
        primary,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    paused: set[str] = set()
    usage_reports: list[LLMUsageReport] = []
    sent_keys: list[str] = []

    policy = WorkerPolicy(
        resolve_llm=lambda _a, _p: primary if primary.credential_ref not in paused else reserve,
        admit_provider=lambda _ctx, ident: ident.credential_ref in {"org1-juliana", "org2-outlook"},
        is_route_current=lambda _a, _s, stamp: stamp in {"s1", "s2"},
        is_credential_available=lambda _s, ref, _g: ref not in paused,
        report_provider_status=lambda _s, ref, _g, _st, _r: paused.add(ref),
        record_llm_usage=usage_reports.append,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())

    sse = "".join(
        f"event: {ev}\ndata: {json.dumps(data)}\n\n"
        for ev, data in [
            ("message_start", {"type": "message_start", "message": {"model": "claude-opus-5-5", "usage": {"input_tokens": 9}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Streamed "}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "from org 2"}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}}),
            ("message_stop", {"type": "message_stop"}),
        ]
    ).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.headers.get("x-api-key", "")
        sent_keys.append(key)
        if key == "sk-ant-org1":
            return httpx.Response(400, json=_ANTHROPIC_LOW_CREDIT_BODY)
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_transport, "_new_client", lambda: httpx.AsyncClient(transport=transport))

    async def scenario() -> list[str]:
        await llm_transport.close_llm_clients()
        chunks: list[str] = []
        try:
            with reply_dispatch_scope(_reply_dispatch(policy)), llm_request_scope("owner", "chat"):
                async for delta in responder.stream_policy_reply(
                    lambda: [{"role": "user", "content": "Hi"}],
                    primary,
                ):
                    chunks.append(delta)
            return chunks
        finally:
            await llm_transport.close_llm_clients()

    chunks = asyncio.run(scenario())
    assert "".join(chunks) == "Streamed from org 2"
    assert sent_keys == ["sk-ant-org1", "sk-ant-org2"]
    assert len(usage_reports) == 1
    assert usage_reports[0].credential_ref == "org2-outlook"


def test_background_summarizer_fails_over_and_bills_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = replace(
        _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1"),
        route_id="juliana-background",
    )
    reserve = replace(
        primary,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    paused: set[str] = set()
    usage_reports: list[LLMUsageReport] = []
    sent_keys: list[str] = []

    policy = WorkerPolicy(
        resolve_llm=lambda _a, _p: primary if primary.credential_ref not in paused else reserve,
        admit_provider=lambda _ctx, ident: ident.credential_ref in {"org1-juliana", "org2-outlook"},
        is_route_current=lambda _a, slot, stamp: slot == "background" and stamp in {"s1", "s2"},
        is_credential_available=lambda _s, ref, _g: ref not in paused,
        report_provider_status=lambda _s, ref, _g, _st, _r: paused.add(ref),
        record_llm_usage=usage_reports.append,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.headers.get("x-api-key", "")
        sent_keys.append(key)
        if key == "sk-ant-org1":
            return httpx.Response(400, json=_ANTHROPIC_LOW_CREDIT_BODY)
        return httpx.Response(
            200,
            json={
                "id": "msg_bg",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "Summary from org 2"}],
                "usage": {"input_tokens": 20, "output_tokens": 7},
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_transport, "_new_client", lambda: httpx.AsyncClient(transport=transport))

    async def scenario() -> str:
        await llm_transport.close_llm_clients()
        try:
            return await summarizer.complete("Summarize.", "user (en, voice): Hello", account_id="owner")
        finally:
            await llm_transport.close_llm_clients()

    text = asyncio.run(scenario())
    assert text == "Summary from org 2"
    assert sent_keys == ["sk-ant-org1", "sk-ant-org2"]
    assert len(usage_reports) == 1
    assert usage_reports[0].credential_ref == "org2-outlook"
    assert usage_reports[0].purpose == "background"


def test_pipecat_routed_anthropic_service_swaps_client_and_updates_active_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anthropic import BadRequestError
    from pipecat.frames.frames import MetricsFrame
    from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
    from pipecat.observers.base_observer import FramePushed
    from pipecat.processors.frame_processor import FrameDirection

    primary = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1")
    reserve = replace(
        primary,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    paused: set[str] = set()
    reported: list[tuple[str, str, str, int]] = []
    usage_reports: list[LLMUsageReport] = []

    def _report_pipecat(slot: str, ref: str, gen: str, st: int, _r: float | None) -> None:
        reported.append((slot, ref, gen, st))
        paused.add(ref)

    policy = WorkerPolicy(
        resolve_llm=lambda _a, _p: primary if primary.credential_ref not in paused else reserve,
        is_route_current=lambda _a, _s, stamp: stamp in {"s1", "s2"},
        is_credential_available=lambda _s, ref, _g: ref not in paused,
        report_provider_status=_report_pipecat,
        record_llm_usage=usage_reports.append,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    created_keys: list[str] = []
    closed_keys: list[str] = []

    class _FakeMessages:
        def __init__(self, key: str) -> None:
            self._key = key

        async def create(self, **_kwargs: object) -> AsyncIterator[object]:
            created_keys.append(self._key)
            if self._key == "sk-ant-org1":
                req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
                resp = httpx.Response(400, json=_ANTHROPIC_LOW_CREDIT_BODY, request=req)
                raise BadRequestError("credit balance is too low", response=resp, body=_ANTHROPIC_LOW_CREDIT_BODY)

            async def _events() -> AsyncIterator[object]:
                yield type("Ev", (), {"type": "message_stop"})()

            return _events()

    class _FakeBeta:
        def __init__(self, key: str) -> None:
            self.messages = _FakeMessages(key)

    class _FakeAnthropicClient:
        def __init__(self, key: str) -> None:
            self.api_key = key
            self.beta = _FakeBeta(key)

        async def close(self) -> None:
            closed_keys.append(self.api_key)

    async def scenario() -> None:
        service = cast(Any, make_llm_service(primary, account_id="owner"))
        original_client = service._client
        await original_client.close()
        service._client = _FakeAnthropicClient("sk-ant-org1")
        def _build_fake_client(r: LLMRoute) -> _FakeAnthropicClient:
            return _FakeAnthropicClient(r.api_key or "")

        monkeypatch.setattr(
            service,
            "_build_client",
            cast(Callable[[LLMRoute], Any], _build_fake_client),
        )

        try:
            stream = await service._open_message_stream(
                service._client.beta.messages.create,
                {"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "Hi"}]},
            )
            events = [ev async for ev in cast(AsyncIterator[object], stream)]
            assert len(events) == 1
            assert created_keys == ["sk-ant-org1", "sk-ant-org2"]
            assert closed_keys == ["sk-ant-org1"]
            assert reported == [("llm", "org1-juliana", "g1", 402)]
            assert service.active_credential_ref == "org2-outlook"
            assert service.active_route == reserve

            adapter = MetricsFrameAdapter(
                "anthropic",
                account_id="owner",
                model="claude-opus-5-5",
                credential_ref="org1-juliana",
                route_id="juliana-chat",
            )
            frame = MetricsFrame(
                data=[
                    LLMUsageMetricsData(
                        processor=service.name,
                        model="claude-opus-5-5",
                        value=LLMTokenUsage(prompt_tokens=15, completion_tokens=6, total_tokens=21),
                    )
                ]
            )
            await adapter.on_push_frame(
                FramePushed(
                    source=service,
                    destination=service,
                    frame=frame,
                    direction=FrameDirection.DOWNSTREAM,
                    timestamp=0,
                )
            )
            await asyncio.sleep(0.05)
            assert len(usage_reports) == 1
            assert usage_reports[0].credential_ref == "org2-outlook"
        finally:
            await service.cleanup()
            assert "sk-ant-org2" in closed_keys

    asyncio.run(scenario())


def test_retry_llm_route_refuses_non_credential_unavailability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1")
    reserve = replace(
        primary,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    policy = WorkerPolicy(
        resolve_llm=lambda _a, _p: reserve,
        is_route_current=lambda _a, _s, _st: True,
        is_credential_available=lambda _s, _r, _g: True,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())

    assert routing.retry_llm_route("owner", "chat", primary, InferenceRouteUnavailable("route_revoked"), set()) is None
    assert routing.retry_llm_route("owner", "chat", primary, InferenceRouteUnavailable("not_admitted"), set()) is None
    assert (
        routing.retry_llm_route("owner", "chat", primary, InferenceRouteUnavailable("credential_unavailable"), set())
        == reserve
    )


def test_pooled_429_with_retry_after_fails_over_immediately_without_sleeping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1")
    reserve = replace(
        primary,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    paused: set[str] = set()
    reported: list[tuple[str, str, int, float | None]] = []
    slept: list[float] = []

    async def _no_sleep(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr(llm_transport.asyncio, "sleep", _no_sleep)
    def _report_429(slot: str, ref: str, _g: str, st: int, retry: float | None) -> None:
        reported.append((slot, ref, st, retry))
        paused.add(ref)

    policy = WorkerPolicy(
        resolve_llm=lambda _a, _p: primary if primary.credential_ref not in paused else reserve,
        admit_provider=lambda _ctx, ident: ident.credential_ref in {"org1-juliana", "org2-outlook"},
        is_route_current=lambda _a, _s, stamp: stamp in {"s1", "s2"},
        is_credential_available=lambda _s, ref, _g: ref not in paused,
        report_provider_status=_report_429,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("x-api-key") == "sk-ant-org1":
            return httpx.Response(429, headers={"retry-after": "3"}, json={"error": {"type": "rate_limit_error"}})
        return httpx.Response(
            200,
            json={
                "id": "msg_fast",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "Fast failover"}],
                "usage": {"input_tokens": 5, "output_tokens": 2},
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_transport, "_new_client", lambda: httpx.AsyncClient(transport=transport))

    async def scenario() -> str:
        await llm_transport.close_llm_clients()
        try:
            deadline = asyncio.get_running_loop().time() + 60.0
            with reply_dispatch_scope(_reply_dispatch(policy)), llm_request_scope("owner", "chat", deadline):
                return await responder.complete_policy_reply(
                    lambda: [{"role": "user", "content": "Hi"}],
                    primary,
                )
        finally:
            await llm_transport.close_llm_clients()

    assert asyncio.run(scenario()) == "Fast failover"
    assert slept == []
    assert reported == [("llm", "org1-juliana", 429, 3.0)]


def test_openai_compatible_complete_and_stream_fail_over_and_bill_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = LLMRoute(
        "openai_compatible",
        "gpt-5-mini",
        api_key="sk-oa-1",
        credential_ref="oa-primary",
        credential_generation="g1",
        base_url="https://api.openai.com/v1",
        retention_policy="standard",
        allow_opaque_failover=False,
        route_id="oa-chat",
        route_revision="1",
        route_stamp="s1",
        credential_pool=True,
    )
    reserve = replace(
        primary,
        api_key="sk-oa-2",
        credential_ref="oa-reserve",
        credential_generation="g2",
        route_stamp="s2",
    )
    paused: set[str] = set()
    usage_reports: list[LLMUsageReport] = []
    sent_auth: list[str] = []

    policy = WorkerPolicy(
        resolve_llm=lambda _a, _p: primary if primary.credential_ref not in paused else reserve,
        admit_provider=lambda _ctx, ident: ident.credential_ref in {"oa-primary", "oa-reserve"},
        is_route_current=lambda _a, _s, stamp: stamp in {"s1", "s2"},
        is_credential_available=lambda _s, ref, _g: ref not in paused,
        report_provider_status=lambda _s, ref, _g, _st, _r: paused.add(ref),
        record_llm_usage=usage_reports.append,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization", "")
        sent_auth.append(auth)
        if auth == "Bearer sk-oa-1":
            return httpx.Response(402, json={"error": {"message": "insufficient_quota"}})
        body = json.loads(request.content)
        if body.get("stream"):
            sse = (
                b'data: {"id":"1","choices":[{"delta":{"content":"Stream OA"}}]}\n\n'
                b'data: {"id":"1","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "id": "cmpl_1",
                "choices": [{"message": {"content": "Reply OA"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_transport, "_new_client", lambda: httpx.AsyncClient(transport=transport))

    async def scenario() -> tuple[str, str]:
        await llm_transport.close_llm_clients()
        try:
            with reply_dispatch_scope(_reply_dispatch(policy)), llm_request_scope("owner", "chat"):
                complete_text = await responder.complete_policy_reply(
                    lambda: [{"role": "user", "content": "Hi"}],
                    primary,
                )
            paused.clear()
            with reply_dispatch_scope(_reply_dispatch(policy)), llm_request_scope("owner", "chat"):
                parts = [
                    delta
                    async for delta in responder.stream_policy_reply(
                        lambda: [{"role": "user", "content": "Hi"}],
                        primary,
                    )
                ]
            return complete_text, "".join(parts)
        finally:
            await llm_transport.close_llm_clients()

    complete_text, stream_text = asyncio.run(scenario())
    assert complete_text == "Reply OA"
    assert stream_text == "Stream OA"
    assert sent_auth == ["Bearer sk-oa-1", "Bearer sk-oa-2", "Bearer sk-oa-1", "Bearer sk-oa-2"]
    assert [u.credential_ref for u in usage_reports] == ["oa-reserve", "oa-reserve"]


def test_non_pooled_route_does_not_fail_over_on_400_low_credit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1", pool=False)
    reported: list[tuple[str, str, int]] = []
    sent_keys: list[str] = []

    policy = WorkerPolicy(
        resolve_llm=lambda _a, _p: single,
        admit_provider=lambda _ctx, ident: ident.credential_ref == "org1-juliana",
        is_route_current=lambda _a, _s, stamp: stamp == "s1",
        is_credential_available=lambda _s, _r, _g: True,
        report_provider_status=lambda slot, ref, _g, st, _r: reported.append((slot, ref, st)),
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())

    def handler(request: httpx.Request) -> httpx.Response:
        sent_keys.append(request.headers.get("x-api-key", ""))
        return httpx.Response(400, json=_ANTHROPIC_LOW_CREDIT_BODY)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_transport, "_new_client", lambda: httpx.AsyncClient(transport=transport))

    async def scenario() -> None:
        await llm_transport.close_llm_clients()
        try:
            with reply_dispatch_scope(_reply_dispatch(policy)), llm_request_scope("owner", "chat"):
                await responder.complete_policy_reply(
                    lambda: [{"role": "user", "content": "Hi"}],
                    single,
                )
        finally:
            await llm_transport.close_llm_clients()

    with pytest.raises(ProviderQuotaOrAuthError) as exc_info:
        asyncio.run(scenario())
    assert exc_info.value.status == 402
    assert sent_keys == ["sk-ant-org1"]
    assert reported == [("llm", "org1-juliana", 402)]


def _anthropic_sse_bytes(events: list[tuple[str, dict[str, object]]]) -> bytes:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


def test_pipecat_anthropic_failover_with_memory_search_uses_new_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces P1-1 (failover + memory_search) and P1-2 (pause during search) with real AsyncAnthropic."""
    from anthropic import AsyncAnthropic

    from therapy.knowledge.memory_search import MemorySearch

    primary = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1")
    reserve = replace(
        primary,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    third = replace(
        primary,
        api_key="sk-ant-org3",
        credential_ref="org3-juansuggg",
        credential_generation="g3",
        route_stamp="s3",
    )
    paused: set[str] = set()
    sent_keys: list[str] = []

    def _resolve(_a: str, _p: str) -> LLMRoute:
        for route in (primary, reserve, third):
            if route.credential_ref not in paused:
                return route
        return primary

    def _report(_s: str, ref: str, _g: str, _st: int, _r: float | None) -> None:
        paused.add(ref)

    policy = WorkerPolicy(
        resolve_llm=_resolve,
        is_route_current=lambda _a, _s, stamp: stamp in {"s1", "s2", "s3"},
        is_credential_available=lambda _s, ref, _g: ref not in paused,
        report_provider_status=_report,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    tool_call_sse = _anthropic_sse_bytes([
        ("message_start", {"type": "message_start", "message": {"id": "m1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "tu_1", "name": "search_conversations", "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"query":"sleep"}'}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 3}}),
        ("message_stop", {"type": "message_stop"}),
    ])
    final_sse = _anthropic_sse_bytes([
        ("message_start", {"type": "message_start", "message": {"id": "m2", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 8, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Found it!"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 4}}),
        ("message_stop", {"type": "message_stop"}),
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.headers.get("x-api-key", "")
        sent_keys.append(key)
        if key == "sk-ant-org1":
            return httpx.Response(400, json=_ANTHROPIC_LOW_CREDIT_BODY)
        if key == "sk-ant-org2":
            return httpx.Response(200, content=tool_call_sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, content=final_sse, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(handler)

    def _build_real_client(target: LLMRoute) -> AsyncAnthropic:
        async def _check(_req: httpx.Request) -> None:
            await asyncio.to_thread(routing.require_credential, "llm", target.credential_ref, target.credential_generation)
            await asyncio.to_thread(routing.require_route_current, "owner", "chat", target.route_stamp)

        return AsyncAnthropic(
            api_key=target.api_key or "",
            base_url="https://api.anthropic.com",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=transport, event_hooks={"request": [_check]}),
        )

    async def scenario() -> list[str]:
        service = cast(Any, make_llm_service(primary, account_id="owner"))
        await service._client.close()
        service._client = _build_real_client(primary)
        monkeypatch.setattr(service, "_build_client", _build_real_client)

        async def _run_search(_args: object) -> str:
            # Simulate another worker pausing org2 mid-search (P1-2) while also exercising P1-1!
            paused.add("org2-outlook")
            return "Remembered sleep note"

        async def _memory_search(_asked: str) -> MemorySearch:
            return MemorySearch(_run_search, apology="sorry")

        service.memory_search = _memory_search
        try:
            stream = await service._create_message_stream(
                service._client.beta.messages.create,
                {
                    "model": "claude-opus-5-5",
                    "max_tokens": 64,
                    "stream": True,
                    "messages": [{"role": "user", "content": "What did I say about sleep?"}],
                },
            )
            texts: list[str] = []
            async for event in cast(AsyncIterator[Any], stream):
                if getattr(event, "type", None) == "content_block_delta":
                    text = getattr(getattr(event, "delta", None), "text", None)
                    if isinstance(text, str):
                        texts.append(text)
            assert service.active_credential_ref == "org3-juansuggg"
            return texts
        finally:
            await service.cleanup()

    texts = asyncio.run(scenario())
    assert "".join(texts) == "Found it!"
    assert sent_keys == ["sk-ant-org1", "sk-ant-org2", "sk-ant-org3"]


def test_pipecat_anthropic_and_openai_pre_send_paused_key_fails_over_on_real_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces P1-2 on both real AsyncAnthropic and real AsyncOpenAI when primary is already paused."""
    from anthropic import AsyncAnthropic
    from openai import AsyncOpenAI
    from pipecat.processors.aggregators.llm_context import LLMContext

    anth_primary = _anthropic_route("org1-juliana", "sk-ant-org1", generation="g1", stamp="s1")
    anth_reserve = replace(
        anth_primary,
        api_key="sk-ant-org2",
        credential_ref="org2-outlook",
        credential_generation="g2",
        route_stamp="s2",
    )
    oa_primary = LLMRoute(
        "openai_compatible",
        "gpt-5-mini",
        api_key="sk-oa-1",
        credential_ref="oa-primary",
        credential_generation="g1",
        base_url="https://api.openai.com/v1",
        retention_policy="standard",
        allow_opaque_failover=False,
        route_id="oa-chat",
        route_revision="1",
        route_stamp="s1",
        credential_pool=True,
    )
    oa_reserve = replace(
        oa_primary,
        api_key="sk-oa-2",
        credential_ref="oa-reserve",
        credential_generation="g2",
        route_stamp="s2",
    )

    paused: set[str] = {"org1-juliana", "oa-primary"}
    active_pair: list[tuple[LLMRoute, LLMRoute]] = [(anth_primary, anth_reserve)]

    def _resolve(_a: str, _p: str) -> LLMRoute:
        first, second = active_pair[0]
        return first if first.credential_ref not in paused else second

    policy = WorkerPolicy(
        resolve_llm=_resolve,
        is_route_current=lambda _a, _s, stamp: stamp in {"s1", "s2"},
        is_credential_available=lambda _s, ref, _g: ref not in paused,
        report_provider_status=lambda _s, ref, _g, _st, _r: paused.add(ref),
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    anth_sent: list[str] = []
    oa_sent: list[str] = []

    anth_sse = _anthropic_sse_bytes([
        ("message_start", {"type": "message_start", "message": {"id": "m3", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        ("message_stop", {"type": "message_stop"}),
    ])

    def anth_handler(request: httpx.Request) -> httpx.Response:
        anth_sent.append(request.headers.get("x-api-key", ""))
        return httpx.Response(200, content=anth_sse, headers={"content-type": "text/event-stream"})

    def oa_handler(request: httpx.Request) -> httpx.Response:
        oa_sent.append(request.headers.get("authorization", ""))
        sse = (
            b'data: {"id":"1","object":"chat.completion.chunk","created":0,"model":"gpt-5-mini","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    anth_transport = httpx.MockTransport(anth_handler)
    oa_transport = httpx.MockTransport(oa_handler)

    def _build_anth(target: LLMRoute) -> AsyncAnthropic:
        async def _check(_req: httpx.Request) -> None:
            await asyncio.to_thread(routing.require_credential, "llm", target.credential_ref, target.credential_generation)
            await asyncio.to_thread(routing.require_route_current, "owner", "chat", target.route_stamp)

        return AsyncAnthropic(
            api_key=target.api_key or "",
            base_url="https://api.anthropic.com",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=anth_transport, event_hooks={"request": [_check]}),
        )

    def _build_oa(target: LLMRoute) -> AsyncOpenAI:
        async def _check(_req: httpx.Request) -> None:
            await asyncio.to_thread(routing.require_credential, "llm", target.credential_ref, target.credential_generation)
            await asyncio.to_thread(routing.require_route_current, "owner", "chat", target.route_stamp)

        return AsyncOpenAI(
            api_key=target.api_key or "",
            base_url="https://api.openai.com/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=oa_transport, event_hooks={"request": [_check]}),
        )

    async def scenario() -> None:
        # 1. Real AsyncAnthropic with primary already paused before send.
        active_pair[0] = (anth_primary, anth_reserve)
        anth_svc = cast(Any, make_llm_service(anth_primary, account_id="owner"))
        await anth_svc._client.close()
        anth_svc._client = _build_anth(anth_primary)
        monkeypatch.setattr(anth_svc, "_build_client", _build_anth)
        try:
            stream = await anth_svc._create_message_stream(
                anth_svc._client.beta.messages.create,
                {"model": "claude-opus-5-5", "max_tokens": 16, "stream": True, "messages": [{"role": "user", "content": "Hi"}]},
            )
            _ = [ev async for ev in cast(AsyncIterator[object], stream)]
            assert anth_svc.active_credential_ref == "org2-outlook"
        finally:
            await anth_svc.cleanup()

        # 2. Real AsyncOpenAI with primary already paused before send.
        active_pair[0] = (oa_primary, oa_reserve)
        oa_svc = cast(Any, make_llm_service(oa_primary, account_id="owner"))
        await oa_svc._client.close()
        oa_svc._client = _build_oa(oa_primary)
        monkeypatch.setattr(oa_svc, "_build_client", _build_oa)
        try:
            oa_stream = await oa_svc.get_chat_completions(LLMContext(messages=[{"role": "user", "content": "Hi"}]))
            chunks = [chunk async for chunk in oa_stream]
            assert chunks
            assert oa_svc.active_credential_ref == "oa-reserve"
        finally:
            await oa_svc.cleanup()

    asyncio.run(scenario())
    assert anth_sent == ["sk-ant-org2"]
    assert oa_sent == ["Bearer sk-oa-2"]
