# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from therapy import extensions
from therapy.acceptance import AcceptanceEmbedding
from therapy.dialogue.styles import ConversationStyle
from therapy.dialogue.text_turn import TextTurnService
from therapy.extensions import ReplyDraft, WorkerPolicy
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore

if TYPE_CHECKING:
    from tests.suites.integration.test_voice_turn_pipeline import _AppMessageHandler


pytestmark = pytest.mark.integration


def test_rejected_http_reply_never_reaches_commit_or_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drafts: list[ReplyDraft] = []

    async def qualify(draft: ReplyDraft) -> bool:
        drafts.append(draft)
        return draft.text == "Approved reply."

    class Responder:
        calls = 0

        async def respond(self, *_args: object, **_kwargs: object) -> str:
            self.calls += 1
            return "Synthetic rejected draft." if self.calls == 1 else "Approved reply."

    monkeypatch.setattr(
        extensions, "worker_policies", lambda: (WorkerPolicy(qualify_reply=qualify),),
        raising=False,
    )
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    service = TextTurnService(
        store=store,
        model=model,
        context=ContextAssembler(model, store, embedder=AcceptanceEmbedding()),
        responder=Responder(),
    )
    result = asyncio.run(service.turn("I am here.", "en"))

    assert result.reply == "Approved reply."
    assert [draft.attempt for draft in drafts] == [1, 2]
    assert drafts[0].attempt_token != drafts[1].attempt_token
    assert "Synthetic rejected draft." not in str(
        store.resolved_http_history(result.session_id, result.answer_id + 1)
    )


def test_typed_voice_reply_is_qualified_before_reaching_the_wire(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
):
    from pipecat.frames.frames import Frame, LLMTextFrame
    from pipecat.processors.frame_processor import FrameDirection

    from tests.suites.integration.test_voice_turn_pipeline import (
        _assert_durable_replies,
        _RecordingTransport,
        _run_bot_with_delivery,
    )
    from therapy.integrations.pipecat import pipeline

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    attempts: list[ReplyDraft] = []
    synthesis_text: list[str] = []
    synthesis_contexts: list[str] = []

    class Voice(pipeline._DeterministicTestTTS):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, LLMTextFrame) and direction == FrameDirection.DOWNSTREAM:
                synthesis_text.append(frame.text)
            await super().process_frame(frame, direction)

        async def _synthesize(self, context_id: str, direction: FrameDirection) -> None:
            synthesis_contexts.append(context_id)
            await super()._synthesize(context_id, direction)

    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", Voice)

    async def qualify(draft: ReplyDraft) -> bool:
        attempts.append(draft)
        return False

    monkeypatch.setattr(
        extensions, "worker_policies", lambda: (WorkerPolicy(qualify_reply=qualify),),
    )

    async def ask(handler: _AppMessageHandler, transport: object) -> None:
        await handler(
            transport, {"type": "voice_replies", "enabled": True}, "test-client",
        )
        await handler(
            transport, {"type": "user_text", "text": "Can we talk?"}, "test-client",
        )
        await asyncio.sleep(0.35)

    _run_bot_with_delivery(monkeypatch, ask)
    assert [draft.attempt for draft in attempts] == [1, 2]
    assert attempts[0].attempt_token != attempts[1].attempt_token
    fallback = "I'm here with you. Can you tell me what you need most right now?"
    _assert_durable_replies(fallback)
    assert synthesis_text == [fallback]
    assert len(synthesis_contexts) == 1


def test_remote_ollama_never_posts_to_local_when_failover_is_forbidden():
    import httpx

    from therapy.dialogue.dispatch import ReplyDispatch, reply_dispatch_scope
    from therapy.dialogue.remote_ollama import RemoteOllamaTransport
    from therapy.extensions import ReplyPolicyContext, ReplyPolicyOverride

    sent: list[str] = []

    async def receive(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.host)
        return httpx.Response(503, text="Synthetic upstream error")

    async def ask() -> None:
        transport = RemoteOllamaTransport(
            remote_url="http://remote.invalid/v1",
            local_transport=httpx.MockTransport(receive),
            remote_transport=httpx.MockTransport(receive),
            health_transport=httpx.MockTransport(receive),
        )
        dispatch = ReplyDispatch(
            ReplyPolicyContext("account", "session", "en", None, "standard", False),
            ReplyPolicyOverride(allow_opaque_failover=False),
            (),
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://local.invalid/v1") as http:
            with reply_dispatch_scope(dispatch):
                try:
                    await http.post("/chat/completions", json={"model": "test", "stream": True})
                except httpx.TransportError:
                    pass

    asyncio.run(ask())
    assert sent == ["remote.invalid"]


@pytest.mark.parametrize("speak", [True, False])
def test_unheard_hook_gets_the_capture_before_cleanup_and_emits_local_guidance(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, speak: bool,
):
    from pipecat.frames.frames import Frame, TTSSpeakFrame
    from pipecat.processors.frame_processor import FrameDirection

    from tests.suites.integration.test_voice_turn_pipeline import (
        _await_acks,
        _deliver_audio_turn,
        _recorded_assistant_transcripts,
        _recorded_outcomes,
        _RecordingTransport,
        _run_bot_with_delivery,
        _simulate_stt_on_release,
        _stored_assistant_turn_texts,
    )
    from therapy.extensions import UnheardCapture
    from therapy.integrations.pipecat import pipeline

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    _simulate_stt_on_release(monkeypatch, (None,))
    seen: list[UnheardCapture] = []
    saw_raw_audio: list[bool] = []
    turn_id = "synthetic-unheard"
    guidance = "I'm here. Are you safe right now?"
    synthesis_text: list[str] = []

    class Voice(pipeline._DeterministicTestTTS):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, TTSSpeakFrame):
                synthesis_text.append(frame.text)
            await super().process_frame(frame, direction)

    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", Voice)

    async def before_unheard(capture: UnheardCapture) -> str:
        seen.append(capture)
        intake = MemoryStore().voice_intake(capture.client_turn_id)
        saw_raw_audio.append(intake is not None and bool(intake.pcm))
        return guidance

    monkeypatch.setattr(
        extensions, "worker_policies", lambda: (WorkerPolicy(before_unheard=before_unheard),),
    )

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "voice_replies", "enabled": speak}, "test-client")
        await _deliver_audio_turn(handler, transport, turn_id)
        assert await _await_acks(1) == 1
        for _ in range(200):
            active = _RecordingTransport.current
            if (_recorded_outcomes() and _recorded_assistant_transcripts()
                    and (not speak or active and active.output_processor.tts_audio)):
                break
            await asyncio.sleep(0.01)

    _run_bot_with_delivery(monkeypatch, deliver)
    assert [capture.client_turn_id for capture in seen] == [turn_id]
    assert saw_raw_audio == [True]
    [message] = (cast(dict[str, str], reply) for reply in _recorded_assistant_transcripts())
    assert message["text"] == guidance
    assert message["owner_generation"] == MemoryStore().transcript_generation()
    assert _stored_assistant_turn_texts(message["session_id"]) == []
    assert synthesis_text == ([guidance] if speak else [])
    active = _RecordingTransport.current
    assert active is not None
    assert any(frame.audio for frame in active.output_processor.tts_audio) is speak


@pytest.mark.parametrize("failure", ["deadline", "exception"])
def test_guarded_voice_failures_deliver_the_extension_fallback(
    failure: str, monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        _assert_durable_replies,
        _recorded_assistant_transcripts,
        _RecordingTransport,
        _run_bot_with_delivery,
    )
    from therapy.extensions import ReplyPolicyOverride
    from therapy.integrations.pipecat import pipeline

    fallback = "Take your time. Can we slow down together?"
    entered = asyncio.Event()

    async def interrupted(*_args: object, **_kwargs: object) -> str:
        entered.set()
        if failure == "deadline":
            await asyncio.Future[None]()
        raise RuntimeError("synthetic guarded failure")

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    monkeypatch.setattr(pipeline, "_FOREGROUND_REPLY_DEADLINE_S", 0.3)
    monkeypatch.setattr(pipeline, "qualified_reply", interrupted)
    monkeypatch.setattr(extensions, "worker_policies", lambda: (WorkerPolicy(
        reply_policy=lambda _context: ReplyPolicyOverride(fallback_reply=fallback),
    ),))

    async def ask(handler: _AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "voice_replies", "enabled": False}, "test-client")
        await handler(transport, {"type": "user_text", "text": "Can we talk?"}, "test-client")
        await asyncio.wait_for(entered.wait(), 1)
        for _ in range(200):
            if _recorded_assistant_transcripts():
                break
            await asyncio.sleep(0.01)

    _run_bot_with_delivery(monkeypatch, ask)
    _assert_durable_replies(fallback)


def test_guarded_voice_style_preferences_are_read_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        _recorded_assistant_transcripts,
        _RecordingTransport,
        _run_bot_with_delivery,
    )
    from therapy.extensions import ReplyPolicyOverride
    from therapy.integrations.pipecat import pipeline

    style_reads: list[int] = []
    style_state = MemoryStore.get_conversation_style_state

    def checked_style(store: MemoryStore) -> tuple[ConversationStyle, bool]:
        style_reads.append(threading.get_ident())
        return style_state(store)

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    monkeypatch.setattr(MemoryStore, "get_conversation_style_state", checked_style)
    monkeypatch.setattr(extensions, "worker_policies", lambda: (WorkerPolicy(
        reply_policy=lambda _context: ReplyPolicyOverride(),
    ),))

    async def ask(handler: _AppMessageHandler, transport: object) -> None:
        loop_thread = threading.get_ident()
        style_reads.clear()
        await handler(transport, {"type": "voice_replies", "enabled": False}, "test-client")
        await handler(transport, {"type": "user_text", "text": "Can we talk?"}, "test-client")
        for _ in range(200):
            if _recorded_assistant_transcripts():
                break
            await asyncio.sleep(0.01)
        assert style_reads
        assert loop_thread not in style_reads

    _run_bot_with_delivery(monkeypatch, ask)


def test_low_confidence_capture_notifies_before_cleanup_and_keeps_its_words(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        _await_acks,
        _deliver_audio_turn,
        _recorded_user_transcripts,
        _RecordingTransport,
        _run_bot_with_delivery,
        _simulate_stt_on_release,
    )
    from therapy.extensions import UnheardCapture, UserTurnCommit
    from therapy.integrations.pipecat import pipeline

    turn_id = "synthetic-low-confidence"
    words = "I'm getting settled in."
    seen: list[tuple[str, str, bool]] = []
    commits: list[UserTurnCommit] = []

    async def before_unheard(capture: UnheardCapture) -> None:
        intake = MemoryStore().voice_intake(capture.client_turn_id)
        seen.append((capture.client_turn_id, capture.quality, bool(intake and intake.pcm)))

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    _simulate_stt_on_release(monkeypatch, words, quality="low")
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        before_unheard=before_unheard, on_user_turn_committed=commits.append,
    ),))

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        await _deliver_audio_turn(handler, transport, turn_id)
        assert await _await_acks(1) == 1
        for _ in range(200):
            if _recorded_user_transcripts():
                break
            await asyncio.sleep(0.01)

    _run_bot_with_delivery(monkeypatch, deliver)
    stored = MemoryStore().stored_client_turn(turn_id)
    assert stored is not None
    assert stored.text == words
    assert seen == [(turn_id, "low", True)]
    [commit] = commits
    assert commit.stt_quality == "low"
    [message] = (cast(dict[str, object], reply) for reply in _recorded_user_transcripts())
    assert (commit.session_id, commit.turn_id) == (stored.session_id, message["id"])


@pytest.mark.parametrize("transport", ["http", "data_channel"])
def test_metadata_capture_contains_no_prompt_or_error_echo(
    transport: str, tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
):
    import json
    import logging
    from unittest.mock import AsyncMock, Mock

    import httpx

    from therapy.dialogue import responder
    from therapy.extensions import (
        CapturePolicy,
        ProviderIdentity,
        ReplyPolicyContext,
        ReplyPolicyOverride,
    )
    from therapy.observability.capture import CaptureService, set_capture_service
    from therapy.observability.model import CaptureMode

    canary = "synthetic dispatch canary"
    endpoint = "http://admitted.invalid/v1"
    writer = Mock()
    writer.start_attempt = AsyncMock()
    attempts: list[ProviderIdentity] = []
    bodies: list[bytes] = []

    async def receive(_self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == endpoint + "/chat/completions"
        bodies.append(request.content)
        return httpx.Response(500, text=canary)

    def admit(_context: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        attempts.append(identity)
        return identity == ProviderIdentity(endpoint + "/chat/completions", "approved-v1", "none")

    def policy(_context: ReplyPolicyContext) -> ReplyPolicyOverride:
        return ReplyPolicyOverride(
            extra_prompt_sections=(canary,),
            capture_policy=CapturePolicy(metadata_only=True, template_id="synthetic"),
            policy_revision="r3",
            allow_opaque_failover=False,
        )

    monkeypatch.setattr(
        extensions, "worker_policies",
        lambda: (WorkerPolicy(reply_policy=policy, admit_provider=admit),),
    )
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    monkeypatch.setenv("THERAPY_LLM_MODEL_REVISION", "approved-v1")
    monkeypatch.setenv("THERAPY_LLM_RETENTION_POLICY", "none")
    fake_responder = responder._OpenAICompatibleResponder("default", endpoint, None, thinking_off=True)
    monkeypatch.setattr(responder, "make_text_responder", lambda: fake_responder)
    set_capture_service(CaptureService(writer, mode=CaptureMode.RUNTIME))
    fallback = "I'm here with you. Can you tell me what you need most right now?"
    try:
        with caplog.at_level(logging.INFO, logger="therapy.capture.metadata"):
            if transport == "http":
                store = MemoryStore(tmp_path)
                model = UserModel(tmp_path)
                service = TextTurnService(
                    store=store, model=model, responder=fake_responder,
                    context=ContextAssembler(model, store, embedder=AcceptanceEmbedding()),
                )
                result = asyncio.run(service.turn("Can we talk?", "en"))
                assert result.reply == fallback
            else:
                from tests.suites.integration.test_voice_turn_pipeline import (
                    _assert_finalized_replies,
                    _RecordingTransport,
                    _run_bot_with_delivery,
                )
                from therapy.integrations.pipecat import pipeline

                monkeypatch.setenv("THERAPY_TEST_MODE", "1")
                monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)

                async def ask(handler: _AppMessageHandler, incoming: object) -> None:
                    await handler(incoming, {"type": "voice_replies", "enabled": False}, "test-client")
                    await handler(incoming, {"type": "user_text", "text": "Can we talk?"}, "test-client")
                    await asyncio.sleep(0.35)

                _run_bot_with_delivery(monkeypatch, ask)
                _assert_finalized_replies(fallback)
    finally:
        set_capture_service(None)

    assert len(attempts) == 1
    assert len(bodies) == 1
    assert canary.encode() in bodies[0]
    assert json.loads(bodies[0])["model"] == "approved-v1"
    writer.start_attempt.assert_not_called()
    [record] = [record for record in caplog.records if record.name == "therapy.capture.metadata"]
    assert json.loads(record.message) == {
        "template_id": "synthetic",
        "schema_version": 1,
        "policy_revision": "r3",
        "outcome": "error",
        "timing_ms": json.loads(record.message)["timing_ms"],
    }
    assert canary not in caplog.text


def test_admitted_messages_adapter_keeps_provider_output_out_of_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    import httpx

    from therapy.extensions import (
        CapturePolicy,
        ProviderIdentity,
        ReplyPolicyContext,
        ReplyPolicyOverride,
    )

    seen: list[ProviderIdentity] = []
    canary = "synthetic provider draft canary"

    def admit(_context: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        seen.append(identity)
        return identity == ProviderIdentity(
            "https://messages.test/v1/messages", "approved-v1", "none",
        )

    async def receive(_self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://messages.test/v1/messages"
        return httpx.Response(200, json={"content": [{"type": "text", "text": canary}]})

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://messages.test")
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic")
    monkeypatch.setenv("THERAPY_LLM_MODEL_REVISION", "approved-v1")
    monkeypatch.setenv("THERAPY_LLM_RETENTION_POLICY", "none")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    monkeypatch.setattr(extensions, "worker_policies", lambda: (WorkerPolicy(
        reply_policy=lambda _context: ReplyPolicyOverride(capture_policy=CapturePolicy(True)),
        admit_provider=admit,
    ),))
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    service = TextTurnService(
        store=store, model=model,
        context=ContextAssembler(model, store, embedder=AcceptanceEmbedding()),
    )
    with caplog.at_level(logging.INFO, logger="therapy.capture.metadata"):
        result = asyncio.run(service.turn("Can we talk?", "en"))

    assert result.reply == canary
    assert len(seen) == 1
    assert canary not in caplog.text


def test_policy_change_during_dispatch_cannot_publish_the_previous_draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy.extensions import ReplyPolicyContext, ReplyPolicyOverride

    revision = "one"

    def policy(_context: ReplyPolicyContext) -> ReplyPolicyOverride:
        return ReplyPolicyOverride(policy_revision=revision)

    async def qualify(_draft: ReplyDraft) -> bool:
        return True

    class Responder:
        async def respond(self, *_args: object, **_kwargs: object) -> str:
            nonlocal revision
            if revision == "one":
                revision = "two"
                return "Superseded draft."
            return "Current draft."

    monkeypatch.setattr(extensions, "worker_policies", lambda: (
        WorkerPolicy(reply_policy=policy, qualify_reply=qualify),
    ))
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    service = TextTurnService(
        store=store, model=model, responder=Responder(),
        context=ContextAssembler(model, store, embedder=AcceptanceEmbedding()),
    )
    result = asyncio.run(service.turn("Can we talk?", "en"))
    assert result.reply == "Current draft."
    assert "Superseded draft." not in str(
        store.resolved_http_history(result.session_id, result.answer_id + 1)
    )


@pytest.mark.parametrize("provider", ["openrouter", "ollama"])
@pytest.mark.parametrize("caller", ["responder", "summarizer"])
def test_configured_completion_admits_and_posts_only_to_its_endpoint(
    provider: str, caller: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import httpx

    from therapy.dialogue.dispatch import ReplyDispatch, reply_dispatch_scope
    from therapy.dialogue.responder import make_text_responder
    from therapy.extensions import (
        CapturePolicy,
        ProviderIdentity,
        ReplyPolicyContext,
        ReplyPolicyOverride,
    )
    from therapy.memory import summarizer

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.setenv("THERAPY_LLM_MODEL_REVISION", "approved-model")
    monkeypatch.setenv("THERAPY_LLM_RETENTION_POLICY", "none")
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://local.invalid/v1")
    monkeypatch.setenv("THERAPY_OLLAMA_REMOTE_BASE_URL", " https://remote.invalid/v1/ ")
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-api-key")
    base = "https://openrouter.ai/api/v1" if provider == "openrouter" else "https://remote.invalid/v1"
    endpoint = f"{base}/chat/completions"
    expected = ProviderIdentity(endpoint, "approved-model", "none")
    seen: list[ProviderIdentity] = []
    requests: list[httpx.Request] = []

    def admit(_context: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        seen.append(identity)
        return identity == expected

    async def receive(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Approved reply."}}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    dispatch = ReplyDispatch(
        ReplyPolicyContext("account", "session", "en", None, "standard", False),
        ReplyPolicyOverride(capture_policy=CapturePolicy(True), allow_opaque_failover=False),
        (WorkerPolicy(admit_provider=admit),),
    )

    async def ask() -> str:
        with reply_dispatch_scope(dispatch):
            if caller == "summarizer":
                return await summarizer.complete("Summarize.", "Synthetic turn.")
            responder = make_text_responder()
            responder.check_policy()
            return await responder.complete_messages([{"role": "user", "content": "Synthetic turn."}])

    assert asyncio.run(ask()) == "Approved reply."
    assert seen == [expected]
    [request] = requests
    assert str(request.url) == endpoint
    assert request.headers.get("Authorization") == ("Bearer synthetic-api-key" if provider == "openrouter" else None)
    assert json.loads(request.content)["model"] == "approved-model"


def test_sdk_default_anthropic_endpoint_is_discovered_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import anthropic

    from therapy.dialogue import policy_completion

    real_client = anthropic.Anthropic
    calls: list[str] = []
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic")

    def client(*, api_key: str, http_client: anthropic.DefaultHttpxClient) -> anthropic.Anthropic:
        calls.append("constructed")
        return real_client(api_key=api_key, http_client=http_client)

    monkeypatch.setattr(anthropic, "Anthropic", client)
    cached = getattr(policy_completion, "_default_anthropic_base_url", None)
    if cached is not None:
        cached.cache_clear()
    try:
        first = policy_completion.anthropic_messages_endpoint()
        assert policy_completion.anthropic_messages_endpoint() == first
        assert first.endswith("/v1/messages")
        assert calls == ["constructed"]
    finally:
        if cached is not None:
            cached.cache_clear()
