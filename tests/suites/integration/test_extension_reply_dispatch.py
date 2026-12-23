# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from tests.utils.type_contracts import HttpTestClient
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
    from therapy.extensions import AssistantTurnCommit, ReplyQualification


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


def test_exhausted_http_reply_reports_the_stored_processing_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    commits: list[AssistantTurnCommit] = []

    class Unavailable:
        async def respond(self, *_args: object, **_kwargs: object) -> str:
            raise ConnectionError("fixture provider unavailable")

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(on_assistant_turn_committed=commits.append),))
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    service = TextTurnService(
        store=store,
        model=model,
        context=ContextAssembler(model, store, embedder=AcceptanceEmbedding()),
        responder=Unavailable(),
    )

    result = asyncio.run(service.turn("Can we talk?", "en"))
    assert result.processing_failed
    [commit] = commits
    assert commit.turn_id == result.answer_id
    assert commit.session_id == result.session_id
    assert commit.generation == store.transcript_generation()
    assert commit.safety_action is False


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("capture_mode", ["text", "manual"])
def test_voice_channel_reply_is_qualified_before_reaching_the_wire(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, replace: bool, capture_mode: str,
):
    from pipecat.frames.frames import Frame, LLMTextFrame
    from pipecat.processors.frame_processor import FrameDirection

    from tests.suites.integration.test_voice_turn_pipeline import (
        _assert_durable_replies,
        _await_acks,
        _deliver_audio_turn,
        _recorded_assistant_transcripts,
        _RecordingTransport,
        _run_bot_with_delivery,
        _simulate_stt_on_release,
    )
    from therapy.integrations.pipecat import pipeline

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    attempts: list[ReplyDraft] = []
    synthesis_text: list[str] = []
    synthesis_contexts: list[str] = []
    commits: list[AssistantTurnCommit] = []

    class Voice(pipeline._DeterministicTestTTS):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, LLMTextFrame) and direction == FrameDirection.DOWNSTREAM:
                synthesis_text.append(frame.text)
            await super().process_frame(frame, direction)

        async def _synthesize(self, context_id: str, direction: FrameDirection) -> None:
            synthesis_contexts.append(context_id)
            await super()._synthesize(context_id, direction)

    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", Voice)

    replacement = "Here is the verified guidance."
    words = "Can we talk?"
    if capture_mode == "manual":
        _simulate_stt_on_release(monkeypatch, words)

    async def qualify(draft: ReplyDraft) -> bool | ReplyQualification:
        attempts.append(draft)
        if replace:
            from therapy.extensions import ReplyQualification

            return ReplyQualification(False, replacement, safety_action=True)
        return False

    monkeypatch.setattr(
        extensions, "worker_policies", lambda: (WorkerPolicy(
            qualify_reply=qualify, on_assistant_turn_committed=commits.append,
        ),),
    )

    async def ask(handler: _AppMessageHandler, transport: object) -> None:
        await handler(
            transport, {"type": "voice_replies", "enabled": True}, "test-client",
        )
        if capture_mode == "manual":
            await _deliver_audio_turn(handler, transport, "manual-answer", capture_mode=capture_mode)
            assert await _await_acks(1) == 1
        else:
            await handler(transport, {"type": "user_text", "text": words}, "test-client")
        for _ in range(200):
            if _recorded_assistant_transcripts() and synthesis_contexts:
                break
            await asyncio.sleep(0.01)

    _run_bot_with_delivery(monkeypatch, ask)
    assert [draft.attempt for draft in attempts] == ([1] if replace else [1, 2])
    assert attempts[0].context.user_text == words
    assert attempts[0].context.capture_mode == capture_mode
    if replace:
        [message] = (cast(dict[str, object], reply) for reply in _recorded_assistant_transcripts())
        assert message["safety_action"] is True
    else:
        assert attempts[0].attempt_token != attempts[1].attempt_token
    expected = replacement if replace else "I'm here with you. Can you tell me what you need most right now?"
    _assert_durable_replies(expected)
    [commit] = commits
    [published] = (cast(dict[str, object], item) for item in _recorded_assistant_transcripts())
    rows = MemoryStore().session_transcript(commit.session_id)
    user, answer = rows[-2:]
    assert attempts[0].context.user_turn_id == user["id"]
    assert attempts[0].context.generation == MemoryStore().transcript_generation()
    assert commit.turn_id == answer["id"] == published["id"]
    assert commit.session_id == published["session_id"]
    assert commit.generation == attempts[0].context.generation
    assert commit.account_id == attempts[0].context.account_id
    assert commit.safety_action is replace
    assert synthesis_text == [expected]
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
    _simulate_stt_on_release(monkeypatch, (None, None))
    seen: list[UnheardCapture] = []
    saw_raw_audio: list[bool] = []
    turn_ids = ["manual-0", "manual-1"]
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
        for position, turn_id in enumerate(turn_ids, 1):
            await _deliver_audio_turn(handler, transport, turn_id)
            assert await _await_acks(position) == position
            for _ in range(200):
                if len(_recorded_outcomes()) >= position:
                    break
                await asyncio.sleep(0.01)
        # Retrying a finished capture must not deliver its guidance twice.
        await _deliver_audio_turn(handler, transport, turn_ids[-1])
        await asyncio.sleep(0.1)

    _run_bot_with_delivery(monkeypatch, deliver)
    assert [capture.client_turn_id for capture in seen] == turn_ids
    assert saw_raw_audio == [True, True]
    messages = [cast(dict[str, str], reply) for reply in _recorded_assistant_transcripts()]
    assert [message["text"] for message in messages] == [guidance, guidance]
    assert all(message["safety_action"] is True for message in messages)
    assert all(message["owner_generation"] == MemoryStore().transcript_generation() for message in messages)
    assert _stored_assistant_turn_texts(messages[0]["session_id"]) == []
    assert synthesis_text == ([guidance, guidance] if speak else [])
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
    monkeypatch.setattr(pipeline, "qualified_reply_outcome", interrupted)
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
        reply_policy=lambda _context: ReplyPolicyOverride(requires_draft_qualification=False),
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


@pytest.mark.parametrize("recognizer", ["faster-whisper", "parakeet", "elevenlabs-scribe"])
@pytest.mark.parametrize(("mode", "speak"), [("manual", False), ("hands_free", True)])
def test_low_confidence_capture_notifies_before_cleanup_and_keeps_its_words(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, mode: str, speak: bool, recognizer: str,
) -> None:
    from pipecat.frames.frames import Frame, TTSSpeakFrame
    from pipecat.processors.frame_processor import FrameDirection

    from tests.suites.integration.test_voice_turn_pipeline import (
        _await_acks,
        _deliver_audio_turn,
        _recorded_assistant_transcripts,
        _recorded_user_transcripts,
        _RecordingTransport,
        _run_bot_with_delivery,
        _simulate_stt_on_release,
    )
    from therapy.extensions import UnheardCapture, UserTurnCommit
    from therapy.integrations.pipecat import pipeline

    turn_id = f"synthetic-low-confidence-{mode}-{recognizer}"
    words = "I'm getting settled in."
    seen: list[tuple[UnheardCapture, bool]] = []
    guidance = "Here is some local guidance."
    synthesis_text: list[str] = []
    commits: list[UserTurnCommit] = []

    class Voice(pipeline._DeterministicTestTTS):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, TTSSpeakFrame):
                synthesis_text.append(frame.text)
            await super().process_frame(frame, direction)

    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", Voice)

    initialize = pipeline.UserTurnAssembler.__init__

    def replay_notification(assembler: pipeline.UserTurnAssembler, *args: object, **kwargs: object) -> None:
        notify = cast(Callable[[str, str | None, str], Awaitable[None]], kwargs["on_low_confidence"])

        async def twice(turn_id: str, claim: str | None, text: str) -> None:
            await notify(turn_id, claim, text)
            await notify(turn_id, claim, text)

        cast(Callable[..., None], initialize)(assembler, *args, **{**kwargs, "on_low_confidence": twice})

    monkeypatch.setattr(pipeline.UserTurnAssembler, "__init__", replay_notification)

    async def before_unheard(capture: UnheardCapture) -> str:
        intake = MemoryStore().voice_intake(capture.client_turn_id)
        seen.append((capture, bool(intake and intake.pcm)))
        return guidance

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    _simulate_stt_on_release(monkeypatch, words, quality="low", recognizer=recognizer)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        before_unheard=before_unheard, on_user_turn_committed=commits.append,
    ),))

    async def deliver(handler: _AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "voice_replies", "enabled": speak}, "test-client")
        await _deliver_audio_turn(handler, transport, turn_id, capture_mode=mode)
        assert await _await_acks(1) == 1
        for _ in range(200):
            if _recorded_user_transcripts() and (not speak or synthesis_text):
                break
            await asyncio.sleep(0.01)

    _run_bot_with_delivery(monkeypatch, deliver)
    stored = MemoryStore().stored_client_turn(turn_id)
    assert stored is not None
    assert stored.text == words
    [(capture, raw_audio), (duplicate, duplicate_raw_audio)] = seen
    assert (duplicate, duplicate_raw_audio) == (capture, raw_audio)
    assert capture.claim_token is not None
    assert (capture.client_turn_id, capture.quality, raw_audio) == (turn_id, "low", True)
    assert capture.capture_mode == mode
    assert capture.transcript_text == words
    assert [
        cast(dict[str, object], reply)["text"] for reply in _recorded_assistant_transcripts()
        if cast(dict[str, object], reply)["text"] == guidance
    ] == [guidance]
    assert synthesis_text == ([guidance] if speak else [])
    [commit] = commits
    assert commit.stt_quality == "low"
    assert commit.recognizer == recognizer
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

    from therapy.dialogue import policy_completion, responder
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
            requires_draft_qualification=False,
        )

    monkeypatch.setattr(
        extensions, "worker_policies",
        lambda: (WorkerPolicy(reply_policy=policy, admit_provider=admit),),
    )
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    monkeypatch.setattr(policy_completion, "ASK_AGAIN_FOR_S", 0.0)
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
        reply_policy=lambda _context: ReplyPolicyOverride(
            capture_policy=CapturePolicy(True),
            requires_draft_qualification=False,
        ),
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
    tag = "azure" if provider == "openrouter" else None
    if tag:
        monkeypatch.setenv("THERAPY_LLM_PROVIDER_TAG", tag)
    expected = ProviderIdentity(endpoint, "approved-model", "none", pinned_backend=tag, gateway_pinned=bool(tag))
    seen: list[ProviderIdentity] = []
    requests: list[httpx.Request] = []

    def admit(_context: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        seen.append(identity)
        return identity == expected

    async def receive(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={
            "model": "approved-model", **({"provider": "Azure"} if tag else {}), "choices": [{"message": {"content": "Approved reply."}}],
        })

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


def test_scoped_provider_admission_leaves_other_accounts_on_the_regular_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.accounts.scope import acting_for
    from therapy.dialogue.dispatch import active_reply_dispatch, admit_provider
    from therapy.extensions import (
        CapturePolicy,
        ProviderIdentity,
        ReplyPolicyContext,
        ReplyPolicyOverride,
    )

    identity = ProviderIdentity("https://provider.test/completion", "revision-1", "none")
    admitted: list[ProviderIdentity] = []

    def policy(context: ReplyPolicyContext) -> ReplyPolicyOverride | None:
        return (
            ReplyPolicyOverride(
                capture_policy=CapturePolicy(True),
                requires_draft_qualification=False,
            )
            if context.account_id == "b"
            else None
        )

    def admit(_context: ReplyPolicyContext, provider: ProviderIdentity) -> bool:
        admitted.append(provider)
        return provider == identity

    class Responder:
        provider: ProviderIdentity | None = None

        def check_policy(self) -> None:
            admit_provider(active_reply_dispatch.get(), self.provider, metadata_only_supported=True)

        async def respond(self, *_args: object, **_kwargs: object) -> str:
            return "Regular adapter reply."

    monkeypatch.setattr(extensions, "worker_policies", lambda: (
        WorkerPolicy(reply_policy=policy, admit_provider=admit),
    ))
    adapter = Responder()

    def ask(account_id: str) -> str:
        root = tmp_path / account_id
        with acting_for(account_id, root):
            store, model = MemoryStore(root), UserModel(root)
            service = TextTurnService(
                store=store, model=model, responder=adapter,
                context=ContextAssembler(model, store, embedder=AcceptanceEmbedding()),
            )
            return asyncio.run(service.turn("Can we talk?", "en")).reply

    assert ask("a") == "Regular adapter reply."
    assert ask("b") != "Regular adapter reply."
    adapter.provider = identity
    assert ask("b") == "Regular adapter reply."
    assert admitted == [identity]


@pytest.mark.parametrize("approval", ["replacement", "approved", "fallback"])
def test_http_qualification_controls_the_published_and_stored_reply(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, approval: str,
) -> None:
    from therapy.extensions import Extension, ReplyPolicyOverride, ReplyQualification

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    contexts: list[ReplyDraft] = []
    replacement = "Here is the verified guidance."
    default = "Here is the fallback."
    resolved: set[int] = set()
    commits: list[AssistantTurnCommit] = []

    def committed(commit: AssistantTurnCommit) -> None:
        commits.append(commit)
        if commit.safety_action:
            resolved.add(commit.turn_id)

    async def qualify(draft: ReplyDraft) -> ReplyQualification:
        contexts.append(draft)
        return ReplyQualification(
            approved=approval == "approved",
            replacement=replacement if approval == "replacement" else None,
            safety_action=approval != "fallback",
        )

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        reply_policy=lambda _context: ReplyPolicyOverride(
            fallback_reply=default, safety_action=approval == "fallback",
        ),
        qualify_reply=qualify,
        on_assistant_turn_committed=committed,
    ),))
    monkeypatch.setattr(extensions, "_extensions", (Extension(
        turn_safety_actions=lambda _account, _session: frozenset(resolved),
    ),))

    request = {"text": "Can we talk?", "language": "en", "client_turn_id": f"qualification-{approval}"}
    response = client.post("/api/turn", json=request)
    assert response.status_code == 200
    result = response.json()
    assert result["safety_action"] is True
    assert [draft.attempt for draft in contexts] == ([1, 2] if approval == "fallback" else [1])
    assert contexts[0].context.user_text == "Can we talk?"
    assert contexts[0].context.capture_mode == "text"
    expected = {"approved": contexts[0].text, "replacement": replacement, "fallback": default}[approval]
    assert result["reply"] == expected
    history = client.get(f"/api/sessions/{result['session_id']}").json()["turns"]
    user, answer = history
    assert contexts[0].context.user_turn_id == user["id"]
    [commit] = commits
    assert commit.turn_id == answer["id"] == result["answer_id"]
    assert commit.session_id == result["session_id"]
    assert commit.generation == contexts[0].context.generation == MemoryStore().transcript_generation()
    assert commit.account_id == contexts[0].context.account_id
    assert commit.safety_action is True
    replay = client.post("/api/turn", json=request)
    assert replay.status_code == 200
    assert replay.json()["answer_id"] == commit.turn_id
    assert replay.json()["safety_action"] is True
    assert commits == [commit]
    resolved.add(user["id"])
    history = client.get(f"/api/sessions/{result['session_id']}").json()["turns"]
    assert [(item["text"], item.get("safety_action")) for item in history] == [
        ("Can we talk?", None), (expected, True),
    ]


@pytest.mark.parametrize(
    ("tag", "retention", "model", "provider", "provider_name", "accepted"),
    [
        (None, "none", "maker/model", None, None, False),
        ("azure", "standard", "maker/model", None, None, False),
        ("azure", "zero_retention", "maker/model", "Azure", None, False),
        ("amazon-bedrock/global", "none", "maker/model:exact", "Amazon Bedrock", None, True),
        ("some-backend", "none", "maker/model:exact", "Expected Backend", "Expected Backend", True),
        ("azure", "none", "another/model", None, None, False),
        ("azure", "none", None, "Azure", None, False),
        ("azure", "none", "", "Azure", None, False),
        ("azure", "none", "maker/model:exact", None, None, False),
        ("azure", "none", "maker/model:exact", "", None, False),
        ("azure", "none", "maker/model:exact", "Different Backend", None, False),
        ("azure", "none", "maker/model", "Azure", "Expected Backend", False),
    ],
)
def test_openrouter_private_dispatch_pins_the_backend_and_checks_the_model(
    tag: str | None, retention: str, model: str | None, provider: str | None,
    provider_name: str | None, accepted: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import httpx

    from therapy.dialogue.dispatch import (
        ProviderNotAdmitted,
        reply_dispatch_scope,
        resolve_reply_dispatch,
    )
    from therapy.dialogue.policy_completion import (
        check_completion_policy,
        complete_with_metadata,
    )
    from therapy.extensions import (
        CapturePolicy,
        ProviderIdentity,
        ReplyPolicyContext,
        ReplyPolicyOverride,
    )

    endpoint = "https://openrouter.ai/api/v1/chat/completions"
    identities: list[ProviderIdentity] = []
    sent: list[dict[str, object]] = []

    def admit(_context: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        identities.append(identity)
        return True

    async def receive(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={
            **({"model": model} if model is not None else {}),
            **({"provider": provider} if provider is not None else {}),
            "choices": [{"message": {"content": "Reply."}}],
        })

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    monkeypatch.setattr(extensions, "worker_policies", lambda: (WorkerPolicy(
        reply_policy=lambda _context: ReplyPolicyOverride(
            capture_policy=CapturePolicy(True),
            requires_draft_qualification=False,
        ),
        admit_provider=admit,
    ),))
    monkeypatch.setenv("THERAPY_LLM_MODEL_REVISION", "maker/model:exact")
    monkeypatch.setenv("THERAPY_LLM_RETENTION_POLICY", retention)
    if provider_name is None:
        monkeypatch.delenv("THERAPY_LLM_PROVIDER_NAME", raising=False)
    else:
        monkeypatch.setenv("THERAPY_LLM_PROVIDER_NAME", provider_name)
    if tag is None:
        monkeypatch.delenv("THERAPY_LLM_PROVIDER_TAG", raising=False)
    else:
        monkeypatch.setenv("THERAPY_LLM_PROVIDER_TAG", tag)

    dispatch = resolve_reply_dispatch(ReplyPolicyContext("account", "session", "en", None, "standard", False))
    with reply_dispatch_scope(dispatch):
        if tag is None or retention == "standard":
            with pytest.raises(ProviderNotAdmitted):
                check_completion_policy(endpoint)
            assert identities == sent == []
            return
        check_completion_policy(endpoint)
        if accepted:
            assert asyncio.run(complete_with_metadata(endpoint, {})) == "Reply."
            monkeypatch.delenv("THERAPY_LLM_PROVIDER_TAG")
            with pytest.raises(ProviderNotAdmitted):
                check_completion_policy(endpoint)
            with pytest.raises(ProviderNotAdmitted):
                asyncio.run(complete_with_metadata(endpoint, {}))
        else:
            with pytest.raises(ProviderNotAdmitted):
                asyncio.run(complete_with_metadata(endpoint, {}))
    [identity] = identities
    assert identity.gateway_pinned
    assert identity.pinned_backend == tag
    assert sent == [{
        "model": "maker/model:exact",
        "provider": {
            "only": [tag], "order": [tag], "allow_fallbacks": False,
            "require_parameters": True, "data_collection": "deny", "zdr": True,
        },
    }]


def test_unavailable_route_at_connect_still_commits_a_spoken_turn(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from tests.suites.integration.test_voice_turn_pipeline import (
        _await_acks,
        _deliver_audio_turn,
        _recorded_assistant_transcripts,
        _RecordingTransport,
        _run_bot_with_delivery,
        _simulate_stt_on_release,
    )
    from therapy.extensions import (
        InferenceRouteUnavailable,
        LLMRoute,
        ReplyPolicyOverride,
    )
    from therapy.integrations.pipecat import pipeline

    asks: list[tuple[str, str]] = []
    turn_id = "local-guidance-after-revocation"
    fallback = "I can stay with you. Can we slow down together?"

    def revoked(account_id: str, purpose: str) -> LLMRoute:
        asks.append((account_id, purpose))
        raise InferenceRouteUnavailable("route_revoked")

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    _simulate_stt_on_release(monkeypatch, "I want to slow down.", recognizer="faster-whisper")
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_llm=revoked,
        reply_policy=lambda _context: ReplyPolicyOverride(
            fallback_reply=fallback,
            safety_action=True,
            requires_draft_qualification=False,
        ),
    ),))

    async def deliver(handler: _AppMessageHandler, incoming: object) -> None:
        assert [purpose for _, purpose in asks] == ["chat"]
        await handler(incoming, {"type": "voice_replies", "enabled": False}, "test-client")
        await _deliver_audio_turn(handler, incoming, turn_id)
        assert await _await_acks(1) == 1
        for _ in range(100):
            if _recorded_assistant_transcripts():
                break
            await asyncio.sleep(0.01)

    _run_bot_with_delivery(monkeypatch, deliver)
    stored = MemoryStore(data_dir).stored_client_turn(turn_id)
    assert stored is not None
    assert stored.text == "I want to slow down."
    [reply] = (cast(dict[str, object], message) for message in _recorded_assistant_transcripts())
    assert reply["text"] == fallback
    assert reply["safety_action"] is True
    assert [purpose for _, purpose in asks] == ["chat", "chat"]


def test_streaming_quota_denial_commits_and_voices_one_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    import httpx

    from tests.suites.integration.test_voice_turn_pipeline import (
        _assert_durable_replies,
        _recorded_assistant_transcripts,
        _RecordingTransport,
        _run_bot_with_delivery,
    )
    from therapy.extensions import LLMRoute
    from therapy.integrations.pipecat import pipeline

    route = LLMRoute(
        "openai_compatible", "fixture", api_key="connection-key",
        base_url="https://gateway.invalid/v1", credential_ref="stream",
        credential_generation="2", route_stamp="stream:1:2:1",
    )
    sent: list[httpx.Request] = []
    quota: list[tuple[str, str, str, int, float | None]] = []

    async def provider(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(402, json={"error": {"message": "upstream-canary"}})

    def report(slot: str, ref: str, generation: str, status: int, delay: float | None) -> None:
        quota.append((slot, ref, generation, status, delay))

    def make_stub_service(
        _route: LLMRoute | None = None, *, account_id: str | None = None,
    ) -> object:
        return pipeline._streaming_route_service(route, account_id)

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", provider)
    monkeypatch.setattr(pipeline, "make_llm_service", make_stub_service)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_llm=lambda _owner, _purpose: route, report_provider_status=report,
        is_route_current=lambda _owner, _slot, stamp: stamp == route.route_stamp,
    ),))

    async def ask(handler: _AppMessageHandler, incoming: object) -> None:
        await handler(incoming, {"type": "voice_replies", "enabled": True}, "test-client")
        await handler(incoming, {"type": "user_text", "text": "Can we talk?"}, "test-client")
        for _ in range(100):
            if _recorded_assistant_transcripts():
                break
            await asyncio.sleep(0.02)

    _run_bot_with_delivery(monkeypatch, ask)
    _assert_durable_replies("I can't answer right now. Please try again in a little while.")
    assert _RecordingTransport.current is not None
    tts_audio = _RecordingTransport.current.output_processor.tts_audio
    assert len(tts_audio) == 1
    assert len(tts_audio[0].audio) > 0
    assert len(_recorded_assistant_transcripts()) == 1
    [request] = sent
    assert request.headers.get("authorization") == "Bearer connection-key"
    assert quota == [("llm", "stream", "2", 402, None)]
