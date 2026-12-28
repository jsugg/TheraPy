"""Exercise extension route decisions at outbound inference boundaries."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from therapy import extensions
from therapy.acceptance import AcceptanceEmbedding
from therapy.dialogue.text_turn import TextTurnService
from therapy.knowledge.context import ContextAssembler
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore

pytestmark = pytest.mark.integration


def _canonical_owner(_root: Path) -> str:
    return "canonical-owner"


def _service(data_dir: Path) -> TextTurnService:
    store = MemoryStore(data_dir)
    model = UserModel(data_dir)
    return TextTurnService(
        store=store, model=model,
        context=ContextAssembler(model, store, embedder=AcceptanceEmbedding()),
    )


def test_http_turn_resolves_current_route_for_canonical_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy import lifecycle
    from therapy.extensions import LLMRoute, WorkerPolicy

    monkeypatch.setattr(lifecycle, "account_for_root", _canonical_owner)
    seen: list[tuple[str, str]] = []
    sent: list[tuple[str, str | None]] = []
    keys = iter(("first-key", "second-key"))

    def resolve(account_id: str, purpose: str) -> LLMRoute:
        seen.append((account_id, purpose))
        key = next(keys)
        return LLMRoute(
            "openai_compatible", "fixture", api_key=key,
            base_url="https://gateway.invalid/v1", credential_ref=key,
        )

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append((str(request.url), request.headers.get("Authorization")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "Routed."}}]})

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=resolve),))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    service = _service(tmp_path)
    service.context.local_model = True

    async def run() -> tuple[str, str]:
        first = await service.turn("First question", "en")
        second = await service.turn("Second question", "en", session_id=first.session_id)
        return first.reply, second.reply

    assert asyncio.run(run()) == ("Routed.", "Routed.")
    assert not service.context.local_model
    assert seen == [("canonical-owner", "chat")] * 2
    assert sent == [
        ("https://gateway.invalid/v1/chat/completions", "Bearer first-key"),
        ("https://gateway.invalid/v1/chat/completions", "Bearer second-key"),
    ]


@pytest.mark.parametrize("status", [401, 402, 403])
@pytest.mark.parametrize("fallback", [None, "Local fallback."])
def test_http_provider_denial_commits_once(
    status: int, fallback: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.extensions import LLMRoute, ReplyPolicyOverride, WorkerPolicy

    attempts: list[str | None] = []
    reports: list[tuple[str, str, str, int, float | None]] = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-default-key")

    def report(slot: str, ref: str, generation: str, code: int, retry_after: float | None) -> None:
        reports.append((slot, ref, generation, code, retry_after))

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        attempts.append(request.headers.get("Authorization"))
        return httpx.Response(status, text="fixture upstream content")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_llm=lambda _owner, _purpose: LLMRoute(
            "openai_compatible", "fixture", api_key="account-key",
            base_url="https://gateway.invalid/v1", credential_ref="fixture",
            credential_generation="2",
        ),
        reply_policy=(
            lambda _context: ReplyPolicyOverride(
                fallback_reply=fallback,
                safety_action=True,
                requires_draft_qualification=False,
            )
        )
        if fallback else None,
        report_provider_status=report,
    ),))
    result = asyncio.run(_service(tmp_path).turn("Can we talk?", "es"))
    assert result.reply == (fallback or "No puedo responder ahora mismo. Inténtalo de nuevo en un momento.")
    assert result.safety_action is bool(fallback)
    assert not result.processing_failed
    assert attempts == ["Bearer account-key"]
    assert reports == [("llm", "fixture", "2", status, None)]


def test_http_route_is_checked_at_transport_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.extensions import LLMRoute, WorkerPolicy

    sent: list[httpx.Request] = []
    checked: list[tuple[str, str, str]] = []

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Unexpected."}}]})

    def is_current(account_id: str, slot: str, stamp: str) -> bool:
        checked.append((account_id, slot, stamp))
        return False

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_llm=lambda _owner, _purpose: LLMRoute(
            "openai_compatible", "fixture", api_key="account-key",
            base_url="https://gateway.invalid/v1", route_stamp="r:1:1:2",
        ),
        is_route_current=is_current,
    ),))
    result = asyncio.run(_service(tmp_path).turn("Can we talk?", "pt"))
    assert result.reply == "Não consigo responder agora. Tente novamente daqui a pouco."
    assert len(checked) == 1
    assert checked[0][1:] == ("chat", "r:1:1:2")
    assert sent == []


def test_background_artifacts_resolve_the_source_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy import lifecycle
    from therapy.dialogue.dispatch import background_reply_source
    from therapy.extensions import LLMRoute, WorkerPolicy
    from therapy.memory.summarizer import LLMSummarizer, complete, entitle

    monkeypatch.setattr(lifecycle, "account_for_root", _canonical_owner)
    seen: list[tuple[str, str]] = []
    sent: list[str | None] = []

    def resolve(account_id: str, purpose: str) -> LLMRoute:
        seen.append((account_id, purpose))
        return LLMRoute(
            "openai_compatible", "fixture", api_key="background-key",
            base_url="https://gateway.invalid/v1", route_stamp="background:1:2:3",
        )

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "A routed title"}}]})

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=resolve),))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    turns = [{"role": "user", "text": "A synthetic topic", "language": "en"}] * 6

    async def run() -> None:
        with background_reply_source(tmp_path, "fixture"):
            assert await LLMSummarizer().summarize(turns) == "A routed title"
            assert await entitle(turns) == "A routed title"
            assert await complete("Summarize.", "Synthetic", account_id="explicit") == "A routed title"

    asyncio.run(run())
    assert seen == [("canonical-owner", "background")] * 2 + [("explicit", "background")]
    assert sent == ["Bearer background-key"] * 3


def test_ollama_route_cannot_replace_the_server_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy.extensions import InferenceRouteUnavailable, LLMRoute, WorkerPolicy
    from therapy.inference_routing import resolve_llm

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.delenv("THERAPY_OLLAMA_REMOTE_BASE_URL", raising=False)
    monkeypatch.setenv("THERAPY_LLM_MODEL", "loaded")
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_llm=lambda _owner, _purpose: LLMRoute(
            "ollama", "other-model", base_url="http://localhost:11434/v1",
        ),
    ),))
    with pytest.raises(InferenceRouteUnavailable, match="not_admitted"):
        resolve_llm("account", "chat")


def test_streaming_provider_denial_replaces_the_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Awaitable, Callable
    from typing import cast

    from openai import APIStatusError
    from pipecat.frames.frames import ErrorFrame, Frame, LLMTextFrame

    from therapy.extensions import ProviderQuotaOrAuthError
    from therapy.integrations.pipecat import observability, pipeline

    service = pipeline.DeterministicTestLLM()
    frames: list[Frame] = []
    failures: list[int] = []

    async def push(frame: Frame, *_args: object) -> None:
        frames.append(frame)

    async def unavailable(error: observability.ProviderDenied) -> str:
        assert isinstance(error, ProviderQuotaOrAuthError)
        failures.append(error.status)
        return "Try again shortly."

    monkeypatch.setattr(service, "push_frame", push)
    observability.build_task_telemetry(service, session_id=None, pc_id="fixture", on_provider_denied=unavailable)
    request = httpx.Request("POST", "https://provider.invalid")
    exc = APIStatusError("upstream-canary", response=httpx.Response(402, request=request), body=None)
    failure = ErrorFrame(error="upstream-canary", exception=exc)
    dispatch_error = cast(Callable[[ErrorFrame], Awaitable[None]], service.push_error_frame)
    async def run() -> None:
        await dispatch_error(failure)

    asyncio.run(run())
    assert failures == [402]
    assert not [frame for frame in frames if isinstance(frame, ErrorFrame)]
    assert [frame.text for frame in frames if isinstance(frame, LLMTextFrame)] == ["Try again shortly."]


@pytest.mark.parametrize("conflict", [False, True])
def test_resolver_failure_cannot_use_server_credentials(
    conflict: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.extensions import LLMRoute, WorkerPolicy

    def fail(_owner: str, _purpose: str) -> LLMRoute:
        raise ValueError("unexpected-provider-canary")

    def route(_owner: str, _purpose: str) -> LLMRoute:
        return LLMRoute("anthropic", "fixture", api_key="extension-key")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-key")
    monkeypatch.setattr(extensions, "_worker_policies", (
        WorkerPolicy(resolve_llm=route), WorkerPolicy(resolve_llm=route if conflict else fail),
    ))
    sent: list[httpx.Request] = []

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Unexpected."}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    result = asyncio.run(_service(tmp_path).turn("Can we talk?", "en"))
    assert result.reply == "I can't answer right now. Please try again in a little while."
    assert sent == []


def test_server_key_file_does_not_follow_a_replacement_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import stat

    from therapy.extensions import InferenceRouteUnavailable
    from therapy.inference_routing import llm_key

    secret_dir = (tmp_path / "secrets").resolve()
    secret_dir.mkdir(mode=0o700)
    secret_dir.chmod(0o700)
    fixture_ancestors = {
        (info.st_dev, info.st_ino)
        for ancestor in secret_dir.parents
        for info in (ancestor.stat(),)
    }
    actual_fstat = os.fstat

    def trusted_fixture_ancestors(fd: int) -> os.stat_result:
        info = actual_fstat(fd)
        if stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) in fixture_ancestors:
            return os.stat_result((info.st_mode & ~0o022, *info[1:]))
        return info

    monkeypatch.setattr(os, "fstat", trusted_fixture_ancestors)
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "environment-key")
    key = secret_dir / "key"
    key.write_text("file-key\n")
    key.chmod(0o600)
    monkeypatch.setenv("THERAPY_LLM_API_KEY_FILE", str(key))
    assert llm_key("anthropic") == "file-key"

    secret_dir.chmod(0o770)
    try:
        with pytest.raises(InferenceRouteUnavailable, match="credential_unavailable"):
            llm_key("anthropic")
    finally:
        secret_dir.chmod(0o700)

    replacement = secret_dir / "replacement-key"
    key.rename(replacement)
    key.symlink_to(replacement)
    with pytest.raises(InferenceRouteUnavailable, match="credential_unavailable"):
        llm_key("anthropic")


def test_worker_finalization_routes_each_artifact_for_the_scheduled_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from therapy.extensions import LLMRoute, WorkerPolicy
    from therapy.knowledge.distill import EXTRACTION_PROMPT
    from therapy.memory import finalizer
    from therapy.memory.summarizer import SUMMARY_PROMPT, TITLE_PROMPT
    from therapy.voice.workers.host import WorkerHost
    from therapy.voice.workers.protocol import ControlEnvelope
    from therapy.voice.workers.service import CommandExecutor

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    session = store.create_session()
    for count in range(6):
        store.add_turn(session, "user", "voice", "en", f"I am considering topic {count}.")
    seen: list[tuple[str, str]] = []
    sent: list[tuple[str | None, str]] = []

    def resolve(account_id: str, purpose: str) -> LLMRoute:
        seen.append((account_id, purpose))
        return LLMRoute(
            "openai_compatible", "fixture", api_key="worker-key",
            base_url="https://gateway.invalid/v1",
        )

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        prompt = str(json.loads(request.content)["messages"][0]["content"])
        sent.append((request.headers.get("authorization"), prompt))
        reply = "[]" if prompt.startswith(EXTRACTION_PROMPT.split("{", 1)[0]) else "A routed title"
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    async def stores(_account: Path | None = None) -> tuple[MemoryStore, UserModel]:
        return store, model

    async def finish() -> str:
        executor = CommandExecutor(ControlEnvelope(boot_id="test", worker_index=1, incarnation="test"), worker_count=1)
        host = WorkerHost(executor, data_dir_of=lambda _account: tmp_path, account_stores=stores)
        completed: asyncio.Future[str] = asyncio.get_running_loop().create_future()

        def event(kind: str, *, account_id: str, body: dict[str, object]) -> None:
            assert account_id == "scheduled"
            if kind == "admission_request":
                host._mirror.grant_heard({"body": body})  # pyright: ignore[reportPrivateUsage]
            elif kind == "finalize_done":
                completed.set_result(str(body["outcome"]))

        monkeypatch.setattr(executor, "emit", event)
        admission = host._finalize_start({"account_id": "scheduled", "body": {  # pyright: ignore[reportPrivateUsage]
            "session_id": session, "slot": "1", "lease_g": store.session_lease(session),
        }})
        assert admission.reply is not None
        return await asyncio.wait_for(completed, timeout=5)

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=resolve),))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    assert asyncio.run(finish()) == finalizer.FINALIZE_FINISHED
    assert len(sent) == 4
    assert seen == [("scheduled", "background")] * 4
    assert {key for key, _prompt in sent} == {"Bearer worker-key"}
    assert any(prompt == SUMMARY_PROMPT for _key, prompt in sent)
    assert any(prompt.startswith(TITLE_PROMPT.split("{", 1)[0]) for _key, prompt in sent)
    assert any(prompt.startswith(EXTRACTION_PROMPT.split("{", 1)[0]) for _key, prompt in sent)


def test_transcript_ipc_rejects_a_stale_stamp_at_both_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    import os

    from therapy.extensions import WorkerPolicy
    from therapy.inference.client import InferenceClient
    from therapy.inference.service import InferenceService
    from therapy.voice.fence import own_session

    current = "route-a:1:key-1:1"
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        is_route_current=lambda owner, slot, stamp: owner == "account" and slot == "live_stt" and stamp == current,
    ),))
    pcm = b"\x00\x10" * 800
    socket = Path(os.path.relpath(tmp_path / "inference.sock"))

    async def run() -> None:
        nonlocal current
        service = InferenceService(socket)
        server = await asyncio.start_unix_server(service._connection, path=socket)  # pyright: ignore[reportPrivateUsage]
        client = InferenceClient(socket, deadline_s=2)
        own_session("session", account_id="account")

        async def remember(turn: str, stamp: str) -> None:
            await client.remember_transcript(
                turn, sha256=hashlib.sha256(pcm).hexdigest(), samples=len(pcm) // 2,
                first_loud=0, text="Words heard.", language="en", route_stamp=stamp,
            )

        async with server:
            try:
                start = current
                await remember("control", start)
                assert await client.recall_transcript(pcm, turn_id="control", route_stamp=start) == (
                    "Words heard.", "en", "unknown", None,
                )

                await remember("before-reassignment", start)
                await client.recall_transcript(pcm, turn_id="barrier", route_stamp=start)
                current = "route-b:1:key-2:2"
                current = "route-a:1:key-1:3"
                assert await client.recall_transcript(pcm, turn_id="before-reassignment", route_stamp=current) is None
                assert await client.recall_transcript(pcm, turn_id="before-reassignment", route_stamp=start) is None

                await remember("after-reassignment", start)
                assert await client.recall_transcript(pcm, turn_id="after-reassignment", route_stamp=start) is None
                await remember("fresh", current)
                assert await client.recall_transcript(pcm, turn_id="fresh", route_stamp=current) is not None
            finally:
                await client.close()

    asyncio.run(run())


def test_batch_and_inherited_live_stt_stop_sending_chunks_on_midstream_revocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import hashlib
    import json
    from collections.abc import AsyncGenerator
    from typing import cast

    from therapy.extensions import STTRoute, WorkerPolicy
    from therapy.integrations.pipecat import pipeline
    from therapy.speech import scribe
    from therapy.voice.fence import own_session
    from therapy.voice.live_scribe import LiveScribe
    from therapy.voice.stream_wire import PcmFrame, TurnAudioStream, TurnEnded

    sent_frames: list[str] = []
    revoked = False

    class FakeSocket:
        def __init__(self) -> None:
            self._started = False

        async def recv(self) -> str:
            if not self._started:
                self._started = True
                return json.dumps({"message_type": "session_started"})
            await asyncio.sleep(5)
            return ""

        async def send(self, message: str, /) -> None:
            nonlocal revoked
            sent_frames.append(message)
            revoked = True

        async def close(self) -> None:
            return None

    @contextlib.asynccontextmanager
    async def fake_connect(_url: str, _headers: dict[str, str]) -> AsyncGenerator[FakeSocket]:
        yield FakeSocket()

    fake_stt = scribe.ScribeSTT("k-test", connect=fake_connect, credential_ref="stt-ref")

    def fake_for_route(_route: STTRoute | None, _default: scribe.ScribeSTT | None = None) -> scribe.ScribeSTT:
        return fake_stt

    monkeypatch.setattr(scribe, "for_route", fake_for_route)

    # 1. Batch STT with explicit route: 3 chunks -> stops before chunk 2 after revocation on chunk 1.
    route = STTRoute(
        "elevenlabs", api_key="k-test", credential_ref="stt-ref", credential_generation="gen1",
        route_id="r", route_revision="1", route_stamp="r:1:gen1:1", allow_local_fallback=True,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_stt=lambda _owner: route,
        is_route_current=lambda _owner, _slot, _stamp: not revoked,
    ),))
    pcm = (b"\x00\x20" * 1600) * 3  # 3x 100ms chunks

    async def run_batch() -> object:
        own_session("batch-session", account_id="acct-1")
        return await pipeline._heard_by_scribe(pcm, "en", 0.6, turn_id=None)  # pyright: ignore[reportPrivateUsage]

    assert asyncio.run(run_batch()) is None
    assert len(sent_frames) == 1

    # 2. Inherited LiveScribe (route=None): revoking inherited route aborts the very next send!
    sent_frames.clear()
    revoked = False
    remembered: list[object] = []
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        is_route_current=lambda _owner, slot, stamp: slot == "live_stt" and stamp == "" and not revoked,
    ),))
    chunk = b"\x00\x20" * 1600
    digest = hashlib.sha256(chunk + chunk).hexdigest()

    class FakeStream:
        rate = scribe.RATE
        turn_id = "turn-inherited"

        async def events(self) -> AsyncGenerator[object]:
            yield PcmFrame(0, chunk)
            yield PcmFrame(1600, chunk)
            yield TurnEnded("accepted", None, 0, 3200, 3200, digest)

    async def remember(*args: object) -> None:
        remembered.append(args)

    asyncio.run(LiveScribe(fake_stt, remember, account_id="acct-1", route=None).run(cast(TurnAudioStream, FakeStream())))
    assert len(sent_frames) == 1  # second frame and commit aborted immediately once revoked
    assert remembered == []


def test_active_cloud_tts_truncates_on_hard_revocation(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import AsyncGenerator
    from typing import Any, cast

    from pipecat.frames.frames import Frame, TTSAudioRawFrame
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from therapy.extensions import TTSRoute, WorkerPolicy
    from therapy.integrations.pipecat import pipeline
    from therapy.speech.providers import ElevenLabsProvider

    revoked = False
    yielded_source_chunks = 0

    class FakeEleven(ElevenLabsProvider):
        async def synthesize_stream(
            self,
            text: str,
            *,
            voice: str,
            language: str,
            speed: float = 1.0,
            previous_text: str | None = None,
            next_text: str | None = None,
            before_request: Any = None,
            on_usage: Any = None,
            require_explicit_callbacks: bool = False,
        ) -> AsyncGenerator[bytes, None]:
            nonlocal yielded_source_chunks
            del (
                text,
                voice,
                language,
                speed,
                previous_text,
                next_text,
                before_request,
                on_usage,
                require_explicit_callbacks,
            )
            for _ in range(4):
                yielded_source_chunks += 1
                yield b"\x01\x00" * 480

    provider = FakeEleven("k-tts", credential_ref="tts-ref", credential_generation="gen1")
    route = TTSRoute(
        "elevenlabs", api_key="k-tts", credential_ref="tts-ref", credential_generation="gen1",
        route_id="tts", route_revision="1", route_stamp="tts:1:gen1:1", allow_local_fallback=False,
    )
    def fake_provider(_route: TTSRoute | None) -> ElevenLabsProvider:
        return provider

    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    monkeypatch.setattr(pipeline, "provider_for_route", fake_provider)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        is_route_current=lambda _owner, slot, stamp: slot == "tts" and stamp == route.route_stamp and not revoked,
    ),))
    service: Any = pipeline._SharedVoiceKokoroTTSService(  # pyright: ignore[reportPrivateUsage]
        settings=KokoroTTSSettings(voice="af_heart", language=Language.EN),
        account_id="acct-1",
        route=route,
    )
    service._sample_rate = 24_000
    frames: list[Frame] = []

    async def run() -> None:
        nonlocal revoked
        stream = cast(AsyncGenerator[Frame, None], service.run_tts("Hello world.", context_id="ctx-1"))
        async for frame in stream:
            frames.append(frame)
            if isinstance(frame, TTSAudioRawFrame):
                revoked = True

    asyncio.run(run())
    audio_frames = [f for f in frames if isinstance(f, TTSAudioRawFrame)]
    assert len(audio_frames) == 1
    assert any(isinstance(f, pipeline._SynthesisTruncatedFrame) for f in frames)  # pyright: ignore[reportPrivateUsage]
    assert yielded_source_chunks <= 2


def test_unrouted_voice_http_500_is_sanitized_in_error_frames() -> None:
    from pipecat.frames.frames import ErrorFrame, Frame

    from therapy.integrations.pipecat.observability import (
        _sanitize_provider_errors,  # pyright: ignore[reportPrivateUsage]
    )

    emitted: list[ErrorFrame] = []

    class DummyService:
        async def push_error_frame(self, error: ErrorFrame) -> None:
            emitted.append(error)

        async def push_frame(self, _frame: Frame) -> None:
            return None

    class Upstream500(Exception):
        status_code = 500

    svc = DummyService()
    _sanitize_provider_errors(svc, None)
    err = ErrorFrame(error="Upstream echoed sk-secret-token", exception=Upstream500("sk-secret-token"))
    asyncio.run(svc.push_error_frame(err))
    assert len(emitted) == 1
    assert emitted[0].error == "LLM provider returned HTTP 500"
    assert emitted[0].exception is None
    assert "sk-secret-token" not in emitted[0].error


def test_extension_managed_402_cooldown_does_not_trip_local_60s_scribe_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    from collections.abc import AsyncGenerator

    from therapy.extensions import CredentialSlot, WorkerPolicy
    from therapy.speech import scribe

    class _NeverSocket:
        async def send(self, _message: str, /) -> None:
            return None

        async def recv(self) -> str:
            return ""

        async def close(self) -> None:
            return None

    @contextlib.asynccontextmanager
    async def fail_402(_url: str, _headers: dict[str, str]) -> AsyncGenerator[_NeverSocket]:
        from websockets.datastructures import Headers
        from websockets.exceptions import InvalidStatus
        from websockets.http11 import Response

        raise InvalidStatus(Response(402, "Payment Required", Headers()))
        yield _NeverSocket()  # pragma: no cover

    def ignore_status(_slot: CredentialSlot, _ref: str, _gen: str, _status: int, _retry: float | None) -> None:
        return None

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        is_credential_available=lambda _slot, _ref, _gen: True,
        report_provider_status=ignore_status,
    ),))
    stt = scribe.ScribeSTT("k-test", connect=fail_402, credential_ref="stt-ref")

    async def attempt() -> None:
        async with stt.session("en"):
            pass

    with pytest.raises(scribe.ScribeError) as err:
        asyncio.run(attempt())
    assert err.value.status == 402
    assert stt.available is True


def test_missing_default_speech_key_allows_lifespan_startup_with_speech_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import cast

    from fastapi.testclient import TestClient

    from tests.utils.type_contracts import HttpTestClient
    from therapy.extensions import Extension
    from therapy.server import app as app_mod
    from therapy.speech import scribe

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setenv("THERAPY_TTS", "elevenlabs")
    monkeypatch.setenv("THERAPY_STT", "elevenlabs")
    monkeypatch.setenv("THERAPY_ELEVENLABS_API_KEY_FILE", str(tmp_path / "missing-key"))
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.setattr(scribe, "_resolved", False)
    monkeypatch.setattr(scribe, "_configured", None)
    previous = extensions.get_extensions()
    extensions.install_extensions((Extension(
        resolve_tts=lambda _acct: None,
        resolve_stt=lambda _acct: None,
    ),))
    try:
        with TestClient(app_mod.app) as raw_client:
            client = cast(HttpTestClient, raw_client)
            assert client.get("/health").status_code == 200
    finally:
        extensions.install_extensions(previous)
        monkeypatch.setattr(scribe, "_resolved", False)
        monkeypatch.setattr(scribe, "_configured", None)


def test_policy_completion_binds_credential_identity_to_wire_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.dialogue.dispatch import (
        ProviderNotAdmitted,
        ReplyDispatch,
        reply_dispatch_scope,
    )
    from therapy.dialogue.policy_completion import (
        check_completion_policy,
        complete_with_metadata,
    )
    from therapy.extensions import (
        CapturePolicy,
        InferenceRouteUnavailable,
        ProviderIdentity,
        ReplyPolicyContext,
        ReplyPolicyOverride,
        WorkerPolicy,
    )

    endpoint = "https://chat.example.test/v1/chat/completions"
    expected_key = b"synthetic-bound-secret-key"
    seen: list[ProviderIdentity] = []
    sent: list[str] = []

    def admit(_ctx: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        seen.append(identity)
        return (
            identity.credential_ref == "bound-ref"
            and identity.credential_matches is not None
            and identity.credential_matches(expected_key)
        )

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sent.append(request.headers.get("Authorization", ""))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setenv("THERAPY_LLM_CREDENTIAL_REF", "bound-ref")
    monkeypatch.setenv("THERAPY_LLM_MODEL_REVISION", "fixture")
    monkeypatch.setenv("THERAPY_LLM_RETENTION_POLICY", "zero_retention")
    dispatch = ReplyDispatch(
        ReplyPolicyContext("acct-1", "sess-1", "en", None, "standard", False),
        ReplyPolicyOverride(capture_policy=CapturePolicy(True, "private", "1")),
        (WorkerPolicy(admit_provider=admit),),
    )

    with reply_dispatch_scope(dispatch):
        with pytest.raises(ProviderNotAdmitted):
            check_completion_policy(endpoint, None, api_key=None)
        with pytest.raises(ProviderNotAdmitted):
            check_completion_policy(endpoint, None, api_key="wrong-key")
        check_completion_policy(endpoint, None, api_key=expected_key.decode())
        assert expected_key.decode() not in repr(seen[-1])
        with pytest.raises(InferenceRouteUnavailable, match="credential_unavailable"):
            asyncio.run(complete_with_metadata(endpoint, {"messages": []}, headers=None))
        with pytest.raises(InferenceRouteUnavailable, match="credential_unavailable"):
            asyncio.run(complete_with_metadata(
                endpoint, {"messages": []}, headers={"Authorization": "Bearer wrong-key"},
            ))
        result = asyncio.run(complete_with_metadata(
            endpoint, {"messages": []}, headers={"Authorization": f"Bearer {expected_key.decode()}"},
        ))
        assert result == "ok"
    assert sent == [f"Bearer {expected_key.decode()}"]


@pytest.mark.parametrize("status_code", [400, 500])
def test_unrouted_voice_http_errors_are_sanitized_in_error_frames(status_code: int) -> None:
    from pipecat.frames.frames import ErrorFrame, Frame

    from therapy.integrations.pipecat.observability import (
        _sanitize_provider_errors,  # pyright: ignore[reportPrivateUsage]
    )

    emitted: list[ErrorFrame] = []

    class DummyService:
        async def push_error_frame(self, error: ErrorFrame) -> None:
            emitted.append(error)

        async def push_frame(self, _frame: Frame) -> None:
            return None

    class UpstreamError(Exception):
        def __init__(self, message: str, code: int) -> None:
            super().__init__(message)
            self.status_code = code

    svc = DummyService()
    _sanitize_provider_errors(svc, None)
    exc = UpstreamError("sk-secret-token", status_code)
    err = ErrorFrame(error="Upstream echoed sk-secret-token", exception=exc)
    asyncio.run(svc.push_error_frame(err))
    assert len(emitted) == 1
    assert emitted[0].error == f"LLM provider returned HTTP {status_code}"
    assert emitted[0].exception is None
    assert "sk-secret-token" not in emitted[0].error


def test_inherited_post_completion_invokes_is_route_current(monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy.dialogue.llm_transport import llm_request_scope, post_completion
    from therapy.extensions import WorkerPolicy

    calls: list[tuple[str, str, str]] = []

    async def receive(_transport: httpx.AsyncHTTPTransport, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    def current(account: str, slot: str, stamp: str) -> bool:
        calls.append((account, slot, stamp))
        return True

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(is_route_current=current),))
    with llm_request_scope("synthetic-account", "chat"):
        response = asyncio.run(post_completion("https://fixture.invalid/v1", {}, None, route=None))
    assert response.status_code == 200
    assert calls == [("synthetic-account", "chat", "")]


def test_same_host_ollama_rejects_mismatched_model_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy.extensions import InferenceRouteUnavailable, LLMRoute, WorkerPolicy
    from therapy.inference_routing import resolve_llm

    base = "http://localhost:11434/v1"
    monkeypatch.setenv("THERAPY_LLM_MODEL", "loaded")
    monkeypatch.setenv("OLLAMA_BASE_URL", base)
    monkeypatch.delenv("THERAPY_OLLAMA_REMOTE_BASE_URL", raising=False)
    candidate = LLMRoute(
        "ollama", "loaded", base_url=base, model_revision="other-revision",
        allow_opaque_failover=False, retention_policy="local_only",
    )
    def resolve_candidate(_acct: str, _purpose: str) -> LLMRoute:
        return candidate

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=resolve_candidate),))
    with pytest.raises(InferenceRouteUnavailable, match="not_admitted"):
        resolve_llm("fixture", "chat")


def test_inherited_openrouter_streaming_checks_credential_before_each_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any, cast

    from therapy.extensions import WorkerPolicy
    from therapy.integrations.pipecat import pipeline

    monkeypatch.setenv("THERAPY_LLM", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-key")
    monkeypatch.setenv("THERAPY_LLM_CREDENTIAL_REF", "synthetic-ref")
    monkeypatch.delenv("THERAPY_LLM_API_KEY_FILE", raising=False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    checked: list[tuple[str, str, str]] = []
    requests: list[str] = []

    def available(slot: str, ref: str, gen: str) -> bool:
        checked.append((slot, ref, gen))
        return True

    async def receive(_transport: httpx.AsyncHTTPTransport, req: httpx.Request) -> httpx.Response:
        requests.append(req.url.host)
        return httpx.Response(200, json={
            "id": "fixture", "model": "fixture", "object": "chat.completion", "created": 0,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(is_credential_available=available),))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    service = cast(Any, pipeline.make_llm_service())

    async def send() -> None:
        try:
            for _ in range(2):
                await service._client.chat.completions.create(
                    model="fixture", messages=[{"role": "user", "content": "ordinary request"}],
                )
        finally:
            await service._client.close()

    asyncio.run(send())
    assert requests == ["openrouter.ai", "openrouter.ai"]
    assert checked == [("llm", "synthetic-ref", ""), ("llm", "synthetic-ref", "")]


def test_for_route_preserves_scribe_network_circuit_breaker_without_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.extensions import STTRoute
    from therapy.speech import scribe

    route = STTRoute(
        "elevenlabs", api_key="synthetic-inherited-key", credential_ref="default-stt",
        credential_generation="", model="scribe_v3_live", allow_local_fallback=True,
        route_id="server-stt", route_revision="1", route_stamp="server-stt:1::1",
    )
    first = scribe.for_route(route)
    assert first is not None

    def connection_refused(*_args: object) -> object:
        raise ConnectionRefusedError("synthetic outage")

    monkeypatch.setattr(first, "_connect", connection_refused)
    with pytest.raises(scribe.ScribeError):
        asyncio.run(first.transcribe(b"\x77\x77" * 1600))
    assert not first.available
    second = scribe.for_route(route)
    assert second is first
    assert second is not None
    assert not second.available


@pytest.mark.parametrize("provider", ["anthropic", "openai_compatible"])
@pytest.mark.parametrize("slot", ["chat", "background"])
def test_inherited_llm_handoffs_invoke_is_route_current(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, provider: str, slot: str,
) -> None:
    from therapy.extensions import WorkerPolicy
    from therapy.memory.summarizer import complete

    checkpoints: list[tuple[str, str]] = []

    def current(_owner: str, purpose: str, stamp: str) -> bool:
        checkpoints.append((purpose, stamp))
        return True

    async def transport(_self: httpx.AsyncHTTPTransport, _request: httpx.Request) -> httpx.Response:
        if provider == "anthropic":
            payload: dict[str, object] = {
                "id": "msg_test", "type": "message", "role": "assistant", "model": "fixture",
                "content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        else:
            payload = {"choices": [{"message": {"content": "OK"}}]}
        return httpx.Response(200, json=payload)

    def resolve_none(_acct: str, _purpose: str) -> None:
        return None

    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.delenv("THERAPY_LLM_API_KEY_FILE", raising=False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_llm=resolve_none, is_route_current=current,
    ),))
    if slot == "background":
        assert asyncio.run(complete("Summarize.", "Synthetic.", account_id="review")) == "OK"
    else:
        assert asyncio.run(_service(data_dir).turn("Synthetic.", "en")).reply == "OK"
    assert checkpoints == [(slot, "")]


@pytest.mark.parametrize("status", [402, 503])
def test_ordinary_anthropic_http_errors_drop_upstream_sdk_context(
    monkeypatch: pytest.MonkeyPatch, status: int,
) -> None:
    from therapy.dialogue.policy_completion import ProviderRequestFailed
    from therapy.dialogue.responder import make_text_responder
    from therapy.extensions import ProviderQuotaOrAuthError

    async def response(_self: httpx.AsyncHTTPTransport, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": "Upstream maintenance", "type": "api_error"}})

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv("THERAPY_LLM_API_KEY_FILE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", response)
    expected_type = ProviderQuotaOrAuthError if status == 402 else ProviderRequestFailed
    with pytest.raises(expected_type) as error:
        asyncio.run(make_text_responder().complete_messages([{"role": "user", "content": "Synthetic."}]))
    assert type(error.value) is expected_type
    assert error.value.__context__ is None


def test_explicit_route_refuses_network_in_test_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket
    from unittest.mock import patch

    from therapy.dialogue.responder import make_text_responder
    from therapy.extensions import InferenceRouteUnavailable, LLMRoute
    from therapy.integrations.pipecat import pipeline

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    route = LLMRoute("openai_compatible", "fixture", base_url="https://testonly.invalid/v1", api_key="fixture")
    with patch.object(socket, "getaddrinfo", side_effect=OSError("offline")) as dns:
        with pytest.raises(InferenceRouteUnavailable, match="not_admitted"):
            make_text_responder(route)
        with pytest.raises(InferenceRouteUnavailable, match="not_admitted"):
            pipeline.make_llm_service(route)
        assert dns.call_count == 0


@pytest.mark.parametrize(("server_url", "candidate_url"), [
    ("http://localhost:11434/v1", "http://127.0.0.1:11434/v1"),
    ("http://[0:0:0:0:0:0:0:1]:11434/v1", "http://[::1]:11434/v1"),
    ("http://[::1]:11434/v1", "http://[0:0:0:0:0:0:0:1]:11434/v1"),
    ("http://[::ffff:127.0.0.1]:11434/v1", "http://127.0.0.1:11434/v1"),
    ("http://127.0.0.2:11434/v1", "http://[::1]:11434/v1"),
    ("http://[0:0:0:0:0:ffff:10.0.0.5]:11434/v1", "http://10.0.0.5:11434/v1"),
    ("http://[2001:db8:0:0::1]:11434/v1", "http://[2001:db8::1]:11434/v1"),
    ("http://xn--fa-hia.example.test:11434/v1", "http://faß.example.test:11434/v1"),
    ("http://faß.example.test:11434/v1", "http://FAẞ.example.test:11434/v1"),
])
def test_same_host_ollama_guard_treats_loopback_aliases_as_one_origin(
    monkeypatch: pytest.MonkeyPatch, server_url: str, candidate_url: str,
) -> None:
    from therapy.extensions import InferenceRouteUnavailable, LLMRoute, WorkerPolicy
    from therapy.inference_routing import resolve_llm

    monkeypatch.setenv("OLLAMA_BASE_URL", server_url)
    monkeypatch.delenv("THERAPY_OLLAMA_REMOTE_BASE_URL", raising=False)
    monkeypatch.setenv("THERAPY_LLM_MODEL", "loaded")
    candidate = LLMRoute(
        "ollama", "loaded", model_revision="different", base_url=candidate_url,
        retention_policy="local_only", allow_opaque_failover=False,
    )

    def resolve_candidate(_acct: str, _purpose: str) -> LLMRoute:
        return candidate

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=resolve_candidate),))
    with pytest.raises(InferenceRouteUnavailable, match="not_admitted"):
        resolve_llm("example", "chat")


def test_same_host_ollama_guard_uses_httpx_idna2008_for_distinct_dedicated_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.extensions import LLMRoute, WorkerPolicy
    from therapy.inference_routing import resolve_llm

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://fass.example.test:11434/v1")
    monkeypatch.delenv("THERAPY_OLLAMA_REMOTE_BASE_URL", raising=False)
    monkeypatch.setenv("THERAPY_LLM_MODEL", "loaded")
    dedicated = LLMRoute(
        "ollama", "different", base_url="http://faß.example.test:11434/v1",
        retention_policy="standard", allow_opaque_failover=False,
    )

    def resolve_dedicated(_acct: str, _purpose: str) -> LLMRoute:
        return dedicated

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=resolve_dedicated),))
    assert resolve_llm("example", "chat") == dedicated


def test_policy_completion_rejects_mismatched_request_route_after_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.dialogue.dispatch import ReplyDispatch, reply_dispatch_scope
    from therapy.dialogue.policy_completion import (
        check_completion_policy,
        complete_with_metadata,
    )
    from therapy.extensions import (
        CapturePolicy,
        InferenceRouteUnavailable,
        LLMRoute,
        ProviderIdentity,
        ReplyPolicyContext,
        ReplyPolicyOverride,
        WorkerPolicy,
    )

    endpoint = "https://chat.example.test/v1/chat/completions"
    route_a = LLMRoute(
        "openai_compatible", "fixture", api_key="admitted-key-a", credential_ref="ref-a",
        credential_generation="gen-a", base_url="https://chat.example.test/v1",
        retention_policy="zero_retention", route_id="r-a", route_revision="1", route_stamp="r-a:1:gen-a:1",
    )
    route_b = LLMRoute(
        "openai_compatible", "fixture", api_key="swapped-key-b", credential_ref="ref-a",
        credential_generation="gen-a", base_url="https://chat.example.test/v1",
        retention_policy="zero_retention", route_id="r-a", route_revision="1", route_stamp="r-a:1:gen-a:1",
    )

    def admit(_ctx: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        return identity.credential_matches is not None and identity.credential_matches(b"admitted-key-a")

    dispatch = ReplyDispatch(
        ReplyPolicyContext("acct-1", "sess-1", "en", None, "standard", False),
        ReplyPolicyOverride(capture_policy=CapturePolicy(True, "private", "1")),
        (WorkerPolicy(admit_provider=admit),),
    )
    with reply_dispatch_scope(dispatch):
        check_completion_policy(endpoint, route_a)
        with pytest.raises(InferenceRouteUnavailable, match="credential_unavailable"):
            asyncio.run(complete_with_metadata(
                endpoint, {"messages": []}, headers={"Authorization": "Bearer swapped-key-b"}, route=route_b,
            ))


def test_strict_speech_unavailable_does_not_fall_back_to_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from tests.suites.unit.test_tts_providers import (
        _AnsweringSynthesis,  # pyright: ignore[reportPrivateUsage]
        _audio,  # pyright: ignore[reportPrivateUsage]
        _delegated_voice,  # pyright: ignore[reportPrivateUsage]
        _speak,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.extensions import InferenceRouteUnavailable, WorkerPolicy
    from therapy.integrations.pipecat import pipeline
    from therapy.voice.fence import own_session

    def strict_stt(_account: str) -> None:
        raise InferenceRouteUnavailable("credential_unavailable", allow_local_fallback=False)

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_stt=strict_stt),))

    async def run_stt() -> None:
        own_session("review-session", account_id="review-owner")
        with pytest.raises(pipeline._TranscriptionUnavailable):  # pyright: ignore[reportPrivateUsage]
            await pipeline._heard_by_scribe(b"\x01\x10" * 1600, "en", 0.5, turn_id=None)  # pyright: ignore[reportPrivateUsage]

    asyncio.run(run_stt())

    synthesis = _AnsweringSynthesis()
    _delegated_voice(monkeypatch, synthesis)
    voice = pipeline._bind_connection_voice(  # pyright: ignore[reportPrivateUsage]
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        account_id="review-owner", route_unavailable=True,
    )
    voice._sample_rate = 16000  # pyright: ignore[reportPrivateUsage]
    frames, = _speak(voice, "Hello there.")
    assert (len(synthesis.requests), len(_audio(frames))) == (0, 0)


def test_inherited_ollama_voice_checks_route_current_at_http_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any, cast

    from therapy.extensions import WorkerPolicy
    from therapy.integrations.pipecat import pipeline

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv("THERAPY_OLLAMA_REMOTE_BASE_URL", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    events: list[str] = []

    def current(_account: str, _slot: str, _stamp: str) -> bool:
        events.append("current")
        return True

    async def receive(_transport: httpx.AsyncHTTPTransport, _request: httpx.Request) -> httpx.Response:
        events.append("request")
        return httpx.Response(200, json={
            "id": "fixture", "model": "fixture", "object": "chat.completion", "created": 0,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(is_route_current=current),))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)

    async def send() -> None:
        service = cast(Any, pipeline.make_llm_service(account_id="example"))
        try:
            assert service._client._client.event_hooks["request"]
            reply = await service._client.chat.completions.create(
                model="fixture", messages=[{"role": "user", "content": "Synthetic."}],
            )
            assert reply.choices[0].message.content == "OK"
        finally:
            await service._client.close()

    asyncio.run(send())
    assert events == ["current", "request"]


def test_strict_live_stt_skips_local_decode_during_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from tests.suites.unit.test_live_speech_is_read_while_it_is_spoken import (
        PAUSED,
        _Decoder,  # pyright: ignore[reportPrivateUsage]
        _pcm,  # pyright: ignore[reportPrivateUsage]
        _Stream,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.extensions import STTRoute, WorkerPolicy
    from therapy.inference import client
    from therapy.voice import streaming_stt

    route = STTRoute(
        "elevenlabs", credential_ref="fixture", credential_generation="1",
        api_key="fixture", allow_local_fallback=False, route_stamp="speech:1:1:1",
    )

    def resolve_strict(_account: str) -> STTRoute:
        return route

    def unavailable(_slot: str, _ref: str, _gen: str) -> bool:
        return False

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_stt=resolve_strict, is_credential_available=unavailable,
    ),))
    decoder = _Decoder()

    async def transcribe(
        pcm: bytes, *, no_speech: float, language: str | None, **_kwargs: object,
    ) -> object:
        return decoder(pcm, no_speech, language)

    monkeypatch.setattr(client, "inference_client", lambda: SimpleNamespace(transcribe=transcribe))
    pcm = _pcm(PAUSED)
    stream = _Stream(pcm, (0, len(pcm) // 2))
    stream.account_id = "example"  # type: ignore[attr-defined]
    stream.session_id = "synthetic"  # type: ignore[attr-defined]
    asyncio.run(streaming_stt._watch(stream))  # pyright: ignore[reportPrivateUsage]
    assert len(decoder.calls) == 0


def test_tts_checks_route_current_immediately_before_http_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.frames.frames import TTSAudioRawFrame
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from therapy.extensions import TTSRoute, WorkerPolicy
    from therapy.integrations.pipecat import pipeline

    events: list[str] = []

    def record_cred(_slot: str, _ref: str, _gen: str) -> bool:
        events.append("credential")
        return True

    def record_admit(_acct: str, _ident: object) -> bool:
        events.append("admission")
        return True

    def record_current(_acct: str, _slot: str, _stamp: str) -> bool:
        events.append("current")
        return True

    async def receive(_transport: httpx.AsyncHTTPTransport, _request: httpx.Request) -> httpx.Response:
        events.append("request")
        return httpx.Response(200, content=bytes(2 * 480))

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        is_credential_available=record_cred,
        admit_speech_provider=record_admit,
        is_route_current=record_current,
    ),))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
    route = TTSRoute("elevenlabs", api_key="fixture", credential_ref="example", route_stamp="voice:1:1:1")

    async def say() -> None:
        service = pipeline._SharedVoiceKokoroTTSService(  # pyright: ignore[reportPrivateUsage]
            settings=KokoroTTSSettings(voice="af_heart", language=Language.EN),
            account_id="example", route=route,
        )
        service._sample_rate = 24000  # pyright: ignore[reportPrivateUsage]
        try:
            frames = [frame async for frame in service.run_tts("Hello.", context_id="fixture")]
            assert any(isinstance(frame, TTSAudioRawFrame) for frame in frames)
        finally:
            if service._speech is not None:  # pyright: ignore[reportPrivateUsage]
                await service._speech.aclose()  # pyright: ignore[reportPrivateUsage]

    asyncio.run(say())
    assert events[events.index("request") - 1] == "current"


def test_ordinary_adapters_sanitize_503_disable_redirects_and_block_test_mode_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket
    from unittest.mock import patch

    from anthropic import DefaultAsyncHttpxClient

    from therapy.dialogue.policy_completion import ProviderRequestFailed
    from therapy.dialogue.responder import make_text_responder
    from therapy.extensions import InferenceRouteUnavailable, WorkerPolicy
    from therapy.memory.summarizer import complete

    monkeypatch.setenv("THERAPY_LLM", "openai_compatible")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("THERAPY_LLM_API_KEY_FILE", raising=False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    async def unavailable(_transport: httpx.AsyncHTTPTransport, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service maintenance")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", unavailable)
    with pytest.raises(ProviderRequestFailed) as err:
        asyncio.run(make_text_responder().complete_messages([{"role": "user", "content": "Synthetic."}]))
    assert err.value.status == 503
    assert err.value.__context__ is None

    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")
    created_redirects: list[bool] = []
    original_init = DefaultAsyncHttpxClient.__init__

    def capture(client_self: DefaultAsyncHttpxClient, *args: object, **kwargs: object) -> None:
        original_init(client_self, *args, **kwargs)
        created_redirects.append(client_self.follow_redirects)

    async def receive(_transport: httpx.AsyncHTTPTransport, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "fixture", "type": "message", "role": "assistant", "model": "fixture",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })

    monkeypatch.setattr(DefaultAsyncHttpxClient, "__init__", capture)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", receive)
    assert asyncio.run(make_text_responder().complete_messages([{"role": "user", "content": "Synthetic."}])) == "ok"
    assert created_redirects == [False]

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_LLM", "openai_compatible")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")

    def resolve_none(_acct: str, _purpose: str) -> None:
        return None

    def allow_current(_acct: str, _slot: str, _stamp: str) -> bool:
        return True

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_llm=resolve_none, is_route_current=allow_current,
    ),))
    with patch.object(socket, "getaddrinfo", side_effect=OSError("offline")) as dns:
        with pytest.raises(InferenceRouteUnavailable, match="not_admitted"):
            asyncio.run(complete("Summarize.", "Synthetic.", account_id="example"))
        assert dns.call_count == 0


def test_paused_inherited_anthropic_settles_unavailable_in_one_attempt(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    from therapy.dialogue.dispatch import unavailable_reply
    from therapy.extensions import WorkerPolicy

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv("THERAPY_LLM_API_KEY_FILE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")
    monkeypatch.setenv("THERAPY_LLM_CREDENTIAL_REF", "fixture")
    checks: list[tuple[str, str, str]] = []
    requests: list[httpx.Request] = []

    def is_available(slot: str, ref: str, gen: str) -> bool:
        checks.append((slot, ref, gen))
        return False

    async def transport(_self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(is_credential_available=is_available),))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    result = asyncio.run(_service(data_dir).turn("A synthetic turn.", "en"))
    assert result.reply == unavailable_reply("en")
    assert result.processing_failed is False
    assert len(checks) == 1
    assert requests == []


@pytest.mark.parametrize("inherited", [True, False])
def test_live_scribe_refuses_network_in_test_mode_and_healthy_inherited_skips_local_cuts(
    inherited: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import socket
    from types import SimpleNamespace
    from unittest.mock import patch

    from tests.suites.unit.test_live_speech_is_read_while_it_is_spoken import (
        PAUSED,
        _Decoder,  # pyright: ignore[reportPrivateUsage]
        _pcm,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.unit.test_live_speech_is_read_while_it_is_spoken import (
        _Stream as _StreamingStream,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.unit.test_scribe_stt import SPEECH
    from tests.suites.unit.test_scribe_stt import (
        _Stream as _ScribeStream,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.extensions import STTRoute, WorkerPolicy
    from therapy.inference import client
    from therapy.speech import scribe
    from therapy.voice import live_scribe, streaming_stt

    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(tmp_path / "inference.sock"))
    monkeypatch.setenv("THERAPY_STT", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "synthetic")
    monkeypatch.delenv("THERAPY_ELEVENLABS_API_KEY_FILE", raising=False)
    monkeypatch.delenv("THERAPY_ELEVENLABS_STT_API_KEY_FILE", raising=False)
    monkeypatch.setattr(scribe, "_resolved", False)
    monkeypatch.setattr(scribe, "_configured", None)
    explicit = STTRoute("elevenlabs", api_key="synthetic")

    def resolve_target(_acct: str) -> STTRoute | None:
        return None if inherited else explicit

    def allow_cred(_slot: str, _ref: str, _gen: str) -> bool:
        return True

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_stt=resolve_target, is_credential_available=allow_cred,
    ),))

    # Offline in test mode: zero DNS lookups when no test Scribe double is injected.
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    scribe_stream = _ScribeStream(SPEECH)
    scribe_stream.account_id = "example"  # type: ignore[attr-defined]
    scribe_stream.session_id = "review"  # type: ignore[attr-defined]
    with patch.object(socket, "getaddrinfo", side_effect=OSError("offline")) as dns:
        asyncio.run(live_scribe._watch(scribe_stream, None))  # pyright: ignore[reportPrivateUsage]
        assert dns.call_count == 0

    # Healthy Scribe (both inherited and explicit) skips local pause-cut decode.
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    decoder = _Decoder()

    async def transcribe(
        pcm: bytes, *, no_speech: float, language: str | None, **_kwargs: object,
    ) -> object:
        return decoder(pcm, no_speech, language)

    monkeypatch.setattr(client, "inference_client", lambda: SimpleNamespace(transcribe=transcribe))
    pcm = _pcm(PAUSED)
    live_stream = _StreamingStream(pcm, (0, len(pcm) // 2))
    live_stream.account_id = "example"  # type: ignore[attr-defined]
    live_stream.session_id = "synthetic"  # type: ignore[attr-defined]
    asyncio.run(streaming_stt._watch(live_stream))  # pyright: ignore[reportPrivateUsage]
    assert len(decoder.calls) == 0


def test_global_scribe_respects_test_mode_injected_stub_and_skips_local_cuts_without_extension(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import socket
    from types import SimpleNamespace
    from unittest.mock import patch

    from tests.suites.unit.test_live_speech_is_read_while_it_is_spoken import (
        PAUSED,
        _Decoder,  # pyright: ignore[reportPrivateUsage]
        _pcm,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.unit.test_live_speech_is_read_while_it_is_spoken import (
        _Stream as _StreamingStream,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.unit.test_scribe_stt import SPEECH
    from tests.suites.unit.test_scribe_stt import (
        _Stream as _ScribeStream,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.extensions import STTRoute, WorkerPolicy
    from therapy.inference import client
    from therapy.speech import scribe
    from therapy.voice import live_scribe, streaming_stt

    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(tmp_path / "infer.sock"))
    monkeypatch.setenv("THERAPY_STT", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "synthetic")
    for name in ("THERAPY_ELEVENLABS_STT_API_KEY_FILE", "THERAPY_ELEVENLABS_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(extensions, "_worker_policies", ())
    monkeypatch.setattr(scribe, "_resolved", False)
    monkeypatch.setattr(scribe, "_configured", None)

    # 1. attach(hub) in test mode with no extension never subscribes network Scribe.
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    callbacks: list[object] = []

    def subscribe(cb: object) -> object:
        callbacks.append(cb)
        return lambda: None

    hub = SimpleNamespace(subscribe=subscribe)
    assert live_scribe.attach(hub) is None  # type: ignore[arg-type]
    assert callbacks == []

    # 2. Healthy global Scribe skips local pause-cut decodes even with no extension installed.
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_STREAMING_STT", "1")
    monkeypatch.setattr(scribe, "_resolved", False)
    monkeypatch.setattr(scribe, "_configured", None)
    decoder = _Decoder()

    async def transcribe(
        pcm: bytes, *, no_speech: float, language: str | None, **_kwargs: object,
    ) -> object:
        return decoder(pcm, no_speech, language)

    monkeypatch.setattr(client, "inference_client", lambda: SimpleNamespace(transcribe=transcribe))
    pcm = _pcm(PAUSED)
    paused_stream = _StreamingStream(pcm, (0, len(pcm) // 2))
    paused_stream.account_id = "example"  # type: ignore[attr-defined]
    paused_stream.session_id = "r6"  # type: ignore[attr-defined]
    asyncio.run(streaming_stt._watch(paused_stream))  # pyright: ignore[reportPrivateUsage]
    assert len(decoder.calls) == 0

    # 3. Explicit route in test mode preserves injected offline Scribe stub without DNS.
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    route = STTRoute("elevenlabs", api_key="fixture")

    def resolve_explicit(_acct: str) -> STTRoute:
        return route

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_stt=resolve_explicit),))
    used: list[bool] = []

    def fake_connect(*_args: object, **_kwargs: object) -> object:
        used.append(True)
        raise OSError("injected offline socket")

    stub = scribe.ScribeSTT("fixture", connect=fake_connect)  # type: ignore[arg-type]
    scribe_stream = _ScribeStream(SPEECH)
    scribe_stream.account_id = "example"  # type: ignore[attr-defined]
    scribe_stream.session_id = "r6"  # type: ignore[attr-defined]
    with patch.object(socket, "getaddrinfo", side_effect=OSError("offline")) as dns:
        asyncio.run(live_scribe._watch(scribe_stream, stub))  # pyright: ignore[reportPrivateUsage]
    assert used == [True]
    assert dns.call_count == 0


def test_server_ollama_route_preserves_remote_to_local_streaming_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from typing import Any, cast

    from tests.suites.unit.test_remote_ollama import delta
    from therapy.dialogue.remote_ollama import CIRCUIT_FILE_ENV
    from therapy.extensions import LLMRoute, WorkerPolicy
    from therapy.integrations.pipecat import pipeline

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv(CIRCUIT_FILE_ENV, raising=False)
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://local.invalid:11434/v1")
    monkeypatch.setenv("THERAPY_OLLAMA_REMOTE_BASE_URL", "http://remote.invalid:11434/v1")
    route = LLMRoute(
        "ollama", "fixture", base_url="http://remote.invalid:11434/v1",
        fallback_base_url="http://local.invalid:11434/v1",
        retention_policy="standard", allow_opaque_failover=True,
        route_id="server-chat", route_revision="1", route_stamp="server-chat:1::0",
    )
    events: list[str] = []

    def is_current(_acct: str, _slot: str, stamp: str) -> bool:
        events.append("current:" + stamp)
        return stamp == route.route_stamp

    async def provider(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/ps"):
            return httpx.Response(200, json={"models": []})
        events.append(request.url.host)
        if request.url.host == "remote.invalid":
            return httpx.Response(503)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=delta("Local reply.") + delta(finish="stop") + b"data: [DONE]\n\n",
        )

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(is_route_current=is_current),))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", provider)

    async def ask() -> None:
        service = cast(Any, pipeline.make_llm_service(route, account_id="example"))
        try:
            reply = await service._client.chat.completions.create(
                model="fixture", messages=[{"role": "user", "content": "Hello."}], stream=True,
            )
            async for _ in reply:
                pass
        finally:
            await service._client.close()

    asyncio.run(ask())
    assert events == [
        "current:server-chat:1::0", "remote.invalid",
        "current:server-chat:1::0", "local.invalid",
    ]

    # A server Ollama route must honor its published base_url, fallback_base_url,
    # and max_tokens even if env vars changed, and keyed Ollama routes must not
    # fall through to unauthenticated local failover.
    monkeypatch.setenv("THERAPY_OLLAMA_REMOTE_BASE_URL", "https://unpublished.invalid/v1")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11436/v1")
    published_route = LLMRoute(
        "ollama", "fixture", base_url="https://published.invalid/v1",
        fallback_base_url="http://127.0.0.1:11434/v1",
        retention_policy="standard", allow_opaque_failover=True, max_tokens=37,
        route_id="server-chat", route_revision="1", route_stamp="server-chat:1::0",
    )
    seen_requests: list[tuple[str, object]] = []

    async def capture_host(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/ps"):
            return httpx.Response(200, json={"models": []})
        body = json.loads(request.content)
        seen_requests.append((request.url.netloc.decode(), body.get("max_tokens", body.get("max_completion_tokens"))))
        if request.url.host == "published.invalid":
            return httpx.Response(503)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=delta("Published fallback reply.") + delta(finish="stop") + b"data: [DONE]\n\n",
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", capture_host)

    async def ask_published() -> None:
        service = cast(Any, pipeline.make_llm_service(published_route, account_id="example"))
        try:
            reply = await service._client.chat.completions.create(
                model="fixture", messages=[{"role": "user", "content": "Hello."}],
                max_tokens=service._settings.max_tokens, stream=True,
            )
            async for _ in reply:
                pass
        finally:
            await service._client.close()

    asyncio.run(ask_published())
    assert seen_requests == [("published.invalid", 37), ("127.0.0.1:11434", 37)]

    keyed_ollama = LLMRoute(
        "ollama", "fixture", api_key="ollama-secret", credential_ref="server-llm-key",
        base_url="https://published.invalid/v1", retention_policy="standard",
        allow_opaque_failover=True, route_id="server-chat", route_revision="1",
        route_stamp="server-chat:1::0",
    )
    assert not pipeline._uses_server_ollama_streaming(keyed_ollama)  # pyright: ignore[reportPrivateUsage]

    # Single-endpoint published route without fallback_base_url ignores malformed/changed OLLAMA_BASE_URL.
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://[::1")
    single_route = LLMRoute(
        "ollama", "fixture", base_url="http://host.docker.internal:11434/v1",
        retention_policy="standard", allow_opaque_failover=True,
        route_id="server-chat", route_revision="1", route_stamp="server-chat:1::0",
    )
    single_hosts: list[str] = []

    async def capture_single(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        single_hosts.append(request.url.netloc.decode())
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=delta("Published reply.") + delta(finish="stop") + b"data: [DONE]\n\n",
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", capture_single)

    async def ask_single() -> None:
        service = cast(Any, pipeline.make_llm_service(single_route, account_id="example"))
        try:
            reply = await service._client.chat.completions.create(
                model="fixture", messages=[{"role": "user", "content": "Hello."}], stream=True,
            )
            async for _ in reply:
                pass
        finally:
            await service._client.close()

    asyncio.run(ask_single())
    assert single_hosts == ["host.docker.internal:11434"]

    # Positional LLMRoute 7th arg stays model_revision, and malformed OLLAMA_BASE_URL
    # does not break resolving an independent per-account Ollama route.
    positional = LLMRoute(
        "openai_compatible", "alias", "fixture-key", "fixture", "1",
        "https://gateway.invalid/v1", "pinned-revision",
    )
    assert positional.model_revision == "pinned-revision"
    independent = LLMRoute(
        "ollama", "independent-model", base_url="http://127.0.0.1:11439/v1",
        retention_policy="local_only", allow_opaque_failover=False,
    )

    def resolve_indep(_acct: str, _purpose: str) -> LLMRoute:
        return independent

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=resolve_indep),))
    from therapy.inference_routing import resolve_llm

    assert resolve_llm("example", "chat") == independent

    # Validated server metadata on a published route isolates it from rejected env edits,
    # and voice empty-reply notices contain zero em dashes.
    monkeypatch.setenv("THERAPY_LLM_MODEL", "changed-server-model")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11439/v1")
    published_indep = LLMRoute(
        "ollama", "independent-model", base_url="http://127.0.0.1:11439/v1",
        retention_policy="local_only", allow_opaque_failover=False,
        validated_server_model="published-model",
        validated_server_origins=("http://host.docker.internal:11434/v1",),
    )

    def resolve_published_indep(_acct: str, _purpose: str) -> LLMRoute:
        return published_indep

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=resolve_published_indep),))
    assert resolve_llm("example", "chat") == published_indep
    assert all("\u2014" not in text for text in pipeline._EMPTY_REPLY_NOTES.values())  # pyright: ignore[reportPrivateUsage]


def test_complete_policy_reply_preserves_ollama_fallback_and_rechecks_stamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.dialogue.llm_transport import llm_request_scope
    from therapy.dialogue.responder import complete_policy_reply
    from therapy.extensions import InferenceRouteUnavailable, LLMRoute, WorkerPolicy

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    route = LLMRoute(
        "ollama",
        "loaded",
        base_url="http://primary.example.test:11435/v1",
        fallback_base_url="http://local.example.test:11434/v1",
        retention_policy="standard",
        allow_opaque_failover=True,
        route_id="server-chat",
        route_stamp="server-chat:1::2",
    )
    current_stamp = {"value": "server-chat:1::2"}
    calls: list[str] = []

    def is_current(_acct: str, _slot: str, stamp: str) -> bool:
        return stamp == current_stamp["value"]

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(is_route_current=is_current),))

    async def provider(_transport: object, request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host or "")
        if request.url.host == "primary.example.test":
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Local fallback reply."}}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", provider)

    async def run_once() -> str:
        with llm_request_scope("example", "chat", 30.0):
            return await complete_policy_reply(lambda: [{"role": "user", "content": "Hi"}], route)

    assert asyncio.run(run_once()) == "Local fallback reply."
    assert calls == ["primary.example.test", "local.example.test"]

    # Revoking the stamp during primary 503 blocks the fallback request before any local call.
    calls.clear()

    async def revoke_on_primary(_transport: object, request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host or "")
        current_stamp["value"] = "server-chat:1::3"
        return httpx.Response(503)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", revoke_on_primary)
    with pytest.raises(InferenceRouteUnavailable, match="route_revoked"):
        asyncio.run(run_once())
    assert calls == ["primary.example.test"]

    # Fallback endpoint must pass admit_provider and must never send bearer credentials.
    from therapy.dialogue.dispatch import (
        ProviderNotAdmitted,
        ReplyDispatch,
        reply_dispatch_scope,
    )
    from therapy.dialogue.policy_completion import ProviderRequestFailed
    from therapy.extensions import (
        ProviderIdentity,
        ReplyPolicyContext,
        ReplyPolicyOverride,
    )
    from therapy.integrations.pipecat import pipeline

    current_stamp["value"] = "server-chat:1::2"
    admitted: list[str] = []
    calls.clear()

    def admit_all(_ctx: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        admitted.append(identity.endpoint)
        return True

    def admit_primary_only(_ctx: ReplyPolicyContext, identity: ProviderIdentity) -> bool:
        admitted.append(identity.endpoint)
        return "primary.example.test" in identity.endpoint

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", provider)
    ctx = ReplyPolicyContext("example", "session", "en", None, "standard", False)

    async def run_with_dispatch(dispatch: ReplyDispatch, active_route: LLMRoute) -> str:
        with llm_request_scope("example", "chat", 30.0), reply_dispatch_scope(dispatch):
            return await complete_policy_reply(lambda: [{"role": "user", "content": "Hi"}], active_route)

    d_all = ReplyDispatch(ctx, ReplyPolicyOverride(), (WorkerPolicy(admit_provider=admit_all),))
    assert asyncio.run(run_with_dispatch(d_all, route)) == "Local fallback reply."
    assert admitted == [
        "http://primary.example.test:11435/v1/chat/completions",
        "http://local.example.test:11434/v1/chat/completions",
    ]

    admitted.clear()
    calls.clear()
    d_first = ReplyDispatch(ctx, ReplyPolicyOverride(), (WorkerPolicy(admit_provider=admit_primary_only),))
    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(run_with_dispatch(d_first, route))
    assert calls == ["primary.example.test"]
    assert admitted == [
        "http://primary.example.test:11435/v1/chat/completions",
        "http://local.example.test:11434/v1/chat/completions",
    ]

    # Route with api_key set (even without credential_ref) must never send credentials to fallback.
    calls.clear()
    keyed_without_ref = LLMRoute(
        "ollama",
        "loaded",
        api_key="synthetic-primary-bearer",
        base_url="http://primary.example.test:11435/v1",
        fallback_base_url="http://local.example.test:11434/v1",
        retention_policy="standard",
        allow_opaque_failover=True,
        route_id="server-chat",
        route_stamp="server-chat:1::2",
    )
    assert not pipeline._uses_server_ollama_streaming(keyed_without_ref)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ProviderRequestFailed):
        asyncio.run(run_with_dispatch(d_all, keyed_without_ref))
    assert calls == ["primary.example.test"]


def test_open_voice_rechecks_local_tts_admission_after_policy_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.frames.frames import Frame
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from tests.suites.unit.test_tts_providers import (
        _AnsweringSynthesis,  # pyright: ignore[reportPrivateUsage]
        _audio,  # pyright: ignore[reportPrivateUsage]
        _delegated_voice,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.extensions import SpeechProviderIdentity, WorkerPolicy
    from therapy.integrations.pipecat import pipeline

    allow_local = False

    def admit(_acct: str, identity: SpeechProviderIdentity) -> bool:
        return allow_local and identity.endpoint is None and identity.slot == "tts"

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(admit_speech_provider=admit),))
    synthesis = _AnsweringSynthesis()
    _delegated_voice(monkeypatch, synthesis)
    voice = pipeline._bind_connection_voice(  # pyright: ignore[reportPrivateUsage]
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        account_id="example", route_unavailable=True,
    )
    voice._sample_rate = 16000  # pyright: ignore[reportPrivateUsage]

    async def speak_turns() -> tuple[list[Frame | None], list[Frame | None]]:
        nonlocal allow_local
        first = [frame async for frame in voice.run_tts("Silent while blocked.", "turn-1")]
        allow_local = True
        second = [frame async for frame in voice.run_tts("Spoken guidance on the same connection.", "turn-2")]
        return first, second

    first_frames, second_frames = asyncio.run(speak_turns())
    assert len(_audio(first_frames)) == 0
    assert len(synthesis.requests) > 0
    assert len(_audio(second_frames)) > 0


def test_inflight_batch_and_live_stt_recheck_local_admission_on_strict_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from tests.suites.unit.test_live_speech_is_read_while_it_is_spoken import (
        PAUSED,
        _Decoder,  # pyright: ignore[reportPrivateUsage]
        _pcm,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.unit.test_live_speech_is_read_while_it_is_spoken import (
        _Stream as _StreamingStream,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.extensions import SpeechProviderIdentity, STTRoute, WorkerPolicy
    from therapy.inference import client
    from therapy.integrations.pipecat import pipeline
    from therapy.speech import scribe
    from therapy.voice import streaming_stt
    from therapy.voice.fence import own_session

    # 1. Batch STT: started with allow_local_fallback=True, switched to strict before Scribe 402.
    strict_now = False
    route_permissive = STTRoute(
        "elevenlabs", api_key="synthetic", credential_ref="stt-ref",
        allow_local_fallback=True, route_id="stt-a", route_stamp="stt-a:1:g:1",
    )

    def resolve_batch(_acct: str) -> STTRoute:
        return route_permissive

    def admit_speech(_acct: str, identity: SpeechProviderIdentity) -> bool:
        if identity.endpoint is None:
            return not strict_now
        return True

    def current(_acct: str, _slot: str, _stamp: str) -> bool:
        return True

    async def fail_after_switch(*_args: object, **_kwargs: object) -> scribe.ScribeTranscript:
        nonlocal strict_now
        strict_now = True
        raise scribe.ScribeError("quota_exceeded", status=402)

    def fake_for_route(_route: STTRoute | None, _default: scribe.ScribeSTT | None = None) -> scribe.ScribeSTT:
        return fake_stt

    fake_stt = scribe.ScribeSTT("synthetic", credential_ref="stt-ref")
    monkeypatch.setattr(fake_stt, "transcribe", fail_after_switch)
    monkeypatch.setattr(scribe, "for_route", fake_for_route)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_stt=resolve_batch, admit_speech_provider=admit_speech, is_route_current=current,
    ),))

    async def run_batch() -> None:
        own_session("batch-session", account_id="example")
        with pytest.raises(pipeline._TranscriptionUnavailable):  # pyright: ignore[reportPrivateUsage]
            await pipeline._heard_by_scribe(b"\x01\x10" * 1600, "en", 0.5, turn_id=None)  # pyright: ignore[reportPrivateUsage]

    asyncio.run(run_batch())

    # 2. Live streaming STT: started local, reassigned to strict STT before piece dispatch.
    strict_now = False
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(tmp_path / "infer.sock"))
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_stt=lambda _acct: STTRoute("local", retention_policy="local_only", route_id="local-stt"),
        admit_speech_provider=admit_speech,
    ),))
    decoder = _Decoder()
    forgotten: list[str] = []

    async def transcribe(
        pcm: bytes, *, no_speech: float, language: str | None, **_kwargs: object,
    ) -> object:
        return decoder(pcm, no_speech, language)

    async def forget_turn(turn_id: str) -> None:
        forgotten.append(turn_id)

    monkeypatch.setattr(client, "inference_client", lambda: SimpleNamespace(
        transcribe=transcribe, forget_turn=forget_turn,
    ))
    class _SwitchingStream(_StreamingStream):
        async def events(self):
            nonlocal strict_now
            async for event in super().events():
                strict_now = True
                yield event

    pcm = _pcm(PAUSED)
    live_stream = _SwitchingStream(pcm, (0, len(pcm) // 2))
    live_stream.account_id = "example"  # type: ignore[attr-defined]
    live_stream.session_id = "live-session"  # type: ignore[attr-defined]
    asyncio.run(streaming_stt._watch(live_stream))  # pyright: ignore[reportPrivateUsage]
    assert len(decoder.calls) == 0
    assert forgotten == [live_stream.turn_id]


def test_independent_admission_hook_cannot_override_strict_speech_route(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from pipecat.frames.frames import Frame
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from tests.suites.unit.test_live_speech_is_read_while_it_is_spoken import (
        PAUSED,
        _Decoder,  # pyright: ignore[reportPrivateUsage]
        _pcm,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.unit.test_live_speech_is_read_while_it_is_spoken import (
        _Stream as _StreamingStream,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.unit.test_tts_providers import (
        _AnsweringSynthesis,  # pyright: ignore[reportPrivateUsage]
        _audio,  # pyright: ignore[reportPrivateUsage]
        _delegated_voice,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.extensions import (
        SpeechProviderIdentity,
        STTRoute,
        TTSRoute,
        WorkerPolicy,
    )
    from therapy.inference import client
    from therapy.integrations.pipecat import pipeline
    from therapy.speech import scribe
    from therapy.voice import streaming_stt
    from therapy.voice.fence import own_session

    strict_tts = TTSRoute(
        "elevenlabs", api_key="synthetic", credential_ref="tts-ref",
        allow_local_fallback=False, route_id="tts-strict", route_stamp="tts-strict:1:g:1",
    )
    strict_stt = STTRoute(
        "elevenlabs", api_key="synthetic", credential_ref="stt-ref",
        allow_local_fallback=False, route_id="stt-strict", route_stamp="stt-strict:1:g:1",
    )
    current_stt: STTRoute = strict_stt

    def admit_all(_acct: str, _ident: SpeechProviderIdentity) -> bool:
        return True

    async def fail_402(_transport: httpx.AsyncHTTPTransport, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(402)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", fail_402)
    monkeypatch.setattr(extensions, "_worker_policies", (
        WorkerPolicy(resolve_tts=lambda _acct: strict_tts, resolve_stt=lambda _acct: current_stt),
        WorkerPolicy(admit_speech_provider=admit_all),
    ))

    # 1. TTS: ElevenLabs 402 must NOT fall back to Kokoro despite independent admit_all policy.
    synthesis = _AnsweringSynthesis()
    _delegated_voice(monkeypatch, synthesis)
    voice = pipeline._bind_connection_voice(  # pyright: ignore[reportPrivateUsage]
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        account_id="example", route=strict_tts,
    )
    voice._sample_rate = 16000  # pyright: ignore[reportPrivateUsage]

    async def run_tts() -> list[Frame | None]:
        return [frame async for frame in voice.run_tts("Strict cloud voice.", "ctx-1")]

    frames = asyncio.run(run_tts())
    assert len(synthesis.requests) == 0
    assert len(_audio(frames)) == 0

    # 2. Batch STT: Scribe 402 must raise _TranscriptionUnavailable despite admit_all policy.
    async def scribe_402(*_args: object, **_kwargs: object) -> scribe.ScribeTranscript:
        raise scribe.ScribeError("quota_exceeded", status=402)

    fake_stt = scribe.ScribeSTT("synthetic", credential_ref="stt-ref")
    monkeypatch.setattr(fake_stt, "transcribe", scribe_402)

    def fake_for_route(_route: STTRoute | None, _default: scribe.ScribeSTT | None = None) -> scribe.ScribeSTT:
        return fake_stt

    monkeypatch.setattr(scribe, "for_route", fake_for_route)

    async def run_batch() -> None:
        own_session("batch-strict", account_id="example")
        with pytest.raises(pipeline._TranscriptionUnavailable):  # pyright: ignore[reportPrivateUsage]
            await pipeline._heard_by_scribe(b"\x01\x10" * 1600, "en", 0.5, turn_id=None)  # pyright: ignore[reportPrivateUsage]

    asyncio.run(run_batch())

    # 3. Live STT: switching resolve_stt to strict mid-stream blocks chunks despite admit_all policy.
    current_stt = STTRoute("local", retention_policy="local_only", route_id="local-stt")
    monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(tmp_path / "infer.sock"))
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    decoder = _Decoder()

    async def transcribe(
        pcm: bytes, *, no_speech: float, language: str | None, **_kwargs: object,
    ) -> object:
        return decoder(pcm, no_speech, language)

    async def forget_turn(_turn_id: str) -> None:
        return None

    monkeypatch.setattr(client, "inference_client", lambda: SimpleNamespace(
        transcribe=transcribe, forget_turn=forget_turn,
    ))

    class _SwitchToStrict(_StreamingStream):
        async def events(self):
            nonlocal current_stt
            async for event in super().events():
                current_stt = strict_stt
                yield event

    pcm = _pcm(PAUSED)
    live = _SwitchToStrict(pcm, (0, len(pcm) // 2))
    live.account_id = "example"  # type: ignore[attr-defined]
    live.session_id = "live-strict"  # type: ignore[attr-defined]
    asyncio.run(streaming_stt._watch(live))  # pyright: ignore[reportPrivateUsage]
    assert len(decoder.calls) == 0


def test_queued_local_stt_and_piece_cache_enforce_route_stamp_at_decoder_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile
    import threading
    from pathlib import Path as _Path

    from tests.suites.unit.test_live_speech_is_read_while_it_is_spoken import (
        PAUSED,
        _pcm,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.extensions import SpeechProviderIdentity, STTRoute, WorkerPolicy
    from therapy.inference.client import InferenceClient, InferenceUnavailable
    from therapy.inference.service import InferenceService
    from therapy.inference.streamed_turns import StreamedTurns
    from therapy.inference.types import DecodedUtterance
    from therapy.voice import streaming_stt
    from therapy.voice.fence import own_session

    # 1. Piece cache across local (epoch 8) -> strict (epoch 9) -> local (epoch 10):
    #    use the real plan_pieces() boundary, verify a same-epoch cache hit first,
    #    and verify epoch 10 never combines the stale epoch-8 piece with fresh text.
    pcm = _pcm(PAUSED)
    pieces = streaming_stt.plan_pieces(pcm)
    assert len(pieces) >= 2
    first_start, first_end = pieces[0]
    first_pcm = pcm[first_start * 2 : first_end * 2]
    turns = StreamedTurns()
    active_stamp = "local-stt:1::8"

    def is_stamp_current(candidate: str | None) -> bool:
        return candidate == active_stamp

    epoch_label = "stale-epoch-8"

    def fake_decoder(_payload: bytes, no_speech: float, language: str | None) -> DecodedUtterance:
        return DecodedUtterance(
            text=epoch_label, language=language or "es", language_probability=1.0,
            segments=1, implausible=0, rejected=False, no_speech_threshold=no_speech,
        )

    turns.decode(
        fake_decoder, first_pcm, 0.5, None,
        turn_id=("example", "sess", "turn-1"), turn_piece=(first_start, first_end),
        route_stamp="local-stt:1::8", route_current=is_stamp_current,
    )
    epoch_label = "same-epoch-tail"
    same_epoch = turns.decode(
        fake_decoder, pcm, 0.5, None,
        turn_id=("example", "sess", "turn-1"), turn_piece=None,
        route_stamp="local-stt:1::8", route_current=is_stamp_current,
    )
    assert isinstance(same_epoch, DecodedUtterance)
    assert "stale-epoch-8" in same_epoch.text
    assert "same-epoch-tail" in same_epoch.text

    active_stamp = "local-stt:1::10"
    epoch_label = "fresh-epoch-10"
    combined = turns.decode(
        fake_decoder, pcm, 0.5, None,
        turn_id=("example", "sess", "turn-1"), turn_piece=None,
        route_stamp="local-stt:1::10", route_current=is_stamp_current,
    )
    assert isinstance(combined, DecodedUtterance)
    assert "stale-epoch-8" not in combined.text
    assert "fresh-epoch-10" in combined.text

    # 2. Queued local STT over real Unix socket: switching to strict STT while queued
    #    must abort BEFORE decoder entry and return InferenceUnavailable("not_admitted").
    gate_entered = threading.Event()
    gate_release = threading.Event()
    decoded_count = 0

    def gated_decoder(payload: bytes, no_speech: float, language: str | None) -> DecodedUtterance:
        nonlocal decoded_count
        decoded_count += 1
        if decoded_count == 1:
            gate_entered.set()
            assert gate_release.wait(timeout=5.0)
        return DecodedUtterance(
            text=f"decoded-{len(payload)}", language=language or "en", language_probability=1.0,
            segments=1, implausible=0, rejected=False, no_speech_threshold=no_speech,
        )

    strict_now = False
    local_route = STTRoute("local", retention_policy="local_only", route_id="local-stt", route_stamp="local-stt:1::8")
    strict_route = STTRoute(
        "elevenlabs", api_key="synthetic", allow_local_fallback=False,
        route_id="strict-stt", route_stamp="strict-stt:1:g:9",
    )

    def resolve_stt(acct: str) -> STTRoute:
        if acct == "other":
            return STTRoute("local", retention_policy="local_only", route_id="local-stt", route_stamp="local-stt:1::1")
        return strict_route if strict_now else local_route

    def admit(acct: str, ident: SpeechProviderIdentity) -> bool:
        if acct == "other":
            return True
        return not strict_now if ident.endpoint is None else True

    def current(acct: str, _slot: str, stamp: str) -> bool:
        if acct == "other":
            return stamp == "local-stt:1::1"
        return stamp == (strict_route.route_stamp if strict_now else local_route.route_stamp)

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_stt=resolve_stt, admit_speech_provider=admit, is_route_current=current,
    ),))

    async def run_socket_queue() -> None:
        nonlocal strict_now
        with tempfile.TemporaryDirectory(prefix="inf-r26-", dir="/tmp") as sock_dir:
            sock_path = _Path(sock_dir) / "infer.sock"
            service = InferenceService(sock_path)
            service._decoder = gated_decoder  # pyright: ignore[reportPrivateUsage]
            service._model_states["stt"] = "ready"  # pyright: ignore[reportPrivateUsage]
            server = await asyncio.start_unix_server(
                service._connection, path=str(sock_path),  # pyright: ignore[reportPrivateUsage]
            )
            dispatcher = asyncio.create_task(service._dispatch())  # pyright: ignore[reportPrivateUsage]
            try:
                async with server:
                    c1 = InferenceClient(sock_path, deadline_s=5.0)
                    c2 = InferenceClient(sock_path, deadline_s=5.0)
                    try:
                        async def holder() -> DecodedUtterance:
                            own_session("s-other", account_id="other")
                            return await c1.transcribe(
                                b"\x01\x10" * 800, no_speech=0.5, priority="live_stt", route_stamp="local-stt:1::1",
                            )

                        async def queued_owner() -> DecodedUtterance:
                            own_session("s-owner", account_id="example")
                            return await c2.transcribe(
                                b"\x01\x10" * 1600, no_speech=0.5, priority="live_stt", route_stamp="local-stt:1::8",
                            )

                        t1 = asyncio.create_task(holder())
                        assert await asyncio.to_thread(gate_entered.wait, 5.0)
                        t2 = asyncio.create_task(queued_owner())
                        await asyncio.sleep(0.1)
                        strict_now = True
                        gate_release.set()
                        await t1
                        with pytest.raises(InferenceUnavailable) as exc:
                            await t2
                        assert exc.value.kind == "not_admitted"
                    finally:
                        gate_release.set()
                        await c1.close()
                        await c2.close()
            finally:
                gate_release.set()
                dispatcher.cancel()
                await asyncio.gather(dispatcher, return_exceptions=True)

    asyncio.run(run_socket_queue())
    assert decoded_count == 1


def test_conflicting_strict_speech_resolvers_preserve_local_fallback_denial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.frames.frames import Frame
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from tests.suites.unit.test_tts_providers import (
        _AnsweringSynthesis,  # pyright: ignore[reportPrivateUsage]
        _audio,  # pyright: ignore[reportPrivateUsage]
        _delegated_voice,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.extensions import (
        InferenceRouteUnavailable,
        STTRoute,
        TTSRoute,
        WorkerPolicy,
    )
    from therapy.inference_routing import resolve_stt, resolve_tts
    from therapy.integrations.pipecat import pipeline
    from therapy.voice.fence import own_session

    strict_tts_a = TTSRoute("elevenlabs", api_key="k-a", allow_local_fallback=False, route_id="tts-a")
    strict_tts_b = TTSRoute("elevenlabs", api_key="k-b", allow_local_fallback=False, route_id="tts-b")
    strict_stt_a = STTRoute("elevenlabs", api_key="k-a", allow_local_fallback=False, route_id="stt-a")
    strict_stt_b = STTRoute("elevenlabs", api_key="k-b", allow_local_fallback=False, route_id="stt-b")
    monkeypatch.setattr(extensions, "_worker_policies", (
        WorkerPolicy(resolve_tts=lambda _acct: strict_tts_a, resolve_stt=lambda _acct: strict_stt_a),
        WorkerPolicy(resolve_tts=lambda _acct: strict_tts_b, resolve_stt=lambda _acct: strict_stt_b),
    ))

    with pytest.raises(InferenceRouteUnavailable, match="multiple_routes") as tts_err:
        resolve_tts("example")
    assert not tts_err.value.allow_local_fallback
    with pytest.raises(InferenceRouteUnavailable, match="multiple_routes") as stt_err:
        resolve_stt("example")
    assert not stt_err.value.allow_local_fallback

    synthesis = _AnsweringSynthesis()
    _delegated_voice(monkeypatch, synthesis)
    voice = pipeline._bind_connection_voice(  # pyright: ignore[reportPrivateUsage]
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        account_id="example", route_unavailable=True,
    )
    voice._sample_rate = 16000  # pyright: ignore[reportPrivateUsage]

    async def speak() -> list[Frame | None]:
        return [frame async for frame in voice.run_tts("Conflicting strict resolvers.", "ctx-conflict")]

    frames = asyncio.run(speak())
    assert len(synthesis.requests) == 0
    assert len(_audio(frames)) == 0

    async def run_batch() -> None:
        own_session("conflict-session", account_id="example")
        with pytest.raises(pipeline._TranscriptionUnavailable):  # pyright: ignore[reportPrivateUsage]
            await pipeline._heard_by_scribe(b"\x01\x10" * 1600, "en", 0.5, turn_id=None)  # pyright: ignore[reportPrivateUsage]

    asyncio.run(run_batch())


@pytest.mark.parametrize("strict_first", [True, False])
def test_permissive_resolver_error_cannot_override_strict_speech_route_in_either_order(
    monkeypatch: pytest.MonkeyPatch, strict_first: bool,
) -> None:
    from pipecat.frames.frames import Frame
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from tests.suites.unit.test_tts_providers import (
        _AnsweringSynthesis,  # pyright: ignore[reportPrivateUsage]
        _audio,  # pyright: ignore[reportPrivateUsage]
        _delegated_voice,  # pyright: ignore[reportPrivateUsage]
    )
    from therapy.extensions import (
        InferenceRouteUnavailable,
        STTRoute,
        TTSRoute,
        WorkerPolicy,
    )
    from therapy.inference_routing import resolve_stt, resolve_tts
    from therapy.integrations.pipecat import pipeline
    from therapy.voice.fence import own_session

    strict_tts = TTSRoute("elevenlabs", api_key="k-strict", allow_local_fallback=False, route_id="tts-strict")
    strict_stt = STTRoute("elevenlabs", api_key="k-strict", allow_local_fallback=False, route_id="stt-strict")

    def permissive_tts_err(_acct: str) -> TTSRoute | None:
        raise InferenceRouteUnavailable(
            "credential_unavailable", allow_local_fallback=True, route_stamp="local-tts:1::3",
        )

    def permissive_stt_err(_acct: str) -> STTRoute | None:
        raise InferenceRouteUnavailable(
            "credential_unavailable", allow_local_fallback=True, route_stamp="local-stt:1::3",
        )

    strict_policy = WorkerPolicy(resolve_tts=lambda _acct: strict_tts, resolve_stt=lambda _acct: strict_stt)
    permissive_policy = WorkerPolicy(resolve_tts=permissive_tts_err, resolve_stt=permissive_stt_err)
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (strict_policy, permissive_policy) if strict_first else (permissive_policy, strict_policy),
    )

    with pytest.raises(InferenceRouteUnavailable, match="credential_unavailable") as tts_err:
        resolve_tts("example")
    assert not tts_err.value.allow_local_fallback
    assert tts_err.value.route_stamp is None
    with pytest.raises(InferenceRouteUnavailable, match="credential_unavailable") as stt_err:
        resolve_stt("example")
    assert not stt_err.value.allow_local_fallback
    assert stt_err.value.route_stamp is None

    synthesis = _AnsweringSynthesis()
    _delegated_voice(monkeypatch, synthesis)
    voice = pipeline._bind_connection_voice(  # pyright: ignore[reportPrivateUsage]
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        account_id="example", route_unavailable=True,
    )
    voice._sample_rate = 16000  # pyright: ignore[reportPrivateUsage]

    async def speak() -> list[Frame | None]:
        return [frame async for frame in voice.run_tts("Strict beats permissive error.", "ctx-order")]

    frames = asyncio.run(speak())
    assert len(synthesis.requests) == 0
    assert len(_audio(frames)) == 0

    async def run_batch() -> None:
        own_session("order-session", account_id="example")
        with pytest.raises(pipeline._TranscriptionUnavailable):  # pyright: ignore[reportPrivateUsage]
            await pipeline._heard_by_scribe(b"\x01\x10" * 1600, "en", 0.5, turn_id=None)  # pyright: ignore[reportPrivateUsage]

    asyncio.run(run_batch())

    # Control: lone permissive resolver still preserves its authorized fallback and epoch stamp.
    monkeypatch.setattr(extensions, "_worker_policies", (permissive_policy,))
    with pytest.raises(InferenceRouteUnavailable, match="credential_unavailable") as lone_stt:
        resolve_stt("example")
    assert lone_stt.value.allow_local_fallback is True
    assert lone_stt.value.route_stamp == "local-stt:1::3"


def test_queued_in_process_stt_rechecks_route_stamp_before_decoder_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from collections.abc import Callable
    from concurrent.futures import Future, ThreadPoolExecutor

    from therapy.extensions import SpeechProviderIdentity, STTRoute, WorkerPolicy
    from therapy.inference.types import DecodedUtterance
    from therapy.integrations.pipecat import pipeline
    from therapy.observability import telemetry
    from therapy.voice.fence import own_session

    monkeypatch.delenv("THERAPY_INFERENCE_SOCKET", raising=False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    strict_route = STTRoute(
        "elevenlabs", api_key="synthetic", allow_local_fallback=False,
        route_id="strict-stt", route_stamp="strict-stt:1:g:9",
    )
    active_route = STTRoute("local", retention_policy="local_only", route_id="local-stt", route_stamp="local-stt:1::8")
    allow_local_admit = True

    def resolve_stt(_acct: str) -> STTRoute:
        return active_route

    def admit(_acct: str, ident: SpeechProviderIdentity) -> bool:
        return allow_local_admit if ident.endpoint is None else True

    def current(_acct: str, _slot: str, stamp: str) -> bool:
        return stamp == active_route.route_stamp

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_stt=resolve_stt, admit_speech_provider=admit, is_route_current=current,
    ),))

    decoder_calls = 0

    def spy_transcribe(
        _model: object, _samples: object, _language: str | None, no_speech: float,
    ) -> DecodedUtterance:
        nonlocal decoder_calls
        decoder_calls += 1
        return DecodedUtterance(
            text="decoded text", language="en", language_probability=1.0,
            segments=1, implausible=0, rejected=False, no_speech_threshold=no_speech,
        )

    monkeypatch.setattr(pipeline, "_transcribe_utterance", spy_transcribe)

    class _SignalingPool(ThreadPoolExecutor):
        def __init__(self) -> None:
            super().__init__(max_workers=1)
            self.submitted: threading.Event | None = None

        def submit[R, **P](self, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> Future[R]:
            future = super().submit(fn, *args, **kwargs)
            if self.submitted is not None:
                self.submitted.set()
            return future

    pool = _SignalingPool()

    def one_worker_pool(_wc: object) -> ThreadPoolExecutor:
        return pool

    monkeypatch.setattr(telemetry, "executor_for", one_worker_pool)

    stt_service = object.__new__(pipeline.MultilingualWhisperSTTService)
    stt_service._model = object()  # type: ignore[assignment]

    async def exercise_queued(after_submit: Callable[[], None], *, expect_unavailable: bool) -> None:
        gate_entered = threading.Event()
        gate_release = threading.Event()

        def hold_executor() -> None:
            gate_entered.set()
            assert gate_release.wait(timeout=5.0)

        own_session("inproc-session", account_id="example")
        pool.submitted = None
        blocker = pool.submit(hold_executor)
        try:
            assert await asyncio.to_thread(gate_entered.wait, 5.0)
            submitted = threading.Event()
            pool.submitted = submitted
            decode_task = asyncio.create_task(
                stt_service._decode_audio(  # pyright: ignore[reportPrivateUsage]
                    b"\x01\x10" * 1600, None, 0.5, remote=False, claim=None, language="en",
                )
            )
            assert await asyncio.to_thread(submitted.wait, 5.0)
            after_submit()
            gate_release.set()
            blocker.result(timeout=5.0)
            if expect_unavailable:
                with pytest.raises(pipeline._TranscriptionUnavailable):  # pyright: ignore[reportPrivateUsage]
                    await decode_task
            else:
                decoded = await decode_task
                assert decoded.text == "decoded text"
        finally:
            pool.submitted = None
            gate_release.set()

    def switch_to_strict() -> None:
        nonlocal active_route, allow_local_admit
        active_route = strict_route
        allow_local_admit = False

    def bump_local_epoch_only() -> None:
        nonlocal active_route
        active_route = STTRoute(
            "local", retention_policy="local_only", route_id="local-stt", route_stamp="local-stt:1::10",
        )

    def keep_unchanged() -> None:
        return None

    try:
        # 1. Queued local decode switched to strict STT after executor submission -> 0 decoder calls.
        asyncio.run(exercise_queued(switch_to_strict, expect_unavailable=True))
        assert decoder_calls == 0

        # 2. Queued local decode with stamp-only epoch bump (admission still True) -> 0 decoder calls.
        active_route = STTRoute(
            "local", retention_policy="local_only", route_id="local-stt", route_stamp="local-stt:1::8",
        )
        allow_local_admit = True
        asyncio.run(exercise_queued(bump_local_epoch_only, expect_unavailable=True))
        assert decoder_calls == 0

        # 3. Control: unchanged epoch after executor submission -> decodes once.
        asyncio.run(exercise_queued(keep_unchanged, expect_unavailable=False))
        assert decoder_calls == 1
    finally:
        pool.shutdown(wait=True)
