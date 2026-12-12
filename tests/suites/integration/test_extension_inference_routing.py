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

    async def run() -> tuple[str, str]:
        first = await service.turn("First question", "en")
        second = await service.turn("Second question", "en", session_id=first.session_id)
        return first.reply, second.reply

    assert asyncio.run(run()) == ("Routed.", "Routed.")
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
        reply_policy=(lambda _context: ReplyPolicyOverride(fallback_reply=fallback, safety_action=True))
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

    actual_fstat = os.fstat

    def trusted_fixture_ancestors(fd: int) -> os.stat_result:
        info = actual_fstat(fd)
        if stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid():
            return os.stat_result((info.st_mode & ~0o020, *info[1:]))
        return info

    monkeypatch.setattr(os, "fstat", trusted_fixture_ancestors)
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "environment-key")
    key = tmp_path / "key"
    key.write_text("file-key\n")
    key.chmod(0o600)
    monkeypatch.setenv("THERAPY_LLM_API_KEY_FILE", str(key))
    assert llm_key("anthropic") == "file-key"

    replacement = tmp_path / "replacement-key"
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
                    "Words heard.", "en", "unknown",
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
