"""The reply client's one-time costs are paid at startup, beside the loop.

Every conversation builds its own reply service, on the event loop, while the
connection that asked for it is still finishing its handshake. Two costs rode
along that have nothing to do with the conversation:

- the OpenAI-compatible client built a fresh TLS context each time — the whole
  CA bundle parsed again, 31–209 ms of loop CPU measured inside the reconnect
  window of the network-flap carrier (AC-12 hold census, 17 of 90 runs);
- the first reply of the process pulled in the SDK's resource packages on the
  loop, ~350 ms, because the client resolves ``chat`` lazily.

Both are per-process work, so both belong to the startup reply warm, which runs
in a worker thread before anyone is waiting.

Field 2026-12-22: the warm-up loaded the OpenAI SDK alone, and the account's route
named Anthropic. The first conversation imported that SDK on the loop, for 15 s on an
overloaded machine, and the frozen worker was killed with the message inside it.
"""

from __future__ import annotations

import asyncio
import builtins
import os
import ssl
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.suites.integration.test_a_failed_second_start_leaves_the_first_pipeline_its_session import (
    _Connection,  # pyright: ignore[reportPrivateUsage]
    _Runners,  # pyright: ignore[reportPrivateUsage]
    _Transport,  # pyright: ignore[reportPrivateUsage]
)
from therapy import extensions
from therapy.extensions import LLMRoute, WorkerPolicy
from therapy.integrations.pipecat import pipeline
from therapy.voice.workers import service

pytestmark = [pytest.mark.integration]

#: The package the client resolves lazily on its first request.
THE_REPLY_SDK_RESOURCES = "openai.resources"


@pytest.fixture
def local_reply_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shipped local provider, with the model call itself stood down."""
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "ollama")


@pytest.mark.usefixtures("local_reply_model")
def test_a_new_conversation_builds_no_tls_context_on_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observation window: two reply-service builds after the startup warm.

    Reddening value: any TLS context built during either build.
    """
    # Reached for by its private name: it is a step of a worker's own warm-up.
    service._warm_reply_client()  # pyright: ignore[reportPrivateUsage]

    built: list[int] = []
    real: Callable[..., ssl.SSLContext] = ssl.create_default_context

    def counting(*args: Any, **kwargs: Any) -> ssl.SSLContext:
        built.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(ssl, "create_default_context", counting)
    pipeline.make_llm_service()
    pipeline.make_llm_service()

    assert built == [], (
        f"each new conversation built its own TLS context on the loop: {len(built)}"
    )


@pytest.mark.usefixtures("local_reply_model")
def test_the_startup_reply_warm_imports_the_reply_sdk_off_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observation window: the startup reply warm.

    Reddening value: no import of the SDK's resources, or one on the loop thread.
    Watching the import statement rather than ``sys.modules`` keeps this true
    in a warm interpreter, where the package is already loaded.
    """
    seen: list[int] = []
    real_import: Callable[..., Any] = builtins.__import__

    def note(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith(THE_REPLY_SDK_RESOURCES):
            seen.append(threading.get_ident())
        return real_import(name, *args, **kwargs)

    async def warm_from_the_loop() -> int:
        monkeypatch.setattr(builtins, "__import__", note)
        await asyncio.to_thread(service._warm_reply_client)  # pyright: ignore[reportPrivateUsage]
        return threading.get_ident()

    loop_thread = asyncio.run(warm_from_the_loop())

    assert seen, "the startup reply warm never imported the reply SDK's resources"
    assert loop_thread not in seen, (
        "the reply SDK's resources were imported on the event loop"
    )


#: A fresh interpreter, as a worker is: warm it, then build the reply service and reach
#: for what its first request reaches for, naming every module that loads there.
_WARM_THEN_BUILD = """
import sys
from therapy import extensions
from therapy.extensions import LLMRoute, WorkerPolicy
from therapy.integrations.pipecat import pipeline
from therapy.voice.workers import service

warmed, answering = sys.argv[1:]
route = LLMRoute(answering, "a-model", api_key="a-key") if warmed != answering else None
if route is not None:
    extensions._worker_policies = (WorkerPolicy(resolve_llm=lambda account_id, purpose: route),)
service._warm_reply_client()
loaded = set(sys.modules)
client = pipeline.make_llm_service(route)._client
client.beta.messages.create if answering == "anthropic" else client.chat.completions.create
print(",".join(sorted(name for name in set(sys.modules) - loaded if name.split(".")[0] in
    ("anthropic", "openai", "pipecat", "httpcore", "h11"))))
"""


@pytest.mark.parametrize(
    ("configured", "answering"),
    [
        ("anthropic", "anthropic"),
        ("openai_compatible", "openai_compatible"),
        ("openrouter", "openrouter"),
        ("ollama", "ollama"),
        # The account's own route names another provider than the server's default.
        ("ollama", "anthropic"),
        ("anthropic", "openrouter"),
    ],
)
def test_the_first_conversation_imports_nothing_of_the_provider_that_answers_it(
    tmp_path: Path, configured: str, answering: str
) -> None:
    """Reddening value: any module of the provider's service loaded after the warm-up."""
    environment = {
        **{key: value for key, value in os.environ.items() if key != "THERAPY_TEST_MODE"},
        "THERAPY_LLM": configured, "THERAPY_DATA_DIR": str(tmp_path),
        "ANTHROPIC_API_KEY": "a-key", "OPENROUTER_API_KEY": "a-key", "OPENAI_API_KEY": "a-key",
    }
    built = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _WARM_THEN_BUILD, configured, answering],
        env=environment, capture_output=True, text=True, check=False, timeout=120,
    )
    assert built.returncode == 0, built.stderr[-3000:]
    assert built.stdout.strip().splitlines()[-1:] in ([], [""]), (
        f"the first conversation imported on the loop: {built.stdout.strip()[-1500:]}"
    )


def test_a_conversation_whose_account_names_another_provider_loads_it_beside_the_loop(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """The warm-up knows this server's own account; any other may be routed elsewhere.

    Reddening value: the service built before its provider was loaded, or loaded on the loop.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    monkeypatch.setattr(pipeline, "WorkerRunner", _Runners())
    route = LLMRoute("openai_compatible", "a-model", api_key="a-key")
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(resolve_llm=lambda _owner, _purpose: route),))
    steps: list[tuple[str, int]] = []

    def load(provider: str) -> None:
        steps.append((provider, threading.get_ident()))

    monkeypatch.setattr(pipeline, "load_reply_service", load)

    def build(*_args: object, **_kwargs: object) -> object:
        steps.append(("built", threading.get_ident()))
        raise RuntimeError("far enough")

    monkeypatch.setattr(pipeline, "make_llm_service", build)

    async def start() -> int:
        with pytest.raises(RuntimeError, match="far enough"):
            await asyncio.wait_for(
                pipeline.run_bot(cast(SmallWebRTCConnection, _Connection("routed")), new_session=True), 30
            )
        await pipeline.drain_session_finalizers(30)
        return threading.get_ident()

    loop_thread = asyncio.run(start())

    assert [name for name, _ in steps] == ["openai_compatible", "built"], steps
    assert steps[0][1] != loop_thread, "the provider was imported on the event loop"
