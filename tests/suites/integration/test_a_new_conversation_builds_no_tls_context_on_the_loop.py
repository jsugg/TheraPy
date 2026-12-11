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
"""

from __future__ import annotations

import asyncio
import builtins
import ssl
import threading
from collections.abc import Callable
from typing import Any

import pytest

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
