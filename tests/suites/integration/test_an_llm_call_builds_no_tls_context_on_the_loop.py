"""Every LLM call shares its process's TLS context, built at startup (C2 R27a).

The summarizer builds an instrumented httpx client for every LLM call
(`therapy.memory.summarizer`), on its caller's event loop. A client built without
a TLS context parses the whole CA bundle into a fresh one: main stalled 105 and
114 ms inside a T14 fallback, on-CPU 54 of 57 ms in
`instrumented_async_client` (VERIFICATION "C2 S7i round 2"). One context per
process, httpx's own default trust, built by each process's startup beside its
loop (main's lifespan, a worker's warm-up), is what every client reads instead.
"""

from __future__ import annotations

import asyncio
import ssl
import threading
from collections.abc import Callable
from typing import Any, cast

import anthropic
import httpx
import pytest

from therapy.dialogue.responder import make_text_responder
from therapy.knowledge.context import TurnContext
from therapy.observability import telemetry
from therapy.observability.telemetry import instrumented_async_client
from therapy.server import app
from therapy.voice.workers import service

pytestmark = [pytest.mark.integration]

#: Clients built in each observation window.
_CLIENTS = 3
#: A local port nothing listens on: a call fails at its connect, after its client
#: is built, so no stand-in server is needed and nothing of the SUT is replaced.
_REFUSED = "http://127.0.0.1:9"


def _count_tls_builds(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The thread of every TLS context built from here on: a call-through spy on
    the constructor httpx's default trust builds its context with."""
    built: list[int] = []
    real: Callable[..., ssl.SSLContext] = ssl.create_default_context

    def counting(*args: Any, **kwargs: Any) -> ssl.SSLContext:
        built.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(ssl, "create_default_context", counting)
    return built


async def _build_clients(count: int) -> None:
    """Build and close `count` clients as an LLM call builds each (summarizer)."""
    for _ in range(count):
        async with instrumented_async_client("anthropic"):
            pass


def test_llm_calls_after_the_first_build_no_tls_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observation window: `_CLIENTS` instrumented clients after one was built.

    Reddening value (HEAD): one TLS context per client, `_CLIENTS` in all.
    """
    asyncio.run(_build_clients(1))
    built = _count_tls_builds(monkeypatch)

    asyncio.run(_build_clients(_CLIENTS))
    after_the_first = len(built)
    # Positive witness: the spy sees a client that brings no context of its own.
    asyncio.run(httpx.AsyncClient().aclose())

    print(f"[c2-tls clients] builds_after_the_first={after_the_first}")
    assert after_the_first == 0, (
        f"{after_the_first} TLS contexts built for {_CLIENTS} LLM clients"
    )
    assert len(built) == 1, f"the spy did not see a client's own context: {built}"


@pytest.mark.parametrize("process", ["main", "worker"])
def test_each_process_builds_the_tls_context_at_startup_beside_its_loop(
    process: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observation window: the process's startup step, run as its startup runs
    it (in a thread beside the loop), then `_CLIENTS` instrumented clients.

    Reddening values: no TLS context built by the step, one built on the loop's
    thread, or any built by a client.
    """
    # A process that has built nothing yet.
    monkeypatch.setattr(telemetry, "_outbound_tls", None)
    step: Callable[[], None] = {
        "main": app._build_the_outbound_tls_context,  # pyright: ignore[reportPrivateUsage]
        "worker": service._warm_outbound_tls,  # pyright: ignore[reportPrivateUsage]
    }[process]
    built = _count_tls_builds(monkeypatch)

    async def start_then_call() -> tuple[int, list[int]]:
        await asyncio.to_thread(step)
        at_startup = list(built)
        await _build_clients(_CLIENTS)
        return threading.get_ident(), at_startup

    loop_thread, at_startup = asyncio.run(start_then_call())

    print(f"[c2-tls startup] {process} at_startup={len(at_startup)} all={len(built)}")
    assert len(at_startup) == 1, f"{process}'s startup built {len(at_startup)}"
    assert loop_thread not in at_startup, f"{process} built it on its loop"
    assert built == at_startup, (
        f"LLM clients built {len(built) - len(at_startup)} TLS contexts after "
        f"{process}'s startup"
    )


@pytest.mark.parametrize(
    ("provider", "refused"),
    [("anthropic", "APIConnectionError"), ("ollama", "ConnectError")],
)
def test_text_turns_after_main_starts_build_no_tls_context(
    provider: str, refused: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observation window: main's startup step, then `_CLIENTS` text-responder
    calls, as main's loop answers typed turns (R27b).

    Reddening value: one TLS context per call (the responder's own client).
    """
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", _REFUSED)
    monkeypatch.setenv("OLLAMA_BASE_URL", f"{_REFUSED}/v1")
    responder = make_text_responder()
    app._build_the_outbound_tls_context()  # pyright: ignore[reportPrivateUsage]
    built = _count_tls_builds(monkeypatch)

    async def answer() -> list[str]:
        failures: list[str] = []
        for _ in range(_CLIENTS):
            try:
                await responder.respond(
                    "Hello.", cast("TurnContext", {}), history=[], language="en"
                )
            except (anthropic.APIConnectionError, httpx.ConnectError) as failure:
                failures.append(type(failure).__name__)
        return failures

    failures = asyncio.run(answer())

    print(f"[c2-tls text turns] {provider} builds={len(built)} failures={failures}")
    # Positive witness: every call built its client and reached its connect.
    assert failures == [refused] * _CLIENTS, failures
    assert built == [], f"{len(built)} TLS contexts built for {_CLIENTS} text turns"
