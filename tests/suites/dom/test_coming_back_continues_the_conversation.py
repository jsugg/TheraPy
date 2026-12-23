"""Coming back to a conversation the person did not end shows it and continues it.

The real store and routes answer the page after the server's own finalizer closed it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_a_turn_costs_the_page_only_what_changed import (
    SESSION,
    Backend,
    new_backend,
)
from tests.utils.type_contracts import HttpTestClient
from therapy.knowledge.user_model import UserModel
from therapy.memory.finalizer import finalize_owned_session
from therapy.voice import live

pytestmark = pytest.mark.dom

WORDS = "Yesterday I walked along the sea"


@pytest.fixture
def backend(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Backend:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    backend = new_backend(client, data_dir)
    backend.store.add_turn(SESSION, "user", "text", "en", WORDS)
    backend.store.add_turn(SESSION, "assistant", "text", "en", "How was it?")
    return backend


@pytest.fixture(params=["v62", "v61"])
def shell(request: pytest.FixtureRequest) -> str:
    if request.param == "v61":
        request.getfixturevalue("v61_shell")
    return str(request.param)


def _the_server_closes_it(backend: Backend) -> None:
    owner = live.claim(SESSION)

    def close() -> None:
        asyncio.run(
            finalize_owned_session(
                SESSION,
                store=backend.store,
                user_model=UserModel(backend.store.data_dir),
                owner=owner,
                test_mode=True,
                parent_trace_id="0" * 32,
                parent_span_id="0" * 16,
            )
        )

    try:
        # Playwright's own loop runs in this thread.
        with ThreadPoolExecutor(1) as pool:
            pool.submit(close).result()
    finally:
        live.release(SESSION, owner)
    session = backend.store.session(SESSION)
    assert session is not None
    assert session["ended_at"] is not None


def _serve(app: AppHarness, backend: Backend) -> None:
    backend.serve(app.page)
    app.api["/api/resumable"] = backend.client.get(
        "/api/resumable", headers={"x-therapy-tail": "1"}
    ).json()
    app.api["/api/sessions"] = backend.client.get("/api/sessions").json()


def _reload(app: AppHarness) -> None:
    app.page.reload()
    wait_for_client(app.page)


def _close_and_return(app: AppHarness) -> None:
    app.reopen()


@pytest.mark.parametrize("width", [390, 1280])
@pytest.mark.parametrize(
    "come_back", [_reload, _close_and_return], ids=["second-reload", "closed-and-returned"]
)
def test_coming_back_shows_the_conversation_and_what_is_said_joins_it(
    shell: str,
    app: AppHarness,
    backend: Backend,
    come_back: Callable[[AppHarness], None],
    width: int,
) -> None:
    app.page.set_viewport_size({"width": width, "height": 844})
    _serve(app, backend)
    _reload(app)
    app.page.wait_for_function("words => chat.textContent.includes(words)", arg=WORDS, timeout=8_000)

    _the_server_closes_it(backend)
    _serve(app, backend)
    come_back(app)
    app.page.wait_for_timeout(1_500)
    app.screenshot(f"coming-back-{come_back.__name__.strip('_')}-{shell}-{width}")

    assert WORDS in app.page.locator("#chat").inner_text(), "coming back shows an empty start screen"
    app.start_conversation()
    app.await_connection_attempt()
    assert f"session={SESSION}" in app.offers[-1], f"what is said starts another conversation: {app.offers}"


def test_coming_back_never_reopens_a_conversation_the_person_ended(
    shell: str, app: AppHarness, backend: Backend
) -> None:
    _the_server_closes_it(backend)
    assert backend.client.post(f"/api/sessions/{SESSION}/finalize").status_code == 200
    _serve(app, backend)
    _close_and_return(app)
    app.page.wait_for_timeout(1_500)

    assert app.page.evaluate("() => openSessionId") is None
    assert WORDS not in app.page.locator("#chat").inner_text()
