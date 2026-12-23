"""Coming back to a conversation the person did not end shows it and continues it.

The real store and routes answer the page after the server's own finalizer closed it.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import BrowserContext, expect

from tests.suites.dom import test_one_unlock_per_launch as launch
from tests.suites.dom.harness import DEFAULT_API, AppHarness, wait_for_client
from tests.suites.dom.test_a_turn_costs_the_page_only_what_changed import (
    SESSION,
    Backend,
    new_backend,
)
from tests.suites.integration.test_offer_api import FakeVoiceGateway
from tests.utils.hosted_workers import hosted_workers, until
from therapy.knowledge.user_model import UserModel
from therapy.memory.finalizer import finalize_owned_session, reconnect_grace_secs
from therapy.server import app as app_module
from therapy.voice import live

pytestmark = pytest.mark.dom

WORDS = "Yesterday I walked along the sea"

origin = launch.origin
phone = launch.phone


@pytest.fixture
def backend(
    data_dir: Path, clean_app_singletons: None, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Backend]:
    del clean_app_singletons
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    with new_backend(data_dir) as served:
        served.store.add_turn(SESSION, "user", "text", "en", WORDS)
        served.store.add_turn(SESSION, "assistant", "text", "en", "How was it?")
        yield served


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


def test_after_the_real_wait_the_server_closes_it_and_coming_back_continues_it(
    app: AppHarness, backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_RECONNECT_GRACE_SECS", raising=False)
    _serve(app, backend)
    _reload(app)
    app.page.wait_for_function("words => chat.textContent.includes(words)", arg=WORDS, timeout=8_000)

    def closed() -> bool:
        session = backend.store.session(SESSION)
        return session is not None and session["ended_at"] is not None

    async def the_page_leaves() -> float:
        async with hosted_workers(backend.store.data_dir, grace_s=reconnect_grace_secs()) as rig:
            await rig.live("page", session=SESSION)
            await rig.dispatcher.disconnect(None, owner_left=True)
            left = time.monotonic()
            await asyncio.sleep(4)
            assert not closed(), "a reload within the grace would have found it closed"
            await until(closed, "the server closed it")
            return time.monotonic() - left

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(lambda: asyncio.run(the_page_leaves())).result() >= 5
    _serve(app, backend)
    _close_and_return(app)

    app.page.wait_for_function("words => chat.textContent.includes(words)", arg=WORDS, timeout=8_000)
    app.start_conversation()
    app.await_connection_attempt()
    assert f"session={SESSION}" in app.offers[-1], app.offers


def _live(app: AppHarness, backend: Backend) -> None:
    _serve(app, backend)
    app.api["/api/voice/disconnect"] = {"disconnected": True}
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": SESSION, "resumed": True}
    _reload(app)
    app.page.wait_for_function("words => chat.textContent.includes(words)", arg=WORDS, timeout=8_000)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query)


def test_ending_a_live_conversation_tells_the_server_the_person_ended_it(
    shell: str, app: AppHarness, backend: Backend
) -> None:
    del shell
    _live(app, backend)

    with app.page.expect_request("**/api/voice/disconnect?*") as hang_up:
        app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:session-end-live'))")

    query = _query(hang_up.value.url)
    assert query["ended"] == ["true"]
    assert query["session"] == [SESSION]


@pytest.mark.parametrize("width", [390, 1280])
def test_new_conversation_then_leaving_shows_the_start_screen_on_return(
    shell: str, app: AppHarness, backend: Backend, width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module, "_prewarm_done", True)
    app.page.set_viewport_size({"width": width, "height": 844})
    earlier = backend.store.create_session()
    backend.store.add_turn(earlier, "user", "text", "en", "An earlier conversation")
    assert backend.store.end_session(earlier, lease_g=backend.store.session_lease(earlier))
    backend.store.add_turn(SESSION, "user", "text", "en", "And today again")
    _live(app, backend)
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": "new", "resumed": False}
    with app.page.expect_request(re.compile(r"/api/offer\?.*new_session=1")) as offer:
        app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:session-new'))")
    gateway = FakeVoiceGateway()
    app_module.app.dependency_overrides[app_module.get_voice_gateway] = lambda: gateway
    try:
        answer = backend.client.post(
            f"/api/offer?{urlsplit(offer.value.url).query}", json={"sdp": "v=0", "type": "offer"}
        )
    finally:
        app_module.app.dependency_overrides.clear()
    assert answer.status_code == 200
    _the_server_closes_it(backend)

    _serve(app, backend)
    _close_and_return(app)
    app.page.wait_for_timeout(1_500)
    app.screenshot(f"new-then-back-{shell}-{width}")

    assert app.page.evaluate("() => openSessionId") is None
    assert app.page.evaluate("() => resumableSessionId") is None
    assert app.page.locator("#chat").inner_text() == ""


def test_ending_that_could_not_be_stored_says_so(
    shell: str, app: AppHarness, backend: Backend
) -> None:
    del shell
    _live(app, backend)
    app.break_endpoint("/api/voice/disconnect", 500)

    app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:session-end-live'))")

    app.page.wait_for_function(
        "() => document.querySelector('.toast.show')?.textContent.includes(I18n.t('requestFailed'))",
        timeout=8_000,
    )
    assert WORDS in app.page.locator("#chat").inner_text()


def test_a_new_conversation_names_the_one_it_was_asked_for_from(
    shell: str, app: AppHarness, backend: Backend
) -> None:
    del shell
    _live(app, backend)

    with (
        app.page.expect_request(re.compile(r"/api/offer\?.*new_session=1")) as offer,
        app.page.expect_request("**/api/voice/disconnect?*") as hang_up,
    ):
        app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:session-new'))")

    assert _query(hang_up.value.url)["ended"] == ["false"]
    assert _query(offer.value.url)["left"] == [SESSION]


def test_a_locked_app_shows_nothing_of_the_conversation_before_the_pin(
    phone: BrowserContext,
    origin: launch.Origin,
    backend: Backend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _the_server_closes_it(backend)
    monkeypatch.setitem(
        DEFAULT_API,
        "/api/resumable",
        backend.client.get("/api/resumable", headers={"x-therapy-tail": "1"}).json(),
    )
    page = launch._open(phone, origin)  # pyright: ignore[reportPrivateUsage]
    wait_for_client(page)
    page.wait_for_timeout(1_500)
    expect(page.locator("#therapy-lock")).to_be_visible()
    expect(page.locator("#chat")).to_be_hidden()

    launch._unlock(page)  # pyright: ignore[reportPrivateUsage]

    expect(page.locator("#chat").get_by_text(WORDS)).to_be_visible()
