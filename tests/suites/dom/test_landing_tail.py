"""Launch, page backwards, and move on while a private read is still pending."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Request, Route, expect

from tests.suites.dom.harness import ORIGIN, AppHarness
from tests.utils.page_waits import wait_for_async_predicate

pytestmark = pytest.mark.dom

SID = "arrival"
PATH = f"/api/sessions/{SID}"


def _page(first: int, *, session: str = SID, count: int = 40) -> dict[str, object]:
    return {
        "session": {"id": session, "ended_at": None, "title": session},
        "owner_generation": "owner-v1",
        "publication_watermark": 80,
        "cursor": "owner-v1.80.0",
        "turns": [
            {"role": "user", "text": f"{session} line {index}", "language": "en", "modality": "text",
             "id": index, "session_id": session, "presentation_seq": index, "has_audio": False}
            for index in range(first, first + count)
        ],
        "older_before": first if first > 1 else None,
        "tail_digest": "a" * 64,
    }


def _landing() -> dict[str, object]:
    return {"session_id": SID, "landing": _page(41), "previous": []}


def _wait_for_tail(app: AppHarness) -> None:
    expect(app.page.locator("#chat .msg")).to_have_count(40)
    app.page.wait_for_function("() => chat.scrollTop > 0", timeout=5000)


@pytest.mark.parametrize("width", [320, 414, 1024])
def test_launch_uses_one_tail_request_and_preserves_the_reading_position(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 670})
    app.api["/api/resumable"] = _landing()
    app.api[PATH] = _page(41)
    reads: list[Request] = []

    def observe(request: Request) -> None:
        if urlsplit(request.url).path in ("/api/resumable", PATH):
            reads.append(request)

    app.page.on("request", observe)
    app.reopen()
    _wait_for_tail(app)
    assert [urlsplit(r.url).path for r in reads] == ["/api/resumable"]
    assert reads[0].headers["x-therapy-tail"]
    assert not app.offers
    # The desktop portrait collapses at launch and moves the whole transcript.
    app.page.evaluate("""Promise.allSettled(document.getAnimations()
        .filter(a => a.effect.target.matches(".companion-portrait, #chat .msg"))
        .filter(a => Number.isFinite(a.effect.getTiming().iterations))
        .map(a => a.finished))""")
    app.hang(PATH)
    with app.page.expect_request(f"**{PATH}?before=41", timeout=3500):
        app.page.locator("#chat").evaluate("el => { el.scrollTop = 0; }")
    anchor = app.page.locator('#chat [data-turn-id="41"]')
    top = anchor.evaluate("el => el.getBoundingClientRect().top")
    app.answer_held(PATH, _page(1))
    expect(app.page.locator("#chat .msg")).to_have_count(80)
    assert abs(anchor.evaluate("el => el.getBoundingClientRect().top") - top) <= 1
    assert app.page.locator("#chat .msg").all_text_contents() == [f"{SID} line {i}" for i in range(1, 81)]


def test_late_page_does_not_leak_into_another_session(app: AppHarness) -> None:
    app.api["/api/resumable"] = _landing()
    app.api[PATH] = _page(41)
    app.api["/api/sessions/second"] = _page(1, session="second")
    app.reopen()
    _wait_for_tail(app)
    app.hang(PATH)
    with app.page.expect_request(f"**{PATH}?before=41", timeout=3500):
        app.page.locator("#chat").evaluate("el => { el.scrollTop = 0; }")
    app.page.evaluate("readConversation('second')")
    app.answer_held(PATH, _page(1))
    app.page.wait_for_function("() => openSessionId === 'second'")
    app.page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    assert app.page.locator("#chat .msg").all_text_contents() == [f"second line {i}" for i in range(1, 41)]


def test_new_conversation_wins_over_a_delayed_launch(app: AppHarness) -> None:
    app.hang("/api/resumable")
    app.api[PATH] = _page(41)
    with app.page.expect_request("**/api/resumable"):
        app.reopen()
    with app.page.expect_request("**/api/offer?new_session=1*"):
        app.page.evaluate("document.getElementById('session-new').click()")
    app.answer_held("/api/resumable", _landing())
    app.page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    assert app.page.evaluate("openSessionId") != SID
    assert app.page.locator("#chat .msg").count() == 0


def test_eviction_after_the_server_matched_the_cache_fetches_the_words(app: AppHarness) -> None:
    app.page.evaluate("""window.TranscriptCache = {
        headers: () => ({"X-Therapy-Tail": "a".repeat(64)}),
        hydrate: async () => null, remember: () => {}
    }""")
    app.api[PATH] = _page(41)
    app.answer_once(PATH, {k: v for k, v in _page(41).items() if k != "turns"})
    headers: list[str] = []

    def observe(request: Request) -> None:
        if urlsplit(request.url).path == PATH:
            headers.append(request.headers["x-therapy-tail"])

    app.page.on("request", observe)
    app.page.evaluate("readConversation('arrival')")
    _wait_for_tail(app)
    assert headers == ["a" * 64, "1"]
    assert app.page.locator("#chat .msg").last.text_content() == "arrival line 80"


@pytest.mark.parametrize("field", ["accountId", "ownerGeneration"])
def test_late_private_read_after_switch_or_restore_is_discarded(app: AppHarness, field: str) -> None:
    app.page.evaluate("""window.TherapyAccountGate = { accountId: "first", ownerGeneration: "owner-v1" }""")
    app.hang(PATH)
    with app.page.expect_request(f"**{PATH}"):
        app.page.evaluate("() => { window.pendingRead = readConversation('arrival'); }")
    app.page.evaluate("key => { window.TherapyAccountGate[key] = 'replacement'; }", field)
    app.answer_held(PATH, _page(41))
    app.page.evaluate("window.pendingRead")
    assert app.page.locator("#chat[aria-busy], #chat .transcript-loading").count() == 0
    assert app.page.evaluate("openSessionId") != SID
    assert app.page.locator("#chat .msg").count() == 0


def test_refresh_while_reading_an_older_page_preserves_the_message(app: AppHarness) -> None:
    app.api["/api/resumable"] = _landing()
    app.api[PATH] = _page(1)
    app.reopen()
    _wait_for_tail(app)
    app.page.locator("#chat").evaluate("el => { el.scrollTop = 0; }")
    expect(app.page.locator("#chat .msg")).to_have_count(80)
    anchor = app.page.locator('#chat [data-turn-id="10"]')
    anchor.evaluate("el => el.scrollIntoView({block:'center'})")
    expect(anchor).to_be_in_viewport()
    app.page.route(f"**{PATH}", lambda route: route.fulfill(
        json=_page(41) if "x-therapy-tail" in route.request.headers else _page(1, count=80),
    ))
    app.page.evaluate("readConversation('arrival')")
    expect(app.page.locator("#chat .msg")).to_have_count(80)
    expect(anchor).to_be_in_viewport()


@pytest.mark.parametrize("change", ["none", "owner", "generation", "deleted"])
def test_early_launch_waits_to_cache_until_the_same_account_is_uncovered(
    app: AppHarness, change: str,
) -> None:
    app.api["/api/resumable"] = {**_landing(), "previous": ["one", "two"]}
    app.page.evaluate("""async () => {
        document.documentElement.classList.add("therapy-covered");
        window.TherapyAccountGate = {accountId: "first", ownerGeneration: "owner-v1"};
        window.saved = [];
        window.TranscriptCache = {
          headers: () => ({"X-Therapy-Tail": "1"}),
          remember: detail => saved.push(detail.session.id),
          warm: previous => saved.push(...previous),
        };
        await refreshConnectLabel({autoResume:true});
    }""")
    assert app.page.evaluate("openSessionId") == SID
    assert app.page.evaluate("saved") == []
    app.page.evaluate("""change => {
        if (change === "owner") TherapyAccountGate.accountId = "another";
        if (change === "generation") TherapyAccountGate.ownerGeneration = "restored";
        if (change === "deleted") document.dispatchEvent(
          new CustomEvent("therapy:session-deleted", {detail:{sessionId:"arrival"}}));
        document.documentElement.classList.remove("therapy-covered");
        document.dispatchEvent(new Event("therapy:uncovered"));
    }""", change)
    assert app.page.evaluate("saved") == ([SID, "one", "two"] if change == "none" else [])


@pytest.mark.parametrize("resumed", [True, False])
def test_offer_in_a_fresh_tab_reconciles_with_the_complete_transcript(
    app: AppHarness, resumed: bool,
) -> None:
    app.api[PATH] = _page(1, count=80)
    app.page.evaluate("""async resumed => {
        const answer = {session_id:"arrival", owner_generation:"owner-v1", resumed,
          turns: resumed ? [] : [{id:80, session_id:"arrival", text:"last only", role:"user"}]};
        renderOfferTranscript(answer, await transcriptForOffer(answer));
    }""", resumed)
    assert app.page.locator("#chat .msg").all_text_contents() == [f"{SID} line {i}" for i in range(1, 81)]


def test_deleting_a_session_during_the_read_prevents_drawing_or_recaching_it(app: AppHarness) -> None:
    app.page.evaluate("""() => {
        window.TherapyAccountGate = {accountId: "first", ownerGeneration: "owner-v1"};
        window.saved = [];
        window.TranscriptCache = {
          headers: () => ({"X-Therapy-Tail": "1"}), remember: detail => saved.push(detail.session.id),
        };
    }""")
    app.hang(PATH)
    with app.page.expect_request(f"**{PATH}") as request:
        app.page.evaluate("() => { window.pendingRead = readConversation('arrival'); }")
    app.page.evaluate("""document.dispatchEvent(
        new CustomEvent("therapy:session-deleted", {detail:{sessionId:"arrival"}}))""")
    app.answer_held(PATH, _page(41))
    app.page.evaluate("window.pendingRead")
    assert app.page.locator("#chat[aria-busy], #chat .transcript-loading").count() == 0
    assert app.page.locator("#chat .msg").count() == 0
    assert app.page.evaluate("saved") == []
    assert request.value.headers["x-therapy-account"] == "first"


@pytest.mark.parametrize(("installed", "stalled"), [(True, False), (True, True), (False, False)])
def test_reopen_after_pin_reuses_the_confirmed_tail_unless_the_key_stalls(
    app: AppHarness, repo_root: Path, installed: bool, stalled: bool,
) -> None:
    page = app.page
    shell = (repo_root / "src/therapy/server/static/index.html").read_text().replace(
        "</head>", '<script src="/ui/account-gate.js"></script></head>',
    )
    page.route(ORIGIN, lambda route: route.fulfill(content_type="text/html", body=shell))
    if installed:
        page.add_init_script("""
          const media = window.matchMedia.bind(window);
          window.matchMedia = q => q.includes('display-mode: standalone') ? {matches: true} : media(q);
        """)
    page.emulate_media(reduced_motion="reduce")
    owner = {"account_id": "one", "owner_generation": "owner-v1"}
    page.route("**/api/auth/me", lambda route: route.fulfill(json={
        **owner, "mode": "required", "signed_in": True, "pin_set": True, "locked": True,
    }))
    page.route("**/api/auth/unlock/pin", lambda route: route.fulfill(json={"unlocked": True}))
    reads: list[str] = []
    held: list[Route] = []

    def key(route: Route) -> None:
        reads.append("key")
        if stalled and reopened:
            held.append(route)
        else:
            route.fulfill(json={**owner, "key": "A" * 43})

    def landing(route: Route) -> None:
        tail = route.request.headers["x-therapy-tail"]
        reads.append(tail)
        detail = _page(41)
        if tail == "a" * 64:
            del detail["turns"]
        route.fulfill(json={**_landing(), "landing": detail})

    page.route("**/api/auth/transcript-cache", key)
    page.route("**/api/resumable", landing)
    for reopened in (False, True):
        reads.clear()
        app.reopen()
        expect(page.locator("#therapy-lock-pin input")).to_be_visible()
        assert reads == []
        page.locator("#therapy-lock-pin input").fill("2468")
        page.locator("#therapy-lock-pin button").click()
        expect(page.locator("#chat .msg")).to_have_count(40, timeout=3000)
        assert page.locator("#chat .msg").last.text_content() == "arrival line 80"
        if not reopened:
            wait_for_async_predicate(page, """() => new Promise((resolve, reject) => {
              const open = indexedDB.open("therapy-transcript-cache");
              open.onerror = () => reject(open.error);
              open.onsuccess = () => {
                const db = open.result;
                const req = db.transaction("view").objectStore("view").get("encrypted");
                req.onerror = () => reject(req.error);
                req.onsuccess = () => resolve(!!req.result);
                db.close();
              };
            })""", timeout=4000)
    try:
        assert sorted(reads) == sorted(["key", "1" if stalled else "a" * 64])
    except AssertionError as error:
        error.add_note(f"{installed=} {stalled=} request order={reads!r} held keys={len(held)}")
        try:
            timing = page.evaluate("""() => {
              const paths = ["/api/auth/unlock/pin", "/api/auth/transcript-cache", "/api/resumable"];
              return performance.getEntriesByType("resource")
                .map(({name, startTime, responseEnd}) => ({path: new URL(name).pathname, startTime, responseEnd}))
                .filter(entry => paths.includes(entry.path));
            }""")
        except PlaywrightError as unavailable:
            error.add_note(f"Resource timing unavailable: {unavailable}")
        else:
            error.add_note(f"Reopen resource timing (ms since navigation): {timing}")
        raise
    if stalled:
        assert len(held) == 1
        held[0].abort()
