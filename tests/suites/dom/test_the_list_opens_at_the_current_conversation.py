"""Where the conversation list stands when it opens, judged by what is on screen.

A row can be in the DOM, marked and actionable, and still be scrolled out of the
list. These read each painted frame instead: the card inside the list's visible
part, clear of the date heading that sticks to its top.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from os import getenv
from typing import Protocol, cast

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_sessions import (
    _session,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

_NOW = datetime.now(UTC)


def _row(session_id: str, days: int, **overrides: object) -> dict[str, object]:
    started = (_NOW - timedelta(days=days)).isoformat()
    return _session(session_id, **{"started_at": started, "ended_at": started, **overrides})


def _older(count: int) -> list[dict[str, object]]:
    return [_row(f"old-{n}", 1 + n) for n in range(count)]


_CURRENT = _row(
    "new", 0, ended_at=None, turn_count=2,
    title="A first message long enough to need a second line", preview="Welcome back",
)

_WATCH = """() => {
    const list = document.querySelector("#session-list");
    const inside = (el, top, bottom) => {
        const box = el?.getBoundingClientRect();
        return Boolean(box?.height) && box.top >= top - 1 && box.bottom <= bottom + 1;
    };
    window.__frames = [];
    const frame = () => {
        const view = list.getBoundingClientRect();
        if (view.height) {
            const card = list.querySelector("[data-session-id='new'] .session-card");
            const covered = Math.max(view.top, ...[...list.querySelectorAll(".session-group")]
                .map(heading => heading.getBoundingClientRect())
                .filter(box => box.top <= view.top + 1).map(box => box.bottom));
            const active = card?.querySelector(".session-active");
            const end = card?.querySelector(".session-end");
            window.__frames.push({
                seen: [card, active, end].every(el => inside(el, covered, view.bottom)),
                labels: [active?.textContent, end?.textContent].join(" "),
                top: card ? Math.round(card.getBoundingClientRect().top - view.top) : null,
                scroll: Math.round(list.scrollTop),
            });
        }
        window.__watching = requestAnimationFrame(frame);
    };
    cancelAnimationFrame(window.__watching);
    frame();
}"""


class _Cdp(Protocol):
    def send(self, method: str, params: dict[str, object]) -> object: ...


def _phone(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 780})
    cast(_Cdp, app.page.context.new_cdp_session(app.page)).send(
        "Emulation.setTouchEmulationEnabled", {"enabled": True}
    )


def _drag_to_the_end(app: AppHarness) -> None:
    finger = cast(_Cdp, app.page.context.new_cdp_session(app.page))
    at_end = "list => list.scrollHeight - list.scrollTop - list.clientHeight < 2"
    for _ in range(12):
        finger.send(
            "Input.dispatchTouchEvent",
            {"type": "touchStart", "touchPoints": [{"x": 120, "y": 740}]},
        )
        for y in range(700, 260, -40):
            finger.send(
                "Input.dispatchTouchEvent",
                {"type": "touchMove", "touchPoints": [{"x": 120, "y": y}]},
            )
        finger.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        app.page.evaluate("() => new Promise(resolve => setTimeout(resolve, 120))")
        if app.page.locator("#session-list").evaluate(at_end):
            break
    assert app.page.locator("#session-list").evaluate(at_end)
    assert app.page.locator("#session-list").evaluate("list => list.scrollTop") > 100


def _open(app: AppHarness, *, answered: bool = True) -> None:
    app.page.evaluate(_WATCH)
    app.page.locator("#history").click()
    app.page.wait_for_function(
        "() => document.querySelector('#sessions-panel').getBoundingClientRect().left > -1"
    )
    if answered:
        _settle(app)


def _settle(app: AppHarness) -> None:
    app.page.wait_for_function(
        "() => !document.querySelector('#session-list').hasAttribute('aria-busy')"
    )
    app.page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")


def _close(app: AppHarness) -> None:
    app.page.locator("#sessions-close").click()
    expect(app.page.locator("#sessions-panel")).to_be_hidden()


def _expect_current_in_every_frame(app: AppHarness) -> None:
    frames = cast(list[dict[str, object]], app.page.evaluate("() => window.__frames"))
    assert frames
    unseen = [frame for frame in frames if not frame["seen"] or frame["labels"] != "Active End"]
    assert not unseen, f"{len(unseen)} of {len(frames)} frames, first {unseen[0]}, last {frames[-1]}"
    assert len({frame["top"] for frame in frames}) == 1, f"the card moved: {frames}"


def _scroll(app: AppHarness) -> int:
    return app.page.locator("#session-list").evaluate("list => Math.round(list.scrollTop)")


def _read_to_the_end_then_start_a_conversation(app: AppHarness) -> None:
    app.api["/api/sessions"] = {"sessions": _older(12)}
    _open(app)
    _drag_to_the_end(app)
    app.api["/api/voice/disconnect"] = {"disconnected": True}
    app.answer_once("/api/offer", {**app.api["/api/offer"], "session_id": None})
    app.page.locator("#session-new").click()
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    app.receive({"type": "session", "session_id": "new", "turns": []})
    app.api["/api/sessions"] = {"sessions": [_CURRENT, *_older(12)]}
    for role, text in [("user", str(_CURRENT["title"])), ("assistant", "Welcome back")]:
        app.receive({
            "type": "transcript", "session_id": "new", "role": role, "modality": "voice", "text": text,
        })
    expect(app.page.locator("#chat")).to_contain_text("Welcome back")
    expect(app.page.locator("#sessions-panel")).to_be_hidden()


@pytest.mark.parametrize("width", [320, 360, 390, 414])
def test_every_opening_starts_at_the_current_conversation(app: AppHarness, width: int) -> None:
    _phone(app, width)
    _read_to_the_end_then_start_a_conversation(app)
    _open(app)
    app.screenshot(f"sessions-first-opening-{width}")
    _expect_current_in_every_frame(app)
    _drag_to_the_end(app)
    _close(app)
    _open(app)
    _expect_current_in_every_frame(app)


@pytest.mark.parametrize("width", [320, 414])
@pytest.mark.parametrize("since", ["reconnected", "background"])
def test_a_slow_answer_does_not_hide_the_current_conversation(
    app: AppHarness, since: str, width: int,
) -> None:
    _phone(app, width)
    _read_to_the_end_then_start_a_conversation(app)
    if since == "reconnected":
        app.receive({"type": "session", "session_id": "new", "resumed": True, "turns": [
            {"id": 1, "session_id": "new", "role": "user", "modality": "voice", "text": "Hello", "language": "en"},
        ]})
    else:
        app.hang("/api/offer")
        app.page.evaluate(
            """async () => {
                for (const hidden of [true, false]) {
                    Object.defineProperty(document, "hidden", {configurable: true, value: hidden});
                    Object.defineProperty(document, "visibilityState", {
                        configurable: true, value: hidden ? "hidden" : "visible",
                    });
                    document.dispatchEvent(new Event("visibilitychange"));
                    await hiddenPageDisconnect;
                }
            }"""
        )
    app.hang("/api/sessions")
    with app.page.expect_request("**/api/sessions"):
        _open(app, answered=False)
    _expect_current_in_every_frame(app)
    app.answer_held("/api/sessions", app.api["/api/sessions"])
    _settle(app)
    _expect_current_in_every_frame(app)


@pytest.mark.parametrize("refresh", ["opening", "background"])
def test_a_refresh_leaves_the_reader_on_the_same_row(app: AppHarness, refresh: str) -> None:
    _phone(app, 360)
    rows = _older(12)
    app.api["/api/sessions"] = {"sessions": rows}
    _open(app)
    if refresh == "opening":
        _close(app)
        app.hang("/api/sessions")
        with app.page.expect_request("**/api/sessions"):
            _open(app, answered=False)
    _drag_to_the_end(app)
    place = "row => Math.round(row.getBoundingClientRect().top)"
    reading = app.page.locator("[data-session-id='old-10']")
    before = reading.evaluate(place)
    answer: dict[str, object] = {"sessions": [_CURRENT, *rows]}
    if refresh == "opening":
        app.answer_held("/api/sessions", answer)
    else:
        app.api["/api/sessions"] = answer
        app.page.evaluate("() => Sessions.refresh({ background: true })")
    expect(app.page.locator("[data-session-id='new']")).to_have_count(1)
    _settle(app)
    assert abs(reading.evaluate(place) - before) <= 1


@pytest.mark.parametrize("above", ["dates", "pinned"])
@pytest.mark.parametrize("width", [320, 414])
def test_a_current_conversation_far_down_a_long_list_is_brought_into_view(
    app: AppHarness, width: int, above: str,
) -> None:
    _phone(app, width)
    rows = [{**row, "pinned": above == "pinned"} for row in _older(60)]
    current = {**_CURRENT, "started_at": (_NOW - timedelta(days=40)).isoformat()}
    app.api["/api/sessions"] = {"sessions": [*rows, current]}
    for _ in range(2):
        app.page.evaluate("() => { document.querySelector('#session-list').scrollTop = 0; }")
        _open(app)
        app.page.evaluate(_WATCH)
        _settle(app)
        _expect_current_in_every_frame(app)
        assert _scroll(app) > 1000
        app.screenshot(f"sessions-far-down-{above}-{width}")
        _close(app)


@pytest.mark.parametrize("width", [320, 390, 414])
def test_a_list_with_no_current_conversation_reopens_where_it_was_left(app: AppHarness, width: int) -> None:
    _phone(app, width)
    app.api["/api/sessions"] = {"sessions": _older(12)}
    _open(app)
    assert _scroll(app) == 0
    _drag_to_the_end(app)
    left = _scroll(app)
    _close(app)
    _open(app)
    frames = cast(list[dict[str, object]], app.page.evaluate("() => window.__frames"))
    assert {frame["scroll"] for frame in frames} == {left}, frames


def test_a_past_conversation_being_read_is_in_view_when_the_list_reopens(app: AppHarness) -> None:
    _phone(app, 390)
    app.api["/api/sessions"] = {"sessions": _older(30)}
    app.api["/api/sessions/old-20"] = {
        "session": {"id": "old-20", "title": "Conversation old-20"},
        "turns": [{"id": 1, "role": "user", "text": "Something from back then", "language": "en"}],
    }
    _open(app)
    row = app.page.locator("[data-session-id='old-20']")
    row.locator(".session-card").click()
    expect(app.page.locator("#chat")).to_contain_text("Something from back then")
    expect(app.page.locator("#sessions-panel")).to_be_hidden()
    _open(app)
    expect(row).to_be_in_viewport(ratio=1)


def test_search_results_reopen_where_they_were_left(app: AppHarness) -> None:
    _phone(app, 390)
    app.api["/api/sessions"] = {"sessions": [_CURRENT, *_older(12)]}
    _open(app)
    app.page.locator("#session-search").fill("talked")
    app.page.wait_for_function(
        "() => !document.querySelector('#session-count').classList.contains('stale')"
    )
    _drag_to_the_end(app)
    left = _scroll(app)
    _close(app)
    _open(app)
    expect(app.page.locator("#session-search")).to_have_value("talked")
    assert _scroll(app) == left


def test_the_docked_list_starts_at_the_current_conversation_and_then_stays_put(
    app: AppHarness,
) -> None:
    rows = _older(60)
    current = {**_CURRENT, "started_at": (_NOW - timedelta(days=40)).isoformat()}
    app.api["/api/sessions"] = {"sessions": [*rows, current]}
    app.page.set_viewport_size({"width": 1280, "height": 800})
    expect(app.page.locator("[data-session-id='new']")).to_have_count(1)
    app.page.evaluate(_WATCH)
    _settle(app)
    _expect_current_in_every_frame(app)
    app.screenshot("sessions-docked-current")

    app.page.locator("[data-session-id='old-20']").scroll_into_view_if_needed()
    reading = app.page.locator("[data-session-id='old-20']")
    before = reading.evaluate("row => Math.round(row.getBoundingClientRect().top)")
    app.api["/api/sessions"] = {"sessions": [_row("away", 0, ended_at=None), *rows, current]}
    app.page.evaluate("() => Sessions.refresh({ background: true })")
    expect(app.page.locator("[data-session-id='away']")).to_have_count(1)
    after = reading.evaluate("row => Math.round(row.getBoundingClientRect().top)")
    assert abs(after - before) <= 1


def test_the_docked_list_can_answer_before_the_client_has_loaded(app: AppHarness) -> None:
    app.page.set_viewport_size({"width": 1280, "height": 800})
    app.api["/api/sessions"] = {"sessions": [_CURRENT, *_older(12)]}
    waiting: list[Route] = []
    app.page.route(re.compile(r"/app\.js"), lambda route: waiting.append(route))
    app.page.reload(wait_until="commit")
    end = app.page.locator("[data-session-id='new'] .session-end")
    # The v61 page starts nothing, the list included, before app.js has run.
    if not getenv("THERAPY_DOM_CAPTURE_V61"):
        expect(end).to_be_visible()
        _settle(app)
        expect(app.page.locator(".session-row")).to_have_count(13)
    while not waiting:
        app.page.wait_for_timeout(50)
    for route in waiting:
        route.fallback()
    wait_for_client(app.page)
    expect(end).to_be_visible()
    expect(app.page.locator(".session-row")).to_have_count(13)
