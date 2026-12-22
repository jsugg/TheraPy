from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Request, expect

from tests.suites.dom.harness import ORIGIN, AppHarness, wait_for_client

pytestmark = pytest.mark.dom

_TARGET = "notification-session"
_AUTO = "auto-session"
_HASH = f"#session/{_TARGET}"
_SW = Path(__file__).resolve().parents[3] / "src/therapy/server/static/sw.js"


def _detail(session: str, text: str) -> dict[str, object]:
    return {
        "session": {"id": session, "title": session},
        "turns": [{"id": 1, "role": "assistant", "text": text, "language": "en"}],
    }


def _observe_resume_response(app: AppHarness) -> None:
    app.page.add_init_script(
        """(() => {
          const json = Response.prototype.json;
          Response.prototype.json = async function () {
            const body = await json.call(this);
            if (this.url.endsWith("/api/resumable")) {
              setTimeout(() => { window.__resumeResponseConsumed = true; }, 0);
            }
            return body;
          };
        })();"""
    )


@pytest.mark.parametrize("arrival", ["startup_hash", "hash_during_auto_resume"])
def test_notification_preempts_an_unfinished_automatic_read(
    app: AppHarness, arrival: str
) -> None:
    app.page.goto("about:blank")
    app.api[f"/api/sessions/{_AUTO}"] = _detail(_AUTO, "Previously open")
    app.hang(f"/api/sessions/{_TARGET}")

    if arrival == "startup_hash":
        _observe_resume_response(app)
        app.hang("/api/resumable")
        app.page.goto(ORIGIN + "/" + _HASH)
        wait_for_client(app.page)
        app.answer_held("/api/resumable", {"session_id": _AUTO})
        app.page.wait_for_function("() => window.__resumeResponseConsumed", timeout=4000)
    else:
        app.api["/api/resumable"] = {"session_id": None}
        app.hang("/api/sessions")
        app.page.goto(ORIGIN)
        wait_for_client(app.page)
        app.page.evaluate("(hash) => { location.hash = hash; }", _HASH)
        app.page.wait_for_function("() => conversationReadSequence > 0")
        app.answer_held(
            "/api/sessions",
            {"sessions": [{"id": _AUTO, "ended_at": None, "turn_count": 1}]},
        )

    app.answer_held(f"/api/sessions/{_TARGET}", _detail(_TARGET, "Your waiting answer"))
    expect(app.page.locator("#chat")).to_contain_text("Your waiting answer", timeout=2000)
    assert app.page.evaluate("() => openSessionId") == _TARGET


@pytest.mark.parametrize("arrival", ["startup_hash", "hash_while_probe_waits"])
def test_end_after_a_notification_can_only_finalize_the_routed_conversation(
    app: AppHarness, arrival: str
) -> None:
    def is_finalize(request: Request) -> bool:
        return request.method == "POST" and urlsplit(request.url).path.endswith("/finalize")

    finalized: list[str] = []

    def record_finalize(request: Request) -> None:
        if is_finalize(request):
            finalized.append(urlsplit(request.url).path)

    app.page.on("request", record_finalize)
    app.page.goto("about:blank")
    _observe_resume_response(app)
    app.hang("/api/resumable")
    app.api[f"/api/sessions/{_TARGET}"] = _detail(_TARGET, "Answer for this conversation")
    app.api[f"/api/sessions/{_TARGET}/finalize"] = {"ok": True}
    app.api[f"/api/sessions/{_AUTO}/finalize"] = {"ok": True}

    app.page.goto(ORIGIN + "/" + (_HASH if arrival == "startup_hash" else ""))
    wait_for_client(app.page)
    if arrival == "hash_while_probe_waits":
        app.page.evaluate("(hash) => { location.hash = hash; }", _HASH)
    expect(app.page.locator("#chat")).to_contain_text("Answer for this conversation")
    app.answer_held("/api/resumable", {"session_id": _AUTO})
    app.page.wait_for_function("() => window.__resumeResponseConsumed", timeout=4000)

    app.page.locator("#more").click()
    sheet = app.page.locator(".sheet.show")
    expect(sheet).to_be_visible()
    end = sheet.get_by_role("button", name="End conversation")
    if end.is_visible():
        with app.page.expect_request(is_finalize, timeout=2000):
            end.click()
    assert finalized == [], f"read-only notification finalized {finalized}"
    expect(end).to_have_count(0)
    assert app.page.evaluate("() => resumableSessionId") is None

    sheet.get_by_role("button", name="Cancel", exact=True).click()
    app.answer_once("/api/resumable", {"session_id": _TARGET})
    app.page.evaluate("() => refreshConnectLabel()")
    app.page.locator("#more").click()
    with app.page.expect_request(is_finalize, timeout=2000):
        end.click()
    assert finalized == [f"/api/sessions/{_TARGET}/finalize"]


@pytest.mark.parametrize("window", [
    "same_hash", "changed_hash", "installed", "older_tab", "other_document", "other_query",
])
def test_a_notification_tap_routes_an_existing_window(
    app: AppHarness, window: str,
) -> None:
    endpoint = f"/api/sessions/{_TARGET}"
    app.api[endpoint] = _detail(_TARGET, "Earlier transcript")
    app.page.evaluate("(hash) => { location.hash = hash; }", _HASH)
    expect(app.page.locator("#chat")).to_contain_text("Earlier transcript", timeout=2000)
    app.api[endpoint] = _detail(_TARGET, "New waiting answer")
    if window != "same_hash":
        app.page.evaluate("() => { location.hash = 'other'; }")

    actions: list[str] = app.page.evaluate(
        """async ([source, hash, windowKind]) => {
          const actions = [];
          const client = {
            url: location.origin + ({
              other_document: "/signin",
              installed: "/?launch=installed",
              other_query: "/?return_to=/signin.html",
            }[windowKind] || "/"),
            navigate: async (target) => {
              actions.push("navigate");
              await Promise.resolve();
              location.hash = new URL(target).hash;
              actions.push("navigated");
              return client;
            },
            focus: async () => { actions.push("focus"); return client; },
            postMessage(data, ports) {
              if (data.type === "open_answer") actions.push("message");
              if (windowKind !== "older_tab") {
                navigator.serviceWorker.dispatchEvent(new MessageEvent("message", { data, ports }));
              }
            },
          };
          let onClick;
          const worker = {
            location,
            clients: { matchAll: async () => [client] },
            addEventListener(type, handler) {
              if (type === "notificationclick") onClick = handler;
            },
          };
          new Function("self", source)(worker);
          let clicked;
          onClick({
            notification: { close() {}, data: { url: "/" + hash } },
            waitUntil(promise) { clicked = promise; },
          });
          await clicked;
          return actions;
        }""",
        [_SW.read_text(encoding="utf-8"), _HASH, window],
    )
    expect(app.page.locator("#chat")).to_contain_text("New waiting answer", timeout=2000)
    assert app.page.evaluate("() => location.hash") == _HASH
    expected_actions = {
        "same_hash": ["message", "focus"],
        "changed_hash": ["message", "focus"],
        "installed": ["message", "focus"],
        "older_tab": ["message", "navigate", "navigated", "focus"],
        "other_document": ["navigate", "navigated", "focus"],
        "other_query": ["navigate", "navigated", "focus"],
    }
    assert actions == expected_actions[window]
