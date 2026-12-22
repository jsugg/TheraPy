"""A voice message the owner released is sent by the app, never parked behind a card.

Field report 2026-12-07 (Android Chrome, 3cd05fd39): a 13 s message released at 18:46Z
never reached the server. The next open showed a card on the home screen: "Voice message
kept, not sent. Its start or end may be incomplete or uncertain. Recorded in '<title>'.
Open that conversation to send it." with Listen and Discard, a raw <audio controls> bar
past the card's right edge, and no Send once the conversation was opened.

Owner directive: a released message is sent; whether the page managed it on time is the
app's problem. So a released recording the page kept is posted to its own conversation by
itself, once, with backoff while the server cannot take it; one the server will never take
(deleted conversation) and a hold that was never released are let go. No card, ever.

The kept record is written in the shape the page stores for a released turn whose cut the
ledger could not confirm (`unsent-incomplete`), which is what the field card was drawn from.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom.harness import ORIGIN, AppHarness

pytestmark = pytest.mark.dom

SESSION = "a" * 32
TURN = "5f0c7a52-4d8e-4c7e-9b1a-18c46d0e0001"
SAMPLES = 16_000 * 13

_SEED = """async ({id, session, samples, disposition}) => {
  const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
  const pcm = new Int16Array(samples);
  for (let i = 0; i < samples; i++) pcm[i] = Math.round(8000 * Math.sin(i / 7));
  const database = await openRecoveryDatabase();
  await new Promise((resolve, reject) => {
    const tx = database.transaction('records', 'readwrite');
    tx.objectStore('records').put({
      id, ids: [id], owner: 'an-earlier-page', session, createdAt: Date.now() - 60_000,
      draftPcmVersion: 1,
      effect: {type: 'draft', id, owner: 'an-earlier-page', session, first: 0, end: samples,
        disposition, granted: true, rate: 16000, reason: 'deadline', pcm},
    });
    tx.oncomplete = resolve;
    tx.onerror = () => reject(tx.error);
  });
  database.close();
}"""

_KEPT = """async () => {
  const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
  const database = await openRecoveryDatabase();
  const keys = await new Promise((resolve, reject) => {
    const request = database.transaction('records').objectStore('records').getAllKeys();
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  database.close();
  return keys;
}"""

_CARDS = "[data-voice-unsent], [data-voice-kept-for], [data-voice-kept-publication], #chat audio"


class _Deliveries:
    def __init__(self, app: AppHarness, statuses: list[int]) -> None:
        self.bodies: list[tuple[str, bytes]] = []
        self._statuses = statuses
        app.page.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        self.bodies.append((request.url, request.post_data_buffer or b""))
        status = self._statuses.pop(0) if len(self._statuses) > 1 else self._statuses[0]
        route.fulfill(status=status, content_type="application/json",
                      body=json.dumps({"status": "accepted", "session_id": SESSION}))


def _seed_and_reopen(app: AppHarness, disposition: str = "unsent-incomplete") -> None:
    app.page.evaluate(_SEED, {"id": TURN, "session": SESSION, "samples": SAMPLES,
                              "disposition": disposition})
    app.reopen()
    app.page.evaluate("async () => { await captureRuntime.ready; await captureRecoveryStore.ready; }")


def _expected_pcm(app: AppHarness) -> bytes:
    values = cast("list[float]", app.page.evaluate(
        "samples => Array.from({length: samples}, (_, i) => Math.round(8000 * Math.sin(i / 7)))",
        SAMPLES,
    ))
    return b"".join(int(value).to_bytes(2, "little", signed=True) for value in values)


def _no_card(app: AppHarness, when: str) -> None:
    count = app.page.locator(_CARDS).count()
    assert count == 0, f"{when}: the owner is shown {count} recovery card element(s)"


def _wait_kept(app: AppHarness, expected: list[str], timeout_ms: int = 5000) -> None:
    for _ in range(timeout_ms // 100):
        if app.page.evaluate(_KEPT) == expected:
            return
        app.page.wait_for_timeout(100)
    assert app.page.evaluate(_KEPT) == expected


def test_a_released_message_kept_by_an_earlier_page_is_sent_once_on_the_next_open(
    app: AppHarness,
) -> None:
    app.page.set_viewport_size({"width": 360, "height": 780})
    deliveries = _Deliveries(app, [202])
    _seed_and_reopen(app)
    for _ in range(50):
        if deliveries.bodies:
            break
        app.page.wait_for_timeout(100)
    assert deliveries.bodies, "the released message was never sent"
    url, body = deliveries.bodies[0]
    assert url.endswith(f"/api/sessions/{SESSION}/voice-turns/{TURN}"), url
    assert body == _expected_pcm(app), "what was sent is not what was recorded"
    _wait_kept(app, [])
    _no_card(app, "on the home screen after the send")

    app.reopen()
    app.page.evaluate("async () => { await captureRuntime.ready; }")
    app.page.wait_for_timeout(500)
    assert len(deliveries.bodies) == 1, "the same message was sent again"
    _no_card(app, "on the next open")


def test_a_send_the_server_cannot_take_yet_is_retried_without_a_card(app: AppHarness) -> None:
    deliveries = _Deliveries(app, [503, 202])
    _seed_and_reopen(app)
    for _ in range(80):
        if len(deliveries.bodies) >= 2:
            break
        _no_card(app, "while the send is retried")
        app.page.wait_for_timeout(100)
    assert len(deliveries.bodies) == 2, deliveries.bodies
    assert deliveries.bodies[0] == deliveries.bodies[1], "the retry is not the same message"
    _wait_kept(app, [])
    app.page.wait_for_timeout(2500)
    assert len(deliveries.bodies) == 2, "an accepted message was sent again"
    _no_card(app, "after the retried send")


@pytest.mark.parametrize("status", [410, 413])
def test_a_message_the_server_will_never_take_is_let_go_silently(
    app: AppHarness, status: int,
) -> None:
    deliveries = _Deliveries(app, [status])
    _seed_and_reopen(app)
    for _ in range(50):
        if deliveries.bodies:
            break
        app.page.wait_for_timeout(100)
    assert len(deliveries.bodies) == 1
    _wait_kept(app, [])
    _no_card(app, f"after a {status}")
    app.page.wait_for_timeout(2500)
    assert len(deliveries.bodies) == 1, f"a send answered {status} was asked again"


def test_a_hold_that_was_never_released_is_not_sent(app: AppHarness) -> None:
    deliveries = _Deliveries(app, [202])
    _seed_and_reopen(app, "unsent-partial")
    _wait_kept(app, [])
    app.page.wait_for_timeout(500)
    assert deliveries.bodies == [], "a message the owner never finished was sent"
    _no_card(app, "after an unreleased hold")


@pytest.mark.parametrize("discard", [False, True], ids=["cancel", "discard"])
def test_a_kept_nico_message_returns_only_to_the_account_that_recorded_it(
    app: AppHarness, repo_root: Path, discard: bool,
) -> None:
    shell = (repo_root / "src/therapy/server/static/index.html").read_text()
    shell = shell.replace("<script src=", '<script src="/ui/account-gate.js"></script><script src=', 1)
    app.page.set_viewport_size({"width": 360, "height": 780})
    app.page.route(ORIGIN, lambda route: route.fulfill(status=200, content_type="text/html", body=shell))
    account = "acct_a"
    uploads: list[tuple[str, str | None, bytes]] = []

    def me(route: Route) -> None:
        route.fulfill(json={"mode": "required", "signed_in": True, "locked": False,
                            "pin_set": True, "account_id": account})

    def deliver(route: Route) -> None:
        request = route.request
        uploads.append((request.url, request.header_value("X-Therapy-Account"), request.post_data_buffer or b""))
        route.fulfill(status=503)

    app.page.route("**/api/auth/me", me)
    app.page.route("**/api/auth/presence", me)
    app.page.route("**/api/auth/sign-out", lambda route: route.fulfill(status=200))
    app.page.route("**/api/sessions/*/voice-turns/*", deliver)
    app.reopen()
    with app.page.expect_response(lambda response: "/voice-turns/" in response.url) as retry:
        app.page.evaluate("""async ({id, session}) => {
          await captureRecoveryStore.ready;
          await Companion.selectAvatar('nico', {persist: true});
          captureRecoveryStore.retain({...captureRoute(), id, session, type: 'draft',
            disposition: 'unsent-complete', rate: 16000, pcm: new Int16Array([200, 0, -200])});
          await captureRecoveryStore.flush();
        }""", {"id": TURN, "session": SESSION})
    assert retry.value.status == 503
    app.page.evaluate("() => { window.signOutResult = TherapyAccountGate.signOut(); }")
    app.page.locator("#therapy-signout-cancel").wait_for(timeout=5000)
    if discard:
        app.page.locator("#therapy-signout-discard").click()
        app.page.wait_for_url("**/signin.html", timeout=5000)
    else:
        app.page.locator("#therapy-signout-cancel").click()
        assert app.page.evaluate("() => window.signOutResult") is False
        assert app.page.evaluate("() => TherapyAccountGate.signedIn") is True
    before_switch = list(uploads)

    account = "acct_b"
    app.reopen()
    assert app.page.evaluate("() => captureRecoveryStore.ready") is True
    assert app.page.evaluate("() => Companion.pickedPersona()") == "luna"
    assert app.page.evaluate("() => captureRecoveryStore.items().length") == 0
    assert uploads == before_switch

    account = "acct_a"
    deliveries = _Deliveries(app, [202])
    app.reopen()
    if discard:
        assert app.page.evaluate("() => captureRecoveryStore.ready") is True
        assert app.page.evaluate("() => Companion.pickedPersona()") == "luna"
        assert app.page.evaluate("() => captureRecoveryStore.items().length") == 0
        assert deliveries.bodies == []
        return
    assert app.page.evaluate("() => Companion.pickedPersona()") == "nico"
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0")
    assert deliveries.bodies == [(f"{ORIGIN}api/sessions/{SESSION}/voice-turns/{TURN}?persona=nico",
                                  b"\xc8\x00\x00\x00\x38\xff")]
