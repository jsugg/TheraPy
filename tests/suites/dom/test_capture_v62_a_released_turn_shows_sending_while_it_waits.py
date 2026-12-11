"""While a released v62 voice turn waits for a channel to carry it, the owner sees it being sent:
the turn state stays `sending` across the recovery's peer replacement, and when the turn is kept
instead the app delivers it by itself once its conversation is named, its bubble still reading
sending until the server takes it. A new conversation does not inherit it.
Running clock: the draft's deadline is the capture worker's."""

from __future__ import annotations

import struct
from typing import cast

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom import (
    test_a_message_finished_as_its_channel_opens_stays_in_its_conversation as n2,
)
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_a_message_finished_as_its_channel_opens_stays_in_its_conversation import (  # noqa: F401
    client as client,
)

pytestmark = pytest.mark.dom

_NAMED = "named-by-the-channel"
_CARDS = "[data-voice-unsent], [data-voice-kept-for], [data-voice-kept-publication]"

_SAMPLE = """() => {
    window.__turnSamples = [];
    window.__kept = [];
    window.__turnStates = [];
    Turn.subscribe((state, reason) => window.__turnStates.push([state, reason]));
    const retain = captureRecoveryStore.retain.bind(captureRecoveryStore);
    captureRecoveryStore.retain = (effect) => {
      window.__kept.push({id: effect.id, type: effect.type, disposition: effect.disposition,
        rate: effect.rate, pcm: Array.from(effect.pcm ?? [])});
      return retain(effect);
    };
    const sample = () => {
      const kept = window.__kept.length > 0;
      window.__turnSamples.push({state: Turn.state, reason: Turn.reason, kept,
        peers: window.__rtc.peers.length,
        pending: [...document.querySelectorAll('[data-voice-pending]')].map((b) => b.textContent)});
      if (!kept) setTimeout(sample, 100);
    };
    sample();
}"""


class _Deliveries:
    def __init__(self, app: AppHarness, status: int) -> None:
        self.posts: list[tuple[str, bytes]] = []
        self._status = status
        app.page.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        self.posts.append((request.url, request.post_data_buffer or b""))
        route.fulfill(status=self._status, content_type="application/json", body="{}")


def _released_while_connecting(app: AppHarness) -> None:
    n2._a_fresh_conversation(app)  # pyright: ignore[reportPrivateUsage]
    app.drive("connecting")
    n2._pointer(app, "pointerdown")  # pyright: ignore[reportPrivateUsage]
    app.page.wait_for_function(n2._QUEUED, arg="begin", timeout=8000)  # pyright: ignore[reportPrivateUsage]
    app.page.wait_for_timeout(300)
    n2._pointer(app, "pointerup")  # pyright: ignore[reportPrivateUsage]
    app.page.wait_for_function("() => hasNativeReleasedTurn()", timeout=8000)


def _kept_after_the_wait(app: AppHarness) -> tuple[list[dict[str, object]], dict[str, object]]:
    app.page.evaluate(_SAMPLE)
    app.drive("connected")
    app.page.wait_for_function("() => window.__turnSamples.at(-1)?.kept === true", timeout=25_000)
    samples = cast("list[dict[str, object]]", app.page.evaluate("() => window.__turnSamples"))
    kept = cast("list[dict[str, object]]", app.page.evaluate("() => window.__kept"))
    assert len(kept) == 1, [{k: v for k, v in e.items() if k != "pcm"} for e in kept]
    assert kept[0]["type"] == "draft", kept[0]["type"]
    assert kept[0]["disposition"] == "unsent-incomplete", kept[0]["disposition"]
    assert kept[0]["rate"] == 16000
    assert cast("list[int]", kept[0]["pcm"]), "the kept turn carries no audio"
    return samples, kept[0]


def _named_and_delivered(app: AppHarness, deliveries: _Deliveries, kept: dict[str, object]) -> None:
    assert deliveries.posts == [], "a turn without a conversation was posted"
    app.open_channel()
    app.receive({"type": "session", "session_id": _NAMED, "turns": [], "resumed": False})
    for _ in range(50):
        if deliveries.posts:
            break
        app.page.wait_for_timeout(100)
    app.page.wait_for_timeout(500)
    assert len(deliveries.posts) == 1, [url for url, _ in deliveries.posts]
    url, body = deliveries.posts[0]
    assert url.endswith(f"/api/sessions/{_NAMED}/voice-turns/{kept['id']}"), url
    pcm = cast("list[int]", kept["pcm"])
    assert body == struct.pack(f"<{len(pcm)}h", *pcm), "what was sent is not what was recorded"
    sent = cast("list[str]", app.page.evaluate("() => window.__rtc.channel()?.sent || []"))
    assert not any('"audio_turn"' in message for message in sent), "the kept turn also went over the channel"
    assert app.page.locator(_CARDS).count() == 0


@n2._V62  # pyright: ignore[reportPrivateUsage]
def test_a_released_turn_reads_sending_until_the_app_delivers_it_itself(
    client: AppHarness,  # noqa: F811
) -> None:
    app = client
    deliveries = _Deliveries(app, 202)
    _released_while_connecting(app)
    samples, kept = _kept_after_the_wait(app)
    waiting = [s for s in samples if not s["kept"]]
    assert max(cast("int", s["peers"]) for s in waiting) == 2, "the wait never crossed a replacement"
    assert {s["state"] for s in waiting} == {"sending"}, waiting
    app.page.wait_for_function("() => Turn.state !== 'sending'", timeout=2000)
    assert app.page.evaluate("() => [Turn.state, Turn.reason]") == ["idle", None]
    states = app.page.evaluate("() => window.__turnStates")
    assert ["failed", "not_delivered"] not in states, states
    _named_and_delivered(app, deliveries, kept)
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=5000)


@n2._V62  # pyright: ignore[reportPrivateUsage]
def test_a_new_conversation_does_not_inherit_the_waiting_turn_as_sending(
    client: AppHarness,  # noqa: F811
) -> None:
    app = client
    _released_while_connecting(app)
    assert app.page.evaluate("() => Turn.state") == "sending"
    before = app.page.evaluate("() => conversationOwnershipToken")
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"
    )
    app.page.wait_for_function(
        "(before) => conversationOwnershipToken !== before",
        arg=before,
        timeout=8000,
    )
    app.page.wait_for_function("() => Turn.state !== 'sending'", timeout=2000)
    assert app.page.evaluate("() => Turn.state") == "idle"
    app.page.evaluate(
        "() => resetTranscript(true)"
    )  # a rebuild in the new conversation
    assert (
        app.page.evaluate(
            "() => document.querySelectorAll('[data-voice-pending]').length"
        )
        == 0
    ), "the old conversation's waiting turn was drawn into the new one"


_PENDING = """() => [...document.querySelectorAll('[data-voice-pending]')]
    .map((bubble) => bubble.textContent)"""


@n2._V62  # pyright: ignore[reportPrivateUsage]
def test_a_waiting_turn_draws_the_pending_bubble_until_the_server_takes_it(
    client: AppHarness,  # noqa: F811
) -> None:
    app = client
    sending = app.page.evaluate("() => I18n.t('voiceMessageSending')")
    deliveries = _Deliveries(app, 202)
    _released_while_connecting(app)
    samples, kept = _kept_after_the_wait(app)
    waiting = [s for s in samples if not s["kept"]]
    assert max(cast("int", s["peers"]) for s in waiting) == 2, "the wait never crossed a replacement"
    assert all(s["pending"] == [sending] for s in waiting), waiting
    assert app.page.evaluate(_PENDING) == [sending], "the kept turn stopped reading sending"
    _named_and_delivered(app, deliveries, kept)
    app.page.wait_for_function(
        "() => document.querySelectorAll('[data-voice-pending]').length === 0", timeout=5000
    )


@n2._V62  # pyright: ignore[reportPrivateUsage]
def test_a_waiting_turn_keeps_one_pending_bubble_when_it_goes_out(
    client: AppHarness,  # noqa: F811
) -> None:
    app = client
    sending = app.page.evaluate("() => I18n.t('voiceMessageSending')")
    _released_while_connecting(app)
    waiting = app.page.evaluate(_PENDING)
    app.drive("connected")
    app.open_channel()
    app.receive(
        {
            "type": "session",
            "session_id": "named-by-the-channel",
            "turns": [],
            "resumed": False,
        }
    )
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some((m) => m.type === 'audio_turn' && m.phase === 'end')""",
        timeout=8000,
    )
    assert waiting == [sending]
    assert app.page.evaluate(_PENDING) == [sending]
