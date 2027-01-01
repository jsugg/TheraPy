"""A turn the server accepted is never drawn as not delivered, on a channel as slow as the phone's.

Field, 2026-12-09, Android Chrome: the data channel drained 21-32 KB/s. The page armed its
ten-second ack deadline when `end` was queued, re-sent every turn of 7 s or more behind itself,
and drew "this one never reached me" for turns the server had accepted. The same phone POSTed a
1 MB turn in 1.9 s.

Here the fake channel drains at 25 KB/s and answers as the server does. `post`: the server offers
POST /api/sessions/{id}/voice-turns/{turn_id} (`voice_turn_upload_v1`) and takes the audio there.
`unstored`: it offers the route but refuses a conversation it has not stored yet, so the turn rides
the slow channel. `legacy`: an older server that does not offer the route.
Both capture producers, hold-to-talk and hands-free, 3, 10 and 35 s turns, on the running clock;
Chromium by default, Firefox with THERAPY_TYPE_NOMIC_BROWSER=firefox.
"""

from __future__ import annotations

from base64 import b64decode
from os import getenv
from typing import cast
from urllib.parse import parse_qs, urlparse

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    WAIT_MS,
    go_live,
    hold,
    open_ramp_microphone,
    release,
)
from tests.suites.dom.test_typed_chat_without_microphone import (  # noqa: F401
    dom_browser,  # pyright: ignore[reportUnusedImport]  # Firefox with THERAPY_TYPE_NOMIC_BROWSER=firefox
)
from tests.suites.dom.test_v62_cover_ends_dock_gestures import press

pytestmark = [pytest.mark.dom, pytest.mark.realtime_audio]

FIREFOX = getenv("THERAPY_TYPE_NOMIC_BROWSER") == "firefox"

_DRAIN = 25_000
_SESSION = "test-session"

_WATCH = """() => {
  window.__notDelivered = [];
  window.__failedStates = [];
  const words = I18n.t('voiceMessageNotDelivered');
  const look = () => {
    for (const bubble of document.querySelectorAll('[data-voice-undelivered="true"]')) {
      window.__notDelivered.push({id: bubble.dataset.clientTurnId, text: bubble.textContent});
    }
    if (document.body.textContent.includes(words)) window.__notDelivered.push({text: words});
  };
  new MutationObserver(look).observe(document.body, {subtree: true, childList: true, characterData: true,
    attributes: true});
  Turn.subscribe((state, reason) => { if (state === 'failed') window.__failedStates.push(reason); });
}"""

_SPEAK = """async (seconds) => {
  const mic = window.__rampMic;
  await mic.context.resume();
  const voice = mic.context.createOscillator();
  const volume = mic.context.createGain();
  voice.frequency.value = 440;
  volume.gain.value = 0.35;
  voice.connect(volume).connect(mic.destination);
  voice.start();
  await new Promise((resolve) => setTimeout(resolve, seconds * 1000));
  voice.stop();
}"""


class _Server:
    """The POST route, answered as app.py answers it for a conversation it already stores."""

    def __init__(self, app: AppHarness, *, takes_posts: bool, hang: bool = False) -> None:
        self.posts: list[tuple[str, int]] = []
        self.held: list[Route] = []
        self._takes_posts = takes_posts
        self._hang = hang
        app.page.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        url = urlparse(request.url)
        turn_id = url.path.rsplit("/", 1)[-1]
        live = parse_qs(url.query).get("existing") == ["1"]
        if self._hang:
            self.posts.append((turn_id, len(request.post_data_buffer or b"") // 2))
            self.held.append(route)
            return
        if self._takes_posts and live:
            self.posts.append((turn_id, len(request.post_data_buffer or b"") // 2))
            route.fulfill(status=202, content_type="application/json",
                body=f'{{"status": "accepted", "session_id": "{_SESSION}"}}')
            return
        route.fulfill(status=404, content_type="application/json",
            body='{"detail": "Conversation not stored yet"}')


def _hands_free(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:hands-free", { detail: { enabled: true } }))"""
    )
    app.page.wait_for_function("() => !pushToTalk && !!captureGraph?.source", timeout=WAIT_MS)
    app.page.wait_for_timeout(1000)


def _speak_one_turn(app: AppHarness, mode: str, seconds: int) -> None:
    # Firefox's dock takes a hold from the pointer, as the owner gives it, not from the event.
    pointer = mode == "hold" and FIREFOX
    if pointer:
        press(app.page)
    elif mode == "hold":
        hold(app)
    if mode == "hold":
        app.page.wait_for_function(
            "() => window.__rtc.channel().sent.some((m) => JSON.parse(m).phase === 'begin')",
            timeout=WAIT_MS,
        )
    app.page.evaluate(_SPEAK, seconds)
    if pointer:
        app.page.mouse.up()
    elif mode == "hold":
        release(app)


def _settled(app: AppHarness, server: _Server, timeout_s: int) -> str:
    """Wait until the page has let go of the turn, and say which turn it was."""
    app.page.wait_for_function(
        """() => window.__audioServer.received.some((m) => m.phase === 'begin')""", timeout=WAIT_MS * 2,
    )
    turn_id = cast(str, app.page.evaluate(
        "() => window.__audioServer.received.find((m) => m.phase === 'begin').id"))
    app.page.wait_for_function(
        "(id) => serverHeldAudioTurns.has(id) && !audioTurnOutbox.has(id)",
        arg=turn_id,
        timeout=timeout_s * 1000,
    )
    return turn_id


_CASES = [
    pytest.param(transport, mode, seconds, id=f"{transport}-{mode}-{seconds}s")
    for transport, modes, lengths in (
        ("post", ("hold", "hands-free"), (3, 10, 35)),
        ("unstored", ("hold",), (10, 35)),
        ("unstored", ("hands-free",), (10,)),
        ("legacy", ("hold", "hands-free"), (10, 35)),
    )
    for mode in modes
    for seconds in lengths
]


def _connect(app: AppHarness, kind: str, *, offers_posts: bool) -> None:
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    app.page.evaluate("(rate) => window.__rtc.serveAudioTurns({bytesPerSecond: rate})", _DRAIN)
    if offers_posts:
        app.receive({"type": "session", "session_id": _SESSION, "turns": [], "resumed": False,
            "voice_intakes": [], "capabilities": ["voice_turn_upload_v1"]})


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize(("transport", "mode", "seconds"), _CASES)
def test_a_turn_the_server_accepted_is_never_drawn_as_not_delivered(
    app: AppHarness, kind: str, transport: str, mode: str, seconds: int
) -> None:
    server = _Server(app, takes_posts=transport == "post")
    _connect(app, kind, offers_posts=transport != "legacy")
    app.page.evaluate(_WATCH)
    if mode == "hands-free":
        _hands_free(app)
    _speak_one_turn(app, mode, seconds)
    # The slowest case drains a 35 s train in about a minute; the product's longest deadline after
    # that is its 25 s budget, so a false notice would have shown by then.
    turn_id = _settled(app, server, timeout_s=seconds * 2 + 60)
    app.page.wait_for_timeout(1500)

    trains = cast("dict[str, list[int]]", app.page.evaluate("() => window.__audioServer.trains"))
    # Counted where they leave, not where they land: a second train still in the buffer is a copy.
    on_wire = sum(
        1
        for message in app.sent_on_every_peer()
        if message.get("turn_id") == turn_id and message.get("phase") == "chunk" and message.get("seq") == 1
    )
    copies = on_wire + sum(1 for posted, _ in server.posts if posted == turn_id)
    samples = trains.get(turn_id, []) + [n for posted, n in server.posts if posted == turn_id]
    evidence = {
        "turn": turn_id,
        "trains": trains,
        "posts": server.posts,
        "trains_on_wire": on_wire,
        "not_delivered": app.page.evaluate("() => window.__notDelivered"),
        "failed": app.page.evaluate("() => window.__failedStates"),
        "turn_state": app.page.evaluate("() => [Turn.state, Turn.reason]"),
    }
    print(f"SLOW_CHANNEL {kind} {transport} {mode} {seconds}s {evidence}", flush=True)
    assert evidence["not_delivered"] == [], evidence
    assert evidence["failed"] == [], evidence
    assert copies == 1, f"the server received {copies} copies of the turn: {evidence}"
    if transport == "post":
        assert on_wire == 0, f"audio went over the channel as well: {evidence}"
    # Roughly the length spoken (hands-free adds its look-back and trailing silence).
    assert seconds * 16_000 * 0.9 <= samples[0] <= (seconds + 4) * 16_000, evidence


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_hide_while_the_post_is_in_flight_sends_the_turn_whole_on_the_channel(
    app: AppHarness, kind: str
) -> None:
    """A page going away may never finish its post: the released turn goes on the still-open channel
    at the hide, whole. The post answering afterwards changes nothing the owner sees."""
    server = _Server(app, takes_posts=True, hang=True)
    _connect(app, kind, offers_posts=True)
    _speak_one_turn(app, "hold", 3)
    for _ in range(50):
        if server.posts:
            break
        app.page.wait_for_timeout(100)
    assert len(server.posts) == 1, server.posts
    turn_id, posted_samples = server.posts[0]
    assert not [m for m in app.sent_on_every_peer() if m.get("phase") == "chunk"], "sent before the hide"
    # A benign tab switch keeps the live POST running; leaving the page (pagehide)
    # falls back immediately to the still-open DataChannel so the turn is never lost.
    app.page.evaluate("""() => {
        Object.defineProperty(document, "hidden", {configurable: true, value: true});
        Object.defineProperty(document, "visibilityState", {configurable: true, value: "hidden"});
        document.dispatchEvent(new Event("visibilitychange"));
    }""")
    assert not [m for m in app.sent_on_every_peer() if m.get("phase") == "chunk"], "aborted live post on benign tab switch"
    app.page.evaluate("""() => {
        window.dispatchEvent(new PageTransitionEvent("pagehide"));
    }""")
    on_wire = [m for m in app.sent_on_every_peer() if m.get("type") == "audio_turn" and m.get("turn_id") == turn_id]
    chunks = [m for m in on_wire if m.get("phase") == "chunk"]
    sent = sum(len(b64decode(cast(str, m["pcm"]))) // 2 for m in chunks)
    for route in server.held:
        route.fulfill(status=202, content_type="application/json",
            body=f'{{"status": "accepted", "session_id": "{_SESSION}"}}')
    server.held.clear()
    app.page.wait_for_timeout(500)
    trains = sum(1 for m in app.sent_on_every_peer() if m.get("turn_id") == turn_id
        and m.get("phase") == "chunk" and m.get("seq") == 1)
    print(f"HIDE_WHILE_POSTING {kind} sent={sent} posted={posted_samples} trains={trains}", flush=True)
    assert sent == posted_samples, (sent, posted_samples)
    assert [m["phase"] for m in on_wire if m.get("phase") != "chunk"] == ["begin", "end"]
    assert trains == 1
