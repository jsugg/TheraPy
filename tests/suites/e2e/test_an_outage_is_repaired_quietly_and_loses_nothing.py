"""The voice connection or a voice process fails, and the app repairs it in silence.

Field 2026-12-22, Android Chrome. The voice process froze four seconds after a
message; the app's first new attempt was thrown away by its own twelve-second
clock, "That's on my side" appeared with "Try again" after one failed attempt, and
the message said "this one reached me, but I couldn't answer it" with a second
"Try again" while the server was already answering it. Nothing tried again after that.

The real server (`outage_server`) and its processes, a real browser and its real WebRTC. The person
speaks before, during and after each outage. Every text on screen is recorded on
every frame (`_FRAMES_JS`), not sampled at the end.

- `nothing_is_said`: no frame shows a banner, a turn notice, a toast or a "Try again"
  (offline, only the offline banner, which keeps its timing). Reddening value on the
  old code: the banner and both buttons.
- `everything_arrives_once_in_order`: each message is on screen once and answered once, in
  the order they were spoken. A reply names what it heard; two messages that waited
  together may share a bubble and a reply, as two said in a row do.
- `the_transcript_holds_still`: from the failure on, no frame loses a message, shows one
  twice, or puts one above another spoken before it.
"""

from __future__ import annotations

import base64
import json
import os
import re
import signal
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import Browser, BrowserType, Page, Playwright

from tests.suites.e2e.outage_server import OutageServer
from tests.suites.e2e.outage_speech import PHRASES
from therapy.accounts.catalog import Catalog

pytestmark = pytest.mark.e2e

_AUDIO: Final = Path(__file__).resolve().parents[2] / "data" / "audio"
_EVIDENCE: Final = os.environ.get("THERAPY_OUTAGE_EVIDENCE")
_ANSWERED_WITHIN_S: Final = 120.0

_MICROPHONE_JS: Final = """
(() => {
  let context = null;
  const open = () => {
    context ??= new AudioContext();
    const destination = context.createMediaStreamDestination();
    const hum = context.createGain();
    const keep = context.createConstantSource();
    hum.gain.value = 0.00005;
    keep.connect(hum).connect(destination);
    keep.start();
    return destination;
  };
  const live = new Set();
  window.__microphones = {asked: 0};
  // On the prototype: WebKit forgets what is set on the object itself.
  MediaDevices.prototype.getUserMedia = async () => {
    window.__microphones.asked += 1;
    const destination = open();
    live.add(destination);
    return destination.stream;
  };
  window.__say = async (encoded) => {
    await context.resume();
    const bytes = Uint8Array.from(atob(encoded), value => value.charCodeAt(0));
    const buffer = await context.decodeAudioData(bytes.buffer);
    const source = context.createBufferSource();
    source.buffer = buffer;
    for (const destination of live) source.connect(destination);
    source.start();
    await new Promise(resolve => { source.onended = resolve; });
  };
})();
"""

_FRAMES_JS: Final = """
(() => {
  const frames = window.__frames = [];
  let last = "";
  const shown = element => {
    if (!element || element.closest("[hidden]")) return false;
    const style = getComputedStyle(element);
    const box = element.getBoundingClientRect();
    return style.display !== "none" && style.visibility !== "hidden" && box.width > 1 && box.height > 1;
  };
  const words = element => {
    if (!shown(element)) return "";
    const texts = [];
    const walk = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const text = walk.currentNode.textContent.trim();
      if (text && shown(walk.currentNode.parentElement)) texts.push(text);
    }
    return texts.join(" | ");
  };
  const look = () => {
    requestAnimationFrame(look);
    const frame = {
      banner: words(document.getElementById("network-banner")),
      turn: words(document.querySelector(".turn-banner")),
      microphone: words(document.getElementById("microphone-notice")),
      toast: words(document.querySelector(".toast, #toast")),
      presence: document.getElementById("avatar-frame")?.dataset.presence ?? null,
      chat: [...document.querySelectorAll("#chat > *")].map(row => ({
        kind: row.classList.contains("user") ? "user" : row.classList.contains("assistant") ? "assistant" : row.className,
        text: words(row),
        dots: [...row.querySelectorAll(".voice-status-dots")].some(shown),
        buttons: [...row.querySelectorAll("button")].filter(b => shown(b) && b.textContent.trim()).map(b => b.textContent.trim()),
      })),
    };
    const key = JSON.stringify(frame);
    if (key === last) return;
    last = key;
    frames.push({at: Date.now(), ...frame});
  };
  requestAnimationFrame(look);
})();
"""


def _named(text: str) -> list[str]:
    """The phrases a row holds, whole, in its order."""
    held = {name: text.index(words) for name, (_, words, _) in PHRASES.items() if words in text}
    return sorted(held, key=lambda name: held[name])


class _Conversation:
    """One person's page, and everything it showed."""

    def __init__(
        self, page: Page, server: OutageServer, *, invited_as: str | None = None, spoken_replies: bool = False,
    ) -> None:
        self.page = page
        self.server = server
        self.console: list[str] = []
        self.failed_at = 0.0
        self.started = time.time()
        page.on("console", lambda message: self._note(message.text))
        page.add_init_script(_MICROPHONE_JS)
        page.add_init_script(_FRAMES_JS)
        if invited_as is None:
            page.goto(f"{server.url}/", wait_until="commit")
        else:
            self._accept_an_invitation(invited_as)
        page.wait_for_function(
            "() => typeof startConversation === 'function' && captureRuntime?.hydrated", timeout=90_000,
        )
        if invited_as is not None:
            return
        if not spoken_replies:
            page.locator("#speaker").click()
        page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:session-new'))")
        self.wait_connected(60)

    def _accept_an_invitation(self, name: str) -> None:
        page = self.page
        invitation, _ = Catalog(self.server.data / "data").create_invitation(ttl_seconds=3600)
        # `localhost`, where the browser keeps the sign-in cookie without TLS.
        page.goto(f"http://localhost:{self.server.port}/signin.html#invite={invitation}")
        page.locator("#email").fill(f"{name}@example.test")
        for field in ("#password", "#confirm"):
            page.locator(field).fill("a synthetic passphrase")
        page.locator("#submit").click()
        # The name and the birthday are asked before a lock is offered.
        about = page.locator("#profile-ask .profile-form")
        about.locator("[name=name]").fill(name, timeout=60_000)
        about.locator("[name=day]").fill("17")
        about.locator("[name=month]").select_option("5")
        about.locator("[name=year]").fill("1990")
        about.locator("[type=submit]").click()
        page.locator("#therapy-lock-offer-later").click(timeout=60_000)

    def _note(self, text: str) -> None:
        self.console.append(f"{time.time() - self.started:7.2f} {text[:240]}")

    def tick(self, milliseconds: int = 200) -> None:
        self.page.wait_for_timeout(milliseconds)

    def wait_connected(self, within_s: float) -> None:
        self.page.wait_for_function(
            "() => Transport.state === 'connected' && channel?.readyState === 'open' && !Reconnect.recovering",
            timeout=within_s * 1000,
        )

    def connected(self) -> bool:
        return cast(bool, self.page.evaluate("() => Transport.state === 'connected'"))

    def say(self, phrase: str) -> None:
        """Press the microphone, say one phrase, let go."""
        box = self.page.locator("#mic").bounding_box()
        assert box is not None
        self.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        self.page.mouse.down()
        self.page.wait_for_function("() => Turn.state === 'capturing' && micTrack?.readyState === 'live'", timeout=20_000)
        self.tick(300)
        encoded = base64.b64encode((_AUDIO / PHRASES[phrase][0]).read_bytes()).decode()
        self.page.evaluate("(encoded) => window.__say(encoded)", encoded)
        self.tick(400)
        self.page.mouse.up()

    def rows(self) -> list[tuple[str, str]]:
        return [
            (row[0], row[1]) for row in cast("list[list[str]]", self.page.evaluate(
                """() => [...document.querySelectorAll('#chat > .msg')].map(row => [
                    row.classList.contains('user') ? 'user' : 'assistant', row.textContent])"""
            ))
        ]

    def wait_answered(self, phrase: str) -> None:
        deadline = time.monotonic() + _ANSWERED_WITHIN_S
        while not any(kind == "assistant" and phrase in _named(text) for kind, text in self.rows()):
            assert time.monotonic() < deadline, (
                f"{phrase!r} was never answered: {self.rows()}\n" + "\n".join(self.console[-60:])
            )
            self.tick()

    def frames(self) -> list[dict[str, Any]]:
        return cast("list[dict[str, Any]]", self.page.evaluate("() => window.__frames"))

    def keep(self, name: str) -> None:
        if not _EVIDENCE:
            return
        folder = Path(_EVIDENCE)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.frames.json").write_text(json.dumps(self.frames(), ensure_ascii=False, indent=1))
        (folder / f"{name}.console.txt").write_text("\n".join(self.console))
        (folder / f"{name}.server.log").write_bytes(self.server.log.read_bytes())
        self.page.screenshot(path=str(folder / f"{name}.png"))


def _launch(kind: BrowserType) -> Browser:
    if kind.name == "chromium":
        return kind.launch(args=[
            "--autoplay-policy=no-user-gesture-required", "--disable-dev-shm-usage",
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        ])
    if kind.name == "firefox":
        return kind.launch(firefox_user_prefs={
            "media.navigator.streams.fake": True, "media.navigator.permission.disabled": True,
            "media.autoplay.default": 0, "media.autoplay.blocking_policy": 0,
            "media.peerconnection.ice.loopback": True,
        })
    return kind.launch()


@pytest.fixture
def server() -> Iterator[OutageServer]:
    running = OutageServer()
    try:
        running.start()
        yield running
    finally:
        running.close()


@pytest.fixture
def conversation(
    playwright: Playwright, server: OutageServer, request: pytest.FixtureRequest
) -> Iterator[_Conversation]:
    kind = cast(BrowserType, getattr(playwright, os.environ.get("THERAPY_OUTAGE_BROWSER", "chromium")))
    browser = _launch(kind)
    context = browser.new_context(
        viewport={"width": 390, "height": 844},
        permissions=["microphone"] if kind.name == "chromium" else [],
    )
    try:
        held = _Conversation(context.new_page(), server)
        yield held
        node = cast(pytest.Item, request.node)  # pyright: ignore[reportUnknownMemberType]
        case = re.search(r"\[(.+)\]", node.name)
        held.keep(case.group(1) if case else "network")
    finally:
        context.close()
        browser.close()


def _said_by_the_app(conversation: _Conversation, *, offline: bool = False) -> list[dict[str, object]]:
    """Every frame since the failure that told the person something about it."""
    told: list[dict[str, object]] = []
    for frame in conversation.frames():
        if frame["at"] < conversation.failed_at * 1000:
            continue
        buttons = [button for row in frame["chat"] for button in row["buttons"]]
        banner = frame["banner"]
        if offline and "offline" in banner.lower():
            banner = ""
        notices = {
            name: value for name, value in (
                ("banner", banner), ("turn", frame["turn"] if frame["turn"] != "Starting microphone…" else ""),
                ("microphone", frame["microphone"]),
                ("toast", frame["toast"]), ("buttons", buttons),
                ("words", [row["text"] for row in frame["chat"] if row["text"].startswith("Voice message")]),
            ) if value
        }
        if notices:
            told.append({"at": frame["at"], **notices})
    return told


def _transcript_faults(conversation: _Conversation, phrases: list[str]) -> list[str]:
    faults: list[str] = []
    most = 0
    before: list[tuple[str, str]] = []
    for frame in conversation.frames():
        if frame["at"] < conversation.failed_at * 1000:
            continue
        at = frame["at"] / 1000 - conversation.failed_at
        # A message is its words, or dots until they come.
        mine: list[str] = []
        for row in frame["chat"]:
            if row["kind"] == "user":
                mine += _named(row["text"]) or ["..."]
        known = [name for name in mine if name != "..."]
        if len(mine) < most:
            faults.append(f"{at:.1f} s: {most} messages became {len(mine)}")
        most = max(most, len(mine))
        order = [(row["kind"], name) for row in frame["chat"] for name in _named(row["text"])]
        if [row for row in before if row in order] != [row for row in order if row in before]:
            faults.append(f"{at:.1f} s: {before} moved to {order}")
        before = order
        if len(set(known)) != len(known):
            faults.append(f"{at:.1f} s: shown twice: {known}")
        if known != sorted(known, key=phrases.index) or ("before" in phrases and mine[:1] == ["..."]):
            faults.append(f"{at:.1f} s: out of order: {mine}")
    return faults


def _judge(
    conversation: _Conversation, phrases: list[str], *, offline: bool = False, answered_as: list[str] | None = None,
) -> None:
    conversation.tick(1500)
    told = _said_by_the_app(conversation, offline=offline)
    assert not told, f"the app spoke of a failure it repaired by itself: {told[:4]}"
    faults = _transcript_faults(conversation, phrases)
    assert not faults, f"the transcript moved under the person: {faults[:6]}"
    rows = conversation.rows()
    said = [name for kind, text in rows if kind == "user" for name in _named(text)]
    answered = [name for kind, text in rows if kind == "assistant" for name in _named(text)]
    assert said == phrases, f"spoken {phrases}, on screen {rows}"
    assert answered in (phrases, answered_as), f"spoken {phrases}, answered {rows}"


def _speak_before(conversation: _Conversation) -> None:
    conversation.say("before")
    conversation.wait_answered("before")
    conversation.failed_at = time.time()


def _finish(conversation: _Conversation, during: list[str]) -> None:
    conversation.wait_connected(90)
    conversation.say("after")
    for phrase in [*during, "after"]:
        conversation.wait_answered(phrase)


@pytest.mark.parametrize("how", ["killed", "frozen"])
def test_a_voice_process_that_dies_or_freezes_is_replaced_without_a_word(
    conversation: _Conversation, server: OutageServer, how: str
) -> None:
    _speak_before(conversation)
    os.kill(
        server.worker_of_the_conversation(), signal.SIGKILL if how == "killed" else signal.SIGSTOP
    )
    conversation.tick(500)
    conversation.say("during")
    _finish(conversation, ["during"])
    _judge(conversation, ["before", "during", "after"])


@pytest.mark.parametrize("fails_s", [5, 45])
@pytest.mark.parametrize("part", ["model", "hearing", "speaking"])
def test_a_part_that_fails_for_a_while_is_waited_for_without_a_word(
    conversation: _Conversation, server: OutageServer, part: str, fails_s: int
) -> None:
    """The connection holds and what answers behind it does not: the message waits in its dots.

    A message that has to be heard again may be answered after the next one, never out of place."""
    _speak_before(conversation)
    server.fail(part, True)
    conversation.tick(500)
    conversation.say("during")
    failing_since = time.monotonic()
    while time.monotonic() - failing_since < fails_s:
        conversation.tick(200)
    server.fail(part, False)
    _finish(conversation, ["during"])
    _judge(
        conversation, ["before", "during", "after"],
        answered_as=["before", "after", "during"] if part == "hearing" else None,
    )


@pytest.mark.parametrize("away_s", [10, 30, 90])
def test_a_server_that_goes_away_and_comes_back_is_rejoined_without_a_word(
    conversation: _Conversation, server: OutageServer, away_s: int
) -> None:
    _speak_before(conversation)
    server.stop()
    gone = time.monotonic()
    conversation.tick(500)
    conversation.say("during")
    during = ["during"]
    if away_s > 10:
        while time.monotonic() - gone < away_s - 8:
            conversation.tick(500)
        conversation.say("later")
        during.append("later")
    while time.monotonic() - gone < away_s:
        conversation.tick(100)
    server.start(ready=False)
    _finish(conversation, during)
    _judge(conversation, ["before", *during, "after"])


def test_a_server_that_stays_away_is_told_once_and_the_text_leaves_when_it_is_back(
    conversation: _Conversation, server: OutageServer
) -> None:
    """The app speaks when it gives up: the server had the time for one whole repair of itself,
    and an attempt begun after that failed too. Then it comes back by itself all the same.

    Mutations: tell on a count of tries -> RED, too soon; stop trying once told -> RED."""
    _speak_before(conversation)
    server.stop()
    conversation.tick(500)
    conversation.say("during")
    repair_s = conversation.page.evaluate("() => Reconnect.SERVER_REPAIR_MS") / 1000
    banner = conversation.page.locator("#network-banner")
    while not banner.is_visible():
        assert time.time() - conversation.failed_at < repair_s + 40, "the app never said that it gave up"
        conversation.tick(500)
    told_after = time.time() - conversation.failed_at
    assert told_after >= repair_s, f"told after {told_after:.0f} s"
    conversation.tick(20_000)
    assert banner.is_visible()

    server.start(ready=False)
    _finish(conversation, ["during"])
    assert not banner.is_visible(), "the outage was over and the text stayed"
    conversation.tick(1500)
    told = _said_by_the_app(conversation)
    assert all(set(frame) == {"at", "banner"} for frame in told), f"more than the banner spoke: {told[:4]}"
    faults = _transcript_faults(conversation, ["before", "during", "after"])
    assert not faults, f"the transcript moved under the person: {faults[:6]}"


def test_a_network_that_goes_and_comes_back_is_followed_at_once(
    conversation: _Conversation, server: OutageServer, client_offline: Callable[[bool], None]
) -> None:
    _speak_before(conversation)
    client_offline(True)
    conversation.tick(12_000)
    client_offline(False)
    back = time.monotonic()
    conversation.wait_connected(20)
    assert time.monotonic() - back < 8, "the network came back and the app was slow to notice"
    _finish(conversation, [])
    _judge(conversation, ["before", "after"], offline=True)


def test_a_person_past_the_last_place_is_answered_and_takes_the_place_that_comes_free(
    playwright: Playwright
) -> None:
    """One conversation place, two people. The second one's message is answered by the server
    all the same, so nothing on their screen may call it a failure, and once the first person
    leaves, their page takes the place by itself.

    Window: from the first word to past the time the page gives the server to repair itself.
    Mutation: count a full house as a failed try -> RED, the outage banner.
    """
    server = OutageServer(workers=1, extra_env={"THERAPY_AUTH": "required"})
    browser = _launch(playwright.chromium)
    people: list[_Conversation] = []
    try:
        server.start()
        people = [
            _Conversation(
                browser.new_context(viewport={"width": 390, "height": 844}, permissions=["microphone"]).new_page(),
                server, invited_as=name,
            ) for name in ("first", "second")
        ]
        first, second = people
        first.say("before")
        first.wait_answered("before")

        second.failed_at = time.time()
        second.say("during")
        second.wait_answered("during")
        opened = second.page.evaluate("() => openSessionId")
        while time.time() - second.failed_at < 240:
            second.tick(500)
        assert not second.connected(), "there was a second place after all"

        first.page.evaluate("() => disconnectVoice()")
        first.page.context.close()
        second.wait_connected(20)
        second.say("after")
        second.wait_answered("after")
        assert second.page.evaluate("() => openSessionId") == opened, "the next message went into another conversation"
        _judge(second, ["during", "after"])
    finally:
        if people:
            people[-1].keep("full-house")
        browser.close()
        server.close()


def test_a_person_who_gave_the_place_back_returns_to_a_full_house_in_the_same_conversation(
    playwright: Playwright
) -> None:
    """They had talked, their page gave the place back, and somebody else has it now.

    Measured 2026-12-23: the new message stood above the older ones for 14 s, and the reply
    was on the server long before the page looked for it, 25 s after the message.
    Mutation: read the whole conversation again once the server has the message -> RED.
    """
    server = OutageServer(workers=1, extra_env={"THERAPY_AUTH": "required"})
    browser = _launch(playwright.chromium)
    people: list[_Conversation] = []
    try:
        server.start()
        people = [
            _Conversation(
                browser.new_context(viewport={"width": 390, "height": 844}, permissions=["microphone"]).new_page(),
                server, invited_as=name,
            ) for name in ("other", "returning")
        ]
        other, returning = people
        returning.say("before")
        returning.wait_answered("before")
        opened = returning.page.evaluate("() => openSessionId")
        returning.page.evaluate("() => disconnectConversation(false, {notifyServer: true})")
        other.say("before")
        other.wait_connected(60)
        other.wait_answered("before")

        returning.failed_at = time.time()
        returning.say("during")
        let_go = time.time()
        returning.wait_answered("during")
        waited = time.time() - let_go
        assert not returning.connected(), "there was a second place after all"
        assert returning.page.evaluate("() => openSessionId") == opened
        _judge(returning, ["before", "during"])
        assert waited < 15, f"answered on the screen only after {waited:.1f} s"
    finally:
        if people:
            people[-1].keep("returned-to-a-full-house")
        browser.close()
        server.close()


@pytest.fixture
def client_offline(conversation: _Conversation) -> Callable[[bool], None]:
    """The phone's network, as the browser reports it and as WebRTC meets it.

    `set_offline` leaves UDP alone, so the peer is closed with it, as a phone that
    lost its network ends up.
    """
    def switch(offline: bool) -> None:
        conversation.page.context.set_offline(offline)
        if offline:
            conversation.page.evaluate("() => pc?.close()")
            conversation.page.evaluate("() => pc?.onconnectionstatechange?.()")
    return switch
