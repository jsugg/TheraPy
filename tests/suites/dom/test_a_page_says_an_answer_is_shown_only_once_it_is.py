"""A page says an answer is shown only once it is (C2 §7 items 3-4, R30 H, U5).

Main sends a page that declared `answer_shown` an `answer_landed` for each answer its
conversation lands, and pushes the answer unless the page acks it within T_show. So
an ack is a claim about the screen: the landing's stored reply drawn in the
conversation the page shows, with the page in view, said on the channel the landing
came on. These drive the shipped client against a peer the test plays, and read what
it puts on the wire (`AppHarness.sent`) and on the screen.

U5 (spec §10): the page can render, then ack, an answer it never streamed. That is
`test_an_answer_the_page_never_streamed_is_read_drawn_then_acked`.

R34 (c): a landing another conversation of the session made (`cross_slot`) was never
streamed by this page, so in focus mode, where the transcript is covered by the
voice-first view, it is perceivable only once heard: the page plays it and acks once
playback has started.
"""

from __future__ import annotations

import io
import math
import struct
import wave
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import cast
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Request, Route, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

_SESSION = "test-session"
_LANDING = "boot:incarnation:7:1"
_REPLY_ID = 41


def _landing(
    *, session: str = _SESSION, replies: tuple[int, ...] = (_REPLY_ID,)
) -> dict[str, object]:
    return {
        "type": "answer_landed",
        "landing_id": _LANDING,
        "session_id": session,
        "client_turn_ids": ["turn-u"],
        "assistant_turn_ids": list(replies),
    }


def _live(app: AppHarness) -> None:
    """A conversation whose channel is open, as a live peer's is."""
    app.start_conversation()
    app.await_connection_attempt()
    app.open_channel()


def _streamed_reply(app: AppHarness) -> None:
    """The reply's words, as the live channel carries them once it is stored."""
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "language": "en",
            "text": "Here is my answer.",
            "id": _REPLY_ID,
            "session_id": _SESSION,
        }
    )


def _decided(app: AppHarness, landing_id: str, outcome: str) -> str:
    """The client's own line saying what it made of a landing: the end of its handling."""
    return f"[landing] {landing_id} {outcome}"


def _receive_until(app: AppHarness, message: dict[str, object], line: str) -> None:
    """Deliver `message`, and return once the client says it has decided about it."""
    with app.page.expect_console_message(lambda m: m.text == line, timeout=5000):
        app.receive(message)


def _acks(app: AppHarness) -> list[dict[str, object]]:
    return [message for message in app.sent() if message.get("type") == "answer_shown"]


def _drawn(app: AppHarness, reply_id: int = _REPLY_ID) -> int:
    return app.page.evaluate(
        """(id) => [...document.querySelectorAll('.msg.assistant')].filter(
            (m) => m.dataset.turnId === String(id) && m.dataset.sessionId === 'test-session'
        ).length""",
        reply_id,
    )


def _sessions_read(app: AppHarness) -> list[str]:
    read: list[str] = []

    def noted(request: Request) -> None:
        if urlsplit(request.url).path.startswith("/api/sessions/"):
            read.append(request.url)

    app.page.on("request", noted)
    return read


def _out_of_view_unannounced(app: AppHarness) -> None:
    """Hidden as a frozen renderer is: the page is not in view, and was never told."""
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, value: true});
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "hidden",
            });
        }"""
    )


def _back_in_view(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, value: false});
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "visible",
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }"""
    )


def test_every_offer_says_the_page_acks_what_it_shows(app: AppHarness) -> None:
    """§7 item 3. Mutation: drop `answer_shown=1` -> RED."""
    _live(app)

    queries = [parse_qs(urlsplit(url).query) for url in app.offers]
    print(f"[offer-query] {queries}")
    assert queries, "the page never offered"
    assert all(query.get("answer_shown") == ["1"] for query in queries)
    assert all("client_id" in query and "seq" in query for query in queries)


def test_an_answer_streamed_and_on_screen_is_acked_at_once(app: AppHarness) -> None:
    """§7 item 4: a drawn answer without any durable intake needs no read.
    Mutation: never ack -> RED."""
    read = _sessions_read(app)
    _live(app)
    _streamed_reply(app)
    _receive_until(app, {**_landing(), "client_turn_ids": []}, _decided(app, _LANDING, "shown"))

    print(f"[streamed] acks={_acks(app)} read={read}")
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}]
    assert read == [], "a reply already on screen was read again"


def test_an_answer_the_page_never_streamed_is_read_drawn_then_acked(
    app: AppHarness,
) -> None:
    """U5: the answer is not in the live chat, so the page reads its conversation and
    draws the reply before it acks. The ack follows the drawing: the positive witness
    is the reply on screen. Mutation: ack without drawing -> no reply on screen, or ack
    before it -> RED."""
    app.api[f"/api/sessions/{_SESSION}"] = {
        "session": {"id": _SESSION, "title": "", "persona": None},
        "turns": [
            {
                "id": _REPLY_ID,
                "session_id": _SESSION,
                "role": "assistant",
                "modality": "voice",
                "language": "en",
                "text": "An answer that landed while I looked away.",
                "has_audio": False,
            }
        ],
        "voice_intakes": [],
    }
    read = _sessions_read(app)
    _live(app)
    assert _drawn(app) == 0

    _receive_until(app, _landing(), _decided(app, _LANDING, "shown"))

    print(f"[unstreamed] drawn={_drawn(app)} acks={_acks(app)} read={read}")
    assert _drawn(app) == 1, "the page acked an answer it never drew"
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}]
    assert len(read) == 1


def test_a_page_out_of_view_acks_nothing_until_it_is_back(app: AppHarness) -> None:
    """R30 H: drawn is not seen. A page whose renderer never said it was hidden still
    is, so the ack waits for the page to come back, and then goes once. Mutation: ack
    while hidden -> RED."""
    _live(app)
    _streamed_reply(app)
    _out_of_view_unannounced(app)
    _receive_until(app, _landing(), _decided(app, _LANDING, "out of view"))
    hidden_acks = _acks(app)

    line = _decided(app, _LANDING, "shown")
    with app.page.expect_console_message(lambda m: m.text == line, timeout=5000):
        _back_in_view(app)

    print(f"[out-of-view] while_hidden={hidden_acks} after={_acks(app)}")
    assert hidden_acks == [], "a hidden page acked an answer nobody could see"
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}]


@dataclass(frozen=True, slots=True)
class _Cover:
    """A surface of the app that stands between the person and the transcript."""

    name: str
    open: Callable[[AppHarness], None]
    close: Callable[[AppHarness], None]


def _open_memory(app: AppHarness) -> None:
    app.page.evaluate("() => setWorkspaceVisible(true)")
    expect(app.page.locator("#chat")).to_be_hidden()


def _close_memory(app: AppHarness) -> None:
    app.page.locator("#model-close").click()


def _open_sessions(app: AppHarness) -> None:
    app.page.locator("#history").click()
    expect(app.page.locator("#sessions-panel")).to_be_visible()


def _close_sessions(app: AppHarness) -> None:
    app.page.locator("#sessions-close").click()


def _open_focus(app: AppHarness) -> None:
    # The element's own click, not the pointer's: a live portrait pulses, and is
    # never stable to click.
    app.page.evaluate("() => document.getElementById('avatar-frame').click()")
    expect(app.page.locator("#focus-mode")).to_be_visible()


def _open_sheet(app: AppHarness) -> None:
    app.page.locator("#more").click()
    expect(app.page.locator(".sheet.show")).to_be_visible()


def _close_sheet(app: AppHarness) -> None:
    app.page.locator(".sheet.show button.opt.ghost").click()


def _open_modal(app: AppHarness) -> None:
    # As a research preview opens it, over the live conversation once Memory closed.
    app.page.evaluate("() => document.getElementById('model-detail').showModal()")
    expect(app.page.locator("#model-detail")).to_be_visible()


def _close_modal(app: AppHarness) -> None:
    app.page.locator("#model-detail .dialog-close").click()


_COVERS = (
    _Cover("memory", _open_memory, _close_memory),
    _Cover("sessions", _open_sessions, _close_sessions),
    _Cover("sheet", _open_sheet, _close_sheet),
    _Cover("modal", _open_modal, _close_modal),
)


def _decision(app: AppHarness, message: dict[str, object]) -> str:
    """Deliver a landing, and return what the client said it made of it."""
    prefix = f"[landing] {message['landing_id']} "
    with app.page.expect_console_message(
        lambda m: m.text.startswith(prefix), timeout=5000
    ) as said:
        app.receive(message)
    return said.value.text.removeprefix(prefix)


@pytest.mark.parametrize("cover", _COVERS, ids=lambda cover: cover.name)
def test_a_transcript_covered_acks_nothing_until_it_is_uncovered(
    app: AppHarness, cover: _Cover
) -> None:
    """R30 H, R32: an answer drawn behind Memory, the Sessions panel, a sheet or a modal
    dialog is not seen, whatever the page's visibility says. The ack waits for the transcript
    to be shown again, then goes once: that ack is the positive witness that the page
    went on handling the landing. Mutation: drop the displayed check -> an ack while
    covered -> RED."""
    _live(app)
    _streamed_reply(app)
    cover.open(app)
    decided = _decision(app, _landing())
    covered_acks = _acks(app)
    print(f"[covered] cover={cover.name} decided={decided!r} acks={covered_acks}")
    assert covered_acks == [], f"the page acked an answer behind {cover.name}"
    assert decided == "transcript covered"

    line = _decided(app, _LANDING, "shown")
    with app.page.expect_console_message(lambda m: m.text == line, timeout=5000):
        cover.close(app)

    print(f"[uncovered] cover={cover.name} acks={_acks(app)}")
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}]


def test_an_answer_landing_in_focus_mode_is_acked_at_once(app: AppHarness) -> None:
    """Focus mode is the live conversation's voice-first overlay, where the answer is
    heard: it covers nothing the person is away from (AC-8b pushes a backgrounded
    page). A drawn answer landing there is acked at once, with no wait. Mutation:
    count focus mode as a cover -> no ack, the landing waits -> RED."""
    _live(app)
    _streamed_reply(app)
    _open_focus(app)
    _watch_playback_and_decisions(app)
    decided = _decision(app, _landing())
    playing = cast("list[str]", app.page.evaluate("() => window.__playing"))

    print(f"[focus] decided={decided!r} acks={_acks(app)} playing={playing}")
    assert decided == "shown", "a landing in focus mode was held back"
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}]
    assert playing == [], "the page replayed the answer it had already streamed"


def test_another_conversations_answer_is_never_acked(app: AppHarness) -> None:
    """R30 H: the view's identity is part of the proof. An answer of a conversation
    this page is not showing is neither read nor acked; one of this page's, after it,
    is: the positive witness that the channel carried both. Mutation: ack whatever
    lands -> RED."""
    read = _sessions_read(app)
    _live(app)
    _receive_until(
        app,
        _landing(session="another-session"),
        _decided(app, _LANDING, "another conversation"),
    )
    _streamed_reply(app)
    second = "boot:incarnation:7:2"
    _receive_until(
        app, {**_landing(), "landing_id": second, "client_turn_ids": []}, _decided(app, second, "shown")
    )

    print(f"[other] acks={_acks(app)} read={read}")
    assert _acks(app) == [
        {"type": "answer_shown", "landing_id": "boot:incarnation:7:2"}
    ]
    assert read == []


def test_an_answer_the_conversation_cannot_show_is_never_acked(
    app: AppHarness,
) -> None:
    """R30 H: a read that comes back without the reply proves nothing, so nothing is
    said, and main's deadline pushes it. The read is the positive witness that the page
    tried. Mutation: ack once the read returns -> RED."""
    app.api[f"/api/sessions/{_SESSION}"] = {
        "session": {"id": _SESSION, "title": "", "persona": None},
        "turns": [],
        "voice_intakes": [],
    }
    read = _sessions_read(app)
    _live(app)
    _receive_until(app, _landing(), _decided(app, _LANDING, "not on screen"))

    print(f"[unshowable] acks={_acks(app)} read={read}")
    assert len(read) == 1, "the page never tried to read the answer"
    assert _acks(app) == []


def test_a_landing_as_long_as_the_protocol_allows_is_acked_and_a_longer_one_is_not(
    app: AppHarness,
) -> None:
    """The client takes what the control protocol carries (256 ids a list) and no
    more: one at the bound is acked, one past it is dropped unread, and the bound
    one coming after is the witness that the page went on handling landings.
    Mutation: a tighter client bound -> the 256-id landing is never acked -> RED."""
    _live(app)
    _streamed_reply(app)
    turns = [f"turn-{index}" for index in range(256)]
    app.receive(
        {
            **_landing(),
            "landing_id": "boot:incarnation:7:9",
            "client_turn_ids": [*turns, "one-too-many"],
        }
    )
    _receive_until(
        app,
        {**_landing(), "client_turn_ids": turns},
        _decided(app, _LANDING, "shown"),
    )

    print(f"[bound] acks={_acks(app)}")
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}]


_DOCKED_WIDTH = 1280
_PHONE_WIDTH = 390


def _resized(app: AppHarness, width: int, *, docked: bool) -> None:
    """The window crosses the Sessions breakpoint, and the panel has settled into it."""
    app.page.set_viewport_size({"width": width, "height": 844})
    app.page.wait_for_function(
        "(docked) => document.documentElement.classList.contains('sessions-docked')"
        " === docked",
        arg=docked,
    )


def _root_classes(app: AppHarness) -> str:
    return app.page.evaluate("() => document.documentElement.className")


def test_a_slide_over_widened_into_a_rail_uncovers_the_transcript(
    app: AppHarness,
) -> None:
    """R32: a docked Sessions rail sits beside the transcript and covers nothing. An
    answer drawn behind the open slide-over waits; the window widens, the slide-over
    becomes the rail, and the waiting ack goes. Reddening value: no ack after the
    widening, with `sessions-open` still on the root."""
    _live(app)
    _streamed_reply(app)
    _open_sessions(app)
    decided = _decision(app, _landing())
    assert decided == "transcript covered"

    line = _decided(app, _LANDING, "shown")
    # The window: 5 s from the widening for the waiting ack to go.
    with suppress(PlaywrightTimeoutError):
        with app.page.expect_console_message(lambda m: m.text == line, timeout=5000):
            _resized(app, _DOCKED_WIDTH, docked=True)

    print(f"[widened] root={_root_classes(app)!r} acks={_acks(app)}")
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}], (
        f"no ack once the rail stood beside the transcript: root={_root_classes(app)!r}"
    )


def test_a_rail_narrowed_back_leaves_nothing_over_the_transcript(
    app: AppHarness,
) -> None:
    """R32: the slide-over opened, widened into a rail, then narrowed back is closed,
    so nothing covers the transcript and a landing drawn there is acked at once.
    Reddening value: `transcript covered`, with `sessions-open` left on the root."""
    _live(app)
    _streamed_reply(app)
    _open_sessions(app)
    _resized(app, _DOCKED_WIDTH, docked=True)
    _resized(app, _PHONE_WIDTH, docked=False)
    expect(app.page.locator("#sessions-panel")).to_be_hidden()
    decided = _decision(app, _landing())

    print(f"[narrowed] root={_root_classes(app)!r} decided={decided!r}")
    assert decided == "shown", (
        f"covered by nothing visible: root={_root_classes(app)!r}"
    )
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}]


_REPLY_AUDIO = f"/api/sessions/{_SESSION}/turns/{_REPLY_ID}/audio"


def _tone(seconds: float = 1.0, rate: int = 16_000) -> bytes:
    """A real WAV, so the shared player has samples to play and says so."""
    samples = b"".join(
        struct.pack("<h", int(3_000 * math.sin(2 * math.pi * 440 * n / rate)))
        for n in range(int(seconds * rate))
    )
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples)
    return out.getvalue()


def _landed_elsewhere(app: AppHarness, *, has_audio: bool) -> list[str]:
    """The reply another conversation wrote, as the page's read of its session finds
    it, and its audio served; returns each fetch of that audio."""
    app.api[f"/api/sessions/{_SESSION}"] = {
        "session": {"id": _SESSION, "title": "", "persona": None},
        "turns": [
            {
                "id": _REPLY_ID,
                "session_id": _SESSION,
                "role": "assistant",
                "modality": "voice",
                "language": "en",
                "text": "The answer my other conversation gave.",
                "has_audio": has_audio,
            }
        ],
        "voice_intakes": [],
    }
    fetched: list[str] = []
    body = _tone()

    def serve(route: Route) -> None:
        fetched.append(route.request.url)
        route.fulfill(status=200, content_type="audio/wav", body=body)

    app.page.route(f"**{_REPLY_AUDIO}", serve)
    return fetched


def _watch_playback_and_decisions(app: AppHarness) -> None:
    """Each media `playing` the page starts, and, for each line the client says about a
    landing, how many had started when it said it: the ack's line follows its send."""
    app.page.evaluate(
        """() => {
            window.__playing = [];
            document.addEventListener("playing", (event) => {
                window.__playing.push(event.target.currentSrc || event.target.src);
            }, true);
            window.__decisions = [];
            const info = console.info.bind(console);
            console.info = (...args) => {
                const line = String(args[0]);
                if (line.startsWith("[landing] ")) {
                    window.__decisions.push({ line, playing: window.__playing.length });
                }
                info(...args);
            };
        }"""
    )


def _decisions(app: AppHarness) -> list[dict[str, object]]:
    return cast(
        "list[dict[str, object]]", app.page.evaluate("() => window.__decisions")
    )


def test_a_landing_from_another_conversation_in_focus_mode_is_played_then_acked(
    app: AppHarness,
) -> None:
    """R34 (c): in focus mode the transcript is covered, so a `cross_slot` landing, which
    this page never streamed, is acked only once it is heard: the page draws it, plays
    its audio, and acks once playback has started. Observation window: from the landing
    to the ack's own line (`heard`), within 5 s; the playback count is the page's own,
    taken as that line was said. Reddening value: an ack said with no playback started
    (`playing=0` at its line, as at `ae1acd1`, which acks at once). Mutation: ack
    without playing -> RED."""
    fetched = _landed_elsewhere(app, has_audio=True)
    _live(app)
    _open_focus(app)
    _watch_playback_and_decisions(app)

    heard = _decided(app, _LANDING, "heard")
    shown = _decided(app, _LANDING, "shown")
    with app.page.expect_console_message(
        lambda m: m.text in {heard, shown}, timeout=5000
    ):
        app.receive({**_landing(), "cross_slot": True})

    decisions = _decisions(app)
    acked = [d for d in decisions if d["line"] in {heard, shown}]
    playing = cast("list[str]", app.page.evaluate("() => window.__playing"))
    print(
        f"[focus, cross-slot] decisions={decisions} acks={_acks(app)} "
        f"playing={playing} audio_fetched={len(fetched)} drawn={_drawn(app)}"
    )
    assert _drawn(app) == 1, "the page never drew the landing's reply"
    assert len(acked) == 1, f"one ack decision expected: {decisions}"
    assert cast(int, acked[0]["playing"]) >= 1, (
        f"acked before anything played: {decisions}"
    )
    assert any(src.endswith(_REPLY_AUDIO) for src in playing), playing
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}]


def test_a_landing_from_another_conversation_unheard_in_focus_waits_for_the_transcript(
    app: AppHarness,
) -> None:
    """R34 (c), the other side: a `cross_slot` landing whose reply cannot be played (no
    stored audio) is not perceivable in focus mode, so nothing is acked there; leaving
    focus mode uncovers the transcript, and the ack goes once, from it. Observation
    window: the client's `not heard` line, then 5 s from leaving focus mode for the
    `shown` line. Reddening value: an ack while in focus mode (`ae1acd1` acks at once),
    or none after leaving it."""
    _landed_elsewhere(app, has_audio=False)
    _live(app)
    _open_focus(app)

    first = {_decided(app, _LANDING, "not heard"), _decided(app, _LANDING, "shown")}
    with app.page.expect_console_message(lambda m: m.text in first, timeout=5000):
        app.receive({**_landing(), "cross_slot": True})
    in_focus = _acks(app)

    line = _decided(app, _LANDING, "shown")
    # The window: 5 s from leaving focus mode for the waiting ack to go.
    with suppress(PlaywrightTimeoutError):
        with app.page.expect_console_message(lambda m: m.text == line, timeout=5000):
            app.page.locator("#focus-exit").click()

    print(f"[focus, unheard] in_focus={in_focus} after={_acks(app)}")
    assert in_focus == [], "the page acked in focus mode an answer nobody heard"
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}]


def _drawn_from_history_without_audio(app: AppHarness) -> None:
    """The reply as this page's history drew it, read before its audio was stored."""
    app.page.evaluate("() => { resetTranscript(); historyLoaded = false; }")
    app.receive(
        {
            "type": "session",
            "session_id": _SESSION,
            "resumed": True,
            "persona": "luna",
            "turns": [
                {
                    "id": _REPLY_ID,
                    "session_id": _SESSION,
                    "role": "assistant",
                    "modality": "voice",
                    "language": "en",
                    "text": "The answer my other conversation gave.",
                    "has_audio": False,
                    "peaks": None,
                }
            ],
            "voice_intakes": [],
        }
    )
    assert _drawn(app) == 1, "the history never drew the reply"


def _audio_url_drawn(app: AppHarness) -> object:
    return app.page.evaluate(
        """(id) => [...document.querySelectorAll('.msg.assistant')].find(
            (m) => m.dataset.turnId === String(id) && m.dataset.sessionId === 'test-session'
        )?.dataset.audioUrl ?? null""",
        _REPLY_ID,
    )


def test_a_reply_drawn_before_its_audio_existed_is_read_again_then_played_and_acked(
    app: AppHarness,
) -> None:
    """Sol `4d7a1fa` #6: this page's history drew another conversation's reply before
    its audio was stored. Its `cross_slot` landing comes once the audio is stored, in
    focus mode, so the page re-reads the reply's stored audio, as it reads an undrawn
    landing, plays it, and acks once playback has started. Observation window: from
    the landing to the client's `heard`, `shown` or `not heard` line, within 5 s; the
    playback count is the page's own, taken as that line was said. Reddening value: no
    read of the session (`reads=0`), no audio URL on the drawn reply, or `not heard`
    with `playing=0` and no ack (as at `4d7a1fa`, which skips the read of a drawn
    landing). Mutation: skip the refresh -> RED."""
    fetched = _landed_elsewhere(app, has_audio=True)
    _live(app)
    _drawn_from_history_without_audio(app)
    before = _audio_url_drawn(app)
    reads = _sessions_read(app)
    _open_focus(app)
    _watch_playback_and_decisions(app)

    lines = {
        _decided(app, _LANDING, outcome) for outcome in ("heard", "shown", "not heard")
    }
    with app.page.expect_console_message(lambda m: m.text in lines, timeout=5000):
        app.receive({**_landing(), "cross_slot": True})

    decisions = _decisions(app)
    acked = [
        d
        for d in decisions
        if d["line"]
        in {_decided(app, _LANDING, "heard"), _decided(app, _LANDING, "shown")}
    ]
    playing = cast("list[str]", app.page.evaluate("() => window.__playing"))
    after = _audio_url_drawn(app)
    session_reads = [
        url for url in reads if urlsplit(url).path == f"/api/sessions/{_SESSION}"
    ]
    print(
        f"[focus, drawn without audio] audio_url_before={before!r} "
        f"audio_url_after={after!r} reads={len(session_reads)} decisions={decisions} "
        f"acks={_acks(app)} playing={playing} audio_fetched={len(fetched)}"
    )
    assert before is None, f"the history drew the reply with audio: {before!r}"
    assert len(session_reads) == 1, f"the session reads: {session_reads}"
    assert isinstance(after, str), after
    assert after.endswith(_REPLY_AUDIO), after
    assert len(acked) == 1, f"one ack decision expected: {decisions}"
    assert cast(int, acked[0]["playing"]) >= 1, (
        f"acked before anything played: {decisions}"
    )
    assert any(src.endswith(_REPLY_AUDIO) for src in playing), playing
    assert _acks(app) == [{"type": "answer_shown", "landing_id": _LANDING}]
