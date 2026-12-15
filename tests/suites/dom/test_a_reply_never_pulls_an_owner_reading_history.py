"""A reply never pulls an owner who scrolled up to read back to the end.

Reported by the owner: while they scrolled back through a conversation looking
for something, the companion's reply arrived and the transcript jumped to the
newest message, losing the place they were reading.

`addMessage` went to the end for every message with the user role, and the
server sends the owner's own turn back exactly when the reply lands: the live
channel's words for a spoken turn, the read a landing makes, the history a
reconnect brings. A reconnect that drew the transcript again went to the end as
well, and a scroll up of less than 32 px still counted as being at the end.

The owner scrolls here as they do: a finger at phone widths, the wheel on a
desktop. Every companion update then has to leave the message they are reading
where it was, an owner at the end still sees each new message, and the owner's
own message still brings them back to the end.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.utils.type_contracts import CdpCommands

pytestmark = pytest.mark.dom

SESSION = "test-session"
PEAKS = [0.12, 0.44, 0.81, 0.33, 0.9, 0.27, 0.6, 0.15, 0.72, 0.5, 0.38, 0.66]
DESKTOP = 1280
PHONE_WIDTHS = (320, 360, 390, 414)
LANDING = "boot:incarnation:9:1"
OWNER_TURN = "voice-turn-reading"
OWNER_WORDS = "And then I kept thinking about her for the whole day."
REPLY_WORDS = "Parece que essa pergunta ficou com você por um bom tempo."
BREATHING_PX = 8

HISTORY: list[dict[str, object]] = [
    {
        "id": index,
        "session_id": SESSION,
        "role": "assistant" if index % 2 else "user",
        "language": "en",
        "text": f"History line {index}, long enough to wrap onto a second line on a phone.",
    }
    for index in range(1, 41)
]
OWNER_ROW: dict[str, object] = {
    "id": 41,
    "session_id": SESSION,
    "role": "user",
    "modality": "voice",
    "language": "en",
    "client_turn_id": OWNER_TURN,
    "text": OWNER_WORDS,
}
REPLY_ROW: dict[str, object] = {
    "id": 42,
    "session_id": SESSION,
    "role": "assistant",
    "language": "pt",
    "text": REPLY_WORDS,
}

SCROLL_SETTLED = """() => new Promise((done) => {
    const chat = document.getElementById('chat');
    let last = chat.scrollTop;
    let still = 0;
    const tick = () => {
        if (chat.scrollTop === last) still += 1;
        else { still = 0; last = chat.scrollTop; }
        if (still >= 10) done(); else requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
})"""

# The first stored message whose top is in view (the one being read), and where it
# sits below the transcript's own top.
READING = """() => {
    const chat = document.getElementById('chat');
    const top = chat.getBoundingClientRect().top;
    const message = [...chat.querySelectorAll('.msg[data-turn-id]')]
        .find((m) => m.getBoundingClientRect().top >= top);
    return {
        turnId: message.dataset.turnId,
        top: message.getBoundingClientRect().top - top,
        scrollTop: chat.scrollTop,
        fromEnd: chat.scrollHeight - chat.clientHeight - chat.scrollTop,
    };
}"""

WHERE = """(turnId) => {
    const chat = document.getElementById('chat');
    const message = chat.querySelector(`.msg[data-turn-id="${turnId}"]`);
    return {
        turnId,
        top: message
            ? message.getBoundingClientRect().top - chat.getBoundingClientRect().top
            : null,
        scrollTop: chat.scrollTop,
        fromEnd: chat.scrollHeight - chat.clientHeight - chat.scrollTop,
    };
}"""

NEWEST = """() => {
    const chat = document.getElementById('chat');
    const messages = [...chat.querySelectorAll('.msg')];
    const last = messages[messages.length - 1].getBoundingClientRect();
    return {
        text: messages[messages.length - 1].textContent.slice(0, 60),
        bottom: last.bottom,
        chatBottom: chat.getBoundingClientRect().bottom,
        dockTop: document.getElementById('composer').getBoundingClientRect().top,
        fromEnd: chat.scrollHeight - chat.clientHeight - chat.scrollTop,
    };
}"""

# Each bubble inside the transcript, and each visible thing inside its own parent.
ESCAPED = """() => {
    const chat = document.getElementById('chat');
    const outer = chat.getBoundingClientRect();
    const escaped = [];
    if (document.documentElement.scrollWidth > window.innerWidth + 0.5) {
        escaped.push(`page ${document.documentElement.scrollWidth} > ${window.innerWidth}`);
    }
    for (const bubble of chat.querySelectorAll('.msg')) {
        const box = bubble.getBoundingClientRect();
        if (box.width === 0) continue;
        if (box.left < outer.left - 0.5 || box.right > outer.right + 0.5) {
            escaped.push(`bubble ${bubble.dataset.turnId} ${box.left}-${box.right}`);
        }
        for (const inner of bubble.querySelectorAll('*')) {
            const r = inner.getBoundingClientRect();
            if (r.width === 0 || r.height === 0) continue;
            const parent = inner.parentElement.getBoundingClientRect();
            if (r.left < parent.left - 0.5 || r.right > parent.right + 0.5) {
                escaped.push(`${inner.className} in ${bubble.dataset.turnId}`);
            }
        }
    }
    return escaped;
}"""

Step = tuple[str, Callable[[AppHarness], None]]


def _touch(app: AppHarness, width: int) -> CdpCommands | None:
    """A phone width is driven by a finger on Chromium, falling back to wheel elsewhere."""
    if width >= DESKTOP:
        return None
    browser = app.page.context.browser
    if browser is None or browser.browser_type.name != "chromium":
        return None
    cdp = cast("CdpCommands", app.page.context.new_cdp_session(app.page))
    cdp.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 5})
    return cdp


def _settle(app: AppHarness) -> None:
    app.page.evaluate(
        "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
    )
    app.page.wait_for_timeout(300)


def _open_a_long_conversation(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 800})
    app.api["/api/offer"] = {**app.api["/api/offer"], "turns": HISTORY}
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "(n) => document.querySelectorAll('#chat .msg[data-turn-id]').length === n",
        arg=len(HISTORY),
    )
    _settle(app)
    found = cast("dict[str, float]", app.page.evaluate(NEWEST))
    assert found["fromEnd"] <= 1, f"the conversation did not open at its end: {found}"


def _touch_drag(
    cdp: CdpCommands, x: float, box_y: float, box_h: float, up: float
) -> None:
    """Drag a finger across the transcript using direct CDP touch events.

    Positive `up` pulls content down (scrolling up into history); negative `up`
    pushes content up (scrolling down toward the newest message). Long drags are
    split across strokes that fit inside the transcript's visible height.
    """
    margin = min(36.0, box_h * 0.15)
    usable = max(40.0, box_h - 2 * margin)
    remaining = abs(up)
    direction = 1.0 if up > 0 else -1.0
    while remaining > 0.5:
        stroke = min(remaining, usable)
        start_y = box_y + margin if direction > 0 else box_y + box_h - margin
        steps = max(6, int(stroke / 24))
        cdp.send(
            "Input.dispatchTouchEvent",
            {"type": "touchStart", "touchPoints": [{"x": x, "y": start_y, "id": 1}]},
        )
        for step in range(1, steps + 1):
            cur_y = start_y + direction * stroke * (step / steps)
            cdp.send(
                "Input.dispatchTouchEvent",
                {"type": "touchMove", "touchPoints": [{"x": x, "y": cur_y, "id": 1}]},
            )
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        remaining -= stroke


def _scroll(app: AppHarness, cdp: CdpCommands | None, up: float) -> None:
    """Move the transcript by `up` pixels (negative is down) the way the owner does."""
    box = app.page.locator("#chat").bounding_box()
    assert box is not None
    x = box["x"] + box["width"] / 2
    y = box["y"] + box["height"] / 2
    before = cast("float", app.page.evaluate("() => document.getElementById('chat').scrollTop"))
    if cdp is None:
        app.page.mouse.move(x, y)
        remaining = abs(up)
        sign = -1.0 if up > 0 else 1.0
        while remaining > 0.5:
            chunk = min(remaining, 300.0)
            app.page.mouse.wheel(0, sign * chunk)
            remaining -= chunk
    else:
        _touch_drag(cdp, x, box["y"], box["height"], up)
    app.page.wait_for_function(
        "(before) => Math.abs(document.getElementById('chat').scrollTop - before) > 2",
        arg=before,
        timeout=5000,
    )
    app.page.evaluate(SCROLL_SETTLED)


def _read_back(app: AppHarness, cdp: CdpCommands | None) -> dict[str, object]:
    """Scroll well back into the history, and say what is being read there."""
    _scroll(app, cdp, 900)
    place = cast("dict[str, object]", app.page.evaluate(READING))
    assert cast("float", place["fromEnd"]) > 600, f"the owner is not reading history: {place}"
    return place


def _still_reading(app: AppHarness, place: dict[str, object], step: str) -> None:
    now = cast("dict[str, object]", app.page.evaluate(WHERE, place["turnId"]))
    assert now["top"] is not None, f"{step}: the message being read is gone: {now}"
    moved = abs(cast("float", now["top"]) - cast("float", place["top"]))
    scrolled = abs(cast("float", now["scrollTop"]) - cast("float", place["scrollTop"]))
    assert moved <= 1, (
        f"{step}: the message being read moved {moved:.1f}px (was {place}, now {now})"
    )
    assert scrolled <= 1, (
        f"{step}: the transcript scrolled {scrolled:.1f}px away from what the owner "
        f"was reading (was {place}, now {now})"
    )


def _newest_in_view(app: AppHarness, step: str) -> None:
    found = cast("dict[str, float]", app.page.evaluate(NEWEST))
    assert found["fromEnd"] <= 1, f"{step}: the transcript left its end: {found}"
    assert found["bottom"] + BREATHING_PX <= min(found["dockTop"], found["chatBottom"]) + 1, (
        f"{step}: the newest message is not in view above the dock: {found}"
    )


def _inside_containers(app: AppHarness, moment: str) -> None:
    escaped = cast("list[str]", app.page.evaluate(ESCAPED))
    assert escaped == [], f"{moment}: something sticks out of its container: {escaped}"


def _grow_the_reply(app: AppHarness) -> None:
    for _ in range(6):
        app.page.evaluate(
            """() => {
                const replies = document.querySelectorAll('#chat .msg.assistant');
                replies[replies.length - 1].append(' e voltou a cada conversa desde então,');
            }"""
        )
        app.page.wait_for_timeout(40)


def _companion_answers() -> list[Step]:
    """Everything the live channel brings while the companion answers a spoken turn."""
    owner = {k: v for k, v in OWNER_ROW.items() if k != "client_turn_id"}
    return [
        ("the companion is thinking", lambda app: app.receive({"type": "presence", "state": "thinking"})),
        (
            "the server is answering",
            lambda app: app.receive({"type": "turn", "state": "answering", "pc_id": app.peer_id()}),
        ),
        ("the owner's spoken words come back", lambda app: app.receive({**owner, "type": "transcript"})),
        (
            "the owner's recording is attached",
            lambda app: app.receive(
                {
                    **owner,
                    "type": "transcript_audio",
                    "has_audio": True,
                    "peaks": PEAKS,
                    "audio_duration_ms": 2400,
                }
            ),
        ),
        ("the reply's words land", lambda app: app.receive({**REPLY_ROW, "type": "transcript"})),
        ("the reply grows", _grow_the_reply),
        (
            "the reply's voice is attached",
            lambda app: app.receive(
                {
                    **REPLY_ROW,
                    "type": "transcript_audio",
                    "has_audio": True,
                    "peaks": PEAKS,
                    "audio_duration_ms": 5200,
                }
            ),
        ),
        ("the companion speaks the reply", lambda app: app.receive({"type": "presence", "state": "speaking"})),
        ("a notice shows", lambda app: app.page.evaluate("() => Toast.show({message: 'Saved.'})")),
        ("the notice goes", lambda app: app.page.evaluate("() => Toast.dismiss()")),
        ("the companion listens again", lambda app: app.receive({"type": "presence", "state": "listening"})),
    ]


def _reply_drawn(app: AppHarness) -> None:
    drawn = app.page.locator(f'#chat .msg.assistant[data-turn-id="{REPLY_ROW["id"]}"]').count()
    assert drawn == 1, "the reply never reached the transcript, so this proves nothing"


@pytest.mark.parametrize("width", [*PHONE_WIDTHS, DESKTOP])
def test_a_reply_leaves_an_owner_reading_history_where_they_are(
    app: AppHarness, width: int
) -> None:
    """Mutation: `role === "user" ||` back in `addMessage` -> RED at the owner's words."""
    cdp = _touch(app, width)
    _open_a_long_conversation(app, width)
    place = _read_back(app, cdp)

    for step, act in _companion_answers():
        act(app)
        _settle(app)
        _still_reading(app, place, step)

    _reply_drawn(app)
    _inside_containers(app, f"after the reply landed at {width}px")


@pytest.mark.parametrize("width", [360, DESKTOP])
def test_a_landed_answer_read_from_the_server_leaves_the_owner_where_they_are(
    app: AppHarness, width: int
) -> None:
    """The owner's turn and the reply first reach the page through the landing's read.

    Mutation: `role === "user" ||` back in `addMessage` -> RED.
    """
    cdp = _touch(app, width)
    app.api[f"/api/sessions/{SESSION}"] = {
        "session": {"id": SESSION, "title": "", "persona": None},
        "turns": [*HISTORY, OWNER_ROW, REPLY_ROW],
        "voice_intakes": [],
    }
    _open_a_long_conversation(app, width)
    place = _read_back(app, cdp)

    with app.page.expect_console_message(
        lambda m: m.text == f"[landing] {LANDING} shown", timeout=8000
    ):
        app.receive(
            {
                "type": "answer_landed",
                "landing_id": LANDING,
                "session_id": SESSION,
                "client_turn_ids": [OWNER_TURN],
                "assistant_turn_ids": [REPLY_ROW["id"]],
            }
        )
    _settle(app)

    _still_reading(app, place, "the landed answer was read and drawn")
    _reply_drawn(app)
    owner = app.page.locator(f'#chat .msg.user[data-client-turn-id="{OWNER_TURN}"]').count()
    assert owner == 1, "the owner's turn never reached the transcript, so this proves nothing"


@pytest.mark.parametrize("stored", [False, True], ids=["offer-history", "stored-transcript"])
@pytest.mark.parametrize("width", [390, DESKTOP])
def test_a_reconnect_that_draws_the_transcript_again_keeps_the_owners_place(
    app: AppHarness, width: int, stored: bool
) -> None:
    """The channel drops while the owner reads, and the reply that landed meanwhile
    comes back with the whole transcript on the next connection.

    Mutation: `scrollTranscriptToLatest()` in place of `returnToReadingPlace(place)`
    in `renderHistoryOnce` (offer-history) or `replaceAuthoritativeTranscript`
    (stored-transcript) -> RED.
    """
    cdp = _touch(app, width)
    _open_a_long_conversation(app, width)
    place = _read_back(app, cdp)

    rows = [*HISTORY, OWNER_ROW, REPLY_ROW]
    if stored:
        app.api["/api/offer"] = {**app.api["/api/offer"], "turns": [], "owner_generation": "g1"}
        app.api[f"/api/sessions/{SESSION}"] = {
            "session": {"id": SESSION, "title": "", "persona": None},
            "owner_generation": "g1",
            "publication_watermark": REPLY_ROW["id"],
            "turns": rows,
            "voice_intakes": [],
        }
    else:
        app.api["/api/offer"] = {**app.api["/api/offer"], "turns": rows, "resumed": True}
    peers = cast("int", app.page.evaluate("() => window.__rtc.peers.length"))

    app.close_channel()
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=peers, timeout=8000
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function(
        "(id) => document.querySelector(`#chat .msg.assistant[data-turn-id=\"${id}\"]`) !== null",
        arg=REPLY_ROW["id"],
        timeout=8000,
    )
    _settle(app)

    _still_reading(app, place, "the transcript was drawn again on reconnect")


@pytest.mark.parametrize("width", [360, DESKTOP])
def test_a_small_scroll_up_lets_go_of_the_end(app: AppHarness, width: int) -> None:
    """Moving up at all is reading back, even within 32 px of the end.

    Mutation: the scroll handler's upward branch back to `chatAtEnd()` -> RED.
    """
    cdp = _touch(app, width)
    _open_a_long_conversation(app, width)
    _scroll(app, cdp, 24)
    place = cast("dict[str, object]", app.page.evaluate(READING))
    from_end = cast("float", place["fromEnd"])
    # Above 8 px, where a toast stops treating the owner as at the end.
    assert 8 <= from_end < 32, f"the scroll did not stop within the old 32 px band: {place}"

    for step, act in _companion_answers():
        act(app)
        _settle(app)
        _still_reading(app, place, step)


@pytest.mark.parametrize("width", [360, DESKTOP])
def test_an_owner_back_at_the_end_follows_every_new_message(
    app: AppHarness, width: int
) -> None:
    """Reading back and returning to the end takes hold again, so the reply is seen.

    Mutation: the scroll handler never sets `chatFollowsEnd = true` -> RED.
    """
    cdp = _touch(app, width)
    _open_a_long_conversation(app, width)
    place = _read_back(app, cdp)
    _scroll(app, cdp, -(cast("float", place["fromEnd"]) + 200))
    _newest_in_view(app, "back at the end")

    for step, act in _companion_answers():
        act(app)
        _settle(app)
        _newest_in_view(app, step)
    _reply_drawn(app)


@pytest.mark.parametrize("width", [360, DESKTOP])
def test_the_owners_own_message_brings_them_back_to_the_end(
    app: AppHarness, width: int
) -> None:
    """Saying something is joining the conversation's end, wherever the owner was reading.

    Mutation: `(role === "user" && !turn) ||` dropped from `addMessage` -> RED.
    """
    cdp = _touch(app, width)
    _open_a_long_conversation(app, width)
    _read_back(app, cdp)

    app.type_message("Where was I?")
    _settle(app)

    _newest_in_view(app, "after the owner sent a message")
    found = cast("dict[str, object]", app.page.evaluate(NEWEST))
    assert "Where was I?" in cast("str", found["text"]), f"the newest message is not mine: {found}"


@pytest.mark.parametrize("width", [360, DESKTOP])
def test_page_drawn_error_notices_leave_an_owner_reading_history_in_place(
    app: AppHarness, width: int
) -> None:
    """Page-drawn recording/delivery error notices stay at the end without yanking a reader.

    Mutation: `(role === "user" && !turn)` instead of explicit `{ scroll: true }` -> RED.
    """
    cdp = _touch(app, width)
    _open_a_long_conversation(app, width)
    place = _read_back(app, cdp)

    app.page.evaluate(
        """() => {
            if (typeof showAudioTurnStorageFullNotice === 'function') showAudioTurnStorageFullNotice();
            if (typeof showAudioTurnRecoveryUnavailableNotice === 'function') showAudioTurnRecoveryUnavailableNotice();
            if (typeof showAudioTurnCaptureFailedNotice === 'function') showAudioTurnCaptureFailedNotice('voiceCaptureFailed');
        }"""
    )
    _settle(app)

    assert app.page.locator("#chat [data-voice-storage-full='true']").count() == 1
    assert app.page.locator("#chat [data-voice-recovery-unavailable='true']").count() == 1
    _still_reading(app, place, "after page-drawn error notices arrived")
    assert app.page.evaluate(ESCAPED) == []
