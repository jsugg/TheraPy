"""An accepted voice gesture survives the page that captured it.

The reliable voice outbox already keeps a complete turn until the server
confirms it, but that promise ended with the page process. A reload or a phone
killing the installed PWA could erase an unacknowledged recording precisely
while a bad connection made its retry copy necessary.

These tests keep the server silent, restart the real client, and require the
next channel to carry the same complete turn under the same id. Confirmation
and cancellation are the inverse privacy promises: neither may leave audio at
rest or bring an abandoned message back. Storage failure must remain only a
loss of crash recovery, never a loss of the live speech path.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.voice_capture_observer import wait_until_heard
from tests.suites.dom.voice_storage_observer import (
    READ_STORED_TURNS,
    stored_voice_turns,
    wait_for_storage_count,
)
from tests.utils.page_waits import wait_for_async_predicate

pytestmark = [pytest.mark.dom, pytest.mark.usefixtures("speaking_microphone")]


def _live(app: AppHarness) -> None:
    """Take the current peer to an open channel that can carry a turn."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _begin_turn(app: AppHarness) -> None:
    """Open a turn through the event the dock itself emits."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "tap" } }),
        )""",
    )


def _end_turn(app: AppHarness, *, cancelled: bool = False) -> None:
    """Close or abandon a turn through the event the dock itself emits."""
    app.page.evaluate(
        """(cancelled) => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: { cancelled } }),
        )""",
        cancelled,
    )


def _audio_turns(app: AppHarness) -> list[dict[str, object]]:
    """Return the reliable voice messages on the current channel, in order."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


def _wait_for_phase(app: AppHarness, phase: str) -> None:
    """Wait until the current channel carries one requested turn phase."""
    app.page.wait_for_function(
        """(want) => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === want)""",
        arg=phase,
        timeout=3000,
    )


def _capture_turn(
    app: AppHarness,
    *,
    cancelled: bool = False,
) -> list[dict[str, object]]:
    """Capture one dock-owned turn and wait for its framing to close."""
    _begin_turn(app)
    _wait_for_phase(app, "begin")
    wait_until_heard(app)
    app.page.wait_for_timeout(400)
    _end_turn(app, cancelled=cancelled)
    _wait_for_phase(app, "end")
    return _audio_turns(app)


def _restart_and_reconnect(app: AppHarness) -> None:
    """Reload the page, let it restore its outbox, and open a fresh channel."""
    app.reopen()
    app.page.evaluate("() => audioTurnOutboxHydration")
    _live(app)


def _assert_whole_turn(
    messages: list[dict[str, object]],
    *,
    owner_action: str,
) -> str:
    """Require one complete, ordered PCM turn and return its id."""
    phases = [message.get("phase") for message in messages]
    assert phases[:1] == ["begin"], (
        f"{owner_action} returned without its opening (phases={phases})"
    )
    assert phases[-1:] == ["end"], (
        f"{owner_action} returned without its close (phases={phases})"
    )
    assert phases.count("begin") == phases.count("end") == 1, (
        f"{owner_action} was duplicated or split after restart (phases={phases})"
    )
    assert any(
        message.get("phase") == "chunk" and message.get("pcm") for message in messages
    ), f"{owner_action} returned without the owner's recorded words"
    turn_ids = {message.get("turn_id") for message in messages}
    assert len(turn_ids) == 1, (
        f"{owner_action} returned under ids the server cannot dedupe (ids={turn_ids})"
    )
    assert None not in turn_ids, (
        f"{owner_action} returned under ids the server cannot dedupe (ids={turn_ids})"
    )
    sequences = [message.get("seq") for message in messages]
    assert sequences == list(range(len(messages))), (
        f"{owner_action} returned out of order (seq={sequences})"
    )
    (turn_id,) = turn_ids
    assert isinstance(turn_id, str), (
        f"{owner_action} returned without its confirmable id"
    )
    assert turn_id, f"{owner_action} returned without its confirmable id"
    return turn_id


def test_an_unconfirmed_turn_is_resent_whole_after_reload(
    app: AppHarness,
) -> None:
    """The point: restarting cannot erase a voice message awaiting confirmation."""
    _live(app)
    original = _capture_turn(app)
    original_id = _assert_whole_turn(
        original,
        owner_action="the voice message before restart",
    )
    wait_for_storage_count(app, 1)
    stored = stored_voice_turns(app)
    assert stored[0].get("turn_id") == original_id, (
        "the recovery copy forgot which message the server must dedupe"
    )

    _restart_and_reconnect(app)
    _wait_for_phase(app, "end")
    resent = _audio_turns(app)

    resent_id = _assert_whole_turn(
        resent,
        owner_action="the unconfirmed voice message",
    )
    assert resent_id == original_id, (
        "the restarted app changed the message id, so the server could store it twice"
    )
    assert [message.get("seq") for message in resent] == [
        message.get("seq") for message in original
    ], "the restarted app changed the order of the owner's recorded words"


def test_a_confirmed_turn_leaves_no_restart_copy(app: AppHarness) -> None:
    """The point: confirmed speech leaves no recording or duplicate to resend."""
    _live(app)
    messages = _capture_turn(app)
    turn_id = _assert_whole_turn(messages, owner_action="the confirmed voice message")

    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "status": "accepted",
            "acceptance": "durable_audio",
            "session_id": "test-session",
        },
    )
    wait_for_storage_count(app, 0)
    assert stored_voice_turns(app) == [], (
        "the confirmed voice message was left recorded on the owner's device"
    )

    _restart_and_reconnect(app)
    app.page.wait_for_timeout(200)

    assert _audio_turns(app) == [], (
        "the confirmed voice message was sent again after the owner returned"
    )


def test_a_cancelled_turn_leaves_no_restart_copy(app: AppHarness) -> None:
    """The point: abandoned speech stays abandoned after the app restarts."""
    _live(app)
    _capture_turn(app, cancelled=True)
    wait_for_storage_count(app, 0)
    assert stored_voice_turns(app) == [], (
        "the cancelled voice message was left recorded on the owner's device"
    )

    _restart_and_reconnect(app)
    app.page.wait_for_timeout(200)

    assert _audio_turns(app) == [], (
        "the cancelled voice message came back after the owner abandoned it"
    )


def test_voice_delivery_works_when_indexeddb_is_unavailable(
    app: AppHarness,
) -> None:
    """The point: storage failure cannot stop the owner speaking on a live call."""
    app.page.add_init_script(
        """Object.defineProperty(window.indexedDB, "open", {
            configurable: true,
            value: () => {
                throw new DOMException(
                    "disabled by the DOM lane",
                    "InvalidStateError",
                );
            },
        });""",
    )
    app.reopen()
    app.page.evaluate("() => audioTurnOutboxHydration")
    _live(app)

    messages = _capture_turn(app)

    _assert_whole_turn(
        messages,
        owner_action="the voice message sent without device storage",
    )


# The conversation the server stored the turn in, in `session_detail`'s shape.
HOLDING_SESSION = "test-session"
HOLDING_DETAIL = f"/api/sessions/{HOLDING_SESSION}"
SPOKEN_WORDS = "I would like to talk about it."

# Longer than `AUDIO_TURN_STORAGE_TIMEOUT_MS`, so the store is adopted late and
# its copy is restored after the conversation has already been read.
_LATE_STORAGE = """(() => {
    const open = IDBFactory.prototype.open;
    IDBFactory.prototype.open = function (...args) {
        const factory = this;
        const late = {
            result: undefined, error: null, transaction: null,
            onsuccess: null, onerror: null, onupgradeneeded: null, onblocked: null,
        };
        setTimeout(() => {
            const request = open.apply(factory, args);
            for (const name of ["success", "error", "upgradeneeded", "blocked"]) {
                request[`on${name}`] = (event) => {
                    try { late.result = request.result; } catch {}
                    late.error = request.error;
                    late.transaction = request.transaction;
                    late[`on${name}`]?.(event);
                };
            }
        }, 4000);
        return late;
    };
})();"""


def _serve_the_server_holding(
    app: AppHarness,
    turn_id: str,
    *,
    stored: bool = False,
) -> dict[str, object]:
    """Point arrival at the conversation whose server record has the turn.

    Unstored, the recording is accepted and still being transcribed; stored,
    its words are filed as the conversation's first message.
    """
    turns: list[dict[str, object]] = []
    if stored:
        turns.append(
            {
                "id": 1,
                "session_id": HOLDING_SESSION,
                "ts": "2026-11-03T07:53:34+00:00",
                "role": "user",
                "modality": "voice",
                "language": "en",
                "text": SPOKEN_WORDS,
                "has_audio": False,
                "peaks": None,
                "client_turn_id": turn_id,
            }
        )
    session: dict[str, object] = {
        "id": HOLDING_SESSION,
        "started_at": "2026-11-03T07:53:00+00:00",
        "ended_at": None,
        "summary": None,
        "title": None,
        "recap": None,
        "title_source": None,
    }
    detail: dict[str, object] = {
        "session": session,
        "turns": turns,
        "voice_intakes": [
            {
                "turn_id": turn_id,
                "session_id": HOLDING_SESSION,
                "ordinal": 1,
                "status": "completed" if stored else "processing",
                "outcome": None,
                "revision": 1,
                "accepted_at": "2026-11-03T07:53:23+00:00",
                "age_ms": 0,
            }
        ],
    }
    app.api["/api/resumable"] = {"session_id": HOLDING_SESSION}
    app.api["/api/sessions"] = {
        "sessions": [
            {
                **session,
                "persona": "luna",
                "turn_count": len(turns),
                "voice_intake_count": 0 if stored else 1,
                "preview": SPOKEN_WORDS if stored else "",
                "pinned": False,
            }
        ]
    }
    app.api[HOLDING_DETAIL] = detail
    return detail


def _capture_an_unacknowledged_turn(app: AppHarness) -> str:
    """Record one whole turn the server never acknowledges; return its id."""
    _live(app)
    # The faults below affect the next page's read order. First establish that
    # this recording has a working storage scope even under a slow initial open.
    app.page.wait_for_function("""() => audioTurnOutboxHydrationState === 'ready'
        && captureRuntime.hydrated""", timeout=10_000)
    turn_id = _assert_whole_turn(
        _capture_turn(app),
        owner_action="the voice message before the reload",
    )
    wait_for_storage_count(app, 1)
    return turn_id


def _a_day_later(app: AppHarness) -> None:
    """Move the page's clock past the outbox's 24 h automatic-resend window."""
    now_ms = cast("float", app.page.evaluate("() => Date.now()"))
    app.page.clock.set_system_time(
        datetime.fromtimestamp(now_ms / 1000, UTC) + timedelta(hours=25)
    )


def _reopen_with_the_device_copy_restored_first(
    app: AppHarness,
    detail: dict[str, object],
    turn_id: str,
) -> None:
    """Reopen, and answer the history read only once the device copy is back."""
    app.hang(HOLDING_DETAIL)
    app.reopen()
    wait_for_async_predicate(
        app.page,
        f"""async id => {{
          if (audioTurnOutboxHydrationState !== "ready") return false;
          if (!await captureRuntime.ready) return false;
          return (await ({READ_STORED_TURNS})())?.some(row=>row.turn_id===id);
        }}""",
        turn_id,
        timeout=10_000,
    )
    app.answer_held(HOLDING_DETAIL, detail)


def _reopen_with_the_store_adopted_late(app: AppHarness, turn_id: str) -> None:
    """Reopen with the store opening after the history read has drawn the turn."""
    app.page.add_init_script(_LATE_STORAGE)
    app.reopen()
    app.page.locator(f"#chat .msg.user[data-client-turn-id='{turn_id}']").wait_for()
    assert app.page.evaluate("() => audioTurnOutboxHydrationState") != "ready", (
        "the store opened before the history read, so this ran the other order"
    )
    app.page.wait_for_function(
        "() => audioTurnOutboxHydrationState === 'ready'",
        timeout=10_000,
    )
    app.page.evaluate("() => captureRuntime.ready")


def _assert_held_copy_is_transcribing(app: AppHarness, turn_id: str) -> None:
    """Require the server's copy on screen, saying the server is working on it."""
    held = app.page.locator(f"#chat .msg.user[data-client-turn-id='{turn_id}']")
    assert held.get_attribute("data-voice-transcribing") == "true", (
        "the message the server holds is not shown as being transcribed: "
        f"{app.page.locator('#chat .msg.user').all_inner_texts()}"
    )


def _assert_shown_once(app: AppHarness) -> None:
    """Require one bubble for the one message, and nothing left at rest."""
    mine = app.page.locator("#chat .msg.user")
    assert mine.count() == 1, (
        "one voice message is on screen as "
        f"{mine.count()} bubbles: {mine.all_inner_texts()}"
    )
    assert app.page.locator("#chat [data-voice-undelivered]").count() == 0, (
        "the message the server holds is shown as never having reached it"
    )
    assert app.page.locator("#chat [data-voice-unsent]").count() == 0, (
        "the message the server holds is offered to the owner to send again"
    )
    # The store was opened and read on this page, so an empty read is real.
    assert app.page.evaluate("() => audioTurnOutboxHydrationState") == "ready"
    assert stored_voice_turns(app) == [], (
        "a recording the server already holds was left on the owner's device"
    )


@pytest.mark.fake_clock
def test_a_recording_the_server_already_holds_is_shown_once_after_a_reload(
    app: AppHarness,
) -> None:
    """The point: a reload between the server storing it and saying so is not a loss.

    The server can store the recording and lose the channel before its ack goes
    out, so the page comes back still holding its own copy. The conversation it
    reopens has the server's copy, which is the acknowledgement the channel never
    delivered. Showing both puts "never reached me" beside the message that did.

    Observation window: from the server's copy appearing to 30.001 s later, past
    both the device copy's 25 s delivery budget and the 30 s durable deadline —
    the moment the gate saw the false note drawn.
    """
    turn_id = _capture_an_unacknowledged_turn(app)
    detail = _serve_the_server_holding(app, turn_id)

    _reopen_with_the_device_copy_restored_first(app, detail, turn_id)
    app.page.locator(f"#chat .msg.user[data-client-turn-id='{turn_id}']").wait_for()
    _assert_held_copy_is_transcribing(app, turn_id)

    app.fast_forward(30.001)

    _assert_shown_once(app)


def test_a_recording_restored_after_the_server_copy_is_not_shown_twice(
    app: AppHarness,
) -> None:
    """The point: the same, when the device copy is restored after the history read.

    A slow store is adopted after its bounded wait and restores its copy then,
    by which time the reopened conversation is already showing the server's.
    """
    turn_id = _capture_an_unacknowledged_turn(app)
    _serve_the_server_holding(app, turn_id)

    _reopen_with_the_store_adopted_late(app, turn_id)

    _assert_held_copy_is_transcribing(app, turn_id)
    _assert_shown_once(app)


@pytest.mark.fake_clock
def test_a_day_old_recording_the_server_answered_is_not_offered_again(
    app: AppHarness,
) -> None:
    """The point: a recording kept past its resend window is still the same message.

    After a day the device stops resending its copy by itself and offers it to
    the owner instead. If the server stored and answered it, that offer is a
    second copy of a message already in the conversation.
    """
    turn_id = _capture_an_unacknowledged_turn(app)
    detail = _serve_the_server_holding(app, turn_id, stored=True)
    _a_day_later(app)

    _reopen_with_the_device_copy_restored_first(app, detail, turn_id)
    app.page.locator(
        f"#chat .msg.user[data-client-turn-id='{turn_id}'][data-turn-id]"
    ).wait_for()

    _assert_shown_once(app)


@pytest.mark.fake_clock
def test_a_day_old_recording_restored_late_is_not_offered_again(
    app: AppHarness,
) -> None:
    """The point: the same, when the store opens after the stored message is drawn."""
    turn_id = _capture_an_unacknowledged_turn(app)
    _serve_the_server_holding(app, turn_id, stored=True)
    _a_day_later(app)

    _reopen_with_the_store_adopted_late(app, turn_id)

    _assert_shown_once(app)


@pytest.mark.parametrize(
    "server_says",
    [
        pytest.param(
            {"type": "transcript", "role": "user", "language": "en"},
            id="its-words",
        ),
        pytest.param(
            {
                "type": "audio_turn_ack",
                "status": "accepted",
                "acceptance": "durable_audio",
            },
            id="its-acknowledgement",
        ),
    ],
)
def test_a_turn_the_server_named_before_the_store_opened_is_not_resent(
    app: AppHarness,
    server_says: dict[str, object],
) -> None:
    """The point: the server saying it has a turn outlasts the page forgetting it.

    The owner reconnects while a slow store is still opening, and the server
    names the turn — its words, or its acknowledgement — before the store's copy
    is restored. Neither leaves anything on the page that marks the turn as held,
    so only the page remembering what the server said keeps that copy from being
    sent again under a second bubble.
    """
    turn_id = _capture_an_unacknowledged_turn(app)
    app.page.add_init_script(_LATE_STORAGE)
    app.reopen()
    _live(app)
    assert app.page.evaluate("() => audioTurnOutboxHydrationState") != "ready", (
        "the store opened before the server named the turn, so this ran the other order"
    )

    app.receive(
        {
            **server_says,
            "turn_id": turn_id,
            "session_id": HOLDING_SESSION,
            "text": SPOKEN_WORDS,
        }
    )
    app.page.wait_for_function(
        "() => audioTurnOutboxHydrationState === 'ready'",
        timeout=10_000,
    )
    app.page.evaluate("() => captureRuntime.ready")

    sent = app.sent()
    # The channel is open and carrying this page's messages, so none is real.
    assert sent, "the reconnected channel carried nothing at all"
    resent = [
        message
        for message in sent
        if message.get("type") == "audio_turn" and message.get("turn_id") == turn_id
    ]
    assert resent == [], (
        f"the turn the server named was sent again: {[m.get('phase') for m in resent]}"
    )
    assert app.page.locator("#chat [data-voice-pending]").count() == 0, (
        "the turn the server named is shown as still on its way: "
        f"{app.page.locator('#chat .msg.user').all_inner_texts()}"
    )
    assert stored_voice_turns(app) == [], (
        "a recording the server already holds was left on the owner's device"
    )
