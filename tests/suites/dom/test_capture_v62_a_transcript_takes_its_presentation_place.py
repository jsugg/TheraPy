"""AC-3, page half: an arriving transcript message takes its place by `presentation_seq` among the
shown messages that carry one, so a message sent later never sits above one sent earlier, and
the page reads the same live as it does resumed. A message without the field is appended."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

_SESSION = "session-ordered"
_U = {
    "role": "user",
    "text": "I finally called my sister.",
    "id": 11,
    "presentation_seq": 1,
}
_W = {
    "role": "assistant",
    "text": "How did it feel to reach out?",
    "id": 12,
    "presentation_seq": 2,
}


def _live(app: AppHarness) -> None:
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": _SESSION}
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _transcript(message: Mapping[str, object]) -> dict[str, object]:
    return {"type": "transcript", "language": "en", "session_id": _SESSION, **message}


def _shown(app: AppHarness) -> list[str]:
    return app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg')].map((m) => [...m.childNodes]
            .filter((node) => node.nodeType === Node.TEXT_NODE).map((node) => node.textContent).join('').trim())"""
    )


@pytest.mark.parametrize("arrival", [(_U, _W), (_W, _U)], ids=["U-W", "W-U"])
def test_a_transcript_takes_its_place_live_and_the_resumed_page_reads_the_same(
    app: AppHarness, arrival: tuple[dict[str, object], dict[str, object]]
) -> None:
    _live(app)
    for message in arrival:
        app.receive(_transcript(message))
    live = _shown(app)

    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    app.receive(
        {
            "type": "session",
            "session_id": _SESSION,
            "resumed": True,
            "turns": [
                {**_U, "session_id": _SESSION, "modality": "text", "language": "en"},
                {**_W, "session_id": _SESSION, "modality": "text", "language": "en"},
            ],
        }
    )
    resumed = _shown(app)

    assert live == [_U["text"], _W["text"]]
    assert resumed == live


def test_a_transcript_without_a_place_is_appended(app: AppHarness) -> None:
    _live(app)
    app.receive(_transcript(_W))
    app.receive(_transcript({"role": "assistant", "text": "One more thing.", "id": 13}))
    app.receive(_transcript(_U))
    assert _shown(app) == [_U["text"], _W["text"], "One more thing."]


@pytest.mark.parametrize("delivery", [(2, 3), (3, 2)], ids=["reply-first", "voice-first"])
def test_overlapping_voice_and_durable_reply_keep_their_order_on_reopen(
    app: AppHarness, delivery: tuple[int, int]
) -> None:
    _live(app)
    turns = {
        turn_id: {
            "id": turn_id, "presentation_seq": turn_id, "role": role, "text": words,
            "session_id": _SESSION, "language": "en", "modality": "voice",
        }
        for turn_id, role, words in (
            (1, "user", "I made the call."),
            (2, "assistant", "How did that go?"),
            (3, "user", "We talked for an hour."),
            (4, "assistant", "What stayed with you?"),
        )
    }
    turns[3]["client_turn_id"] = "second-recording"
    history = list(turns.values())
    app.receive({"type": "session", "session_id": _SESSION, "turns": [], "owner_generation": "g1"})
    app.receive({**turns[1], "type": "transcript", "owner_generation": "g1"})
    app.page.evaluate(
        """sessionId => {
            const bubble = addMessage("user", I18n.t("voiceMessageTranscribing"), null);
            bubble.dataset.voicePending = "true";
            pendingDurableAudioTurns.set("second-recording", { bubble, sessionId });
        }""",
        _SESSION,
    )
    for turn_id in (*delivery, 4):
        app.receive({
            **turns[turn_id], "type": "transcript", "owner_generation": "g1",
            **({"turn_id": "second-recording"} if turn_id == 3 else {}),
        })
    messages = """nodes => nodes.map(node => [node.classList.contains('user') ? 'user' : 'assistant',
        node.dataset.turnId])"""
    live = app.page.locator("#chat .msg[data-turn-id]").evaluate_all(messages)

    app.api["/api/resumable"] = {"session_id": _SESSION}
    app.api[f"/api/sessions/{_SESSION}"] = {"session": {"id": _SESSION}, "turns": history}
    app.reopen()
    app.page.locator('#chat .msg[data-turn-id="4"]').wait_for(timeout=5000)
    reopened = app.page.locator("#chat .msg[data-turn-id]").evaluate_all(messages)

    assert reopened == [["user", "1"], ["assistant", "2"], ["user", "3"], ["assistant", "4"]]
    assert live == reopened


def _shown_with_dividers(app: AppHarness) -> list[str]:
    return app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg, #chat .lang-divider')].map((node) =>
            node.classList.contains('lang-divider') ? 'divider: ' + node.textContent
              : [...node.childNodes].filter((n) => n.nodeType === Node.TEXT_NODE)
                  .map((n) => n.textContent).join('').trim())"""
    )


@pytest.mark.parametrize("inserted_language", ["es", "en"])
def test_a_language_divider_marks_the_change_in_the_placed_order(
    app: AppHarness, inserted_language: str
) -> None:
    """X (English, 1) and W (Spanish, 3) are shown; U (2) arrives last and goes between them.
    The "switched to" divider then belongs where the placed order changes language."""
    _live(app)
    spanish = app.page.evaluate(
        "() => 'divider: ' + I18n.t('switchedToLanguage').replace('{language}', languageLabel('es'))"
    )
    x = {
        "role": "user",
        "text": "Hello there.",
        "id": 21,
        "presentation_seq": 1,
        "language": "en",
    }
    w = {
        "role": "assistant",
        "text": "Hola de nuevo.",
        "id": 23,
        "presentation_seq": 3,
        "language": "es",
    }
    u = {
        "role": "user",
        "text": "Middle words.",
        "id": 22,
        "presentation_seq": 2,
        "language": inserted_language,
    }
    for message in (x, w, u):
        app.receive(_transcript(message))
    expected = (
        [x["text"], spanish, u["text"], w["text"]]
        if inserted_language == "es"
        else [x["text"], u["text"], spanish, w["text"]]
    )
    assert _shown_with_dividers(app) == expected


def _faces(app: AppHarness) -> list[list[object]]:
    return app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg')].map((m) => [
            m.classList.contains('user') ? 'user' : 'assistant',
            m.querySelector('.assistant-chip') !== null,
        ])"""
    )


def _reply(id_: int, seq: int) -> dict[str, object]:
    return {"role": "assistant", "text": f"Reply {id_}.", "id": id_, "presentation_seq": seq}


def test_a_reply_that_a_late_message_lands_above_shows_who_is_speaking(app: AppHarness) -> None:
    """Field, 2026-12-07: reply 34 came in under reply 33 and lost its avatar; my message
    sent before it arrived 1.4 s later and went above it, and reply 34 stayed faceless."""
    _live(app)
    for message in (
        _reply(33, 17),
        _reply(34, 19),
        {"role": "user", "text": "Wait, one more thing.", "id": 35, "presentation_seq": 18},
    ):
        app.receive(_transcript(message))

    assert _faces(app) == [["assistant", True], ["user", False], ["assistant", True]]


def test_a_reply_placed_above_another_takes_over_the_run(app: AppHarness) -> None:
    _live(app)
    for message in (
        {**_U, "presentation_seq": 1},
        _reply(13, 3),
        _reply(12, 2),
    ):
        app.receive(_transcript(message))

    assert _faces(app) == [["user", False], ["assistant", True], ["assistant", False]]
    assert app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg.assistant')]
            .map((m) => m.dataset.companionRun || null)"""
    ) == [None, "continued"]
