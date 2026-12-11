"""The persona picked is the persona that answers.

The server opens a fresh conversation as whatever persona its offer names and
defaults to Luna when the offer names none. The page never named one, so a
conversation the owner opened as Alder was answered, voiced and stored as Luna.

The picker is the new conversation's choice. It stays offered while the
conversation on screen is still empty, live or not, and a pick then reopens it
as the persona picked. Once a conversation holds a turn its persona is settled:
the picker is put away and the header shows the persona that conversation was
opened as, whatever the owner last picked.
"""

from __future__ import annotations

from urllib.parse import parse_qs, urlsplit

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

SESSION = "sess-luna"


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query)


def _companion_ready(app: AppHarness) -> None:
    app.page.wait_for_function(
        "() => document.documentElement.dataset.persona"
        " && document.getElementById('avatar-name').textContent.trim() !== ''",
        timeout=8000,
    )


def _pick(app: AppHarness, persona: str) -> None:
    """Pick through the header picker, as the owner does."""
    app.api["/api/voice/disconnect"] = {"ok": True}
    _companion_ready(app)
    app.page.locator("#avatar-pick").click()
    app.page.locator(f'.sheet .opt.persona[data-id="{persona}"]').click()
    app.page.wait_for_function(
        "(id) => window.Companion.avatarId() === id", arg=persona, timeout=8000
    )


def _wait_for_peer(app: AppHarness, number: int) -> None:
    """Wait until the `number`th offer has been answered and its peer adopted."""
    app.page.wait_for_function(
        "(id) => peerConnectionId === id", arg=f"test-pc-{number}", timeout=8000
    )


def _picker_enabled(app: AppHarness) -> bool:
    return app.page.locator("#avatar-pick").is_enabled()


def _header(app: AppHarness) -> dict[str, str]:
    return app.page.evaluate(
        """() => ({
            persona: window.Companion.avatarId(),
            name: document.getElementById('avatar-name').textContent.trim(),
            picked: localStorage.getItem('avatar'),
        })"""
    )


def _server_has_a_luna_conversation(app: AppHarness) -> None:
    session = {
        "id": SESSION,
        "started_at": "2026-12-07T21:00:00+00:00",
        "ended_at": None,
        "title": "Luna talk",
        "persona": "luna",
    }
    turns = [
        {
            "id": 1,
            "session_id": SESSION,
            "role": "user",
            "modality": "text",
            "language": "en",
            "text": "I slept badly",
        },
        {
            "id": 2,
            "session_id": SESSION,
            "role": "assistant",
            "modality": "text",
            "language": "en",
            "text": "Tell me about it",
        },
    ]
    app.api[f"/api/sessions/{SESSION}"] = {"session": session, "turns": turns}
    app.api["/api/sessions"] = {"sessions": [session]}
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "session_id": SESSION,
        "resumed": True,
        "persona": "luna",
        "turns": [
            {key: turn[key] for key in ("role", "text", "language", "modality")}
            for turn in turns
        ],
    }


def _open_from_history(app: AppHarness) -> None:
    app.page.evaluate(
        """(sessionId) => document.dispatchEvent(
            new CustomEvent("therapy:session-open", { detail: { sessionId } }),
        )""",
        SESSION,
    )
    app.page.wait_for_function(
        "() => document.getElementById('chat').textContent.includes('Tell me about it')",
        timeout=8000,
    )


def test_a_persona_picked_before_connecting_opens_the_conversation(
    app: AppHarness,
) -> None:
    _pick(app, "alder")

    app.start_conversation()

    assert _query(app.offers[-1]).get("persona") == ["alder"], app.offers


def test_a_pick_inside_an_empty_live_conversation_reopens_it_as_that_persona(
    app: AppHarness,
) -> None:
    _companion_ready(app)
    app.start_conversation()
    _wait_for_peer(app, 1)
    assert _query(app.offers[0]).get("persona") == ["luna"], app.offers

    assert _picker_enabled(app), "an empty conversation put the picker away"
    _pick(app, "alder")
    _wait_for_peer(app, 2)

    reopened = _query(app.offers[-1])
    assert reopened.get("new_session") == ["1"], app.offers
    assert reopened.get("persona") == ["alder"], app.offers


def test_a_new_conversation_keeps_the_picker_and_follows_each_pick(
    app: AppHarness,
) -> None:
    _companion_ready(app)
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"
    )
    _wait_for_peer(app, 1)
    assert _picker_enabled(app), "New conversation put the picker away"

    _pick(app, "alder")
    _wait_for_peer(app, 2)
    assert _query(app.offers[-1]).get("persona") == ["alder"], app.offers
    assert _query(app.offers[-1]).get("new_session") == ["1"], app.offers

    _pick(app, "luna")
    _wait_for_peer(app, 3)
    assert _query(app.offers[-1]).get("persona") == ["luna"], app.offers
    assert _query(app.offers[-1]).get("new_session") == ["1"], app.offers


def test_a_typed_first_message_is_answered_by_the_persona_picked(
    app: AppHarness,
) -> None:
    _pick(app, "alder")

    app.type_message("Hey Alder, how are you doing?")
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => document.querySelector('#chat .msg.user') !== null", timeout=8000
    )

    assert _query(app.offers[-1]).get("persona") == ["alder"], app.offers
    assert not _picker_enabled(app), (
        "the conversation holds a turn; the picker still offered to change it"
    )


def test_an_existing_conversation_shows_its_own_persona_and_locks_the_picker(
    app: AppHarness,
) -> None:
    _pick(app, "alder")
    _server_has_a_luna_conversation(app)

    _open_from_history(app)

    app.page.wait_for_function(
        "() => window.Companion.avatarId() === 'luna'", timeout=8000
    )
    assert _header(app) == {"persona": "luna", "name": "Luna", "picked": "alder"}
    assert not _picker_enabled(app), "an existing conversation left the picker offered"

    app.start_conversation()

    reopened = _query(app.offers[-1])
    assert reopened.get("session") == [SESSION], app.offers
    assert reopened.get("persona") != ["alder"], app.offers
    assert _header(app)["persona"] == "luna"


def test_leaving_an_existing_conversation_for_a_new_one_restores_the_pick(
    app: AppHarness,
) -> None:
    _pick(app, "alder")
    _server_has_a_luna_conversation(app)
    _open_from_history(app)
    app.page.wait_for_function(
        "() => window.Companion.avatarId() === 'luna'", timeout=8000
    )
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    del app.api["/api/offer"]["persona"]

    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"
    )
    _wait_for_peer(app, 1)

    assert _header(app)["persona"] == "alder"
    assert _picker_enabled(app), "a new conversation put the picker away"
    assert _query(app.offers[-1]).get("persona") == ["alder"], app.offers


def _fresh_offers(app: AppHarness) -> None:
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.api["/api/offer"].pop("persona", None)


def _wait_for_offers(app: AppHarness, count: int) -> None:
    for _ in range(80):
        if len(app.offers) >= count:
            return
        app.page.wait_for_timeout(100)
    raise AssertionError(f"expected {count} offers, got {app.offers}")


def test_a_pick_while_a_new_conversation_is_still_being_offered_reopens_it(
    app: AppHarness,
) -> None:
    _companion_ready(app)
    app.hang("/api/offer")
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"
    )
    _wait_for_offers(app, 1)
    assert _query(app.offers[0]).get("persona") == ["luna"], app.offers

    app.hung.discard("/api/offer")
    _pick(app, "alder")
    _wait_for_peer(app, 1)

    reopened = _query(app.offers[-1])
    assert reopened.get("new_session") == ["1"], app.offers
    assert reopened.get("persona") == ["alder"], app.offers


def test_reopening_a_conversation_after_picking_another_persona_shows_its_own(
    app: AppHarness,
) -> None:
    _companion_ready(app)
    _server_has_a_luna_conversation(app)
    luna_offer = app.api["/api/offer"]
    _open_from_history(app)
    app.page.wait_for_function(
        "() => window.Companion.avatarId() === 'luna'", timeout=8000
    )

    _fresh_offers(app)
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"
    )
    _wait_for_peer(app, 1)
    _pick(app, "alder")
    _wait_for_peer(app, 2)

    app.api["/api/offer"] = luna_offer
    _open_from_history(app)

    app.page.wait_for_function(
        "() => window.Companion.avatarId() === 'luna'", timeout=8000
    )
    assert _header(app) == {"persona": "luna", "name": "Luna", "picked": "alder"}
