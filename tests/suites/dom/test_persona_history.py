"""History wears the persona each turn was spoken by, and keeps it.

A persona is the conversation's identity, bound when it opens: a turn made as
Alder was made as Alder. Picking Luna chooses who the *next* conversation is
with, not who the past ones were — so a persona change must not repaint the
transcript already on screen. And a conversation that is open has already
settled its persona once it holds a turn, so the picker that would change it is
put away rather than offered against a decision that cannot be taken back.

Both are pinned here: a persona switch must not repoint the assistant chips
already on screen, and the picker is put away once the conversation holds a turn.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _assistant_chips(app: AppHarness) -> list[dict[str, str]]:
    """What every decorated assistant run is wearing, in document order."""
    return app.page.evaluate(
        """() => [...document.querySelectorAll("#chat .msg.assistant")]
            .filter((msg) => msg.querySelector(".assistant-chip"))
            .map((msg) => ({
                avatar: msg.querySelector(".assistant-chip img")?.getAttribute("src") || "",
                name: msg.querySelector(".assistant-name")?.textContent || "",
            }))"""
    )


def _resume_as(app: AppHarness, persona: str) -> None:
    """Answer the next offer as a resumed conversation opened under `persona`."""
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "session_id": f"s-{persona}",
        "persona": persona,
        "resumed": True,
        "turns": [
            {"role": "user", "text": "hola", "language": "es"},
            {"role": "assistant", "text": "estoy aquí contigo", "language": "es"},
        ],
    }


def test_history_renders_each_turn_under_its_own_persona(app: AppHarness) -> None:
    """An Alder turn stays Alder after the owner picks Luna for the next one."""
    _resume_as(app, "alder")
    app.start_conversation()
    app.page.wait_for_selector("#chat .msg.assistant .assistant-chip")

    opened_as = _assistant_chips(app)
    assert opened_as, "the resumed assistant turn grew no persona chip"
    assert all("alder" in chip["avatar"] for chip in opened_as), opened_as
    assert all(chip["name"] == "Alder" for chip in opened_as), opened_as
    app.screenshot("persona-history-opened-as-alder")

    # The owner picks Luna — for the conversation they will open next. The Alder
    # turn already on screen was not spoken by Luna, and must not become hers.
    app.page.evaluate("() => window.Companion.selectAvatar('luna')")
    app.page.wait_for_function("() => window.Companion.avatarId() === 'luna'")

    still = _assistant_chips(app)
    assert all("alder" in chip["avatar"] for chip in still), still
    assert all(chip["name"] == "Alder" for chip in still), still
    app.screenshot("persona-history-still-alder-after-luna-pick")


def test_the_persona_picker_is_put_away_once_a_conversation_holds_a_turn(
    app: AppHarness,
) -> None:
    """Offered while the conversation is empty, live or not; withheld once it is not."""
    picker = app.page.locator("#avatar-pick")
    assert picker.is_enabled(), "the picker was withheld before any conversation"

    app.start_conversation()
    assert picker.is_enabled(), (
        "the conversation is still empty and its persona still the owner's to "
        "pick; the picker was put away"
    )

    _resume_as(app, "alder")
    app.page.evaluate("() => startConversation({ sessionId: 's-alder' })")
    app.page.wait_for_selector("#chat .msg.assistant")
    assert picker.is_disabled(), (
        "a conversation is open and settled on its persona; the picker still "
        "offered to change it"
    )
