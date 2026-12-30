import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.utils.page_waits import wait_for_async_predicate

pytestmark = pytest.mark.dom


@pytest.mark.parametrize("order", ["history-first", "followup-first", "older-history", "newer-turn"])
def test_a_followup_arriving_during_refresh_appears_once_in_order(app: AppHarness, order: str) -> None:
    page = app.page
    path = "/api/sessions/arrival"
    common = {"session_id": "arrival", "role": "assistant", "language": "en", "modality": "text"}
    prior = {**common, "id": 41, "presentation_seq": 41, "text": "I hear you."}
    followup = {
        **common, "id": 42, "presentation_seq": 42, "text": "Are you safe right now?", "safety_action": True,
    }
    newer = {**common, "id": 43, "presentation_seq": 43, "text": "I am here."}
    history = [prior] if order == "older-history" else [prior, followup]
    incoming = [followup, newer] if order == "newer-turn" else [followup]

    app.hang(path)
    page.expose_function("historyHeld", lambda: bool(app.held.get(path)))  # pyright: ignore[reportUnknownMemberType]
    page.evaluate("""() => {
        setOpenSession("arrival");
        window.refreshDone = readConversation("arrival");
    }""")
    wait_for_async_predicate(page, "() => window.historyHeld()", timeout=4000)

    def finish_refresh() -> None:
        app.answer_held(path, {"session": {"id": "arrival"}, "turns": history})
        page.evaluate("window.refreshDone")

    if order == "history-first":
        finish_refresh()
    page.evaluate("turns => reconcileCanonicalVoiceTurns(turns)", incoming)
    if order != "history-first":
        finish_refresh()

    messages = page.locator("#chat .msg")
    assert messages.evaluate_all("rows => rows.map(row => row.dataset.turnId)") == (
        ["41", "42", "43"] if order == "newer-turn" else ["41", "42"]
    )
    safety = page.locator('#chat .msg.assistant[data-safety-action="1"]')
    expect(safety).to_have_count(1)
    expect(safety).to_be_visible()
    expect(safety).to_have_attribute("data-turn-id", "42")
    expect(safety).to_contain_text("Are you safe right now?")
