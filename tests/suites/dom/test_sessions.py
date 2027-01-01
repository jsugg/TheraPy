"""What the conversation list lets the owner do to a row, and what the owner sees.

The list already *groups* pinned conversations at the top and paints a pinned
card with an accent edge — a finished display waiting on an action nobody could
reach. There was no way to pin anything: no control in the row, no request to
the server, no field on the row to read. These drive the gesture that was
missing, end to end — swipe the tray open, tap pin, watch the row float above
the date headings — and the ones next to it that already worked (archive,
delete) so the tray is tested as the one thing the owner actually touches.

Reachability is the point of testing it here rather than asserting on a flag: a
control that renders behind the card and never comes forward passes a
`toBeVisible` check and still cannot be tapped. So the pin is *clicked* after
the swipe, which is the check that fails if the gesture never uncovers it.
"""

from __future__ import annotations

import json
import re

import pytest
from playwright.sync_api import Locator, expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _session(session_id: str, **overrides: object) -> dict[str, object]:
    """One row of `/api/sessions`, with only the fields the list reads."""
    row: dict[str, object] = {
        "id": session_id,
        "started_at": "2026-07-19T10:00:00+00:00",
        "ended_at": "2026-07-19T10:30:00+00:00",
        "title": f"Conversation {session_id}",
        "preview": "Something we talked about.",
        "turn_count": 3,
        "pinned": False,
    }
    row.update(overrides)
    return row


def _open_list(app: AppHarness, sessions: list[dict[str, object]]) -> None:
    """Open the conversation list over a fixed `/api/sessions` response."""
    app.api["/api/sessions"] = {"sessions": sessions}
    app.page.locator("#history").click()
    expect(app.page.locator("#sessions-panel")).to_be_visible()
    expect(app.page.locator(".session-card").first).to_be_visible()
    # The panel slides in from the left edge; `toBeVisible` passes while it is
    # still travelling. Wait for it to come to rest so a shot shows the whole
    # list, not the tail of the open animation.
    app.page.wait_for_function(
        "() => { const p = document.getElementById('sessions-panel');"
        " return p && p.getBoundingClientRect().left > -1; }"
    )


def _swipe_open(card: Locator) -> None:
    """Drag a card left far enough to latch its action tray open.

    The card wires the gesture on pointer events and captures the pointer, so
    the swipe is dispatched as the pointer sequence itself — the same way the
    hold-to-talk tests drive the mic — rather than through the mouse API, which
    the capture does not follow. The end point clears the open threshold, so the
    tray latches rather than springing back.
    """
    card.evaluate(
        """(el) => {
            const box = el.getBoundingClientRect();
            const base = { pointerId: 1, isPrimary: true, bubbles: true,
                           clientY: box.top + box.height / 2 };
            const start = box.left + box.width / 2;
            const end = box.left + 20;
            el.dispatchEvent(new PointerEvent("pointerdown",
                { ...base, button: 0, buttons: 1, clientX: start }));
            el.dispatchEvent(new PointerEvent("pointermove",
                { ...base, buttons: 1, clientX: end }));
            el.dispatchEvent(new PointerEvent("pointerup",
                { ...base, button: 0, clientX: end }));
        }"""
    )


def _swipe_rename(card: Locator) -> None:
    """Drag a card right, the gesture that opens its title for editing.

    The mirror of the tray swipe: a rightward drag past the threshold hands the
    card to rename rather than revealing the actions. Same synthetic-pointer
    sequence, so the capture is followed the way a real thumb's would be.
    """
    card.evaluate(
        """(el) => {
            const box = el.getBoundingClientRect();
            const base = { pointerId: 1, isPrimary: true, bubbles: true,
                           clientY: box.top + box.height / 2 };
            const start = box.left + box.width / 2;
            const end = box.left + box.width - 5;
            el.dispatchEvent(new PointerEvent("pointerdown",
                { ...base, button: 0, buttons: 1, clientX: start }));
            el.dispatchEvent(new PointerEvent("pointermove",
                { ...base, buttons: 1, clientX: end }));
            el.dispatchEvent(new PointerEvent("pointerup",
                { ...base, button: 0, clientX: end }));
        }"""
    )


def _order(app: AppHarness) -> list[str]:
    """The conversation ids in the order the list renders them."""
    return app.page.evaluate(
        "() => [...document.querySelectorAll('.session-row')]"
        ".map((row) => row.dataset.sessionId)"
    )


def _group_labels(app: AppHarness) -> list[str]:
    return app.page.evaluate(
        "() => [...document.querySelectorAll('#session-list .session-group')]"
        ".map((heading) => heading.textContent)"
    )


def test_the_action_tray_offers_pin_archive_and_delete(app: AppHarness) -> None:
    """A pin: the action tray offers pin, archive and delete.

    Swiping opens the tray, and the card's own transform is the proof the
    gesture engaged — without it the buttons are "visible" to a query and still
    sitting behind the card.
    """
    _open_list(app, [_session("s1")])
    card = app.page.locator("[data-session-id='s1'] .session-card")

    _swipe_open(card)

    transform = card.evaluate("(el) => el.style.transform")
    assert "translateX(-" in transform, "the swipe did not open the tray"
    tray = app.page.locator("[data-session-id='s1'] .session-swipe-actions")
    expect(tray.locator(".pin")).to_have_count(1)
    expect(tray.locator(".archive")).to_have_count(1)
    expect(tray.locator(".delete")).to_have_count(1)
    # Let the slide finish before the shot: mid-transition the card still covers
    # the pin, and a photograph of that frame reads as a missing control.
    app.page.wait_for_function(
        """() => {
            const el = document.querySelector("[data-session-id='s1'] .session-card");
            const m = new DOMMatrixReadOnly(getComputedStyle(el).transform);
            return m.m41 < -170;
        }"""
    )
    app.screenshot("sessions-swipe-tray")


def test_pinning_a_conversation_floats_it_above_the_date_groups(
    app: AppHarness,
) -> None:
    """A pin: pinning a conversation floats it above the date groups.

    The whole feature in one path: the swipe uncovers the pin, the tap reaches
    it, the request carries the new state, and the row lifts above the date
    headings under the Pinned group with its accent edge lit.
    """
    app.api["/api/sessions/s2/pin"] = {"id": "s2", "pinned": True}
    _open_list(app, [_session("s1"), _session("s2"), _session("s3")])
    card = app.page.locator("[data-session-id='s2'] .session-card")

    _swipe_open(card)
    with app.page.expect_request("**/api/sessions/s2/pin") as info:
        app.page.locator("[data-session-id='s2'] .pin").click()

    request = info.value
    assert request.method == "POST", "a pin must be a write, not a read"
    assert json.loads(request.post_data or "") == {"pinned": True}
    expect(app.page.locator("[data-session-id='s2'] .session-card")).to_have_class(
        re.compile(r"\bpinned\b")
    )
    expect(app.page.locator(".session-card.pinned")).to_have_count(1)
    pinned_label = app.page.evaluate("() => window.I18n.t('pinned')")
    assert _group_labels(app)[0] == pinned_label, "the pinned group is not on top"
    assert _order(app)[0] == "s2", "the pinned conversation did not float up"
    app.screenshot("sessions-pinned")


def test_unpinning_returns_a_conversation_to_its_date_group(app: AppHarness) -> None:
    """A pin: unpinning returns a conversation to its date group.

    The inverse gesture: the button on a pinned row is the unpin, the request
    carries `false`, and once nothing is pinned the Pinned group is gone rather
    than left standing empty.
    """
    app.api["/api/sessions/s1/pin"] = {"id": "s1", "pinned": False}
    _open_list(app, [_session("s1", pinned=True), _session("s2")])
    expect(app.page.locator(".session-card.pinned")).to_have_count(1)
    card = app.page.locator("[data-session-id='s1'] .session-card")

    _swipe_open(card)
    with app.page.expect_request("**/api/sessions/s1/pin") as info:
        app.page.locator("[data-session-id='s1'] .pin").click()

    assert json.loads(info.value.post_data or "") == {"pinned": False}
    expect(app.page.locator(".session-card.pinned")).to_have_count(0)
    pinned_label = app.page.evaluate("() => window.I18n.t('pinned')")
    assert pinned_label not in _group_labels(app), "an empty Pinned group survived"
    app.screenshot("sessions-unpinned")


def test_a_failed_pin_rolls_back_and_warns(app: AppHarness) -> None:
    """A pin: an optimistic pin survives the server refusing it.

    Pinning shows immediately — the row lifts before the request lands — so a
    refused write must put the row back where it was and say the action did not
    finish, not leave a pin the server never recorded.
    """
    app.break_endpoint("/api/sessions/s1/pin", 503)
    _open_list(app, [_session("s1")])
    card = app.page.locator("[data-session-id='s1'] .session-card")

    _swipe_open(card)
    app.page.locator("[data-session-id='s1'] .pin").click()

    expect(app.page.locator(".session-card.pinned")).to_have_count(0)
    warning = app.page.evaluate("() => window.I18n.t('requestFailed')")
    expect(app.page.locator(".toast")).to_contain_text(warning)
    app.screenshot("sessions-pin-failed")


def test_renaming_through_the_gesture_writes_the_new_title(app: AppHarness) -> None:
    """The right-swipe hands the card to rename; the edit reaches the server.

    Characterises a working action that had no dom coverage: the field opens on
    the current title, the commit sends the new one, and the row shows it.
    """
    app.api["/api/sessions/s1"] = {"id": "s1", "title": "Tuesday plans"}
    _open_list(app, [_session("s1", title="Conversation s1")])
    card = app.page.locator("[data-session-id='s1'] .session-card")

    _swipe_rename(card)
    field = app.page.locator("[data-session-id='s1'] .session-rename-input")
    expect(field).to_be_visible()
    app.screenshot("sessions-rename-input")
    field.fill("Tuesday plans")
    with app.page.expect_request("**/api/sessions/s1") as info:
        field.press("Enter")

    assert info.value.method == "PATCH", "a rename must be a PATCH"
    assert json.loads(info.value.post_data or "") == {"title": "Tuesday plans"}
    expect(app.page.locator("[data-session-id='s1'] .session-title")).to_have_text(
        "Tuesday plans"
    )
    app.screenshot("sessions-renamed")


def test_archiving_moves_a_conversation_to_the_archived_group(app: AppHarness) -> None:
    """Archiving drops the row into the Archived group and says so."""
    _open_list(app, [_session("s1"), _session("s2")])
    card = app.page.locator("[data-session-id='s1'] .session-card")

    _swipe_open(card)
    app.page.locator("[data-session-id='s1'] .archive").click()

    expect(app.page.locator("[data-session-id='s1']")).to_have_class(
        re.compile(r"\barchived\b")
    )
    archived_label = app.page.evaluate(
        "() => window.I18n.t('archived').replace('{count}', '1')"
    )
    assert archived_label in _group_labels(app), "no Archived group heading"
    archived_toast = app.page.evaluate("() => window.I18n.t('conversationArchived')")
    expect(app.page.locator(".toast")).to_contain_text(archived_toast)
    app.screenshot("sessions-archived")


def test_restoring_an_archived_conversation_says_it_was_restored(
    app: AppHarness,
) -> None:
    """A pin: restoring announces a restore, not another archive.

    Before the fix, un-archiving a conversation read "Conversation archived" and
    the control it was reached through still said "Archive" — the toggle only ever
    spoke one direction. Restoring must announce a restore and the control read so.
    """
    _open_list(app, [_session("s1")])
    _swipe_open(app.page.locator("[data-session-id='s1'] .session-card"))
    app.page.locator("[data-session-id='s1'] .archive").click()

    _swipe_open(app.page.locator("[data-session-id='s1'] .session-card"))
    restore = app.page.locator("[data-session-id='s1'] .archive")
    restore_label = app.page.evaluate("() => window.I18n.t('restore')")
    expect(restore).to_have_attribute("aria-label", restore_label)
    restore.click()

    restored = app.page.evaluate("() => window.I18n.t('conversationRestored')")
    expect(app.page.locator(".toast")).to_contain_text(restored)
    expect(app.page.locator("[data-session-id='s1']")).not_to_have_class(
        re.compile(r"\barchived\b")
    )
    app.screenshot("sessions-restored")


def test_deleting_a_conversation_offers_keep_or_forget(app: AppHarness) -> None:
    """Delete raises the two-choice sheet; keeping knowledge soft-deletes the row."""
    _open_list(app, [_session("s1")])
    card = app.page.locator("[data-session-id='s1'] .session-card")

    _swipe_open(card)
    app.page.locator("[data-session-id='s1'] .delete").click()

    sheet = app.page.locator(".sheet")
    expect(sheet).to_be_visible()
    expect(sheet.locator("button[data-id='keep_knowledge']")).to_be_visible()
    expect(sheet.locator("button[data-id='remove_derived']")).to_be_visible()
    app.screenshot("sessions-delete-sheet")

    sheet.locator("button[data-id='keep_knowledge']").click()

    expect(app.page.locator("[data-session-id='s1']")).to_have_count(0)
    deleted = app.page.evaluate("() => window.I18n.t('conversationDeleted')")
    expect(app.page.locator(".toast")).to_contain_text(deleted)
    app.screenshot("sessions-deleted")


def test_undo_while_another_delete_sheet_is_open_keeps_focus_on_the_sheet(
    app: AppHarness,
) -> None:
    """Undo must not steal focus from an open sheet (RCERT-CLUSTER-BC P2).

    Delete A (keep_knowledge), open B's delete sheet, click A's Undo, then
    press Escape: Escape must close B's sheet and leave the drawer open behind it.
    """
    _open_list(app, [_session("s1"), _session("s2")])
    _swipe_open(app.page.locator("[data-session-id='s1'] .session-card"))
    app.page.locator("[data-session-id='s1'] .delete").click()

    sheet = app.page.locator(".sheet")
    expect(sheet).to_be_visible()
    sheet.locator("button[data-id='keep_knowledge']").click()
    expect(app.page.locator("[data-session-id='s1']")).to_have_count(0)
    expect(app.page.locator(".toast .undo")).to_be_visible()

    _swipe_open(app.page.locator("[data-session-id='s2'] .session-card"))
    app.page.locator("[data-session-id='s2'] .delete").click()
    expect(sheet).to_be_visible()

    app.page.locator(".toast .undo").click()
    expect(app.page.locator("[data-session-id='s1']")).to_have_count(1)
    expect(sheet).to_be_visible()
    expect(sheet.locator("button[data-id='keep_knowledge']")).to_be_focused()

    app.page.keyboard.press("Escape")
    expect(sheet).to_be_hidden()
    expect(app.page.get_by_role("complementary", name="Conversations")).to_be_visible()


def _new_conversation(app: AppHarness) -> None:
    app.api["/api/voice/disconnect"] = {"disconnected": True}
    app.answer_once("/api/offer", {**app.api["/api/offer"], "session_id": None})
    _open_list(app, [_session("old")])
    app.page.locator("#session-new").click()
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    app.receive({"type": "session", "session_id": "new", "turns": []})


def _new_exchange(app: AppHarness) -> None:
    _new_conversation(app)
    app.type_message("Opening words")
    assert any(m.get("type") == "user_text" for m in app.sent())
    for role, text in [("user", "Opening words"), ("assistant", "Welcome back")]:
        app.receive({"type": "transcript", "session_id": "new", "role": role, "text": text})
    expect(app.page.locator("#chat")).to_contain_text("Welcome back")


def _expect_active(app: AppHarness) -> None:
    card = app.page.locator(".session-row[data-session-id='new'] .session-card")
    expect(card.locator(".session-active")).to_have_text("Active", timeout=1500)
    end = card.get_by_role("button", name="End conversation")
    expect(end).to_have_text("End")
    expect(app.page.locator(".session-row[data-session-id='old'] .session-end")).to_have_count(0)
    assert card.evaluate(
        """card => {
            const bounds = card.getBoundingClientRect();
            return [...card.querySelectorAll('.session-active, .session-end')].every(el => {
                const box = el.getBoundingClientRect();
                return box.width && box.height && box.left >= bounds.left && box.right <= bounds.right
                    && box.top >= bounds.top && box.bottom <= bounds.bottom;
            });
        }"""
    )


@pytest.mark.parametrize("width", [320, 360, 390, 414])
def test_the_first_list_after_an_exchange_keeps_the_live_row_actionable(
    app: AppHarness, width: int,
) -> None:
    app.page.set_viewport_size({"width": width, "height": 844})
    _new_exchange(app)
    row = _session("new", title="Opening words", preview="Welcome back", turn_count=2, ended_at=None)
    app.break_endpoint("/api/sessions/new/finalize", 409)
    _open_list(app, [row, _session("old")])
    _expect_active(app)
    # Finalization is asynchronous. The next list can still have a null end time.
    with (
        app.page.expect_request("**/api/voice/disconnect?*", timeout=2500) as request,
        app.page.expect_request("**/api/sessions/new/finalize", timeout=2000),
    ):
        app.page.locator(".session-end").click()
    assert "pc_id=test-pc" in request.value.url
    expect(app.page.locator("#chat")).not_to_contain_text("Welcome back")
    expect(app.page.locator(".session-end")).to_have_count(0)


@pytest.mark.parametrize("live", [True, False])
def test_reopening_history_while_end_is_saving_keeps_the_conversation_ended(
    app: AppHarness, live: bool,
) -> None:
    app.page.set_viewport_size({"width": 360, "height": 800})
    if live:
        _new_exchange(app)
        app.break_endpoint("/api/sessions/new/finalize", 409)
    else:
        app.api["/api/sessions/new/finalize"] = {"status": "finalizing"}
    rows = [_session("new", ended_at=None, turn_count=10), _session("other", ended_at=None)]
    _open_list(app, rows)
    card = app.page.locator(".session-row[data-session-id='new']")
    card.locator(".session-end").click()
    expect(app.page.locator(".toast")).to_contain_text("Conversation ended")
    expect(card.locator(".session-end")).to_have_count(0)
    for _ in range(2):
        app.page.locator("#sessions-close").click()
        with app.page.expect_response("**/api/sessions"):
            _open_list(app, rows)
        app.page.wait_for_function("!document.querySelector('#session-list').hasAttribute('aria-busy')")
        expect(card).to_contain_text("10 messages")
        expect(card.locator(".session-active, .session-end")).to_have_count(0, timeout=700)
        expect(app.page.locator(".session-row[data-session-id='other'] .session-end")).to_be_visible()
    app.api["/api/sessions"] = {"sessions": [_session("new")]}
    app.page.evaluate("Sessions.refresh()")
    expect(card.locator(".session-end")).to_have_count(0)
    app.api["/api/sessions"] = {"sessions": rows}
    app.page.evaluate("Sessions.refresh()")
    expect(card.locator(".session-end")).to_be_visible()


def test_a_confirmed_resume_supersedes_a_pending_end_before_the_list_returns(app: AppHarness) -> None:
    app.api["/api/sessions/new/finalize"] = {"status": "finalizing"}
    _open_list(app, [_session("new", ended_at=None)])
    app.page.locator(".session-end").click()
    expect(app.page.locator(".session-end")).to_have_count(0)
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": "new", "resumed": True}
    app.page.evaluate("startConversation({sessionId: 'new'})")
    app.drive("connected")
    app.open_channel()
    app.hang("/api/sessions")
    with app.page.expect_request("**/api/sessions"):
        app.receive({"type": "session", "session_id": "new", "resumed": True, "turns": []})
    _expect_active(app)


def test_end_wins_while_the_connect_label_still_says_resume(app: AppHarness) -> None:
    _new_exchange(app)
    app.break_endpoint("/api/sessions/new/finalize", 409)
    rows = [_session("new", ended_at=None, turn_count=10)]
    _open_list(app, rows)
    app.hang("/api/resumable")
    with app.page.expect_request("**/api/resumable"):
        app.page.locator(".session-end").click()
    expect(app.page.locator(".toast")).to_contain_text("Conversation ended")
    expect(app.page.locator(".session-active, .session-end")).to_have_count(0, timeout=800)
    app.answer_held("/api/resumable", {"session_id": "new"})
    app.page.locator("#sessions-close").click()
    with app.page.expect_request("**/api/offer?*") as offer:
        app.type_message("Start somewhere else")
    assert "new_session=1" in offer.value.url
    assert "session_id=new" not in offer.value.url


@pytest.mark.parametrize("late", [False, True])
def test_reconnecting_updates_the_already_open_list(app: AppHarness, late: bool) -> None:
    _new_exchange(app)
    app.hang("/api/offer")
    with app.page.expect_request("**/api/offer?*") as request:
        app.page.evaluate(
            """async () => {
                for (const hidden of [true, false]) {
                    Object.defineProperty(document, "hidden", {configurable: true, value: hidden});
                    Object.defineProperty(document, "visibilityState", {
                        configurable: true, value: hidden ? "hidden" : "visible",
                    });
                    if (hidden) {
                        window.dispatchEvent(new PageTransitionEvent("pagehide"));
                    } else {
                        document.dispatchEvent(new Event("visibilitychange"));
                    }
                    await hiddenPageDisconnect;
                }
            }"""
        )
    assert "session=new" in request.value.url
    page = app.page
    others = [_session(f"old-{n}") for n in range(12)]
    row = _session("new", title="Opening words", turn_count=10)
    if late:
        app.hang("/api/sessions")
        with page.expect_request("**/api/sessions"):
            page.locator("#history").click()
        app.hung.discard("/api/sessions")
    else:
        _open_list(app, [row, *others])
        expect(page.locator(".session-title").first).to_have_text("Opening words")
        page.locator("#session-search").fill("talked")
        page.wait_for_function("() => !document.querySelector('#session-count').classList.contains('stale')")
        page.locator("#session-list").evaluate("list => list.scrollTop = 175")
    expect(page.locator(".session-end")).to_have_count(0)
    app.api["/api/sessions"] = {
        "sessions": [{**row, "title": "Generated title", "ended_at": None}, *others],
    }
    turns = [
        {
            "id": n, "session_id": "new", "role": "user" if n % 2 else "assistant",
            "modality": "voice", "text": f"Voice message {n}", "language": "en",
            "has_audio": True, "audio_duration_ms": 2500,
        }
        for n in range(1, 11)
    ]
    resumed = {"session_id": "new", "resumed": True, "turns": turns}
    app.answer_held("/api/offer", {**app.api["/api/offer"], **resumed})
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    app.receive({"type": "session", **resumed})
    expect(page.locator("#chat .play-button")).to_have_count(10)
    _expect_active(app)
    if late:
        with page.expect_response("**/api/sessions") as response:
            app.answer_held("/api/sessions", {"sessions": [row, *others]})
        response.value.finished()
        page.evaluate("() => new Promise(resolve => requestAnimationFrame(resolve))")
    else:
        expect(page.locator("#session-search")).to_have_value("talked")
        assert page.locator("#session-list").evaluate("list => list.scrollTop") == 175
    expect(page.locator(".session-title").first).to_have_text("Generated title", timeout=1500)
    _expect_active(app)
    app.screenshot("sessions-resumed", ".session-row[data-session-id='new']")


def test_end_on_a_different_device_cannot_hang_up_this_peer(app: AppHarness) -> None:
    _new_exchange(app)
    app.break_endpoint("/api/sessions/away/finalize", 409)
    _open_list(app, [_session("new", ended_at=None), _session("away", ended_at=None)])
    app.page.locator(".session-row[data-session-id='away'] .session-end").click()
    warning = app.page.evaluate("() => window.I18n.t('endFailed')")
    expect(app.page.locator(".toast")).to_contain_text(warning, timeout=1500)
    expect(app.page.locator("#chat")).to_contain_text("Welcome back")


def test_resume_in_the_desktop_rail_keeps_a_rename_in_progress(app: AppHarness) -> None:
    app.api["/api/sessions"] = {"sessions": [_session("new"), _session("old")]}
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": "new"}
    app.page.set_viewport_size({"width": 1280, "height": 800})
    app.attempt_conversation()
    app.drive("connected")
    app.open_channel()
    app.page.locator(".session-card").last.press("F2")
    field = app.page.locator(".session-rename-input")
    field.fill("Still typing")
    app.api["/api/sessions"] = {"sessions": [_session("new", ended_at=None), _session("old")]}
    with app.page.expect_response("**/api/sessions"):
        app.receive({"type": "session", "session_id": "new", "resumed": True, "turns": []})
    app.page.wait_for_function("() => !document.querySelector('#session-list').hasAttribute('aria-busy')")
    expect(field).to_be_focused(timeout=1500)
    expect(field).to_have_value("Still typing")
    app.api["/api/sessions/old"] = {"title": "Still typing"}
    field.press("Enter")
    expect(app.page.locator(".session-title").last).to_have_text("Still typing")
    _expect_active(app)


def test_a_pending_list_cannot_undo_an_idle_end(app: AppHarness) -> None:
    _new_exchange(app)
    rows = [_session("new", ended_at=None), _session("away", ended_at=None)]
    _open_list(app, rows)
    app.hang("/api/sessions")
    with app.page.expect_request("**/api/sessions"):
        app.receive({"type": "session", "session_id": "new", "resumed": True, "turns": []})
    app.api["/api/sessions/away/finalize"] = {"status": "finalizing"}
    end = app.page.locator(".session-row[data-session-id='away'] .session-end")
    end.click()
    expect(end).to_have_count(0)
    with app.page.expect_response("**/api/sessions") as response:
        app.answer_held("/api/sessions", {"sessions": rows})
    response.value.finished()
    app.page.evaluate("() => new Promise(resolve => requestAnimationFrame(resolve))")
    expect(end).to_have_count(0, timeout=1000)
    _expect_active(app)


def test_a_failed_resume_does_not_mark_an_ended_conversation_active(app: AppHarness) -> None:
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": "new", "resumed": True}
    app.attempt_conversation()
    app.hang("/api/offer")
    app.drive("failed")
    _open_list(app, [_session("new")])
    expect(app.page.locator(".session-title")).to_have_text("Conversation new")
    expect(app.page.locator(".session-active, .session-end")).to_have_count(0)


@pytest.mark.parametrize("width", [320, 360, 390, 414])
def test_a_live_session_wins_over_an_ended_snapshot_even_if_refresh_stalls(
    app: AppHarness, width: int,
) -> None:
    app.page.set_viewport_size({"width": width, "height": 844})
    rows = [_session("new", turn_count=14), _session("old")]
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": "new", "resumed": True}
    app.attempt_conversation()
    _open_list(app, rows)
    expect(app.page.locator(".session-end")).to_have_count(0)
    app.drive("connected")
    app.open_channel()
    app.hang("/api/sessions")
    with app.page.expect_request("**/api/sessions"):
        app.receive({"type": "session", "session_id": "new", "resumed": True, "turns": []})
    _expect_active(app)
    app.answer_held("/api/sessions", {"sessions": rows})
    app.page.wait_for_function("() => !document.querySelector('#session-list').hasAttribute('aria-busy')")
    _expect_active(app)
    app.page.keyboard.press("Escape")
    app.hung.discard("/api/sessions")
    _open_list(app, rows)
    _expect_active(app)


def test_a_live_frame_received_before_opening_the_drawer_survives_a_stale_list(app: AppHarness) -> None:
    _new_exchange(app)
    app.break_endpoint("/api/sessions/new/finalize", 409)
    _open_list(app, [_session("new", turn_count=14), _session("old")])
    _expect_active(app)
    with app.page.expect_request("**/api/voice/disconnect?*"):
        app.page.locator(".session-end").click()
    expect(app.page.locator(".session-active, .session-end")).to_have_count(0)


@pytest.mark.parametrize("width", [320, 360, 390, 414])
def test_cold_send_appears_before_the_peer_assigns_a_session(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 780})
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": None}
    app.api["/api/sessions"] = {"sessions": []}
    app.page.locator("#text-toggle").click()
    app.page.locator("#text").fill("Opening words")
    first = app.page.evaluate("""() => {
        document.querySelector('#send').click();
        document.querySelector('#history').click();
        return document.querySelector('#session-list').textContent;
    }""")
    assert "Opening words" in first
    assert "Connecting…" in first
    app.await_connection_attempt()
    row = app.page.locator(".session-row").filter(has_text="Opening words")
    expect(row).to_be_visible()
    assert row.get_attribute("data-session-id") is None
    assert row.locator(".session-meta").evaluate("meta => meta.scrollWidth <= meta.clientWidth")
    expect(row.locator(".session-active, button")).to_have_count(0)
    app.drive("connected")
    app.open_channel()
    expect(row).to_contain_text("Connecting…")
    app.hang("/api/sessions")
    with app.page.expect_request("**/api/sessions"):
        app.receive({"type": "session", "session_id": "new", "turns": []})
    _expect_active(app)
    expect(row).to_have_count(1)
    app.answer_held("/api/sessions", {"sessions": [
        _session("new", title="Stored title", ended_at=None, turn_count=1),
    ]})
    expect(app.page.locator(".session-title")).to_have_text("Stored title")
    _expect_active(app)


@pytest.mark.parametrize("cause", ["failed", "closed", "refused", "account"])
def test_cold_send_cannot_leave_a_phantom_or_replace_another_live_row(
    app: AppHarness, cause: str,
) -> None:
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": None}
    app.type_message("Opening words")
    app.await_connection_attempt()
    app.hang("/api/offer")
    _open_list(app, [_session("away", ended_at=None)])
    away = app.page.locator(".session-row[data-session-id='away']")
    expect(away.locator(".session-active")).to_have_count(1)
    row = app.page.locator(".session-row").filter(has_text="Opening words")
    expect(row).to_contain_text("Connecting…")
    if cause == "failed":
        app.drive("failed")
    else:
        app.drive("connected")
        app.open_channel()
        if cause == "closed":
            app.close_channel()
        elif cause == "refused":
            app.receive({"type": "user_text_refused", "text": "Opening words"})
        else:
            app.page.evaluate("() => document.dispatchEvent(new Event('therapy:account-changed'))")
            expect(row).to_have_count(0)
            app.receive({"type": "session", "session_id": "new", "turns": []})
    expect(row).to_have_count(0)
    expect(away.locator(".session-end")).to_have_count(1)
    app.page.keyboard.press("Escape")
    _open_list(app, [_session("away", ended_at=None)])
    expect(app.page.locator(".session-title")).to_have_text("Conversation away")


def test_resume_refreshes_the_stored_card_while_a_cold_send_awaits_its_echo(app: AppHarness) -> None:
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": None}
    app.type_message("Opening words")
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    _open_list(app, [_session("old")])
    app.hang("/api/sessions")
    with app.page.expect_request("**/api/sessions"):
        app.receive({"type": "session", "session_id": "new", "turns": []})
    _expect_active(app)
    app.hung.discard("/api/sessions")
    app.api["/api/sessions"] = {"sessions": [_session("new", title="Stored title")]}
    app.receive({"type": "session", "session_id": "new", "turns": [], "resumed": True})
    title = app.page.locator(".session-row[data-session-id='new'] .session-title")
    expect(title).to_have_text("Stored title", timeout=1500)
    app.answer_held("/api/sessions", {"sessions": [_session("old")]})
    _expect_active(app)


@pytest.mark.parametrize(("locale", "active"), [("pt", "Ativa"), ("es", "Activa")])
def test_docked_history_shows_a_cold_send_without_reopening(
    app: AppHarness, locale: str, active: str,
) -> None:
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": None}
    app.api["/api/sessions"] = {"sessions": []}
    app.page.set_viewport_size({"width": 1280, "height": 800})
    app.page.evaluate("(locale) => window.I18n.setLocale(locale)", locale)
    app.type_message("Opening words")
    row = app.page.locator(".session-row").filter(has_text="Opening words")
    expect(row).to_contain_text("Conectando…")
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    app.receive({"type": "session", "session_id": "new", "turns": []})
    expect(row.locator(".session-active")).to_have_text(active)
    expect(row.locator(".session-end")).to_be_visible()
    app.receive({"type": "user_text_refused", "text": "Opening words"})
    expect(row).to_have_count(0)


@pytest.mark.parametrize("width", [320, 360, 390, 414])
def test_drawer_shows_the_first_sent_turn_before_the_store_lists_it(
    app: AppHarness, width: int,
) -> None:
    app.page.set_viewport_size({"width": width, "height": 780})
    _new_conversation(app)
    app.type_message("Opening words")
    sent = next(m for m in app.sent() if m.get("type") == "user_text")
    _open_list(app, [_session("old")])
    _expect_active(app)
    current = app.page.locator(".session-row[data-session-id='new']")
    expect(current).to_contain_text("Opening words")
    app.api["/api/sessions"] = {"sessions": [
        _session("new", title="Stored title", ended_at=None, turn_count=1), _session("old"),
    ]}
    app.receive({
        "type": "transcript", "role": "user", "modality": "text", "row_id": 1,
        "text": "Opening words", "client_turn_id": sent["client_turn_id"],
    })
    expect(current.locator(".session-title")).to_have_text("Stored title")
    expect(current).to_have_count(1)
    _expect_active(app)


def test_delayed_first_voice_turn_refreshes_only_its_own_open_drawer(app: AppHarness) -> None:
    _new_conversation(app)
    _open_list(app, [_session("old")])
    expect(app.page.locator(".session-active")).to_have_count(0)
    frame: dict[str, object] = {
        "type": "transcript", "role": "user", "modality": "voice",
        "text": "First spoken message", "turn_id": "voice-one", "session_id": "new",
    }
    app.receive({**frame, "session_id": "old"})
    app.receive({**frame, "pc_id": "previous-peer"})
    expect(app.page.locator(".session-active")).to_have_count(0)
    app.api["/api/sessions"] = {"sessions": [
        _session("new", title="Stored voice", ended_at=None, turn_count=1), _session("old"),
    ]}
    app.receive(frame)
    _expect_active(app)
    expect(app.page.locator(".session-row[data-session-id='new'] .session-title")).to_have_text(
        "Stored voice"
    )


def test_first_echo_overtakes_a_stalled_list_and_keeps_the_stored_card(app: AppHarness) -> None:
    _new_conversation(app)
    app.type_message("Opening words")
    app.hang("/api/sessions")
    with app.page.expect_request("**/api/sessions"):
        app.page.locator("#history").click()
    _expect_active(app)
    app.hung.discard("/api/sessions")
    app.api["/api/sessions"] = {"sessions": [
        _session("new", title="Stored title", ended_at=None, turn_count=1), _session("old"),
    ]}
    with app.page.expect_response("**/api/sessions"):
        app.receive({"type": "transcript", "session_id": "new", "role": "user", "text": "Opening words"})
    with app.page.expect_response("**/api/sessions") as response:
        app.answer_held("/api/sessions", {"sessions": [_session("old")]})
    response.value.finished()
    app.page.evaluate("() => new Promise(resolve => requestAnimationFrame(resolve))")
    _expect_active(app)
    stored = app.page.locator(".session-row[data-session-id='new']")
    expect(stored.locator(".session-title")).to_have_text("Stored title")
    expect(stored.locator(".pin")).to_have_count(1)


def test_refusal_removes_the_unstored_row_while_the_drawer_is_open(app: AppHarness) -> None:
    _new_conversation(app)
    app.type_message("Opening words")
    _open_list(app, [_session("old")])
    _expect_active(app)
    app.receive({"type": "user_text_refused", "text": "Opening words"})
    expect(app.page.locator(".session-row[data-session-id='new']")).to_have_count(0)
    expect(app.page.locator(".session-active")).to_have_count(0)
