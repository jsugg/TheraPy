import re
from datetime import UTC, datetime, timedelta

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.e2e.pwa_helpers import dispatch_event as _dispatch_event
from therapy.observability.interactions import require_json_object


def test_redesign_foundation_sheet_toast_and_pt_layout(
    page: Page, e2e_server: str
) -> None:
    console_errors: list[str] = []
    page.on(
        "console",
        lambda message: (
            console_errors.append(message.text) if message.type == "error" else None
        ),
    )
    page.on("pageerror", lambda error: console_errors.append(str(error)))
    page.set_viewport_size({"width": 390, "height": 844})
    page.add_init_script("localStorage.setItem('uiLanguage', 'pt')")
    page.goto(f"{e2e_server}/")
    expect(page.locator("#network-banner")).to_be_hidden()
    cycle = page.evaluate(
        """() => {
        // Each state through the input that actually produces it. The transport
        // owns the first two and overrides the companion while it holds them,
        // so asking `setPresence` for "offline" from a live conversation — or
        // for "listening" from a dead one — renders whatever the transport says
        // and tests nothing.
        const reach = (state) => {
            if (state === "offline") {
                window.Transport.observe({ online: false, peer: null, channel: null });
            } else if (state === "connecting") {
                window.Transport.observe({ online: true, peer: "connecting", channel: null });
            } else {
                window.Transport.observe({ online: true, peer: "connected", channel: "open" });
                window.Companion.setPresence(state);
            }
        };
        return ["offline", "connecting", "listening", "thinking", "speaking", "mic-off"]
            .map((state) => {
                reach(state);
                return {
                    state: document.getElementById("presence").dataset.presence,
                    compactState: document.getElementById("avatar-chip-frame").dataset.presence,
                    height: document.querySelector(".app-header").getBoundingClientRect().height,
                    animation: getComputedStyle(document.querySelector("#avatar-frame .breath-ring")).animationName,
                    borderStyle: getComputedStyle(document.querySelector("#avatar-frame .breath-ring")).borderTopStyle,
                };
            });
    }"""
    )
    assert [entry["state"] for entry in cycle] == [
        "offline",
        "connecting",
        "listening",
        "thinking",
        "speaking",
        "mic-off",
    ]
    assert [entry["compactState"] for entry in cycle] == [
        entry["state"] for entry in cycle
    ]
    assert len({round(entry["height"], 2) for entry in cycle}) == 1
    assert cycle[0]["borderStyle"] == "dashed"
    assert cycle[1]["animation"] == "ring-sweep"
    assert cycle[2]["animation"] == "none"
    assert cycle[3]["animation"] == "ring-think"
    assert cycle[4]["animation"] == "ring-breathe"
    assert cycle[5]["animation"] == "ring-drift"
    expect(page.locator("#network-banner")).to_be_hidden()

    page.wait_for_load_state("networkidle")
    page.context.set_offline(True)
    expect(page.locator("#network-banner")).to_contain_text("offline")
    expect(page.locator("#mic")).to_be_disabled()
    page.context.set_offline(False)
    expect(page.locator("#network-banner")).to_be_hidden()
    expect(page.locator("#mic")).to_be_enabled()

    assert (
        page.locator("#chat").evaluate(
            "element => getComputedStyle(element).overscrollBehaviorY"
        )
        == "contain"
    )
    page.keyboard.press("Control+k")
    expect(page.locator("#sessions-panel")).to_be_visible()
    expect(page.locator("#sessions-title")).to_have_text("Conversas")
    expect(page.locator("#session-search")).to_be_focused()  # touch off → pointer:fine
    page.keyboard.press("Escape")
    expect(page.locator("#sessions-panel")).to_be_hidden()
    page.locator("#history").focus()

    page.evaluate(
        """() => {
            window.__sheetResult = "pending";
            window.Sheet.open({
                title: "Excluir esta conversa?",
                subtitle: "Autoconhecimento, aprendizagem e estabilidade emocional",
                options: [{
                    id: "keep",
                    label: "Excluir conversa",
                    description: "Remove a transcrição e o áudio. As percepções já extraídas permanecem na memória.",
                    tone: "danger",
                }, {
                    id: "forget",
                    label: "Excluir e esquecer",
                    description: "Também apaga as percepções que vieram somente desta conversa. Não pode ser desfeito.",
                    tone: "danger-hard",
                }],
                cancelLabel: "Cancelar",
            }).then((value) => { window.__sheetResult = value; });
        }"""
    )

    sheet = page.locator(".sheet")
    expect(sheet).to_be_visible()
    expect(sheet.locator("button").first).to_be_focused()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

    page.keyboard.press("Escape")
    expect(sheet).to_be_hidden()
    expect(page.locator("#history")).to_be_focused()
    assert page.evaluate("window.__sheetResult") is None

    page.evaluate(
        """() => {
            window.__undoCalled = false;
            window.Toast.show({
                message: "Conversa excluída",
                undoLabel: "Desfazer",
                onUndo: () => { window.__undoCalled = true; },
            });
        }"""
    )
    expect(page.locator(".toast")).to_be_visible()
    page.locator(".toast .undo").click()
    assert page.evaluate("window.__undoCalled") is True
    page.locator("#more").click()
    page.locator('.sheet .opt[data-id="memory"]').click()
    expect(page.locator("#model-workspace")).to_be_visible()
    expect(page.locator(".app-header")).to_be_hidden()
    expect(page.locator(".companion-portrait")).to_be_hidden()
    expect(page.locator("#memory-tabs")).to_contain_text("Memórias")
    expect(page.locator("#memory-tabs")).to_contain_text("Seus dados")
    # The header carries scale and the one number that asks for action; the
    # shared-brain explanation is a first-visit note, not permanent chrome.
    expect(page.locator("#model-subtitle")).to_contain_text("aprendida")
    expect(page.locator("#memory-note")).to_contain_text("compartilham uma memória")
    # One row of tabs: "Reaching out" used to wrap and leave the strip ragged.
    tabs_box = page.locator("#memory-tabs").bounding_box()
    assert tabs_box is not None
    assert tabs_box["height"] < 60, f"the tab strip wrapped: {tabs_box}"
    # Type filtering lives on the constellation now, so that chip row is gone.
    assert page.locator("#graph-type-chips").count() == 0
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert console_errors == []


def test_avatar_picker_swaps_and_persists_selected_skin(
    page: Page, e2e_server: str
) -> None:
    page.goto(f"{e2e_server}/")

    loaded = page.evaluate(
        """() => {
            const img = document.getElementById('avatar');
            return { w: img.naturalWidth, src: img.currentSrc || img.src };
        }"""
    )
    assert loaded["w"] > 0, "avatar portrait did not decode"
    assert "/avatars/luna/" in loaded["src"], loaded["src"]

    page.locator("#avatar-pick").click()
    sheet = page.locator(".sheet")
    expect(sheet).to_be_visible()
    expect(sheet.locator(".opt.persona")).to_have_count(2)

    sheet.locator('.opt.persona[data-id="alder"]').click()
    page.wait_for_function(
        """() => {
            const img = document.getElementById('avatar');
            return (img.currentSrc || img.src).includes('/avatars/alder/');
        }""",
        timeout=10_000,
    )
    assert page.evaluate("() => localStorage.getItem('avatar')") == "alder"

    page.evaluate("() => localStorage.setItem('avatar', 'rowan')")
    page.reload()
    page.wait_for_function(
        """() => {
            const img = document.getElementById('avatar');
            return (img.currentSrc || img.src).includes('/avatars/alder/');
        }""",
        timeout=10_000,
    )


def test_focus_mode_opens_scroll_locks_and_closes(page: Page, e2e_server: str) -> None:
    # Tapping the portrait enters the immersive, voice-first fullscreen view
    # (phase C). No WebRTC needed — it's presentation over the always-on
    # companion; barge-in still works by speaking, so there is no interrupt
    # control to assert. Here we prove the overlay opens, decodes, scroll-locks
    # the page behind, and closes on Escape.
    page.goto(f"{e2e_server}/")

    overlay = page.locator("#focus-mode")
    expect(overlay).to_be_hidden()

    page.locator("#avatar-frame").click()
    expect(overlay).to_be_visible()
    expect(page.locator("#focus-exit")).to_be_visible()

    # The big portrait actually decodes and mirrors the current avatar.
    focus_avatar = page.evaluate(
        """() => {
            const i = document.getElementById('focus-avatar');
            return { w: i.naturalWidth, src: i.currentSrc || i.src };
        }"""
    )
    assert focus_avatar["w"] > 0, "focus portrait did not decode"
    assert "/avatars/luna/" in focus_avatar["src"], focus_avatar["src"]

    label = page.evaluate(
        "() => document.getElementById('focus-presence').textContent.trim()"
    )
    assert label, "focus presence label is empty"

    # The page behind is scroll-locked while focus mode is open.
    assert page.evaluate(
        "() => document.documentElement.classList.contains('focus-active')"
    )

    # Escape leaves focus mode and releases the scroll lock.
    page.keyboard.press("Escape")
    expect(overlay).to_be_hidden()
    assert not page.evaluate(
        "() => document.documentElement.classList.contains('focus-active')"
    )


def test_sessions_slideover_overlays_and_restores_focus(
    page: Page, e2e_server: str
) -> None:
    page.goto(f"{e2e_server}/")
    expect(page.locator("#mic")).to_be_visible()

    page.locator("#history").click()
    expect(page.locator("#sessions-panel")).to_be_visible()
    expect(page.locator("#sessions-scrim")).to_be_visible()
    expect(page.locator("#session-new")).to_be_visible()
    expect(page.locator("#composer")).to_be_visible()
    expect(page.locator("#mic")).to_be_visible()
    # The built-in `page` leaves touch off, so `(pointer: fine)` holds and the
    # field keeps the autofocus shortcut. The touch half of that gate is
    # `test_conversations_menu_does_not_raise_the_keyboard_on_touch`.
    expect(page.locator("#session-search")).to_be_focused()

    page.keyboard.press("Escape")
    expect(page.locator("#sessions-panel")).to_be_hidden()
    expect(page.locator("#history")).to_be_focused()


def test_conversations_menu_does_not_raise_the_keyboard_on_touch(
    touch_page: Page, e2e_server: str
) -> None:
    """On a phone the list is the content; the keyboard must not cover it.

    Autofocusing the field opened the on-screen keyboard over roughly half the
    viewport before a single conversation was visible. Focus goes to the panel
    instead — which also keeps the focus trap intact, since a slide-over whose
    focus sits on `body` traps nothing.
    """
    page = touch_page
    page.goto(f"{e2e_server}/")
    expect(page.locator("#mic")).to_be_visible()
    assert page.evaluate("() => matchMedia('(pointer: coarse)').matches"), (
        "this fixture is meant to emulate a touch device"
    )

    page.locator("#history").click()
    expect(page.locator("#sessions-panel")).to_be_visible()
    expect(page.locator("#session-search")).not_to_be_focused()
    expect(page.locator("#sessions-panel")).to_be_focused()
    # Still reachable — this moves the field, it does not remove it.
    expect(page.locator("#session-search")).to_be_visible()


@pytest.mark.block_service_worker
def test_sessions_slideover_search_rename_delete_and_open(
    page: Page, e2e_server: str
) -> None:
    console_errors: list[str] = []
    page.on(
        "console",
        lambda message: (
            console_errors.append(message.text) if message.type == "error" else None
        ),
    )
    now = datetime.now(UTC)
    sessions: list[dict[str, object]] = [
        {
            "id": "today",
            "title": "Today title",
            "started_at": now.isoformat(),
            "ended_at": now.isoformat(),
            "turn_count": 1,
            "preview": "Last message preview",
        },
        {
            "id": "yesterday",
            "title": "Yesterday title",
            "started_at": (now - timedelta(days=1)).isoformat(),
            "ended_at": (now - timedelta(days=1)).isoformat(),
            "turn_count": 2,
            "preview": "Earlier preview",
        },
        {
            "id": "earlier",
            "title": "Older title",
            "started_at": (now - timedelta(days=10)).isoformat(),
            "ended_at": (now - timedelta(days=10)).isoformat(),
            "turn_count": 3,
            "preview": "Old preview",
        },
    ]
    mutations: list[tuple[str, str, object]] = []

    def sessions_api(route: Route) -> None:
        request = route.request
        if request.method == "GET":
            route.fulfill(json={"sessions": sessions})
            return
        if request.method == "PATCH":
            body = require_json_object(request.post_data_json, "session patch body")
            title = str(body["title"])
            sessions[0]["title"] = title
            mutations.append(("PATCH", request.url, body))
            route.fulfill(json={"title": title})
            return
        mutations.append((request.method, request.url, None))
        route.fulfill(json={"deleted": request.url})

    page.route(re.compile(r".*/api/sessions(?:/[^?]+)?(?:\?.*)?$"), sessions_api)
    page.add_init_script(
        """
        window.__openedSession = null;
        document.addEventListener("therapy:session-open", (event) => {
          window.__openedSession = event.detail.sessionId;
          event.stopImmediatePropagation();
        }, true);
        """
    )
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{e2e_server}/")
    expect(page.locator("#mic")).to_be_visible()
    page.locator("#history").click()
    expect(page.locator("#sessions-panel")).to_be_visible()

    expect(page.locator(".session-row")).to_have_count(3)
    expect(page.locator(".session-preview").first).to_have_text("Last message preview")
    expect(page.locator(".session-meta").first).to_contain_text("1 message")

    search = page.locator("#session-search")
    clear = page.locator("#session-search-clear")
    count = page.locator("#session-count")
    # Idle: the field is just a field. Both affordances belong to an active
    # query, so neither may take space (or an accessibility name) before one.
    expect(clear).to_be_hidden()
    expect(count).to_be_hidden()

    search.fill("Yesterday")
    expect(page.locator(".session-row")).to_have_count(1)
    expect(clear).to_be_visible()
    # Settles undimmed on the real figure. Mid-debounce it is deliberately one
    # keystroke behind and dimmed rather than flashing a wrong number.
    expect(count).to_have_text("1 result")
    expect(count).not_to_have_class(re.compile(r"\bstale\b"))

    clear.click()
    expect(page.locator(".session-row")).to_have_count(3)
    expect(search).to_have_value("")
    expect(search).to_be_focused()
    expect(clear).to_be_hidden()
    expect(count).to_be_hidden()

    # No match: the way out is a control, and Escape unwinds the query before
    # it unwinds the panel.
    search.fill("nothingmatchesthis")
    expect(page.locator(".sessions-empty")).to_contain_text("nothingmatchesthis")
    expect(count).to_have_text("0 results")
    expect(page.locator(".sessions-empty-action")).to_be_visible()
    search.focus()
    page.keyboard.press("Escape")
    expect(search).to_have_value("")
    expect(page.locator("#sessions-panel")).to_be_visible()
    expect(page.locator(".session-row")).to_have_count(3)

    card = page.locator('[data-session-id="today"] .session-card')
    box = card.bounding_box()
    assert box is not None
    _dispatch_event(
        card,
        "pointerdown",
        {
            "pointerId": 1,
            "isPrimary": True,
            "button": 0,
            "clientX": box["x"] + 30,
            "clientY": box["y"] + 30,
        },
    )
    rename = page.locator(".session-rename-input")
    # Same hold-on-observable pattern as the other long-press: release only
    # once the editor proves the LONG_PRESS_MS timer fired.
    try:
        expect(rename).to_be_visible(timeout=3_000)
    finally:
        _dispatch_event(
            card,
            "pointerup",
            {
                "pointerId": 1,
                "isPrimary": True,
                "button": 0,
                "clientX": box["x"] + 30,
                "clientY": box["y"] + 30,
            },
        )
    rename.fill("Renamed conversation")
    with page.expect_request("**/api/sessions/today") as rename_request:
        rename.press("Enter")
    page.wait_for_timeout(100)
    assert not console_errors, console_errors
    expect(page.locator('[data-session-id="today"] .session-title')).to_have_text(
        "Renamed conversation"
    )
    assert rename_request.value.method == "PATCH"
    assert require_json_object(rename_request.value.post_data_json, "rename body") == {
        "title": "Renamed conversation"
    }

    card = page.locator('[data-session-id="today"] .session-card')
    box = card.bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] - 20, box["y"] + 30)
    page.mouse.down()
    page.mouse.move(box["x"] + 10, box["y"] + 30, steps=8)
    page.mouse.up()
    page.locator('[data-session-id="today"] .delete').click()
    page.locator('.sheet .opt[data-id="keep_knowledge"]').click()
    expect(page.locator(".toast .undo")).to_be_visible()
    assert not [item for item in mutations if item[0] == "DELETE"]
    page.locator(".toast .undo").click()
    expect(page.locator('[data-session-id="today"]')).to_be_visible()

    card = page.locator('[data-session-id="earlier"] .session-card')
    box = card.bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] - 20, box["y"] + 30)
    page.mouse.down()
    page.mouse.move(box["x"] + 10, box["y"] + 30, steps=8)
    page.mouse.up()
    page.locator('[data-session-id="earlier"] .delete').click()
    with page.expect_request(
        "**/api/sessions/earlier?mode=remove_derived"
    ) as delete_request:
        page.locator('.sheet .opt[data-id="remove_derived"]').click()
    assert delete_request.value.method == "DELETE"
    page.wait_for_function("() => !document.querySelector('[data-session-id=earlier]')")

    card = page.locator('[data-session-id="today"] .session-card')
    card.click()
    assert page.evaluate("() => window.__openedSession") == "today"
    expect(page.locator("#sessions-panel")).to_be_hidden()
    assert page.locator("#session-detail").count() == 0

    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
