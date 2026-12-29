"""More menu navigation stack, Back affordances, and browser Back handling.

Opening any sub-sheet, workspace, core dialog, or registered extension dialog
from the More menu keeps More as the parent level:

- Sub-sheets show a localized Back button in the header; picking an option
  applies the setting and returns to More with the refreshed value; Back
  returns to More without changing the setting; Cancel / Escape / scrim exit
  all the way to chat.
- Dialogs and workspaces opened from More show a standardized Back button via
  window.TherapyMore.attachBack that closes the section and reopens More,
  while Close / Escape exits straight to chat. Opening the same surfaces
  directly outside More never shows Back and never reopens More.
- Browser / Android Back (popstate) pops one level at a time (section -> More
  -> chat) without altering location.hash or leaving stale history entries.
"""

from __future__ import annotations

import json
import os
from typing import cast

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import ORIGIN, AppHarness, wait_for_client
from tests.suites.dom.test_mobile_settings_and_crisis import (
    dom_browser as dom_browser,
)
from tests.suites.dom.test_owner_invites_and_accounts import (
    FakeOwnerServer,
    _gated_index,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

LEGACY = bool(os.getenv("THERAPY_DOM_CAPTURE_V61"))
BACK_LABELS = {"en": "Back", "es": "Atrás", "pt": "Voltar"}
MORE_TITLES = {"en": "More", "es": "Más", "pt": "Mais"}
VIEWPORTS = [320, 360, 390, 414, 1280]

_CHECK_HEADER_LAYOUT = """(selector) => {
  const issues = [];
  const doc = document.documentElement;
  if (doc.scrollWidth > doc.clientWidth + 0.5) {
    issues.push(`page horizontal overflow ${doc.scrollWidth} > ${doc.clientWidth}`);
  }
  const container = document.querySelector(selector);
  if (!container) return [`missing container ${selector}`];
  const outer = container.getBoundingClientRect();
  if (outer.left < -0.5 || outer.right > window.innerWidth + 0.5) {
    issues.push(`${selector} leaves viewport [${outer.left}, ${outer.right}]`);
  }
  const back = container.querySelector('[data-more-back]');
  if (!back || !back.checkVisibility()) {
    return [`${selector} missing visible [data-more-back]`];
  }
  const backBox = back.getBoundingClientRect();
  if (backBox.width < 43.5 || backBox.height < 43.5) {
    issues.push(`${selector} back target too small: ${backBox.width}x${backBox.height}`);
  }
  const parent = back.parentElement;
  const parentBox = parent.getBoundingClientRect();
  if (
    backBox.left < parentBox.left - 0.5 ||
    backBox.right > parentBox.right + 0.5 ||
    backBox.top < parentBox.top - 0.5 ||
    backBox.bottom > parentBox.bottom + 0.5
  ) {
    issues.push(`${selector} back leaves parent box`);
  }
  if (back.scrollWidth > back.clientWidth + 1) {
    issues.push(`${selector} back button clipped`);
  }
  const label = back.querySelector('.more-back-label');
  if (label) {
    const labelBox = label.getBoundingClientRect();
    const words = document.createRange();
    words.selectNodeContents(label);
    const ink = words.getBoundingClientRect();
    if (ink.top < labelBox.top - 0.5 || ink.bottom > labelBox.bottom + 0.5) {
      issues.push(`${selector} back text leaves label`);
    }
    if (
      labelBox.left < backBox.left - 0.5 ||
      labelBox.right > backBox.right + 0.5 ||
      labelBox.top < backBox.top - 0.5 ||
      labelBox.bottom > backBox.bottom + 0.5
    ) {
      issues.push(`${selector} back label leaves button`);
    }
    if (label.scrollWidth > label.clientWidth + 1) {
      issues.push(`${selector} back label clipped`);
    }
  }
  for (const sibling of parent.children) {
    if (sibling === back || !sibling.checkVisibility()) continue;
    const sibBox = sibling.getBoundingClientRect();
    if (sibBox.width === 0 || sibBox.height === 0) continue;
    if (
      sibBox.left < parentBox.left - 0.5 ||
      sibBox.right > parentBox.right + 0.5
    ) {
      issues.push(`${selector} sibling ${sibling.tagName}.${sibling.className} leaves parent x`);
    }
    if (
      sibling.scrollWidth > sibling.clientWidth + 1 &&
      getComputedStyle(sibling).overflowX === 'visible'
    ) {
      issues.push(`${selector} sibling ${sibling.tagName}.${sibling.className} clipped`);
    }
    const overlap =
      backBox.left < sibBox.right - 0.5 &&
      backBox.right > sibBox.left + 0.5 &&
      backBox.top < sibBox.bottom - 0.5 &&
      backBox.bottom > sibBox.top + 0.5;
    if (overlap) {
      issues.push(`${selector} back overlaps ${sibling.tagName}.${sibling.className}`);
    }
  }
  return issues;
}"""


def _register_extension_dialog(page: Page, *, title: str = "Extension details") -> None:
    page.evaluate(
        """(title) => {
          window.__extDialogOpens = 0;
          window.__extOpenedFromMoreLog = [];
          window.__openExtDialog = (asyncOpen = false) => {
            const show = () => {
              let dialog = document.getElementById('ext-nav-dialog');
              if (!dialog) {
                dialog = document.createElement('dialog');
                dialog.id = 'ext-nav-dialog';
                dialog.className = 'owner-accounts';
                const head = document.createElement('header');
                head.className = 'owner-head';
                const heading = document.createElement('h2');
                heading.id = 'ext-nav-title';
                heading.textContent = title;
                const close = document.createElement('button');
                close.type = 'button';
                close.className = 'icon-button owner-close ext-close';
                close.setAttribute('aria-label', I18n.t('close'));
                close.textContent = 'X';
                close.addEventListener('click', () => dialog.close());
                head.append(heading, close);
                const body = document.createElement('p');
                body.textContent = 'Extension settings panel';
                dialog.append(head, body);
                document.body.append(dialog);
              }
              dialog.querySelector('#ext-nav-title').textContent = title;
              window.__extDialogOpens += 1;
              window.__extOpenedFromMoreLog.push(Boolean(window.TherapyMore?.openedFromMore?.()));
              window.TherapyMore?.attachBack?.(dialog, {
                header: dialog.querySelector('header'),
              });
              if (!dialog.open) dialog.showModal();
            };
            if (asyncOpen) {
              return Promise.resolve().then(show);
            }
            show();
            return undefined;
          };
          if (window.__unregisterExtNav) window.__unregisterExtNav();
          window.__unregisterExtNav = window.TherapyMore.registerItem({
            id: 'ext-nav-test',
            label: 'Extension item',
            description: 'Custom dialog section',
            onSelect: () => window.__openExtDialog(true),
          });
        }""",
        title,
    )


def _setup_preferences(app: AppHarness) -> None:
    state: dict[str, object] = {
        "voice_timing": "normal",
        "voice_speed": 1.0,
        "reading_comfort": "normal",
        "tts_speed_supported": True,
    }

    def handle_preferences(route: Route) -> None:
        if route.request.method == "PATCH":
            patch = cast("dict[str, object]", json.loads(route.request.post_data or "{}"))
            state.update(patch)
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(state),
        )

    app.page.route("**/api/preferences", handle_preferences)
    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:uncovered'))")
    app.page.wait_for_function(
        "() => ConversationSettings.rows('').find(r => r.id === 'voice-speed')?.value === I18n.t('voiceNormal')"
    )


def _open_more(page: Page) -> None:
    page.locator("#more").click()
    expect(page.locator(".sheet.show")).to_be_visible()


def _wait_history_settled(page: Page, sentinel: str) -> None:
    page.wait_for_function(
        "(expected) => history.state && history.state.sentinel === expected",
        arg=sentinel,
        timeout=4000,
    )


def test_sub_sheet_selection_returns_to_more_with_updated_value_and_back_and_cancel_work(
    app: AppHarness,
) -> None:
    page = app.page
    page.emulate_media(reduced_motion="reduce")
    page.evaluate("() => I18n.setLocale('en')")
    _setup_preferences(app)

    _open_more(page)
    sheet = page.locator(".sheet.show")
    expect(sheet.locator("[data-more-back]")).to_be_hidden()

    # 1. Open Voice speed -> pick Slower -> returns to More showing Slower + focuses row
    sheet.locator("button.opt[data-id='voice-speed']").click()
    back = sheet.locator("[data-more-back]")
    expect(back).to_be_visible()
    expect(back).to_have_text("Back")
    sheet.locator("button.opt[data-id='0.85']").click()

    expect(sheet.locator("#sheet-title")).to_have_text("More")
    expect(sheet.locator("button.opt[data-id='voice-speed'] .ov")).to_have_text("Slower")
    expect(sheet.locator("button.opt[data-id='voice-speed']")).to_be_focused()
    expect(sheet.locator("[data-more-back]")).to_be_hidden()

    # 2. Directly open Recording sound from the returned More sheet -> toggle -> returns to More
    initial_sound = bool(page.evaluate("() => window.Cues?.sound === true"))
    target_sound = "off" if initial_sound else "on"
    sheet.locator("button.opt[data-id='sound']").click()
    if LEGACY:
        expect(sheet.locator("[data-more-back]")).to_be_visible()
        sheet.locator(f"button.opt[data-id='{target_sound}']").click()

    expect(sheet.locator("#sheet-title")).to_have_text("More")
    assert bool(page.evaluate("() => window.Cues?.sound === true")) is (not initial_sound)
    if not LEGACY:
        # An on/off setting is a switch in More itself: no sheet opens, and the row shows the new state.
        expect(sheet.locator("[data-more-back]")).to_be_hidden()
        expect(sheet.locator("button.opt[data-id='sound']")).to_have_attribute(
            "aria-checked", "false" if target_sound == "off" else "true"
        )

    # 3. Open Reply language -> click Back -> returns to More without changing value
    before_lang = page.evaluate("() => document.getElementById('lang').value")
    sheet.locator("button.opt[data-id='language']").click()
    expect(sheet.locator("[data-more-back]")).to_be_visible()
    sheet.locator("[data-more-back]").click()

    expect(sheet.locator("#sheet-title")).to_have_text("More")
    assert page.evaluate("() => document.getElementById('lang').value") == before_lang
    expect(sheet.locator("button.opt[data-id='language']")).to_be_focused()

    # 4. Switch App language to Portuguese -> returns to More localized in Portuguese
    sheet.locator("button.opt[data-id='interface']").click()
    sheet.locator("button.opt[data-id='pt']").click()

    expect(sheet.locator("#sheet-title")).to_have_text("Mais")
    assert page.evaluate("() => I18n.locale()") == "pt"

    # 5. Open a sub-sheet in Portuguese (shows Voltar) -> click Cancel -> exits to chat
    sheet.locator("button.opt[data-id='language']").click()
    expect(sheet.locator("[data-more-back]")).to_have_text("Voltar")
    sheet.locator("button.opt.ghost").click()

    expect(page.locator(".sheet.show")).to_have_count(0)
    expect(page.locator("#more")).to_be_focused()


def test_dialogs_and_workspaces_from_more_show_back_while_direct_opens_do_not(
    app: AppHarness,
) -> None:
    page = app.page
    page.emulate_media(reduced_motion="reduce")
    page.evaluate("() => I18n.setLocale('en')")
    page.route("**/api/crisis-resources", lambda route: route.abort())
    _register_extension_dialog(page)

    # --- Memory workspace ---
    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='memory']").click()
    workspace = page.locator("#model-workspace")
    expect(workspace).to_be_visible()
    ws_back = workspace.locator("[data-more-back]")
    expect(ws_back).to_be_visible()
    expect(ws_back).to_have_text("Back")
    ws_back.click()
    expect(workspace).to_be_hidden()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text("More")
    expect(page.locator(".sheet.show button.opt[data-id='memory']")).to_be_focused()

    # Close button on Memory exits straight to chat
    page.locator(".sheet.show button.opt[data-id='memory']").click()
    expect(workspace).to_be_visible()
    page.locator("#model-close").click()
    expect(workspace).to_be_hidden()
    expect(page.locator(".sheet.show")).to_have_count(0)

    # Direct open of Memory outside More does NOT show Back
    page.evaluate("() => setWorkspaceVisible(true)")
    expect(workspace).to_be_visible()
    expect(workspace.locator("[data-more-back]")).to_have_count(0)
    page.locator("#model-close").click()
    expect(workspace).to_be_hidden()
    expect(page.locator(".sheet.show")).to_have_count(0)

    # --- Notifications / Push settings (v62) ---
    if not LEGACY:
        _open_more(page)
        page.locator(".sheet.show button.opt[data-id='notifications']").click()
        expect(workspace).to_be_visible()
        expect(page.locator("#memory-tab-outreach")).to_have_attribute("aria-selected", "true")
        expect(workspace.locator("[data-more-back]")).to_be_visible()
        workspace.locator("[data-more-back]").click()
        expect(workspace).to_be_hidden()
        expect(page.locator(".sheet.show #sheet-title")).to_have_text("More")
        page.keyboard.press("Escape")
        expect(page.locator(".sheet.show")).to_have_count(0)

        page.evaluate("() => openPushSettings()")
        expect(workspace).to_be_visible()
        expect(workspace.locator("[data-more-back]")).to_have_count(0)
        page.locator("#model-close").click()
        expect(workspace).to_be_hidden()

    # --- Crisis resources dialog ---
    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='crisis']").click()
    crisis = page.locator("#crisis-resources")
    expect(crisis).to_be_visible()
    crisis_back = crisis.locator("[data-more-back]")
    expect(crisis_back).to_be_visible()
    expect(crisis_back).to_have_text("Back")
    crisis_back.click()
    expect(crisis).to_be_hidden()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text("More")
    expect(page.locator(".sheet.show button.opt[data-id='crisis']")).to_be_focused()

    # Close button on Crisis exits straight to chat
    page.locator(".sheet.show button.opt[data-id='crisis']").click()
    expect(crisis).to_be_visible()
    crisis.locator(".dialog-close").click()
    expect(crisis).to_be_hidden()
    expect(page.locator(".sheet.show")).to_have_count(0)

    # Direct open of Crisis outside More does NOT show Back and does NOT reopen More
    page.evaluate("() => CrisisResources.open()")
    expect(crisis).to_be_visible()
    expect(crisis.locator("[data-more-back]")).to_have_count(0)
    crisis.locator(".dialog-close").click()
    expect(crisis).to_be_hidden()
    expect(page.locator(".sheet.show")).to_have_count(0)

    # --- Extension dialog via window.TherapyMore.registerItem + attachBack ---
    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='extension:ext-nav-test']").click()
    ext = page.locator("#ext-nav-dialog")
    expect(ext).to_be_visible()
    assert page.evaluate("() => window.__extOpenedFromMoreLog.at(-1)") is True
    ext_back = ext.locator("[data-more-back]")
    expect(ext_back).to_be_visible()
    expect(ext_back).to_have_text("Back")
    ext_back.click()
    expect(ext).to_be_hidden()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text("More")
    expect(page.locator(".sheet.show button.opt[data-id='extension:ext-nav-test']")).to_be_focused()

    # Close button on extension dialog exits straight to chat
    page.locator(".sheet.show button.opt[data-id='extension:ext-nav-test']").click()
    expect(ext).to_be_visible()
    ext.locator(".ext-close").click()
    expect(ext).to_be_hidden()
    expect(page.locator(".sheet.show")).to_have_count(0)

    # Direct open of extension dialog outside More does NOT show Back
    page.wait_for_function("() => !window.TherapyMore.openedFromMore()")
    page.evaluate("() => window.__openExtDialog(false)")
    expect(ext).to_be_visible()
    assert page.evaluate("() => window.__extOpenedFromMoreLog.at(-1)") is False
    expect(ext.locator("[data-more-back]")).to_have_count(0)
    ext.locator(".ext-close").click()
    expect(ext).to_be_hidden()
    expect(page.locator(".sheet.show")).to_have_count(0)


def test_owner_accounts_dialog_from_more_has_back_while_direct_open_does_not(
    app: AppHarness,
) -> None:
    if LEGACY:
        pytest.skip("Owner accounts menu row is v62 shell only")
    server = FakeOwnerServer(owner=True)
    page = app.page
    page.wait_for_load_state("networkidle")
    page.emulate_media(reduced_motion="reduce")
    page.route(ORIGIN, _gated_index)
    page.route("**/api/auth/**", server.handle)
    page.goto(ORIGIN, wait_until="load")
    wait_for_client(page)
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    page.evaluate("() => I18n.setLocale('en')")

    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='owner-accounts']").click()
    dialog = page.locator("#owner-accounts")
    expect(dialog).to_be_visible()
    back = dialog.locator("[data-more-back]")
    expect(back).to_be_visible()
    expect(back).to_have_text("Back")
    back.click()
    expect(dialog).to_have_count(0)
    expect(page.locator(".sheet.show #sheet-title")).to_have_text("More")
    expect(page.locator(".sheet.show button.opt[data-id='owner-accounts']")).to_be_focused()

    # Close exits straight to chat
    page.locator(".sheet.show button.opt[data-id='owner-accounts']").click()
    expect(dialog).to_be_visible()
    dialog.locator(".owner-close").click()
    expect(dialog).to_have_count(0)
    expect(page.locator(".sheet.show")).to_have_count(0)

    # Direct open outside More shows no Back and closing does not reopen More
    page.evaluate("() => window.OwnerAccounts.open()")
    expect(dialog).to_be_visible()
    expect(dialog.locator("[data-more-back]")).to_have_count(0)
    dialog.locator(".owner-close").click()
    expect(dialog).to_have_count(0)
    expect(page.locator(".sheet.show")).to_have_count(0)


def test_browser_back_pops_one_level_at_a_time_and_cleans_history_without_clobbering_hash(
    app: AppHarness,
) -> None:
    page = app.page
    page.emulate_media(reduced_motion="reduce")
    page.evaluate("() => I18n.setLocale('en')")
    page.route("**/api/crisis-resources", lambda route: route.abort())
    _register_extension_dialog(page)

    # Establish known history sentinels and a hash that must stay intact
    page.evaluate(
        """() => {
          history.replaceState({ sentinel: 'before' }, '', '#session=keep-hash');
          history.pushState({ sentinel: 'base' }, '', '#session=keep-hash');
        }"""
    )

    # 1. Sub-sheet: depth 2 -> Back -> More (depth 1) -> Back -> Chat (depth 0)
    _open_more(page)
    assert page.evaluate("() => location.hash") == "#session=keep-hash"
    page.locator(".sheet.show button.opt[data-id='appearance']").click()
    expect(page.locator(".sheet.show [data-more-back]")).to_be_visible()
    assert page.evaluate("() => location.hash") == "#session=keep-hash"

    page.go_back()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text("More")
    assert page.evaluate("() => location.hash") == "#session=keep-hash"

    page.go_back()
    expect(page.locator(".sheet.show")).to_have_count(0)
    expect(page.locator("#more")).to_be_focused()
    assert page.evaluate("() => location.hash") == "#session=keep-hash"
    _wait_history_settled(page, "base")

    # 2. Core dialog (Crisis): depth 2 -> Back -> More -> Back -> Chat
    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='crisis']").click()
    expect(page.locator("#crisis-resources")).to_be_visible()

    page.go_back()
    expect(page.locator("#crisis-resources")).to_be_hidden()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text("More")

    page.go_back()
    expect(page.locator(".sheet.show")).to_have_count(0)
    _wait_history_settled(page, "base")

    # 3. Memory workspace: depth 2 -> Back -> More -> Back -> Chat
    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='memory']").click()
    expect(page.locator("#model-workspace")).to_be_visible()

    page.go_back()
    expect(page.locator("#model-workspace")).to_be_hidden()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text("More")

    page.go_back()
    expect(page.locator(".sheet.show")).to_have_count(0)
    _wait_history_settled(page, "base")

    # 4. Extension dialog: depth 2 -> Back -> More -> Back -> Chat
    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='extension:ext-nav-test']").click()
    expect(page.locator("#ext-nav-dialog")).to_be_visible()

    page.go_back()
    expect(page.locator("#ext-nav-dialog")).to_be_hidden()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text("More")

    page.go_back()
    expect(page.locator(".sheet.show")).to_have_count(0)
    _wait_history_settled(page, "base")

    # 5. Rapid Close -> immediate Reopen -> Back cycle (no stale popstate misfire)
    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='crisis']").click()
    expect(page.locator("#crisis-resources")).to_be_visible()
    page.locator("#crisis-resources .dialog-close").click()
    expect(page.locator("#crisis-resources")).to_be_hidden()

    # Immediately reopen More without waiting for async unwind
    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='appearance']").click()
    expect(page.locator(".sheet.show [data-more-back]")).to_be_visible()
    # Wait one tick for any reconciled pushState before invoking browser Back
    page.wait_for_function("() => history.state?.__therapyMoreNav?.depth === 2")

    page.go_back()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text("More")
    page.go_back()
    expect(page.locator(".sheet.show")).to_have_count(0)
    _wait_history_settled(page, "base")

    # 6. UI Cancel from sub-sheet unwinds cleanly to base with zero stale entries
    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='language']").click()
    expect(page.locator(".sheet.show [data-more-back]")).to_be_visible()
    page.locator(".sheet.show button.opt.ghost").click()
    expect(page.locator(".sheet.show")).to_have_count(0)
    _wait_history_settled(page, "base")

    # Pressing Back once more leaves base directly for 'before' (proves zero stale entries!)
    page.go_back()
    _wait_history_settled(page, "before")
    assert page.evaluate("() => location.hash") == "#session=keep-hash"


@pytest.mark.parametrize("width", VIEWPORTS)
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_back_button_layout_containment_and_touch_targets_across_widths_and_locales(
    app: AppHarness, width: int, locale: str
) -> None:
    page = app.page
    page.emulate_media(reduced_motion="reduce")
    page.set_viewport_size({"width": width, "height": 844})
    page.route("**/api/crisis-resources", lambda route: route.abort())
    page.evaluate("(loc) => I18n.setLocale(loc)", locale)
    _setup_preferences(app)
    _register_extension_dialog(
        page,
        title="Custom extension configuration heading",
    )

    back_label = BACK_LABELS[locale]
    more_title = MORE_TITLES[locale]

    # 1. Sub-sheet (reading-comfort)
    _open_more(page)
    expect(page.locator(".sheet.show #sheet-title")).to_have_text(more_title)
    page.locator(".sheet.show button.opt[data-id='reading-comfort']").click()
    expect(page.locator(".sheet.show [data-more-back]")).to_have_text(back_label)
    issues = cast("list[str]", page.evaluate(_CHECK_HEADER_LAYOUT, ".sheet.show"))
    assert issues == [], f"sub-sheet {locale}@{width}px: {issues}"
    page.locator(".sheet.show [data-more-back]").click()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text(more_title)

    # 2. Memory workspace
    page.locator(".sheet.show button.opt[data-id='memory']").click()
    expect(page.locator("#model-workspace")).to_be_visible()
    expect(page.locator("#model-workspace [data-more-back]")).to_have_text(back_label)
    issues = cast("list[str]", page.evaluate(_CHECK_HEADER_LAYOUT, "#model-workspace"))
    assert issues == [], f"memory {locale}@{width}px: {issues}"
    page.locator("#model-workspace [data-more-back]").click()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text(more_title)

    # 3. Crisis resources dialog
    page.locator(".sheet.show button.opt[data-id='crisis']").click()
    expect(page.locator("#crisis-resources")).to_be_visible()
    expect(page.locator("#crisis-resources [data-more-back]")).to_have_text(back_label)
    issues = cast("list[str]", page.evaluate(_CHECK_HEADER_LAYOUT, "#crisis-resources"))
    assert issues == [], f"crisis {locale}@{width}px: {issues}"
    page.locator("#crisis-resources [data-more-back]").click()
    expect(page.locator(".sheet.show #sheet-title")).to_have_text(more_title)

    # 4. Extension dialog with long heading
    page.locator(".sheet.show button.opt[data-id='extension:ext-nav-test']").click()
    expect(page.locator("#ext-nav-dialog")).to_be_visible()
    expect(page.locator("#ext-nav-dialog [data-more-back]")).to_have_text(back_label)
    issues = cast("list[str]", page.evaluate(_CHECK_HEADER_LAYOUT, "#ext-nav-dialog"))
    assert issues == [], f"extension {locale}@{width}px: {issues}"
    page.locator("#ext-nav-dialog .ext-close").click()
    expect(page.locator(".sheet.show")).to_have_count(0)


def test_location_hash_navigation_while_dialog_from_more_is_open_does_not_close_dialog(
    app: AppHarness,
) -> None:
    """Setting location.hash while an extension dialog opened from More is open fires a
    forward hashchange popstate (state=null). It must NOT be mistaken for browser Back."""
    page = app.page
    page.emulate_media(reduced_motion="reduce")
    _register_extension_dialog(page, title="Extension panel")

    _open_more(page)
    page.locator(".sheet.show button.opt[data-id='extension:ext-nav-test']").click()
    dialog = page.locator("#ext-nav-dialog")
    expect(dialog).to_be_visible()
    expect(dialog.locator("[data-more-back]")).to_be_visible()
    page.wait_for_function("() => history.state?.__therapyMoreNav?.depth === 2")

    # Simulate an in-page hash deep-link arrival (e.g. notification or alert hash route).
    page.evaluate("() => { location.hash = '#deep-link/item-1'; }")
    page.wait_for_function("() => location.hash === '#deep-link/item-1'")
    # Allow any popstate microtasks/events to settle; dialog must stay open!
    page.evaluate("() => new Promise(resolve => setTimeout(resolve, 150))")
    expect(dialog).to_be_visible()
    assert page.evaluate("() => location.hash") == "#deep-link/item-1"
    expect(page.locator(".sheet.show")).to_have_count(0)

    # Closing the dialog afterwards must NOT pop the newly navigated hash back off.
    dialog.locator(".ext-close").click()
    expect(dialog).to_be_hidden()
    page.evaluate("() => new Promise(resolve => setTimeout(resolve, 150))")
    assert page.evaluate("() => location.hash") == "#deep-link/item-1"
