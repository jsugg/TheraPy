import os
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import ORIGIN, AppHarness
from tests.suites.dom.test_conversation_style_picker import (
    _overflow,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_mobile_settings_and_crisis import dom_browser as dom_browser

LEGACY = bool(os.getenv("THERAPY_DOM_CAPTURE_V61"))

pytestmark = pytest.mark.dom
STATIC = Path(__file__).resolve().parents[3] / "src/therapy/server/static"


def test_lock_screen_opens_public_contacts_on_a_cold_offline_page(static_page: Page) -> None:
    page = static_page
    page.set_viewport_size({"width": 320, "height": 844})
    html = (STATIC / "index.html").read_text().replace(
        "</head>", '<script src="/ui/account-gate.js"></script></head>',
    )
    page.route(ORIGIN, lambda route: route.fulfill(content_type="text/html", body=html))
    page.route("**/api/**", lambda route: route.abort())
    page.add_init_script("localStorage.setItem('therapy.crisisPublicLocation', 'BR')")
    page.goto(ORIGIN, wait_until="domcontentloaded")
    assert page.locator("#crisis-resources-script").get_attribute("async") is None
    page.locator("#therapy-lock-crisis").click(timeout=2000)
    dialog = page.locator("#crisis-resources")
    expect(dialog).to_be_visible(timeout=1000)
    assert dialog.locator('a[href^="tel:"]').evaluate_all("els => els.map(el => el.getAttribute('href'))") == [
        "tel:188", "tel:192",
    ]


def test_unlocked_account_opened_hidden_reveals_and_offers_lock_on_foreground(static_page: Page) -> None:
    page = static_page
    page.set_content('<main><h1>Conversation</h1></main>')
    page.evaluate("""() => {
      let hidden = true;
      Object.defineProperty(document, 'visibilityState', { get: () => hidden ? 'hidden' : 'visible' });
      window.showTab = () => {
        hidden = false;
        document.dispatchEvent(new Event('visibilitychange'));
      };
    }""")
    page.route("**/api/auth/me", lambda route: route.fulfill(json={
        "mode": "required", "signed_in": True, "locked": False, "pin_set": False, "passkeys": 0,
    }))
    page.add_script_tag(url="/ui/account-gate.js")
    page.wait_for_function("TherapyAccountGate.settled")
    heading = page.get_by_role("heading", name="Conversation", include_hidden=True)
    expect(heading).to_be_hidden()
    page.evaluate("showTab()")
    expect(heading).to_be_visible(timeout=1500)
    expect(page.locator("#therapy-lock-offer-pin")).to_be_visible(timeout=1500)
    page.locator("#therapy-lock-offer-later").click()
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)
    expect(page.get_by_role("heading", name="Conversation")).to_be_visible()


@pytest.mark.parametrize("version", ["therapy-shell-" + "a" * 64, "a" * 64, "therapy-shell-v101"])
def test_owner_tools_follow_the_page_manifest(static_page: Page, version: str) -> None:
    page = static_page
    page.set_content(f'<meta name="therapy-shell-version" content="{version}">')
    page.route("**/api/auth/me", lambda route: route.fulfill(json={
        "mode": "required", "signed_in": True, "locked": False, "pin_set": True, "owner": True,
    }))
    page.route("**/owner-accounts.js", lambda route: route.fulfill(content_type="text/javascript", body=""))
    with page.expect_request("**/owner-accounts.js", timeout=2000) as request:
        page.add_script_tag(url="/ui/account-gate.js")
    digest = version.removeprefix("therapy-shell-")
    path = f"_shell/{digest}/ui/owner-accounts.js" if len(digest) == 64 else "ui/owner-accounts.js"
    assert request.value.url == ORIGIN + path


def test_both_capture_docks_accept_extra_patient(static_page: Page) -> None:
    page = static_page
    page.set_content('''<section id="composer"><div id="controls"><button id="mic"></button>
        <button id="hands-free"></button><button id="text-toggle"></button>
        <textarea id="text"></textarea><button id="send"></button></div></section>''')
    page.add_script_tag(url="/capture-v62/worklet-dock.js")
    assert page.evaluate("""async () => {
      const {mountVoiceDock} = await import('/capture-v62/voice-dock.js');
      let nativeEndpoint;
      const native = mountVoiceDock({input: (event) => { nativeEndpoint = event.endpointMs; }});
      const nativeAccepted = native.setEndpoint('extra_patient');
      native.close();
      VoiceDock.init();
      const workletAccepted = VoiceDock.setEndpoint('extra_patient');
      document.getElementById('hands-free').click();
      let now = 0, stops = 0;
      performance.now = () => now;
      document.addEventListener('therapy:voice-end', () => stops++);
      VoiceDock.setMicLevel(0.5);
      now = 3999;
      VoiceDock.setMicLevel(0);
      const earlyStops = stops;
      now = 4000;
      VoiceDock.setMicLevel(0);
      return {nativeAccepted, nativeEndpoint, workletAccepted, earlyStops, stops};
    }""") == {
        "nativeAccepted": True, "nativeEndpoint": 4000, "workletAccepted": True,
        "earlyStops": 0, "stops": 1,
    }


@pytest.mark.parametrize("i18n", ["/ui/i18n.js", "/capture-v62/i18n.js"])
@pytest.mark.parametrize(("locale", "notice"), [
    ("en", "Close other TheraPy tabs to finish updating."),
    ("es", "Cierra otras pestañas de TheraPy para terminar la actualización."),
    ("pt", "Feche outras abas do TheraPy para concluir a atualização."),
])
def test_manual_refresh_tells_the_user_which_tabs_to_close(
    static_page: Page, i18n: str, locale: str, notice: str,
) -> None:
    page = static_page
    scripts = (i18n, "/ui/toast.js", "/ui/app-update.js")
    html = '<!doctype html><meta charset="utf-8"><meta name="therapy-shell-version" content="old">'
    html += "<body>" + "".join(f'<script src="{script}"></script>' for script in scripts)
    page.route(ORIGIN, lambda route: route.fulfill(content_type="text/html; charset=utf-8", body=html))
    page.route("**" + i18n, lambda route: route.fulfill(
        content_type="text/javascript; charset=utf-8", body=(STATIC / i18n.lstrip("/")).read_bytes(),
    ))
    page.route("**/api/version", lambda route: route.fulfill(json={"shell": "new"}))
    page.goto(ORIGIN)
    page.evaluate("""locale => {
      I18n.setLocale(locale);
      const worker = version => ({postMessage(message, [port]) {
        port.postMessage(message.type === 'sw_version' ? {version} : {accepted: false, reason: 'other_tabs'});
      }});
      const sw = Object.assign(new EventTarget(), {
        controller: worker('old'), register: async () => ({waiting: worker('new')}),
      });
      Object.defineProperty(navigator, 'serviceWorker', {value: sw});
      AppUpdate.start({reportRegistration() {}, hasNetwork: () => true, isSafeToRefresh: () => true});
    }""", locale)
    page.locator('.toast.show[data-notice="app-update"] button.undo').click(timeout=2000)
    expect(page.locator(".toast.show")).to_have_text(notice, timeout=1500)


@pytest.mark.parametrize("state", ["locked", "offline", "onboarding"])
def test_public_numbers_work_without_a_contacts_api(app: AppHarness, state: str) -> None:
    page = app.page
    page.wait_for_function("typeof window.CrisisResources === 'object'")
    writes: list[str] = []
    def offline_contacts(route: Route) -> None:
        writes.append(route.request.method)
        route.abort()

    page.route("**/api/crisis-resources", offline_contacts)
    pending: list[Route] = []
    auth = {"mode": "required", "signed_in": True, "locked": state == "locked", "pin_set": True}

    def check_auth(route: Route) -> None:
        if state == "onboarding":
            pending.append(route)
        elif state == "offline":
            route.abort()
        else:
            route.fulfill(json=auth)

    page.route("**/api/auth/me", check_auth)
    if state == "onboarding":
        with page.expect_request("**/api/auth/me"):
            page.add_script_tag(url="/ui/account-gate.js")
        page.wait_for_function("typeof window.TherapyAccountGate?.registerOnboardingStep === 'function'")
        page.evaluate("""() => TherapyAccountGate.registerOnboardingStep(async ({ signal }) => {
          const dialog = document.createElement('dialog');
          dialog.dataset.therapyOnboarding = '';
          dialog.innerHTML = '<button>Support contacts</button><form method="dialog"><button>Continue</button></form>';
          document.body.append(dialog);
          dialog.firstElementChild.onclick = () => CrisisResources.open();
          dialog.showModal();
          await new Promise((resolve) => {
            dialog.addEventListener('close', resolve, {once: true});
            signal.addEventListener('abort', resolve, {once: true});
          });
          dialog.remove();
        })""")
        pending[0].fulfill(json=auth)
        page.get_by_role("button", name="Support contacts").click()
    else:
        page.add_script_tag(url="/ui/account-gate.js")
        page.locator("#therapy-lock-crisis").click()
    dialog = page.locator("#crisis-resources")
    expect(dialog).to_be_visible()
    expect(dialog.locator("#crisis-country-settings")).to_be_hidden()
    dialog.locator("#crisis-offline-country").select_option("BR")
    assert dialog.locator('a[href^="tel:"]').evaluate_all("els => els.map(e => e.getAttribute('href'))") == [
        "tel:188", "tel:192",
    ]
    assert writes == []


def test_cover_removes_secondary_crisis_content_synchronously(app: AppHarness) -> None:
    app.page.wait_for_function("typeof window.CrisisResources === 'object'")
    assert app.page.evaluate("""() => {
      const slot = document.getElementById('crisis-secondary-slot');
      if (!slot) return false;
      slot.textContent = 'secondary content';
      document.documentElement.classList.add('therapy-covered');
      document.dispatchEvent(new Event('therapy:covered'));
      return slot.childNodes.length === 0;
    }""")


@pytest.mark.parametrize("width", [320, 360, 375, 414])
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_accessibility_controls_fit_each_scaled_mobile_row(app: AppHarness, width: int, locale: str) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 844})
    page.evaluate("""(locale) => {
      I18n.setLocale(locale);
      document.documentElement.style.fontSize = '125%';
    }""", locale)
    for item, option in (("voice", "extra_patient"), ("voice-speed", "0.85"), ("reading-comfort", "spacious")):
        page.locator("#more").click()
        row = page.locator(f'.sheet.show button[data-id="{item}"]')
        expect(row).to_be_visible()
        assert not _overflow(app, f'button[data-id="{item}"]')
        row.click()
        expect(page.locator(f'.sheet.show button[data-id="{option}"]')).to_be_visible()
        assert not _overflow(app, "button.opt")
        page.keyboard.press("Escape")
        expect(page.locator(".sheet.show")).to_have_count(0)


@pytest.mark.parametrize("width", [320, 414, 1280])
def test_assistant_bubbles_render_safety_action_from_live_and_stored_replies(
    app: AppHarness, width: int,
) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 844})
    page.evaluate("""() => {
        const session_id = 'test-session';
        addMessage('assistant', 'Live guidance.', 'en', { id: 10, session_id, safety_action: true });
        addMessage('assistant', 'Stored guidance.', 'en', { id: 11, session_id, safety_action: true });
        addMessage('assistant', 'HTTP guidance.', 'en', { answer_id: 12, session_id, safety_action: true });
        addMessage('assistant', 'Ordinary reply.', 'en', { id: 13, session_id });
        upgradePersistedMessage('assistant', 'Reloaded guidance.', { id: 13, session_id, safety_action: true });
        addMessage('user', 'Ordinary input.', 'en', { id: 14, session_id, safety_action: true });
        const stored = {id: 15, session_id, role: 'assistant', type: 'transcript',
            text: 'Guidance already loaded.', language: 'en', owner_generation: 'original'};
        addMessage(stored.role, stored.text, stored.language, stored);
        authoritativeTranscript = {
            sessionId: session_id, generation: 'original', rows: [stored], publicationWatermark: 15,
        };
        applyDurableAssistantEvent({...stored, safety_action: true}, {readyState: 'closed'});
    }""")
    assert page.locator("#chat .msg.assistant[data-safety-action='1']").count() == 5
    assert page.locator("#chat .msg.user[data-safety-action]").count() == 0


def _reload_preferences(page: Page, ready: str) -> None:
    """Read preferences again the way the app does when it is uncovered."""
    page.evaluate("() => document.dispatchEvent(new Event('therapy:uncovered'))")
    page.wait_for_function(
        f"() => ({ready})(ConversationSettings.rows('').find(row => row.id === 'voice-speed'))",
    )


_NATURAL_PACE = {
    "en": ("Voice speed", "Normal", "This voice keeps its natural pace, so its speed can't be changed."),
    "es": ("Velocidad de voz", "Normal", "Esta voz mantiene su ritmo natural, así que su velocidad no se puede cambiar."),
    "pt": ("Velocidade da voz", "Normal", "Esta voz mantém o seu ritmo natural, então a velocidade não pode ser alterada."),
}


@pytest.mark.parametrize("width", [320, 360, 375, 414])
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_voice_speed_is_unavailable_while_the_voice_keeps_its_natural_pace(
    app: AppHarness, width: int, locale: str,
) -> None:
    app.api["/api/preferences"] = {"voice_speed": 0.85, "reading_comfort": "normal", "tts_speed_supported": False}
    page = app.page
    _reload_preferences(page, "row => row.disabled === true")
    page.set_viewport_size({"width": width, "height": 844})
    page.evaluate("""(locale) => {
      I18n.setLocale(locale);
      document.documentElement.style.fontSize = '125%';
    }""", locale)
    label, value, note = _NATURAL_PACE[locale]

    page.locator("#more").click()
    row = page.locator('.sheet.show button[data-id="voice-speed"]')
    expect(row).to_be_visible()
    expect(row).to_be_disabled()
    expect(row.locator(".ot")).to_have_text(label)
    expect(row.locator(".ov")).to_have_text(value)
    expect(row.locator(".od")).to_have_text(note)
    assert not _overflow(app, 'button[data-id="voice-speed"]')
    row.click(force=True)
    row.press("Enter")
    expect(page.locator('.sheet.show button[data-id="0.85"]')).to_have_count(0)
    expect(row).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator(".sheet.show")).to_have_count(0)
    page.evaluate("() => { void ConversationSettings.choose('voice-speed', () => Promise.resolve({})); }")
    expect(page.locator(".sheet.show")).to_have_count(0)


@pytest.mark.parametrize("supported", [True, None])
def test_voice_speed_stays_adjustable_when_the_voice_honors_it(app: AppHarness, supported: bool | None) -> None:
    preferences: dict[str, object] = {"voice_speed": 0.85, "reading_comfort": "normal"}
    if supported is not None:
        preferences["tts_speed_supported"] = supported
    app.api["/api/preferences"] = preferences
    page = app.page
    _reload_preferences(page, "row => row.value === I18n.t('voiceSlow') && !row.disabled")
    page.evaluate("() => I18n.setLocale('en')")

    page.locator("#more").click()
    row = page.locator('.sheet.show button[data-id="voice-speed"]')
    expect(row).to_be_enabled()
    expect(row.locator(".ov")).to_have_text("Slower")
    expect(row.locator(".od")).to_have_count(0)
    row.click()
    expect(page.locator('.sheet.show button[data-id="0.85"]')).to_be_visible()


def test_open_voice_speed_picker_does_not_save_after_speed_becomes_unavailable(app: AppHarness) -> None:
    app.api["/api/preferences"] = {"voice_speed": 1.0, "reading_comfort": "normal", "tts_speed_supported": True}
    page = app.page
    _reload_preferences(page, "row => row.value === I18n.t('voiceNormal') && !row.disabled")
    page.evaluate("() => I18n.setLocale('en')")

    # Track any PATCH /api/preferences requests after opening the speed picker.
    patch_calls: list[str] = []
    page.on(
        "request",
        lambda req: patch_calls.append(req.url)
        if req.method == "PATCH" and "/api/preferences" in req.url
        else None,
    )

    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="voice-speed"]').click()
    slower_option = page.locator('.sheet.show button[data-id="0.85"]')
    expect(slower_option).to_be_visible()

    # While the picker is open, a preference refresh arrives saying this voice no longer honors speed.
    page.evaluate(
        "() => ConversationSettings.accept({ voice_speed: 1.0, reading_comfort: 'normal', tts_speed_supported: false })"
    )
    slower_option.click()
    # Returning to More reflects the refreshed disabled row without issuing a PATCH.
    expect(page.locator('.sheet.show button[data-id="voice-speed"]')).to_be_disabled()
    page.keyboard.press("Escape")
    expect(page.locator(".sheet.show")).to_have_count(0)
    page.wait_for_timeout(150)
    assert patch_calls == [], f"Unexpected PATCH /api/preferences after speed became unavailable: {patch_calls}"


_PAST_CHATS = {
    "en": (
        "Use past chats", "Off", "On",
        "Lets your companion look through earlier chats on its own when you mention them.",
        "Searching past chats isn't available here.",
    ),
    "es": (
        "Usar chats anteriores", "Desactivado", "Activado",
        "Tu compañía puede buscar por su cuenta en chats anteriores cuando los mencionas.",
        "La búsqueda en chats anteriores no está disponible aquí.",
    ),
    "pt": (
        "Usar conversas anteriores", "Desligado", "Ligado",
        "Permite que sua companhia procure sozinha em conversas anteriores quando você as menciona.",
        "A busca em conversas anteriores não está disponível aqui.",
    ),
}


@pytest.mark.parametrize("width", [320, 360, 375, 414])
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_searching_past_chats_is_switched_on_and_off_from_the_menu(
    app: AppHarness, width: int, locale: str,
) -> None:
    page = app.page
    state: dict[str, object] = {"voice_speed": 1.0, "memory_search": "off", "memory_search_supported": True}
    sent: list[object] = []

    def preferences(route: Route) -> None:
        if route.request.method == "PATCH":
            sent.append(route.request.post_data_json)
            state.update(cast("dict[str, object]", route.request.post_data_json))
        route.fulfill(json=state)

    page.route("**/api/preferences", preferences)
    page.set_viewport_size({"width": width, "height": 844})
    page.evaluate("locale => { I18n.setLocale(locale); document.documentElement.style.fontSize = '125%'; }", locale)
    label, off, on, note, _ = _PAST_CHATS[locale]
    page.locator("#more").click()
    row = page.locator('.sheet.show button[data-id="memory-search"]')
    expect(row.locator(".ot")).to_have_text(label)
    expect(row.locator(".od")).to_have_text(note)
    assert not _overflow(app, 'button[data-id="memory-search"]')
    if LEGACY:
        expect(row.locator(".ov")).to_have_text(off)
        for choice, shown in (("on", on), ("off", off)):
            row.click()
            page.locator(f'.sheet.show button[data-id="{choice}"]').click()
            expect(row.locator(".ov")).to_have_text(shown)
    else:
        # A choice of two is switched in its row: no sheet to open.
        expect(row).to_have_attribute("role", "switch")
        for checked in ("true", "false"):
            row.click()
            expect(row).to_have_attribute("aria-checked", checked)
            expect(page.locator(".sheet.show .sheet-back")).to_be_hidden()
        page.wait_for_timeout(200)
    assert sent == [{"memory_search": "on"}, {"memory_search": "off"}]


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_searching_past_chats_is_unavailable_on_a_model_without_it(app: AppHarness, locale: str) -> None:
    app.api["/api/preferences"] = {"memory_search": "on", "memory_search_supported": False}
    page = app.page
    page.evaluate("() => document.dispatchEvent(new Event('therapy:uncovered'))")
    page.wait_for_function(
        "() => ConversationSettings.rows('').find(row => row.id === 'memory-search')?.disabled"
    )
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.set_viewport_size({"width": 320, "height": 844})
    page.locator("#more").click()
    row = page.locator('.sheet.show button[data-id="memory-search"]')
    expect(row).to_be_disabled()
    expect(row.locator(".ov")).to_have_text(_PAST_CHATS[locale][1])
    expect(row.locator(".od")).to_have_text(_PAST_CHATS[locale][4])
    assert not _overflow(app, 'button[data-id="memory-search"]')
