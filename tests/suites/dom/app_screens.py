"""Every screen a person can reach, opened on fixed data, one function each."""

from __future__ import annotations

import base64
from collections.abc import Callable

from playwright.sync_api import Page, expect

NOW = "2026-12-07T21:10:00+00:00"
_SESSION = "sess-now"
_PEAKS = base64.b64encode(bytes([30, 90, 160, 230, 180, 120, 60, 200, 140, 80] * 4)).decode()
_REPLY = "That sounds like a real shift. What do you think made the difference this time?"

Api = dict[str, dict[str, object]]


def _turn(turn_id: int, role: str, text: str, *, audio: bool, language: str = "en") -> dict[str, object]:
    return {
        "id": turn_id, "session_id": _SESSION, "ts": NOW, "role": role, "modality": "voice" if audio else "text",
        "language": language, "text": text, "has_audio": audio, "peaks": _PEAKS if audio else None,
        "audio_duration_ms": 6400 if audio else None,
    }


def _session(session_id: str, title: str, **values: object) -> dict[str, object]:
    return {
        "id": session_id, "started_at": NOW, "ended_at": NOW, "summary": None, "title": title, "recap": None,
        "title_source": "auto", "persona": "luna", "turn_count": 5, "preview": _REPLY, "pinned": False, **values,
    }


def _claim(claim_id: str, kind: str, status: str, statement: str) -> dict[str, object]:
    return {"id": claim_id, "type": kind, "status": status, "statement": statement, "source": "conversation",
            "first_seen": NOW, "last_seen": NOW}


def _channel(channel: str, **values: object) -> dict[str, object]:
    return {
        "channel": channel, "enabled": True, "timezone": "UTC", "timezone_source": "auto", "timezone_declined": None,
        "quiet_start": "22:00", "quiet_end": "07:00", "schedule_time": "18:00", "schedule_day": 3,
        "frequency": "weekly", "topic": None, "updated_at": NOW, **values,
    }


def _job(job_id: str, state: str, reach: str | None, due: str) -> dict[str, object]:
    return {
        "id": job_id, "channel": "check_in", "due_at": due, "idempotency_key": job_id, "topic": "sleep",
        "payload": {}, "state": state, "attempt_count": 1, "next_attempt_at": None, "result": {},
        "created_at": NOW, "updated_at": NOW, "delivered_at": NOW, "opened_at": None, "about": "sleep", "reach": reach,
    }


API: Api = {
    "/api/sessions": {"sessions": [
        _session(_SESSION, "Talking with my sister", ended_at=None),
        _session("sess-pin", "Morning anxiety", pinned=True),
        _session("sess-old", "Sleeping better", started_at="2026-11-02T08:00:00+00:00"),
    ]},
    f"/api/sessions/{_SESSION}": {
        "session": _session(_SESSION, "Talking with my sister", ended_at=None),
        "turns": [
            _turn(1, "assistant", "Good evening. How did it go?", audio=False),
            _turn(2, "user", "Better than I expected.", audio=True),
            _turn(3, "assistant", _REPLY, audio=True),
            _turn(4, "user", "Me escuchó hasta el final.", audio=False, language="es"),
        ],
    },
    "/api/graph": {
        "nodes": [
            _claim("n1", "person", "confirmed", "Has a sister who calls on Sundays."),
            _claim("n2", "goal", "proposed", "Wants the phone out of the bedroom."),
            _claim("n3", "pattern", "observation", "Sleeps worse after late calls."),
            _claim("n4", "value", "rejected", "Prefers to be alone."),
            _claim("n5", "goal", "needs_revalidation", "Wants to run in the mornings."),
        ],
        "edges": [{**_claim("e1", "influence", "confirmed", "Late calls affect sleep."), "src": "n1", "dst": "n3"}],
        "boundaries": [{"kind": "never_store", "value": "salary"}],
        "pending_insights": [{
            "id": "i1", "statement_snapshot": "You have been sleeping badly this week.",
            "claim_kind": "node", "state": "queued",
        }],
    },
    "/api/research": {"documents": []},
    "/api/push/public-key": {"public_key": "B" + "A" * 86},
    "/api/proactivity": {"channels": [
        _channel("check_in"), _channel("digest", frequency="daily"), _channel("push", enabled=False),
    ]},
    "/api/proactivity/in-app": {
        "messages": [{"id": "m1", "message": "", "channel": "check_in", "created_at": NOW, "about": "sleep",
                      "notified": False}],
        "devices": 0,
    },
    "/api/proactivity/in-app/m1/seen": {"seen": "m1"},
    "/api/proactivity/digests": {"digests": []},
    "/api/proactivity/jobs": {"jobs": [
        _job("j1", "delivered", "sent", NOW), _job("j2", "scheduled", None, "2027-01-20T18:00:00+00:00"),
    ]},
}


API["/api/crisis-resources"] = {
    "country": "ES", "country_override": None, "detected_country": "ES", "countries": ["BR", "ES", "US"],
    "contacts": [{"label": "Línea 024", "value": "024"}, {"label": "Emergencias", "value": "112"}],
    "resources": "024", "directory": "https://findahelpline.com/", "emergency_guidance": "Call 112.",
    "editing": "bundled",
}


API["/api/auth/invitations"] = {"invitations": [
    {"id": "inv", "owner": False, "state": "pending", "created_at": NOW, "expires_at": "2026-12-14T21:10:00+00:00"},
]}
API["/api/auth/accounts"] = {"accounts": [
    {"id": "acct_owner", "owner": True, "disabled": False, "emails": ["me@x.test"], "created_at": NOW, "erase": None},
    {"id": "acct_off", "owner": False, "disabled": True, "emails": ["friend@x.test"], "created_at": NOW, "erase": None},
]}


def _settle(page: Page) -> None:
    page.evaluate("() => document.fonts.ready")
    page.wait_for_timeout(700)


def _conversation(page: Page) -> None:
    page.wait_for_function("() => document.querySelectorAll('#chat .voice-wave').length === 2")


def chat(page: Page) -> None:
    _conversation(page)
    page.locator("#chat .msg.assistant .voice-transcript summary").first.click()
    page.evaluate("""() => document.querySelectorAll('#chat .msg').forEach((message) =>
      [...message.querySelectorAll('.wave-bar')].slice(0, 18).forEach((bar) => bar.classList.add('played')))""")


def home(page: Page) -> None:
    _conversation(page)
    page.evaluate("() => document.getElementById('session-new').click()")
    expect(page.locator("#avatar-pick")).to_be_enabled()
    page.wait_for_timeout(500)
    page.evaluate("() => document.documentElement.classList.remove('conversation-active')")
    expect(page.locator("#avatar-frame")).to_be_visible()


def typing(page: Page) -> None:
    _conversation(page)
    page.locator("#text-toggle").click()
    page.locator("#text").fill("I called her.")


def notices(page: Page) -> None:
    """The states of an unsent message, the banners and a failure that offers a way out."""
    _conversation(page)
    page.evaluate("""() => {
      resetTranscript();
      document.documentElement.classList.add('conversation-active');
      for (const state of ['queued', 'voicePending', 'voiceUndelivered', 'voiceUnsent']) {
        addMessage('user', 'A message in the state ' + state + '.', 'en').dataset[state] = 'true';
      }
      const unsent = document.querySelector('[data-voice-unsent]');
      for (const name of ['voice-unsent-send', 'voice-unsent-discard']) {
        const button = document.createElement('button');
        button.className = name;
        button.textContent = name;
        unsent.append(button);
      }
      document.querySelector('[data-voice-pending]').dataset.voiceStatus = 'voiceMessageSending';
    }""")
    page.wait_for_timeout(500)
    page.evaluate("""() => {
      const banner = document.getElementById('network-banner');
      banner.hidden = false;
      document.getElementById('network-banner-text').textContent = I18n.t('connectionFailed');
      document.getElementById('transport-retry').hidden = false;
      document.getElementById('turn-status').textContent = I18n.t('requestFailed');
      Toast.show({message: I18n.t('requestFailed'), undoLabel: I18n.t('undo'), duration: 600000,
        noticeKey: 'request-failed', onUndo() {}});
    }""")
    expect(page.locator(".toast.show")).to_be_visible()


def loading(page: Page) -> None:
    _conversation(page)
    page.evaluate("""() => {
      const chat = document.getElementById('chat');
      chat.innerHTML = '<div class="transcript-loading"><div class="msg-skeleton assistant"></div>'
        + '<div class="msg-skeleton user"></div></div>'
        + '<div class="transcript-retry"><p></p><button type="button"></button></div>';
      chat.querySelector('p').textContent = I18n.t('requestFailed');
      chat.querySelector('button').textContent = I18n.t('tryAgainNow');
    }""")


def microphone(page: Page) -> None:
    _conversation(page)
    page.evaluate("""() => {
      Turn.capture(); Turn.endCapture(); Turn.report(Turn.STATES.FAILED, 'not_recorded');
      Companion.setMicrophoneNotice('no-audio');
    }""")
    expect(page.locator("#microphone-retry")).to_be_visible()


def recording(page: Page) -> None:
    _conversation(page)
    page.evaluate("""() => {
      const cue = document.getElementById('recording-cue');
      cue.hidden = false;
      cue.classList.add('on');
      document.getElementById('mic').classList.add('armed', 'hands-free');
      document.getElementById('hands-free').setAttribute('aria-pressed', 'true');
      document.getElementById('speaker').setAttribute('aria-pressed', 'false');
      for (const frame of document.querySelectorAll('.avatar-chip-frame')) frame.dataset.presence = 'listening';
    }""")


def conversations(page: Page) -> None:
    _conversation(page)
    if page.locator("#history").is_visible():
        page.locator("#history").click()
    expect(page.locator("#session-list .session-card").first).to_be_visible()


def search(page: Page) -> None:
    conversations(page)
    page.locator("#session-search").fill("sister")
    page.wait_for_timeout(600)
    page.evaluate("""() => {
      const line = document.createElement('p');
      line.className = 'session-snippet';
      line.innerHTML = '<span class="session-snippet-role">You:</span> my <mark>sister</mark> called';
      document.querySelector('.session-card').append(line);
    }""")


def _sheet(page: Page) -> None:
    expect(page.locator(".sheet.show")).to_be_visible()


def more(page: Page) -> None:
    page.locator("#more").click()
    _sheet(page)


def choice(page: Page) -> None:
    more(page)
    page.locator(".sheet.show button[data-id='voice']").click()
    expect(page.locator(".sheet.show button[data-id='patient']")).to_be_visible()


def companions(page: Page) -> None:
    home(page)
    page.locator("#avatar-pick").click()
    _sheet(page)


def deletion(page: Page) -> None:
    page.evaluate("""() => { void Sheet.open({title: I18n.t('deleteConversationQuestion'), subtitle: 'Morning anxiety',
      options: [
        {id: 'a', label: I18n.t('deleteConversation'), description: I18n.t('deleteConversationDesc'), tone: 'danger'},
        {id: 'b', label: I18n.t('deleteAndForget'), description: I18n.t('deleteAndForgetDesc'), tone: 'danger-hard'},
      ], cancelLabel: I18n.t('cancel')}); }""")
    _sheet(page)


def _workspace(page: Page, tab: str) -> None:
    page.evaluate("() => setWorkspaceVisible(true)")
    page.evaluate("tab => MemorySurface.select(tab)", tab)
    page.wait_for_selector("#model-nodes:not([aria-busy])", state="attached")


def memory(page: Page) -> None:
    _workspace(page, "memories")
    page.locator("#review-queue").click()
    expect(page.locator("#review-queue-list")).to_be_visible()


def check_ins(page: Page) -> None:
    _workspace(page, "outreach")
    # The notification settings are one folded row in this tab; open it, as a person would.
    fold = page.locator(".notification-settings .settings-toggle")
    if fold.count() and fold.get_attribute("aria-expanded") != "true":
        fold.click()
    expect(page.locator(".channel-settings").first).to_be_visible()


def your_data(page: Page) -> None:
    _workspace(page, "data")
    expect(page.locator("#delete-card")).to_be_visible()


def detail(page: Page) -> None:
    page.evaluate("""() => {
      document.getElementById('model-detail-body').innerHTML =
        '<p>From a conversation.</p><dl><dt>Status</dt><dd>Confirmed</dd></dl><a href="#x">Open it</a>';
      document.getElementById('model-detail').showModal();
    }""")


def crisis(page: Page) -> None:
    page.evaluate("() => openCrisisResources()")
    expect(page.locator("#crisis-resources")).to_be_visible()


def accounts(page: Page) -> None:
    page.add_script_tag(url="/ui/owner-accounts.js")
    page.evaluate("() => { void OwnerAccounts.open(); }")
    expect(page.locator("[data-account-id='acct_off']")).to_be_visible()


def focus(page: Page) -> None:
    home(page)
    page.evaluate("() => document.getElementById('hands-free').click()")
    expect(page.locator("#focus-mode")).to_be_visible()
    page.evaluate(
        "() => { Transport.observe({ peer: 'connected', channel: 'open' }); Companion.setServerPresence('listening'); }"
    )
    expect(page.locator("#focus-avatar-frame")).to_have_attribute("data-presence", "listening")


def focus_reflection(page: Page) -> None:
    focus(page)
    page.evaluate(
        """() => {
          const ref = {
            id: 'ref-light-1',
            claim_kind: 'node',
            claim_id: 7,
            state: 'delivered',
            statement_snapshot: 'Late-evening calls leave me drained',
            rendered_text: 'You have mentioned feeling drained after late-evening calls lately — does that ring true?',
            quotes: ['Late calls leave me drained'],
          };
          const controls = MemorySurface.renderReflectionControls(ref, {});
          Companion.showFocusReflection({ id: ref.id, text: ref.rendered_text, controls });
        }"""
    )
    expect(page.locator("#focus-reflection")).to_be_visible()


SCREENS: dict[str, Callable[[Page], None]] = {
    "home": home, "chat": chat, "typing": typing, "notices": notices, "loading": loading, "microphone": microphone,
    "recording": recording, "conversations": conversations, "search": search, "more": more, "choice": choice,
    "companions": companions, "deletion": deletion, "memory": memory, "check-ins": check_ins, "your-data": your_data,
    "detail": detail, "crisis": crisis, "accounts": accounts, "focus": focus, "focus-reflection": focus_reflection,
}


def show(page: Page, name: str) -> None:
    SCREENS[name](page)
    page.mouse.move(0, 0)
    _settle(page)
