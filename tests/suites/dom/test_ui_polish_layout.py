"""What the owner sees on the account screens and the conversation, measured.

Each check here guards a defect found by looking at the rendered app on a phone
(360-414 px) and a desktop (1280 px): a control the browser drew raw, a field
with no visible edge, a control stretched across a desktop, a tap target too
small for a thumb. Each one was shown failing on the code before its fix.
"""

from __future__ import annotations

import base64
import json
import os
import re
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import HERE, ORIGIN, AppHarness, registered_here
from tests.utils.password_policy import assert_password_minimum
from tests.utils.type_contracts import CdpCommands

pytestmark = pytest.mark.dom

_SHELL = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    '<link rel="stylesheet" href="/ui/tokens.css"><link rel="stylesheet" href="/styles.css">'
    '</head><body><main id="app"><button id="talk">Talk</button></main>'
    '<script src="/ui/account-gate.js"></script></body></html>'
)

_COLUMN_MAX_PX = 22 * 16 + 1
STATIC = HERE.parents[2] / "src" / "therapy" / "server" / "static"


def _gate(page: Page, me: dict[str, object], width: int, status: int = 200) -> None:
    page.set_viewport_size({"width": width, "height": 800})
    if me.get("passkeys"):
        registered_here(page)

    def auth(route: Route) -> None:
        route.fulfill(
            status=status, content_type="application/json", body=json.dumps(me)
        )

    page.route("**/api/auth/**", auth)
    page.route(
        ORIGIN,
        lambda route: route.fulfill(status=200, content_type="text/html", body=_SHELL),
    )
    page.goto(ORIGIN)
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    page.evaluate("() => document.fonts.ready")


_LOCKED: dict[str, object] = {
    "mode": "required",
    "signed_in": True,
    "locked": True,
    "pin_set": True,
    "passkeys": 1,
    "recently_unlocked": False,
}
_OFFER: dict[str, object] = {
    "mode": "required",
    "signed_in": True,
    "locked": False,
    "pin_set": False,
    "passkeys": 0,
    "recently_unlocked": True,
}

_CONTROLS = """(sheetId) => {
  const sheet = document.getElementById(sheetId);
  const vw = document.documentElement.clientWidth;
  return [...sheet.querySelectorAll("button, input, a")].map((el) => {
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    const column = sheet.querySelector("h1").getBoundingClientRect();
    return {
      name: el.id || el.name || el.textContent.trim(),
      offCentre: Math.abs((r.left + r.right) / 2 - (column.left + column.right) / 2),
      tag: el.tagName.toLowerCase(),
      width: r.width, height: r.height, left: r.left, right: r.right, vw,
      border: s.borderTopStyle !== "none" && parseFloat(s.borderTopWidth) >= 1,
      background: s.backgroundColor,
    };
  });
}"""


@pytest.mark.parametrize("width", [360, 1280])
@pytest.mark.parametrize(
    ("me", "status", "sheet_id"),
    [
        (_LOCKED, 200, "therapy-lock"),
        (_OFFER, 200, "therapy-lock-offer"),
        ({}, 503, "therapy-unreachable"),
    ],
)
def test_lock_screens_draw_styled_controls_in_one_column(
    static_page: Page, width: int, me: dict[str, object], status: int, sheet_id: str
) -> None:
    _gate(static_page, me, width, status)
    static_page.locator(f"#{sheet_id}").wait_for(state="visible")
    controls = static_page.evaluate(_CONTROLS, sheet_id)
    assert controls
    for control in controls:
        assert control["height"] >= 44, (
            f"{control['name']} is {control['height']}px tall"
        )
        assert control["left"] >= 0, control
        assert control["right"] <= control["vw"], control
        assert control["width"] <= _COLUMN_MAX_PX, (
            f"{control['name']} stretches {control['width']}px across a {width}px screen"
        )
        assert control["offCentre"] <= 2, f"{control['name']} sits off the column"
        if control["tag"] == "input":
            assert control["border"], f"{control['name']} has no visible edge"
    title = static_page.evaluate(
        "(id) => getComputedStyle(document.getElementById(id + '-title')).fontFamily",
        sheet_id,
    )
    assert title.strip('"').startswith("Newsreader"), title


def test_the_lock_screen_names_one_primary_action(static_page: Page) -> None:
    _gate(static_page, _LOCKED, 360)
    static_page.locator("#therapy-lock").wait_for(state="visible")
    filled = static_page.evaluate(
        """() => [...document.querySelectorAll('#therapy-lock button')]
          .filter((b) => getComputedStyle(b).backgroundColor === 'rgb(127, 184, 174)')
          .map((b) => b.id || b.textContent.trim())"""
    )
    assert filled == ["therapy-lock-passkey"], filled


def test_sign_in_fields_have_a_visible_edge(static_page: Page) -> None:
    static_page.set_viewport_size({"width": 360, "height": 800})
    static_page.goto(f"{ORIGIN}signin.html")
    static_page.locator("#credentials").wait_for(state="visible")
    for field in ("#email", "#password"):
        style = static_page.evaluate(
            "(sel) => { const s = getComputedStyle(document.querySelector(sel));"
            " return [s.borderTopStyle, parseFloat(s.borderTopWidth)]; }",
            field,
        )
        assert style[0] == "solid", f"{field} border is {style}"
        assert style[1] >= 1, f"{field} border is {style}"


@pytest.mark.parametrize("width", [360, 1280])
def test_a_toast_is_one_flat_line_that_leaves_the_mic_free(
    app: AppHarness, width: int
) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 800})
    page.evaluate(
        "() => Toast.show({message: 'That action did not finish. Try again.',"
        " duration: 60000, noticeKey: 'polish-guard'})"
    )
    page.locator(".toast.show").wait_for(state="visible")
    page.wait_for_timeout(600)
    found = page.evaluate(
        """() => {
          const text = getComputedStyle(document.querySelector('.toast .msg'));
          const toast = document.querySelector('.toast').getBoundingClientRect();
          const mic = document.getElementById('mic').getBoundingClientRect();
          return {
            textBorder: text.borderTopStyle, textBackground: text.backgroundColor,
            textPadding: text.paddingTop,
            overlap: toast.bottom > mic.top && toast.top < mic.bottom
              && toast.right > mic.left && toast.left < mic.right,
          };
        }"""
    )
    assert found["textBorder"] == "none", found
    assert found["textBackground"] == "rgba(0, 0, 0, 0)", found
    assert found["textPadding"] == "0px", found
    assert not found["overlap"], "the toast covers the mic"


def _open_voice_timing(page: Page) -> None:
    page.click("#more")
    page.locator('.sheet.show .opt[data-id="voice"]').click()
    page.locator('.sheet.show .opt[data-id="patient"]').wait_for(state="visible")


def test_a_choice_sheet_marks_and_focuses_the_current_choice(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    _open_voice_timing(page)
    found = page.evaluate(
        """() => {
          const checked = document.querySelector('.sheet .opt[aria-checked="true"]');
          const box = checked.getBoundingClientRect();
          const title = checked.querySelector('.ot').getBoundingClientRect();
          const mark = checked.querySelector('.check').getBoundingClientRect();
          return {
            focused: document.activeElement === checked,
            markRightOfTitle: mark.left >= title.right,
            markCentered: Math.abs((mark.top + mark.bottom) / 2 - (box.top + box.bottom) / 2) <= 2,
          };
        }"""
    )
    assert found["focused"], "focus starts on an option that is not the current one"
    assert found["markRightOfTitle"], found
    assert found["markCentered"], found


def test_a_desktop_sheet_is_a_card_over_the_conversation(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    _open_voice_timing(page)
    page.wait_for_timeout(600)
    found = page.evaluate(
        """() => {
          const sheet = document.querySelector('.sheet').getBoundingClientRect();
          const chat = document.getElementById('chat').getBoundingClientRect();
          return {width: sheet.width, centre: (sheet.left + sheet.right) / 2,
                  chatCentre: (chat.left + chat.right) / 2};
        }"""
    )
    assert found["width"] <= 32 * 16 + 1, found
    assert abs(found["centre"] - found["chatCentre"]) <= 2, found


_SESSION = "sess-polish"
_PEAKS = base64.b64encode(
    bytes([30, 90, 160, 230, 180, 120, 60, 200, 140, 80] * 4)
).decode()
_REPLY = (
    "That sounds like a real shift. What do you think made the difference this time, "
    "was it something you did, or something in how she showed up?"
)


def _turn(turn_id: int, role: str, text: str, *, audio: bool) -> dict[str, object]:
    return {
        "id": turn_id,
        "session_id": _SESSION,
        "ts": "2026-12-07T21:10:00+00:00",
        "role": role,
        "modality": "voice" if audio else "text",
        "language": "en",
        "text": text,
        "has_audio": audio,
        "peaks": _PEAKS if audio else None,
        "audio_duration_ms": 6400 if audio else None,
    }


def _open_a_voice_conversation(app: AppHarness, width: int) -> Page:
    turns = [
        _turn(1, "assistant", "Good evening.", audio=False),
        _turn(2, "user", "Better than I expected.", audio=True),
        _turn(3, "assistant", _REPLY, audio=True),
    ]
    session = {
        "id": _SESSION,
        "started_at": "2026-12-07T21:10:00+00:00",
        "ended_at": None,
        "summary": None,
        "title": "Talking with my sister",
        "recap": None,
        "title_source": "auto",
    }
    app.api["/api/resumable"] = {"session_id": None}
    app.api["/api/sessions"] = {
        "sessions": [{**session, "persona": "luna", "turn_count": 3, "preview": _REPLY}]
    }
    app.api[f"/api/sessions/{_SESSION}"] = {"session": session, "turns": turns}
    app.reopen()
    page = app.page
    page.set_viewport_size({"width": width, "height": 800})
    page.wait_for_function(
        "() => document.querySelectorAll('#chat .voice-wave').length === 2",
        timeout=8000,
    )
    return page


def test_voice_bubble_controls_are_thumb_sized(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 360)
    small = page.evaluate(
        """() => [...document.querySelectorAll(
            '#chat .play-button, #chat .wave-bars, #chat .voice-transcript summary')]
          .map((el) => [el.className || el.tagName, el.getBoundingClientRect().height])
          .filter(([, h]) => h < 44)"""
    )
    assert small == [], small


def test_waveform_bars_stay_bars_in_a_wide_bubble(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 1280)
    page.evaluate(
        "() => document.querySelectorAll('#chat .voice-transcript').forEach((d) => { d.open = true; })"
    )
    widest = page.evaluate(
        "() => Math.max(...[...document.querySelectorAll('#chat .wave-bar')]"
        ".map((b) => b.getBoundingClientRect().width))"
    )
    assert widest <= 4.5, f"a waveform bar is {widest}px wide"
    gaps = page.evaluate(
        """() => [...document.querySelectorAll('#chat .voice-wave-row')].map((row) =>
          row.querySelector('.voice-duration').getBoundingClientRect().left
            - row.querySelector('.wave-bars').getBoundingClientRect().right)"""
    )
    assert max(gaps) <= 16, f"the duration drifts {max(gaps)}px from its waveform"


_CONTRAST = """(sel) => {
  const rgb = (c) => c.match(/[\\d.]+/g).slice(0, 3).map(Number)
    .map((v) => (c.startsWith("color(srgb") ? v * 255 : v));
  const lum = ([r, g, b]) => {
    const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  };
  return [...document.querySelectorAll(sel)].map((el) => {
    const bubble = el.closest('.msg');
    const a = lum(rgb(getComputedStyle(el).color));
    const b = lum(rgb(getComputedStyle(bubble).backgroundColor));
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
  });
}"""


def test_voice_bubble_labels_and_play_read_on_the_user_bubble(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 360)
    ratios = page.evaluate(
        _CONTRAST,
        "#chat .msg.user .voice-duration, #chat .msg.user .voice-transcript summary",
    )
    assert ratios
    assert min(ratios) >= 4.5, ratios
    fills = page.evaluate(
        """() => { const p = document.querySelector('#chat .msg.user .play-button');
          return [getComputedStyle(p).backgroundColor,
                  getComputedStyle(p.closest('.msg')).backgroundColor]; }"""
    )
    assert fills[0] != fills[1], f"the play button is the bubble's own fill {fills}"


def test_no_serif_text_asks_for_a_weight_the_font_does_not_ship(
    app: AppHarness,
) -> None:
    page = _open_a_voice_conversation(app, 360)
    heavy = page.evaluate(
        """() => [...document.querySelectorAll('body *')]
          .filter((el) => el.childNodes.length && [...el.childNodes].some(
            (n) => n.nodeType === 3 && n.textContent.trim()))
          .map((el) => [el, getComputedStyle(el)])
          .filter(([, s]) => s.fontFamily.replace(/"/g, '').startsWith('Newsreader')
            && Number(s.fontWeight) > 500 && s.display !== 'none')
          .map(([el, s]) => (el.id || el.className) + ':' + s.fontWeight)"""
    )
    assert heavy == [], f"synthetic bold on {heavy}"


_GRAPH: dict[str, object] = {
    "nodes": [
        {
            "id": "n1",
            "type": "person",
            "statement": "Has a sister",
            "status": "confirmed",
            "source": "conversation",
        },
        {
            "id": "n2",
            "type": "goal",
            "statement": "Phone out of the bedroom",
            "status": "proposed",
            "source": "conversation",
        },
    ],
    "edges": [],
    "pending_insights": [],
    "boundaries": [],
}


def test_memory_keeps_its_count_when_the_companions_load_late(app: AppHarness) -> None:
    index = json.loads((STATIC / "avatars" / "index.json").read_text())
    app.api["/api/graph"] = _GRAPH
    app.hang("/avatars/index.json")
    app.reopen()
    page = app.page
    page.evaluate("() => setWorkspaceVisible(true)")
    page.wait_for_function(
        "() => document.getElementById('model-subtitle').textContent.includes('2 observations')"
    )
    app.answer_held("/avatars/index.json", index)
    page.wait_for_function(
        "() => document.getElementById('avatar-name').textContent.trim()"
    )
    page.wait_for_timeout(800)
    subtitle = page.evaluate(
        "() => document.getElementById('model-subtitle').textContent"
    )
    note = page.evaluate(
        "() => document.querySelector('#memory-note span').textContent"
    )
    assert "2 observations" in subtitle, subtitle
    assert "1 confirmed" in subtitle, subtitle
    assert "share one memory" not in subtitle, subtitle
    assert "share one memory" in note, note


def _open_memory(app: AppHarness, width: int) -> Page:
    app.api["/api/graph"] = _GRAPH
    page = app.page
    page.set_viewport_size({"width": width, "height": 800})
    page.evaluate("() => setWorkspaceVisible(true)")
    page.wait_for_selector("#model-graph .graph-cluster")
    return page


def test_memory_stars_are_legible_and_thumb_sized_on_a_phone(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    stars = page.evaluate(
        """() => [...document.querySelectorAll('#model-graph .graph-cluster')].map((g) => {
          const box = g.getBoundingClientRect();
          const label = g.querySelector('.graph-label').getBoundingClientRect();
          return {type: g.dataset.type, w: box.width, h: box.height, label: label.height};
        })"""
    )
    assert stars
    for star in stars:
        assert star["w"] >= 44, star
        assert star["h"] >= 44, star
        assert star["label"] >= 12, star
    page.wait_for_selector(".item-actions button")
    decisions = page.evaluate(
        "() => [...document.querySelectorAll('.item-actions button')]"
        ".map((b) => b.getBoundingClientRect().height)"
    )
    assert min(decisions) >= 44, decisions


def test_memory_filters_fade_only_when_they_scroll(app: AppHarness) -> None:
    page = _open_memory(app, 1280)
    room = page.evaluate(
        """() => { const row = document.getElementById('graph-status-chips');
          const last = row.lastElementChild.getBoundingClientRect();
          return [row.scrollWidth > row.clientWidth, row.getBoundingClientRect().right - last.right]; }"""
    )
    mask = page.evaluate(
        "() => getComputedStyle(document.getElementById('graph-status-chips')).maskImage"
    )
    assert room[0] or room[1] >= 32 or mask == "none", (
        f"the last chip sits under the fade: {room} {mask}"
    )


def test_an_open_transcript_offers_to_hide_it(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 360)
    summary = page.locator("#chat .msg.assistant .voice-transcript summary").first
    expect(summary).to_have_text("Show transcript")
    summary.click()
    expect(summary).to_have_text("Hide transcript")
    page.evaluate("() => I18n.setLocale('es')")
    expect(summary).to_have_text("Ocultar transcripción")
    summary.click()
    expect(summary).to_have_text("Mostrar transcripción")


@pytest.mark.parametrize(
    ("selector", "prop", "check"),
    [
        (".turn-banner", "color", "rgb(133, 149, 146)"),
        (".turn-banner", "fontSize", "13px"),
        (".network-banner", "fontSize", "13px"),
        ("#transport-retry", "minHeight", "44px"),
        ("#session-search", "fontSize", "16px"),
    ],
)
def test_banners_and_search_use_defined_tokens(
    app: AppHarness, selector: str, prop: str, check: str
) -> None:
    value = app.page.evaluate(
        "([sel, prop]) => getComputedStyle(document.querySelector(sel))[prop]",
        [selector, prop],
    )
    assert value == check, f"{selector} {prop} is {value}"


def test_sheet_descriptions_meet_aa_on_their_option(app: AppHarness) -> None:
    page = app.page
    _open_voice_timing(page)
    ratios = page.evaluate(
        _CONTRAST.replace("el.closest('.msg')", "el.closest('.opt')"), ".sheet .opt .od"
    )
    assert ratios
    assert min(ratios) >= 4.5, ratios


def test_a_voice_bubble_breathes_the_same_above_and_below(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 360)
    gaps = page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg.user')].filter((m) =>
            m.querySelector('.voice-transcript:not([open])')).map((m) => {
          const box = m.getBoundingClientRect();
          const play = m.querySelector('.play-button').getBoundingClientRect();
          const summary = m.querySelector('summary');
          const text = summary.getBoundingClientRect().bottom
            - parseFloat(getComputedStyle(summary).paddingBottom);
          return [play.top - box.top, box.bottom - text];
        })"""
    )
    assert gaps
    for above, below in gaps:
        assert abs(below - above) <= 4, f"{above}px above, {below}px below"


def test_conversation_cards_share_the_search_field_edge(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [
            {
                "id": "s-1",
                "started_at": "2026-12-05T08:00:00+00:00",
                "ended_at": "2026-12-05T08:30:00+00:00",
                "summary": None,
                "title": "Morning anxiety",
                "recap": None,
                "title_source": "auto",
                "persona": "luna",
                "turn_count": 4,
                "preview": "I kept rehearsing.",
                "pinned": False,
            }
        ]
    }
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-row")
    page.wait_for_timeout(600)
    edges = page.evaluate(
        """() => ['.sessions-search', '.sessions-new', '.session-group', '.session-row']
          .map((sel) => { const r = document.querySelector(sel).getBoundingClientRect();
                          return [sel, r.left, r.right]; })"""
    )
    lefts = {round(left) for _, left, _ in edges}
    rights = {round(right) for sel, _, right in edges if sel != ".session-group"}
    assert len(lefts) == 1, edges
    assert len(rights) == 1, edges


def test_the_landing_says_how_to_start_and_the_bar_holds_still(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    hint = page.locator("#talk-hint")
    expect(hint).to_be_visible()
    expect(hint).to_have_text("Click or hold to talk")
    expect(page.locator("#mic")).to_have_attribute("aria-label", "Hold to talk")
    near = page.evaluate(
        """() => { const h = document.getElementById('talk-hint').getBoundingClientRect();
          const mic = document.getElementById('mic').getBoundingClientRect();
          return mic.top - h.bottom; }"""
    )
    assert 0 <= near <= 48, f"the hint is {near}px above the mic"
    ring = page.evaluate(
        "() => getComputedStyle(document.getElementById('mic')).boxShadow"
    )
    assert "rgb(127, 184, 174)" in ring, f"the mic is not the accented control: {ring}"
    titles = page.evaluate(
        "() => ['text-toggle', 'hands-free'].map((id) => document.getElementById(id).title)"
    )
    assert all(titles), titles
    landing = page.evaluate(
        "() => document.getElementById('avatar-pick').getBoundingClientRect().height"
    )
    page.evaluate("() => document.documentElement.classList.add('conversation-active')")
    page.wait_for_timeout(600)
    talking = page.evaluate(
        "() => document.getElementById('avatar-pick').getBoundingClientRect().height"
    )
    assert landing == talking, f"the persona chip is {landing}px, then {talking}px"
    # While #chat is still empty, the welcome portrait stays visible (no blank screen).
    empty_portrait = page.evaluate(
        "() => document.querySelector('.companion-portrait').getBoundingClientRect().height"
    )
    assert empty_portrait > 40, "an empty conversation collapsed the portrait into a blank screen"
    # Once a message enters #chat, the portrait and hint collapse so the transcript has room.
    page.evaluate(
        "() => { const m = document.createElement('div'); m.className = 'msg user'; m.textContent = 'Hi'; document.getElementById('chat').append(m); }"
    )
    page.wait_for_timeout(600)
    portrait = page.evaluate(
        "() => document.querySelector('.companion-portrait').getBoundingClientRect().height"
    )
    assert portrait == 0, "the portrait stayed on screen once the conversation had messages"


def test_the_unreachable_lock_screen_explains_itself(static_page: Page) -> None:
    _gate(static_page, {}, 360, 503)
    static_page.locator("#therapy-unreachable").wait_for(state="visible")
    body = static_page.evaluate(
        "() => [...document.querySelectorAll('#therapy-unreachable > p:not([role])')]"
        ".map((p) => p.textContent.trim()).filter(Boolean)"
    )
    assert body, "the unreachable screen says nothing beyond its title"


def test_the_memory_title_is_set_like_every_other_title(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    gap = page.evaluate(
        "() => document.getElementById('memory-note').getBoundingClientRect().top"
        " - document.getElementById('model-subtitle').getBoundingClientRect().bottom"
    )
    assert gap >= 8, f"the summary line is {gap}px above the note"
    font = page.evaluate(
        "() => { const s = getComputedStyle(document.querySelector('.workspace-header h2'));"
        " return [s.fontFamily, s.fontWeight]; }"
    )
    assert font[0].strip('"').startswith("Newsreader"), font
    assert int(font[1]) <= 500, font


def test_desktop_banners_sit_on_the_conversation_column(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    found = page.evaluate(
        """() => {
          document.getElementById('network-banner').hidden = false;
          document.getElementById('network-banner-text').textContent = 'Connection lost.';
          const banner = document.getElementById('network-banner').getBoundingClientRect();
          const chat = document.getElementById('chat');
          const box = chat.getBoundingClientRect();
          const s = getComputedStyle(chat);
          return {banner: [banner.left, banner.right],
                  composer: [box.left + parseFloat(s.paddingLeft),
                             box.right - parseFloat(s.paddingRight)]};
        }"""
    )
    assert abs(found["banner"][0] - found["composer"][0]) <= 1, found
    assert abs(found["banner"][1] - found["composer"][1]) <= 1, found


def test_small_controls_are_44px_in_their_own_box(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    page.wait_for_selector(".claim-more")
    more = page.evaluate(
        "() => { const r = document.querySelector('.claim-more').getBoundingClientRect();"
        " return [r.width, r.height]; }"
    )
    assert min(more) >= 44, more
    page.evaluate("() => setWorkspaceVisible(false)")
    page.click("#history")
    search = page.evaluate(
        "() => document.getElementById('session-search').getBoundingClientRect().height"
    )
    assert search >= 44, search


def test_sign_in_buttons_show_keyboard_focus(static_page: Page) -> None:
    static_page.set_viewport_size({"width": 360, "height": 800})
    static_page.goto(f"{ORIGIN}signin.html")
    static_page.locator("#credentials").wait_for(state="visible")
    static_page.focus("#password")
    static_page.keyboard.press("Tab")
    outline = static_page.evaluate(
        "() => { const s = getComputedStyle(document.activeElement);"
        " return [document.activeElement.id, s.outlineStyle, s.outlineColor]; }"
    )
    assert outline[0] == "submit", outline
    assert outline[1] == "solid", outline
    assert outline[2] == "rgb(182, 224, 216)", outline


@pytest.mark.parametrize("width", [360, 1280])
def test_a_toast_never_hides_the_newest_message(app: AppHarness, width: int) -> None:
    page = _open_a_voice_conversation(app, width)
    page.evaluate(
        """() => { for (let i = 0; i < 6; i += 1) addMessage('user', 'Line ' + i, 'en');
          const chat = document.getElementById('chat'); chat.scrollTop = chat.scrollHeight; }"""
    )
    page.evaluate(
        "() => Toast.show({message: 'That action did not finish. Try again.',"
        " duration: 60000, noticeKey: 'polish-guard'})"
    )
    page.locator(".toast.show").wait_for(state="visible")
    page.wait_for_timeout(600)
    found = page.evaluate(
        """() => { const msgs = document.querySelectorAll('#chat .msg');
          const last = msgs[msgs.length - 1].getBoundingClientRect();
          const toast = document.querySelector('.toast').getBoundingClientRect();
          return {lastBottom: last.bottom, toastTop: toast.top}; }"""
    )
    assert found["lastBottom"] <= found["toastTop"], found


def test_the_transcript_fades_under_the_title(app: AppHarness) -> None:
    mask = app.page.evaluate(
        "() => { const s = getComputedStyle(document.getElementById('chat'));"
        " return s.maskImage || s.webkitMaskImage; }"
    )
    assert mask.startswith("linear-gradient"), mask
    assert mask.endswith("24px)"), f"the fade is shallower than a line of text: {mask}"


def test_desktop_memory_keeps_the_conversation_measure(app: AppHarness) -> None:
    page = _open_memory(app, 1280)
    width = page.evaluate(
        "() => document.getElementById('memory-tabs').getBoundingClientRect().width"
    )
    assert width <= 46 * 16 + 1, f"memory tabs stretch {width}px"


def test_the_assistant_chip_has_no_light_theme_ring(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 360)
    ring = page.evaluate(
        "() => { const s = getComputedStyle(document.querySelector('#chat .assistant-chip'));"
        " return [s.borderTopColor, s.boxShadow]; }"
    )
    assert ring[0] != "rgba(255, 255, 255, 0.78)", ring
    assert ring[1] == "none", ring


def test_the_lock_screen_separates_fingerprint_from_pin(static_page: Page) -> None:
    _gate(static_page, _LOCKED, 360)
    static_page.locator("#therapy-lock-pin").wait_for(state="visible")
    edge = static_page.evaluate(
        "() => { const s = getComputedStyle(document.getElementById('therapy-lock-pin'));"
        " return [s.borderTopStyle, parseFloat(s.paddingTop)]; }"
    )
    assert edge[0] == "solid", edge
    assert edge[1] >= 16, edge


def test_more_shows_what_each_setting_is_set_to(app: AppHarness) -> None:
    page = app.page
    page.click("#more")
    page.locator(".sheet.show").wait_for(state="visible")
    rows = page.evaluate(
        """() => [...document.querySelectorAll('.sheet .opt')].map((o) => {
          const label = o.querySelector('.ot');
          const value = o.querySelector('.ov');
          const l = label && label.getBoundingClientRect();
          const v = value && value.getBoundingClientRect();
          return [label && label.textContent, value && value.textContent,
                  v ? v.left - l.right : null, v ? Math.abs(v.top - l.top) : null];
        })"""
    )
    for name in (
        "Reply language",
        "App language",
        "Pause before sending",
    ):
        row = next(row for row in rows if row[0] == name)
        assert row[1], f"{name} hides its current value: {rows}"
        assert row[2] >= -1, f"{name}'s value is not in its own column: {rows}"
        assert row[3] <= 8, f"{name}'s value is not on its title's line: {rows}"
    # An on/off setting shows what it is set to as the switch it is thrown with.
    for name in ("Recording sound", "Recording vibration"):
        switch = page.locator(".sheet .opt", has=page.locator(".ot", has_text=name))
        assert switch.get_attribute("role") == "switch", f"{name} does not show its state"
        assert switch.get_attribute("aria-checked") in {"true", "false"}, name
        track = switch.evaluate("el => { const s = getComputedStyle(el, '::after'); return [parseFloat(s.width), s.content]; }")
        assert track[0] >= 40, f"{name} has no visible switch: {track}"
        assert track[1] != "none", f"{name} has no visible switch: {track}"


def test_the_landing_portrait_sits_in_the_middle_of_the_free_space(
    app: AppHarness,
) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.wait_for_timeout(500)
    gaps = page.evaluate(
        """() => { const header = document.querySelector('.app-header').getBoundingClientRect();
          const portrait = document.querySelector('.companion-portrait').getBoundingClientRect();
          const hint = document.getElementById('talk-hint').getBoundingClientRect();
          return [portrait.top - header.bottom, hint.top - portrait.bottom]; }"""
    )
    assert abs(gaps[0] - gaps[1]) <= 24, (
        f"{gaps[0]}px above the portrait, {gaps[1]}px below"
    )


def test_the_desktop_header_shares_the_conversation_edge(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 1280)
    edges = page.evaluate(
        """() => { const title = document.getElementById('session-title');
          return [document.getElementById('avatar-pick').getBoundingClientRect().left,
            title.getBoundingClientRect().left + parseFloat(getComputedStyle(title).paddingLeft)]; }"""
    )
    assert abs(edges[0] - edges[1]) <= 1, edges


def test_a_sheet_without_a_subtitle_still_spaces_its_title(app: AppHarness) -> None:
    page = app.page
    page.click("#more")
    page.locator(".sheet.show").wait_for(state="visible")
    gap = page.evaluate(
        """() => document.querySelector('.sheet .opt').getBoundingClientRect().top
          - document.querySelector('.sheet h3').getBoundingClientRect().bottom"""
    )
    assert gap >= 12, f"the first option is {gap}px under the title"


def test_unplayed_waveform_bars_meet_non_text_contrast(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 360)
    ratios = page.evaluate(
        _CONTRAST.replace(
            "getComputedStyle(el).color", "getComputedStyle(el).backgroundColor"
        ),
        "#chat .wave-bar:not(.played)",
    )
    assert ratios
    assert min(ratios) >= 3, f"unplayed bars are {min(ratios):.2f}:1 on their bubble"


def test_sign_in_sets_body_type_and_a_divided_or(static_page: Page) -> None:
    static_page.set_viewport_size({"width": 360, "height": 800})
    static_page.goto(f"{ORIGIN}signin.html")
    static_page.locator("#or").wait_for(state="visible")
    found = static_page.evaluate(
        """() => ({
          line: getComputedStyle(document.body).lineHeight,
          title: getComputedStyle(document.querySelector('h1')).fontSize,
          rule: getComputedStyle(document.getElementById('or'), '::before').height,
        })"""
    )
    assert found["line"] != "normal", found
    assert found["title"] == "32px", found
    assert found["rule"] == "1px", found


def test_the_current_choice_is_marked_without_focus(app: AppHarness) -> None:
    page = app.page
    _open_voice_timing(page)
    fills = page.evaluate(
        """() => { document.activeElement.blur();
          return [...document.querySelectorAll('.sheet .opt:not(.ghost)')].map((o) =>
            [o.getAttribute('aria-checked'), getComputedStyle(o).backgroundColor]); }"""
    )
    chosen = {fill for checked, fill in fills if checked == "true"}
    others = {fill for checked, fill in fills if checked != "true"}
    assert chosen, fills
    assert chosen.isdisjoint(others), f"the current choice looks like the rest: {fills}"


def test_memory_graph_box_fits_its_drawing(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    box = page.evaluate(
        "() => { const r = document.getElementById('model-graph').getBoundingClientRect();"
        " return [r.width, r.height]; }"
    )
    assert box[1] <= box[0] * 300 / 720 + 2, (
        f"the graph box is {box[1]}px for a {box[0]}px row"
    )


def test_names_and_empty_states_follow_the_tokens(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 360)
    name = page.evaluate(
        "() => getComputedStyle(document.querySelector('#chat .assistant-name')).color"
    )
    assert name == "rgb(232, 237, 235)", f"the persona name is {name}"
    app.api["/api/sessions"] = {"sessions": []}
    app.reopen()
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.wait_for_selector(".sessions-empty")
    edges = page.evaluate(
        "() => [document.querySelector('.sessions-search').getBoundingClientRect().left,"
        " document.querySelector('.sessions-empty').getBoundingClientRect().left"
        " + parseFloat(getComputedStyle(document.querySelector('.sessions-empty')).paddingLeft)]"
    )
    assert abs(edges[0] - edges[1]) <= 1, edges


def _session(sid: str, title: str, *, ended: bool, pinned: bool) -> dict[str, object]:
    return {
        "id": sid,
        "started_at": "2026-12-05T08:00:00+00:00",
        "ended_at": "2026-12-05T08:30:00+00:00" if ended else None,
        "summary": None,
        "title": title,
        "recap": None,
        "title_source": "auto",
        "persona": "luna",
        "turn_count": 6,
        "preview": "A line.",
        "pinned": pinned,
    }


def test_the_live_conversation_reads_as_current_and_says_end(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [
            _session("s-pin", "Pinned one", ended=True, pinned=True),
            {
                **_session("s-live", "Live one", ended=False, pinned=False),
                "started_at": (datetime.now(UTC) - timedelta(days=1)).isoformat(),
            },
            _session("s-old", "Old one", ended=True, pinned=False),
        ]
    }
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-end")
    page.wait_for_timeout(500)
    found = page.evaluate(
        """() => { const card = (t) => [...document.querySelectorAll('.session-card')]
            .find((c) => c.textContent.includes(t));
          const s = (t) => getComputedStyle(card(t));
          const end = document.querySelector('.session-end');
          const meta = end.closest('.session-meta');
          return {
            live: [s('Live one').backgroundColor, s('Live one').boxShadow],
            old: [s('Old one').backgroundColor, s('Old one').boxShadow],
            pinned: s('Pinned one').boxShadow,
            endText: end.textContent.trim(),
            metaHeight: meta.getBoundingClientRect().height,
          }; }"""
    )
    assert found["live"] != found["old"], found
    assert "127, 184, 174" not in found["pinned"], found
    assert "62, 98, 92" not in found["pinned"], found
    assert found["endText"] == "End", found
    assert found["metaHeight"] <= 46, f"the meta line wraps: {found}"


def test_the_desktop_dock_keeps_its_side_controls_by_the_mic(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.wait_for_timeout(400)
    reach = page.evaluate(
        """() => { const mic = document.getElementById('mic').getBoundingClientRect();
          const aa = document.getElementById('text-toggle').getBoundingClientRect();
          return mic.left - aa.right; }"""
    )
    assert reach <= 140, f"Aa sits {reach}px from the mic"


def test_registration_states_the_password_rule_up_front(static_page: Page) -> None:
    static_page.route(
        "**/api/auth/invitations/inspect",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body='{"state": "pending"}'
        ),
    )
    static_page.goto(f"{ORIGIN}signin.html#invite=tok-1")
    static_page.locator('#credentials[data-mode="register"]').wait_for(state="visible")
    label = static_page.locator("#password-label").inner_text()
    assert_password_minimum(label)


def test_memory_secondary_buttons_sit_right_in_their_card(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    page.wait_for_selector(".claim-decide button")
    found = page.evaluate(
        """() => { const note = getComputedStyle(document.getElementById('memory-note-dismiss'));
          const reject = [...document.querySelectorAll('.claim-decide button')]
            .find((b) => !b.classList.contains('confirm'));
          return {note: note.backgroundColor, reject: getComputedStyle(reject).backgroundColor,
                  card: getComputedStyle(reject.closest('.model-item')).backgroundColor}; }"""
    )
    assert found["note"] == "rgba(0, 0, 0, 0)", found
    assert found["reject"] != found["card"], found


def test_the_presence_ring_sits_inside_the_persona_chip(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 360)
    page.wait_for_timeout(500)
    inset = page.evaluate(
        """() => { const chip = document.getElementById('avatar-pick').getBoundingClientRect();
          const ring = document.querySelector('#avatar-chip-frame .breath-ring')
            .getBoundingClientRect();
          return Math.min(ring.top - chip.top, chip.bottom - ring.bottom, ring.left - chip.left); }"""
    )
    assert inset >= 2, f"the ring is {inset}px from the chip's edge"


def test_memory_edges_are_visible_and_never_cross_a_label(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    found = page.evaluate(
        """() => ({edge: getComputedStyle(document.querySelector('.graph-edge')).stroke,
          halo: getComputedStyle(document.querySelector('.graph-label')).paintOrder})"""
    )
    assert found["edge"] != "rgb(38, 49, 46)", found
    assert found["halo"].startswith("stroke"), found


@pytest.mark.parametrize(
    "attribute",
    ["noSound", "captureFailed", "stillFinishing", "memoryOnly", "recoveryUnavailable"],
)
def test_a_system_note_is_never_dressed_as_my_message(
    app: AppHarness, attribute: str
) -> None:
    page = _open_a_voice_conversation(app, 360)
    found = page.evaluate(
        """(attribute) => {
          const note = addMessage('user', 'A note about my message.', null);
          note.dataset['voice' + attribute[0].toUpperCase() + attribute.slice(1)] = 'true';
          const mine = [...document.querySelectorAll('#chat .msg.user')]
            .find((m) => !Object.keys(m.dataset).some((k) => k.startsWith('voice') && k !== 'voiceTurn'));
          const s = getComputedStyle(note);
          return {border: s.borderTopStyle, fill: s.backgroundColor,
                  mineFill: mine ? getComputedStyle(mine).backgroundColor : null};
        }""",
        attribute,
    )
    assert found["border"] == "dashed", found
    assert found["fill"] == "rgba(0, 0, 0, 0)", found


def test_a_sign_in_error_points_at_its_field(static_page: Page) -> None:
    static_page.route(
        "**/api/auth/invitations/inspect",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body='{"state": "pending"}'
        ),
    )
    static_page.goto(f"{ORIGIN}signin.html#invite=tok-1")
    static_page.locator('#credentials[data-mode="register"]').wait_for(state="visible")
    static_page.fill("#email", "maria@example.com")
    static_page.fill("#password", "correcthorse1")
    static_page.fill("#confirm", "correcthorse2")
    static_page.click("#submit")
    static_page.locator("#form-error:not(:empty)").wait_for()
    found = static_page.evaluate(
        """() => { const c = document.getElementById('confirm');
          return {invalid: c.getAttribute('aria-invalid'),
                  described: c.getAttribute('aria-describedby'),
                  focused: document.activeElement === c,
                  border: getComputedStyle(c).borderTopColor,
                  others: ['email', 'password'].map((id) =>
                    document.getElementById(id).getAttribute('aria-invalid'))}; }"""
    )
    assert found["invalid"] == "true", found
    assert found["described"] == "form-error", found
    assert found["focused"], found
    assert found["border"] == "rgb(217, 164, 65)", found
    assert found["others"] == [None, None], found


def test_a_primary_button_reads_on_its_accent(app: AppHarness) -> None:
    page = app.page
    page.evaluate("() => showTranscriptRetry(() => {})")
    page.locator(".transcript-retry button.primary").wait_for(state="visible")
    ratio = page.evaluate(
        _CONTRAST.replace("el.closest('.msg')", "el"),
        ".transcript-retry button.primary",
    )
    assert ratio[0] >= 4.5, f"Retry reads at {ratio[0]:.2f}:1"


def test_a_phone_header_clears_the_status_bar(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    cdp = cast(CdpCommands, page.context.new_cdp_session(page))
    cdp.send("Emulation.setSafeAreaInsetsOverride", {"insets": {"top": 32}})
    page.wait_for_timeout(200)
    top = page.evaluate(
        "() => parseFloat(getComputedStyle(document.querySelector('.app-header')).paddingTop)"
    )
    assert top >= 32, f"the header starts {top}px from the top under a 32px status bar"


def test_the_lock_offer_takes_focus_and_closes_on_escape(static_page: Page) -> None:
    _gate(static_page, _OFFER, 360)
    static_page.locator("#therapy-lock-offer").wait_for(state="visible")
    inside = static_page.evaluate(
        "() => document.getElementById('therapy-lock-offer').contains(document.activeElement)"
    )
    assert inside, "focus stayed behind the offer"
    static_page.keyboard.press("Escape")
    expect(static_page.locator("#therapy-lock-offer")).to_have_count(0)


_CHANNEL: dict[str, object] = {
    "channel": "check_in",
    "enabled": True,
    "timezone": "UTC",
    "timezone_source": "auto",
    "timezone_declined": None,
    "quiet_start": "22:00",
    "quiet_end": "07:00",
    "schedule_time": "18:00",
    "schedule_day": 3,
    "frequency": "weekly",
    "topic": None,
    "updated_at": "2026-12-01T00:00",
}


def test_memory_forms_draw_app_fields_not_browser_controls(app: AppHarness) -> None:
    app.api["/api/proactivity"] = {"channels": [_CHANNEL]}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    page = _open_memory(app, 360)
    page.click("#memory-tab-outreach")
    # The settings have a screen of their own; shown in the tab here, the way a failed load shows them.
    page.evaluate("() => document.querySelector('.notification-settings').setAttribute('data-open', '')")
    page.wait_for_selector(".channel-settings select")
    fields = page.evaluate(
        """() => [...document.querySelectorAll(
            '.workspace input:not([type=file]):not([type=checkbox]):not([type=radio]), .workspace select')]
          .filter((el) => el.getBoundingClientRect().height > 0)
          .map((el) => { const s = getComputedStyle(el);
            return [el.id || el.name || el.type, parseFloat(s.borderTopLeftRadius),
                    s.backgroundColor, el.getBoundingClientRect().height]; })"""
    )
    assert fields
    for name, radius, fill, height in fields:
        assert radius >= 8, f"{name} keeps the browser's square corners"
        assert fill == "rgb(28, 37, 35)", f"{name} keeps the browser's fill {fill}"
        assert height >= 44, f"{name} is {height}px tall"


def test_the_file_picker_keeps_its_own_row(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    page.click("#memory-tab-data")
    page.wait_for_selector("#research-file")
    room = page.evaluate(
        """() => { const input = document.getElementById('research-file');
          const form = document.getElementById('research-upload').getBoundingClientRect();
          return [input.closest('label').getBoundingClientRect().width, form.width]; }"""
    )
    assert room[0] >= room[1] - 2, f"the picker gets {room[0]}px of a {room[1]}px row"


def test_the_companion_picker_reads_portrait_name_tagline_check(
    app: AppHarness,
) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#avatar-pick")
    page.wait_for_selector(".sheet .opt.persona .check")
    found = page.evaluate(
        """() => { const opt = document.querySelector('.sheet .opt.persona:has(.check)');
          const r = (sel) => opt.querySelector(sel).getBoundingClientRect();
          return {img: r('img'), name: r('.ot'), tag: r('.od'), check: r('.check')}; }"""
    )
    assert found["name"]["left"] >= found["img"]["right"], found
    assert found["tag"]["left"] >= found["img"]["right"], found
    assert found["tag"]["top"] >= found["name"]["bottom"] - 1, found
    assert found["check"]["left"] >= found["name"]["right"] - 1, found


def test_opening_memory_keeps_the_top_row_in_place(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    bar = page.evaluate(
        "() => { const r = document.getElementById('more').getBoundingClientRect();"
        " return (r.top + r.bottom) / 2; }"
    )
    page = _open_memory(app, 360)
    back = page.evaluate(
        "() => { const r = document.getElementById('model-close').getBoundingClientRect();"
        " return (r.top + r.bottom) / 2; }"
    )
    assert abs(back - bar) <= 6, f"the top row moves from {bar}px to {back}px"


def test_a_focused_invalid_field_rings_in_the_warning_colour(static_page: Page) -> None:
    static_page.route(
        "**/api/auth/invitations/inspect",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body='{"state": "pending"}'
        ),
    )
    static_page.goto(f"{ORIGIN}signin.html#invite=tok-1")
    static_page.locator('#credentials[data-mode="register"]').wait_for(state="visible")
    static_page.fill("#email", "maria@example.com")
    static_page.fill("#password", "correcthorse1")
    static_page.fill("#confirm", "correcthorse2")
    static_page.press("#confirm", "Enter")
    static_page.locator("#form-error:not(:empty)").wait_for()
    ring = static_page.evaluate(
        "() => getComputedStyle(document.activeElement).outlineColor"
    )
    assert ring == "rgb(217, 164, 65)", ring


def test_keyboard_focus_opens_a_conversations_row_actions(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-1", "Row one", ended=True, pinned=False)]
    }
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-row .session-swipe-actions button")
    page.focus(".session-row .session-swipe-actions button")
    page.keyboard.press("Shift+Tab")
    page.keyboard.press("Tab")
    page.wait_for_timeout(600)
    shift = page.evaluate(
        "() => new DOMMatrix(getComputedStyle(document.querySelector('.session-row .session-card'))"
        ".transform).m41"
    )
    assert shift < -100, f"the focused action stays under the card (shift {shift})"


def test_the_crisis_dialog_uses_the_apps_type_field_and_link(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.evaluate("() => openCrisisResources()")
    page.locator("#crisis-resources[open]").wait_for()
    found = page.evaluate(
        """() => { const d = document.getElementById('crisis-resources');
          const s = (el) => getComputedStyle(el);
          return {title: s(d.querySelector('h2')).fontFamily,
                  select: parseFloat(s(document.getElementById('crisis-country')).borderTopLeftRadius),
                  link: d.querySelector('#crisis-fallback a').getBoundingClientRect().height,
                  linkEdge: s(d.querySelector('#crisis-fallback a')).borderTopStyle}; }"""
    )
    assert found["title"].strip('"').startswith("Newsreader"), found
    assert found["select"] >= 8, found
    assert found["link"] >= 44, found
    assert found["linkEdge"] == "solid", found


def test_tab_stays_inside_focus_mode(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.wait_for_timeout(500)
    page.click("#hands-free")
    page.locator("#focus-mode:not([hidden])").wait_for()
    for key in ("Tab", "Tab", "Shift+Tab"):
        page.keyboard.press(key)
        inside = page.evaluate(
            "() => document.getElementById('focus-mode').contains(document.activeElement)"
        )
        assert inside, (
            f"{key} left focus mode for {page.evaluate('() => document.activeElement.id')}"
        )


def test_a_multiline_sheet_field_uses_the_body_font(app: AppHarness) -> None:
    page = app.page
    page.evaluate(
        "() => { Sheet.text({title: 'Edit', label: 'Text', value: 'Some words', maxLength: 100,"
        " multiline: true, saveLabel: 'Save', cancelLabel: 'Cancel'}); }"
    )
    page.wait_for_selector(".sheet-input textarea")
    found = page.evaluate(
        "() => { const s = getComputedStyle(document.querySelector('.sheet-input textarea'));"
        " return [s.fontFamily, parseFloat(s.paddingLeft), parseFloat(s.fontSize)]; }"
    )
    assert found[0].strip('"').startswith("Inter"), found
    assert found[1] >= 8, found
    assert found[2] >= 16, found


def test_notes_about_my_message_stay_on_my_side(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 360)
    found = page.evaluate(
        """() => { const note = addMessage('user', I18n.t('voiceMessageUnheard'), null);
          note.dataset.voiceUnheard = 'true';
          const chat = document.getElementById('chat').getBoundingClientRect();
          const r = note.getBoundingClientRect();
          return [r.left - chat.left, chat.width]; }"""
    )
    assert found[0] >= found[1] * 0.2, (
        f"the note starts {found[0]}px into a {found[1]}px column"
    )


def test_sign_in_says_each_thing_once(static_page: Page) -> None:
    static_page.set_viewport_size({"width": 360, "height": 800})
    static_page.goto(f"{ORIGIN}signin.html")
    static_page.locator("#credentials").wait_for(state="visible")
    assert static_page.locator("#status").is_hidden(), (
        "a second line repeats the heading"
    )
    static_page.route(
        "**/api/auth/invitations/inspect",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body='{"state": "pending"}'
        ),
    )
    static_page.goto(f"{ORIGIN}signin.html?return_to=%2F#invite=tok-1")
    static_page.locator('#credentials[data-mode="register"]').wait_for(state="visible")
    heading = static_page.evaluate(
        "() => { const h = document.getElementById('credentials-title');"
        " return [h.textContent, h.getBoundingClientRect().width]; }"
    )
    assert heading[0], "the form lost its accessible heading"
    assert heading[1] <= 1, f"the heading repeats the invitation on screen: {heading}"


def test_forgetting_a_memory_says_so(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    page.locator(".claim-more").first.click()
    page.locator('.sheet.show .opt[data-id="delete"]').click()
    page.locator('.sheet.show .opt[data-id="confirm"]').click()
    toast = page.locator(".toast.show .msg")
    toast.wait_for()
    assert toast.inner_text() == "Memory forgotten", toast.inner_text()


_VISIBILITY = """
(() => {
  let hidden = false;
  Object.defineProperty(document, "visibilityState", {
    configurable: true, get: () => (hidden ? "hidden" : "visible"),
  });
  window.__setHidden = (value) => {
    hidden = value;
    document.dispatchEvent(new Event("visibilitychange"));
  };
})();
"""


def test_a_lock_screen_that_changes_keeps_focus_inside(static_page: Page) -> None:
    static_page.add_init_script(_VISIBILITY)
    offline = {"value": False}

    def auth(route: Route) -> None:
        if offline["value"]:
            route.abort()
            return
        route.fulfill(
            status=200, content_type="application/json", body=json.dumps(_LOCKED)
        )

    static_page.route("**/api/auth/**", auth)
    static_page.route(
        ORIGIN,
        lambda route: route.fulfill(status=200, content_type="text/html", body=_SHELL),
    )
    static_page.goto(ORIGIN)
    static_page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    static_page.locator("#therapy-lock").wait_for(state="visible")
    static_page.focus("#therapy-lock-pin input")
    offline["value"] = True
    static_page.evaluate(
        "() => { window.__setHidden(true); window.__setHidden(false); }"
    )
    static_page.locator("#therapy-unreachable").wait_for(state="visible")
    inside = static_page.evaluate(
        "() => document.getElementById('therapy-unreachable').contains(document.activeElement)"
    )
    assert inside, "focus fell out of the lock screen when it changed"


def test_the_lock_offer_ends_on_more_than_one_word(static_page: Page) -> None:
    _gate(static_page, _OFFER, 360)
    static_page.locator("#therapy-lock-offer").wait_for(state="visible")
    last = static_page.evaluate(
        """() => { const p = document.querySelector('#therapy-lock-offer p');
          const range = document.createRange();
          range.selectNodeContents(p);
          const lines = [...range.getClientRects()];
          const end = lines[lines.length - 1];
          const words = p.textContent.trim().split(/\\s+/);
          let width = 0;
          for (const r of lines) if (Math.abs(r.top - end.top) < 2) width += r.width;
          return [width, p.getBoundingClientRect().width, words.length]; }"""
    )
    assert last[0] >= last[1] * 0.25, (
        f"a lone word: the last line is {last[0]}px of {last[1]}px"
    )


def test_a_pinned_card_marks_itself_with_a_straight_bar(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-pin", "Pinned", ended=True, pinned=True)]
    }
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-card.pinned")
    found = page.evaluate(
        """() => { const card = document.querySelector('.session-card.pinned');
          return [getComputedStyle(card).boxShadow, getComputedStyle(card, '::before').content,
                  getComputedStyle(card, '::before').top]; }"""
    )
    assert found[0] == "none", (
        f"the marker is an inset shadow that bends round the corners: {found}"
    )
    assert found[1] != "none", found


def test_a_pending_reflection_confirms_in_the_affirmative_colour(
    app: AppHarness,
) -> None:
    graph = dict(_GRAPH)
    graph["pending_insights"] = [
        {
            "id": "i1",
            "statement_snapshot": "You have been sleeping badly this week.",
            "rendered_text": 'Last week you said "I barely slept."',
            "claim_kind": "node",
            "state": "shown",
            "delivered_at": "2026-12-23T10:00:00+00:00",
        }
    ]
    app.api["/api/graph"] = graph
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.evaluate("() => setWorkspaceVisible(true)")
    page.locator("#memory-tab-outreach").click()
    page.wait_for_selector("#pending-insights .item-actions button.confirm")
    found = page.evaluate(
        """() => { const b = document.querySelector('#pending-insights .item-actions button.confirm');
          const card = b.closest('.model-item').getBoundingClientRect();
          return [getComputedStyle(b).backgroundColor, b.getBoundingClientRect().width, card.width]; }"""
    )
    assert found[0] == "rgb(95, 178, 131)", f"Confirm spends the accent: {found}"
    assert found[1] < found[2] * 0.85, f"Confirm stretches across its card: {found}"


def test_an_empty_lock_message_leaves_the_screen_centred(static_page: Page) -> None:
    _gate(static_page, {}, 360, 503)
    static_page.locator("#therapy-unreachable").wait_for(state="visible")
    gaps = static_page.evaluate(
        """() => { const gate = document.getElementById('therapy-unreachable');
          const kids = [...gate.children].filter((c) => c.textContent.trim()
            || c.querySelector('button, input, a'));
          const g = gate.getBoundingClientRect();
          return [kids[0].getBoundingClientRect().top - g.top,
                  g.bottom - kids[kids.length - 1].getBoundingClientRect().bottom]; }"""
    )
    assert abs(gaps[0] - gaps[1]) <= 4, f"{gaps[0]}px above, {gaps[1]}px below"


@pytest.mark.parametrize("tab", ["memories", "data", "outreach"])
def test_memory_never_scrolls_sideways_on_a_320px_phone(
    app: AppHarness, tab: str
) -> None:
    app.api["/api/proactivity"] = {"channels": [_CHANNEL]}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    page = _open_memory(app, 320)
    page.click(f"#memory-tab-{tab}")
    page.wait_for_timeout(500)
    found = page.evaluate(
        """() => { const vw = document.documentElement.clientWidth;
          const wide = [...document.querySelectorAll('.workspace *')].filter((el) => {
            const r = el.getBoundingClientRect(); return r.width && r.right > vw + 1
              && !el.closest('.filter-chips'); }).map((el) => el.id || el.tagName);
          return [document.documentElement.scrollWidth, vw, wide]; }"""
    )
    assert found[0] <= found[1], f"the page scrolls sideways: {found}"
    assert found[2] == [], f"past the right edge: {found}"


@pytest.mark.fake_clock
def test_a_disabled_mic_does_not_look_ready(app: AppHarness) -> None:
    ready = app.page.evaluate(
        "() => getComputedStyle(document.getElementById('mic')).boxShadow"
    )
    app.start_conversation()
    app.go_offline()
    assert app.mic_disabled
    app.page.wait_for_timeout(600)
    off = app.page.evaluate(
        "() => getComputedStyle(document.getElementById('mic')).boxShadow"
    )
    assert off != ready, f"the disabled mic keeps its ready ring: {off}"
    assert "127, 184, 174" not in off, off


def test_reconnecting_shows_a_presence_ring(app: AppHarness) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.drive("disconnected")
    assert app.transport == "degraded"
    app.page.wait_for_timeout(600)
    ring = app.page.evaluate(
        "() => { const f = document.querySelector('[data-presence=\"reconnecting\"]');"
        " return f ? getComputedStyle(f.querySelector('.breath-ring')).borderTopColor : null; }"
    )
    assert ring == "rgb(217, 164, 65)", f"reconnecting draws no ring colour: {ring}"


def test_memory_card_buttons_stand_off_their_card(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    page.click("#memory-tab-data")
    page.wait_for_selector("#data-export")
    found = page.evaluate(
        """() => { const b = document.getElementById('data-export');
          return [getComputedStyle(b).backgroundColor,
                  getComputedStyle(b.closest('.workspace-card')).backgroundColor]; }"""
    )
    assert found[0] != found[1], f"the button is the card's own fill: {found}"


def test_english_memory_speaks_of_memories_not_claims(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    heading = page.locator("#model-list h3").first.inner_text()
    assert heading == "Memories", heading


def test_selects_draw_the_apps_chevron(app: AppHarness) -> None:
    app.api["/api/proactivity"] = {"channels": [_CHANNEL]}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    page = _open_memory(app, 360)
    page.click("#memory-tab-outreach")
    # The settings have a screen of their own; shown in the tab here, the way a failed load shows them.
    page.evaluate("() => document.querySelector('.notification-settings').setAttribute('data-open', '')")
    page.wait_for_selector(".channel-settings select")
    look = page.evaluate(
        "() => { const s = getComputedStyle(document.querySelector('.channel-settings select'));"
        " return [s.appearance, s.backgroundImage.startsWith('url(')]; }"
    )
    assert look == ["none", True], look


def test_hovering_a_control_keeps_its_own_ring(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.wait_for_timeout(400)
    rest = page.evaluate(
        "() => getComputedStyle(document.getElementById('mic')).boxShadow"
    )
    page.hover("#mic")
    page.wait_for_timeout(600)
    hovered = page.evaluate(
        "() => getComputedStyle(document.getElementById('mic')).boxShadow"
    )
    assert "127, 184, 174" in hovered, (
        f"hovering the mic drops its ring: {rest} -> {hovered}"
    )
    page.hover("#text-toggle")
    page.wait_for_timeout(600)
    aux = page.evaluate(
        "() => getComputedStyle(document.getElementById('text-toggle')).boxShadow"
    )
    assert "inset" in aux, f"hovering Aa drops its edge: {aux}"


def _gate_with_pin(page: Page, answers: list[int], locale: str = "en-US") -> list[str]:
    seen: list[str] = []
    page.add_init_script(
        f"Object.defineProperty(navigator, 'language', {{ get: () => {locale!r} }});"
    )

    def auth(route: Route) -> None:
        path = route.request.url.split("localhost", 1)[1]
        seen.append(path)
        if path.startswith("/api/auth/unlock/pin"):
            route.fulfill(
                status=answers.pop(0), content_type="application/json", body="{}"
            )
            return
        locked = {**_LOCKED, "passkeys": 0}
        route.fulfill(
            status=200, content_type="application/json", body=json.dumps(locked)
        )

    page.route("**/api/auth/**", auth)
    page.route(
        ORIGIN,
        lambda route: route.fulfill(status=200, content_type="text/html", body=_SHELL),
    )
    page.goto(ORIGIN)
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    page.locator("#therapy-lock").wait_for(state="visible")
    return seen


def test_a_wrong_pin_points_back_at_the_pin(static_page: Page) -> None:
    _gate_with_pin(static_page, [403])
    static_page.fill("#therapy-lock-pin input", "1111")
    static_page.press("#therapy-lock-pin input", "Enter")
    expect(static_page.locator("#therapy-lock-message")).to_contain_text("Wrong PIN")
    found = static_page.evaluate(
        """() => { const i = document.querySelector('#therapy-lock-pin input');
          return [i.getAttribute('aria-invalid'), i.getAttribute('aria-describedby'),
                  document.activeElement === i]; }"""
    )
    assert found == ["true", "therapy-lock-message", True], found


def test_an_empty_pin_is_not_sent(static_page: Page) -> None:
    seen = _gate_with_pin(static_page, [])
    static_page.press("#therapy-lock-pin input", "Enter")
    expect(static_page.locator("#therapy-lock-message")).to_contain_text(
        "Enter your PIN"
    )
    assert not [path for path in seen if path.startswith("/api/auth/unlock/pin")], seen


def test_the_lock_screen_speaks_portuguese(static_page: Page) -> None:
    _gate_with_pin(static_page, [], "pt-BR")
    expect(static_page.locator("#therapy-lock-title")).to_have_text(
        "O TheraPy está bloqueado"
    )


@pytest.mark.parametrize("width", [360, 1280])
def test_opening_a_transcript_leaves_the_waveform_alone(
    app: AppHarness, width: int
) -> None:
    page = _open_a_voice_conversation(app, width)
    bar = "() => document.querySelector('#chat .msg.assistant .wave-bar').getBoundingClientRect().width"
    closed = page.evaluate(bar)
    page.locator("#chat .msg.assistant .voice-transcript summary").first.click()
    page.wait_for_timeout(300)
    opened = page.evaluate(bar)
    assert abs(opened - closed) <= 0.5, f"bars go from {closed}px to {opened}px"


def test_the_transcript_toggle_draws_the_apps_chevron(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 360)
    found = page.evaluate(
        """() => { const s = document.querySelector('#chat .voice-transcript summary');
          return [getComputedStyle(s).display, getComputedStyle(s, '::before').maskImage
                  || getComputedStyle(s, '::before').webkitMaskImage]; }"""
    )
    assert found[0] == "flex", (
        f"the browser's disclosure triangle is still drawn: {found}"
    )
    assert found[1].startswith("url("), found


def test_desktop_memory_spends_one_accent_fill(app: AppHarness) -> None:
    page = _open_memory(app, 1280)
    page.wait_for_timeout(500)
    filled = page.evaluate(
        """() => [...document.querySelectorAll('button')].filter((b) => {
            const r = b.getBoundingClientRect();
            return r.width && r.height && getComputedStyle(b).backgroundColor === 'rgb(127, 184, 174)';
          }).map((b) => b.id || b.className || b.textContent.trim())"""
    )
    assert len(filled) == 1, f"more than one accent fill: {filled}"


@pytest.mark.parametrize("width", [320, 360, 1280])
def test_play_waveform_and_duration_share_one_line(app: AppHarness, width: int) -> None:
    page = _open_a_voice_conversation(app, width)
    rows = page.evaluate(
        """() => [...document.querySelectorAll('#chat .voice-wave-row')].map((row) =>
          ['.play-button', '.wave-bars', '.voice-duration'].map((s) => {
            const r = row.querySelector(s).getBoundingClientRect();
            return Math.round(r.top + r.height / 2);
          }))"""
    )
    assert len(rows) == 2
    for centres in rows:
        assert max(centres) - min(centres) <= 2, (
            f"the voice row wraps: centres {centres}"
        )


def test_focus_mode_covers_the_docked_rail(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.wait_for_timeout(500)
    page.click("#hands-free")
    page.locator("#focus-mode:not([hidden])").wait_for()
    page.wait_for_timeout(400)
    on_top = page.evaluate(
        """() => [[60, 120], [160, 400], [1200, 700]].map(([x, y]) =>
          document.getElementById('focus-mode').contains(document.elementFromPoint(x, y)))"""
    )
    assert all(on_top), f"the conversations rail shows through focus mode: {on_top}"


def test_a_transcript_opens_inside_its_bubble(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 1280)
    bubble = "() => document.querySelector('#chat .msg.assistant .voice-transcript').closest('.msg').getBoundingClientRect().width"
    closed = page.evaluate(bubble)
    page.locator("#chat .msg.assistant .voice-transcript summary").first.click()
    page.wait_for_timeout(300)
    opened = page.evaluate(bubble)
    assert abs(opened - closed) <= 1, f"the bubble jumps from {closed}px to {opened}px"


def test_a_crisis_dialog_that_cannot_load_countries_shows_no_dead_picker(
    app: AppHarness,
) -> None:
    page = app.page
    page.evaluate("window.I18n.setLocale('en')")
    page.route("**/api/crisis-resources", lambda route: route.abort())
    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="crisis"]').click(timeout=3000)
    dialog = page.get_by_role("dialog", name="Crisis resources")
    expect(dialog.get_by_role("status")).to_have_text(
        "Country settings are unavailable."
    )
    expect(dialog.locator("#crisis-country")).to_be_hidden()
    expect(dialog.locator('label[for="crisis-country"]')).to_be_hidden()
    expect(dialog.get_by_role("link", name="Find a Helpline")).to_be_visible()


def test_enter_on_end_does_not_also_open_the_conversation(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-live", "Live one", ended=False, pinned=False)]
    }
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-end")
    page.evaluate(
        """() => { window.__opened = 0;
          document.addEventListener('therapy:session-open', () => { window.__opened += 1; }); }"""
    )
    page.focus(".session-end")
    page.keyboard.press("Enter")
    page.wait_for_timeout(300)
    assert page.evaluate("() => window.__opened") == 0, (
        "Enter on End also opened the conversation"
    )
    page.focus(".session-card")
    page.keyboard.press(" ")
    page.wait_for_timeout(300)
    assert page.evaluate("() => window.__opened") == 1, (
        "Space does not open a conversation card"
    )


def test_the_conversation_title_clears_a_right_hand_notch(app: AppHarness) -> None:
    page = _open_a_voice_conversation(app, 800)
    page.set_viewport_size({"width": 800, "height": 360})
    cdp = cast(CdpCommands, page.context.new_cdp_session(page))
    cdp.send("Emulation.setSafeAreaInsetsOverride", {"insets": {"right": 44}})
    page.wait_for_timeout(200)
    right = page.evaluate(
        "() => parseFloat(getComputedStyle(document.getElementById('session-title')).paddingRight)"
    )
    assert right >= 44, f"the title runs {right}px from a 44px notch"


def test_the_memory_count_asks_for_what_the_button_asks_for(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    expect(page.locator("#model-subtitle")).to_contain_text("to confirm")
    expect(page.locator("#model-subtitle")).not_to_contain_text("review")


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_voice_timing_names_the_mic_not_the_halo(app: AppHarness, locale: str) -> None:
    page = app.page
    page.evaluate(f"window.I18n.setLocale('{locale}')")
    _open_voice_timing(page)
    sheet = page.locator(".sheet.show")
    assert "halo" not in sheet.inner_text().lower()


def test_correcting_a_memory_uses_the_apps_field(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    page.locator(".claim-more").first.click()
    page.locator('.sheet.show .opt[data-id="edit"]').click()
    page.locator(".claim-inline-editor textarea").wait_for()
    page.wait_for_timeout(400)
    page.screenshot(path=".local/ui-polish-loop/scratch/claim-editor.png")
    found = page.evaluate(
        """() => { const t = document.querySelector('.claim-inline-editor textarea');
          const s = getComputedStyle(t);
          const box = t.getBoundingClientRect(), row = t.parentElement.getBoundingClientRect();
          const actions = t.nextElementSibling.getBoundingClientRect();
          return { font: parseFloat(s.fontSize), family: s.fontFamily, radius: s.borderTopLeftRadius,
                   bg: s.backgroundColor, width: box.width, room: row.width, gap: actions.top - box.bottom }; }"""
    )
    assert found["font"] >= 16, found
    assert "Inter" in found["family"], found
    assert found["radius"] == "12px", found
    assert found["bg"] != "rgba(0, 0, 0, 0)", found
    assert abs(found["width"] - found["room"]) <= 1, found
    assert found["gap"] >= 8, found


@pytest.mark.parametrize("width", [360, 1280])
def test_every_graph_label_sits_inside_the_graph(app: AppHarness, width: int) -> None:
    page = _open_memory(app, width)
    boxes = page.evaluate(
        """() => [...document.querySelectorAll('#model-graph .graph-label')].map((t) => {
          const b = t.getBBox(); return [t.textContent, b.y, b.y + b.height]; })"""
    )
    assert len(boxes) >= 2, boxes
    for name, top, bottom in boxes:
        assert top >= 0, f"{name} spans {top:.0f}-{bottom:.0f} of a 300-unit graph"
        assert bottom <= 300, f"{name} spans {top:.0f}-{bottom:.0f} of a 300-unit graph"


@pytest.mark.parametrize("platform", [False, True])
def test_the_lock_offer_promises_only_what_it_offers(
    static_page: Page, platform: bool
) -> None:
    static_page.add_init_script(
        f"""window.PublicKeyCredential = window.PublicKeyCredential || function () {{}};
        PublicKeyCredential.isUserVerifyingPlatformAuthenticatorAvailable =
          () => Promise.resolve({str(platform).lower()});"""
    )
    _gate(static_page, _OFFER, 360)
    offer = static_page.locator("#therapy-lock-offer")
    offer.wait_for(state="visible")
    expect(offer.locator("#therapy-lock-offer-passkey")).to_have_count(
        1 if platform else 0
    )
    body = offer.locator("p").first.inner_text()
    assert ("fingerprint" in body) is platform, body


@pytest.mark.parametrize(
    ("locale", "reply", "app_name"),
    # The reply-language sheet names each language in itself, so its row does too.
    [("en", "English", "English"), ("es", "English", "Español")],
)
def test_more_names_languages_as_its_sheets_do(
    app: AppHarness, locale: str, reply: str, app_name: str
) -> None:
    page = app.page
    page.set_viewport_size({"width": 320, "height": 800})
    page.evaluate(f"window.I18n.setLocale('{locale}')")
    page.evaluate("() => { langSelect.value = 'en'; }")
    page.locator("#more").click()
    sheet = page.locator(".sheet.show")
    sheet.wait_for(state="visible")
    expect(sheet.locator('.opt[data-id="language"] .ov')).to_have_text(reply)
    expect(sheet.locator('.opt[data-id="interface"] .ov')).to_have_text(app_name)
    spill = sheet.evaluate(
        """(s) => [...s.querySelectorAll('.opt .ov')].map((v) =>
          v.getBoundingClientRect().right - v.closest('.opt').getBoundingClientRect().right)"""
    )
    assert max(spill) <= 0, f"a value runs past its row by {max(spill)}px"


@pytest.mark.parametrize("width", [320, 360, 414])
def test_memory_status_chips_run_to_the_screen_edge(
    app: AppHarness, width: int
) -> None:
    page = _open_memory(app, width)
    found = page.evaluate(
        """() => { const row = document.getElementById('graph-status-chips');
          const r = row.getBoundingClientRect(), first = row.firstElementChild.getBoundingClientRect();
          return { left: r.left, right: r.right, first: first.left,
                   page: document.documentElement.scrollWidth - innerWidth }; }"""
    )
    assert found["left"] == 0, f"the chip row stops short of the edge: {found}"
    assert found["right"] == width, f"the chip row stops short of the edge: {found}"
    assert found["first"] == 16, f"the first chip leaves the gutter: {found}"
    assert found["page"] <= 0, found


def test_a_memory_card_sits_evenly_in_its_frame(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    found = page.evaluate(
        """() => [...document.querySelectorAll('#model-list .model-item')]
          .filter((c) => !c.querySelector('.claim-decide'))
          .map((c) => { const r = c.getBoundingClientRect();
            const head = c.querySelector('.claim-head').getBoundingClientRect();
            const meta = c.querySelector('.meta').getBoundingClientRect();
            return [Math.round(head.top - r.top), Math.round(r.bottom - meta.bottom)]; })"""
    )
    assert found, "no settled memory card to measure"
    for above, below in found:
        assert abs(above - below) <= 2, (
            f"{above}px above the card's text, {below}px below"
        )


def test_focus_mode_keeps_its_exit_in_reach_on_a_short_screen(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 800, "height": 360})
    page.wait_for_timeout(500)
    page.click("#hands-free")
    page.locator("#focus-mode:not([hidden])").wait_for()
    scrolls = page.evaluate(
        """() => { const f = document.getElementById('focus-mode');
          f.scrollTop = f.scrollHeight; return f.scrollHeight - f.clientHeight; }"""
    )
    assert scrolls > 0, (
        "the screen is tall enough that nothing scrolls; the check proves nothing"
    )
    page.wait_for_timeout(200)
    exit_box = page.locator("#focus-exit").bounding_box()
    assert exit_box is not None
    assert exit_box["y"] >= 0, f"the exit scrolled off the top: {exit_box}"


@pytest.mark.parametrize(("width", "filled"), [(1280, False), (360, True)])
def test_the_docked_rail_leaves_the_mic_the_primary_weight(
    app: AppHarness, width: int, filled: bool
) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 800})
    if width < 960:
        page.click("#history")
    page.locator(".sessions-new").wait_for(state="visible")
    page.wait_for_timeout(600)
    fill = page.evaluate(
        "() => getComputedStyle(document.querySelector('.sessions-new')).backgroundColor"
    )
    assert (fill == "rgb(127, 184, 174)") is filled, (
        f"New conversation fill at {width}px: {fill}"
    )


def test_the_review_queue_shows_that_it_opens_in_place(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    queue = page.locator("#review-queue")
    queue.wait_for(state="visible")

    def chevron() -> list[str]:
        return queue.evaluate(
            """(b) => { const s = getComputedStyle(b, '::after');
              return [s.maskImage || s.webkitMaskImage, s.transform]; }"""
        )

    closed = chevron()
    assert closed[0].startswith("url("), f"no disclosure chevron: {closed}"
    queue.click()
    page.wait_for_timeout(600)
    assert chevron()[1] != closed[1], "the chevron does not turn when the queue opens"


def test_crisis_resources_says_what_it_holds_in_more(app: AppHarness) -> None:
    page = app.page
    page.click("#more")
    row = page.locator('.sheet.show .opt[data-id="crisis"]')
    row.wait_for(state="visible")
    expect(row.locator(".od")).to_have_text("Helplines and emergency numbers.")


def test_a_hovered_sheet_row_keeps_its_description_readable(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.click("#more")
    row = page.locator('.sheet.show .opt[data-id="voice"]')
    row.hover()
    page.wait_for_timeout(600)
    ratio = page.evaluate(
        _CONTRAST.replace("el.closest('.msg')", "el.closest('.opt')"),
        '.sheet.show .opt[data-id="voice"] .od',
    )
    assert ratio[0] >= 4.5, f"a hovered row's description reads at {ratio[0]:.2f}:1"


def test_the_live_conversation_card_sits_evenly_in_its_frame(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [
            _session("s-live", "Live one", ended=False, pinned=False),
            _session("s-old", "Old one", ended=True, pinned=False),
        ]
    }
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-end")
    page.wait_for_timeout(400)
    gaps = page.evaluate(
        """() => [...document.querySelectorAll('.session-card')].map((c) => {
          const r = c.getBoundingClientRect();
          const t = c.querySelector('.session-title').getBoundingClientRect();
          const range = document.createRange();
          range.selectNodeContents(c.querySelector('.session-meta').firstChild);
          const m = range.getBoundingClientRect();
          return [c.textContent.includes('Live one'), Math.round(t.top - r.top), Math.round(r.bottom - m.bottom)];
        })"""
    )
    live = next(g for g in gaps if g[0])
    old = next(g for g in gaps if not g[0])
    assert abs(live[2] - old[2]) <= 2, (
        f"the live card ends {live[2]}px below its text, others {old[2]}px"
    )


_EDGE = """(sel) => {
  const rgb = (c) => c.match(/[\\d.]+/g).slice(0, 4).map(Number)
    .map((v, k) => (c.startsWith("color(srgb") && k < 3 ? v * 255 : v));
  const lum = ([r, g, b]) => {
    const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  };
  const ground = (el) => {
    for (let n = el.parentElement; n; n = n.parentElement) {
      const c = rgb(getComputedStyle(n).backgroundColor);
      if (c.length < 4 || c[3] > 0) return c;
    }
    return rgb(getComputedStyle(document.body).backgroundColor);
  };
  return [...document.querySelectorAll(sel)].map((el) => {
    const s = getComputedStyle(el);
    const shadow = s.boxShadow.match(/rgba?\\([^)]*\\)(?= 0px 0px 0px 1px inset)/);
    const raw = rgb(parseFloat(s.borderTopWidth) ? s.borderTopColor : shadow[0]);
    const a = raw.length > 3 ? raw[3] : 1, under = ground(el);
    const edge = lum(raw.slice(0, 3).map((v, i) => v * a + under[i] * (1 - a)));
    const g = lum(ground(el));
    return (Math.max(edge, g) + 0.05) / (Math.min(edge, g) + 0.05);
  });
}"""


def _edges_hold(ratios: list[float]) -> None:
    assert ratios, "no field to measure"
    for ratio in ratios:
        assert ratio >= 3, f"a field's edge reads at {ratio:.2f}:1 on its ground"


def test_sign_in_fields_show_their_edges(static_page: Page) -> None:
    static_page.set_viewport_size({"width": 360, "height": 800})
    static_page.goto(f"{ORIGIN}signin.html")
    static_page.locator("#email").wait_for(state="visible")
    _edges_hold(static_page.evaluate(_EDGE, "input:not([type=hidden])"))


def test_lock_fields_show_their_edges(static_page: Page) -> None:
    _gate(static_page, _OFFER, 360)
    static_page.locator("#therapy-lock-offer input").first.wait_for(state="visible")
    _edges_hold(static_page.evaluate(_EDGE, "#therapy-lock-offer input"))


def test_memory_fields_show_their_edges(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    page.evaluate("() => window.MemorySurface.select('data')")
    page.wait_for_timeout(400)
    _edges_hold(
        page.evaluate(
            _EDGE,
            ".workspace [data-memory-panel]:not([hidden]) input:not([type=file]):not(.sr-only)",
        )
    )


def test_the_rail_title_lines_up_with_the_header(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.locator(".sessions-head h2").wait_for(state="visible")
    page.wait_for_timeout(400)
    centres = page.evaluate(
        """() => ['.sessions-head h2', '.persona-chip', '#more'].map((s) => {
          const r = document.querySelector(s).getBoundingClientRect(); return r.top + r.height / 2; })"""
    )
    assert max(centres) - min(centres) <= 2, (
        f"the rail title and header sit at {centres}"
    )


def test_an_empty_memory_list_reads_as_an_empty_state(app: AppHarness) -> None:
    page = _open_memory(app, 1280)
    note = page.locator("#model-edges > p")
    expect(note).to_have_text("No matching relationships.")
    colour = note.evaluate("(el) => getComputedStyle(el).color")
    assert colour == "rgb(133, 149, 146)", f"the empty note reads as content: {colour}"


def test_a_focused_conversation_card_shows_its_ring(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-1", "Row one", ended=True, pinned=False)]
    }
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-card")
    page.focus("#session-search")
    page.keyboard.press("Tab")
    while not page.evaluate(
        "() => document.activeElement.classList.contains('session-card')"
    ):
        page.keyboard.press("Tab")
    page.wait_for_timeout(300)
    shot = page.locator(".session-row").screenshot()
    from io import BytesIO

    from PIL import Image

    img = Image.open(BytesIO(shot)).convert("RGB")
    ring = sum(
        1
        for x in range(img.width)
        for y in (1, 2, img.height - 3, img.height - 2)
        if sum(
            abs(a - b)
            for a, b in zip(cast(tuple[int, ...], img.getpixel((x, y))), (0xB6, 0xE0, 0xD8), strict=True)
        )
        < 60
    )
    assert ring > img.width, (
        f"the focus ring is clipped away: {ring} ring pixels on the row's edges"
    )


def test_every_text_field_shows_its_edge(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.locator(".sessions-search").wait_for(state="visible")
    ratios = page.evaluate(_EDGE, ".sessions-search")
    page.keyboard.press("Escape")
    page.click("#text-toggle")
    page.locator(".dock #text").wait_for(state="visible")
    ratios += page.evaluate(_EDGE, ".dock #text")
    page.evaluate(
        """() => { Sheet.text({ title: 'Rename', label: 'Name', value: 'x', maxLength: 80,
                               saveLabel: 'Save', cancelLabel: 'Cancel' }); }"""
    )
    page.locator(".sheet-input input").wait_for(state="visible")
    ratios += page.evaluate(_EDGE, ".sheet-input input")
    page.keyboard.press("Escape")
    page.evaluate("() => openCrisisResources()")
    page.locator("#crisis-country").wait_for(state="attached")
    ratios += page.evaluate(_EDGE, "#crisis-country")
    _edges_hold(ratios)


@pytest.mark.parametrize("width", [1280, 360])
def test_a_desktop_menu_opens_as_a_dialog_and_a_phone_menu_as_a_sheet(
    app: AppHarness, width: int
) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 800})
    page.click("#more")
    page.locator(".sheet.show").wait_for(state="visible")
    page.wait_for_timeout(600)
    found = page.evaluate(
        """() => { const s = document.querySelector('.sheet'); const r = s.getBoundingClientRect();
          return { top: r.top, bottom: r.bottom, centre: (r.top + r.bottom) / 2,
                   corner: parseFloat(getComputedStyle(s).borderBottomLeftRadius),
                   grab: getComputedStyle(s.querySelector('.grab')).display }; }"""
    )
    if width >= 960:
        assert abs(found["centre"] - 400) <= 2, (
            f"the desktop menu is not centred: {found}"
        )
        assert found["corner"] > 0, found
        assert found["grab"] == "none", found
        # The room above the title and beside it, wherever the padding is declared.
        pads = page.evaluate(
            """() => { const s = document.querySelector('.sheet').getBoundingClientRect();
              const t = document.querySelector('.sheet h3').getBoundingClientRect();
              return [Math.round(t.top - s.top), Math.round(t.left - s.left)]; }"""
        )
        assert pads[0] >= pads[1], f"the dialog's top is tighter than its sides: {pads}"
    else:
        assert found["bottom"] == 800, f"the phone menu left the bottom edge: {found}"
        assert found["grab"] != "none", found
    page.keyboard.press("Escape")
    page.wait_for_timeout(600)
    expect(page.locator(".sheet")).to_be_hidden()
    expect(page.locator("#more")).to_be_focused()


def test_no_graph_line_strikes_through_a_star(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    fills = page.evaluate(
        """() => [...document.querySelectorAll('#model-graph .graph-cluster circle, #model-graph .graph-node circle')]
          .map((c) => getComputedStyle(c).fill)"""
    )
    assert fills, "no star to check"
    see_through = [
        f for f in fills if re.search(r"/ 0?\.\d+\)|rgba\([^)]*, 0?\.\d+\)", f)
    ]
    assert not see_through, f"a star lets its edge show through: {see_through}"


def test_the_transcript_chevron_starts_on_the_bubbles_edge(app: AppHarness) -> None:
    from io import BytesIO

    from PIL import Image

    page = _open_a_voice_conversation(app, 360)
    summary = page.locator("#chat .msg.assistant .voice-transcript summary").first
    edge = page.evaluate(
        """() => { const s = document.querySelector('#chat .msg.assistant .voice-transcript summary');
          const play = s.closest('.voice-wave').querySelector('.play-button');
          return play.getBoundingClientRect().left - s.getBoundingClientRect().left; }"""
    )
    img = Image.open(BytesIO(summary.screenshot(scale="css"))).convert("RGB")
    ground = cast(tuple[int, ...], img.getpixel((img.width - 1, img.height // 2)))
    ink = next(
        x
        for x in range(img.width)
        if any(
            sum(abs(a - b) for a, b in zip(cast(tuple[int, ...], img.getpixel((x, y))), ground, strict=True))
            > 90
            for y in range(img.height)
        )
    )
    assert abs(ink - edge) <= 1.5, (
        f"the chevron starts {ink}px in; the play button at {edge}px"
    )


def test_the_active_dot_is_spaced_like_the_others(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-live", "Live one", ended=False, pinned=False)]
    }
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-active")
    found = page.evaluate(
        """() => { const meta = document.querySelector('.session-meta');
          const text = meta.firstChild, at = text.textContent.indexOf(' ·');
          const range = document.createRange();
          range.selectNodeContents(text);
          const end = range.getBoundingClientRect().right;
          range.setStart(text, at); range.setEnd(text, at + 1);
          const space = range.getBoundingClientRect().width;
          const gap = meta.querySelector('.session-active').getBoundingClientRect().left - end;
          return { gap, space }; }"""
    )
    assert abs(found["gap"] - found["space"]) <= 1, (
        f"the dot before Active is set apart: {found}"
    )


def test_a_hovered_destructive_choice_stays_readable_and_answers(
    app: AppHarness,
) -> None:
    page = _open_memory(app, 1280)
    page.locator(".claim-more").first.click()
    delete = page.locator('.sheet.show .opt[data-id="delete"]')
    delete.hover()
    page.wait_for_timeout(600)
    ratio = page.evaluate(
        _CONTRAST.replace("el.closest('.msg')", "el.closest('.opt')"),
        '.sheet.show .opt[data-id="delete"] .ot',
    )
    assert ratio[0] >= 4.5, f"a hovered Delete reads at {ratio[0]:.2f}:1"
    delete.click()
    confirm = page.locator('.sheet.show .opt[data-id="confirm"]')
    confirm.wait_for(state="visible")
    page.mouse.move(0, 0)
    page.wait_for_timeout(600)
    rest = confirm.evaluate("(el) => getComputedStyle(el).backgroundColor")
    confirm.hover()
    page.wait_for_timeout(600)
    hovered = confirm.evaluate("(el) => getComputedStyle(el).backgroundColor")
    assert hovered != rest, "the final Delete does not answer the pointer"


def test_renaming_a_conversation_uses_the_apps_field(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-1", "Row one", ended=True, pinned=False)]
    }
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    card = page.locator(".session-card").first
    card.wait_for(state="visible")
    page.wait_for_timeout(600)
    box = card.bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + 40, box["y"] + 20)
    page.mouse.down()
    page.wait_for_timeout(900)
    page.mouse.up()
    field = page.locator(".session-rename-input")
    field.wait_for(state="visible")
    pad = field.evaluate("(el) => parseFloat(getComputedStyle(el).paddingLeft)")
    assert pad >= 8, f"the title sits {pad}px from the field's edge"
    _edges_hold(page.evaluate(_EDGE, ".session-rename-input"))


@pytest.mark.parametrize("attribute", ["queued", "voicePending", "voiceNoSound"])
def test_a_not_yet_sent_note_shows_its_outline(app: AppHarness, attribute: str) -> None:
    page = _open_a_voice_conversation(app, 360)
    page.evaluate(
        """(attribute) => { const note = addMessage('user', 'Waiting to send.', null);
          note.dataset[attribute] = 'true'; note.id = 'probe-note'; }""",
        attribute,
    )
    _edges_hold(page.evaluate(_EDGE, "#probe-note"))


def test_a_chosen_filter_is_not_a_second_accent_fill(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    found = page.evaluate(
        """() => [...document.querySelectorAll('#graph-status-chips .filter-chip')].map((c) =>
          [c.getAttribute('aria-pressed'), getComputedStyle(c).backgroundColor])"""
    )
    chosen = [fill for pressed, fill in found if pressed == "true"]
    others = {fill for pressed, fill in found if pressed != "true"}
    assert chosen, found
    assert chosen[0] != "rgb(62, 98, 92)", (
        f"the chosen chip borrows the accent: {chosen[0]}"
    )
    assert chosen[0] not in others, "the chosen chip looks like the rest"


@pytest.mark.parametrize(
    ("locale", "talk_desktop", "talk_touch"),
    [
        ("en", "Click or hold to talk", "Hold to talk"),
        ("es", "Haz clic o mantén para hablar", "Mantén presionado para hablar"),
        ("pt", "Clique ou segure para falar", "Mantenha pressionado para falar"),
    ],
)
def test_the_talk_hint_names_no_single_device(
    app: AppHarness, locale: str, talk_desktop: str, talk_touch: str
) -> None:
    app.page.context.add_init_script("""(() => {
      const original = window.matchMedia.bind(window);
      let fine = true;
      const listeners = [];
      window.__setFinePointer = (value) => {
        fine = Boolean(value);
        for (const fn of listeners) fn({ matches: fine });
      };
      window.matchMedia = (q) => {
        if (q !== '(pointer: fine)') return original(q);
        return {
          media: q,
          get matches() { return fine; },
          addEventListener(type, fn) { if (type === 'change') listeners.push(fn); },
          removeEventListener() {},
        };
      };
    })();""")
    app.reopen()
    page = app.page
    page.set_viewport_size({"width": 320, "height": 568})
    page.evaluate(f"window.I18n.setLocale('{locale}')")
    expect(page.locator("#talk-hint")).to_have_text(talk_desktop)
    expect(page.locator("#mic")).to_have_attribute("aria-label", talk_touch)
    fit = page.evaluate("""() => {
      const hint = document.getElementById('talk-hint');
      const box = hint.getBoundingClientRect();
      const parent = hint.parentElement.getBoundingClientRect();
      return {
        left: box.left,
        right: box.right,
        parentLeft: parent.left,
        parentRight: parent.right,
        scrollWidth: hint.scrollWidth,
        clientWidth: hint.clientWidth,
      };
    }""")
    assert fit["left"] >= fit["parentLeft"] - 0.5, (locale, fit)
    assert fit["right"] <= fit["parentRight"] + 0.5, (locale, fit)
    assert fit["scrollWidth"] <= fit["clientWidth"] + 1, (locale, fit)
    alert_mutations = page.evaluate("""() => {
      const alert = document.getElementById('microphone-notice-text');
      alert.dataset.i18n = 'outageMicrophoneUnavailable';
      alert.textContent = window.I18n.t('outageMicrophoneUnavailable');
      let mutations = 0;
      const observer = new MutationObserver(() => { mutations += 1; });
      observer.observe(alert, { childList: true, characterData: true, subtree: true });
      window.__setFinePointer(false);
      const pending = observer.takeRecords();
      observer.disconnect();
      return mutations + pending.length;
    }""")
    assert alert_mutations == 0, f"pointer change rewrote an unrelated alert ({alert_mutations}x)"
    expect(page.locator("#talk-hint")).to_have_text(talk_touch)
    expect(page.locator("#mic")).to_have_attribute("aria-label", talk_touch)
    page.evaluate("window.__setFinePointer(true)")
    expect(page.locator("#talk-hint")).to_have_text(talk_desktop)
    expect(page.locator("#mic")).to_have_attribute("aria-label", talk_touch)
    assert page.locator("#focus-hint").count() == 0
    for key in ("focusMode", "exitFocusMode"):
        label = page.evaluate("k => I18n.t(k)", key)
        for bad_word in ("tap", "toca", "toque", "focus", "enfoque", "foco"):
            assert bad_word not in label.lower(), (locale, key, label)


def test_the_spanish_vibration_setting_says_presionar(app: AppHarness) -> None:
    app.page.evaluate("window.I18n.setLocale('es')")
    assert app.page.evaluate("() => I18n.t('recordingHapticDesc')") == (
        "Una vibración breve al presionar y al soltar para hablar."
    )


@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("voicePressStillHeld", "Aún se está terminando tu última grabación. Presiona de nuevo en un momento."),
        (
            "pushDeviceUnavailable",
            "Este dispositivo aún no está listo para recibir notificaciones. Presiona Comprobar de nuevo.",
        ),
    ],
)
def test_the_spanish_notices_say_presiona(app: AppHarness, key: str, text: str) -> None:
    if key == "voicePressStillHeld" and os.getenv("THERAPY_DOM_CAPTURE_V61"):
        pytest.skip("the older client has no such notice")
    app.page.evaluate("window.I18n.setLocale('es')")
    assert app.page.evaluate("key => I18n.t(key)", key) == text


def test_the_desktop_menu_fits_without_scrolling(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.click("#more")
    page.locator(".sheet.show").wait_for(state="visible")
    page.wait_for_timeout(600)
    spill = page.evaluate(
        "() => { const s = document.querySelector('.sheet'); return s.scrollHeight - s.clientHeight; }"
    )
    assert spill <= 0, f"the menu scrolls by {spill}px"


def test_tab_reaches_a_conversation_before_its_actions(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-1", "Row one", ended=True, pinned=False)]
    }
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-card")
    order = page.evaluate(
        """() => [...document.querySelector('.session-row').querySelectorAll('[tabindex="0"], button')]
          .map((el) => el.classList.contains('session-card') ? 'card' : el.className)"""
    )
    assert order[0] == "card", f"Tab meets {order[0]} before the conversation: {order}"


def test_a_pin_the_server_refuses_marks_the_pin(static_page: Page) -> None:
    _gate(static_page, _OFFER, 360)
    static_page.route(
        "**/api/auth/pin",
        lambda route: route.fulfill(
            status=422, content_type="application/json", body="{}"
        ),
    )
    form = static_page.locator("#therapy-lock-offer-pin")
    form.locator('input[name="pin"]').fill("12")
    form.locator('input[name="again"]').fill("12")
    form.locator('button[type="submit"]').click()
    expect(form.locator('input[name="pin"]')).to_have_attribute("aria-invalid", "true")


def test_cancelling_confirm_it_is_you_gives_focus_back(static_page: Page) -> None:
    me = {**_OFFER, "pin_set": True, "recently_unlocked": False}
    static_page.route(
        "**/api/auth/**",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body=json.dumps(me)
        ),
    )
    static_page.route(
        ORIGIN,
        lambda route: route.fulfill(
            status=200,
            content_type="text/html",
            body=_SHELL.replace(
                '<button id="talk">Talk</button>',
                '<button id="data-export">Download my data</button>',
            ),
        ),
    )
    static_page.set_viewport_size({"width": 360, "height": 800})
    static_page.goto(ORIGIN)
    static_page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    static_page.focus("#data-export")
    static_page.keyboard.press("Enter")
    static_page.locator("#therapy-confirm").wait_for(state="visible")
    static_page.keyboard.press("Escape")
    expect(static_page.locator("#therapy-confirm")).to_have_count(0)
    assert static_page.evaluate("() => document.activeElement.id") == "data-export"


@pytest.mark.parametrize("width", [360, 1280])
def test_a_long_menu_keeps_its_way_out_in_view(app: AppHarness, width: int) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 800 if width > 400 else 640})
    page.click("#more")
    page.locator(".sheet.show").wait_for(state="visible")
    page.wait_for_timeout(600)
    found = page.evaluate(
        """() => { const s = document.querySelector('.sheet'), c = s.querySelector('.opt.ghost');
          const sr = s.getBoundingClientRect(), cr = c.getBoundingClientRect();
          return { scrolls: s.scrollHeight > s.clientHeight, cancelBottom: cr.bottom, sheetBottom: sr.bottom,
                   pad: getComputedStyle(s).scrollPaddingBlockEnd }; }"""
    )
    if width < 400:
        assert found["scrolls"], f"the menu fits, so the check proves nothing: {found}"
    assert found["cancelBottom"] <= found["sheetBottom"] + 1, (
        f"Cancel is below the fold: {found}"
    )
    assert found["pad"] != "auto", f"a focused row can hide under Cancel: {found}"
    below = page.evaluate(
        """() => { const s = document.querySelector('.sheet'), r = s.getBoundingClientRect();
          const c = s.querySelector('.opt.ghost').getBoundingClientRect();
          const hits = [];
          for (let y = c.bottom + 2; y < r.bottom - 1; y += 4) {
            const el = document.elementFromPoint(r.left + r.width / 2, y);
            if (el && el.closest('.opt') && !el.closest('.opt.ghost')) hits.push(Math.round(y));
          }
          return hits; }"""
    )
    assert not below, f"rows show below the pinned Cancel at y={below}"


def test_sheet_descriptions_avoid_a_lone_last_word(app: AppHarness) -> None:
    page = app.page
    page.click("#more")
    page.locator(".sheet.show").wait_for(state="visible")
    style = page.evaluate(
        "() => getComputedStyle(document.querySelector('.sheet .opt .od')).textWrapStyle"
    )
    assert style == "pretty", style


def test_a_paused_voice_message_can_still_be_scrubbed(app: AppHarness) -> None:
    import wave
    from io import BytesIO

    page = app.page
    clip: dict[str, object] = {
        "id": 17,
        "role": "user",
        "language": "en",
        "text": "First clip",
        "session_id": "a",
        "modality": "voice",
        "has_audio": True,
        "audio_duration_ms": 5000,
    }
    app.api["/api/sessions/a"] = {"session": {"id": "a", "title": "A"}, "turns": [clip]}
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\x02" * 80000)
    body = buffer.getvalue()

    def ranged(route: Route) -> None:
        # Seekable only when served by range, as the app's server serves it.
        asked = route.request.headers.get("range", "bytes=0-")
        first, _, last = asked.removeprefix("bytes=").partition("-")
        start, end = int(first), int(last) if last else len(body) - 1
        route.fulfill(
            status=206,
            content_type="audio/wav",
            headers={
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start}-{end}/{len(body)}",
            },
            body=body[start : end + 1],
        )

    page.route("**/turns/17/audio", ranged)
    page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:session-open",
          {detail: {sessionId: 'a'}}))"""
    )
    button = page.locator(".msg.user .play-button")
    expect(button).to_have_count(1)
    button.click()
    page.wait_for_function(
        """() => { const a = document.querySelector("audio[hidden][src$='/turns/17/audio']");
          return a && a.currentTime > 0.15; }"""
    )
    button.click()
    player = page.locator("audio[hidden][src$='/turns/17/audio']")
    page.wait_for_function(
        "() => document.querySelector(\"audio[hidden][src$='/turns/17/audio']\").paused"
    )
    bars = page.locator(".msg.user .wave-bars")
    box = bars.bounding_box()
    assert box is not None
    page.mouse.click(box["x"] + box["width"] * 0.8, box["y"] + box["height"] / 2)
    page.wait_for_timeout(200)
    at = player.evaluate("(a) => a.currentTime / a.duration")
    assert 0.7 <= at <= 0.9, f"a tap at 80% of a paused message moved it to {at:.0%}"
    bars.focus()
    page.keyboard.press("Home")
    page.wait_for_timeout(100)
    assert player.evaluate("(a) => a.currentTime") == 0, (
        "Home did not return to the start"
    )


def test_f2_renames_a_focused_conversation(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-1", "Row one", ended=True, pinned=False)]
    }
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.wait_for_selector(".session-card")
    page.focus(".session-card")
    page.keyboard.press("F2")
    expect(page.locator(".session-rename-input")).to_be_focused()


@pytest.mark.parametrize(
    "selector", ["#text-toggle", ".persona-chip", ".sessions-new", ".session-card"]
)
def test_a_desktop_control_answers_the_pointer(app: AppHarness, selector: str) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-1", "Row one", ended=True, pinned=False)]
    }
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    target = page.locator(selector).first
    target.wait_for(state="visible")
    page.mouse.move(640, 400)
    page.wait_for_timeout(600)
    paint = "(el) => [getComputedStyle(el).backgroundColor, getComputedStyle(el).boxShadow, getComputedStyle(el).color]"
    rest = target.evaluate(paint)
    target.hover()
    page.wait_for_timeout(600)
    assert target.evaluate(paint) != rest, f"{selector} does not answer the pointer"


def test_a_sheets_cancel_answers_the_pointer(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.click("#more")
    cancel = page.locator(".sheet.show .opt.ghost")
    cancel.wait_for(state="visible")
    page.mouse.move(5, 5)
    page.wait_for_timeout(600)
    paint = "(el) => [getComputedStyle(el).backgroundColor, getComputedStyle(el).color]"
    rest = cancel.evaluate(paint)
    cancel.hover()
    page.wait_for_timeout(600)
    assert cancel.evaluate(paint) != rest


def test_a_failure_notice_reads_as_a_warning(app: AppHarness) -> None:
    page = app.page
    page.evaluate("() => Toast.reportFailure(new Error('probe'))")
    toast = page.locator(".toast.show")
    toast.wait_for(state="visible")
    bar = toast.evaluate(
        """(el) => { const b = getComputedStyle(el, '::before');
          return [b.backgroundColor, b.width, getComputedStyle(el).boxShadow]; }"""
    )
    assert bar[0] == "rgb(217, 164, 65)", (
        f"a failure looks like any other notice: {bar}"
    )
    assert bar[1] == "4px", f"the warn edge is not a straight bar: {bar}"
    assert "217, 164, 65" not in bar[2], (
        f"the warn edge still bends with the corner: {bar}"
    )


def test_a_memory_cards_overflow_glyph_sits_in_its_button(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    found = page.evaluate(
        """() => { const b = document.querySelector('.claim-more'), i = b.querySelector('.icon, svg');
          const br = b.getBoundingClientRect(), ir = i.getBoundingClientRect();
          return [(br.left + br.right) / 2 - (ir.left + ir.right) / 2, (br.top + br.bottom) / 2 - (ir.top + ir.bottom) / 2]; }"""
    )
    assert abs(found[0]) <= 1, f"the glyph sits {found} off its button's centre"
    assert abs(found[1]) <= 1, f"the glyph sits {found} off its button's centre"


def test_hovering_the_live_card_keeps_its_words_readable(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-live", "Live one", ended=False, pinned=False)]
    }
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    card = page.locator(".session-card").first
    card.wait_for(state="visible")
    card.hover()
    page.wait_for_timeout(600)
    ratios = page.evaluate(
        _CONTRAST.replace("el.closest('.msg')", "el.closest('.session-card')"),
        ".session-card .session-preview, .session-card .session-meta, .session-card .session-active",
    )
    assert ratios
    assert min(ratios) >= 4.5, f"a hovered live card reads at {min(ratios):.2f}:1"


@pytest.mark.parametrize("width", [320, 360, 390, 414])
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_a_memory_rule_shows_its_whole_name(
    app: AppHarness, width: int, locale: str
) -> None:
    page = _open_memory(app, width)
    page.evaluate(f"window.I18n.setLocale('{locale}')")
    page.evaluate("() => window.MemorySurface.select('data')")
    page.wait_for_timeout(300)
    cut = page.evaluate(
        """() => { const s = document.getElementById('boundary-kind'), cs = getComputedStyle(s);
          const c = document.createElement('canvas').getContext('2d');
          c.font = cs.fontSize + ' ' + cs.fontFamily;
          const room = s.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
          return [...s.options].filter((o) => c.measureText(o.text).width > room)
            .map((o) => [o.text, Math.round(c.measureText(o.text).width), Math.round(room)]); }"""
    )
    assert not cut, f"rules cut short: {cut}"


@pytest.mark.parametrize("height", [800, 740])
def test_a_row_under_cancel_shows_its_name_or_hides(
    app: AppHarness, height: int
) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": height})
    page.click("#more")
    page.locator(".sheet.show").wait_for(state="visible")
    page.wait_for_timeout(600)
    stubs = page.evaluate(
        """() => { const c = document.querySelector('.sheet .opt.ghost').getBoundingClientRect();
          const fade = c.top - 20;
          return [...document.querySelectorAll('.sheet .opt:not(.ghost)')].filter((o) => {
            const r = o.getBoundingClientRect(), t = o.querySelector('.ot').getBoundingClientRect();
            return r.top < fade && r.bottom > c.top && t.bottom > fade;
          }).map((o) => o.dataset.id); }"""
    )
    assert not stubs, f"rows show only a nameless edge above Cancel: {stubs}"


def test_the_rails_new_conversation_is_not_a_second_field(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.locator(".sessions-new").wait_for(state="visible")
    _edges_hold(page.evaluate(_EDGE, ".sessions-new"))
    shapes = page.evaluate(
        """() => ['.sessions-search', '.sessions-new'].map((s) =>
          getComputedStyle(document.querySelector(s)).borderTopLeftRadius)"""
    )
    assert shapes[0] != shapes[1], (
        f"New conversation takes the search field's shape: {shapes}"
    )


@pytest.mark.parametrize("live", [False, True])
def test_header_controls_stand_at_one_height(app: AppHarness, live: bool) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    if live:
        page.evaluate(
            "() => document.documentElement.classList.add('conversation-active')"
        )
    page.wait_for_timeout(300)
    heights = page.evaluate(
        """() => ['.persona-chip', '#more', '#history'].map((s) =>
          Math.round(document.querySelector(s).getBoundingClientRect().height))"""
    )
    assert max(heights) - min(heights) <= 1, f"header controls stand at {heights}px"


def test_the_conversations_drawer_finishes_sliding_out(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.locator("#sessions-panel").wait_for(state="visible")
    page.wait_for_timeout(600)
    page.click("#sessions-close")
    page.wait_for_timeout(300)
    mid = page.evaluate(
        """() => { const p = document.getElementById('sessions-panel');
          return [p.hidden, new DOMMatrix(getComputedStyle(p).transform).m41]; }"""
    )
    assert mid[0] is False, f"the drawer vanished mid-slide: {mid}"
    page.wait_for_timeout(500)
    assert page.evaluate("() => document.getElementById('sessions-panel').hidden")


@pytest.mark.parametrize("width", [320, 360])
def test_a_channels_topic_spans_its_form_on_a_phone(app: AppHarness, width: int) -> None:
    from tests.suites.dom.test_check_ins import (
        _channel,  # pyright: ignore[reportPrivateUsage]
        open_check_ins,
        stub_check_ins,
    )

    app.page.set_viewport_size({"width": width, "height": 900})
    stub_check_ins(app, channels=[_channel(channel="check_in", enabled=True)])
    open_check_ins(app)
    found = app.page.eval_on_selector(
        "[data-memory-panel='outreach'] .channel-settings",
        """(form) => { const b = form.querySelector(':scope > label:last-of-type');
          const cs = getComputedStyle(form);
          return [b.getBoundingClientRect().width,
                  form.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)]; }""",
    )
    assert abs(found[0] - found[1]) <= 1, (
        f"the topic fills {found[0]}px of a {found[1]}px form"
    )


@pytest.mark.fake_clock
def test_undo_waits_while_someone_is_on_it(app: AppHarness) -> None:
    page = app.page
    page.evaluate(
        """() => { window.__expired = 0;
          Toast.show({ message: 'Conversation deleted', undoLabel: 'Undo', duration: 5000,
                       onUndo: () => {}, onExpire: () => { window.__expired += 1; } }); }"""
    )
    page.locator(".toast.show .undo").focus()
    app.fast_forward(10)
    assert page.evaluate("() => window.__expired") == 0, (
        "Undo ran out under the focus on it"
    )
    page.evaluate("() => document.activeElement.blur()")
    app.fast_forward(5.5)
    assert page.evaluate("() => window.__expired") == 1, "the window never resumed"


@pytest.mark.fake_clock
def test_a_conversation_failure_stays_as_long_as_any_other(app: AppHarness) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-1", "Row one", ended=True, pinned=False)]
    }
    page = app.page
    page.route(
        "**/api/sessions/s-1/pin",
        lambda route: route.fulfill(
            status=500, content_type="application/json", body="{}"
        ),
    )
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-row .pin", state="attached")
    page.evaluate("() => document.querySelector('.session-row .pin').click()")
    toast = page.locator(".toast.show .msg")
    expect(toast).to_have_text("That action did not finish. Try again.")
    app.fast_forward(4.5)
    expect(page.locator(".toast.show")).to_have_count(1)


def test_memory_titles_sit_under_their_heading(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    sizes = page.evaluate(
        """() => [document.querySelector('#model-list h3'), document.querySelector('.model-item strong')]
          .map((el) => parseFloat(getComputedStyle(el).fontSize))"""
    )
    assert sizes[1] < sizes[0], (
        f"a memory's title ({sizes[1]}px) outranks its heading ({sizes[0]}px)"
    )


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_the_graph_hint_names_neither_a_device_nor_a_star(
    app: AppHarness, locale: str
) -> None:
    page = _open_memory(app, 360)
    page.evaluate(f"window.I18n.setLocale('{locale}')")
    hint = page.locator("#graph-hint").inner_text().lower()
    for word in ("tap", "toca", "toque", "star", "estrella", "estrela"):
        assert word not in hint, hint


def test_a_memory_title_avoids_a_lone_last_word(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    style = page.evaluate(
        "() => getComputedStyle(document.querySelector('.model-item strong')).textWrapStyle"
    )
    assert style == "pretty", style


def test_a_collapsed_portrait_takes_no_focus(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.evaluate("() => document.documentElement.classList.add('conversation-active')")
    page.wait_for_timeout(700)
    page.focus("#more")
    page.keyboard.press("Tab")
    landed = page.evaluate("() => document.activeElement.id")
    assert landed != "avatar-frame", (
        "Tab lands on the portrait that has collapsed out of sight"
    )


def test_a_final_delete_draws_its_edge(app: AppHarness) -> None:
    page = _open_memory(app, 360)
    page.locator(".claim-more").first.click()
    page.locator('.sheet.show .opt[data-id="delete"]').click()
    page.locator('.sheet.show .opt[data-id="confirm"]').wait_for(state="visible")
    page.wait_for_timeout(500)
    _edges_hold(page.evaluate(_EDGE, '.sheet.show .opt[data-id="confirm"]'))


def test_desktop_memory_cards_take_the_column(app: AppHarness) -> None:
    page = _open_memory(app, 1280)
    found = page.evaluate(
        """() => ['#model-list', '#model-nodes'].map((s) =>
          Math.round(document.querySelector(s).getBoundingClientRect().width))"""
    )
    assert found[1] >= found[0] - 1, (
        f"memory cards get {found[1]}px of a {found[0]}px column"
    )


def test_the_phone_drawers_new_conversation_is_a_pill(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.locator(".sessions-new").wait_for(state="visible")
    radius = page.evaluate(
        "() => parseFloat(getComputedStyle(document.querySelector('.sessions-new')).borderTopLeftRadius)"
    )
    assert radius >= 22, (
        f"the drawer's primary action has {radius}px corners, not a pill"
    )


def test_the_crisis_title_centres_on_its_close_button(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 360, "height": 800})
    page.evaluate("() => openCrisisResources()")
    page.locator("#crisis-resources h2").wait_for(state="visible")
    centres = page.evaluate(
        """() => ['#crisis-resources h2', '#crisis-resources .dialog-close'].map((s) => {
          const r = document.querySelector(s).getBoundingClientRect(); return r.top + r.height / 2; })"""
    )
    assert abs(centres[0] - centres[1]) <= 2, f"title and close sit at {centres}"


def test_a_pin_in_flight_is_not_sent_twice(static_page: Page) -> None:
    held: list[Route] = []
    seen: list[str] = []

    def auth(route: Route) -> None:
        path = route.request.url.split("localhost", 1)[1]
        if path.startswith("/api/auth/unlock/pin"):
            seen.append(path)
            held.append(route)
            return
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({**_LOCKED, "passkeys": 0}),
        )

    static_page.route("**/api/auth/**", auth)
    static_page.route(
        ORIGIN,
        lambda route: route.fulfill(status=200, content_type="text/html", body=_SHELL),
    )
    static_page.goto(ORIGIN)
    static_page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    field = static_page.locator("#therapy-lock-pin input")
    field.wait_for(state="visible")
    field.fill("1234")
    field.press("Enter")
    static_page.wait_for_timeout(200)
    expect(
        static_page.locator('#therapy-lock-pin button[type="submit"]')
    ).to_be_disabled()
    static_page.evaluate(
        "() => document.getElementById('therapy-lock-pin').requestSubmit()"
    )
    static_page.wait_for_timeout(300)
    assert len(seen) == 1, f"one PIN was sent {len(seen)} times"
    for route in held:
        route.fulfill(status=403, content_type="application/json", body="{}")
    expect(
        static_page.locator('#therapy-lock-pin button[type="submit"]')
    ).to_be_enabled()


def test_a_new_pin_in_flight_is_not_sent_twice(static_page: Page) -> None:
    held: list[Route] = []
    _gate(static_page, _OFFER, 360)
    static_page.route("**/api/auth/pin", lambda route: held.append(route))
    form = static_page.locator("#therapy-lock-offer-pin")
    form.locator('input[name="pin"]').fill("2468")
    form.locator('input[name="again"]').fill("2468")
    form.locator('button[type="submit"]').click()
    static_page.wait_for_timeout(200)
    expect(form.locator('button[type="submit"]')).to_be_disabled()
    static_page.evaluate(
        "() => document.getElementById('therapy-lock-offer-pin').requestSubmit()"
    )
    static_page.wait_for_timeout(300)
    assert len(held) == 1, f"one new PIN was sent {len(held)} times"
    for route in held:
        route.fulfill(status=422, content_type="application/json", body="{}")
    expect(form.locator('button[type="submit"]')).to_be_enabled()


def test_the_lock_screen_speaks_the_chosen_app_language(static_page: Page) -> None:
    static_page.add_init_script("localStorage.setItem('uiLanguage', 'pt');")
    _gate_with_pin(static_page, [], locale="en-US")
    expect(static_page.locator("#therapy-lock-title")).to_have_text(
        "O TheraPy está bloqueado"
    )


def test_sign_in_speaks_the_chosen_app_language(static_page: Page) -> None:
    static_page.add_init_script(
        "localStorage.setItem('uiLanguage', 'es');"
        "Object.defineProperty(navigator, 'language', { get: () => 'en-US' });"
    )
    static_page.set_viewport_size({"width": 360, "height": 800})
    static_page.goto(f"{ORIGIN}signin.html")
    static_page.locator("#submit").wait_for(state="visible")
    assert static_page.evaluate("() => document.documentElement.lang") == "es"


def test_nicos_listening_ring_glows_in_nicos_colour(app: AppHarness) -> None:
    page = app.page
    glow = page.evaluate(
        """() => { document.documentElement.dataset.persona = 'nico';
          const f = document.getElementById('avatar-frame'); f.dataset.presence = 'listening';
          return getComputedStyle(f.querySelector('.breath-ring')).boxShadow; }"""
    )
    assert "127, 184, 174" not in glow, f"Nico listens in Luna's teal: {glow}"


@pytest.mark.fake_clock
def test_a_delete_that_fails_says_the_conversation_is_still_there(
    app: AppHarness,
) -> None:
    app.api["/api/sessions"] = {
        "sessions": [_session("s-1", "Row one", ended=True, pinned=False)]
    }
    page = app.page
    page.route(
        "**/api/sessions/s-1**",
        lambda route: (
            route.fulfill(status=500, content_type="application/json", body="{}")
            if route.request.method == "DELETE"
            else route.fallback()
        ),
    )
    page.set_viewport_size({"width": 360, "height": 800})
    page.click("#history")
    page.wait_for_selector(".session-row .delete", state="attached")
    page.evaluate("() => document.querySelector('.session-row .delete').click()")
    page.locator('.sheet.show .opt[data-id="keep_knowledge"]').click()
    expect(page.locator(".toast.show .undo")).to_be_visible()
    app.fast_forward(6)
    expect(page.locator(".toast.show .msg")).to_have_text(
        "That conversation was not deleted. It is back in your list; try again."
    )
    assert page.evaluate(
        "() => document.querySelector('.toast').dataset.notice"
    ).startswith("request-failed")


def test_an_invite_lets_both_passwords_be_seen(static_page: Page) -> None:
    static_page.route(
        "**/api/auth/invitations/inspect",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body='{"state": "pending"}'
        ),
    )
    static_page.set_viewport_size({"width": 360, "height": 800})
    static_page.goto(f"{ORIGIN}signin.html#invite=tok-1")
    static_page.locator('#credentials[data-mode="register"]').wait_for(state="visible")
    reveal = static_page.get_by_role("button", name="Show passwords")
    reveal.click()
    types = static_page.evaluate(
        "() => ['password', 'confirm'].map((id) => document.getElementById(id).type)"
    )
    assert types == ["text", "text"], types
    expect(reveal).to_have_attribute("aria-pressed", "true")
    box = reveal.bounding_box()
    assert box is not None
    assert box["height"] >= 44, box
    reveal.click()
    assert (
        static_page.evaluate("() => document.getElementById('password').type")
        == "password"
    )


@pytest.mark.fake_clock
def test_a_memory_that_fails_to_be_forgotten_says_it_is_still_kept(
    app: AppHarness,
) -> None:
    page = _open_memory(app, 360)
    page.route(
        "**/api/graph/**",
        lambda route: (
            route.fulfill(status=500, content_type="application/json", body="{}")
            if route.request.method == "DELETE"
            else route.fallback()
        ),
    )
    page.locator(".claim-more").first.click()
    page.locator('.sheet.show .opt[data-id="delete"]').click()
    page.locator('.sheet.show .opt[data-id="confirm"]').click()
    expect(page.locator(".toast.show .msg")).to_have_text("Memory forgotten")
    app.fast_forward(6)
    expect(page.locator(".toast.show .msg")).to_have_text(
        "That memory was not forgotten. It is still in your list; try again."
    )


def test_show_passwords_reads_as_a_control_beside_its_fields(static_page: Page) -> None:
    static_page.route(
        "**/api/auth/invitations/inspect",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body='{"state": "pending"}'
        ),
    )
    static_page.set_viewport_size({"width": 360, "height": 800})
    static_page.goto(f"{ORIGIN}signin.html#invite=tok-1")
    static_page.locator('#credentials[data-mode="register"]').wait_for(state="visible")
    found = static_page.evaluate(
        """() => { const b = getComputedStyle(document.getElementById('reveal'), '::before');
          return { box: b.content !== 'none' && parseFloat(b.width) > 0,
                   errorFollowsConfirm: document.getElementById('confirm-field').nextElementSibling.id }; }"""
    )
    assert found["box"], f"Show passwords has no box to show its state: {found}"
    assert found["errorFollowsConfirm"] == "form-error", (
        f"the mismatch error sits away from its field: {found}"
    )
    static_page.focus("#confirm")
    static_page.keyboard.press("Tab")
    ring = static_page.evaluate(
        "() => [document.activeElement.id, getComputedStyle(document.activeElement).outlineColor]"
    )
    assert ring[0] == "reveal", ring
    assert ring[1] == "rgb(182, 224, 216)", (
        f"Show passwords takes the browser's ring, not the app's: {ring}"
    )


@pytest.mark.parametrize("width", [320, 360, 390, 414, 1280])
def test_more_sheet_chevrons_are_vertically_centered_on_every_row(
    app: AppHarness, width: int,
) -> None:
    """Field 2026-12-24: rows in the More sheet whose title wraps to 2 lines (e.g.
    `Comemoracao de aniversario`) or that carry a description (`Convites e contas`,
    `Recursos de crise`) pinned the `>` chevron near the top (`top: .875rem`) instead
    of vertically centering it in the row.
    """
    page = app.page
    page.evaluate("() => { I18n.setLocale('pt'); }")
    page.set_viewport_size({"width": width, "height": 844})
    page.click("#more")
    page.locator(".sheet.show .opt-group .opt").first.wait_for(state="visible")
    off_center = page.evaluate(
        """() => {
          const issues = [];
          for (const row of document.querySelectorAll('.sheet.show .opt-group .opt')) {
            const after = getComputedStyle(row, '::after');
            if (after.display === 'none' || after.content === 'none') continue;
            const rect = row.getBoundingClientRect();
            const top = parseFloat(after.top);
            const height = parseFloat(after.height);
            let translateY = 0;
            if (after.transform && after.transform !== 'none') {
              const m = new DOMMatrixReadOnly(after.transform);
              translateY = m.m42;
            }
            const center = top + translateY + height / 2;
            const expected = rect.height / 2;
            if (Math.abs(center - expected) > 1.5) {
              issues.push({
                id: row.dataset.id,
                rowHeight: Math.round(rect.height * 10) / 10,
                center: Math.round(center * 10) / 10,
                expected: Math.round(expected * 10) / 10,
              });
            }
          }
          return issues;
        }"""
    )
    assert off_center == [], f"at {width}px, off-center More chevrons: {off_center}"
