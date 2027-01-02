"""Reading a memory in another language never changes the saved claim."""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Request, expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser

pytestmark = pytest.mark.dom
_TRANSLATE = "/api/graph/translations"
_ORIGINAL = "I restore clocks."
_PORTUGUESE = "Eu restauro relógios."
_BUTTON = "#memory-translate"


def _claim(number: int, **fields: object) -> dict[str, object]:
    return {"id": number, "statement_language": "en", "status": "proposed", "source": "conversation", "type": "goal",
            "last_seen": "2026-12-15T10:00", **fields}


def _stub(
    app: AppHarness, *, nodes: list[dict[str, object]], edges: list[dict[str, object]] | None = None,
) -> None:
    app.api["/api/graph"] = {
        "nodes": nodes, "edges": edges or [], "boundaries": [], "pending_insights": [],
    }
    app.api["/api/research"] = {"documents": []}
    app.api["/api/proactivity"] = {"channels": []}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    app.api["/api/sessions"] = {"sessions": []}


def _show(app: AppHarness, locale: str = "pt", width: int = 360) -> str:
    app.page.set_viewport_size({"width": width, "height": 820})
    app.page.evaluate("lang => I18n.setLocale(lang)", locale)
    original, language = (_PORTUGUESE, "pt") if locale == "en" else (_ORIGINAL, "en")
    _stub(app, nodes=[_claim(7, status="observation", statement=original, statement_language=language)])
    app.page.evaluate("() => setWorkspaceVisible(true)")
    expect(app.page.locator("#model-nodes .claim-statement")).to_have_text(original)
    return original


def _request(app: AppHarness) -> None:
    expect(app.page.locator("#model-nodes")).not_to_have_attribute("aria-busy", "true", timeout=1800)
    app.page.locator(_BUTTON).click(timeout=1800)
    app.page.locator('.sheet.show .opt[data-id="translate"]').click()


def _result(text: str) -> dict[str, object]:
    return {"revision": "opaque-v1", "translations": [{"kind": "node", "id": 7, "statement": text}]}


def test_matching_and_unknown_memories_never_offer_or_auto_translate(app: AppHarness) -> None:
    page = app.page
    page.evaluate("""() => {
      window.TherapyAccountGate = {settled:true,accountId:'owner-7'};
      localStorage.setItem("memory.translateVisits:owner-7:en", "1");
    }""")
    _stub(app, nodes=[
        _claim(7, statement=_ORIGINAL, statement_language="en", quotes=[{"text": "Relojes", "language": "es"}]),
        _claim(8, statement="Ana", statement_language="und"),
    ])
    sent: list[Request] = []
    page.on("request", lambda req: sent.append(req) if req.url.endswith(_TRANSLATE) else None)
    page.evaluate("() => setWorkspaceVisible(true)")
    expect(page.locator("#model-nodes .claim-statement")).to_have_text([_ORIGINAL, "Ana"])
    expect(page.locator(_BUTTON)).to_be_hidden(timeout=1000)
    page.locator("#memory-stop-translation").click()
    expect(page.locator(".memory-translation")).to_be_hidden()
    page.evaluate("() => I18n.setLocale('pt')")
    expect(page.locator(_BUTTON)).to_be_visible()
    page.evaluate("() => I18n.setLocale('en')")
    expect(page.locator(_BUTTON)).to_be_hidden()
    assert not sent


def test_mixed_memories_count_and_send_only_foreign_statements(app: AppHarness) -> None:
    page = app.page
    edge = {"kind": "edge", "id": 7, "statement": "Pintar me ajuda a descansar."}
    _stub(app, nodes=[_claim(7, statement=_ORIGINAL, statement_language="en"),
                      _claim(8, statement="Rest", statement_language="en")],
          edges=[_claim(7, type="supports", src=7, dst=8, statement=edge["statement"], statement_language="pt")])
    app.api[_TRANSLATE] = {"revision": "opaque-v1", "translations": [
        {**edge, "statement": "Painting helps me rest."},
    ]}
    page.evaluate("() => setWorkspaceVisible(true)")
    page.locator(_BUTTON).click()
    expect(page.locator(".sheet.show")).to_contain_text("Translate 1 item", timeout=1000)
    with page.expect_request("**" + _TRANSLATE) as sent:
        page.locator('.sheet.show .opt[data-id="translate"]').click()
    assert sent.value.post_data_json == {"language": "en", "items": [edge]}
    expect(page.locator("#model-edges .claim-statement")).to_have_text("Painting helps me rest.")
    expect(page.locator("#model-nodes .claim-translation")).to_have_count(0)
    expect(page.locator("#memory-translation-status")).not_to_contain_text("Protected")
    page.locator(_BUTTON).click()
    expect(page.locator("#model-edges .claim-statement")).to_have_text(str(edge["statement"]))


@pytest.mark.parametrize(("locale", "width", "action", "originals", "cache", "warning", "translated"), [
    ("pt", 320, "Traduzir memórias", "Ver originais", "salvas na sua conta", "créditos", "Eu restauro relógios."),
    ("es", 414, "Traducir recuerdos", "Ver originales", "guardan en tu cuenta", "créditos", "Restauro relojes."),
    ("en", 1280, "Translate memories", "Show originals", "saved to your account", "credits", _ORIGINAL),
])
def test_translation_is_explicit_and_reversible(
    app: AppHarness, locale: str, width: int, action: str, originals: str, cache: str, warning: str, translated: str,
) -> None:
    page = app.page
    page.evaluate("() => {window.TherapyAccountGate = {settled:true,accountId:'owner-7'};}")
    sent: list[Request] = []
    page.on("request", lambda req: sent.append(req) if req.url.endswith(_TRANSLATE) else None)
    original = _show(app, locale, width)
    app.api[_TRANSLATE] = _result(translated)
    button = page.locator(_BUTTON)
    expect(button).to_have_text(action, timeout=1800)
    fits = """async b => {
      await Promise.allSettled(b.getAnimations().map(a => a.finished));
      const r = b.getBoundingClientRect(), p = b.parentElement.getBoundingClientRect();
      return r.width && r.left >= 0 && r.left >= p.left && r.right <= p.right && r.right <= innerWidth
        && r.top >= p.top && r.bottom <= p.bottom
        && b.scrollWidth <= b.clientWidth;
    }"""
    assert button.evaluate(fits)
    button.click()
    notice = page.locator(".sheet.show .sub")
    expect(notice).to_contain_text(warning)
    expect(notice).to_contain_text(cache, timeout=1500)
    assert notice.evaluate(fits)
    expect(page.locator(".sheet.show")).to_contain_text("1")
    assert not sent
    page.locator('.sheet.show .opt[data-id="translate"]').click()
    statement = page.locator("#model-nodes .claim-statement")
    expect(statement).to_have_text(translated)
    expect(button).to_have_text(originals)
    expect(page.locator("#memory-stop-translation")).to_be_hidden()
    assert button.evaluate(fits)
    assert sent[0].method == "POST"
    assert sent[0].post_data_json == {
        "language": locale, "items": [{"kind": "node", "id": 7, "statement": original}],
    }
    expect(page.locator("#memory-translation-status")).not_to_be_empty()
    button.click()
    expect(statement).to_have_text(original)
    expect(button).to_have_text(action)
    button.click()
    expect(statement).to_have_text(translated)
    expect(button).to_have_text(originals)
    page.evaluate("() => {setWorkspaceVisible(false); setWorkspaceVisible(true);}")
    expect(button).to_be_visible()
    expect(page.locator("#memory-stop-translation")).to_be_hidden()
    expect(statement).to_have_text(original)
    expect(button).to_have_text(action)
    assert len(sent) == 1


def test_translation_does_not_overwrite_a_claim_or_its_evidence(app: AppHarness) -> None:
    _show(app)
    page = app.page
    text = "Eu restauro relógios."
    path = "/api/graph/nodes/7"
    app.api[_TRANSLATE] = _result(text)
    app.api[path] = {
        "node": _claim(7, status="observation", statement=_ORIGINAL),
        "evidence": [{"source_type": "conversation", "quote_text": "Restauro relojes antiguos."}],
        "lifecycle": [],
    }
    app.api[path + "/review"] = {"ok": True}
    _request(app)
    item = page.locator("#model-nodes .model-item")
    expect(item.locator(".claim-statement")).to_have_text(text)
    item.locator(".claim-statement").click()
    expect(item.locator(".claim-detail")).to_contain_text("Restauro relojes antiguos.")
    item.locator(".claim-more").click()
    expect(page.locator(".sheet.show")).to_contain_text(text)
    page.locator('.sheet.show .opt[data-id="edit"]').click()
    expect(item.locator("textarea")).to_have_value(text)
    item.locator(".claim-inline-editor").get_by_role("button", name="Salvar", exact=True).click()
    expect(item.locator("textarea")).to_have_count(0)
    expect(page.locator(".toast .undo")).not_to_be_visible()
    item.locator(".claim-decide button").first.click()
    expect(page.locator(".sheet.show")).to_contain_text(_ORIGINAL, timeout=1700)
    expect(page.locator(".sheet.show .sub")).to_have_text(f"{_ORIGINAL}\n\nTradução por IA\n{text}")
    app.screenshot("memory-bilingual-save", ".sheet.show")
    with page.expect_request("**" + path + "/review") as sent:
        page.locator('.sheet.show .opt[data-id="confirm"]').click()
    assert sent.value.post_data_json == {
        "decision": "save", "statement": _ORIGINAL, "expected_last_seen": _claim(7)["last_seen"],
    }


@pytest.mark.parametrize("change", ["account", "language", "refresh", "pagehide"])
def test_late_translation_cannot_change_a_different_view(app: AppHarness, change: str) -> None:
    _show(app)
    page = app.page
    app.hang(_TRANSLATE)
    with page.expect_request("**" + _TRANSLATE):
        _request(app)
    if change == "refresh":
        _stub(app, nodes=[_claim(7, statement="Changed claim.")])
        page.evaluate("() => loadWorkspace()")
    elif change == "pagehide":
        page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")
        expect(page.locator(_BUTTON)).to_be_visible(timeout=1200)
        expect(page.locator(_BUTTON)).to_be_enabled()
    elif change == "account":
        page.evaluate("() => document.dispatchEvent(new Event('therapy:account-changed'))")
    else:
        page.evaluate("() => I18n.setLocale('es')")
    with page.expect_response("**" + _TRANSLATE):
        app.answer_held(_TRANSLATE, _result("Stale translation"))
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    expect(page.locator("#memory-panel-memories")).not_to_contain_text("Stale translation")
    if change == "refresh":
        expect(page.locator("#model-nodes")).to_contain_text("Changed claim.")


def test_translation_failure_preserves_the_original_and_offers_retry(app: AppHarness) -> None:
    _show(app, "es")
    app.break_endpoint(_TRANSLATE, status=503)
    _request(app)
    expect(app.page.locator("#memory-translation-status")).to_contain_text("No se pudo")
    expect(app.page.locator("#model-nodes .claim-statement")).to_have_text(_ORIGINAL)
    expect(app.page.locator(_BUTTON)).to_be_enabled()


@pytest.mark.parametrize(("locale", "notice", "originals", "translated"), [
    ("pt", "Os itens protegidos ficam no idioma original.", "Ver originais", "Descanso"),
    ("es", "Los elementos protegidos se muestran en el idioma original.", "Ver originales", "Descanso"),
    ("en", "Protected items stay in their original language.", "Show originals", None),
])
def test_protected_originals_have_no_translation_label(
    app: AppHarness, locale: str, notice: str, originals: str, translated: str | None,
) -> None:
    page = app.page
    page.evaluate("lang => I18n.setLocale(lang)", locale)
    original, rest, language = (_PORTUGUESE, "Eu descanso.", "pt") if locale == "en" else (_ORIGINAL, "Rest", "en")
    _stub(app, nodes=[_claim(7, statement=original, statement_language=language),
                      _claim(8, statement=rest, statement_language=language)])
    app.api["/api/graph"]["pending_insights"] = [
        {"id": "i1", "state": "queued", "claim_kind": "node", "claim_id": 7, "statement_snapshot": original},
    ]
    app.api[_TRANSLATE] = {"revision": "opaque-v1", "translations": [
        {"kind": "node", "id": 7, "statement": original, "original": True},
        {"kind": "node", "id": 8, "statement": translated} if translated else
        {"kind": "node", "id": 8, "statement": rest, "original": True},
    ]}
    sent: list[Request] = []
    page.on("request", lambda req: sent.append(req) if req.url.endswith(_TRANSLATE) else None)
    page.evaluate("() => setWorkspaceVisible(true)")
    button = page.locator(_BUTTON)
    status = page.locator("#memory-translation-status")
    expect(button).not_to_be_empty()
    expect(button).to_be_visible()
    action = button.inner_text()
    _request(app)
    expect(button).to_have_text(originals)
    expect(page.locator("#model-nodes .claim-statement")).to_have_text([original, translated or rest])
    expect(page.locator("#model-nodes .claim-translation")).to_have_count(int(bool(translated)), timeout=1300)
    expect(page.locator("#pending-insights .claim-translation")).to_be_hidden()
    expect(status).to_contain_text(notice)
    if not translated:
        expect(status).to_have_text(notice)
    page.locator("#review-queue").click()
    expect(page.locator("#review-queue-list .claim-translation")).to_have_count(int(bool(translated)))
    for width in (320, 360, 390, 414, 1280):
        page.set_viewport_size({"width": width, "height": 820})
        assert status.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    button.click()
    expect(status).to_be_empty()
    expect(button).to_have_text(action)
    expect(page.locator("#model-nodes .claim-statement")).to_have_text([original, rest])
    button.click()
    expect(status).to_contain_text(notice)
    expect(button).to_have_text(originals)
    expect(page.locator("#model-nodes .claim-statement")).to_have_text([original, translated or rest])
    assert len(sent) == 1


@pytest.mark.parametrize("invalid", [
    {"original": False}, {"original": "true"}, {"statement": _ORIGINAL + " "}, {"kind": "edge"}, {"id": 8},
])
def test_invalid_protected_original_rejects_whole_batch(app: AppHarness, invalid: dict[str, object]) -> None:
    page = app.page
    app.page.evaluate("() => I18n.setLocale('pt')")
    _stub(app, nodes=[_claim(8, statement="Rest"), _claim(7, statement=_ORIGINAL)])
    app.api[_TRANSLATE] = {"revision": "opaque-v1", "translations": [
        {"kind": "node", "id": 8, "statement": "Descanso"},
        {"kind": "node", "id": 7, "statement": _ORIGINAL, "original": True, **invalid},
    ]}
    page.evaluate("() => setWorkspaceVisible(true)")
    _request(app)
    expect(page.locator("#memory-translation-status")).to_contain_text("Não foi possível traduzir", timeout=1800)
    expect(page.locator("#model-nodes .claim-statement")).to_have_text(["Rest", _ORIGINAL])
    expect(page.locator("#model-nodes .claim-translation")).to_have_count(0)


def test_queue_and_relationship_use_the_same_translations_as_the_list(app: AppHarness) -> None:
    app.page.evaluate("() => I18n.setLocale('pt')")
    _stub(app, nodes=[_claim(7, statement="Painting"), _claim(8, statement="Rest")],
          edges=[_claim(7, type="supports", src=7, dst=8, statement="Painting helps me rest")])
    app.api["/api/graph"]["pending_insights"] = [
        {"id": "i1", "state": "shown", "delivered_at": "2026-12-23T10:00:00+00:00", "claim_kind": "node", "claim_id": 7, "statement_snapshot": "Painting"},
        {"id": "i2", "state": "shown", "delivered_at": "2026-12-23T10:00:00+00:00", "claim_kind": "node", "claim_id": 8, "statement_snapshot": "Old snapshot"},
    ]
    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.api[_TRANSLATE] = {"revision": "opaque-v1", "translations": [
        {"kind": "node", "id": 7, "statement": "Pintura"},
        {"kind": "node", "id": 8, "statement": "Descanso"},
        {"kind": "edge", "id": 7, "statement": "Pintar me ajuda a descansar."},
    ]}
    _request(app)
    expect(app.page.locator("#model-edges .claim-statement")).to_have_text("Pintar me ajuda a descansar.")
    expect(app.page.locator("#model-edges .claim-relationship")).to_contain_text("Pintura → Descanso")
    expect(app.page.locator("#pending-insights .reflection-text")).to_have_text(["Pintura", "Old snapshot"])
    app.page.locator("#review-queue").click()
    expect(app.page.locator("#review-queue-list")).to_contain_text("Pintura")
    expect(app.page.locator("#review-queue-list .claim-translation")).to_have_count(3)
    app.page.locator(_BUTTON).click()
    expect(app.page.locator("#review-queue-list")).to_contain_text("Painting")


@pytest.mark.parametrize(("length", "split"), [(600, 10), (601, 9)])
def test_translate_only_current_filter_in_bounded_batches(
    app: AppHarness, length: int, split: int,
) -> None:
    _show(app, "pt", 390)
    hidden = _claim(33, status="confirmed", statement="Hidden by the filter")
    visible = [_claim(i, statement="x" * length, quotes=[{"text": "Evidence"}]) for i in range(1, 12)]
    _stub(app, nodes=[hidden, *visible])
    app.page.evaluate("() => loadWorkspace()")
    _stub(app, nodes=visible)
    app.page.locator('#graph-status-chips button').nth(2).click()
    expect(app.page.locator("#model-nodes .model-item")).to_have_count(11)
    sent: list[Request] = []
    app.page.on("request", lambda req: sent.append(req) if req.url.endswith(_TRANSLATE) else None)
    app.answer_once(_TRANSLATE, {"revision": "opaque-v1", "translations": [
        {"kind": "node", "id": i, "statement": f"Tradução {i}"} for i in range(1, split + 1)
    ]})
    app.api[_TRANSLATE] = {"revision": "opaque-v1", "translations": [
        {"kind": "node", "id": i, "statement": "z" * 200} for i in range(split + 1, 12)
    ]}
    _request(app)
    expect(app.page.locator("#model-nodes .claim-statement").last).to_have_text("z" * 200)
    bodies = [json.loads(r.post_data or "{}") for r in sent]
    assert [len(body["items"]) for body in bodies] == [split, 11 - split]
    assert "revision" not in bodies[0]
    assert bodies[1]["revision"] == "opaque-v1"
    assert all("Evidence" not in (r.post_data or "") and "Hidden" not in (r.post_data or "") for r in sent)
    assert app.page.locator("#model-nodes .claim-statement").last.evaluate("""el => {
      const r = el.getBoundingClientRect(), p = el.parentElement.getBoundingClientRect();
      return r.left >= p.left && r.right <= p.right && el.scrollWidth <= el.clientWidth;
    }""")


@pytest.mark.parametrize(("first", "second"), [
    ({}, {"revision": "opaque-v1"}),
    ({"revision": "  "}, {"revision": "  "}),
    ({"revision": 12}, {"revision": 12}),
    ({"revision": "opaque-v1"}, {}),
    ({"revision": "opaque-v1"}, {"revision": "opaque-v2"}),
    ({"revision": "opaque-v1"}, None),
])
def test_invalid_translation_revision_discards_every_batch(
    app: AppHarness, first: dict[str, object], second: dict[str, object] | None,
) -> None:
    page = app.page
    originals = [f"Original {i}" for i in range(1, 12)]
    app.page.evaluate("() => I18n.setLocale('pt')")
    _stub(app, nodes=[_claim(i, statement=text) for i, text in enumerate(originals, 1)])
    page.evaluate("() => setWorkspaceVisible(true)")
    sent: list[Request] = []
    page.on("request", lambda req: sent.append(req) if req.url.endswith(_TRANSLATE) else None)
    app.hang(_TRANSLATE)
    with page.expect_request("**" + _TRANSLATE):
        _request(app)
    if second is None:
        app.break_endpoint(_TRANSLATE, status=409)
    else:
        app.api[_TRANSLATE] = {**second, "translations": [
            {"kind": "node", "id": 11, "statement": "Translated 11"},
        ]}
    app.answer_held(_TRANSLATE, {**first, "translations": [
        {"kind": "node", "id": i, "statement": f"Translated {i}"} for i in range(1, 11)
    ]})
    expect(page.locator("#memory-translation-status")).to_contain_text("Não foi possível traduzir", timeout=1800)
    expect(page.locator("#model-nodes .claim-statement")).to_have_text(originals)
    assert len(sent) == (2 if first.get("revision") == "opaque-v1" else 1)
    page.locator(_BUTTON).click()
    expect(page.locator('.sheet.show .opt[data-id="translate"]')).to_be_visible()


@pytest.mark.parametrize(("language", "quote", "width"), [
    ("en", "I used to restore clocks.", 320),
    ("pt-BR", "Eu restaurava relógios.", 390),
    ("es", "Antes restauraba relojes.", 414),
])
def test_memory_quote_language_date_and_recovery(
    app: AppHarness, language: str, quote: str, width: int,
) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 840})
    source = {"language": language, "observed_at": "2026-01-20T12:00:00Z"}
    node = _claim(7, statement=_ORIGINAL, quotes=[{**source, "text": quote}])
    app.page.evaluate("() => I18n.setLocale('pt')")
    _stub(app, nodes=[node])
    app.api["/api/graph/nodes/7"] = {
        "node": node, "lifecycle": [],
        "evidence": [
            {**source, "source_type": "conversation", "quote_text": quote, "source_state": "active"},
            {**source, "source_type": "conversation", "quote_text": "withdrawn", "source_state": "deleted"},
        ],
    }
    app.break_endpoint(_TRANSLATE, status=503)
    page.evaluate("() => setWorkspaceVisible(true)")
    item = page.locator("#model-nodes article")
    _request(app)
    page.locator("#memory-translation-status").wait_for(state="visible")
    expect(item.locator(".claim-evidence")).to_contain_text(quote, timeout=1500)
    expect(item.locator(".claim-statement")).to_have_text(_ORIGINAL)
    app.screenshot(f"memory-original-quote-{language}", "#model-nodes article")
    item.press("Enter")
    for locale, names in [("en", ["English", "Portuguese", "Spanish"]),
                          ("pt", ["inglês", "português", "espanhol"]),
                          ("es", ["inglés", "portugués", "español"])]:
        page.evaluate("lang => I18n.setLocale(lang)", locale)
        detail = item.locator(".claim-detail ul")
        expect(detail).to_contain_text(names[["en", "pt-BR", "es"].index(language)])
        expect(detail).to_contain_text("2026")
        expect(detail).not_to_contain_text("withdrawn")
        expect(detail.locator("[lang]")).to_have_text(f"“{quote}”")
        assert detail.evaluate("el => el.scrollWidth <= el.clientWidth + 1")


def test_memory_counts_and_source_survive_filter_and_locale(app: AppHarness) -> None:
    page = app.page
    _stub(app, nodes=[_claim(7, statement="Music", status="confirmed"),
                      _claim(8, statement="Rest", status="observation")],
          edges=[_claim(9, type="supports", src=7, dst=8, statement="Music helps me rest.")])
    page.evaluate("() => setWorkspaceVisible(true)")
    summary = page.locator("#model-subtitle")
    expect(summary).to_contain_text("2 observations", timeout=1600)
    expect(summary).to_contain_text("1 connection")
    expect(summary).to_contain_text("1 confirmed")
    page.evaluate("() => I18n.setLocale('pt')")
    expect(summary).to_contain_text("2 observações")
    expect(page.locator("#stored-counts")).to_contain_text("1 conexão")
    expect(page.locator("#model-nodes .meta").first).to_contain_text("Inferido da conversa")
    _stub(app, nodes=[_claim(8, statement="Rest", status="observation")])
    page.locator('#graph-status-chips [data-value="observation"]').click()
    expect(summary).to_contain_text("Filtro")
    expect(summary).to_contain_text("1 observação")
    expect(summary).to_contain_text("0 conexões · 0 confirmações", timeout=1400)
    expect(page.locator("#stored-counts")).to_contain_text("Filtro")
    for width in (320, 360, 390, 414, 1280):
        page.set_viewport_size({"width": width, "height": 850})
        assert summary.evaluate("el => el.scrollWidth <= el.clientWidth + 1")


def test_memory_visit_translation_requires_recurring_consent(app: AppHarness) -> None:
    page = app.page
    page.evaluate("() => {window.TherapyAccountGate = {settled:true,accountId:'owner-7'};}")
    _show(app)
    sent: list[Request] = []
    page.on("request", lambda req: sent.append(req) if req.url.endswith(_TRANSLATE) else None)
    app.api[_TRANSLATE] = _result("Eu restauro relógios.")
    page.locator(_BUTTON).press("Enter")
    repeat = page.locator('.sheet.show .opt[data-id="visits"]')
    expect(repeat).to_contain_text("créditos", timeout=1700)
    expect(repeat).to_contain_text("novas traduções", timeout=1700)
    assert not sent
    expect(page.locator('.sheet.show .opt[data-id="translate"]')).to_have_text("Só desta vez", timeout=1400)
    app.screenshot("memory-visit-consent")
    repeat.press("Enter")
    statement = page.locator("#model-nodes .claim-statement")
    expect(statement).to_have_text("Eu restauro relógios.")
    assert sent[0].headers["x-therapy-account"] == "owner-7"
    expect(page.locator("#model-nodes .claim-translation")).to_contain_text("Tradução")
    expect(page.locator(".sheet")).to_be_hidden()
    app.screenshot("memory-visit-translation", "#model-nodes article")
    page.evaluate("() => loadWorkspace()")
    expect(statement).to_have_text(_ORIGINAL)
    assert len(sent) == 1
    page.evaluate("() => {setWorkspaceVisible(false); setWorkspaceVisible(true);}")
    expect(statement).to_have_text("Eu restauro relógios.")
    assert len(sent) == 2
    for owner, lang in [("owner-7", "es"), ("owner-8", "pt")]:
        page.evaluate("""([accountId, lang]) => {
          setWorkspaceVisible(false);
          window.TherapyAccountGate.accountId = accountId;
          document.dispatchEvent(new Event('therapy:account-changed'));
          I18n.setLocale(lang);
          setWorkspaceVisible(true);
        }""", [owner, lang])
        expect(statement).to_have_text(_ORIGINAL)
        expect(page.locator("#memory-stop-translation")).to_be_hidden()
        assert len(sent) == 2
    page.evaluate("""() => {
      window.TherapyAccountGate.accountId = "owner-7";
      document.dispatchEvent(new Event('therapy:account-changed'));
      return loadWorkspace();
    }""")
    page.locator("#memory-stop-translation").click()
    page.evaluate("() => {setWorkspaceVisible(false); setWorkspaceVisible(true);}")
    expect(statement).to_have_text(_ORIGINAL)
    assert len(sent) == 2


def test_child_tab_waits_for_memories_and_translates_once_per_visit(app: AppHarness) -> None:
    page = app.page
    page.evaluate("() => {window.TherapyAccountGate = {settled:true,accountId:'owner-7'};}")
    _show(app)
    app.api[_TRANSLATE] = _result("Eu restauro relógios.")
    sent: list[Request] = []
    page.on("request", lambda req: sent.append(req) if req.url.endswith(_TRANSLATE) else None)
    page.locator(_BUTTON).click()
    page.locator('.sheet.show .opt[data-id="visits"]').click()
    statement = page.locator("#model-nodes .claim-statement")
    expect(statement).to_have_text("Eu restauro relógios.")
    for index, tab in enumerate(["data", "outreach"], 1):
        page.locator("#memory-tab-" + tab).click()
        page.locator("#model-close").click()
        with page.expect_response(lambda r: r.url.split("?")[0].endswith("/api/graph")):
            page.evaluate("() => setWorkspaceVisible(true)")
        expect(page.locator("#memory-panel-" + tab)).to_be_visible()
        expect(statement).to_have_text(_ORIGINAL)
        assert len(sent) == index
        page.locator("#memory-tab-memories").click()
        expect(statement).to_have_text("Eu restauro relógios.", timeout=2200)
        page.locator("#memory-tab-data").click()
        page.locator("#memory-tab-memories").click()
        expect(statement).to_have_text("Eu restauro relógios.")
        assert len(sent) == index + 1


@pytest.mark.fake_clock
@pytest.mark.parametrize("change", ["language", "account", "none", "pagehide", "originals"])
def test_review_translated_reflection_checks_original_before_save(app: AppHarness, change: str) -> None:
    page = app.page
    page.evaluate("() => {window.TherapyAccountGate = {settled:true,accountId:'owner-7'}; I18n.setLocale('pt')}")
    _stub(app, nodes=[_claim(7, statement=_ORIGINAL)])
    app.api["/api/graph"]["pending_insights"] = [
        {
            "id": "i1",
            "state": "shown",
            "delivered_at": "2026-12-23T10:00:00+00:00",
            "claim_kind": "node",
            "claim_id": 7,
            "statement_snapshot": _ORIGINAL,
        },
    ]
    app.api[_TRANSLATE] = _result("Eu restauro relógios.")
    path = "/api/insights/i1/confirm"
    app.api[path] = {"ok": True}
    sent: list[Request] = []
    page.on("request", lambda req: sent.append(req) if req.url.endswith(path) else None)
    page.evaluate("() => setWorkspaceVisible(true)")
    _request(app)
    page.locator("#memory-tab-outreach").click()
    item = page.locator("#pending-insights article")
    expect(item.locator(".reflection-text")).to_have_text("Eu restauro relógios.")
    expect(item.locator(".claim-translation")).to_be_visible()
    item.locator('.item-actions button[data-reflection-action="confirm"]').click()
    expect(page.locator(".sheet.show")).to_contain_text(_ORIGINAL)
    expect(page.locator(".sheet.show .sub")).to_contain_text("Eu restauro relógios.")
    if change == "pagehide":
        page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")
    elif change == "originals":
        page.locator(_BUTTON).evaluate("button => button.click()")
    page.locator('.sheet.show .opt[data-id="confirm"]').click()
    if change == "pagehide":
        expect(item.locator('[data-reflection-action="confirm"]')).to_be_enabled(timeout=1500)
        app.fast_forward(6)
        assert not sent
        return
    expect(page.locator(".toast .undo")).to_be_visible()
    if change == "originals":
        expect(page.locator(".toast .undo")).to_have_text(page.evaluate("I18n.t('undo')"), timeout=1500)
        page.locator(".toast .undo").click()
        app.fast_forward(6)
        assert not sent
        return
    if change == "none":
        with page.expect_request("**" + path):
            app.fast_forward(6)
        assert sent[0].post_data_json == {"expected_statement": _ORIGINAL, "expected_last_seen": _claim(7)["last_seen"]}
        assert sent[0].headers["x-therapy-account"] == "owner-7"
        return
    if change == "language":
        page.evaluate("() => I18n.setLocale('es')")
        expect(item.locator(".reflection-text")).to_have_text(_ORIGINAL)
    else:
        page.evaluate("() => document.dispatchEvent(new Event('therapy:account-changed'))")
        expect(item).to_have_count(0)
    app.fast_forward(6)
    assert not page.evaluate("() => Toast.hasPendingAction()")
    assert not sent


@pytest.mark.fake_clock
@pytest.mark.parametrize("translated", [False, True])
def test_pagehide_cancels_save_and_keeps_originals_actionable(app: AppHarness, translated: bool) -> None:
    page = app.page
    page.set_viewport_size({"width": 390, "height": 820})
    page.evaluate("() => I18n.setLocale('pt')")
    _stub(app, nodes=[_claim(7, status="observation", statement=_ORIGINAL),
                      _claim(8, status="observation", statement="Descanso.", statement_language="pt")])
    app.api[_TRANSLATE] = _result(_PORTUGUESE)
    path = "/api/graph/nodes/8/review"
    app.api[path] = {"ok": True}
    page.evaluate("() => setWorkspaceVisible(true)")
    statements = page.locator("#model-nodes .claim-statement")
    if translated:
        _request(app)
        expect(statements.first).to_have_text(_PORTUGUESE)
    saves = page.locator("#model-nodes .claim-decide .confirm")
    saves.first.click()
    if translated:
        page.locator('.sheet.show .opt[data-id="confirm"]').click()
    expect(page.locator(".toast .undo")).to_be_visible()
    page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")
    assert not page.evaluate("() => Toast.hasPendingAction()")
    expect(statements).to_have_text([_ORIGINAL, "Descanso."])
    expect(page.locator("#model-nodes .claim-translation")).to_have_count(0)
    saves.last.click()
    expect(page.locator(".toast .undo")).to_be_visible(timeout=1200)
    with page.expect_request("**" + path) as saved:
        app.fast_forward(5)
    assert saved.value.method == "POST"
    assert saved.value.post_data_json == {
        "decision": "save", "statement": "Descanso.", "expected_last_seen": _claim(8)["last_seen"],
    }


@pytest.mark.fake_clock
def test_reopen_after_failed_refresh_keeps_original_actionable(app: AppHarness) -> None:
    page = app.page
    _show(app, width=320)
    app.api[_TRANSLATE] = _result(_PORTUGUESE)
    _request(app)
    statement = page.locator("#model-nodes .claim-statement")
    expect(statement).to_have_text(_PORTUGUESE)
    page.locator("#model-close").click()
    expect(statement).to_have_text(_ORIGINAL)
    app.break_endpoint("/api/graph")
    with page.expect_response(lambda r: r.url.split("?")[0].endswith("/api/graph")) as reload:
        page.evaluate("() => setWorkspaceVisible(true)")
    assert reload.value.status == 503
    expect(page.locator("#model-nodes")).not_to_have_attribute("aria-busy", "true")
    path = "/api/graph/nodes/7/review"
    app.api[path] = {"ok": True}
    page.locator("#model-nodes .claim-decide .confirm").click()
    expect(page.locator(".toast .undo")).to_be_visible(timeout=1500)
    with page.expect_request("**" + path) as saved:
        app.fast_forward(5)
    assert saved.value.post_data_json == {
        "decision": "save", "statement": _ORIGINAL, "expected_last_seen": _claim(7)["last_seen"],
    }
