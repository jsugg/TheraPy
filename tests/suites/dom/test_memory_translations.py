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
_BUTTON = "#memory-translate"


def _claim(number: int, **fields: object) -> dict[str, object]:
    return {"id": number, "status": "proposed", "source": "conversation", "type": "goal",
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


def _show(app: AppHarness, locale: str = "pt", width: int = 360) -> None:
    app.page.set_viewport_size({"width": width, "height": 820})
    app.page.evaluate("lang => I18n.setLocale(lang)", locale)
    _stub(app, nodes=[_claim(7, status="observation", statement=_ORIGINAL)])
    app.page.evaluate("() => setWorkspaceVisible(true)")
    expect(app.page.locator("#model-nodes .claim-statement")).to_have_text(_ORIGINAL)


def _request(app: AppHarness) -> None:
    app.page.locator(_BUTTON).click(timeout=1800)
    app.page.locator('.sheet.show .opt[data-id="translate"]').click()


def _result(text: str) -> dict[str, object]:
    return {"revision": "opaque-v1", "translations": [{"kind": "node", "id": 7, "statement": text}]}


@pytest.mark.parametrize(("locale", "width", "action", "warning", "translated"), [
    ("pt", 320, "Traduzir memórias", "créditos", "Eu restauro relógios."),
    ("es", 414, "Traducir recuerdos", "créditos", "Restauro relojes."),
    ("en", 1280, "Translate memories", "credits", "I repair clocks."),
])
def test_translation_is_explicit_and_reversible(
    app: AppHarness, locale: str, width: int, action: str, warning: str, translated: str,
) -> None:
    page = app.page
    sent: list[Request] = []
    page.on("request", lambda req: sent.append(req) if req.url.endswith(_TRANSLATE) else None)
    _show(app, locale, width)
    app.api[_TRANSLATE] = _result(translated)
    button = page.locator(_BUTTON)
    expect(button).to_have_text(action, timeout=1800)
    assert button.evaluate("""b => {
      const r = b.getBoundingClientRect(), p = b.parentElement.getBoundingClientRect();
      return r.width && r.left >= p.left && r.right <= p.right && r.right <= innerWidth
        && b.scrollWidth <= b.clientWidth;
    }""")
    button.click()
    expect(page.locator(".sheet.show")).to_contain_text(warning)
    expect(page.locator(".sheet.show")).to_contain_text("1")
    assert not sent
    page.locator('.sheet.show .opt[data-id="translate"]').click()
    statement = page.locator("#model-nodes .claim-statement")
    expect(statement).to_have_text(translated)
    assert sent[0].method == "POST"
    assert sent[0].post_data_json == {
        "language": locale, "items": [{"kind": "node", "id": 7, "statement": _ORIGINAL}],
    }
    expect(page.locator("#memory-translation-status")).not_to_be_empty()
    button.click()
    expect(statement).to_have_text(_ORIGINAL)
    button.click()
    expect(statement).to_have_text(translated)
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
    with page.expect_request("**" + path + "/review") as sent:
        item.locator(".claim-decide button").first.click()
    assert sent.value.post_data_json == {"decision": "save", "statement": _ORIGINAL}


@pytest.mark.parametrize("change", ["account", "language", "refresh"])
def test_late_translation_cannot_change_a_different_view(app: AppHarness, change: str) -> None:
    _show(app)
    page = app.page
    app.hang(_TRANSLATE)
    with page.expect_request("**" + _TRANSLATE):
        _request(app)
    if change == "refresh":
        _stub(app, nodes=[_claim(7, statement="Changed claim.")])
        page.evaluate("() => loadWorkspace()")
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


def test_queue_and_relationship_use_the_same_translations_as_the_list(app: AppHarness) -> None:
    _stub(app, nodes=[_claim(7, statement="Painting"), _claim(8, statement="Rest")],
          edges=[_claim(7, type="supports", src=7, dst=8, statement="Painting helps me rest")])
    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.api[_TRANSLATE] = {"revision": "opaque-v1", "translations": [
        {"kind": "node", "id": 7, "statement": "Pintura"},
        {"kind": "node", "id": 8, "statement": "Descanso"},
        {"kind": "edge", "id": 7, "statement": "Pintar me ajuda a descansar."},
    ]}
    _request(app)
    expect(app.page.locator("#model-edges .claim-statement")).to_have_text("Pintar me ajuda a descansar.")
    expect(app.page.locator("#model-edges .claim-relationship")).to_contain_text("Pintura → Descanso")
    app.page.locator("#review-queue").click()
    expect(app.page.locator("#review-queue-list")).to_contain_text("Pintura")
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
    expect(page.locator("#memory-translation-status")).to_contain_text("Couldn’t translate", timeout=1800)
    expect(page.locator("#model-nodes .claim-statement")).to_have_text(originals)
    assert len(sent) == (2 if first.get("revision") == "opaque-v1" else 1)
    page.locator(_BUTTON).click()
    expect(page.locator('.sheet.show .opt[data-id="translate"]')).to_be_visible()
