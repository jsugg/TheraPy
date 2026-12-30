"""The review queue is the memory tab's highest-value action. The companion
proposes a claim about the owner, and nothing it proposes is kept until the
owner confirms it. That decision used to sit below two rows of filters; it now
rides above the fold as a single count that expands the proposals in place.

Nothing exercised it. Every other memories test renders a *settled* claim — one
already confirmed, or awaiting revalidation — so the queue's own condition, a
proposed claim, never arose: the button stayed hidden, and the confirm/reject
row it grows was never rendered, let alone reached, photographed, or clicked.
These drive it end to end — the count that appears only when a decision waits,
the tap that opens the list, and the deferred, undoable confirm and reject that
are the whole point of the surface — and photograph what a person actually sees.
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import Locator, expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

MEMORIES_PANEL = "[data-memory-panel='memories']"
_QUEUE_WRAP = "#review-queue-wrap"
_QUEUE_BUTTON = "#review-queue"
_QUEUE_LIST = "#review-queue-list"
_TOAST = ".toast[role='status']"


def _claim(
    claim_id: str, *, status: str = "proposed", **overrides: object
) -> dict[str, object]:
    """One graph node as ``/api/graph`` returns it, proposed unless told otherwise.

    ``renderClaim`` reads the statement, the ``type · status · source`` triple and
    the seen timestamps; a missing field throws mid-render and the failure would
    read as a fixture bug rather than the surface under test.
    """
    base: dict[str, object] = {
        "id": claim_id,
        "statement": f"Feels lighter after {claim_id}.",
        "type": "pattern",
        "status": status,
        "source": "distilled",
        "first_seen": "2026-07-20T10:00",
        "last_seen": "2026-07-20T10:00",
    }
    base.update(overrides)
    return base


def _stub(
    app: AppHarness,
    *,
    nodes: list[dict[str, object]],
    edges: list[dict[str, object]] | None = None,
) -> None:
    """Answer every endpoint ``loadWorkspace`` fans out to, so the tab renders.

    Any one left unanswered is a 404 that aborts the render before the assertion
    is reached, so the failure would read as a fixture bug rather than the finding.
    """
    app.api["/api/graph"] = {
        "nodes": nodes,
        "edges": edges or [],
        "boundaries": [],
        "pending_insights": [],
    }
    app.api["/api/research"] = {"documents": []}
    app.api["/api/proactivity"] = {"channels": []}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    app.api["/api/sessions"] = {"sessions": []}


def _open_memories(app: AppHarness) -> None:
    """Open the workspace on its Memories tab, settled enough to read."""
    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.page.evaluate("() => window.MemorySurface.select('memories')")
    app.page.wait_for_selector(f"{MEMORIES_PANEL}:not([hidden])")


def _expand_queue(app: AppHarness) -> None:
    """Tap the count to open the queue in place, and wait for it to render."""
    app.page.locator(_QUEUE_BUTTON).click()
    expect(app.page.locator(_QUEUE_BUTTON)).to_have_attribute("aria-expanded", "true")
    app.page.wait_for_selector(f"{_QUEUE_LIST}:not([hidden]) .model-item")


def _confirm(item: Locator) -> Locator:
    """The confirm control on a queued proposal — the filled, primary decision."""
    return item.locator(".claim-decide button.confirm")


def _reject(item: Locator) -> Locator:
    """The reject control — the other decision in the same row, the unfilled one."""
    return item.locator(".claim-decide button:not(.confirm)")


def _t(app: AppHarness, expr: str) -> str:
    """Read a shipped label off the page's own i18n, so a test tracks the copy."""
    return app.page.evaluate(f"() => {expr}")


def test_nothing_to_review_keeps_the_queue_out_of_the_way(app: AppHarness) -> None:
    """A settled memory raises no queue: with nothing proposed or needing review, the button is gone."""
    _stub(
        app,
        nodes=[
            _claim("n1", status="confirmed"),
            _claim("n2", status="rejected"),
        ],
    )
    _open_memories(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#model-nodes article').length >= 2",
    )

    expect(app.page.locator(_QUEUE_WRAP)).to_be_hidden()


def test_a_proposed_claim_raises_a_count_to_confirm(app: AppHarness) -> None:
    """One proposal, and the queue appears reading how many decisions wait.

    The count is the whole affordance while collapsed: it says a decision is
    waiting and how many, in words a person reads, not a bare badge.
    """
    _stub(app, nodes=[_claim("n1"), _claim("n2")])
    _open_memories(app)

    expect(app.page.locator(_QUEUE_WRAP)).to_be_visible()
    expected = _t(app, "window.I18n.plural('reviewQueue', 2)")
    expect(app.page.locator(_QUEUE_BUTTON)).to_have_text(expected)
    app.screenshot("review-queue-count", _QUEUE_WRAP)


def test_expanding_the_queue_shows_each_proposal_with_confirm_and_reject(
    app: AppHarness,
) -> None:
    """Tapping the count opens every proposal in place, each ready to decide.

    Reachability is the point: a confirm button that renders is not enough — it
    has to come forward when the queue expands. So each proposal is found in the
    opened list and its confirm and reject are asserted visible, then the row is
    photographed to be looked at.
    """
    _stub(app, nodes=[_claim("n1"), _claim("n2")])
    _open_memories(app)
    _expand_queue(app)

    items = app.page.locator(f"{_QUEUE_LIST} .model-item")
    expect(items).to_have_count(2)
    for index in range(2):
        expect(_confirm(items.nth(index))).to_be_visible()
        expect(_reject(items.nth(index))).to_be_visible()
    app.screenshot("review-queue-expanded", _QUEUE_WRAP)


def test_the_queue_includes_proposed_and_revalidation_and_excludes_settled(
    app: AppHarness,
) -> None:
    """Proposed and needs_revalidation claims both enter the queue with Confirm & Reject; settled claims stay out."""
    _stub(
        app,
        nodes=[
            _claim("n1", status="proposed"),
            _claim("n2", status="confirmed"),
            _claim("n3", status="needs_revalidation"),
            _claim("n4", status="rejected"),
        ],
    )
    _open_memories(app)

    expect(app.page.locator(_QUEUE_BUTTON)).to_have_text(
        _t(app, "window.I18n.plural('reviewQueue', 2)"),
    )
    _expand_queue(app)
    items = app.page.locator(f"{_QUEUE_LIST} .model-item")
    expect(items).to_have_count(2)
    expect(items.nth(0)).to_have_attribute("data-claim-id", "n1")
    expect(items.nth(1)).to_have_attribute("data-claim-id", "n3")
    for index in range(2):
        expect(_confirm(items.nth(index))).to_be_visible()
        expect(_reject(items.nth(index))).to_be_visible()


def test_confirming_asks_the_server_after_a_grace_period(app: AppHarness) -> None:
    """Confirm does not fire at once: it offers a beat to undo, then tells the server.

    The decision is deferred and undoable — a "Change pending" toast with an undo,
    and only when it goes uncontested does the confirm reach the server. The toast
    is photographed, then the request that follows its own timer is the proof the
    grace period resolves into the real call, at the confirm endpoint for the node.
    """
    _stub(app, nodes=[_claim("n1")])
    app.api["/api/graph/nodes/n1/confirm"] = {"ok": True}
    _open_memories(app)
    _expand_queue(app)

    item = app.page.locator(f"{_QUEUE_LIST} .model-item").first
    with app.page.expect_request(
        lambda r: r.url.endswith("/api/graph/nodes/n1/confirm") and r.method == "POST",
    ) as sent:
        _confirm(item).click()
        toast = app.page.locator(_TOAST)
        expect(toast).to_contain_text(_t(app, "window.I18n.t('changePending')"))
        expect(toast.locator(".undo")).to_be_visible()
        app.screenshot("review-queue-pending", _TOAST)
        # The block exits into the toast's own five-second timer, which fires the
        # deferred confirm; expect_request holds until that POST goes out.
    assert sent.value.post_data_json == {
        "expected_statement": _claim("n1")["statement"],
        "expected_last_seen": _claim("n1")["last_seen"],
    }


def test_undoing_a_confirmation_tells_the_server_nothing(app: AppHarness) -> None:
    """Undo within the grace period cancels the decision outright — no call is made.

    The undo is not a second round trip that reverses the first; it stops the
    first from ever happening. Tapping confirm then undo must leave the server
    untouched, so a spy on the confirm endpoint stays empty and the toast retires.
    """
    _stub(app, nodes=[_claim("n1")])
    app.api["/api/graph/nodes/n1/confirm"] = {"ok": True}
    _open_memories(app)
    _expand_queue(app)

    hits: list[str] = []
    app.page.on(
        "request",
        lambda request: (
            hits.append(request.url) if request.url.endswith("/confirm") else None
        ),
    )

    item = app.page.locator(f"{_QUEUE_LIST} .model-item").first
    _confirm(item).click()
    toast = app.page.locator(_TOAST)
    expect(toast).to_contain_text(_t(app, "window.I18n.t('changePending')"))
    toast.locator(".undo").click()

    expect(toast).not_to_have_class(re.compile(r"\bshow\b"))
    assert not hits, f"undo still reached the server: {hits}"


@pytest.mark.fake_clock
def test_rejecting_asks_the_server_to_reject(app: AppHarness) -> None:
    """Reject is the mirror of confirm: the same deferred beat, the opposite call.

    A rejected proposal is dropped rather than kept; the queue offers reject beside
    confirm, and left to resolve it tells the server to reject rather than confirm.
    """
    _stub(app, nodes=[_claim("n1")])
    app.api["/api/graph/nodes/n1/reject"] = {"ok": True}
    _open_memories(app)
    _expand_queue(app)

    item = app.page.locator(f"{_QUEUE_LIST} .model-item").first
    with app.page.expect_request(
        lambda r: r.url.endswith("/api/graph/nodes/n1/reject") and r.method == "POST",
    ) as sent:
        _reject(item).click()
        # Only the grace period elapsing commits a deferred decision, so the
        # test advances the clock rather than borrowing another toast's arrival.
        app.fast_forward(6)
    assert sent.value.post_data_json == {
        "expected_statement": _claim("n1")["statement"],
        "expected_last_seen": _claim("n1")["last_seen"],
    }


def test_undo_observation_edit_sends_no_patch(app: AppHarness) -> None:
    page = app.page
    _stub(app, nodes=[_claim("7", status="observation", source="conversation")])
    app.api["/api/graph/nodes/7"] = {"ok": True}
    _open_memories(app)
    writes: list[str] = []
    page.on("request", lambda r: writes.append(r.url) if r.method == "PATCH" else None)
    item = page.locator("#model-nodes .model-item").first
    item.locator(".claim-more").click()
    page.locator('.sheet.show .opt[data-id="edit"]').click()
    item.locator("textarea").fill("Edited statement")
    item.locator(".claim-inline-editor").get_by_role(
        "button", name="Save", exact=True
    ).click()
    expect(page.locator(".toast .undo")).to_be_visible()
    assert not writes
    expect(item.locator(".claim-statement")).to_have_text("Edited statement")
    page.locator(".toast .undo").click()
    expect(item.locator(".claim-statement")).to_have_text("Feels lighter after 7.")
    page.wait_for_timeout(5300)
    assert not writes


@pytest.mark.parametrize(
    ("locale", "width", "labels", "origin", "action"),
    [
        (
            "en",
            320,
            ["Save", "Decline", "Forget"],
            "Inferred from conversation",
            "save",
        ),
        (
            "pt",
            360,
            ["Salvar", "Recusar", "Esquecer"],
            "Inferido da conversa",
            "decline",
        ),
        (
            "es",
            414,
            ["Guardar", "Rechazar", "Olvidar"],
            "Inferido de la conversación",
            "forget",
        ),
        (
            "en",
            1280,
            ["Save", "Decline", "Forget"],
            "Inferred from conversation",
            "save",
        ),
    ],
)
def test_observation_review(
    app: AppHarness,
    locale: str,
    width: int,
    labels: list[str],
    origin: str,
    action: str,
) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 800})
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    _stub(app, nodes=[_claim("7", status="observation", source="conversation")])
    _open_memories(app)
    item = page.locator("#model-nodes .model-item").first
    expect(item).to_contain_text(origin)
    expect(page.locator(_QUEUE_BUTTON)).to_be_hidden()
    actions = item.locator(".claim-decide button")
    expect(actions).to_have_text(labels)
    assert actions.evaluate_all("""buttons => buttons.every(b => {
        const r = b.getBoundingClientRect(), p = b.closest('article').getBoundingClientRect();
        return r.left >= p.left && r.right <= p.right && r.bottom <= p.bottom &&
          r.left >= 0 && r.right <= innerWidth;
    })""")
    path = "/api/graph/nodes/7" + ("" if action == "forget" else "/review")
    app.api[path] = {"ok": True}
    with page.expect_request("**" + path) as sent:
        actions.nth(["save", "decline", "forget"].index(action)).click()
        if action == "forget":
            page.locator('.sheet.show .opt[data-id="confirm"]').click()
    if action == "forget":
        assert sent.value.method == "DELETE"
        assert sent.value.post_data_json == {
            "expected_statement": "Feels lighter after 7.",
            "expected_last_seen": _claim("7")["last_seen"],
        }
    else:
        assert sent.value.method == "POST"
        assert sent.value.post_data_json == {
            "decision": action,
            "statement": "Feels lighter after 7.",
            "expected_last_seen": _claim("7")["last_seen"],
        }


def test_edit_commits_the_preview_once_after_undo_expires(app: AppHarness) -> None:
    page = app.page
    node = _claim("7", status="observation", source="conversation")
    _stub(app, nodes=[node])
    path = "/api/graph/nodes/7"
    app.api[path] = {"ok": True}
    _open_memories(app)
    item = page.locator("#model-nodes .model-item").first
    item.locator(".claim-more").click()
    page.locator('.sheet.show .opt[data-id="edit"]').click()
    expect(item).to_contain_text("Saving confirms this statement as yours.")
    item.locator("textarea").fill("Edited statement")
    with page.expect_request("**" + path) as sent:
        item.locator(".claim-inline-editor").get_by_role(
            "button", name="Save", exact=True
        ).click()
        expect(page.locator(".toast .undo")).to_be_visible()
        expect(item.locator(".claim-statement")).to_have_text("Edited statement")
    assert sent.value.method == "PATCH"
    assert sent.value.post_data_json == {
        "statement": "Edited statement",
        "expected_last_seen": node["last_seen"],
        "expected_statement": node["statement"],
    }


@pytest.mark.parametrize("event", ["therapy:account-changed", "pagehide", "therapy:ui-language"])
def test_pending_and_queued_claim_changes_cancel_on_exit(
    app: AppHarness, event: str
) -> None:
    page = app.page
    _stub(
        app,
        nodes=[_claim("7", status="observation"), _claim("8", status="observation")],
    )
    _open_memories(app)
    edits: list[str] = []
    page.on(
        "request",
        lambda r: (
            edits.append(r.url)
            if "/api/graph/" in r.url and r.method != "GET"
            else None
        ),
    )
    first = page.locator('#model-nodes [data-claim-id="7"]')
    first.locator(".claim-more").click()
    page.locator('.sheet.show .opt[data-id="edit"]').click()
    first.locator("textarea").fill("An unsaved edit")
    first.locator(".claim-inline-editor").get_by_role(
        "button", name="Save", exact=True
    ).click()
    expect(page.locator(".toast .undo")).to_be_visible()
    page.locator('#model-nodes [data-claim-id="8"] .claim-decide .confirm').click()
    page.evaluate(
        """event => (event === 'pagehide' ? window : document).dispatchEvent(new Event(event))""",
        event,
    )
    if event == "therapy:account-changed":
        expect(page.locator("#model-nodes .claim-statement")).to_have_count(0)
    else:
        expect(first.locator(".claim-statement")).to_have_text("Feels lighter after 7.")
    assert not page.evaluate("() => Toast.hasPendingAction()")
    page.wait_for_timeout(5300)
    assert edits == []


@pytest.mark.fake_clock
@pytest.mark.parametrize(("locale", "notice"), [
    ("en", "already exists"), ("es", "Ya existe"), ("pt", "Já existe"),
])
def test_duplicate_edit_keeps_the_draft(app: AppHarness, locale: str, notice: str) -> None:
    page = app.page
    page.set_viewport_size({"width": 320, "height": 740})
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    _stub(app, nodes=[_claim("7", status="observation", source="conversation")])
    _open_memories(app)
    page.route("**/api/graph/nodes/7", lambda route: route.fulfill(
        status=409, json={"code": "duplicate_claim", "detail": "Duplicate"}))
    item = page.locator("#model-nodes .model-item").first
    item.locator(".claim-more").click()
    page.locator('.sheet.show .opt[data-id="edit"]').click()
    item.locator("textarea").fill("Other wording")
    item.locator('.claim-inline-editor button[data-i18n="save"]').click()
    app.fast_forward(6)
    expect(item.locator("textarea")).to_have_value("Other wording")
    expect(item.locator("textarea")).to_be_focused()
    expect(item.locator(".claim-statement")).to_have_text("Feels lighter after 7.")
    expect(item).to_contain_text(notice)
    assert item.locator(".claim-inline-editor").evaluate("el => el.scrollWidth <= el.clientWidth")
