"""The Memories tab is the workspace's front door — the first panel the more
sheet opens onto — and the one surface the redesign never held to its own rule
that a person should read words, not the schema underneath them.

Everywhere else that rule is enforced: a boundary reads as a sentence, a check-in
names its topic, nothing shows the column it lands in. Here three meta lines
rendered straight from the store — the status filter chips, the line under each
claim (``type · status · source``), and the line under each pending reflection
(``claim_kind · state``). The claim *types* the distiller assigns are themselves
snake_case (``identity_fact``), and ``needs_revalidation`` is a status, so the raw
tokens reached the surface verbatim. This tab had no dom test at all, so none of
it was ever caught.

These render the tab with the data that exposes each leak and pin that it reads
in words, and they photograph the sub-blocks so the fix can be looked at.
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

MEMORIES_PANEL = "[data-memory-panel='memories']"
_STATUS_CHIPS = "#graph-status-chips .filter-chip"
_CLAIMS_CARD = "#model-list"
_REFLECTIONS_CARD = f"{MEMORIES_PANEL} section[aria-labelledby='insights-heading']"
_CONSTELLATION_CARD = f"{MEMORIES_PANEL} .constellation-card"

# A snake_case identifier of the kind a schema leaks: two lowercase runs joined
# by an underscore. `identity_fact`, `needs_revalidation`, `statement_snapshot`
# all match; an ordinary hyphenated or spaced phrase does not.
SNAKE_CASE = re.compile(r"[a-z]+_[a-z]+")

# The head of an ISO 8601 timestamp — a date, then the `T`, then a clock. Enough
# to catch a raw `first_seen` reaching the surface without tripping on a year.
ISO_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")


def _node(**overrides: object) -> dict[str, object]:
    """One graph node as `/api/graph` returns it, complete enough to render.

    `renderClaim` reads the statement, the `type · status · source` triple and
    the seen timestamps; a missing field throws mid-render and the failure would
    read as a fixture bug rather than the leak under test.
    """
    base: dict[str, object] = {
        "id": "n1",
        "statement": "Runs after lunch to clear their head.",
        "type": "identity_fact",
        "status": "needs_revalidation",
        "source": "user-stated",
        "first_seen": "2026-07-20T10:00",
        "last_seen": "2026-07-20T10:00",
    }
    base.update(overrides)
    return base


def _insight(**overrides: object) -> dict[str, object]:
    """One pending reflection as `/api/graph` embeds it under pending_insights."""
    base: dict[str, object] = {
        "id": "i1",
        "statement_snapshot": "You have been sleeping badly this week.",
        "claim_kind": "node",
        "state": "queued",
    }
    base.update(overrides)
    return base


def _stub_memories(
    app: AppHarness,
    *,
    nodes: list[dict[str, object]] | None = None,
    edges: list[dict[str, object]] | None = None,
    insights: list[dict[str, object]] | None = None,
) -> None:
    """Answer every endpoint `loadWorkspace` fans out to, so the tab renders.

    Any one left unanswered is a 404 that aborts the render before the assertion
    is reached, so the failure would read as a fixture bug rather than the finding.
    """
    app.api["/api/graph"] = {
        "nodes": nodes if nodes is not None else [_node()],
        "edges": edges or [],
        "boundaries": [],
        "pending_insights": insights if insights is not None else [_insight()],
    }
    app.api["/api/research"] = {"documents": []}
    app.api["/api/proactivity"] = {"channels": []}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    app.api["/api/sessions"] = {"sessions": []}


def _open_memories(app: AppHarness) -> None:
    """Open the workspace on its default Memories tab, settled enough to read."""
    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.page.evaluate("() => window.MemorySurface.select('memories')")
    app.page.wait_for_selector(f"{MEMORIES_PANEL}:not([hidden])")


def _panel_text(app: AppHarness) -> str:
    """Everything the memories panel says, whether or not it is on screen."""
    return app.page.locator(MEMORIES_PANEL).text_content() or ""


def test_the_memory_surface_speaks_in_words_not_raw_schema(app: AppHarness) -> None:
    """A pin: the tab reads in words, never ``identity_fact`` or ``needs_revalidation``.

    The whole-surface contract in one assertion, the same the other tabs are held
    to: no snake_case token anywhere a person inspecting what the companion learned
    can read it. The distiller's claim types are snake_case and so is one status,
    so either could reach the meta lines untouched without this.
    """
    _stub_memories(app)
    _open_memories(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#model-nodes article').length >= 1",
    )

    app.screenshot("memories-claims", _CLAIMS_CARD)
    leak = SNAKE_CASE.search(_panel_text(app))
    assert leak is None, f"the memory surface leaked a schema token: {leak.group(0)!r}"


def test_the_status_filters_read_in_words(app: AppHarness) -> None:
    """A pin: the status chips read in words, never the ``needs_revalidation`` enum.

    The filter names the states a person can narrow to; a filter that reads
    ``needs_revalidation`` is naming a database column, not a choice. Every chip
    reads in words.
    """
    _stub_memories(app)
    _open_memories(app)

    labels = app.page.eval_on_selector_all(
        _STATUS_CHIPS,
        "chips => chips.map((c) => c.textContent || '')",
    )
    assert labels, "the status filter rendered no chips"
    for label in labels:
        assert "_" not in label, f"a raw status enum reached the filter: {label!r}"
        assert not SNAKE_CASE.search(label), (
            f"a raw status enum reached the filter: {label!r}"
        )
    app.screenshot("memories-status-filter", f"{MEMORIES_PANEL} #graph-filters")


def test_a_pending_reflection_reads_in_words_not_kind_and_state(
    app: AppHarness,
) -> None:
    """A pin: a reflection's meta line reads in words, not ``node · queued``.

    The card asks a person to confirm or reject something the companion noticed;
    the line under it should say what it is in words, not the claim's kind enum
    and the delivery state it happens to be in.
    """
    _stub_memories(app, insights=[_insight(claim_kind="node", state="queued")])
    _open_memories(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#pending-insights article').length >= 1",
    )

    reflections = app.page.locator("#pending-insights").text_content() or ""
    app.screenshot("memories-reflections", _REFLECTIONS_CARD)
    assert "node" not in reflections, (
        f"the raw claim kind reached the card: {reflections!r}"
    )
    assert "queued" not in reflections, (
        f"the raw delivery state reached the card: {reflections!r}"
    )
    assert SNAKE_CASE.search(reflections) is None, (
        "a schema token reached the reflection"
    )


def test_the_constellation_renders_the_learned_claims(app: AppHarness) -> None:
    """The memory graph draws its stars for the claims it was given.

    Coverage the tab never had: the constellation is the surface's centrepiece and
    nothing asserted it drew at all. A node and an edge should each reach the svg.
    """
    _stub_memories(
        app,
        nodes=[
            _node(id="n1", statement="Runs after lunch.", type="pattern"),
            _node(id="n2", statement="Wants to sleep earlier.", type="goal"),
        ],
        edges=[
            {
                "id": "e1",
                "statement": "The run helps the sleep.",
                "src": "n1",
                "dst": "n2",
                "type": "influence",
                "status": "confirmed",
                "source": "distilled",
                "first_seen": "2026-07-20T10:00",
                "last_seen": "2026-07-20T10:00",
            }
        ],
        insights=[],
    )
    _open_memories(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#model-graph *').length > 0",
    )

    stars = app.page.locator("#model-graph circle")
    assert stars.count() >= 1, "the constellation drew no stars for the claims"
    clusters = app.page.locator("#model-graph .graph-cluster")
    assert clusters.count() >= 1, "the constellation drew no type clusters"
    app.screenshot("memories-constellation", _CONSTELLATION_CARD)


_IDENTITY_STAR = "#model-graph .graph-cluster[data-type='identity_fact']"


def test_engaging_a_type_star_reads_in_words(app: AppHarness) -> None:
    """A pin: a type-star reads in words in its label and its filter, never the enum.

    The constellation invites "tap a star to filter". The star that holds the
    ``identity_fact`` claims carries that raw token in its aria-label, and tapping
    it raises a filter chip that reads it too — the last place on the tab that
    still shows the store's word for a type instead of a person's.
    """
    _stub_memories(app, nodes=[_node(type="identity_fact")], insights=[])
    _open_memories(app)
    app.page.wait_for_selector(_IDENTITY_STAR)

    described = app.page.locator(_IDENTITY_STAR).get_attribute("aria-label") or ""
    assert not SNAKE_CASE.search(described), (
        f"the star names the enum aloud: {described!r}"
    )

    app.page.locator(_IDENTITY_STAR).click()
    app.page.wait_for_function(
        "() => document.querySelector('#graph-type-active .filter-chip')",
    )
    chip = app.page.locator("#graph-type-active .filter-chip").text_content() or ""
    app.screenshot("memories-active-filter", f"{MEMORIES_PANEL} #graph-filters")
    assert "identity_fact" not in chip, (
        f"the raw type reached the filter chip: {chip!r}"
    )
    assert not SNAKE_CASE.search(chip), (
        f"the raw type reached the filter chip: {chip!r}"
    )
    assert "identity" in chip.lower(), f"the chip lost the type it filters by: {chip!r}"


def test_drilling_into_a_type_names_it_in_words(app: AppHarness) -> None:
    """A pin: the drilled-in orbit heads in words, not ``identity_fact · N``.

    A second tap on the active star opens that type's own claims; the heading over
    them reads the raw token and the schema's count, where every other heading on
    the tab reads in words.
    """
    _stub_memories(
        app,
        nodes=[
            _node(id="n1", type="identity_fact"),
            _node(id="n2", type="identity_fact", statement="Keeps an evening journal."),
        ],
        insights=[],
    )
    _open_memories(app)
    app.page.wait_for_selector(_IDENTITY_STAR)

    app.page.locator(_IDENTITY_STAR).click()  # first tap filters and marks it active
    app.page.wait_for_selector(f"{_IDENTITY_STAR}.active")
    app.page.locator(_IDENTITY_STAR).click()  # second tap on the active star drills in
    app.page.wait_for_function(
        "() => { const l = document.querySelector('#model-graph .graph-type-label');"
        " return l && l.textContent.includes('·'); }",
    )

    heading = app.page.locator("#model-graph .graph-type-label").text_content() or ""
    app.screenshot("memories-drilled", _CONSTELLATION_CARD)
    assert "identity_fact" not in heading, f"the raw type heads the orbit: {heading!r}"
    assert not SNAKE_CASE.search(heading), f"the raw type heads the orbit: {heading!r}"
    assert "identity" in heading.lower(), (
        f"the drilled orbit lost its type: {heading!r}"
    )


def test_drilling_into_an_active_type_does_not_reload_workspace(
    app: AppHarness,
) -> None:
    """A second tap on an already-active type cluster drills in without reloading.

    The first tap filters and reloads `/api/graph`; the second tap on the
    already-active star is handled locally by `Constellation` to drill into
    that type's claims. Bubbling into `#model-graph`'s click handler and
    re-fetching `/api/graph` rebuilds the workspace lists and overwrites the
    drilled-in claim stars.
    """
    _stub_memories(
        app,
        nodes=[
            _node(id="n1", type="identity_fact"),
            _node(id="n2", type="identity_fact", statement="Keeps an evening journal."),
        ],
        insights=[],
    )
    _open_memories(app)
    app.page.wait_for_selector(_IDENTITY_STAR)

    app.page.locator(_IDENTITY_STAR).click()
    app.page.wait_for_selector(f"{_IDENTITY_STAR}.active")
    expect(app.page.locator("#model-nodes")).not_to_have_attribute("aria-busy", "true")

    graph_hits: list[str] = []
    app.page.on(
        "request",
        lambda request: (
            graph_hits.append(request.url) if "/api/graph" in request.url else None
        ),
    )
    # If the second tap triggers a reload, returning an empty graph wipes the
    # drilled-in stars just as the synthetic constellation view gets wiped.
    app.api["/api/graph"] = {
        "nodes": [],
        "edges": [],
        "boundaries": [],
        "pending_insights": [],
    }

    app.page.locator(_IDENTITY_STAR).click()
    expect(app.page.locator("#model-graph .graph-node")).to_have_count(2)
    expect(app.page.locator("#model-nodes")).not_to_have_attribute("aria-busy", "true")
    assert not graph_hits, f"drilling into an active cluster reloaded /api/graph: {graph_hits}"


def test_the_claim_audit_view_reads_in_words(app: AppHarness) -> None:
    """A pin: the claim audit view reads in words, not the store's enums and stamps.

    The audit view is the deepest a person goes into a single claim — the
    "Evidence and provenance" panel behind a tap. It still renders the type and
    status enums, a lifecycle line reading ``created → observation`` and raw ISO
    stamps, where even the audit trail should read in words like the rest.
    """
    _stub_memories(app)
    app.api["/api/graph/nodes/n1"] = {
        "node": _node(),
        "evidence": [
            {
                "source_state": "active",
                "source_type": "conversation",
                "quote_text": "I run after lunch to clear my head.",
            }
        ],
        "lifecycle": [
            {
                "created_at": "2026-07-20T10:00",
                "event_type": "created",
                "to_status": "observation",
            }
        ],
    }
    _open_memories(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#model-nodes article').length >= 1",
    )

    app.page.locator("#model-nodes article").first.click()
    app.page.wait_for_selector("#model-nodes article .claim-detail:not([hidden]) dl")
    detail = (
        app.page.locator("#model-nodes article .claim-detail").first.text_content()
        or ""
    )
    app.screenshot("memories-audit", "#model-nodes article .claim-detail")

    leak = SNAKE_CASE.search(detail)
    assert leak is None, f"the audit view leaked a schema token: {leak.group(0)!r}"
    stamp = ISO_TIMESTAMP.search(detail)
    assert stamp is None, f"the audit view shows a raw timestamp: {stamp.group(0)!r}"


# --- Pending reflections: the decisions the card exists to collect ------------
#
# The card above reads in words; these are about what a person can *do* on it. A
# reflection can be confirmed, rejected, snoozed or dismissed, each a deferred,
# undoable call — and none of it was tested: not that the four controls fit the
# card they share, not that any of them reaches the server, not that the one that
# carries a body still carries it.

_REFLECTION = "#pending-insights .model-item"
_TOAST = ".toast[role='status']"


def _t(app: AppHarness, expr: str) -> str:
    """Read a shipped label off the page's own i18n, so a test tracks the copy."""
    return app.page.evaluate(f"() => {expr}")


def _decide(app: AppHarness, label: str):
    """The reflection action button carrying a given label."""
    return app.page.locator(
        "#pending-insights .item-actions button", has_text=label
    ).first


def test_a_pending_reflection_offers_every_decision(app: AppHarness) -> None:
    """The card asks for a decision, so every decision must be reachable on it.

    A reflection can be confirmed, rejected, snoozed or dismissed; all four ride
    one row on a 390px card. A control that renders off the edge cannot be tapped,
    so each is asserted visible and the row is photographed to be looked at.
    """
    _stub_memories(app, insights=[_insight(state="queued")])
    _open_memories(app)
    app.page.wait_for_selector(_REFLECTION)

    for action in ("confirm", "reject", "snooze", "dismiss"):
        label = _t(app, f"window.I18n.t('{action}')")
        expect(_decide(app, label)).to_be_visible()
    app.screenshot("memories-reflection-actions", _REFLECTIONS_CARD)


@pytest.mark.fake_clock
def test_confirming_a_reflection_tells_the_server(app: AppHarness) -> None:
    """Confirm resolves, after its grace period, into the confirm call for the insight."""
    _stub_memories(app, insights=[_insight(id="i1", state="queued")])
    app.api["/api/insights/i1/confirm"] = {"ok": True}
    _open_memories(app)
    app.page.wait_for_selector(_REFLECTION)

    with app.page.expect_request(
        lambda r: r.url.endswith("/api/insights/i1/confirm") and r.method == "POST",
    ):
        _decide(app, _t(app, "window.I18n.t('confirm')")).click()
        expect(app.page.locator(_TOAST)).to_contain_text(
            _t(app, "window.I18n.t('changePending')"),
        )
        app.fast_forward(6)


@pytest.mark.fake_clock
def test_snoozing_a_reflection_asks_for_more_time(app: AppHarness) -> None:
    """Snooze is the one decision that carries a body — a week's delay in the call.

    Every other action is a bare POST; snooze sends how long to wait. A snooze that
    forgets the delay is a silently different request, so the body is asserted, not
    just the endpoint.
    """
    _stub_memories(app, insights=[_insight(id="i1", state="queued")])
    app.api["/api/insights/i1/snooze"] = {"ok": True}
    _open_memories(app)
    app.page.wait_for_selector(_REFLECTION)

    with app.page.expect_request(
        lambda r: r.url.endswith("/api/insights/i1/snooze") and r.method == "POST",
    ) as info:
        _decide(app, _t(app, "window.I18n.t('snooze')")).click()
        app.fast_forward(6)
    body = info.value.post_data or ""
    assert '"days"' in body, f"snooze dropped the delay it asks for: {body!r}"
    assert "7" in body, f"snooze sent a delay other than a week: {body!r}"


@pytest.mark.fake_clock
def test_dismissing_a_reflection_tells_the_server(app: AppHarness) -> None:
    """Dismiss retires the reflection without keeping it — its own call, deferred the same."""
    _stub_memories(app, insights=[_insight(id="i1", state="queued")])
    app.api["/api/insights/i1/dismiss"] = {"ok": True}
    _open_memories(app)
    app.page.wait_for_selector(_REFLECTION)

    with app.page.expect_request(
        lambda r: r.url.endswith("/api/insights/i1/dismiss") and r.method == "POST",
    ):
        _decide(app, _t(app, "window.I18n.t('dismiss')")).click()
        app.fast_forward(6)


@pytest.mark.fake_clock
def test_rejecting_a_reflection_tells_the_server(app: AppHarness) -> None:
    """Reject retires a reflection as noticed-but-wrong — its own deferred call.

    The fourth decision the card offers, and the one left untested: confirm, snooze
    and dismiss are each pinned to their endpoint above, but a reject button wired
    to the wrong route, the wrong method, or to nothing at all would pass every
    other test on this card. `/api/insights/{id}/reject` is a real server route
    (`resolve(id, "rejected")`), so the button that carries a person's "no" has to
    reach it.
    """
    _stub_memories(app, insights=[_insight(id="i1", state="queued")])
    app.api["/api/insights/i1/reject"] = {"ok": True}
    _open_memories(app)
    app.page.wait_for_selector(_REFLECTION)

    with app.page.expect_request(
        lambda r: r.url.endswith("/api/insights/i1/reject") and r.method == "POST",
    ):
        _decide(app, _t(app, "window.I18n.t('reject')")).click()
        app.fast_forward(6)


def test_undoing_a_reflection_decision_sends_nothing(app: AppHarness) -> None:
    """Undo cancels the pending decision before it is ever sent.

    The grace period is real: an owner who taps then reconsiders leaves the
    reflection exactly as it was, and the server hears nothing at all.
    """
    _stub_memories(app, insights=[_insight(id="i1", state="queued")])
    app.api["/api/insights/i1/confirm"] = {"ok": True}
    _open_memories(app)
    app.page.wait_for_selector(_REFLECTION)

    hits: list[str] = []
    app.page.on(
        "request",
        lambda request: (
            hits.append(request.url) if "/api/insights/" in request.url else None
        ),
    )
    _decide(app, _t(app, "window.I18n.t('confirm')")).click()
    toast = app.page.locator(_TOAST)
    expect(toast).to_contain_text(_t(app, "window.I18n.t('changePending')"))
    toast.locator(".undo").click()

    expect(toast).not_to_have_class(re.compile(r"\bshow\b"))
    assert not hits, f"undo still reached the server: {hits}"


def test_the_memories_list_says_when_it_is_being_rebuilt(app: AppHarness) -> None:
    """The point: the list says it is reloading, instead of going quiet and blank.

    Reloading the workspace does not update the list, it replaces it: every
    claim is thrown away and rebuilt from the answer. Anything the owner had
    open in there — the box under a claim, the editor they were typing a
    correction into — goes with it, without warning and without a mark on
    screen while the answer is on its way.

    The transcript and the conversations list both say `aria-busy` while they
    are being filled, which is what a screen reader waits for before reading a
    list out and what anything else watching the page can wait for too. This
    list was the one that said nothing, so there was no moment it could be
    called ready — only a moment it happened to look full.
    """
    _stub_memories(app)
    _open_memories(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#model-nodes article').length >= 1",
    )

    app.hang("/api/graph")
    app.page.evaluate("() => { void loadWorkspace(); }")

    app.page.wait_for_function(
        "() => document.getElementById('model-nodes').getAttribute('aria-busy')"
        " === 'true'",
    )

    app.answer_held("/api/graph", app.api["/api/graph"])
    app.page.wait_for_function(
        "() => !document.getElementById('model-nodes').hasAttribute('aria-busy')",
    )


@pytest.mark.parametrize(
    ("locale", "labels", "origin", "relation", "event"),
    [
        ("pt", ["Qualquer status", "Observado", "Proposto"], "Conversa", "Envolve", "Editado por você"),
        ("es", ["Cualquier estado", "Observado", "Propuesto"], "Conversación", "Involucra", "Editado por ti"),
    ],
)
def test_language_switch_relabels_the_memory_graph_filters_and_evidence(
    app: AppHarness, locale: str, labels: list[str], origin: str, relation: str, event: str,
) -> None:
    page = app.page
    node = _node(status="observation", source="conversation")
    _stub_memories(
        app, nodes=[node, _node(id="n2", type="goal")],
        edges=[_node(id="e1", type="involves", src="n1", dst="n2")],
    )
    app.api["/api/graph/nodes/n1"] = {
        "node": node,
        "evidence": [{"source_type": "conversation", "quote_text": "Me gusta correr."}],
        "lifecycle": [{"event_type": "owner_edit", "to_status": "confirmed", "created_at": "2026-07-20T10:00"}],
    }
    _open_memories(app)
    item = page.locator('#model-nodes [data-claim-id="n1"]')
    item.locator(".claim-statement").click()
    page.wait_for_selector("#model-nodes .claim-detail dl")
    page.evaluate("lang => I18n.setLocale(lang)", locale)
    assert page.locator(_STATUS_CHIPS).all_text_contents()[:3] == labels
    assert page.locator(_IDENTITY_STAR).get_attribute("aria-label") == ("identidade, 1" if locale == "pt" else "identidad, 1")
    expect(item.locator(".meta")).to_contain_text("Identidade" if locale == "pt" else "Identidad")
    unknown = "Idioma desconhecido" if locale == "pt" else "Idioma desconocido"
    expect(item.locator(".claim-detail ul")).to_have_text(f"{origin} · {unknown} — “Me gusta correr.”")
    expect(item.locator(".claim-detail ol")).to_contain_text(event)
    expect(page.locator("#model-edges .meta")).to_contain_text(relation)
    expect(page.locator("#model-edges .meta")).to_contain_text("→")
    for width in (320, 360, 390, 414, 1280):
        page.set_viewport_size({"width": width, "height": 850})
        assert page.locator("#model-graph .graph-label").evaluate_all("""labels => labels.every(t => {
            const b = t.getBBox();
            return b.x >= 0 && b.x + b.width <= 720 && b.y >= 0 && b.y + b.height <= 300;
        })"""), width
        assert item.locator(".meta, .claim-detail, .claim-decide button").evaluate_all(
            """items => items.every(el => {
              const r = el.getBoundingClientRect(), p = el.closest('article').getBoundingClientRect();
              return r.left >= p.left && r.right <= p.right && el.scrollWidth <= el.clientWidth + 1;
            })"""
        ), width


def test_memory_language_switch_keeps_selected_filters_and_unsaved_text(app: AppHarness) -> None:
    page = app.page
    _stub_memories(app, nodes=[_node(status="observation", source="conversation")])
    _open_memories(app)
    page.locator(_IDENTITY_STAR).click()
    page.wait_for_selector(f"{_IDENTITY_STAR}.active")
    chip = page.locator('#graph-status-chips [data-value="observation"]')
    chip.click()
    page.wait_for_function("() => document.getElementById('model-nodes').getAttribute('aria-busy') !== 'true'")
    item = page.locator("#model-nodes article")
    item.locator(".claim-more").click()
    page.locator('.sheet.show .opt[data-id="edit"]').click()
    item.locator("textarea").fill("Mi propia corrección")
    page.evaluate("() => I18n.setLocale('pt')")
    assert page.locator("#graph-type-active button").text_content() == "Identidade"
    expect(chip).to_have_attribute("aria-pressed", "true")
    expect(chip).to_have_text("Observado")
    expect(page.locator("#graph-type")).to_have_value("identity_fact")
    expect(item.locator("textarea")).to_have_value("Mi propia corrección")
    expect(item.locator(".claim-inline-editor button")).to_have_text(["Salvar", "Cancelar"])
    page.evaluate("() => I18n.setLocale('en')")
    expect(item.locator("textarea")).to_have_value("Mi propia corrección")
    expect(chip).to_have_text("Noticed")


def test_all_localized_memory_categories_fit_without_covering_counts(app: AppHarness) -> None:
    from therapy.knowledge.schema import NODE_TYPES

    page = app.page
    _stub_memories(app, nodes=[_node(id=str(i), type=t) for i, t in enumerate(NODE_TYPES)])
    _open_memories(app)
    page.wait_for_selector(_IDENTITY_STAR)
    page.evaluate("document.fonts.ready")
    for language in ("en", "pt", "es"):
        page.evaluate("(language) => I18n.setLocale(language)", language)
        for width in (320, 360, 390, 414, 1280):
            page.set_viewport_size({"width": width, "height": 850})
            labels = page.locator("#model-graph .graph-label")
            assert labels.count() == len(NODE_TYPES)
            collisions = labels.evaluate_all("""labels => {
                const counts = [...document.querySelectorAll('#model-graph .graph-cluster text:not(.graph-label)')];
                return labels.flatMap((label, i) => {
                    const a = label.getBBox();
                    if (a.x < 0 || a.x + a.width > 720 || a.y < 0 || a.y + a.height > 300)
                        return [label.textContent];
                    return labels.slice(i + 1).concat(counts).filter(other => {
                        const b = other.getBBox();
                        return a.x < b.x + b.width && a.x + a.width > b.x &&
                               a.y < b.y + b.height && a.y + a.height > b.y;
                    }).map(other => [label.textContent, other.textContent]);
                });
            }""")
            assert not collisions, (language, width, collisions)
