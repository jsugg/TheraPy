"""The "Your data" page was a form dump, and it is the page a worried person opens.

It carries more emotional weight than any other screen, so the one thing it must
never do is speak the database's language back at the person it is reassuring. It
did exactly that: a boundary read ``never_store: my brother`` — the raw enum
and the colon and the snake_case — and the export, import and delete controls
sat in one undivided block with no word about what each would do.

The rebuild is a set of labelled cards: what is stored, said as plain counts that
link to where they live; the limits, said as sentences; export and import, each
stating what it does before it does it; and delete, set apart and last, drawn as a
danger *outline* rather than a fill, naming what it removes and what survives.

These pin that page now that it exists.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

DATA_PANEL = "[data-memory-panel='data']"
# These cards sit below the fold in the scrolling workspace; a shot has to be
# scoped to the card or it frames the panel top instead of the block under test.
_STORED_CARD = "#stored-summary"
_LIMITS_CARD = f"{DATA_PANEL} section[aria-labelledby='boundaries-heading']"
_DELETE_CARD = f"{DATA_PANEL} #delete-card"

# A snake_case identifier of the kind a schema leaks: two lowercase runs joined
# by an underscore. `never_store`, `schedule_day`, `needs_review` all match; an
# ordinary hyphenated or spaced phrase does not.
SNAKE_CASE = re.compile(r"[a-z]+_[a-z]+")

# The head of an ISO 8601 timestamp — a date, then the `T`, then a clock. Enough
# to catch a raw `updated_at` that reached the surface without a false positive
# on a plain year.
ISO_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")


def _stub_workspace(
    app: AppHarness,
    *,
    claims: int = 0,
    conversations: int = 0,
    boundaries: list[dict[str, str]] | None = None,
) -> None:
    """Answer every endpoint the workspace loads, with counts a test can name.

    `loadWorkspace` fans out across the graph, the corpus, proactivity and — once
    the page carries a scale summary — the conversation list. Any one of them
    unanswered is a 404 that aborts the render before the assertion is reached, so
    the failure would read as a fixture bug rather than the finding.
    """
    nodes = [{"id": f"n{index}", "status": "confirmed"} for index in range(claims)]
    app.api["/api/graph"] = {
        "nodes": nodes,
        "edges": [],
        "boundaries": boundaries or [],
        "pending_insights": [],
    }
    app.api["/api/research"] = {"documents": []}
    app.api["/api/proactivity"] = {"channels": []}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    app.api["/api/sessions"] = {
        "sessions": [{"id": f"s{index}"} for index in range(conversations)],
    }


def _open_data_panel(app: AppHarness) -> None:
    """Open the workspace and show its data tab, settled enough to read.

    `setWorkspaceVisible` fires `loadWorkspace` and forgets it, so the wait is on
    a signal the render actually reaches — the boundary list always renders, even
    when empty — rather than on a fixed delay.
    """
    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.page.evaluate("() => window.MemorySurface.select('data')")
    app.page.wait_for_function(
        "() => document.querySelectorAll('#boundary-list > *').length > 0",
    )


def _panel_text(app: AppHarness) -> str:
    """Everything the data panel says, whether or not it is on screen."""
    return app.page.locator(DATA_PANEL).text_content() or ""


def test_a_boundary_reads_as_a_sentence_not_an_enum(app: AppHarness) -> None:
    """A pin: a limit reads as a sentence, not ``never_store: my brother``.

    The stored kind is unchanged — only how it is shown. A person setting a
    boundary about their brother should not be shown the column name it lands in.
    """
    _stub_workspace(
        app,
        boundaries=[
            {"kind": "never_store", "value": "my brother"},
            {"kind": "never_initiate", "value": "work"},
        ],
    )
    _open_data_panel(app)

    listing = app.page.locator("#boundary-list").text_content() or ""
    assert "never_store" not in listing, f"a raw enum reached the page: {listing!r}"
    assert "never_initiate" not in listing, f"a raw enum reached the page: {listing!r}"
    assert "never_store: my brother" not in listing, (
        "the boundary is still an enum dump"
    )
    assert "my brother" in listing, "the store boundary lost its topic"
    assert "work" in listing, "the reach-out boundary lost its topic"
    # A sentence, not a key: the brother rule reads as a refusal to store.
    assert re.search(r"[A-Za-z].*\bmy brother\b", listing), (
        f"the boundary does not read as a sentence: {listing!r}"
    )
    app.screenshot("your-data-limits", _LIMITS_CARD)


def test_adding_a_boundary_offers_human_labels_not_enum_values(app: AppHarness) -> None:
    """A pin: the add-a-limit control offers human labels, not the raw enum values.

    The value the form submits stays the enum the server knows; the words the
    owner reads must not be it.
    """
    options = app.page.evaluate(
        """() => [...document.querySelectorAll('#boundary-kind option')]
            .map((option) => ({ value: option.value, label: option.textContent }))""",
    )
    assert options, "the boundary-kind control offers nothing"
    for option in options:
        assert not SNAKE_CASE.search(option["label"]), (
            f"a raw enum is shown as a choice: {option['label']!r}"
        )
    # The submitted values are still the kinds the server validates.
    assert {option["value"] for option in options} == {"never_store", "never_initiate"}


def test_the_data_page_carries_a_whats_stored_summary(app: AppHarness) -> None:
    """A pin: the page says, in plain words, how much it holds.

    The first thing the worried person needs is scale — how much learned, how many
    conversations — each a way in to the surface that holds it, not a dead number.
    """
    _stub_workspace(app, claims=68, conversations=14)
    _open_data_panel(app)

    summary = app.page.locator("#stored-summary")
    assert summary.count() == 1, "the data page has no 'what's stored' summary"

    app.page.wait_for_function(
        "() => document.querySelectorAll('#stored-counts button').length >= 2",
    )
    counts = app.page.locator("#stored-counts button")
    text = " · ".join(counts.all_text_contents())
    assert "68" in text, f"the learned-things count is missing or wrong: {text!r}"
    assert "14" in text, f"the conversation count is missing or wrong: {text!r}"

    # Shot the populated summary before the click navigates away from it.
    app.screenshot("your-data-whats-stored", _STORED_CARD)

    # Each count is a way in, not an ornament: the learned things lead back to the
    # memory surface, the conversations to the list that holds them.
    app.page.locator("#stored-counts button", has_text="68").click()
    assert (
        app.page.evaluate(
            "() => document.querySelector('[data-memory-tab=\"memories\"]')"
            ".getAttribute('aria-selected')",
        )
        == "true"
    ), "the learned-things count did not lead to the memory surface"


def test_the_whats_stored_counts_reflect_the_real_data(app: AppHarness) -> None:
    """The inverse: the counts are read from the data, not printed constants.

    A summary that always says the same thing would pass the test above while
    reassuring nobody — this is what fails if the counts were hard-coded.
    """
    _stub_workspace(app, claims=3, conversations=1)
    _open_data_panel(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#stored-counts button').length >= 2",
    )
    text = " · ".join(app.page.locator("#stored-counts button").all_text_contents())
    assert "3" in text, f"the learned-things count does not follow the data: {text!r}"
    assert "1" in text, f"the conversation count does not follow the data: {text!r}"
    assert "68" not in text, "the learned-things count looks hard-coded"
    assert "14" not in text, "the conversation count looks hard-coded"


def test_the_conversation_count_leads_to_the_conversation_list(app: AppHarness) -> None:
    """A pin: the conversation count is a way into the conversations.

    Linking each count to its surface is the whole point of the summary; a number
    that goes nowhere is the dead number it replaces.
    """
    _stub_workspace(app, claims=2, conversations=5)
    _open_data_panel(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#stored-counts button').length >= 2",
    )

    app.page.locator("#stored-counts button", has_text="5").click()
    app.page.wait_for_function(
        "() => document.getElementById('sessions-panel')"
        ".getAttribute('aria-hidden') === 'false'",
    )


def test_delete_is_a_separated_final_card(app: AppHarness) -> None:
    """A pin: delete is the separated final card, apart from export and import.

    Delete has to be set apart and last, so the destructive control is never a
    neighbour of the routine ones and never reached by accident.
    """
    _stub_workspace(app)
    _open_data_panel(app)

    last_card_has = app.page.evaluate(
        """() => {
            const cards = [...document.querySelectorAll(
                "[data-memory-panel='data'] .workspace-card")];
            const last = cards[cards.length - 1];
            return {
                delete: last.contains(document.getElementById('data-delete')),
                export: last.contains(document.getElementById('data-export')),
            };
        }""",
    )
    assert last_card_has["delete"], "delete is not the final card on the page"
    assert not last_card_has["export"], "delete still shares its card with export"


def test_delete_is_a_danger_outline_not_a_danger_fill(app: AppHarness) -> None:
    """A pin: delete is drawn as a danger outline, not a danger fill.

    The accent budget rules out a red fill; the control earns a danger *border*
    instead — present enough to warn, restrained enough not to shout.
    """
    _stub_workspace(app)
    _open_data_panel(app)

    colours = app.page.evaluate(
        """() => {
            const button = document.getElementById('data-delete');
            const style = getComputedStyle(button);
            const probe = document.createElement('span');
            probe.style.color = 'var(--danger)';
            document.body.appendChild(probe);
            const danger = getComputedStyle(probe).color;
            probe.remove();
            return {
                border: style.borderColor,
                background: style.backgroundColor,
                danger,
            };
        }""",
    )
    assert colours["border"] == colours["danger"], (
        f"delete is not outlined in the danger colour: {colours!r}"
    )
    assert colours["background"] != colours["danger"], (
        "delete is a danger fill, which the accent budget forbids"
    )
    app.screenshot("your-data-delete", _DELETE_CARD)


def test_export_and_import_each_say_what_they_do(app: AppHarness) -> None:
    """A pin: export and import each state what they do, not bare buttons.

    Before a download starts or a restore overwrites, the page states what the
    file holds and that a restore swaps rather than merges — said, not assumed.
    """
    _stub_workspace(app)
    _open_data_panel(app)

    described = app.page.evaluate(
        """() => {
            const cardFor = (id) => document.getElementById(id).closest('.workspace-card');
            const prose = (card) => [...card.querySelectorAll('p')]
                .map((p) => (p.textContent || '').trim()).filter(Boolean).join(' ');
            return {
                export: prose(cardFor('data-export')),
                import: prose(cardFor('data-restore')),
            };
        }""",
    )
    assert len(described["export"]) > 20, "export does not say what it downloads"
    assert len(described["import"]) > 20, "import does not say it replaces a backup"


def test_the_data_page_speaks_in_sentences_not_raw_enums_or_timestamps(
    app: AppHarness,
) -> None:
    """A pin: the page speaks in sentences, never raw snake_case or a timestamp.

    The contract for the whole surface in one assertion: no raw enum, no
    snake_case, no ISO timestamp anywhere a worried person can read it.
    """
    _stub_workspace(
        app,
        claims=5,
        conversations=2,
        boundaries=[
            {"kind": "never_store", "value": "my brother"},
            {"kind": "never_initiate", "value": "work"},
        ],
    )
    _open_data_panel(app)

    text = _panel_text(app)
    leak = SNAKE_CASE.search(text)
    assert leak is None, f"the data page leaked a schema token: {leak.group(0)!r}"
    stamp = ISO_TIMESTAMP.search(text)
    assert stamp is None, f"the data page shows a raw timestamp: {stamp.group(0)!r}"


@pytest.mark.parametrize("width", [320, 414])
def test_never_store_boundary_previews_and_confirms_without_fake_undo_at_mobile_widths(
    app: AppHarness, width: int
) -> None:
    import json

    app.page.set_viewport_size({"width": width, "height": 740})
    _stub_workspace(app, claims=2, conversations=1)
    boundary_posts: list[dict[str, object]] = []

    def record_request(req: object) -> None:
        method = getattr(req, "method", "")
        url = str(getattr(req, "url", ""))
        if method == "POST" and url.endswith("/api/graph/boundaries"):
            raw = getattr(req, "post_data", None)
            if isinstance(raw, str) and raw:
                boundary_posts.append(json.loads(raw))

    app.page.on("request", record_request)
    app.api["/api/graph/boundaries/preview"] = {
        "preview": {
            "kind": "never_store",
            "value": "ex",
            "graph_claims": 1,
            "inbox_rows": 0,
            "summaries": 1,
            "research_documents": 0,
            "matching_sessions_kept": 1,
            "total": 2,
            "sample_statements": ["My ex called yesterday."],
        }
    }
    app.api["/api/graph/boundaries"] = {
        "boundaries": [{"kind": "never_store", "value": "ex"}],
        "removed": {
            "graph_claims_removed": 1,
            "inbox_rows_removed": 0,
            "summaries_removed": 1,
            "research_documents_removed": 0,
        },
    }
    _open_data_panel(app)

    # 1. Destructive never_store (total > 0) opens preview sheet with counts + sample + no Undo.
    app.page.select_option("#boundary-kind", "never_store")
    app.page.fill("#boundary-value", "ex")
    app.page.click("#boundary-form button[type='submit']")

    sheet = app.page.locator(".sheet[role='dialog']").first
    sheet.wait_for(state="visible", timeout=3_000)
    sheet_text = sheet.text_content() or ""
    assert "2" in sheet_text
    assert "My ex called yesterday." in sheet_text
    # Layout check at 320 and 414 px: every visible sheet element stays inside its container.
    overflow = app.page.evaluate(
        """() => {
            const dialog = document.querySelector(".sheet[role='dialog']");
            if (!dialog) return { missing: true };
            const rect = dialog.getBoundingClientRect();
            const kids = [...dialog.querySelectorAll("button, p, h2, h3, li")];
            const out = kids.filter((el) => {
                const r = el.getBoundingClientRect();
                return r.width > 0 && (r.right > rect.right + 1 || r.left < rect.left - 1);
            }).length;
            return {
                missing: false,
                dialogOverflow: rect.right > window.innerWidth + 1 || rect.left < -1,
                childOverflow: out,
            };
        }"""
    )
    assert overflow == {"missing": False, "dialogOverflow": False, "childOverflow": 0}

    # Confirm the destructive purge.
    sheet.locator("button.danger-hard, button.opt").first.click()
    sheet.wait_for(state="hidden", timeout=3_000)
    app.page.wait_for_function("() => document.querySelector('.toast.show') !== null", timeout=3_000)
    assert len(boundary_posts) == 1
    assert boundary_posts[0].get("expected_total") == 2
    # Destructive purge MUST NOT offer a misleading Undo button.
    visible_undo = app.page.locator(".toast button:visible").count()
    assert visible_undo == 0, "destructive never_store purge offered a misleading Undo button"

    # 2. Preventative never_store (total == 0, created == true) skips modal and offers Undo.
    app.page.evaluate("() => Toast.dismiss()")
    app.api["/api/graph/boundaries/preview"] = {
        "preview": {
            "kind": "never_store",
            "value": "salary",
            "graph_claims": 0,
            "inbox_rows": 0,
            "summaries": 0,
            "research_documents": 0,
            "matching_sessions_kept": 0,
            "total": 0,
            "sample_statements": [],
        }
    }
    app.api["/api/graph/boundaries"] = {
        "boundaries": [
            {"kind": "never_store", "value": "ex"},
            {"kind": "never_store", "value": "salary"},
        ],
        "removed": {
            "graph_claims_removed": 0,
            "inbox_rows_removed": 0,
            "summaries_removed": 0,
            "research_documents_removed": 0,
        },
        "created": True,
    }
    app.page.fill("#boundary-value", "salary")
    app.page.click("#boundary-form button[type='submit']")
    app.page.wait_for_function(
        "() => { const b = document.querySelector('.toast button'); return Boolean(b && !b.hidden); }",
        timeout=3_000,
    )

    # 3. Duplicate boundary add (created == false) must NOT offer Undo (Finding #18).
    app.page.evaluate("() => Toast.dismiss()")
    app.api["/api/graph/boundaries"] = {
        "boundaries": [
            {"kind": "never_store", "value": "ex"},
            {"kind": "never_store", "value": "salary"},
        ],
        "removed": {
            "graph_claims_removed": 0,
            "inbox_rows_removed": 0,
            "summaries_removed": 0,
            "research_documents_removed": 0,
        },
        "created": False,
    }
    app.page.fill("#boundary-value", "salary")
    app.page.click("#boundary-form button[type='submit']")
    app.page.wait_for_function(
        "() => document.querySelector('.toast.show') !== null", timeout=3_000
    )
    assert app.page.locator(".toast button:visible").count() == 0

    # 4. Long 240-char unbroken rule wraps inside the confirmation sheet without scroll overflow (Finding #17).
    app.page.evaluate("() => Toast.dismiss()")
    long_rule = "x" * 240
    app.api["/api/graph/boundaries/preview"] = {
        "preview": {
            "kind": "never_store",
            "value": long_rule,
            "graph_claims": 1,
            "inbox_rows": 0,
            "summaries": 0,
            "research_documents": 0,
            "matching_sessions_kept": 0,
            "total": 1,
            "sample_statements": [long_rule],
        }
    }
    app.page.fill("#boundary-value", long_rule)
    app.page.click("#boundary-form button[type='submit']")
    sheet.wait_for(state="visible", timeout=3_000)
    long_overflow = app.page.evaluate(
        """() => {
            const dialog = document.querySelector(".sheet[role='dialog']");
            if (!dialog) return { missing: true };
            const rect = dialog.getBoundingClientRect();
            const heading = dialog.querySelector("h3");
            const sub = dialog.querySelector(".sub");
            return {
                missing: false,
                dialogScrollOverflow: dialog.scrollWidth > dialog.clientWidth + 1,
                headingScrollOverflow: Boolean(heading && heading.scrollWidth > heading.clientWidth + 1),
                subScrollOverflow: Boolean(sub && sub.scrollWidth > sub.clientWidth + 1),
                dialogBoxOverflow: rect.right > window.innerWidth + 1 || rect.left < -1,
            };
        }"""
    )
    assert long_overflow == {
        "missing": False,
        "dialogScrollOverflow": False,
        "headingScrollOverflow": False,
        "subScrollOverflow": False,
        "dialogBoxOverflow": False,
    }
    sheet.locator("button.sheet-cancel, button").last.click()
    sheet.wait_for(state="hidden", timeout=3_000)

    # 5. Rejected 1-char rule (422) renders a visible error toast with zero unhandled pageerrors (Finding #16).
    page_errors: list[object] = []

    def record_page_error(err: object) -> None:
        page_errors.append(err)

    app.page.on("pageerror", record_page_error)
    app.page.evaluate("() => Toast.dismiss()")

    def reject_short(route: Route) -> None:
        route.fulfill(
            status=422,
            content_type="application/json",
            body=json.dumps(
                {"detail": "boundary value must contain at least 2 alphanumeric characters"}
            ),
        )

    app.page.route("**/api/graph/boundaries/preview", reject_short)
    app.page.fill("#boundary-value", "a")
    app.page.click("#boundary-form button[type='submit']")
    app.page.wait_for_function(
        "() => document.querySelector('.toast.show') !== null", timeout=3_000
    )
    toast_text = app.page.locator(".toast.show").text_content() or ""
    assert "2 alphanumeric" in toast_text
    assert page_errors == []


def test_needs_revalidation_claim_card_exposes_confirm_action(
    app: AppHarness,
) -> None:
    """Due memories expose both Confirm and Reject actions on their card."""
    app.api["/api/graph"] = {
        "nodes": [
            {
                "id": 7,
                "type": "thread",
                "statement": "Moving apartments soon.",
                "status": "needs_revalidation",
                "source": "user-stated",
                "never_initiate": False,
                "user_edited": False,
                "first_seen": "2026-07-20T10:00",
                "last_seen": "2026-07-20T10:00",
            }
        ],
        "edges": [],
        "boundaries": [],
        "pending_insights": [],
    }
    app.api["/api/research"] = {"documents": []}
    app.api["/api/proactivity"] = {"channels": []}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    app.api["/api/sessions"] = {"sessions": []}
    app.api["/api/graph/nodes/7/confirm"] = {
        "node": {"id": 7, "status": "confirmed"}
    }
    app.api["/api/graph/nodes/7/reject"] = {
        "node": {"id": 7, "status": "rejected"}
    }

    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.page.evaluate("() => window.MemorySurface.select('memories')")
    card = app.page.locator("#model-nodes article").first
    card.wait_for(state="visible", timeout=3_000)
    confirm_btns = card.locator("button.confirm")
    assert confirm_btns.count() == 1
    assert confirm_btns.first.is_visible()
    assert card.locator(".claim-decide button").count() == 2
    assert card.locator(".claim-decide button:not(.confirm)").first.is_visible()


def test_never_store_preview_names_uploaded_original_documents_at_320px(
    app: AppHarness,
) -> None:
    """R14 P1 #3: erase confirmation warns about uploaded original files with singular/plural grammar at 320 px."""
    app.page.set_viewport_size({"width": 320, "height": 740})
    _stub_workspace(app, claims=0, conversations=0)
    _open_data_panel(app)

    # 1. Single uploaded document only -> singular "1 uploaded document" + "1 uploaded original file".
    app.api["/api/graph/boundaries/preview"] = {
        "preview": {
            "kind": "never_store",
            "value": "cobalt",
            "graph_claims": 0,
            "inbox_rows": 0,
            "summaries": 0,
            "research_documents": 1,
            "matching_sessions_kept": 0,
            "total": 1,
            "sample_statements": [],
        }
    }
    app.page.select_option("#boundary-kind", "never_store")
    app.page.fill("#boundary-value", "cobalt")
    app.page.click("#boundary-form button[type='submit']")
    sheet = app.page.locator(".sheet[role='dialog']").first
    sheet.wait_for(state="visible", timeout=3_000)
    doc_wording = sheet.inner_text()
    assert "1 uploaded document" in doc_wording
    assert "1 uploaded original file" in doc_wording
    assert "memories" not in doc_wording.lower().split("blocks future")[0]
    overflow = app.page.evaluate(
        """() => {
            const dialog = document.querySelector(".sheet[role='dialog']");
            const rect = dialog.getBoundingClientRect();
            const kids = [...dialog.querySelectorAll("button, p, h2, h3, li")];
            const out = kids.filter((el) => {
                const r = el.getBoundingClientRect();
                return r.width > 0 && (r.right > rect.right + 1 || r.left < rect.left - 1);
            }).length;
            return { dialogOverflow: rect.right > window.innerWidth + 1 || rect.left < -1, childOverflow: out };
        }"""
    )
    assert overflow == {"dialogOverflow": False, "childOverflow": 0}
    sheet.locator("button").last.click()
    sheet.wait_for(state="hidden", timeout=3_000)

    # 2. Mixed derived memories + uploaded document -> names both clearly.
    app.api["/api/graph/boundaries/preview"] = {
        "preview": {
            "kind": "never_store",
            "value": "cobalt",
            "graph_claims": 1,
            "inbox_rows": 0,
            "summaries": 0,
            "research_documents": 2,
            "matching_sessions_kept": 0,
            "total": 3,
            "sample_statements": [],
        }
    }
    app.page.click("#boundary-form button[type='submit']")
    sheet.wait_for(state="visible", timeout=3_000)
    mixed_wording = sheet.inner_text()
    assert "1 memory" in mixed_wording
    assert "2 uploaded documents" in mixed_wording
    assert "uploaded original files" in mixed_wording
    sheet.locator("button").last.click()
    sheet.wait_for(state="hidden", timeout=3_000)

    # 3. R15 P3 #9: localized EN/ES/PT singular/plural check across all 6 count combos at 320 px,
    #    including mixed (1 memory + 1 uploaded document -> singular original-file label).
    labels = {
        "en": ("memory", "memories", "uploaded document", "uploaded documents", "uploaded original file", "uploaded original files"),
        "es": ("recuerdo", "recuerdos", "documento subido", "documentos subidos", "archivo original subido", "archivos originales subidos"),
        "pt": ("memória", "memórias", "documento enviado", "documentos enviados", "arquivo original enviado", "arquivos originais enviados"),
    }
    for locale, (sing, plural, doc, docs, orig, origs) in labels.items():
        app.page.evaluate("(l) => I18n.setLocale(l)", locale)
        for mems, files in ((0, 1), (0, 2), (1, 0), (2, 0), (1, 1), (2, 2)):
            app.api["/api/graph/boundaries/preview"] = {
                "preview": {
                    "kind": "never_store",
                    "value": "cobalt",
                    "total": mems + files,
                    "research_documents": files,
                    "research_document_ids": list(range(1, files + 1)),
                    "sample_statements": ["cobalt"],
                }
            }
            app.page.click("#boundary-form button[type='submit']")
            sheet.wait_for(state="visible", timeout=3_000)
            title = sheet.locator("h3").inner_text()
            body = sheet.inner_text()
            if mems:
                assert f"{mems} {sing if mems == 1 else plural}" in title, (locale, title)
            if files:
                assert f"{files} {doc if files == 1 else docs}" in title, (locale, title)
                expected_orig = orig if files == 1 else origs
                assert re.search(
                    r"(?<!\w)" + re.escape(expected_orig) + r"(?!\w)", body
                ), (locale, mems, files, body)
            sheet.locator("button").last.click()
            sheet.wait_for(state="hidden", timeout=3_000)
    app.page.evaluate("() => I18n.setLocale('en')")


def test_erasure_reconfirms_when_new_original_replaces_previewed_memory(
    app: AppHarness, data_dir: Path
) -> None:
    """R15 P1 #1: confirming 'Erase 1 memory' gets 409 and preserves a newly uploaded original with unchanged total."""
    import base64
    from typing import cast
    from urllib.parse import urlsplit

    import httpx
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration.test_research import SemanticEmbedder
    from therapy.data import DataSovereignty
    from therapy.knowledge.research import ResearchKB
    from therapy.server import app as server_app

    _reset_app_singletons()
    app.page.set_viewport_size({"width": 320, "height": 740})
    _stub_workspace(app, claims=1, conversations=0)
    data = DataSovereignty(data_dir)
    kb = ResearchKB(data_dir, embedder=SemanticEmbedder())
    node = data.model.add_user_statement("goal", "Study cobalt paints")
    assert node is not None
    raw = b"My cobalt planting worksheet."
    calls: list[tuple[str, int]] = []

    with TestClient(server_app.app) as client:
        def _route_graph(route: Route) -> None:
            req = route.request
            path = urlsplit(req.url).path
            resp = cast(
                httpx.Response,
                client.request(  # pyright: ignore[reportUnknownMemberType]
                    req.method, path, json=req.post_data_json if req.post_data else None
                ),
            )
            if req.method == "POST":
                calls.append((path, resp.status_code))
            route.fulfill(
                status=resp.status_code,
                content_type="application/json",
                body=resp.content,
            )

        app.page.route("**/api/graph**", _route_graph)
        _open_data_panel(app)
        app.page.select_option("#boundary-kind", "never_store")
        app.page.fill("#boundary-value", "cobalt")
        app.page.click("#boundary-form button[type='submit']")
        sheet = app.page.locator(".sheet[role='dialog']").first
        sheet.wait_for(state="visible", timeout=3_000)
        first_text = sheet.inner_text()
        assert "1 memory" in first_text
        assert "uploaded" not in first_text.lower()

        # Replace the previewed memory with a newly uploaded original keeping total == 1.
        assert data.model.delete_node(node)
        kb.ingest_bytes(raw, "worksheet.txt", "text/plain")
        sheet.locator("button.danger-hard, button.opt").first.click()
        app.page.wait_for_function(
            "() => Boolean(document.querySelector('.sheet[role=dialog] h3')?.textContent.includes('uploaded'))",
            timeout=5_000,
        )
        assert calls[-1] == ("/api/graph/boundaries", 409)
        export_resp = cast(
            httpx.Response,
            client.get("/api/data/export"),  # pyright: ignore[reportUnknownMemberType]
        )
        exported_files = cast(list[dict[str, object]], export_resp.json()["files"])
        assert any(
            base64.b64decode(str(f["content_base64"])) == raw for f in exported_files
        )


def test_erasure_reconfirms_when_restore_reuses_previewed_document_id_at_320px(
    app: AppHarness, data_dir: Path, tmp_path: Path
) -> None:
    """R16 P1 #2: restoring a backup that reuses ID 1 returns 409 via approval_token and keeps the restored file."""
    import base64
    import json
    from typing import cast
    from urllib.parse import urlsplit

    import httpx
    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration.test_research import SemanticEmbedder
    from therapy.data import DataSovereignty
    from therapy.knowledge.research import ResearchKB
    from therapy.server import app as server_app

    _reset_app_singletons()
    app.page.set_viewport_size({"width": 320, "height": 740})
    _stub_workspace(app, claims=0, conversations=0)
    kb = ResearchKB(data_dir, embedder=SemanticEmbedder())
    kb.ingest_bytes(b"Cobalt conventions", "notes.txt", "text/plain")
    replacement = b"Cobalt draft written on another installation"
    other = tmp_path / "other-installation"
    other.mkdir()
    ResearchKB(other, embedder=SemanticEmbedder()).ingest_bytes(
        replacement, "draft.txt", "text/plain"
    )
    backup = DataSovereignty(other).export_snapshot()
    calls: list[tuple[str, dict[str, object] | None, int]] = []

    with TestClient(server_app.app) as client:
        def _route_graph(route: Route) -> None:
            req = route.request
            path = urlsplit(req.url).path
            payload = (
                cast(dict[str, object], req.post_data_json) if req.post_data else None
            )
            resp = cast(
                httpx.Response,
                client.request(  # pyright: ignore[reportUnknownMemberType]
                    req.method, path, json=payload
                ),
            )
            if req.method == "POST":
                calls.append((path, payload, resp.status_code))
            route.fulfill(
                status=resp.status_code,
                content_type="application/json",
                body=resp.content,
            )

        app.page.route("**/api/graph**", _route_graph)
        _open_data_panel(app)
        app.page.select_option("#boundary-kind", "never_store")
        app.page.fill("#boundary-value", "cobalt")
        app.page.click("#boundary-form button[type='submit']")
        sheet = app.page.locator(".sheet[role='dialog']").first
        sheet.wait_for(state="visible", timeout=3_000)
        first_dialog = sheet.inner_text()
        assert "1 uploaded document" in sheet.locator("h3").inner_text()
        assert "notes.txt" in first_dialog
        assert "Matching items changed" not in first_dialog

        restored = cast(
            httpx.Response,
            client.post(  # pyright: ignore[reportUnknownMemberType]
                "/api/data/restore",
                files={
                    "file": (
                        "backup.json",
                        json.dumps(backup).encode("utf-8"),
                        "application/json",
                    )
                },
            ),
        )
        assert restored.status_code == 200, restored.text
        with app.page.expect_response(
            lambda r: r.url.endswith("/api/graph/boundaries") and r.request.method == "POST"
        ):
            sheet.locator("button.danger-hard, button.opt").first.click()
        app.page.wait_for_function(
            "() => Boolean(document.querySelector('.sheet[role=dialog]')?.innerText.includes('draft.txt'))",
            timeout=5_000,
        )
        second_dialog = sheet.inner_text()
        assert first_dialog != second_dialog
        assert "Matching items changed" in second_dialog
        assert "draft.txt" in second_dialog
        assert calls[-1][0] == "/api/graph/boundaries"
        assert calls[-1][2] == 409
        assert calls[-1][1] is not None
        assert "expected_approval_token" in calls[-1][1]
        export_resp = cast(
            httpx.Response,
            client.get("/api/data/export"),  # pyright: ignore[reportUnknownMemberType]
        )
        exported_files = cast(list[dict[str, object]], export_resp.json()["files"])
        assert any(
            base64.b64decode(str(f["content_base64"])) == replacement
            for f in exported_files
        )


@pytest.mark.parametrize(
    ("width", "locale", "failure", "message"),
    [
        (320, "en", 404, "This paragraph changed"),
        (414, "es", 409, "El párrafo cambió"),
        (320, "pt", 422, "limite de privacidade"),
        (414, "en", 503, "Could not save"),
        (320, "en", 200, "Source updated"),
    ],
)
def test_research_edit_reports_failures_and_keeps_the_draft(
    app: AppHarness, width: int, locale: str, failure: int, message: str
) -> None:
    from playwright.sync_api import expect

    page = app.page
    page.set_viewport_size({"width": width, "height": 740})
    page.evaluate("(locale) => I18n.setLocale(locale)", locale)
    page.evaluate("""() => {
        window.__researchRejections = [];
        addEventListener('unhandledrejection', ev => window.__researchRejections.push(String(ev.reason)));
    }""")
    _stub_workspace(app)
    source = {"id": 1, "title": "Garden worksheet", "format": "html", "status": "indexed"}
    app.api["/api/research"] = {"documents": [source]}
    app.api["/api/research/1"] = {"document": {
        "id": 1, "source_title": source["title"], "source_ref": "ref", "edit_token": "tok-1",
        "filename": "notes.html", "blocks": [{"anchor": "p1", "text": "Original text."}],
    }}
    bodies: list[object] = []

    def patch_block(route: Route) -> None:
        bodies.append(route.request.post_data_json)
        if failure in (404, 409):
            app.api["/api/research/1"] = {"document": {
                "id": 1, "source_title": source["title"], "source_ref": "ref", "edit_token": "tok-1",
                "filename": "notes.html", "blocks": [] if failure == 404 else [
                    {"anchor": "p1", "text": "Latest text."}
                ],
            }}
        status = 409 if len(bodies) > 1 else failure
        route.fulfill(status=status, json={"detail": "Test PATCH response"})

    def list_research(route: Route) -> None:
        if bodies and failure == 200:
            route.fulfill(status=503, json={"detail": "List unavailable"})
        else:
            route.fallback()

    page.route("**/api/research", list_research)
    page.route("**/api/research/1/blocks/p1", patch_block)
    _open_data_panel(app)
    page.locator("#research-documents button").first.click()
    page.locator("#model-detail-body article button").first.click()
    sheet = page.locator(".sheet[role=dialog]")
    field = sheet.locator("[data-sheet-input]")
    expect(field).to_have_value("Original text.")
    field.fill("Kept draft.")
    sheet.locator('[data-id="save"]').click()
    expect(sheet).to_be_hidden()
    toast = page.locator(".toast.show")
    expect(toast).to_contain_text(message)
    assert bodies == [
        {"text": "Kept draft.", "expected_text": "Original text.", "expected_document_token": "tok-1"}
    ]
    assert toast.evaluate("""el => {
        const box = el.getBoundingClientRect();
        return box.left >= 0 && box.right <= innerWidth &&
          [...el.children].every(child => {
            const rect = child.getBoundingClientRect();
            return rect.left >= box.left && rect.right <= box.right;
          });
    }""")
    toast.get_by_role("button").click()
    if failure == 200:
        expect(toast).to_contain_text("This paragraph changed")
        assert bodies == [
            {"text": "Kept draft.", "expected_text": "Original text.", "expected_document_token": "tok-1"},
            {"text": "Original text.", "expected_text": "Kept draft.", "expected_document_token": "tok-1"},
        ]
    else:
        expect(field).to_have_value("Kept draft.")
    assert page.evaluate("() => window.__researchRejections") == []


@pytest.mark.parametrize("width", [320, 414, 1024])
def test_research_editor_and_delete_refuse_a_document_replaced_by_restore(
    app: AppHarness, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    """R23 P1 #2: Save, Undo and deferred Delete never land on a document a restore put in its place.

    A Delete of the copy the owner is looking at still goes through, from the list, the disk and the export.
    """
    import base64
    import json
    from typing import cast
    from urllib.parse import urlsplit

    import httpx
    from fastapi.testclient import TestClient
    from playwright.sync_api import expect

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration.test_research import SemanticEmbedder
    from therapy.data import DataSovereignty
    from therapy.knowledge.research import ResearchKB
    from therapy.server import app as server_app

    page = app.page
    page.set_viewport_size({"width": width, "height": 740})
    _reset_app_singletons()
    _stub_workspace(app)
    kb = ResearchKB(data_dir, embedder=SemanticEmbedder())
    monkeypatch.setattr(server_app, "_research", lambda: kb)
    doc_id = int(kb.ingest_bytes(
        b"<p>Daily routine.</p><p>August notes.</p>", "august.html", "text/html"
    )["document_id"])
    august = DataSovereignty(data_dir).export_snapshot()
    other = tmp_path / "december-installation"
    other.mkdir()
    ResearchKB(other, embedder=SemanticEmbedder()).ingest_bytes(
        b"<p>Daily routine.</p><p>December notes.</p>", "december.html", "text/html"
    )
    december = DataSovereignty(other).export_snapshot()
    writes: list[tuple[str, str, object, int]] = []

    with TestClient(server_app.app) as client:
        def restore(snapshot: dict[str, object]) -> None:
            response = cast(httpx.Response, client.post(  # pyright: ignore[reportUnknownMemberType]
                "/api/data/restore",
                files={"file": ("backup.json", json.dumps(snapshot).encode("utf-8"), "application/json")},
            ))
            assert response.status_code == 200, response.text

        def stored() -> list[str]:
            response = cast(httpx.Response, client.get(f"/api/research/{doc_id}"))  # pyright: ignore[reportUnknownMemberType]
            blocks = cast(list[dict[str, object]], response.json()["document"]["blocks"])
            return [str(block["text"]) for block in blocks]

        def forward(route: Route) -> None:
            request = route.request
            parts = urlsplit(request.url)
            target = parts.path + (f"?{parts.query}" if parts.query else "")
            payload = cast(object, request.post_data_json) if request.post_data else None
            response = cast(httpx.Response, client.request(  # pyright: ignore[reportUnknownMemberType]
                request.method, target, json=payload
            ))
            if request.method in {"PATCH", "DELETE"}:
                writes.append((request.method, target, payload, response.status_code))
            route.fulfill(status=response.status_code, content_type="application/json", body=response.content)

        page.route("**/api/research**", forward)
        _open_data_panel(app)
        sheet = page.locator(".sheet[role=dialog]")
        field = sheet.locator("[data-sheet-input]")
        toast = page.locator(".toast.show")

        def open_editor() -> None:
            page.locator("#research-documents article button").first.click()
            page.locator("#model-detail-body article button").first.click()
            expect(sheet).to_be_visible()

        open_editor()
        expect(field).to_have_value("Daily routine.")
        field.fill("August appointment at nine.")
        restore(december)
        sheet.locator('[data-id="save"]').click()
        expect(toast).to_contain_text("This paragraph changed")
        method, _target, body, status = writes[-1]
        assert (method, status) == ("PATCH", 409)
        assert cast(dict[str, object], body)["expected_document_token"]
        assert stored() == ["Daily routine.", "December notes."]
        toast.get_by_role("button").click()
        expect(field).to_have_value("August appointment at nine.")
        assert field.evaluate("el => el.readOnly")
        sheet.locator('[data-id="save"]').click()
        expect(sheet).to_be_hidden()
        assert len(writes) == 1
        expect(page.locator(".research-edit-drafts")).to_contain_text("august.html")
        open_editor()
        expect(field).to_have_value("Daily routine.")
        sheet.locator("button.ghost").click()
        expect(sheet).to_be_hidden()

        restore(august)
        page.evaluate("() => loadResearchDocuments()")
        open_editor()
        field.fill("Breakfast at nine.")
        sheet.locator('[data-id="save"]').click()
        expect(toast).to_contain_text("Source updated")
        saved = writes[-1]
        assert (saved[0], saved[3]) == ("PATCH", 200)
        toast.get_by_role("button").focus()
        restore(august)
        toast.get_by_role("button").click()
        expect(page.locator(".toast.show")).to_contain_text("latest text was kept")
        undo = writes[-1]
        assert (undo[0], undo[3]) == ("PATCH", 409)
        assert cast(dict[str, object], undo[2])["expected_document_token"] == cast(
            dict[str, object], saved[2]
        )["expected_document_token"]
        assert stored() == ["Daily routine.", "August notes."]

        page.evaluate("() => Toast.dismiss()")
        page.evaluate("() => loadResearchDocuments()")
        page.locator("#research-documents article button").nth(2).click()
        sheet.locator('[data-id="confirm"]').click()
        expect(page.locator(".toast.show")).to_contain_text("Change pending")
        restore(august)
        expect(page.locator(".toast.show")).to_contain_text("Nothing was deleted", timeout=10_000)
        deleted = writes[-1]
        assert deleted[0] == "DELETE"
        assert "expected_document_token=" in deleted[1]
        assert deleted[3] == 409
        assert stored() == ["Daily routine.", "August notes."]
        assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")

        page.evaluate("() => Toast.dismiss()")
        page.evaluate("() => loadResearchDocuments()")
        current = cast(httpx.Response, client.get(f"/api/research/{doc_id}"))  # pyright: ignore[reportUnknownMemberType]
        stored_copy = data_dir / str(current.json()["document"]["artifact_path"])
        assert stored_copy.is_file()
        page.locator("#research-documents article button").nth(2).click()
        sheet.locator('[data-id="confirm"]').click()
        expect(page.locator(".toast.show")).to_contain_text("Change pending")
        expect(page.locator("#research-documents article")).to_have_count(0, timeout=10_000)
        removed = writes[-1]
        assert (removed[0], removed[3]) == ("DELETE", 200)
        assert "expected_document_token=" in removed[1]
        gone = cast(httpx.Response, client.get(f"/api/research/{doc_id}"))  # pyright: ignore[reportUnknownMemberType]
        assert gone.status_code == 404
        assert not stored_copy.exists()
        exported = cast(httpx.Response, client.get("/api/data/export"))  # pyright: ignore[reportUnknownMemberType]
        files = cast(list[dict[str, object]], exported.json()["files"])
        assert not any(b"August notes." in base64.b64decode(str(item["content_base64"])) for item in files)


@pytest.mark.parametrize("width", [320, 375, 414, 1024])
def test_a_draft_named_for_a_long_filename_stays_inside_its_button(app: AppHarness, width: int) -> None:
    """R24 P2 #5, R25 P2 #5: a 64-character hexadecimal PDF name wraps inside the detail heading and the
    recovery button, and the draft opens.

    An upload's title is its filename stem, so the heading carries the same unbroken name.
    """
    from playwright.sync_api import expect

    page = app.page
    page.set_viewport_size({"width": width, "height": 780})
    stem = "4936d1bed83f469ea48ce891fd9eb085b39a345aaddf4c05b18631ac67d88a2e"
    name = f"{stem}.pdf"
    text = "Please move the appointment to Thursday."
    _stub_workspace(app)
    row: dict[str, object] = {
        "id": 1, "title": stem, "format": "pdf", "status": "indexed", "edit_token": "first",
    }
    doc: dict[str, object] = {
        "id": 1, "filename": name, "source_title": stem, "source_ref": "ref",
        "edit_token": "first", "blocks": [{"anchor": "p1", "text": "Original."}],
    }
    app.api["/api/research"] = {"documents": [row]}
    app.api["/api/research/1"] = {"document": doc}

    def replace(route: Route) -> None:
        row["edit_token"] = "second"
        doc.update(filename="december.pdf", edit_token="second")
        route.fulfill(status=409, json={"detail": "Research document changed or was replaced"})

    page.route("**/api/research/1/blocks/p1", replace)
    _open_data_panel(app)
    page.locator("#research-documents article button").first.click()
    heading = page.locator("#model-detail-title")
    expect(heading).to_have_text(stem)
    fit = heading.evaluate("""(el) => {
        const dialog = el.closest('#model-detail');
        const box = dialog.getBoundingClientRect();
        const own = el.getBoundingClientRect();
        const range = document.createRange();
        range.selectNodeContents(el);
        const fragments = [...range.getClientRects()].filter((rect) => rect.width > 0);
        return {
            fragments: fragments.length,
            textInHeading: fragments.every((rect) => rect.left >= own.left - 0.5 && rect.right <= own.right + 0.5),
            textInDialog: fragments.every((rect) => rect.left >= box.left - 0.5 && rect.right <= box.right + 0.5),
            headingInDialog: own.left >= box.left - 0.5 && own.right <= box.right + 0.5,
            dialogScrolls: dialog.scrollWidth > dialog.clientWidth + 1,
        };
    }""")
    assert fit["fragments"] > 0, fit
    assert (fit["textInHeading"], fit["textInDialog"], fit["headingInDialog"], fit["dialogScrolls"]) == (
        True, True, True, False
    ), fit
    page.locator("#model-detail-body article button").first.click()
    sheet = page.locator(".sheet[role=dialog]")
    field = sheet.locator("[data-sheet-input]")
    field.fill(text)
    sheet.locator('[data-id="save"]').click()
    expect(page.locator(".toast.show")).to_contain_text("This paragraph changed")
    page.evaluate("() => Toast.dismiss()")
    button = page.locator(".research-edit-drafts button")
    expect(button).to_contain_text(name)
    bounds = button.evaluate("""(el) => {
        const box = el.getBoundingClientRect();
        const row = el.closest('.research-edit-drafts').getBoundingClientRect();
        const range = document.createRange();
        range.selectNodeContents(el);
        const fragments = [...range.getClientRects()].filter((rect) => rect.width > 0);
        return {
            text: el.textContent,
            fragments: fragments.length,
            textInside: fragments.every((rect) => rect.left >= box.left - 0.5 && rect.right <= box.right + 0.5
                && rect.top >= box.top - 0.5 && rect.bottom <= box.bottom + 0.5),
            buttonInside: box.left >= row.left - 0.5 && box.right <= row.right + 0.5,
            pageFits: document.documentElement.scrollWidth <= innerWidth,
        };
    }""")
    assert name in bounds["text"], bounds
    assert bounds["fragments"] > 0, bounds
    assert (bounds["textInside"], bounds["buttonInside"], bounds["pageFits"]) == (True, True, True), bounds
    button.click()
    expect(field).to_have_value(text)
    assert field.evaluate("(el) => el.readOnly")
    assert field.evaluate(
        "(el) => { el.focus(); el.select(); return el.value.slice(el.selectionStart, el.selectionEnd); }"
    ) == text


def test_never_store_preview_says_html_files_are_checked_against_all_their_text(app: AppHarness) -> None:
    """R25: erasing a word that an HTML original holds says hidden text counts, in each language, at 320 px."""
    app.page.set_viewport_size({"width": 320, "height": 740})
    _stub_workspace(app)
    _open_data_panel(app)
    notes = {
        "en": "HTML files are checked against all of their text, including hidden text.",
        "es": "Los archivos HTML se revisan con todo su texto, incluido el texto oculto.",
        "pt": "Arquivos HTML são verificados em todo o seu texto, incluindo texto oculto.",
    }
    sheet = app.page.locator(".sheet[role='dialog']").first
    app.page.select_option("#boundary-kind", "never_store")
    app.page.fill("#boundary-value", "cobalt")
    for locale, note in notes.items():
        app.page.evaluate("(l) => I18n.setLocale(l)", locale)
        for html_documents in (1, 0):
            app.api["/api/graph/boundaries/preview"] = {
                "preview": {
                    "kind": "never_store",
                    "value": "cobalt",
                    "total": 1,
                    "research_documents": 1,
                    "research_document_ids": [1],
                    "html_documents": html_documents,
                    "sample_statements": ["notes.html"],
                }
            }
            app.page.click("#boundary-form button[type='submit']")
            sheet.wait_for(state="visible", timeout=3_000)
            body = sheet.inner_text()
            assert (note in body) == bool(html_documents), (locale, html_documents, body)
            overflow = app.page.evaluate(
                """() => {
                    const dialog = document.querySelector(".sheet[role='dialog']");
                    const rect = dialog.getBoundingClientRect();
                    const kids = [...dialog.querySelectorAll("button, p, h2, h3, li")];
                    const out = kids.filter((el) => {
                        const r = el.getBoundingClientRect();
                        return r.width > 0 && (r.right > rect.right + 1 || r.left < rect.left - 1);
                    }).length;
                    return { dialogOverflow: rect.right > window.innerWidth + 1 || rect.left < -1, childOverflow: out };
                }"""
            )
            assert overflow == {"dialogOverflow": False, "childOverflow": 0}, (locale, html_documents)
            sheet.locator("button").last.click()
            sheet.wait_for(state="hidden", timeout=3_000)
    app.page.evaluate("() => I18n.setLocale('en')")


def test_a_utf8_bom_html_upload_shows_one_editable_paragraph(
    app: AppHarness, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R25 P2 #7: a byte order mark before the markup adds no card and does not move the paragraph's anchor."""
    from typing import cast
    from urllib.parse import urlsplit

    from fastapi.testclient import TestClient
    from playwright.sync_api import expect

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.suites.integration.test_research import SemanticEmbedder
    from tests.utils.type_contracts import HttpTestClient
    from therapy.knowledge.research import ResearchKB
    from therapy.server import app as server_app

    page = app.page
    page.set_viewport_size({"width": 320, "height": 740})
    _reset_app_singletons()
    _stub_workspace(app)
    kb = ResearchKB(data_dir, embedder=SemanticEmbedder())
    monkeypatch.setattr(server_app, "_research", lambda: kb)
    client = cast(HttpTestClient, TestClient(server_app.app))
    upload = client.post(
        "/api/research/ingest",
        files={"file": ("notes.html", b"\xef\xbb\xbf<!doctype html><p>Garden worksheet.</p>", "text/html")},
    )
    assert upload.status_code == 200, upload.text

    def read(route: Route) -> None:
        response = client.get(urlsplit(route.request.url).path)
        route.fulfill(status=response.status_code, content_type="application/json", body=response.content)

    page.route("**/api/research**", read)
    _open_data_panel(app)
    page.locator("#research-documents article button").first.click()
    cards = page.locator("#model-detail-body article")
    expect(cards.first).to_be_visible()
    assert cards.count() == 1
    assert cards.locator("strong").all_text_contents() == ["section-document-block-1"]
    assert cards.locator("p").all_text_contents() == ["Garden worksheet."]


@pytest.mark.parametrize("token", [None, "", "tok-1"])
def test_research_delete_sends_a_token_only_when_the_list_row_has_one(app: AppHarness, token: str | None) -> None:
    """R25: a list row without an edit token deletes with no token parameter, which the server answers
    with 409 or 404; an empty parameter would be refused as invalid instead."""
    from urllib.parse import parse_qs, urlsplit

    from playwright.sync_api import expect

    page = app.page
    page.set_viewport_size({"width": 320, "height": 740})
    page.evaluate("""() => {
        window.__researchRejections = [];
        addEventListener('unhandledrejection', ev => window.__researchRejections.push(String(ev.reason)));
    }""")
    _stub_workspace(app)
    row: dict[str, object] = {"id": 1, "title": "Garden worksheet", "format": "html", "status": "indexed"}
    if token is not None:
        row["edit_token"] = token
    app.api["/api/research"] = {"documents": [row]}
    deletes: list[str] = []

    def delete(route: Route) -> None:
        if route.request.method != "DELETE":
            route.fallback()
            return
        deletes.append(route.request.url)
        route.fulfill(status=409, json={"detail": "Research document changed or was replaced"})

    page.route("**/api/research/1**", delete)
    _open_data_panel(app)
    page.locator("#research-documents article button").nth(2).click()
    page.locator(".sheet[role=dialog] [data-id='confirm']").click()
    toast = page.locator(".toast.show")
    expect(toast).to_contain_text("Change pending")
    expect(toast).to_contain_text("Nothing was deleted", timeout=10_000)
    assert len(deletes) == 1, deletes
    sent = urlsplit(deletes[0])
    assert sent.path == "/api/research/1"
    assert parse_qs(sent.query, keep_blank_values=True) == (
        {"expected_document_token": ["tok-1"]} if token else {}
    ), deletes
    assert page.evaluate("() => window.__researchRejections") == []


@pytest.mark.parametrize("width", [320, 1024])
@pytest.mark.parametrize("destructive", [False, True], ids=["unverified-only", "mixed"])
def test_never_store_names_unverified_originals_before_saving(
    app: AppHarness, width: int, destructive: bool
) -> None:
    app.page.set_viewport_size({"width": width, "height": 740})
    _stub_workspace(app, claims=1, conversations=1)
    filenames = ["garden.html", "reading-" + "Fern" * 40 + ".html"]
    app.api["/api/graph/boundaries/preview"] = {
        "preview": {
            "total": int(destructive),
            "research_documents": int(destructive),
            "sample_statements": ["confirmed.html"] if destructive else [],
            "unverified_research_documents": 2,
            "unverified_research_filenames": filenames,
            "approval_token": "current-preview",
        },
    }
    app.api["/api/graph/boundaries"] = {"created": True, "boundaries": [{"kind": "never_store", "value": "Cobalt"}]}
    _open_data_panel(app)
    app.page.select_option("#boundary-kind", "never_store")
    app.page.fill("#boundary-value", "Cobalt")
    app.page.click("#boundary-form button[type='submit']")

    sheet = app.page.locator(".sheet[role='dialog']").first
    subtitle = sheet.locator(".sub")
    subtitle.wait_for(state="visible")
    text = subtitle.inner_text()
    assert all(f"• {filename}" in text for filename in filenames)
    assert "metadata" in text
    assert "Review these files manually" in text
    assert ("confirmed.html" in text) is destructive
    assert subtitle.evaluate(
        """(el) => {
            const dialog = el.closest('[role=dialog]').getBoundingClientRect();
            const range = document.createRange();
            range.selectNodeContents(el);
            return Array.from(range.getClientRects()).every(
                (line) => line.left >= dialog.left - 1 && line.right <= dialog.right + 1
            );
        }"""
    )
    label = "Erase and add limit" if destructive else "Save rule anyway"
    with app.page.expect_request(
        lambda request: request.method == "POST" and request.url.endswith("/api/graph/boundaries")
    ) as sent:
        sheet.get_by_role("button", name=label).click()
    from typing import cast

    raw_payload: object = sent.value.post_data_json
    assert isinstance(raw_payload, dict)
    payload = cast(dict[str, object], raw_payload)
    assert payload["expected_approval_token"] == "current-preview"
    assert payload["expected_unverified_research_documents"] == 2


@pytest.mark.parametrize("width", [320, 414])
@pytest.mark.parametrize(
    ("lang", "expected_snippet"),
    [
        ("en", "Memories you forgot after that backup may return"),
        ("es", "Los recuerdos que borraste después de esa copia pueden volver"),
        ("pt", "Memórias que você apagou depois desse backup podem voltar"),
    ],
)
def test_restore_confirmation_warns_forgotten_memories_may_return_at_mobile_widths(
    app: AppHarness, width: int, lang: str, expected_snippet: str
) -> None:
    """Decision 01: restore card & confirmation dialog explicitly warn forgotten memories may return."""
    app.page.set_viewport_size({"width": width, "height": 740})
    _stub_workspace(app, claims=1, conversations=1)
    app.page.evaluate(f"() => {{ localStorage.setItem('therapy.lang', '{lang}'); I18n.setLocale('{lang}'); }}")
    _open_data_panel(app)

    # Import card prose carries the warning before the user even taps Restore.
    import_prose = app.page.evaluate(
        """() => {
            const card = document.getElementById('data-restore').closest('.workspace-card');
            return [...card.querySelectorAll('p')].map((p) => (p.textContent || '').trim()).join(' ');
        }"""
    )
    assert expected_snippet in import_prose

    # Select a dummy JSON export and open the confirmation dialog.
    app.page.locator("#data-restore-file").set_input_files(
        {"name": "backup.json", "mimeType": "application/json", "buffer": b"{}"}
    )
    app.page.click("#data-restore")
    sheet = app.page.locator(".sheet[role='dialog']").first
    subtitle = sheet.locator(".sub")
    subtitle.wait_for(state="visible", timeout=3_000)
    subtitle_text = subtitle.inner_text()
    assert expected_snippet in subtitle_text
    # The word to type is in the person's language where the shell has one.
    assert app.page.evaluate("() => I18n.t('phraseRestore')").replace("phraseRestore", "RESTORE") in subtitle_text

    # Mobile containment at 320 and 414 px: every visible dialog child stays inside the dialog.
    overflow = app.page.evaluate(
        """() => {
            const dialog = document.querySelector(".sheet[role='dialog']");
            if (!dialog) return { missing: true };
            const rect = dialog.getBoundingClientRect();
            const kids = [...dialog.querySelectorAll("button, p, h2, h3, input, label")];
            const out = kids.filter((el) => {
                const r = el.getBoundingClientRect();
                return r.width > 0 && (r.right > rect.right + 1 || r.left < rect.left - 1);
            }).length;
            return {
                missing: false,
                dialogOverflow: rect.right > window.innerWidth + 1 || rect.left < -1,
                childOverflow: out,
            };
        }"""
    )
    assert overflow == {"missing": False, "dialogOverflow": False, "childOverflow": 0}


@pytest.mark.parametrize("width", [320, 414, 1200])
def test_explanation_only_cleanup_requires_confirmation(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 740})
    _stub_workspace(app, claims=2, conversations=1)
    cleanup = {"explanations": 3, "copies": 2, "schedules": 0}
    app.api["/api/graph/boundaries/preview"] = {
        "preview": {"total": 0, "approval_token": "token", "cleanup": cleanup}}
    app.api["/api/graph/boundaries"] = {"created": True}
    _open_data_panel(app)
    app.page.select_option("#boundary-kind", "never_store")
    app.page.fill("#boundary-value", "manager")
    app.page.click("#boundary-form button[type='submit']")
    sheet = app.page.locator(".sheet[role='dialog']").first
    sheet.wait_for(state="visible", timeout=3000)
    assert "3" in sheet.inner_text()
    assert "2" in sheet.inner_text()
    assert sheet.evaluate("el => el.scrollWidth <= el.clientWidth")
    with app.page.expect_request("**/api/graph/boundaries") as request:
        sheet.locator("button.danger-hard, button.opt").first.click()
    body = request.value.post_data_json
    assert body is not None
    assert body["expected_cleanup"] == cleanup
    app.page.locator(".toast.show").wait_for()
    assert not app.page.locator(".toast button:visible").count()
