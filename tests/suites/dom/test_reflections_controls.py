"""Browser DOM & mobile layout tests for Phase 1 proactive reflection controls."""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _stub_reflections(
    app: AppHarness,
    *,
    insights: list[dict[str, object]],
    muted_themes: list[dict[str, object]] | None = None,
    calls: list[tuple[str, str]] | None = None,
) -> None:
    def _graph(route: Route) -> None:
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    "nodes": [],
                    "edges": [],
                    "boundaries": [],
                    "muted_themes": muted_themes or [],
                    "pending_insights": insights,
                }
            ),
        )

    app.page.route("**/api/graph*", _graph)
    app.page.route(
        "**/api/proactivity*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {"channels": [], "messages": [], "digests": [], "jobs": [], "devices": 0}
            ),
        ),
    )
    app.page.route(
        "**/api/research*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({"documents": []}),
        ),
    )
    app.page.route(
        "**/api/sessions",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({"sessions": []}),
        ),
    )
    app.page.route(
        "**/api/insights/**",
        lambda route: (
            calls.append((route.request.method, route.request.url)) if calls is not None else None,
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "session_id": "discuss-session-1",
                        "opening_turn": {
                            "id": 99,
                            "role": "assistant",
                            "text": 'You said "I want my weekends back." What do you notice?',
                        },
                        "insight": {"id": "i1", "state": "shown"},
                        "state": "snoozed",
                    }
                ),
            ),
        )[1],
    )


def test_reflections_tab_lists_snoozed_with_wake_date_and_fits_320px_container(
    app: AppHarness,
) -> None:
    app.page.set_viewport_size({"width": 320, "height": 740})
    _stub_reflections(
        app,
        insights=[
            {
                "id": "unoffered-queued",
                "claim_kind": "node",
                "claim_id": 1,
                "statement_snapshot": "Should stay hidden until offered",
                "rendered_text": "Should stay hidden until offered",
                "state": "queued",
                "delivered_at": None,
                "snoozed_until": None,
                "quotes": [],
            },
            {
                "id": "snoozed-1",
                "claim_kind": "node",
                "claim_id": 2,
                "statement_snapshot": "User struggles to decline weekend work shifts",
                "rendered_text": 'Last week you said "I couldn\'t say no to the weekend shift."',
                "state": "snoozed",
                "delivered_at": "2026-12-23T12:00:00+00:00",
                "snoozed_until": "2026-12-30T12:00:00+00:00",
                "quotes": ["I couldn't say no to the weekend shift."],
            },
        ],
        muted_themes=[
            {
                "claim_kind": "node",
                "claim_id": 7,
                "statement": "Work stress",
                "quotes": ["I want my weekends back."],
            }
        ],
    )
    app.page.locator("#more").click()
    app.page.locator("[data-option='memory'], .sheet.show button:has-text('Memor')").first.click()
    app.page.locator("#memory-tab-outreach").click()
    expect(app.page.locator("#memory-tab-outreach")).to_have_text("Reflections")
    cards = app.page.locator("#pending-insights .reflection-card")
    expect(cards).to_have_count(1)
    expect(cards.first).to_contain_text("I couldn't say no to the weekend shift.")
    expect(cards.first).to_contain_text("Snoozed until")
    # Every one of the 4 controls must be visible, >=44px tall, and strictly inside its card at 320px!
    buttons = cards.first.locator(".reflection-controls button")
    expect(buttons).to_have_count(4)
    bounds_ok = app.page.evaluate(
        """() => {
            const card = document.querySelector('#pending-insights .reflection-card');
            const cr = card.getBoundingClientRect();
            const btns = [...card.querySelectorAll('.reflection-controls button')];
            return btns.every((b) => {
                const r = b.getBoundingClientRect();
                return r.height >= 44 && r.left >= cr.left - 1 && r.right <= cr.right + 1;
            });
        }"""
    )
    assert bounds_ok is True

    # Limits tab displays per-theme muted_themes with Remove button.
    app.page.locator("#memory-tab-data").click()
    expect(app.page.locator("#boundary-list .muted-theme-row")).to_have_count(1)
    expect(app.page.locator("#boundary-list .muted-theme-row")).to_contain_text(
        "I want my weekends back."
    )


def test_chat_bubble_with_attached_reflection_renders_four_controls_and_never_raise_confirms(
    app: AppHarness,
) -> None:
    calls: list[tuple[str, str]] = []
    _stub_reflections(app, insights=[], calls=calls)
    app.page.route(
        "**/api/sessions/sess-1*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    "session": {"id": "sess-1", "title": "Weekend shifts", "persona": "luna"},
                    "turns": [
                        {"id": 1, "role": "user", "text": "I took another shift.", "language": "en"},
                        {
                            "id": 2,
                            "role": "assistant",
                            "text": "That sounds heavy. Earlier you said you wanted your weekends back.",
                            "language": "en",
                            "reflection": {
                                "id": "ref-42",
                                "claim_kind": "node",
                                "claim_id": 5,
                                "state": "shown",
                                "statement_snapshot": "Weekend shift overload",
                                "rendered_text": 'You said "I want my weekends back."',
                                "quotes": ["I want my weekends back."],
                            },
                        },
                    ],
                    "voice_intakes": [],
                    "owner_generation": "gen1",
                    "publication_watermark": 2,
                    "cursor": "gen1.2.0",
                }
            ),
        ),
    )
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-open', { detail: { sessionId: 'sess-1' } }))"
    )
    strip = app.page.locator(".chat-reflection-strip[data-reflection-id='ref-42']")
    expect(strip).to_be_visible()
    expect(strip.locator("button")).to_have_count(4)
    # Clicking "Not now" calls /snooze and removes the strip.
    strip.locator("button[data-reflection-action='snooze']").click()
    expect(strip).to_have_count(0)
    assert any("/api/insights/ref-42/snooze" in url for _, url in calls)
