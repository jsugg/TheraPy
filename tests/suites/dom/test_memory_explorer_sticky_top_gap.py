"""Regression tests for sticky bleed-through in the Memory workspace.

When scrolling down in `#model-workspace`, `.constellation-card` and
`.claim-group` pin at the top of the scroll viewport. Any vertical gap above
`.constellation-card` (such as scroll-container `padding-top` or a non-zero
top safe-area inset), any horizontal gutter gap beside `.constellation-card`
when `.filter-chips` extends full-bleed on phones, or any sub-pixel seam
between `.constellation-card` and `.claim-group` lets scrolled-past filter
chips (`Any status`, `Noticed`, `Proposed`) or scrolled memory cards show
through.

These tests render the real static client in both Chromium and WebKit across
phone and desktop widths, dark and light themes, and zero / non-zero top
safe-area insets, probing painted geometry directly via
`document.elementFromPoint`.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
from playwright.sync_api import Browser, sync_playwright

from tests.suites.dom.harness import AppHarness
from tests.utils import current_chrome

pytestmark = pytest.mark.dom

PHONE_WIDTHS = (320, 360, 390, 414)
ALL_WIDTHS = (*PHONE_WIDTHS, 1280)
SAFE_TOP_INSETS = (0, 44)


@pytest.fixture(scope="module", params=["chromium", "webkit"])
def dom_browser(request: pytest.FixtureRequest) -> Generator[Browser]:
    with sync_playwright() as play:
        if request.param == "chromium":
            browser = play.chromium.launch(
                executable_path=current_chrome.launch_options().get("executable_path"),
            )
            current_chrome.confirm(browser)
        else:
            if not Path(play.webkit.executable_path).is_file():
                pytest.skip("Playwright WebKit is not installed")
            browser = play.webkit.launch()
        try:
            yield browser
        finally:
            browser.close()


def _build_scrollable_graph() -> dict[str, object]:
    """Build enough claims across date groups to scroll well past the filter bar."""
    now = datetime.now(UTC)
    node_types = ("preference", "pattern", "goal", "value", "person")
    statuses = ("confirmed", "proposed", "observation")
    nodes: list[dict[str, object]] = []
    for idx in range(24):
        if idx < 8:
            seen = now - timedelta(hours=idx + 1)
        elif idx < 16:
            seen = now - timedelta(days=3, hours=idx)
        else:
            seen = now - timedelta(days=35 + idx)
        stamp = seen.strftime("%Y-%m-%dT%H:%M:%SZ")
        nodes.append(
            {
                "id": f"n{idx}",
                "statement": (
                    f"Memory claim {idx} tracking concrete explanations and "
                    "bug-routing accuracy across multi-line card layouts."
                ),
                "type": node_types[idx % len(node_types)],
                "status": statuses[idx % len(statuses)],
                "source": "distilled",
                "first_seen": stamp,
                "last_seen": stamp,
            }
        )
    edges: list[dict[str, object]] = [
        {
            "id": "e1",
            "statement": "Structured feedback reinforces calmer evening routines.",
            "src": "n0",
            "dst": "n1",
            "type": "influence",
            "status": "confirmed",
            "source": "distilled",
            "first_seen": (now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "last_seen": (now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    ]
    return {
        "nodes": nodes,
        "edges": edges,
        "boundaries": [],
        "pending_insights": [],
    }


def _open_populated_memory(app: AppHarness) -> None:
    app.api["/api/graph"] = _build_scrollable_graph()
    app.api["/api/research"] = {"documents": []}
    app.api["/api/proactivity"] = {"channels": []}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    app.api["/api/sessions"] = {"sessions": []}

    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.page.evaluate("() => window.MemorySurface.select('memories')")
    app.page.wait_for_selector("[data-memory-panel='memories']:not([hidden])")
    app.page.wait_for_function(
        "() => document.querySelectorAll('#model-nodes article.model-item').length >= 20"
        " && document.querySelectorAll('#model-nodes .claim-group').length >= 2"
        " && document.querySelectorAll('#graph-status-chips .filter-chip').length >= 3"
        " && document.querySelectorAll('#model-graph .graph-cluster').length >= 3",
    )


def _set_safe_top(app: AppHarness, safe_top: int) -> None:
    app.page.evaluate(
        """(px) => {
            if (px > 0) {
                document.documentElement.style.setProperty("--safe-t", `${px}px`);
            } else {
                document.documentElement.style.removeProperty("--safe-t");
            }
        }""",
        safe_top,
    )
    app.page.wait_for_timeout(80)


def _probe_sticky_geometry(app: AppHarness, width: int, safe_top: int) -> dict[str, Any]:
    """Measure sticky alignment, elementFromPoint hits, opacity, and containment."""
    return app.page.evaluate(
        """async ({ width, safeTop }) => {
            // The page measures the resized card on its next frame.
            await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
            const ws = document.getElementById("model-workspace");
            const panel = document.getElementById("memory-panel-memories");
            const header = ws.querySelector(".workspace-header");
            const headerTitle = header.querySelector("h2");
            const card = document.querySelector(".constellation-card");
            const graph = document.getElementById("model-graph");
            const hint = document.getElementById("graph-hint");
            const chips = document.getElementById("graph-status-chips");
            const groups = [...document.querySelectorAll("#model-nodes .claim-group")];
            const firstGroup = groups[0];

            const isPhone = width <= 520;
            const wsRect = ws.getBoundingClientRect();
            const panelRect = panel.getBoundingClientRect();

            // Measure scrollTop = 0 safe-area placement first.
            ws.scrollTop = 0;
            const headerTitleTopAtRest = headerTitle.getBoundingClientRect().top;

            const activeLeft = isPhone ? wsRect.left : panelRect.left;
            const activeRight = isPhone ? wsRect.left + ws.clientWidth : panelRect.right;
            const activeWidth = activeRight - activeLeft;
            const sampleXs = [
                Math.round(activeLeft + 4),
                Math.round(activeLeft + 10),
                Math.round(activeLeft + activeWidth * 0.25),
                Math.round(activeLeft + activeWidth * 0.5),
                Math.round(activeLeft + activeWidth * 0.75),
                Math.round(activeRight - 10),
                Math.round(activeRight - 4),
            ];

            const describeHit = (el) => {
                if (!el) return { tag: "NULL", id: "", cls: "", text: "" };
                return {
                    tag: el.tagName,
                    id: el.id || "",
                    cls: typeof el.className === "string" ? el.className : "",
                    text: (el.textContent || "").trim().slice(0, 40),
                };
            };

            const sweep = (yStart, yEnd, allowedCheck) => {
                const leaks = [];
                for (let y = Math.ceil(yStart); y <= Math.floor(yEnd); y += 1) {
                    for (const x of sampleXs) {
                        const hit = document.elementFromPoint(x, y);
                        if (!hit || !allowedCheck(hit)) {
                            leaks.push({ x, y, ...describeHit(hit) });
                            if (leaks.length >= 12) return leaks;
                        }
                    }
                }
                return leaks;
            };

            // Scroll 1: filter chips directly at the top edge behind the sticky explorer.
            const chipsAtRest = chips.getBoundingClientRect();
            const scrollChipsTop = Math.max(0, Math.round(chipsAtRest.top - wsRect.top - 1));
            ws.scrollTop = scrollChipsTop;
            const cardR1 = card.getBoundingClientRect();
            const graphR1 = graph.getBoundingClientRect();
            const chipsR1 = chips.getBoundingClientRect();
            const leaksChipsTop = sweep(
                wsRect.top + 1,
                cardR1.bottom - 1,
                (el) => card.contains(el),
            );
            const filterChipLeaks = [];
            for (let y = Math.ceil(wsRect.top) + 1; y <= Math.floor(cardR1.bottom) - 1; y += 1) {
                for (const x of sampleXs) {
                    const hit = document.elementFromPoint(x, y);
                    if (hit && chips.contains(hit)) {
                        filterChipLeaks.push({ x, y, ...describeHit(hit) });
                        if (filterChipLeaks.length >= 8) break;
                    }
                }
                if (filterChipLeaks.length >= 8) break;
            }

            // Scroll 2: filter chips behind the vertical middle of the constellation card.
            const scrollChipsMid = Math.max(
                0,
                Math.round(chipsAtRest.top - wsRect.top - Math.min(80, cardR1.height * 0.45)),
            );
            ws.scrollTop = scrollChipsMid;
            const cardR2 = card.getBoundingClientRect();
            const leaksChipsMid = sweep(
                wsRect.top + 1,
                cardR2.bottom - 1,
                (el) => card.contains(el),
            );

            // Scroll 3: memory list scrolled well past the first date group header.
            ws.scrollTop = 0;
            const groupAtRest = firstGroup.getBoundingClientRect();
            const scrollPastGroup = Math.round(groupAtRest.top - wsRect.top + 180);
            ws.scrollTop = scrollPastGroup;
            const cardR3 = card.getBoundingClientRect();
            const groupR3 = firstGroup.getBoundingClientRect();
            const groupRange = document.createRange();
            groupRange.selectNodeContents(firstGroup);
            const groupTextRect = groupRange.getBoundingClientRect();

            const leaksStickyStack = sweep(
                wsRect.top + 1,
                groupR3.bottom - 1,
                (el) => card.contains(el) || groups.some((g) => g.contains(el)),
            );

            // Opacity / theme verification.
            const bodyBg = getComputedStyle(document.body).backgroundColor;
            const cardBg = getComputedStyle(card).backgroundColor;
            const groupBg = getComputedStyle(firstGroup).backgroundColor;

            // Containment and horizontal overflow checks.
            const docOverflow =
                document.documentElement.scrollWidth - document.documentElement.clientWidth;
            const wsOverflow = ws.scrollWidth - ws.clientWidth;
            const hintR3 = hint.getBoundingClientRect();
            const graphR3 = graph.getBoundingClientRect();
            const cardChildrenContained = (
                graphR3.left >= cardR3.left - 0.5
                && graphR3.right <= cardR3.right + 0.5
                && hintR3.left >= cardR3.left - 0.5
                && hintR3.right <= cardR3.right + 0.5
                && graphR3.top >= cardR3.top - 0.5
                && hintR3.bottom <= cardR3.bottom + 0.5
            );
            const wsRightBound = wsRect.left + ws.clientWidth + 0.5;
            const wsLeftBound = wsRect.left - 0.5;
            const cardInWorkspace = cardR3.left >= wsLeftBound && cardR3.right <= wsRightBound;
            const groupInWorkspace = groupR3.left >= wsLeftBound && groupR3.right <= wsRightBound;
            const escapedItems = [...document.querySelectorAll("#model-nodes .model-item")]
                .slice(0, 8)
                .map((item) => {
                    const r = item.getBoundingClientRect();
                    return {
                        id: item.dataset.claimId || "",
                        left: r.left,
                        right: r.right,
                    };
                })
                .filter((r) => r.left < wsLeftBound || r.right > wsRightBound);

            return {
                width,
                safeTop,
                wsTop: wsRect.top,
                headerTitleTopAtRest,
                cardTopAtChipsTop: cardR1.top,
                cardGapAtChipsTop: cardR1.top - wsRect.top,
                graphTopAtChipsTop: graphR1.top,
                chipsTopAtChipsTop: chipsR1.top,
                chipsBottomAtChipsTop: chipsR1.bottom,
                leaksChipsTop,
                filterChipLeaks,
                cardGapAtChipsMid: cardR2.top - wsRect.top,
                leaksChipsMid,
                cardTopAtGroup: cardR3.top,
                cardBottomAtGroup: cardR3.bottom,
                groupTopAtGroup: groupR3.top,
                groupBottomAtGroup: groupR3.bottom,
                groupTextTop: groupTextRect.top,
                seamGap: groupR3.top - cardR3.bottom,
                seamOverlap: cardR3.bottom - groupR3.top,
                leaksStickyStack,
                bodyBg,
                cardBg,
                groupBg,
                docOverflow,
                wsOverflow,
                cardChildrenContained,
                cardInWorkspace,
                groupInWorkspace,
                escapedItems,
            };
        }""",
        {"width": width, "safeTop": safe_top},
    )


def _assert_clean_probe(report: dict[str, Any], *, label: str) -> None:
    ws_top = float(report["wsTop"])
    safe_top = int(report["safeTop"])

    assert abs(float(report["cardGapAtChipsTop"])) <= 0.5, (
        f"{label}: gap above sticky constellation card at chips scroll: {report}"
    )
    assert abs(float(report["cardGapAtChipsMid"])) <= 0.5, (
        f"{label}: gap above sticky constellation card at mid scroll: {report}"
    )
    assert abs(float(report["cardTopAtGroup"]) - ws_top) <= 0.5, (
        f"{label}: gap above sticky constellation card at list scroll: {report}"
    )

    if safe_top > 0:
        assert float(report["headerTitleTopAtRest"]) >= ws_top + safe_top - 0.5, (
            f"{label}: workspace header title did not clear safe-area top: {report}"
        )
        assert float(report["graphTopAtChipsTop"]) >= ws_top + safe_top - 0.5, (
            f"{label}: constellation SVG did not clear safe-area top while sticky: {report}"
        )

    assert not report["filterChipLeaks"], (
        f"{label}: filter chips showed through sticky explorer: {report['filterChipLeaks']}"
    )
    assert not report["leaksChipsTop"], (
        f"{label}: scrolled elements showed through above/behind sticky explorer "
        f"(chips at top): {report['leaksChipsTop']}"
    )
    assert not report["leaksChipsMid"], (
        f"{label}: scrolled elements showed through side gutters behind sticky explorer "
        f"(chips at middle): {report['leaksChipsMid']}"
    )

    assert float(report["seamGap"]) <= 0.5, (
        f"{label}: gap between constellation bottom and sticky claim-group header: {report}"
    )
    assert float(report["seamOverlap"]) <= 2.5, (
        f"{label}: claim-group tucked too far under constellation card: {report}"
    )
    assert float(report["groupTextTop"]) >= float(report["cardBottomAtGroup"]) - 0.5, (
        f"{label}: claim-group label text clipped behind constellation card: {report}"
    )
    assert not report["leaksStickyStack"], (
        f"{label}: scrolled content leaked across constellation + claim-group stack: "
        f"{report['leaksStickyStack']}"
    )

    assert report["cardBg"] == report["bodyBg"], (
        f"{label}: constellation card background {report['cardBg']!r} != body {report['bodyBg']!r}"
    )
    assert report["groupBg"] == report["bodyBg"], (
        f"{label}: claim-group background {report['groupBg']!r} != body {report['bodyBg']!r}"
    )
    assert "rgba(" not in str(report["cardBg"]) or str(report["cardBg"]).endswith(", 1)"), (
        f"{label}: constellation card background is translucent: {report['cardBg']!r}"
    )
    assert "rgba(" not in str(report["groupBg"]) or str(report["groupBg"]).endswith(", 1)"), (
        f"{label}: claim-group background is translucent: {report['groupBg']!r}"
    )

    assert int(report["docOverflow"]) <= 0, f"{label}: horizontal page overflow: {report}"
    assert int(report["wsOverflow"]) <= 0, f"{label}: horizontal workspace overflow: {report}"
    assert report["cardChildrenContained"], (
        f"{label}: constellation children escaped card bounds: {report}"
    )
    assert report["cardInWorkspace"], f"{label}: constellation card escaped workspace: {report}"
    assert report["groupInWorkspace"], f"{label}: claim-group escaped workspace: {report}"
    assert not report["escapedItems"], (
        f"{label}: memory cards escaped workspace bounds: {report['escapedItems']}"
    )


def test_sticky_explorer_has_no_top_gutter_or_seam_bleed_across_widths_and_safe_insets(
    app: AppHarness,
) -> None:
    _open_populated_memory(app)
    for width in ALL_WIDTHS:
        app.page.set_viewport_size({"width": width, "height": 844})
        for safe_top in SAFE_TOP_INSETS:
            _set_safe_top(app, safe_top)
            report = _probe_sticky_geometry(app, width, safe_top)
            _assert_clean_probe(report, label=f"dark width={width} safe_top={safe_top}")


@pytest.mark.parametrize("scheme", ["dark", "light"])
def test_sticky_explorer_is_opaque_and_flush_in_dark_and_light_themes(
    app: AppHarness,
    scheme: Literal["dark", "light"],
) -> None:
    app.page.emulate_media(color_scheme=scheme)
    _open_populated_memory(app)
    if scheme == "light":
        # Exercise a genuine light surface palette on top of prefers-color-scheme: light
        # so translucent or dark-hardcoded masks cannot hide against a dark ground.
        app.page.add_style_tag(
            # Doubled so it outranks the app's stylesheets, which load after <head>.
            content=":root:root { --ink-000: #f6f4ef; --ink-100: #ffffff; --bg: #f6f4ef; color-scheme: light; }"
        )
    for width in (390, 1280):
        app.page.set_viewport_size({"width": width, "height": 844})
        for safe_top in SAFE_TOP_INSETS:
            _set_safe_top(app, safe_top)
            report = _probe_sticky_geometry(app, width, safe_top)
            _assert_clean_probe(report, label=f"{scheme} width={width} safe_top={safe_top}")
            if scheme == "light":
                assert report["cardBg"] == "rgb(246, 244, 239)", report
                assert report["groupBg"] == "rgb(246, 244, 239)", report


def test_dynamic_safe_area_top_update_keeps_claim_group_seam_sealed(
    app: AppHarness,
) -> None:
    app.page.set_viewport_size({"width": 390, "height": 844})
    _open_populated_memory(app)

    _set_safe_top(app, 0)
    before = _probe_sticky_geometry(app, 390, 0)
    _assert_clean_probe(before, label="dynamic safe_top=0")

    # Simulate an Android/iOS standalone top inset appearing after initial layout.
    _set_safe_top(app, 44)
    during = _probe_sticky_geometry(app, 390, 44)
    _assert_clean_probe(during, label="dynamic safe_top=44")

    _set_safe_top(app, 0)
    after = _probe_sticky_geometry(app, 390, 0)
    _assert_clean_probe(after, label="dynamic safe_top=0 restored")
