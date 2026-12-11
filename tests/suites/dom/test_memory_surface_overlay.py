"""Opening Memory must cover the conversation, not float above it.

Owner report: "the visual representation of memories stay on top of everything"
— the open conversation showing through the memory surface (its title
"Rewriting the function", a "Hi!" turn). `setWorkspaceVisible` hid `#chat` and
the composer, but the session heading (`#session-title`) is a *sibling* of
`#chat`, not a child, so hiding the chat left the title behind and it bled
through the surface. The fix hides it with the rest of the conversation chrome
on `.memory-open`.

Reproduced first, against the real static app: put a titled session with turns
on screen, open Memory, then read what actually paints across the viewport with
`elementFromPoint`. Per §11a — visual-integrity assertions (nothing of the
conversation paints through the open surface), both polarities (closing memory
brings it all back), with a screenshot.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


# A graph with a handful of typed nodes so the constellation actually draws its
# stars — the "visual representation of memories" the owner is pointing at.
_GRAPH: dict[str, object] = {
    "nodes": [
        {
            "id": "n1",
            "node_type": "value",
            "statement": "honesty",
            "status": "confirmed",
        },
        {"id": "n2", "node_type": "value", "statement": "rest", "status": "proposed"},
        {
            "id": "n3",
            "node_type": "goal",
            "statement": "ship it",
            "status": "observation",
        },
        {"id": "n4", "node_type": "person", "statement": "Sam", "status": "confirmed"},
    ],
    "edges": [],
    "pending_insights": [],
    "boundaries": [],
}


def _open_memory_over_a_transcript(app: AppHarness) -> None:
    """Put two turns on screen the way a real conversation would, then open
    Memory over them — the exact sequence the owner's screenshot shows."""
    app.api["/api/graph"] = _GRAPH
    app.api["/api/sessions"] = {"sessions": []}
    app.api["/api/research"] = {"documents": []}
    app.api["/api/proactivity"] = {"channels": []}
    app.api["/api/proactivity/in-app"] = {"items": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}

    app.start_conversation()
    app.page.evaluate(
        """() => {
            // The conversation the owner had open: a titled session with turns.
            // The heading is a sibling of #chat, so hiding the chat does not
            // hide it — which is the bleed under test.
            const heading = document.getElementById("session-title");
            heading.textContent = "Rewriting the function";
            heading.hidden = false;
            addMessage("user", "Hi!", "en");
            addMessage("assistant", "Rewriting the function now.", "en");
        }"""
    )
    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.page.wait_for_function(
        "() => document.documentElement.classList.contains('memory-open')"
    )
    app.page.wait_for_function(
        "() => document.getElementById('model-workspace').hidden === false"
    )


def _paint_report(app: AppHarness) -> dict[str, object]:
    """What actually paints across the viewport once Memory is open.

    `elementFromPoint` returns the topmost painted element at a coordinate, so
    sweeping the viewport and asking whether any hit lands inside `#chat` is a
    direct read of the bleed-through the owner sees — independent of how the
    stacking got that way.
    """
    return app.page.evaluate(
        """() => {
            const chat = document.getElementById("chat");
            const heading = document.getElementById("session-title");
            const composer = document.getElementById("composer");
            const workspace = document.getElementById("model-workspace");
            const conversation = (el) =>
                el && (chat.contains(el) || heading.contains(el)
                    || composer.contains(el) || el === heading);
            const vw = window.innerWidth;
            const vh = window.innerHeight;
            const bleeds = [];
            for (let gy = 1; gy < 20; gy++) {
                for (let gx = 1; gx < 6; gx++) {
                    const x = Math.round((vw * gx) / 6);
                    const y = Math.round((vh * gy) / 20);
                    const top = document.elementFromPoint(x, y);
                    if (conversation(top)) {
                        bleeds.push({ x, y, id: top.id, tag: top.className || top.tagName });
                    }
                }
            }
            const shows = (el) => {
                const s = getComputedStyle(el);
                return s.display !== "none" && s.visibility !== "hidden"
                    && el.offsetParent !== null;
            };
            return {
                chatShows: shows(chat),
                headingShows: shows(heading),
                headingText: heading.textContent,
                composerShows: shows(composer),
                bleeds,
            };
        }"""
    )


def test_open_memory_hides_the_conversation_underneath(app: AppHarness) -> None:
    _open_memory_over_a_transcript(app)
    app.screenshot("bug4-memory-open-over-transcript")
    report = _paint_report(app)
    assert not report["bleeds"], (
        f"the conversation paints through the open memory surface: {report}"
    )
    assert not report["chatShows"], f"#chat still shows while memory is open: {report}"
    assert not report["headingShows"], (
        f"the session heading {report['headingText']!r} still shows while memory is "
        f"open — it is a sibling of #chat, so hiding the chat left it behind: {report}"
    )
    assert not report["composerShows"], (
        f"the composer still shows while memory is open: {report}"
    )


def test_closing_memory_brings_the_conversation_back(app: AppHarness) -> None:
    """The other polarity: hiding the chrome on `.memory-open` must not outlive
    the surface. Closing memory restores the heading, the chat and the composer —
    so the fix hides the conversation *while memory is up*, not for good."""
    _open_memory_over_a_transcript(app)
    app.page.evaluate("() => setWorkspaceVisible(false)")
    app.page.wait_for_function(
        "() => document.getElementById('model-workspace').hidden === true"
    )
    report = _paint_report(app)
    assert report["chatShows"], (
        f"#chat did not come back after closing memory: {report}"
    )
    assert report["headingShows"], (
        f"the session heading stayed hidden after closing memory: {report}"
    )
    assert report["composerShows"], (
        f"the composer did not come back after closing memory: {report}"
    )
