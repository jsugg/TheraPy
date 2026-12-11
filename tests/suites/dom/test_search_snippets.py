"""What a search result is allowed to put on screen, and for how long.

Two properties, both security-relevant, and both cheaper to test here than in a
browser journey.

**Conversation text is data, never markup.** Emphasising a match means putting
an element around text that a person and a language model wrote between them.
The obvious implementation — concatenating a `<mark>` into a string and
assigning `innerHTML` — executes whatever markup the conversation happens to
contain, every time that conversation appears in results.

**A matched line is a bigger exposure than a preview.** A preview is the last
thing said; a snippet is the most specific line in the conversation, which is
the point of it. This is a therapy app and the list is what someone glances at
in public, so snippets exist only while a query does, and clearing the query
takes them out of the DOM rather than hiding them — hidden-but-present is still
in the accessibility tree, still in select-all, and one stylesheet regression
from visible.

The server is moving to sending one string plus the ranges to mark in it, so
these drive the client with that shape. The ranges are UTF-16 offsets because
that is what `String.prototype.slice` indexes in, and the emoji test below is
the one that fails if anyone ever recomputes them in Python's code-point space.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

# One code point, two UTF-16 code units — every offset after it differs by one
# between Python and the browser. The match starts at code point 17 and at
# UTF-16 unit 18.
EMOJI_LINE = "🎸 Voltei a tocar guitarra ontem."
HOSTILE_LINE = "Comprei uma <img src=x onerror=alert(1)> guitarra nova."


def _session(session_id: str, **overrides: object) -> dict[str, object]:
    """One row of `/api/sessions`, with only the fields the list reads."""
    row: dict[str, object] = {
        "id": session_id,
        "started_at": "2026-07-19T10:00:00+00:00",
        "ended_at": "2026-07-19T10:30:00+00:00",
        "title": "Uma terça-feira tranquila",
        "preview": "Amanhã tento outra vez.",
        "turn_count": 5,
    }
    row.update(overrides)
    return row


def _snippet(
    text: str, ranges: list[list[int]], role: str = "user"
) -> dict[str, object]:
    return {"text": text, "ranges": ranges, "role": role}


def _open_list(app: AppHarness, sessions: list[dict[str, object]]) -> None:
    """Open the conversation list over a fixed `/api/sessions` response."""
    app.api["/api/sessions"] = {"sessions": sessions}
    app.page.locator("#history").click()
    expect(app.page.locator("#sessions-panel")).to_be_visible()
    expect(app.page.locator(".session-card").first).to_be_visible()


def _search(app: AppHarness, query: str) -> None:
    """Type a query and let the debounced content pass settle."""
    app.page.locator("#session-search").fill(query)


def test_a_match_is_marked_where_the_browser_slices_not_where_python_does(
    app: AppHarness,
) -> None:
    """A pin: a match is marked where the browser slices, not where Python does.

    Nothing raises when this is wrong. The mark opens one unit early, splits the
    surrogate pair of the emoji or the character before the word, and the row
    renders a replacement glyph beside a word cut short. Asserting on the marked
    text — not on the offsets — is what makes this a statement about what the
    reader sees.
    """
    _open_list(app, [_session("s1", snippet=_snippet(EMOJI_LINE, [[18, 26]]))])

    _search(app, "guitarra")

    expect(app.page.locator(".session-snippet mark")).to_have_text("guitarra")
    # The mark being right is half of it: the emoji before it must still be a
    # guitar, not the replacement glyph a split surrogate pair renders as. Pin
    # the whole line, then look at it — this is the exact symptom, on screen.
    snippet = app.page.locator(".session-snippet")
    assert EMOJI_LINE in (snippet.inner_text() or "").replace("\n", " "), (
        "the emoji or its surrounding text did not survive the marking intact"
    )
    app.screenshot("search-snippet-emoji-mark")


def test_every_match_in_the_line_is_marked(app: AppHarness) -> None:
    """A pin: every match in the line is marked, not just the first.

    Repeating the word you are dwelling on is how people talk, so a line with
    two occurrences is ordinary. Marking the first and leaving the second plain
    looks like the search missed it.
    """
    line = "Toquei guitarra, e a guitarra ajudou."
    _open_list(app, [_session("s1", snippet=_snippet(line, [[7, 15], [21, 29]]))])

    _search(app, "guitarra")

    expect(app.page.locator(".session-snippet mark")).to_have_count(2)


def test_the_whole_line_survives_around_the_marks(app: AppHarness) -> None:
    """A pin: the whole line survives around the marks.

    A snippet exists to show the sentence the word was said in. Rendering only
    the marks, or dropping the tail after the last one, would leave the row
    showing the search term back to whoever typed it.
    """
    line = "Toquei guitarra, e a guitarra ajudou."
    _open_list(app, [_session("s1", snippet=_snippet(line, [[7, 15], [21, 29]]))])

    _search(app, "guitarra")

    snippet = app.page.locator(".session-snippet")
    assert line in (snippet.inner_text() or "").replace("\n", " "), (
        "the line around the matches did not survive the marking"
    )


def test_markup_in_a_conversation_stays_text(app: AppHarness) -> None:
    """Conversation text is never interpreted, however it is emphasised.

    The mark has to be built as a node and filled with `textContent`. Any
    implementation that assembles a string and assigns it to `innerHTML` passes
    every other test in this file and fails this one.
    """
    _open_list(app, [_session("s1", snippet=_snippet(HOSTILE_LINE, [[41, 49]]))])

    _search(app, "guitarra")

    expect(app.page.locator(".session-snippet mark")).to_have_text("guitarra")
    assert app.page.locator("#session-list img").count() == 0, (
        "conversation text was parsed as markup"
    )
    assert "<img" in (app.page.locator(".session-snippet").inner_text() or ""), (
        "the markup was not shown literally"
    )


def test_a_snippet_exists_only_while_a_query_does(app: AppHarness) -> None:
    """At rest the list shows previews; a matched line is not a resting state."""
    _open_list(app, [_session("s1", snippet=_snippet(EMOJI_LINE, [[18, 26]]))])

    assert app.page.locator(".session-snippet").count() == 0, "a snippet before a query"

    _search(app, "guitarra")
    expect(app.page.locator(".session-snippet")).to_have_count(1)

    _search(app, "")

    expect(app.page.locator(".session-snippet")).to_have_count(0)


def test_clearing_the_query_removes_the_node_rather_than_hiding_it(
    app: AppHarness,
) -> None:
    """The inverse of the test above, and the one that catches the easy fix.

    Hiding the snippet with a class or `hidden` satisfies "not visible" and
    leaves the matched line in the accessibility tree, in select-all, and one
    stylesheet regression from being on screen again.
    """
    _open_list(app, [_session("s1", snippet=_snippet(EMOJI_LINE, [[18, 26]]))])
    _search(app, "guitarra")
    expect(app.page.locator(".session-snippet")).to_have_count(1)

    _search(app, "")

    assert (
        app.page.evaluate("() => document.querySelectorAll('.session-snippet').length")
        == 0
    ), "the node was hidden rather than removed"


def test_results_keep_the_order_the_server_ranked_them_in(app: AppHarness) -> None:
    """A pin: results keep the order the server ranked them in.

    Ranking the best match first is wasted if the client then groups by day and
    sorts newest-first inside each group. While a query is active the ranking is
    the order, and the date headings — useful for browsing — are noise.
    """
    _open_list(
        app,
        [
            _session(
                "best",
                started_at="2026-07-01T10:00:00+00:00",
                title="Sobre guitarras",
                snippet=_snippet("Guitarra, guitarra, só guitarra.", [[0, 8]]),
            ),
            _session(
                "newer",
                started_at="2026-07-19T10:00:00+00:00",
                title="Uma semana cheia",
                snippet=_snippet("…e a certa altura da guitarra, mas…", [[21, 29]]),
            ),
        ],
    )

    _search(app, "guitarra")

    expect(app.page.locator(".session-row")).to_have_count(2)
    ordered = app.page.evaluate(
        "() => [...document.querySelectorAll('.session-row')]"
        ".map((row) => row.dataset.sessionId)"
    )
    assert ordered == ["best", "newer"], "the ranking was re-sorted by date"
    assert app.page.locator("#session-list .session-group").count() == 0, (
        "date headings survived into a ranked result list"
    )
