import base64
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import ORIGIN, AppHarness


@pytest.fixture(name="page", params=("chromium",))
def rendering_page(app: AppHarness) -> Page:
    app.api["/api/graph"] = {"nodes": [], "edges": []}
    app.api["/api/sessions"] = {"sessions": []}
    app.api["/api/research"] = {"documents": []}
    app.api["/api/proactivity"] = {"channels": []}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    return app.page


@pytest.fixture(name="e2e_server")
def static_origin() -> str:
    return ORIGIN.rstrip("/")


def _agent_turn(
    page: Page, e2e_server: str, text: str, *, finalize: bool
) -> None:
    """Seed the search response without starting a backend conversation."""
    session: dict[str, object] = {
        "id": "snippet-session",
        "started_at": "2026-07-19T10:00:00+00:00",
        "ended_at": "2026-07-19T10:30:00+00:00" if finalize else None,
        "title": "A conversation",
        "preview": text,
        "turn_count": 1,
    }

    def sessions(route: Route) -> None:
        payload = dict(session)
        if "?q=" in route.request.url:
            query = parse_qs(urlsplit(route.request.url).query)["q"][0]
            start = text.index(query)
            payload["snippet"] = {
                "text": text,
                "ranges": [[start, start + len(query)]],
                "role": "user",
            }
        route.fulfill(json={"sessions": [payload]})

    page.route(f"{e2e_server}/api/sessions*", sessions)


def test_composer_stays_sticky_at_viewport_bottom(page: Page, e2e_server: str) -> None:
    # The composer (buttons + text input) must stay pinned to the bottom, mirroring
    # the sticky header — field report: the footer scrolled away.
    page.goto(f"{e2e_server}/")
    composer = page.locator("#composer")
    expect(composer).to_be_visible()
    assert composer.evaluate("el => getComputedStyle(el).position") == "sticky"
    assert composer.evaluate("el => getComputedStyle(el).bottom") == "0px"


def _render_long_transcript(page: Page, turns: int = 30) -> None:
    """Put the shell in its conversation state and fill it past one viewport."""
    page.evaluate(
        """(count) => {
          document.documentElement.classList.add("conversation-active");
          document.getElementById("connect").hidden = true;
          document.getElementById("controls").hidden = false;
          const turns = Array.from({length: count}, (_, index) => ({
            role: index % 2 ? "assistant" : "user",
            text: `Turn ${index}. ` + "Uma frase longa para encher o ecra. ".repeat(3),
            language: "pt",
          }));
          window.renderHistoryOnce("rendered-session", turns, true);
        }""",
        turns,
    )


def test_transcript_is_the_scroll_container_and_the_page_is_not(
    page: Page, e2e_server: str
) -> None:
    """A long transcript scrolls inside #chat; the document must not scroll.

    Field report: the chat could not be scrolled on a phone. `#chat` declares
    `flex:1; overflow-y:auto`, but no ancestor carried a *definite* height
    (`body`/`.app-shell` used `min-height:100dvh`), so the shell grew past the
    viewport and the document scrolled instead. `#chat` never became a scroll
    container at all.
    """
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{e2e_server}/")
    expect(page.locator("#composer")).to_be_visible()
    _render_long_transcript(page)

    metrics = page.evaluate(
        """() => {
          const chat = document.getElementById("chat");
          return {
            chat_scroll_height: chat.scrollHeight,
            chat_client_height: chat.clientHeight,
            page_scroll_height: document.documentElement.scrollHeight,
            viewport: window.innerHeight,
          };
        }"""
    )
    assert metrics["chat_scroll_height"] > metrics["chat_client_height"] + 1, (
        "#chat must be its own scroll container; got "
        f"scrollHeight={metrics['chat_scroll_height']} "
        f"clientHeight={metrics['chat_client_height']}"
    )
    assert metrics["page_scroll_height"] <= metrics["viewport"] + 1, (
        "the document must not grow past the viewport; got "
        f"{metrics['page_scroll_height']}px against {metrics['viewport']}px"
    )

    page.evaluate("() => document.getElementById('chat').scrollTo(0, 99999)")
    assert page.evaluate("() => document.getElementById('chat').scrollTop") > 0, (
        "the transcript did not scroll"
    )


def test_new_message_scrolls_into_view(page: Page, e2e_server: str) -> None:
    """`addMessage` pins the newest turn into view.

    Its `chat.scrollTop = chat.scrollHeight` is a silent no-op while `#chat`
    is not a scroll container, so a new reply lands below the fold.
    """
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{e2e_server}/")
    _render_long_transcript(page)
    page.evaluate(
        """() => window.addMessage("assistant", "The newest line in the room.", "en")"""
    )
    # Measured against the viewport, not against #chat: while the bug is live
    # #chat has no bounded height, so its own rect contains everything and
    # would report a message that is nowhere near the screen as "in view".
    placement = page.evaluate(
        """() => {
          const box = document
            .querySelector("#chat .msg:last-child")
            .getBoundingClientRect();
          return {top: box.top, bottom: box.bottom, viewport: window.innerHeight};
        }"""
    )
    assert placement["top"] < placement["viewport"], (
        "the newest message is below the fold; got top="
        f"{placement['top']:.0f}px against a {placement['viewport']}px viewport"
    )
    assert placement["bottom"] > 0, "the newest message is above the viewport"


def _render_turns(page: Page, turns: list[dict[str, object]]) -> None:
    page.evaluate(
        """(turns) => {
          document.documentElement.classList.add("conversation-active");
          document.getElementById("connect").hidden = true;
          document.getElementById("controls").hidden = false;
          window.renderHistoryOnce("rendered-session", turns, true);
        }""",
        turns,
    )


def test_voice_turns_render_a_player_and_waveform(page: Page, e2e_server: str) -> None:
    """T-G — peaks reach the screen.

    The server extracts 40-byte peaks per voice turn and returns them, and
    `voice-wave.js` can draw them, but nothing wired the two together: the
    transcript renderer dropped the turn on the floor, so voice messages had no
    play control at all and the module was dead code.
    """
    page.goto(f"{e2e_server}/")
    expect(page.locator("#composer")).to_be_visible()
    peaks = base64.b64encode(bytes(range(0, 240, 6))).decode()
    _render_turns(
        page,
        [
            {
                "id": 1,
                "session_id": "s-1",
                "role": "user",
                "language": "pt",
                "modality": "voice",
                "has_audio": True,
                "peaks": peaks,
                "text": "Falei disto ao fim da tarde.",
            },
            {
                "id": 2,
                "session_id": "s-1",
                "role": "assistant",
                "language": "pt",
                "modality": "voice",
                "has_audio": True,
                "peaks": None,
                "text": "Fico contente por ouvires isso.",
            },
            {
                "id": 3,
                "session_id": "s-1",
                "role": "user",
                "language": "pt",
                "modality": "text",
                "has_audio": False,
                "peaks": None,
                "text": "Escrevi este.",
            },
        ],
    )

    # Both voice turns get a player; the typed one does not.
    expect(page.locator("#chat .voice-wave")).to_have_count(2)
    expect(page.locator("#chat .play-button")).to_have_count(2)
    first = page.locator("#chat .msg").first
    expect(first.locator(".wave-bar")).to_have_count(40)
    # safeAudioUrl resolves against baseURI, so compare the path.
    audio_url = first.locator(".play-button").get_attribute("data-audio-url") or ""
    assert audio_url.endswith("/api/sessions/s-1/turns/1/audio"), (
        f"the player must point at the real audio endpoint, got {audio_url}"
    )

    # A turn with no peaks still draws a neutral 40-bar row rather than nothing.
    second = page.locator("#chat .msg").nth(1)
    expect(second.locator(".wave-bar")).to_have_count(40)

    heights = first.locator(".wave-bar").evaluate_all(
        "bars => bars.map(bar => bar.style.height)"
    )
    assert len(set(heights)) > 1, "peaks were not used; every bar is the same height"


def test_bubbles_show_language_on_change_and_the_chip_once_per_run(
    page: Page, e2e_server: str
) -> None:
    """T-H — the transcript stops repeating itself.

    A language tag on every bubble said the same word down the whole screen,
    and the avatar chip on every consecutive reply read as three speakers.
    """
    page.goto(f"{e2e_server}/")
    expect(page.locator("#composer")).to_be_visible()
    _render_turns(
        page,
        [
            {"id": 1, "role": "user", "language": "pt", "text": "Primeira."},
            {"id": 2, "role": "assistant", "language": "pt", "text": "Segunda."},
            {"id": 3, "role": "assistant", "language": "pt", "text": "Terceira."},
            {"id": 4, "role": "user", "language": "en", "text": "Switching now."},
            {"id": 5, "role": "assistant", "language": "en", "text": "Of course."},
        ],
    )

    # One divider for the one change — not a tag per bubble.
    expect(page.locator("#chat .lang-divider")).to_have_count(1)
    assert page.locator("#chat .lang").count() == 0, "per-bubble language tag survived"
    # The notice names the language in full and localised — "English", not "EN".
    expect(page.locator("#chat .lang-divider")).to_contain_text("English")

    # Two assistant runs → two chips, though there are three assistant turns.
    expect(page.locator("#chat .msg.assistant")).to_have_count(3)
    expect(page.locator("#chat .assistant-name")).to_have_count(2)

    # The accent belongs to the halo, not to every companion bubble.
    fills = page.evaluate(
        """() => [...document.querySelectorAll("#chat .msg.assistant")]
             .map(el => getComputedStyle(el).backgroundColor)"""
    )
    accent = page.evaluate(
        """() => getComputedStyle(document.documentElement)
             .getPropertyValue("--accent").trim()"""
    )
    assert accent, "accent token missing"
    assert len(set(fills)) == 1
    ink = page.evaluate(
        """() => getComputedStyle(document.documentElement)
             .getPropertyValue("--ink-100").trim()"""
    )
    assert ink, "ink token missing"


def test_loading_a_conversation_shows_breathing_skeletons(
    page: Page, e2e_server: str
) -> None:
    """T-D — the wait has a shape, and it is not a spinner."""
    page.goto(f"{e2e_server}/")
    expect(page.locator("#composer")).to_be_visible()

    page.evaluate("() => window.showTranscriptSkeleton()")
    skeletons = page.locator("#chat .msg-skeleton")
    expect(skeletons).to_have_count(3)
    assert page.locator("#chat").get_attribute("aria-busy") == "true"
    assert page.locator("#chat .transcript-loading").get_attribute("aria-hidden") == (
        "true"
    ), "screen readers must get one polite message, not four empty bubbles"

    animation = skeletons.first.evaluate("el => getComputedStyle(el).animationName")
    assert animation == "skeleton-breathe", f"expected a breathing cue, got {animation}"

    # Content arriving clears them.
    _render_turns(page, [{"id": 1, "role": "user", "language": "pt", "text": "Olá."}])
    expect(page.locator("#chat .msg-skeleton")).to_have_count(0)
    expect(page.locator("#chat .msg")).to_have_count(1)

    page.emulate_media(reduced_motion="reduce")
    page.evaluate("() => window.showTranscriptSkeleton()")
    assert (
        page.locator("#chat .msg-skeleton").first.evaluate(
            "el => getComputedStyle(el).animationName"
        )
        == "none"
    ), "reduced motion must not breathe"


def test_search_snippets_are_text_and_scoped_to_an_active_query(
    page: Page, e2e_server: str
) -> None:
    """Snippets render as text, and only exist while the user is searching.

    Two properties, both security-relevant. Conversation text is user- and
    model-authored, so emphasising a match must never concatenate markup
    (stored XSS). And a matched line from the middle of a therapy session is a
    larger exposure than a last-message preview, so it must not linger in the
    list at rest — removed from the DOM, not merely hidden.
    """
    hostile = "Comprei uma <img src=x onerror=alert(1)> guitarra nova"
    _agent_turn(page, e2e_server, hostile, finalize=True)

    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{e2e_server}/")
    page.locator("#history").click()
    expect(page.locator("#sessions-panel")).to_be_visible(timeout=15_000)
    expect(page.locator(".session-card").first).to_be_visible(timeout=15_000)

    # At rest: no snippet nodes anywhere.
    assert page.locator(".session-snippet").count() == 0

    page.locator("#session-search").fill("guitarra")
    expect(page.locator(".session-snippet")).to_have_count(1, timeout=10_000)

    snippet = page.locator(".session-snippet").first
    expect(snippet.locator("mark")).to_have_text("guitarra")
    # the markup in the conversation is visible text, not an element
    assert page.locator("#session-list img").count() == 0, (
        "conversation text was parsed as markup"
    )
    assert "<img" in (snippet.inner_text() or ""), "the markup was not shown literally"

    # Clearing the query removes the node rather than hiding it.
    page.locator("#session-search").fill("")
    expect(page.locator(".session-snippet")).to_have_count(0)


def test_constellation_renders_2000_nodes_without_layout_stall(page: Page) -> None:
    """The constellation remains responsive at the specified synthetic load.

    Rendered with a type already filtered, because that is the only state a tap
    can drill in from: the first tap on a cluster filters and the second opens
    it, so a graph rendered with no active type has no one-tap path to the
    claims and the cap below would never be reached.
    """
    # Let the workspace finish its own load before standing synthetic nodes in
    # the graph. `loadWorkspace` redraws from `/api/graph` when that fetch
    # lands, and a render staged before it is simply overwritten -- the count
    # below then reads the app's payload, not this test's. Waiting on the
    # response first is what makes the busy flag trustworthy: it is set before
    # the fetch goes out, so once the response is in, "not busy" can only mean
    # finished rather than not yet started.
    page.locator("#more").click()
    with page.expect_response(lambda response: "/api/graph" in response.url):
        page.locator('.sheet .opt[data-id="memory"]').click()
    expect(page.locator("#model-nodes")).not_to_have_attribute("aria-busy", "true")
    expect(page.locator("#model-graph")).to_be_visible()
    elapsed = page.evaluate(
        """() => {
          const nodes = Array.from({length: 2000}, (_, id) => ({
            id: `synthetic-${id}`, node_type: id % 2 ? "goal" : "pattern",
            status: "confirmed", statement: `Synthetic claim ${id}`,
          }));
          const started = performance.now();
          window.Constellation.render({nodes, edges: []}, {activeType: "pattern"});
          return performance.now() - started;
        }"""
    )
    assert elapsed < 1000, f"constellation render stalled for {elapsed:.1f}ms"
    expect(page.locator("#model-graph .graph-cluster")).to_have_count(2)
    expect(page.locator("#model-graph .graph-node")).to_have_count(0)
    page.locator('#model-graph .graph-cluster[data-type="pattern"]').click()
    # A thousand claims of this type, and the graph draws the capped forty.
    expect(page.locator("#model-graph .graph-node")).to_have_count(40)
    assert page.locator("#model-graph g").count() <= 42
    # Re-resolved rather than read once: the workspace redraws the graph when
    # its own fetch lands, and a one-shot handle taken before that redraw is
    # answering for an element no longer in the document.
    page.emulate_media(reduced_motion="reduce")
    expect(page.locator("#model-graph .constellation-ambient")).to_have_css(
        "animation-name", "none"
    )
