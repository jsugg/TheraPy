"""A turn costs the page only what changed, and draws what a full reload draws.

The page reads its conversation after every turn. It used to fetch the whole
conversation each time and merge it with a scan of every message on screen, so
each turn cost the phone the full history. These drive the shipped client against
the real `/api/sessions/{id}` endpoint over a real store, grow the conversation
the way the voice path does (replies stored before their voice, utterances
answered out of order), and compare the page with a fresh read of the same
conversation, element for element, at phone widths.
"""

from __future__ import annotations

import statistics
from collections.abc import Generator, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Page, Route

from tests.suites.dom.harness import ORIGIN, AppHarness, wait_for_client
from tests.utils.conversation_rounds import (
    Exchange,
    begin_voice_exchange,
    race_two_utterances,
    settle_voice_reply,
    text_exchange,
)
from tests.utils.type_contracts import HttpTestClient
from therapy.memory import MemoryStore

pytestmark = pytest.mark.dom

SESSION = "5e55a0d1c0ffee0000000000000000aa"
PHONE_WIDTHS = (320, 360, 390, 414)

# Every element of the transcript, in order: its tag, classes, data and aria
# attributes, image source and alt, and its own text. `data-persona` is left out: a
# reload freezes the conversation's persona onto each turn, and a turn drawn live
# carries none and wears the current one (addMessage); the face and name each reply
# actually wears are compared through the avatar's `src` and the name's text.
SNAPSHOT = """() => {
  const chat = document.getElementById('chat');
  const describe = (element) => {
    const attributes = [...element.attributes]
      .filter((a) => (a.name.startsWith('data-') && a.name !== 'data-persona') || a.name.startsWith('aria-')
        || ['class', 'role', 'hidden', 'src', 'alt'].includes(a.name))
      .map((a) => `${a.name}=${a.value}`).sort();
    const text = [...element.childNodes]
      .filter((n) => n.nodeType === Node.TEXT_NODE).map((n) => n.textContent).join('');
    return { tag: element.tagName, attributes, text,
      children: [...element.children].map(describe) };
  };
  return [...chat.children].map(describe);
}"""

# Each bubble and each visible thing inside it must sit inside its own container.
OVERFLOW = """() => {
  const chat = document.getElementById('chat');
  const outer = chat.getBoundingClientRect();
  const escaped = [];
  for (const bubble of chat.querySelectorAll('.msg')) {
    const box = bubble.getBoundingClientRect();
    if (box.width === 0) continue;
    if (box.left < outer.left - 0.5 || box.right > outer.right + 0.5) {
      escaped.push(`bubble ${bubble.dataset.turnId} ${box.left}-${box.right}`);
    }
    for (const inner of bubble.querySelectorAll('*')) {
      const r = inner.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) continue;
      const parent = inner.parentElement.getBoundingClientRect();
      if (r.left < parent.left - 0.5 || r.right > parent.right + 0.5) {
        escaped.push(`${inner.className} in ${bubble.dataset.turnId}`);
      }
    }
  }
  return escaped;
}"""

GEOMETRY = """() => [...document.querySelectorAll('#chat .msg')].map((m) => {
  const r = m.getBoundingClientRect();
  return [m.dataset.turnId || '', Math.round(r.width), Math.round(r.height), Math.round(r.left)];
})"""

# Time spent merging what a per-turn read returned, measured around the two merges,
# and the part of it spent in `scrollChatToEnd`: each appended bubble forces a layout
# of the whole flex transcript there, which every live message pays too. The merge
# is judged net of that layout.
TIME_MERGES = """() => {
  window.__mergeMs = [];
  window.__layoutMs = 0;
  for (const name of ['reconcileCanonicalVoiceTurns', 'reconcileDurableVoiceIntakeHistory']) {
    const real = window[name];
    window[name] = function (...args) {
      const started = performance.now();
      const layoutBefore = window.__layoutMs;
      try { return real.apply(this, args); }
      finally {
        window.__mergeMs.push(performance.now() - started - (window.__layoutMs - layoutBefore));
      }
    };
  }
  const scroll = window.scrollChatToEnd;
  window.scrollChatToEnd = function (...args) {
    const started = performance.now();
    try { return scroll.apply(this, args); }
    finally { window.__layoutMs += performance.now() - started; }
  };
}"""


@dataclass(frozen=True)
class Read:
    """One conversation read the page made: its query, and what came back."""

    query: dict[str, list[str]]
    delta: bool
    turns: int
    size: int


def _reads() -> list[Read]:
    return []


def _pages() -> set[int]:
    return set()


@dataclass
class Backend:
    """The real endpoint over a real store, answering the page's conversation reads."""

    client: HttpTestClient
    store: MemoryStore
    reads: list[Read] = field(default_factory=_reads)
    served: set[int] = field(default_factory=_pages)
    hold_next: int = 0
    """Answer the next this-many conversation reads later, with what they read now."""
    held: list[tuple[Route, int, bytes, str]] = field(default_factory=lambda: [])

    def serve(self, page: Page) -> None:
        if id(page) not in self.served:
            self.served.add(id(page))
            page.route(f"**/api/sessions/{SESSION}**", self._answer)

    def _answer(self, route: Route) -> None:
        parts = urlsplit(route.request.url)
        request = route.request
        response = self.client.request(
            request.method,
            f"{parts.path}?{parts.query}" if parts.query else parts.path,
            content=request.post_data_buffer,
            headers={"content-type": request.headers.get("content-type", "application/json")},
        )
        if parts.path == f"/api/sessions/{SESSION}" and request.method == "GET":
            body = response.json()
            self.reads.append(
                Read(
                    parse_qs(parts.query),
                    body.get("delta") is True,
                    len(body.get("turns", [])),
                    len(response.content),
                )
            )
            if self.hold_next:
                self.hold_next -= 1
                content_type = response.headers.get("content-type", "application/json")
                self.held.append((route, response.status_code, response.content, content_type))
                return
        route.fulfill(
            status=response.status_code,
            body=response.content,
            content_type=response.headers.get("content-type", "application/json"),
        )


@contextmanager
def new_backend(data_dir: Path) -> Generator[Backend]:
    """The app's endpoints without its lifespan. That starts voice workers on this same store, whose
    recovery would answer the recordings a test answers itself."""
    from fastapi.testclient import TestClient

    from therapy.server import app as server_app

    store = MemoryStore(data_dir)
    store.ensure_session(SESSION)
    with closing(TestClient(server_app.app)) as client:
        yield Backend(cast("HttpTestClient", client), store)


@pytest.fixture
def backend(data_dir: Path, clean_app_singletons: None) -> Iterator[Backend]:
    with new_backend(data_dir) as served:
        yield served


def open_conversation(app: AppHarness, backend: Backend) -> None:
    """Open the conversation from history, then connect to it as saying something does."""
    backend.serve(app.page)
    detail = backend.client.get(f"/api/sessions/{SESSION}").json()
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "session_id": SESSION,
        "resumed": True,
        "turns": detail["turns"],
        "voice_intakes": detail["voice_intakes"],
        "owner_generation": detail["owner_generation"],
        "publication_watermark": detail["publication_watermark"],
        "persona": detail["session"]["persona"],
    }
    _read_conversation(app.page, len(detail["turns"]))
    app.start_conversation()
    app.await_connection_attempt()
    app.open_channel()


def _read_conversation(page: Page, turns: int) -> None:
    page.evaluate(
        """(id) => document.dispatchEvent(
            new CustomEvent('therapy:session-open', { detail: { sessionId: id } }))""",
        SESSION,
    )
    page.wait_for_function(
        "(n) => document.querySelectorAll('#chat .msg[data-turn-id]').length >= n",
        arg=turns,
        timeout=15000,
    )


landings = iter(range(1, 1_000_000))


def land(app: AppHarness, client_turn_ids: list[str], replies: list[int]) -> None:
    """The server says these answers landed; return once the page has decided about it."""
    landing = f"boot:incarnation:7:{next(landings)}"
    with app.page.expect_console_message(
        lambda m: m.text.startswith(f"[landing] {landing} "), timeout=10000
    ):
        app.receive(
            {
                "type": "answer_landed",
                "landing_id": landing,
                "session_id": SESSION,
                "client_turn_ids": client_turn_ids,
                "assistant_turn_ids": replies,
            }
        )


def _grow(app: AppHarness, backend: Backend, rounds: int, prefix: str) -> None:
    """Each round lands the previous reply while the next one is still unvoiced."""
    store = backend.store
    previous: Exchange | None = None
    for index in range(rounds):
        exchange = begin_voice_exchange(
            store, SESSION, f"{prefix}-{index}", f"{prefix} words {index}", f"{prefix} reply {index}"
        )
        if previous is not None:
            land(app, [previous.client_turn_id], [previous.reply_id])
        settle_voice_reply(store, SESSION, exchange)
        previous = exchange
        if index % 3 == 1:
            before = {turn["id"] for turn in store.session_transcript(SESSION)}
            race_two_utterances(store, SESSION, f"{prefix}-race-{index}")
            new = [t for t in store.session_transcript(SESSION) if t["id"] not in before]
            land(
                app,
                [str(t["client_turn_id"]) for t in new if t["role"] == "user"],
                [cast(int, t["id"]) for t in new if t["role"] == "assistant"],
            )
    assert previous is not None
    land(app, [previous.client_turn_id], [previous.reply_id])


def release_held(backend: Backend) -> None:
    """Answer held reads now, newest first, each with what it read when it was asked."""
    while backend.held:
        route, status, body, content_type = backend.held.pop()
        route.fulfill(status=status, body=body, content_type=content_type)


def _first_difference(width: int, live: list[object], reloaded: list[object]) -> str:
    for index, (mine, theirs) in enumerate(zip(live, reloaded, strict=False)):
        if mine != theirs:
            return f"{width}px, element {index}:\n live:   {mine}\n reload: {theirs}"
    return f"{width}px: {len(live)} elements live, {len(reloaded)} on reload"


def matches_reload(app: AppHarness, backend: Backend) -> None:
    """The page is what a fresh tab draws from one full read, at every phone width."""
    app.page.wait_for_timeout(300)
    fresh = _fresh_read(app, backend)
    try:
        for width in PHONE_WIDTHS:
            for page in (app.page, fresh):
                page.set_viewport_size({"width": width, "height": 844})
            app.page.wait_for_timeout(100)
            live, reloaded = app.page.evaluate(SNAPSHOT), fresh.evaluate(SNAPSHOT)
            assert live == reloaded, _first_difference(width, live, reloaded)
            assert app.page.evaluate(GEOMETRY) == fresh.evaluate(GEOMETRY), width
            assert app.page.evaluate(OVERFLOW) == [], width
    finally:
        fresh.close()


def _fresh_read(app: AppHarness, backend: Backend) -> Page:
    """The same conversation, opened in a new tab: one full read, drawn once."""
    page = app.page.context.new_page()
    backend.serve(page)
    page.set_viewport_size(app.page.viewport_size or {"width": 390, "height": 844})
    page.goto(ORIGIN)
    wait_for_client(page)
    _read_conversation(page, len(backend.store.session_transcript(SESSION)))
    page.wait_for_function("() => !document.querySelector('#chat .transcript-loading')", timeout=10000)
    return page


def test_after_many_turns_the_page_matches_a_full_reload_at_every_phone_width(
    app: AppHarness, backend: Backend
) -> None:
    for index in range(20):
        text_exchange(backend.store, SESSION, f"history {index}", f"history reply {index}")
    open_conversation(app, backend)
    opened = len(backend.reads)

    _grow(app, backend, rounds=12, prefix="grow")
    app.page.wait_for_timeout(300)

    per_turn = backend.reads[opened:]
    assert per_turn, "no per-turn read happened"
    assert all(read.delta for read in per_turn), per_turn
    assert max(read.turns for read in per_turn) <= 6, per_turn

    matches_reload(app, backend)


def _merge_cost(app: AppHarness, backend: Backend, rounds: int, prefix: str) -> tuple[float, int]:
    """Median merge time per landing net of layout, and the most turns any read carried."""
    app.page.evaluate("() => { window.__mergeMs = []; window.__layoutMs = 0; }")
    reads = len(backend.reads)
    store = backend.store
    for index in range(rounds):
        exchange = begin_voice_exchange(
            store, SESSION, f"{prefix}-{index}", f"{prefix} words {index}", f"{prefix} reply {index}"
        )
        settle_voice_reply(store, SESSION, exchange)
        app.page.evaluate("() => window.__mergeMs.push('landing')")
        land(app, [exchange.client_turn_id], [exchange.reply_id])
    marks: list[object] = app.page.evaluate("() => window.__mergeMs")
    per_landing: list[float] = []
    for mark in marks:
        if mark == "landing":
            per_landing.append(0.0)
        else:
            per_landing[-1] += float(mark)  # type: ignore[arg-type]
    layout = float(app.page.evaluate("() => window.__layoutMs")) / rounds
    print(f"MERGE_LANDING net={statistics.median(per_landing):.2f}ms layout/landing={layout:.2f}ms")
    return statistics.median(per_landing), max(r.turns for r in backend.reads[reads:])


def test_the_per_turn_merge_cost_stays_flat_as_the_conversation_grows(
    app: AppHarness, backend: Backend
) -> None:
    for index in range(10):
        text_exchange(backend.store, SESSION, f"history {index}", f"history reply {index}")
    open_conversation(app, backend)
    app.page.evaluate(TIME_MERGES)
    _merge_cost(app, backend, rounds=3, prefix="warm")
    small, small_turns = _merge_cost(app, backend, rounds=9, prefix="small")

    for index in range(390):
        text_exchange(backend.store, SESSION, f"later {index}", f"later reply {index}")
    app.reopen()
    open_conversation(app, backend)
    app.page.evaluate(TIME_MERGES)
    _merge_cost(app, backend, rounds=3, prefix="warm-large")
    large, large_turns = _merge_cost(app, backend, rounds=9, prefix="large")

    print(f"MERGE_COST small={small:.3f}ms ({small_turns} turns) large={large:.3f}ms ({large_turns} turns)")
    assert small_turns <= 2, small_turns
    assert large_turns <= 2, large_turns
    assert large <= max(3 * small, small + 1.0), (small, large)


# A conversation of `size` messages, then 40 per-turn merges of two new turns each,
# timed one by one with the transcript out of layout so only the merge's own work
# counts. Returns the median merge in milliseconds.
MERGE_ONTO = """(size) => {
  const session = 'bench-session';
  const turn = (id, role) => ({ id, session_id: session, role, text: `${role} ${id}`,
    language: 'en', modality: 'text', presentation_seq: id, has_audio: false, peaks: null });
  setOpenSession(session);
  chat.replaceChildren();
  chat.style.display = 'none';
  for (let id = 1; id <= size; id += 1) {
    addMessage(id % 2 ? 'user' : 'assistant', `${id}`, 'en', turn(id, id % 2 ? 'user' : 'assistant'));
  }
  const times = [];
  let next = size + 1;
  for (let round = 0; round < 40; round += 1) {
    const delta = [turn(next, 'user'), turn(next + 1, 'assistant')];
    next += 2;
    const started = performance.now();
    reconcileCanonicalVoiceTurns(delta);
    times.push(performance.now() - started);
  }
  chat.style.display = '';
  times.sort((a, b) => a - b);
  return times[times.length >> 1];
}"""


def test_merging_a_turn_does_not_walk_the_conversation(app: AppHarness) -> None:
    """The merge looks a turn up by its identity; it does not scan every message."""
    small = min(app.page.evaluate(MERGE_ONTO, 100) for _ in range(3))
    large = min(app.page.evaluate(MERGE_ONTO, 3200) for _ in range(3))

    print(f"MERGE_ONTO 100={small:.4f}ms 3200={large:.4f}ms")
    assert large <= max(3 * small, small + 0.3), (small, large)


def test_new_voice_rows_keep_their_order_without_rescanning_the_chat(app: AppHarness) -> None:
    result = app.page.evaluate("""() => {
      setOpenSession('voice-session');
      const row = id => ({id, session_id: openSessionId, presentation_seq: id, role: 'user',
        client_turn_id: 'recording-' + id, text: 'words ' + id, language: 'en', modality: 'voice'});
      for (let id = 1; id <= 100; id++) addMessage('user', 'words ' + id, 'en', row(id));
      const nodes = chat.childNodes;
      let scans = 0;
      Object.defineProperty(chat, 'childNodes', {configurable: true, get() { scans++; return nodes; }});
      try {
        reconcileCanonicalVoiceTurns([row(102), row(101), row(103)]);
      } finally {
        delete chat.childNodes;
      }
      return {scans, ids: [...chat.querySelectorAll('.msg')].map(node => Number(node.dataset.turnId))};
    }""")
    assert result["ids"] == list(range(1, 104))
    assert result["scans"] == 0
