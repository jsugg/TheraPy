"""A recording keeps its conversation for its whole life, across a reload.

A conversation the server never stored is known to it only for a short grace after its
channel dies. A page reloaded later still holds that conversation's recordings under the
conversation's id and lands wherever the reload takes it: the home screen, or an older
conversation it can resume.

Owner directive 2026-12-07: nothing is offered back to the owner. A message they released
is delivered by the page itself over HTTP to its own conversation, never into the one on
screen and without moving the page; one whose conversation was deleted, and a hold that was
never released, are let go. No card is drawn for any of them.
"""

from __future__ import annotations

import base64
import json
import uuid
from itertools import count
from typing import cast
from urllib.parse import parse_qs, urlparse

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    DEFAULT_API,
    LANE_CAPTURE_KIND,
    AppHarness,
    use_capture_kind,
)
from tests.suites.dom.test_voice_unsent_recovery import (
    _audio,  # pyright: ignore[reportPrivateUsage]
    _release,  # pyright: ignore[reportPrivateUsage]
    _wait_for_end,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)
from therapy.voice.protocol import session_state_message

pytestmark = [pytest.mark.dom, pytest.mark.usefixtures("speaking_microphone")]

LAST_NIGHT = "f" * 32
LAST_NIGHT_TITLE = "Last night"
I18N_UNTITLED = "New conversation"
GENERATION = "generation-1"


class _Server:
    def __init__(self, *, resumable: str | None) -> None:
        self.stored = {LAST_NIGHT}
        self.asked: list[str] = []
        self.resumable = resumable
        self._peers = count(1)
        self._opened = ""
        #: Offers naming one of these are taken and left unanswered.
        self.hold: set[str] = set()
        self.held: list[Route] = []
        #: Conversations this fake opened as new, one per offer it answered so.
        self.created: list[str] = []
        #: The history an offer answer carries, by conversation.
        self.turns: dict[str, list[dict[str, object]]] = {}
        #: Answer with no owner generation, so the page draws the answer's own turns.
        self.unowned = False

    def serve(self, app: AppHarness) -> None:
        app.api["/api/resumable"] = {"session_id": self.resumable}
        cast("dict[str, object]", app.api)["/api/sessions"] = [
            {
                "id": LAST_NIGHT,
                "title": LAST_NIGHT_TITLE,
                "started_at": "2026-11-26T22:00:00+00:00",
                "ended_at": None,
                "persona": None,
                "turn_count": 1,
            },
        ]
        app.api[f"/api/sessions/{LAST_NIGHT}"] = {
            "session": {
                "id": LAST_NIGHT,
                "started_at": "2026-11-26T22:00:00+00:00",
                "ended_at": None,
                "title": LAST_NIGHT_TITLE,
                "persona": None,
            },
            "turns": [],
            "voice_intakes": [],
            "owner_generation": GENERATION,
            "publication_watermark": 0,
        }
        app.page.route("**/api/offer*", self._answer)
        app.page.route("**/api/sessions/*", lambda route: self._detail(app, route))

    @staticmethod
    def _detail(app: AppHarness, route: Route) -> None:
        if route.request.method != "GET" or urlparse(route.request.url).path in app.api:
            route.fallback()
            return
        route.fulfill(
            status=404,
            content_type="application/json",
            body=json.dumps({"detail": "Session not found"}),
        )

    def _answer(self, route: Route) -> None:
        url = route.request.url
        self.asked.append(url)
        query = parse_qs(urlparse(url).query)
        explicit = query.get("session", [""])[0]
        if explicit in self.hold:
            self.held.append(route)
            return
        if explicit in self.stored:
            resolved = explicit
        elif (
            explicit and len(explicit) == 32 and explicit == uuid.UUID(hex=explicit).hex
        ):
            resolved = explicit
        elif explicit or query.get("new_session", [""])[0] == "1":
            resolved = None
        else:
            resolved = self.resumable
        self._opened = resolved or uuid.uuid4().hex
        if resolved is None:
            self.created.append(self._opened)
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    **DEFAULT_API["/api/offer"],
                    "pc_id": f"test-pc-{next(self._peers)}",
                    "session_id": resolved,
                    "turns": self.turns.get(resolved or "", []),
                    "resumed": resolved in self.stored,
                    # `new_session=1` and the old unrelated fallback answer without one.
                    "owner_generation": GENERATION if resolved and not self.unowned else None,
                    "publication_watermark": 0 if resolved else None,
                }
            ),
        )

    def carry(self, app: AppHarness) -> None:
        app.await_connection_attempt()
        app.drive("connected")
        app.open_channel()
        app.receive(
            dict(session_state_message(self._opened, False, [], persona="luna"))
        )
        app.page.wait_for_function(
            "id => openSessionId === id", arg=self._opened, timeout=5000
        )


def _ready(app: AppHarness) -> None:
    app.page.evaluate(
        """async () => {
            await audioTurnOutboxHydration;
            await captureRuntime.ready;
        }""",
    )


def _a_first_message_left_unaccepted(
    app: AppHarness, server: _Server
) -> tuple[str, str]:
    """A brand-new conversation's first message goes out whole, and the channel dies
    before the server accepts it: (conversation, turn)."""
    app.page.evaluate("() => document.getElementById('session-new').click()")
    server.carry(app)
    session = app.page.evaluate("() => openSessionId")
    failed: list[bytes] = []

    def reject_live_upload(route: Route) -> None:
        assert parse_qs(urlparse(route.request.url).query).get("existing") == ["1"]
        failed.append(route.request.post_data_buffer or b"")
        route.fulfill(status=503, json={})

    app.page.route("**/api/sessions/*/voice-turns/*", reject_live_upload, times=1)
    turn_id = _release(app)
    _wait_for_end(app, turn_id)
    begin = next(
        m for m in _audio(app) if m["turn_id"] == turn_id and m["phase"] == "begin"
    )
    assert begin["session_id"] == session
    assert failed == [_wire_pcm(app, turn_id)]
    assert failed[0]
    app.close_channel()
    app.drive("failed")
    return session, turn_id


def _reload(app: AppHarness, server: _Server) -> None:
    """Past the server's grace: it holds nothing of the conversation any more."""
    app.reopen()
    _ready(app)
    if server.resumable:
        app.page.wait_for_function(
            "id => openSessionId === id", arg=server.resumable, timeout=5000
        )
    else:
        app.page.wait_for_timeout(300)
        assert app.page.evaluate("() => openSessionId") is None


def _hold_and_keep(app: AppHarness, session: str | None) -> str:
    """Hold, then let the page lifecycle end the hold: the ledger keeps it as an unsent partial."""
    observe_native_capture(app)
    app.page.evaluate(
        """() => {
            window.__retained = [];
            const retain = captureRecoveryStore.retain.bind(captureRecoveryStore);
            captureRecoveryStore.retain = effect => {
                window.__retained.push({id: effect.id, session: effect.session,
                    disposition: effect.disposition, samples: effect.pcm?.length ?? 0});
                return retain(effect);
            };
        }""",
    )
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
            "therapy:voice-start", {detail: {mode: "hold"}},
        ))""",
    )
    turn_id, _ = wait_for_capture_progress(app)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
            "therapy:voice-end", {detail: {lifecycle: true}},
        ))""",
    )
    app.page.wait_for_function(
        """([id, session]) => window.__retained.some(effect => effect.id === id
            && effect.session === session && effect.disposition === "unsent-partial"
            && effect.samples > 0)""",
        arg=[turn_id, session],
        timeout=5000,
    )
    return turn_id


def _a_draft_kept_in_a_new_conversation(
    app: AppHarness, server: _Server
) -> tuple[str, str]:
    app.page.evaluate("() => document.getElementById('session-new').click()")
    server.carry(app)
    session = app.page.evaluate("() => openSessionId")
    return session, _hold_and_keep(app, session)


def _demote(app: AppHarness, turn_id: str) -> None:
    """The stored publication is a day and an hour old: past automatic replay."""
    for _ in range(50):
        aged = app.page.evaluate(
            """async (id) => {
                const db = await new Promise((resolve, reject) => {
                    const request = indexedDB.open("therapy-voice-capture-v62");
                    request.onsuccess = () => resolve(request.result);
                    request.onerror = () => reject(request.error);
                });
                try {
                    const tx = db.transaction("publications", "readwrite");
                    const store = tx.objectStore("publications");
                    const row = await new Promise((resolve) => {
                        const request = store.get(id);
                        request.onsuccess = () => resolve(request.result);
                    });
                    if (!row?.attempted) return false;
                    store.put({...row, createdAt: Date.now() - 25 * 3600 * 1000});
                    await new Promise((resolve) => { tx.oncomplete = resolve; });
                    return true;
                } finally {
                    db.close();
                }
            }""",
            turn_id,
        )
        if aged:
            return
        app.page.wait_for_timeout(100)
    raise AssertionError("the publication was never recorded as attempted")



_CARDS = "[data-voice-unsent], [data-voice-kept-for], [data-voice-kept-publication], #chat audio"


class _Deliveries:
    def __init__(self, app: AppHarness, status: int = 202) -> None:
        self.page = app.page
        self.posted: list[tuple[str, bytes]] = []
        self.status = status
        app.page.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route) -> None:
        self.posted.append((urlparse(route.request.url).path, route.request.post_data_buffer or b""))
        route.fulfill(status=self.status, content_type="application/json", body="{}")

    def wait(self, count: int = 1) -> None:
        for _ in range(80):
            if len(self.posted) >= count:
                return
            self.page.wait_for_timeout(100)
        raise AssertionError(f"expected {count} delivery(ies), saw {self.posted}")


def _wire_pcm(app: AppHarness, turn_id: str) -> bytes:
    chunks = [m for m in _audio(app) if m["turn_id"] == turn_id and m["phase"] == "chunk"]
    return b"".join(base64.b64decode(cast("str", m["pcm"])) for m in sorted(chunks, key=lambda m: cast("int", m["seq"])))


def _no_card(app: AppHarness, when: str) -> None:
    assert app.page.locator(_CARDS).count() == 0, f"{when}: a recovery card is drawn"


@pytest.mark.parametrize(
    "resumable", [None, LAST_NIGHT], ids=["home", "older-conversation"]
)
@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_first_message_the_server_never_accepted_is_delivered_to_its_conversation_after_a_reload(
    app: AppHarness, kind: str, resumable: str | None
) -> None:
    """Observation window: from the reload to the delivery's settlement."""
    use_capture_kind(app, kind)
    server = _Server(resumable=None)
    server.serve(app)
    deliveries = _Deliveries(app)
    session, turn_id = _a_first_message_left_unaccepted(app, server)
    sent = _wire_pcm(app, turn_id)
    assert sent, "the message never went out whole before the channel died"
    server.resumable = resumable
    app.api["/api/resumable"] = {"session_id": resumable}
    _reload(app, server)
    asked = len(server.asked)

    deliveries.wait()
    path, body = deliveries.posted[0]
    assert path == f"/api/sessions/{session}/voice-turns/{turn_id}", path
    assert body == sent, "the delivery is not the recording that went out"
    app.page.wait_for_function("id => !audioTurnOutbox.has(id)", arg=turn_id, timeout=5000)
    assert app.page.evaluate("() => openSessionId") == resumable, (
        "delivering the recording moved the page off the screen it opened"
    )
    assert len(server.asked) == asked, "delivering it connected a peer"
    _no_card(app, "after the delivery")
    app.page.wait_for_timeout(2500)
    assert len(deliveries.posted) == 1, "the delivered message was sent again"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_publication_for_a_deleted_conversation_is_let_go_silently(
    app: AppHarness, kind: str
) -> None:
    use_capture_kind(app, kind)
    server = _Server(resumable=None)
    server.serve(app)
    deliveries = _Deliveries(app, status=410)
    session, turn_id = _a_first_message_left_unaccepted(app, server)
    _reload(app, server)
    deliveries.wait()
    assert deliveries.posted[0][0] == f"/api/sessions/{session}/voice-turns/{turn_id}"
    app.page.wait_for_function(
        """async id => !audioTurnOutbox.has(id)
            && !(await captureRecoveryStore.publications()).some(row => row.id === id)""",
        arg=turn_id,
        timeout=5000,
    )
    _no_card(app, "after the conversation turned out deleted")
    app.page.wait_for_timeout(2500)
    assert len(deliveries.posted) == 1, "a deleted conversation was asked again"


def test_a_publication_past_automatic_replay_is_delivered_without_a_peer(app: AppHarness) -> None:
    use_capture_kind(app, LANE_CAPTURE_KIND)
    server = _Server(resumable=None)
    server.serve(app)
    deliveries = _Deliveries(app)
    session, turn_id = _a_first_message_left_unaccepted(app, server)
    sent = _wire_pcm(app, turn_id)
    _demote(app, turn_id)
    _reload(app, server)
    asked = len(server.asked)
    deliveries.wait()
    assert deliveries.posted[0] == (f"/api/sessions/{session}/voice-turns/{turn_id}", sent)
    assert len(server.asked) == asked, "a demoted publication was replayed on a peer"
    _no_card(app, "after the delivery")


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_hold_that_was_never_released_is_not_sent_after_a_reload(
    app: AppHarness, kind: str
) -> None:
    use_capture_kind(app, kind)
    server = _Server(resumable=None)
    server.serve(app)
    deliveries = _Deliveries(app)
    _a_draft_kept_in_a_new_conversation(app, server)
    _reload(app, server)
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=5000)
    app.page.wait_for_timeout(1000)
    assert deliveries.posted == [], "a message the owner never finished was sent"
    _no_card(app, "after an unreleased hold")
