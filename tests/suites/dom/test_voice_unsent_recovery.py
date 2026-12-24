"""Unconfirmed completed speech stays on the device until the server takes it."""

from __future__ import annotations

import base64
from typing import cast
from urllib.parse import urlparse

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom.harness import AppHarness, as_replayed
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)

pytestmark = [pytest.mark.dom, pytest.mark.usefixtures("speaking_microphone")]


def _live(app: AppHarness) -> None:
    """Open the channel and witness that it really carries client traffic."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    assert any(message.get("type") == "client_ready" for message in app.sent())


def _audio(app: AppHarness) -> list[dict[str, object]]:
    """Read the actual framed audio sent on the current channel."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


def _start(app: AppHarness, *, request_checkpoint: bool = False) -> str:
    """Start a fresh recording and wait for its positively observed PCM."""
    native = app.page.evaluate("() => !!captureGraph?.ledger") is True
    previous = app.page.evaluate("() => captureGraph?.ledger ? nativeGesture : audioTurnId")
    if native:
        observe_native_capture(app)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
            "therapy:voice-start", {detail: {mode: "tap"}},
        ))""",
    )
    if native:
        if request_checkpoint:
            app.page.wait_for_function("""() => {
                const id = nativeGesture;
                if (!nativeRows.get(id)?.policyAdmitted) return false;
                if (window.__ledgerCaptureProgress.samples.get(id) >= 2048) return true;
                captureGraph.worker.postMessage({type:'checkpoint',id,atUs:captureClockUs()});
                return false;
            }""", polling=100, timeout=3000)
        turn_id, _ = wait_for_capture_progress(app, nonzero=True)
        assert turn_id != previous
        return turn_id
    app.page.wait_for_function(
        """(previous) => captureActive && audioTurnId !== previous
            && capturedChunks.some((chunk) => chunk.length > 0)""",
        arg=previous,
        timeout=3000,
    )
    turn_id = app.page.evaluate("() => audioTurnId")
    assert isinstance(turn_id, str)
    return turn_id


def _capture(app: AppHarness) -> tuple[str, list[dict[str, object]]]:
    """Complete one real recording, keeping subsequent turns distinct."""
    return _finish_on_wire(app, _release(app))


def _release(app: AppHarness, *, request_checkpoint: bool = False) -> str:
    turn_id = _start(app, request_checkpoint=request_checkpoint)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
            "therapy:voice-end", {detail: {cancelled: false}},
        ))""",
    )
    return turn_id


def _finish_on_wire(app: AppHarness, turn_id: str) -> tuple[str, list[dict[str, object]]]:
    _wait_for_end(app, turn_id)
    messages = [message for message in _audio(app) if message["turn_id"] == turn_id]
    assert messages[0]["phase"] == "begin"
    assert messages[-1]["phase"] == "end"
    assert any(message.get("pcm") for message in messages)
    assert [message["seq"] for message in messages] == list(range(len(messages)))
    return turn_id, messages


def _wait_for_end(app: AppHarness, turn_id: str) -> None:
    """Wait for this turn's close, not an earlier turn's already-sent close."""
    app.page.wait_for_function(
        """(id) => window.__rtc.channel().sent.map(JSON.parse).some(
            (message) => message.type === "audio_turn"
                && message.turn_id === id && message.phase === "end",
        )""",
        arg=turn_id,
        timeout=3000,
    )


def _advance_to_bound(app: AppHarness, earlier: str, later: str, *, require_blocked: bool = True) -> None:
    """Witness an earlier end, a withheld later payload, and its delivery once the earlier one has
    had its time. The earlier one is still sent again, and nobody is told anything."""
    app.page.wait_for_function("id => !!audioTurnOutbox.get(id)?.ledger", arg=later, timeout=3000)
    before = cast("dict[str, object]", app.page.evaluate("""([earlier, later]) => {
        const entry = audioTurnOutbox.get(earlier);
        const remaining = entry.undelivered ? 0
            : AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS - pendingAgeMs(entry.pendingSince);
        const hasLaterPcm = window.__rtc.channel().sent.map(JSON.parse).some(message =>
            message.type === 'audio_turn' && message.turn_id === later && Boolean(message.pcm));
        return {remaining, hasLaterPcm};
    }""", [earlier, later]))
    remaining = before["remaining"]
    assert isinstance(remaining, (int, float)), remaining
    if require_blocked or remaining > 0:
        assert remaining > 0, remaining
        assert before["hasLaterPcm"] is False, before
        advance_ms = int(remaining) + 5
        app.page.evaluate("elapsed => { window.__deliveryClockAdvanceMs = (window.__deliveryClockAdvanceMs ?? 0) + elapsed; }", advance_ms)
        app.fast_forward(advance_ms / 1000)
    sent = _audio(app)
    assert any(m["turn_id"] == later and m["phase"] == "end" for m in sent), sent
    assert next(i for i, m in enumerate(sent) if m["turn_id"] == earlier and m["phase"] == "end") < next(
        i for i, m in enumerate(sent) if m["turn_id"] == later and m.get("pcm")
    )
    assert app.page.evaluate("id => audioTurnOutbox.get(id)?.undelivered === false", earlier)


def _unconfirmed_in_order(app: AppHarness, count: int) -> dict[str, list[dict[str, object]]]:
    app.page.evaluate("""() => {
        if (!captureGraph?.ledger) return;
        // Delivery timers advance, but the microphone and worker stay on real time.
        // Keep DOM presses, frame marks and releases on the same capture timeline.
        const origin = performance.timeOrigin;
        Object.defineProperty(performance, "timeOrigin", {
            get: () => origin - (window.__deliveryClockAdvanceMs ?? 0),
        });
    }""")
    # All of them on one connection, which is otherwise replaced for being silent about the first.
    app.page.evaluate("() => { replaceConnection = () => {}; }")
    first, frames = _finish_on_wire(app, _release(app, request_checkpoint=True))
    originals = {first: frames}
    previous = first
    for _ in range(count - 1):
        if not app.page.evaluate("() => !!captureGraph?.ledger"):
            turn_id, messages = _capture(app)
        else:
            app.receive({"type": "audio_turn_received", "turn_id": previous})
            turn_id = _release(app, request_checkpoint=True)
            _advance_to_bound(app, previous, turn_id, require_blocked=len(originals) == 1)
            _, messages = _finish_on_wire(app, turn_id)
        originals[turn_id] = messages
        previous = turn_id
    return originals


@pytest.mark.fake_clock
def test_native_successor_reaches_the_wire_at_the_earlier_attempts_bound(app: AppHarness) -> None:
    _live(app)
    assert app.page.evaluate("() => !!captureGraph?.ledger"), "not the v62 ordered sender"
    earlier, _ = _capture(app)
    app.receive({"type": "audio_turn_received", "turn_id": earlier})
    later = _release(app)
    _advance_to_bound(app, earlier, later)
    _finish_on_wire(app, later)
    assert app.page.locator("[data-voice-undelivered-retry]").count() == 0


def _stored(app: AppHarness) -> list[dict[str, object]]:
    """Read both stores after committed writes, without an async poll predicate."""
    records = app.page.evaluate(
        """async () => {
            await audioTurnOutboxHydration;
            while (audioTurnStorageOperations.size) {
                await Promise.all([...audioTurnStorageOperations.values()]);
            }
            const db = await audioTurnStorageDatabase;
            if (!db) throw new Error("the test requires durable storage");
            const legacy = await new Promise((resolve, reject) => {
                const transaction = db.transaction(["turns", "partials"], "readonly");
                const records = [];
                for (const name of ["turns", "partials"]) {
                    const request = transaction.objectStore(name).getAll();
                    request.onsuccess = () => records.push(...request.result.map(
                        (record) => ({...record, store: name}),
                    ));
                }
                transaction.oncomplete = () => resolve(records);
                transaction.onabort = () => reject(transaction.error);
                transaction.onerror = () => reject(transaction.error);
            });
            await captureRecoveryStore.flush();
            const published = await captureRecoveryStore.publications();
            const drafts = captureRecoveryStore.items().filter(item => item.durable);
            return [...legacy, ...published.map(row => ({...row, turn_id:row.id,
                store:row.manualOnly && !audioTurnOutbox.get(row.id)?.manualReplay ? 'partials' : 'turns',
                messages:completeAudioTurnMessages(row.id, row.pcm, row.session).map(message =>
                    message.phase === 'begin' ? {...message, ...row.onset,
                        ...(row.captureMode ? {capture_mode:row.captureMode} : {})} : message)})),
                ...drafts.map(({record}) => ({...record, turn_id:record.id, store:'partials'}))];
        }""",
    )
    return cast("list[dict[str, object]]", records)


def _backdate(app: AppHarness, turn_id: str, hours: int) -> None:
    """Age the real copy and its live timestamp so pagehide cannot undo the age."""
    app.page.evaluate(
        """async ({id, hours}) => {
            await Promise.all([...audioTurnStorageOperations.values()]);
            const createdAt = Date.now() - hours * 60 * 60 * 1000;
            const entry = audioTurnOutbox.get(id);
            if (entry) entry.createdAt = createdAt;
            const db = await audioTurnStorageDatabase;
            await new Promise((resolve, reject) => {
                const transaction = db.transaction(["turns", "partials"], "readwrite");
                for (const name of ["turns", "partials"]) {
                    const store = transaction.objectStore(name);
                    const request = store.get(id);
                    request.onsuccess = () => {
                        if (!request.result) return;
                        const record = request.result;
                        if (name === "turns") record.created_at = createdAt;
                        else record.createdAt = createdAt;
                        store.put(record);
                    };
                }
                transaction.oncomplete = () => resolve();
                transaction.onabort = () => reject(transaction.error);
                transaction.onerror = () => reject(transaction.error);
            });
            const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
            const native = await openRecoveryDatabase();
            try {
                await new Promise((resolve, reject) => {
                    const tx = native.transaction(['records', 'publications'], 'readwrite');
                    for (const name of tx.objectStoreNames) {
                        const store = tx.objectStore(name);
                        const request = store.get(id);
                        request.onsuccess = () => {
                            if (request.result) store.put({...request.result, createdAt});
                        };
                    }
                    tx.oncomplete = resolve;
                    tx.onabort = () => reject(tx.error);
                });
            } finally {
                native.close();
            }
        }""",
        {"id": turn_id, "hours": hours},
    )


def _restart(app: AppHarness) -> None:
    """Reopen with the same durable storage and a positively witnessed channel."""
    app.reopen()
    app.page.evaluate("""async () => {
        await audioTurnOutboxHydration;
        await captureRuntime.ready;
    }""")
    _live(app)


def _expired(app: AppHarness) -> tuple[str, list[dict[str, object]]]:
    """Capture, witness persistence, and reopen a 25-hour-old unconfirmed turn."""
    _live(app)
    turn_id, messages = _capture(app)
    assert _stored(app)[0]["messages"] == as_replayed(messages)
    _backdate(app, turn_id, 25)
    _restart(app)
    return turn_id, messages


def _settle(app: AppHarness, turn_id: str, verdict: str = "ack") -> None:
    """Deliver either of the real terminal proofs understood by the client."""
    native = app.page.evaluate("() => !!captureGraph?.ledger") is True
    session = app.page.evaluate("() => openSessionId")
    if verdict == "ack":
        receipt: dict[str, object] = {"type": "audio_turn_ack", "turn_id": turn_id, "status": "accepted"}
        if native:
            receipt.update({"acceptance": "durable_audio", "session_id": session})
        app.receive(receipt)
    else:
        app.receive(
            {
                "type": "transcript",
                "role": "user",
                "turn_id": turn_id,
                "text": "These are my recovered words.",
                "pc_id": app.peer_id(),
                "session_id": session,
            },
        )


def _clone_to_budget(app: AppHarness, turn_id: str, *, settle_native_original: bool = False) -> None:
    """Fill durable recovery with distinct copies of one completed recording."""
    native = app.page.evaluate("() => !!captureGraph?.ledger") is True
    if native:
        app.page.evaluate("""async ({id, replace}) => {
            const source = (await captureRecoveryStore.publications()).find(row => row.id === id);
            if (!source?.attempted || !source.pcm.length) throw Error('Missing the live recorded publication');
            for (let index = 1; index < (replace ? 17 : 16); index += 1) {
                if (!captureRecoveryStore.retain({type:'draft', id:`${id}-saved-${index}`,
                    owner:source.owner, session:source.session, rate:source.rate, pcm:source.pcm,
                    granted:true, disposition:'unsent-complete', continuity:'unconfirmed'})) {
                    throw Error('Could not retain the recovery fixture');
                }
            }
            if (!await captureRecoveryStore.flush()) throw Error('Recovery fixture was not committed');
        }""", {"id": turn_id, "replace": settle_native_original})
        if settle_native_original:
            _settle(app, turn_id)
        return
    app.page.evaluate(
        """async (id) => {
            const db = await audioTurnStorageDatabase;
            await new Promise((resolve, reject) => {
                const transaction = db.transaction("turns", "readwrite");
                const store = transaction.objectStore("turns");
                const request = store.get(id);
                request.onsuccess = () => {
                    const source = request.result;
                    for (let index = 1; index < 16; index += 1) {
                        const turnId = `${id}-legacy-${index}`;
                        store.put({...source, turn_id: turnId,
                            created_order: source.created_order + index,
                            messages: source.messages.map((message) => (
                                {...message, turn_id: turnId}
                            )),
                        });
                    }
                };
                transaction.oncomplete = () => resolve();
                transaction.onabort = () => reject(transaction.error);
            });
        }""",
        turn_id,
    )


class _Deliveries:
    """The outbox's posts over HTTP, each answered `status`, or held while `hold` is set."""

    def __init__(self, app: AppHarness, status: int = 202) -> None:
        self.status = status
        self.hold = False
        self.held: list[Route] = []
        self.posted: list[tuple[str, bytes]] = []
        app.page.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        self.posted.append((urlparse(request.url).path, request.post_data_buffer or b""))
        if self.hold:
            self.held.append(route)
        else:
            route.fulfill(status=self.status, content_type="application/json", body="{}")

    def release(self, status: int) -> None:
        for route in self.held:
            route.fulfill(status=status, content_type="application/json", body="{}")
        self.held = []

    def wait(self, app: AppHarness, count: int = 1) -> None:
        for _ in range(60):
            if len(self.posted) >= count:
                return
            app.page.wait_for_timeout(100)
        assert len(self.posted) >= count, [path for path, _ in self.posted]


def _pcm(messages: list[dict[str, object]]) -> bytes:
    """The recording a turn's frames carry."""
    return b"".join(base64.b64decode(cast("str", m["pcm"])) for m in messages if m.get("pcm"))


def _sent_over_http(app: AppHarness, deliveries: _Deliveries, turn_id: str,
                    messages: list[dict[str, object]]) -> None:
    """The kept turn went to its own conversation, under its own id, exactly as recorded."""
    deliveries.wait(app)
    session = app.page.evaluate("() => openSessionId")
    assert deliveries.posted[0] == (f"/api/sessions/{session}/voice-turns/{turn_id}", _pcm(messages)), (
        deliveries.posted[0][0], len(deliveries.posted[0][1]), len(_pcm(messages)),
    )


_CARDS = "[data-voice-unsent], [data-voice-kept-for], [data-voice-kept-publication]"


def _hold_storage_open_on_next_reopen(app: AppHarness) -> None:
    """Pause the next page's IndexedDB open until the test releases it."""
    app.page.context.add_init_script(
        """
        (() => {
          const open = indexedDB.open.bind(indexedDB);
          let release = null;
          window.__voiceStorageOpenHeld = new Promise((resolve) => { release = resolve; });
          window.__releaseVoiceStorageOpen = () => release();
          indexedDB.open = (...args) => {
            const request = open(...args);
            let success = null;
            Object.defineProperty(request, "onsuccess", {
              configurable: true,
              get: () => success,
              set: (handler) => {
                success = handler;
                request.addEventListener("success", (event) => {
                  void window.__voiceStorageOpenHeld.then(() => handler.call(request, event));
                }, {once: true});
              },
            });
            return request;
          };
        })();
        """,
    )


def test_expired_completed_audio_is_sent_by_the_outbox_not_replayed_on_the_channel(
    app: AppHarness,
) -> None:
    """A working channel cannot silently erase or replay day-old speech: the outbox sends it,
    once, exactly as recorded, and lets it go once the server has it."""
    deliveries = _Deliveries(app, status=503)
    turn_id, original = _expired(app)
    probe_id, probe = _capture(app)
    assert probe, "the open channel never demonstrated that it could carry audio"
    _settle(app, probe_id)
    app.page.wait_for_timeout(500)
    assert not [message for message in _audio(app) if message["turn_id"] == turn_id]

    _sent_over_http(app, deliveries, turn_id, original)
    (record,) = _stored(app)
    assert record["turn_id"] == turn_id
    assert record["messages"] == as_replayed(original)
    assert app.page.locator(_CARDS).count() == 0

    deliveries.status = 202
    app.page.evaluate("() => voiceOutbox.retryNow()")
    app.page.wait_for_function("() => unresolvedAudioTurnCount() === 0", timeout=5000)
    assert _stored(app) == []
    assert {body for _, body in deliveries.posted} == {_pcm(original)}
    count = len(deliveries.posted)
    app.page.wait_for_timeout(2500)
    assert len(deliveries.posted) == count, "an accepted message was sent again"
    assert not [message for message in _audio(app) if message["turn_id"] == turn_id]


def test_persisting_a_fresh_turn_keeps_an_expired_delivery_in_flight(
    app: AppHarness,
) -> None:
    """An unrelated write cannot cancel the outbox's delivery that still awaits the server."""
    deliveries = _Deliveries(app)
    deliveries.hold = True
    turn_id, original = _expired(app)
    deliveries.wait(app)

    fresh_id, _ = _capture(app)
    assert fresh_id != turn_id
    assert turn_id in {record["turn_id"] for record in _stored(app)}, (
        "persisting a fresh turn dropped the recording whose delivery is in flight"
    )
    deliveries.release(202)
    app.page.wait_for_function(
        "(id) => !unsentAudioTurnDrafts.has(id) && !audioTurnOutbox.has(id)", arg=turn_id, timeout=5000,
    )
    assert turn_id not in {record["turn_id"] for record in _stored(app)}
    assert deliveries.posted == [(f"/api/sessions/{app.page.evaluate('() => openSessionId')}"
                                  f"/voice-turns/{turn_id}", _pcm(original))]


@pytest.mark.fake_clock
def test_nine_unconfirmed_completed_turns_remain_recoverable(app: AppHarness) -> None:
    """Displacing the oldest replay copy must not evict its recorded words: the outbox sends
    that one over HTTP, and the channel replays the rest."""
    deliveries = _Deliveries(app, status=503)
    _live(app)
    originals = _unconfirmed_in_order(app, 9)
    records = _stored(app)
    assert {record["turn_id"] for record in records} == set(originals), (
        "the ninth completed turn erased an unconfirmed recording"
    )
    oldest = next(iter(originals))
    _restart(app)
    records = _stored(app)
    assert {record["turn_id"] for record in records} == set(originals)
    assert all(
        record["messages"] == as_replayed(originals[str(record["turn_id"])]) for record in records
    )
    _sent_over_http(app, deliveries, oldest, originals[oldest])
    assert {path for path, _ in deliveries.posted} == {deliveries.posted[0][0]}, (
        "the outbox sent a turn the channel replays"
    )
    assert not [message for message in _audio(app) if message["turn_id"] == oldest]
    replayed = [
        message["turn_id"] for message in _audio(app) if message["phase"] == "end"
    ]
    assert replayed == list(originals)[1:]


@pytest.mark.parametrize("verdict", ["ack", "transcript"])
def test_late_server_settlement_removes_recovery_audio_and_its_bubble(
    app: AppHarness,
    verdict: str,
) -> None:
    """An old recovery entry the outbox is still sending must not survive the server's durable
    proof, nor be sent again after it."""
    deliveries = _Deliveries(app, status=503)
    turn_id, original = _expired(app)
    _sent_over_http(app, deliveries, turn_id, original)
    assert len(_stored(app)) == 1
    _settle(app, turn_id, verdict)
    assert _stored(app) == []
    count = len(deliveries.posted)
    _restart(app)
    app.page.wait_for_timeout(2500)
    assert len(deliveries.posted) == count, "a settled recording was sent again"
    assert _audio(app) == []


@pytest.mark.parametrize("kind", ["completed", "partial"])
def test_unsent_speech_that_is_let_go_leaves_no_audio(app: AppHarness, kind: str) -> None:
    """A completed recording the server will never take (its conversation deleted), and a
    partial the owner never released, leave nothing on the device and are never sent again."""
    deliveries = _Deliveries(app, status=410)
    if kind == "completed":
        turn_id, original = _expired(app)
        _sent_over_http(app, deliveries, turn_id, original)
    else:
        _live(app)
        app.page.evaluate("""() => {
            const store = captureRecoveryStore, retain = store.retain.bind(store);
            window.__retained = [];
            store.retain = (effect) => {
                window.__retained.push({id: effect.id, disposition: effect.disposition,
                    sound: Array.from(effect.pcm ?? []).some((sample) => sample !== 0)});
                return retain(effect);
            };
        }""")
        turn_id = _start(app)
        app.page.evaluate(
            """() => document.dispatchEvent(new CustomEvent(
                "therapy:voice-end", {detail: {lifecycle: true}},
            ))""",
        )
        app.page.wait_for_function("() => window.__retained.length > 0", timeout=5000)
        retained = app.page.evaluate("() => window.__retained")
        assert retained == [{"id": turn_id, "disposition": "unsent-partial", "sound": True}], retained
        app.page.wait_for_timeout(500)
        assert deliveries.posted == [], "a partial the owner never released was sent"
    app.page.wait_for_function("() => unresolvedAudioTurnCount() === 0", timeout=5000)
    assert _stored(app) == []
    count = len(deliveries.posted)
    _restart(app)
    app.page.wait_for_timeout(2500)
    assert len(deliveries.posted) == count
    assert app.page.locator(_CARDS).count() == 0
    assert _audio(app) == []


def test_a_failed_delete_after_delivery_keeps_the_recording_for_the_next_open(
    app: AppHarness,
) -> None:
    """A durable delete that fails after the server took the recording loses nothing: the next
    open sends it again under the same id, which the server takes as the same message."""
    deliveries = _Deliveries(app, status=503)
    turn_id, original = _expired(app)
    _sent_over_http(app, deliveries, turn_id, original)
    app.page.evaluate(
        """(id) => {
            const remove = IDBObjectStore.prototype.delete;
            IDBObjectStore.prototype.delete = function (key) {
                if (this.name === 'publications' && key === id) this.transaction.abort();
                return remove.call(this, key);
            };
        }""",
        turn_id,
    )
    deliveries.status = 202
    count = len(deliveries.posted)
    app.page.evaluate("() => voiceOutbox.retryNow()")
    deliveries.wait(app, count + 1)
    app.page.wait_for_timeout(500)
    assert turn_id in {record["turn_id"] for record in _stored(app)}, (
        "the recording was gone although its delete never committed"
    )

    count = len(deliveries.posted)
    _restart(app)
    deliveries.wait(app, count + 1)
    assert deliveries.posted[-1] == deliveries.posted[0], "the next open did not send the same message"
    app.page.wait_for_function("() => unresolvedAudioTurnCount() === 0", timeout=5000)
    assert _stored(app) == []


def test_a_full_unresolved_budget_pauses_new_recordings_until_the_outbox_delivers(
    app: AppHarness,
) -> None:
    """Admission pauses instead of making room by losing speech, until the server takes the
    kept recordings."""
    deliveries = _Deliveries(app, status=503)
    _live(app)
    turn_id, original = _capture(app)
    assert _stored(app)[0]["messages"] == as_replayed(original)
    # The acceptance frontier has separate coverage. Fill all sixteen slots with
    # drafts here so the test can isolate admission after freeing a storage slot.
    _clone_to_budget(app, turn_id, settle_native_original=True)
    assert len(_stored(app)) == 16
    _restart(app)
    before = _audio(app)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
            "therapy:voice-start", {detail: {mode: "tap"}},
        ))""",
    )
    app.page.wait_for_timeout(500)
    assert _audio(app) == before, (
        "a full recovery budget still admitted a new recording"
    )
    assert not app.page.evaluate("() => captureActive")
    pause = app.page.locator("[data-voice-storage-full]")
    assert pause.count() == 1
    assert pause.is_visible()
    copy = pause.inner_text().lower()
    assert "sent" in copy, copy
    assert "discard" not in copy, f"the pause offers a Discard that does not exist: {copy!r}"
    assert "resend" not in copy, f"the pause offers a Resend that does not exist: {copy!r}"
    assert len(_stored(app)) == 16, "capacity was enforced by eviction"
    deliveries.status = 202
    app.page.evaluate("() => voiceOutbox.retryNow()")
    app.page.wait_for_function("() => unresolvedAudioTurnCount() === 0", timeout=8000)
    assert len({path for path, _ in deliveries.posted}) == 16
    assert {body for _, body in deliveries.posted} == {_pcm(original)}
    assert _stored(app) == []
    assert app.page.locator("[data-voice-storage-full]").count() == 0
    new_id, _ = _capture(app)
    assert new_id != turn_id


def test_budget_refusal_keeps_the_push_sender_trackless(app: AppHarness) -> None:
    """The Companion listener cannot open RTP after admission rejects a press."""
    _live(app)
    turn_id, _ = _capture(app)
    _clone_to_budget(app, turn_id)
    _restart(app)

    app.page.locator("#mic").click()
    # The refused press's pre-roll ends when its producer answers the stop; the
    # track-processor producer answers after its 100 ms capture-time margin.
    app.page.wait_for_function(
        """() => captureGraph?.ledger
            ? nativeRows.size === 0 && document.querySelector('[data-voice-storage-full]')
              && document.getElementById('mic').getAttribute('aria-pressed') === 'false'
            : captureStreamMode === 'idle' && captureActive === false""",
        timeout=3_000,
    )
    rejected = app.page.evaluate(
        """() => ({
            requested: voiceInputRequested,
            trackEnabled: micTrack?.enabled,
            senderTrackNull: micSender?.track == null,
            captureActive: captureGraph?.ledger ? nativeRows.size !== 0 : captureActive,
            pressed: document.getElementById("mic")?.getAttribute("aria-pressed"),
        })""",
    )
    assert rejected == {
        "requested": False,
        "trackEnabled": False,
        "senderTrackNull": True,
        "captureActive": False,
        "pressed": "false",
    }, "admission refusal exposed or enabled the push microphone"


def test_admission_waits_for_durable_recovery_hydration(app: AppHarness) -> None:
    """A press cannot race sixteen durable turns into a seventeenth recording."""
    _live(app)
    turn_id, _ = _capture(app)
    _clone_to_budget(app, turn_id)
    assert len(_stored(app)) == 16
    _hold_storage_open_on_next_reopen(app)
    app.reopen()

    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
            "therapy:voice-start", {detail: {mode: "tap"}},
        ))""",
    )
    app.page.wait_for_timeout(300)
    assert not app.page.evaluate("""() => captureGraph?.ledger
        ? nativeRows.get(nativeGesture)?.policyAdmitted === true : captureActive"""), (
        "capture started before durable recovery finished loading"
    )
    app.page.evaluate("() => window.__releaseVoiceStorageOpen()")
    app.page.evaluate("""async () => {
        await audioTurnOutboxHydration;
        await captureRuntime.ready;
    }""")
    app.page.wait_for_function("() => document.querySelector('[data-voice-storage-full]')", timeout=3000)
    assert app.page.evaluate("() => captureGraph?.ledger ? nativeGesture : audioTurnId") is None
    assert app.page.locator("[data-voice-storage-full]").count() == 1
    assert len(_stored(app)) == 16


def test_a_released_press_is_not_started_after_hydration_finishes(
    app: AppHarness,
) -> None:
    """Hydration latency cannot resurrect a gesture that already ended."""
    _hold_storage_open_on_next_reopen(app)
    app.reopen()
    app.page.evaluate(
        """() => {
            document.dispatchEvent(new CustomEvent(
                "therapy:voice-start", {detail: {mode: "tap"}},
            ));
            document.dispatchEvent(new CustomEvent(
                "therapy:voice-end", {detail: {cancelled: false}},
            ));
        }""",
    )
    app.page.evaluate("() => window.__releaseVoiceStorageOpen()")
    app.page.evaluate("() => audioTurnOutboxHydration")
    app.page.wait_for_timeout(300)
    assert not app.page.evaluate("() => captureActive"), (
        "hydration resurrected a recording after its gesture ended"
    )
    assert app.page.evaluate("() => audioTurnId") is None


def test_failed_live_outbox_entries_offer_discard_without_reload(
    app: AppHarness,
) -> None:
    """Sixteen exhausted deliveries must leave a way to free one budget slot."""
    _live(app)
    turn_id, _ = _capture(app)
    app.page.evaluate(
        """(id) => {
            const source = audioTurnOutbox.get(id);
            for (let index = 1; index < 16; index += 1) {
                const turnId = `${id}-failed-${index}`;
                audioTurnOutbox.set(turnId, {
                    ...source,
                    turnId,
                    ledger: false,
                    messages: source.messages.map((message) => ({...message, turn_id: turnId})),
                    pendingBubble: null,
                    deliveryTimer: null,
                    ackTimer: null,
                    resolutionTimer: null,
                    ackChannel: null,
                    ackResends: 0,
                    undelivered: false,
                });
                settleUndeliveredAudioTurn(turnId);
            }
            settleUndeliveredAudioTurn(id);
        }""",
        turn_id,
    )
    assert app.page.evaluate("() => unresolvedAudioTurnCount()") == 16
    discard = app.page.locator("[data-voice-undelivered-discard]")
    assert discard.count() == 16, "failed live attempts offered retry but no discard"

    app.page.locator(f'[data-voice-undelivered-discard="{turn_id}"]').click()
    app.page.wait_for_function("() => unresolvedAudioTurnCount() === 15")
    assert turn_id not in {record["turn_id"] for record in _stored(app)}
    new_id, _ = _capture(app)
    assert new_id != turn_id


def test_storage_pause_is_not_history_and_survives_transcript_rebuild(
    app: AppHarness,
) -> None:
    """Admission state is chrome, not a settled turn, and redraws after history."""
    _live(app)
    turn_id, _ = _capture(app)
    _clone_to_budget(app, turn_id)
    _restart(app)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
            "therapy:voice-start", {detail: {mode: "tap"}},
        ))""",
    )
    app.page.wait_for_function(
        "() => document.querySelector('[data-voice-storage-full]') !== null",
    )

    app.page.evaluate(
        """() => {
            const sessionId = openSessionId || "history-under-test";
            setOpenSession(sessionId);
            historyLoaded = false;
            renderHistoryOnce(sessionId, [{
                role: "assistant",
                text: "Server-only history marker",
                language: "en",
            }], false);
        }""",
    )
    assert "Server-only history marker" in app.page.locator("#chat").inner_text(), (
        "the pause notice was counted as a settled history turn"
    )
    pause = app.page.locator("[data-voice-storage-full]")
    assert pause.count() == 1, "transcript replacement dropped the active pause notice"
    assert pause.is_visible()


def test_expiry_is_checked_before_a_live_channel_replays_the_outbox(
    app: AppHarness,
) -> None:
    """A page left alive overnight must obey the same bound as a restarted page: the expired
    turn goes to the outbox, not back on the channel."""
    deliveries = _Deliveries(app, status=503)
    _live(app)
    turn_id, original = _capture(app)
    assert len(_stored(app)) == 1
    _backdate(app, turn_id, 25)
    if app.page.evaluate("() => !!captureGraph?.ledger"):
        app.page.evaluate("""() => {
            const now = Date.now.bind(Date);
            Date.now = () => now() + 25*60*60*1000;
        }""")
    app.close_channel()
    app.page.evaluate("() => window.Reconnect.stop()")
    _live(app)
    app.page.wait_for_timeout(500)
    assert not [message for message in _audio(app) if message["turn_id"] == turn_id], (
        "a reconnect replayed expired audio from the still-live outbox"
    )
    _sent_over_http(app, deliveries, turn_id, original)
    assert len(_stored(app)) == 1
