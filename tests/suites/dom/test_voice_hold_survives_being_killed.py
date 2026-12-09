"""A held voice message and the page that was still recording it.

The owner may speak for minutes while an installed PWA remains one background
decision away from being killed. The periodic local copy of a hold is dropped,
unsent, when the page dies before the release: an unfinished hold is not a
message. Normal completion and cancellation remove that copy promptly, and
losing device storage must never silence the live conversation.
"""

from __future__ import annotations

import time
from typing import cast
from urllib.parse import urlparse

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind
from tests.suites.dom.ramp_microphone import open_ramp_microphone, play

pytestmark = pytest.mark.dom


def _live(app: AppHarness) -> None:
    """Take the current peer to an open channel that can carry a turn."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _begin_hold(app: AppHarness) -> None:
    """Open a held turn through the event the dock itself emits."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "hold" } }),
        )""",
    )


def _end_hold(app: AppHarness, *, cancelled: bool = False) -> None:
    """Close or abandon a held turn through the event the dock itself emits."""
    app.page.evaluate(
        """(cancelled) => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: { cancelled } }),
        )""",
        cancelled,
    )


def _audio_turns(app: AppHarness) -> list[dict[str, object]]:
    """Return the reliable voice messages on the current channel, in order."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


def _wait_for_phase(app: AppHarness, phase: str) -> None:
    """Wait until the current channel carries one requested turn phase."""
    app.page.wait_for_function(
        """(want) => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === want)""",
        arg=phase,
        timeout=3000,
    )


#: Long enough to cover the client's two-second partial-persist batch and the
#: storage round trip after it, short enough that a genuine failure is a failure
#: rather than a hang. This is a ceiling on the wait below, not a duration it
#: spends: it returns as soon as the store agrees.
_STORAGE_SETTLE_SECONDS = 6.0


def _wait_for_partial_count(app: AppHarness, count: int) -> None:
    """Wait until the held-speech store has exactly the requested record count.

    Polled from here rather than through `page.wait_for_function`, and that is
    load-bearing. Reading IndexedDB needs an `async` page function, and an async
    predicate handed to `wait_for_function` resolves to a **Promise object**,
    which is truthy on the first poll — measured 2026-08-05: the wait returned in
    **6 ms** against an empty store. It was not waiting for anything. `evaluate`
    does await the promise, so the poll is built on that instead.
    """
    deadline = time.monotonic() + _STORAGE_SETTLE_SECONDS
    while True:
        stored = _stored_partials(app)
        if len(stored) == count:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"the held-speech store held {len(stored)} record(s) and not "
                f"{count} after {_STORAGE_SETTLE_SECONDS:g}s (ids="
                f"{[record['turn_id'] for record in stored]})",
            )
        app.page.wait_for_timeout(100)  # poll interval, not a wait for the event


def _stored_partials(app: AppHarness) -> list[dict[str, object]]:
    """Read the temporary recording identities after storage work settles."""
    records = app.page.evaluate(
        """async () => {
            await audioTurnOutboxHydration;
            await Promise.all([...audioTurnStorageOperations.values()]);
            const db = await audioTurnStorageDatabase;
            const legacy = await (db ? new Promise((resolve, reject) => {
                const tx = db.transaction(AUDIO_TURN_DRAFT_STORE, 'readonly');
                const request = tx.objectStore(AUDIO_TURN_DRAFT_STORE).getAllKeys();
                request.onsuccess = () => resolve(request.result);
                request.onerror = () => reject(request.error);
            }) : []);
            const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
            const native = await openRecoveryDatabase();
            try {
                const tx = native.transaction(['checkpoints', 'checkpoint-pcm'], 'readonly');
                const ids = await Promise.all([...tx.objectStoreNames].map(name => new Promise((resolve, reject) => {
                    const request = tx.objectStore(name).getAllKeys();
                    request.onsuccess = () => resolve(request.result);
                    request.onerror = () => reject(request.error);
                })));
                return [...new Set([...legacy, ...ids.flat().map(key => Array.isArray(key) ? key[0] : key)])]
                  .map(turn_id => ({turn_id}));
            } finally {
                native.close();
            }
        }""",
    )
    return cast("list[dict[str, object]]", records)


def _wait_for_partial(app: AppHarness) -> None:
    """Require the held speech to reach device storage as one temporary record.

    The client batches partial writes every two seconds, so this waits about that
    long — but it waits on the store holding the record, not on the clock. A sleep
    here would be both dead time and a guess at the batch it is racing.
    """
    _wait_for_partial_count(app, 1)


class _Posts:
    """Every voice message posted to the server over HTTP."""

    def __init__(self, app: AppHarness) -> None:
        self.paths: list[str] = []
        app.page.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        self.paths.append(urlparse(request.url).path)
        route.fulfill(status=202, content_type="application/json", body='{"status": "accepted"}')


_CARDS = "[data-voice-unsent], [data-voice-kept-for], [data-voice-kept-publication]"


def _assert_let_go(app: AppHarness, posts: _Posts) -> None:
    """The unfinished hold leaves the device and goes nowhere, over either path, unannounced.

    "Never sent" is a claim about a window: the restart through the store emptying, then a
    settle past the outbox's first retry.
    """
    _wait_for_partial_count(app, 0)
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=3000)
    app.page.wait_for_timeout(2500)
    assert posts.paths == [], "the app sent a hold the owner never finished"
    assert _audio_turns(app) == [], (
        "the app sent the held speech by itself, answering a sentence the owner never finished"
    )
    assert app.page.locator(_CARDS).count() == 0, "the unfinished hold was shown to the owner"
    assert (
        app.page.evaluate("() => document.querySelectorAll('.msg.assistant').length")
        == 0
    ), (
        "the held speech was answered, so it had been transcribed and treated as "
        "something the owner said"
    )


def _age_the_stored_partial(app: AppHarness, seconds: float) -> None:
    """Backdate the stored partial, as sitting on a shut phone would.

    The staleness bound is an hour, and a test cannot wait one. Only `createdAt`
    moves; the audio and the id are left exactly as the client wrote them, so what
    is under test is the bound and not a record the test invented.
    """
    app.page.evaluate(
        """async (seconds) => {
            await Promise.all([...audioTurnStorageOperations.values()]);
            async function age(db, name) {
                return new Promise((resolve, reject) => {
                    const transaction = db.transaction(name, "readwrite");
                    const store = transaction.objectStore(name);
                    const request = store.getAll();
                    request.onsuccess = () => {
                        for (const record of request.result) {
                            record.createdAt -= seconds * 1000;
                            store.put(record);
                        }
                    };
                    transaction.oncomplete = () => resolve(request.result.length);
                    transaction.onabort = () => reject(transaction.error);
                });
            }
            const db = await audioTurnStorageDatabase;
            let records = await age(db, AUDIO_TURN_DRAFT_STORE);
            const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
            const native = await openRecoveryDatabase();
            try { records += await age(native, 'checkpoints'); }
            finally { native.close(); }
            if (records !== 1) throw Error(`Expected to age one partial, aged ${records}`);
        }""",
        seconds,
    )


def _restart_and_reconnect(app: AppHarness) -> None:
    """Reopen the app, let it recover local speech, and open a fresh channel."""
    app.reopen()
    app.page.evaluate("() => audioTurnOutboxHydration")
    _live(app)


def _assert_whole_turn(messages: list[dict[str, object]]) -> None:
    """Require one complete, ordered PCM turn recovered under one id."""
    phases = [message.get("phase") for message in messages]
    assert phases[:1] == ["begin"], (
        f"the interrupted voice message returned without its opening (phases={phases})"
    )
    assert phases[-1:] == ["end"], (
        f"the interrupted voice message returned without its close (phases={phases})"
    )
    assert phases.count("begin") == phases.count("end") == 1, (
        "the interrupted voice message was duplicated or split after restart "
        f"(phases={phases})"
    )
    assert any(
        message.get("phase") == "chunk" and message.get("pcm") for message in messages
    ), "the interrupted voice message returned without the owner's recorded words"
    turn_ids = {message.get("turn_id") for message in messages}
    assert len(turn_ids) == 1, (
        "the interrupted voice message returned under ids the server cannot "
        f"dedupe (ids={turn_ids})"
    )
    assert None not in turn_ids, (
        "the interrupted voice message returned under ids the server cannot "
        f"dedupe (ids={turn_ids})"
    )
    (turn_id,) = turn_ids
    assert isinstance(turn_id, str), (
        "the interrupted voice message returned without its confirmable id"
    )
    assert turn_id, "the interrupted voice message returned without its confirmable id"
    sequences = [message.get("seq") for message in messages]
    assert sequences == list(range(len(messages))), (
        f"the interrupted voice message returned out of order (seq={sequences})"
    )


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_speech_held_when_the_app_is_killed_is_let_go_after_the_restart(
    app: AppHarness,
    kind: str,
) -> None:
    """The point: a hold the app died during is not a finished sentence.

    Sending it would answer something the owner never said, so the local copy that
    bridged the kill is dropped after the restart: not sent, not shown.
    """
    use_capture_kind(app, kind)
    posts = _Posts(app)
    _live(app)
    _begin_hold(app)
    _wait_for_partial(app)

    _restart_and_reconnect(app)
    _assert_let_go(app, posts)


def test_an_hour_old_unfinished_hold_is_let_go_too(
    app: AppHarness,
) -> None:
    """The point: age changes nothing; an unfinished hold is never replayed."""
    posts = _Posts(app)
    _live(app)
    _begin_hold(app)
    _wait_for_partial(app)
    _age_the_stored_partial(app, 2 * 60 * 60)  # the old staleness bound is one hour

    _restart_and_reconnect(app)
    _assert_let_go(app, posts)


def test_a_completed_hold_leaves_no_partial_behind(app: AppHarness) -> None:
    """The point: sent speech does not remain twice on the owner's device."""
    _live(app)
    _begin_hold(app)
    _wait_for_partial(app)

    _end_hold(app)
    _wait_for_phase(app, "end")
    _wait_for_partial_count(app, 0)

    assert _stored_partials(app) == [], (
        "the completed voice message left a second temporary recording behind"
    )


def test_an_abandoned_hold_leaves_no_speech_on_the_device(
    app: AppHarness,
) -> None:
    """The point: speech the owner abandons stays absent after a restart."""
    _live(app)
    _begin_hold(app)
    _wait_for_partial(app)

    _end_hold(app, cancelled=True)
    _wait_for_partial_count(app, 0)
    assert _stored_partials(app) == [], (
        "the abandoned voice message remained recorded on the owner's device"
    )

    _restart_and_reconnect(app)
    app.page.wait_for_timeout(200)

    assert _audio_turns(app) == [], (
        "the abandoned voice message returned after the owner came back"
    )


def test_a_hold_still_records_when_device_storage_is_unavailable(
    app: AppHarness,
) -> None:
    """The point: storage failure cannot stop a held message on a live call. The hold has sound
    (R46: a silent one is now, correctly, not recorded)."""
    app.page.add_init_script(
        """Object.defineProperty(window.indexedDB, "open", {
            configurable: true,
            value: () => {
                throw new DOMException(
                    "disabled by the DOM lane",
                    "InvalidStateError",
                );
            },
        });""",
    )
    open_ramp_microphone(app)
    app.page.evaluate("() => audioTurnOutboxHydration")
    _live(app)

    _begin_hold(app)
    _wait_for_phase(app, "begin")
    play(app, 6_400, 0)
    _end_hold(app)
    _wait_for_phase(app, "end")

    _assert_whole_turn(_audio_turns(app))
