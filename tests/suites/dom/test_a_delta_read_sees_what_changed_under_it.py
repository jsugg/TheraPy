"""A per-turn read that asks only for changes still sees every change the page shows.

A delta read's cursor moves when the read arrives, whatever its caller then draws, and
an old row can change without a new one: a reply gains its voice, a failed reply's
Try again is retired, an utterance the page waits on settles. These drive the shipped
client's own read paths (status polls, the Retry conflict, landings) against the real
endpoint over a real store, and compare the page with a fresh full read at phone widths.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_a_turn_costs_the_page_only_what_changed import (
    SESSION,
    Backend,
    land,
    matches_reload,
    new_backend,
    open_conversation,
    release_held,
)
from tests.utils.conversation_rounds import PCM, text_exchange
from tests.utils.live_reply_words import words_ahead_of_voice
from therapy.memory import MemoryStore
from therapy.memory.store import (
    _record_reconnect_failure,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


@pytest.fixture
def backend(data_dir: Path, clean_app_singletons: None) -> Iterator[Backend]:
    with new_backend(data_dir) as served:
        yield served

# What a status poll or a Retry reconciliation reads, applied the way they apply it.
READ_AND_APPLY_INTAKES = """async (session) => {
  const detail = await readConversationChanges(session, { cache: 'no-store' });
  reconcileDurableVoiceIntakeHistory(detail.voice_intakes || []);
}"""


def _history(backend: Backend, exchanges: int = 2) -> None:
    for index in range(exchanges):
        text_exchange(backend.store, SESSION, f"history {index}", f"history reply {index}")


def _generation(backend: Backend) -> str:
    return str(backend.client.get(f"/api/sessions/{SESSION}").json()["owner_generation"])


def _claim(store: MemoryStore, client_turn_id: str) -> str:
    [claim] = store.claim_pending_voice_intakes(SESSION, claimant="test", limit=1)
    assert claim.client_turn_id == client_turn_id
    assert claim.claim_token is not None
    return claim.claim_token


def _words(store: MemoryStore, client_turn_id: str, token: str) -> None:
    store.add_turn_once(
        SESSION, "user", "voice", "en", f"{client_turn_id} words",
        client_turn_id=client_turn_id, audio=PCM, voice_intake_claim=token,
    )


def _text_reply(store: MemoryStore, client_turn_id: str, token: str) -> int:
    result = store.commit_voice_reply(
        SESSION, [client_turn_id], {client_turn_id: token}, "text", "en", f"{client_turn_id} reply",
    )
    return result.turn_id


def _draw_everything(app: AppHarness, store: MemoryStore, name: str = "draws-all") -> None:
    """One more utterance, answered: its status poll applies every row it reads."""
    store.accept_voice_intake(SESSION, name, PCM, 16_000)
    app.page.evaluate(READ_AND_APPLY_INTAKES, SESSION)
    token = _claim(store, name)
    _words(store, name, token)
    _text_reply(store, name, token)
    _status_poll(app, name)


def _live_words(backend: Backend, reply: int, text: str) -> dict[str, object]:
    """What the page is sent when a reply's words go out ahead of its voice: the real
    archiver's message, stamped with the transcript generation as the live path does."""
    return {**words_ahead_of_voice(reply, SESSION, text), "owner_generation": _generation(backend)}


def _status_poll(app: AppHarness, client_turn_id: str) -> None:
    app.page.evaluate("(id) => refreshDurableVoiceStatus(id)", client_turn_id)


def _placeholder(app: AppHarness, client_turn_id: str) -> dict[str, str]:
    return app.page.evaluate(
        """(id) => ({ ...(document.querySelector(
            `#chat .msg[data-client-turn-id="${CSS.escape(id)}"]`)?.dataset || {}) })""",
        client_turn_id,
    )


def test_an_utterance_seen_in_progress_settles_at_the_next_status_poll(
    app: AppHarness, backend: Backend
) -> None:
    """Another utterance's poll carries it: the page names what it last saw in progress."""
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    store.accept_voice_intake(SESSION, "heard-nothing", PCM, 16_000)
    store.accept_voice_intake(SESSION, "heard-words", PCM, 16_000)
    app.page.evaluate(READ_AND_APPLY_INTAKES, SESSION)
    assert _placeholder(app, "heard-nothing").get("voiceTranscribing") == "true"

    assert store.finish_voice_intake("heard-nothing", "unheard", claim_token=_claim(store, "heard-nothing"))
    token = _claim(store, "heard-words")
    _words(store, "heard-words", token)
    _text_reply(store, "heard-words", token)
    _status_poll(app, "heard-words")

    assert "heard-nothing" in backend.reads[-1].query.get("intake", []), backend.reads[-1]
    assert _placeholder(app, "heard-nothing").get("voiceTranscribing") is None
    matches_reload_once_unheard_note_is_gone(app, backend)


def matches_reload_once_unheard_note_is_gone(app: AppHarness, backend: Backend) -> None:
    """An unheard note does not stay in the conversation; then the page is the reload."""
    app.page.wait_for_function(
        "() => !document.querySelector('#chat [data-voice-unheard]')", timeout=15000
    )
    matches_reload(app, backend)


def test_a_reply_whose_voice_lands_after_a_discarded_read_gets_its_voice(
    app: AppHarness, backend: Backend
) -> None:
    """The notice read moves the cursor past the reply and draws nothing; the voice still lands."""
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    reply = store.add_turn(SESSION, "assistant", "voice", "en", "Spoken reply.")
    app.receive(_live_words(backend, reply, "Spoken reply."))
    expect(app.page.locator(f'#chat .msg[data-turn-id="{reply}"]')).to_have_count(1)
    store.accept_voice_intake(SESSION, "waiting", PCM, 16_000)
    app.page.evaluate(READ_AND_APPLY_INTAKES, SESSION)
    app.page.evaluate("(id) => requestDurableVoiceNoticeStatus('other', id)", SESSION)
    assert store.set_turn_audio(SESSION, reply, PCM)

    token = _claim(store, "waiting")
    _words(store, "waiting", token)
    _text_reply(store, "waiting", token)
    _status_poll(app, "waiting")

    expect(app.page.locator(f'#chat .msg[data-turn-id="{reply}"][data-audio-url]')).to_have_count(1)
    matches_reload(app, backend)


def test_a_failed_replys_try_again_goes_once_its_question_is_answered(
    app: AppHarness, backend: Backend
) -> None:
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    question = store.add_turn(SESSION, "user", "text", "en", "Are you there?")
    with closing(sqlite3.connect(Path(store.data_dir) / "therapy-v2.db")) as connection, connection:
        connection.row_factory = sqlite3.Row
        recorded = _record_reconnect_failure(connection, SESSION, question, "en")
    assert recorded is not None
    failure = recorded[0]
    land(app, [], [failure])
    expect(app.page.locator(f'[data-retry-reply="{failure}"]')).to_have_count(1)

    assert store.retry_reconnect_failure(SESSION, question, failure)
    answer = store.add_turn(SESSION, "assistant", "text", "en", "I am here.")
    land(app, [], [answer])

    expect(app.page.locator(f'[data-retry-reply="{failure}"]')).to_have_count(0)
    _draw_everything(app, store)
    matches_reload(app, backend)


def test_retry_that_conflicts_reconciles_through_a_delta_read(
    app: AppHarness, backend: Backend
) -> None:
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    store.accept_voice_intake(SESSION, "failed-once", PCM, 16_000)
    assert store.finish_voice_intake("failed-once", "failed", claim_token=_claim(store, "failed-once"))
    app.page.route("**/voice-retry", lambda route: route.abort())
    app.page.evaluate(READ_AND_APPLY_INTAKES, SESSION)
    note = app.page.locator('[data-voice-recovery="failed-once"]')
    expect(note).to_have_count(1)

    # Another device retried it, and it was heard and answered.
    revision = int(note.evaluate("n => n.dataset.voiceRecoveryRevision"))
    assert store.retry_failed_voice_intake(SESSION, "failed-once", revision=revision) == "queued"
    token = _claim(store, "failed-once")
    _words(store, "failed-once", token)
    _text_reply(store, "failed-once", token)

    # The page asks again by itself, and finds it done.
    app.page.unroute("**/voice-retry")
    expect(note).to_have_count(0, timeout=20_000)
    assert any(read.delta for read in backend.reads[-1:]), backend.reads[-1]
    matches_reload(app, backend)


def test_a_read_answered_after_a_newer_one_loses_nothing(
    app: AppHarness, backend: Backend
) -> None:
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    text_exchange(store, SESSION, "first", "first reply")
    first = [t for t in store.session_transcript(SESSION) if t["text"] == "first reply"][0]

    backend.hold_next = 1
    _land_without_waiting(app, [cast(int, first["id"])])
    text_exchange(store, SESSION, "second", "second reply")
    second = [t for t in store.session_transcript(SESSION) if t["text"] == "second reply"][0]
    land(app, [], [cast(int, second["id"])])
    release_held(backend)

    text_exchange(store, SESSION, "third", "third reply")
    third = [t for t in store.session_transcript(SESSION) if t["text"] == "third reply"][0]
    land(app, [], [cast(int, third["id"])])
    _draw_everything(app, store)
    matches_reload(app, backend)


def _land_without_waiting(app: AppHarness, replies: list[int]) -> None:
    app.receive(
        {
            "type": "answer_landed", "landing_id": "boot:incarnation:9:held",
            "session_id": SESSION, "client_turn_ids": [], "assistant_turn_ids": replies,
        }
    )
    app.page.wait_for_timeout(200)


def test_more_unsettled_rows_than_a_delta_names_fall_back_to_a_full_read(
    app: AppHarness, backend: Backend
) -> None:
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    for index in range(40):
        text_exchange(store, SESSION, f"burst {index}", f"burst reply {index}")
    last = store.session_transcript(SESSION)[-1]
    land(app, [], [cast(int, last["id"])])
    store.accept_voice_intake(SESSION, "draws-all", PCM, 16_000)
    app.page.evaluate(READ_AND_APPLY_INTAKES, SESSION)
    assert backend.reads[-1].delta is False, backend.reads[-1]

    token = _claim(store, "draws-all")
    _words(store, "draws-all", token)
    _text_reply(store, "draws-all", token)
    _status_poll(app, "draws-all")
    matches_reload(app, backend)


def test_a_new_owner_generation_gets_a_full_read_and_the_same_page(
    app: AppHarness, backend: Backend
) -> None:
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    text_exchange(store, SESSION, "before", "before reply")
    before = store.session_transcript(SESSION)[-1]
    land(app, [], [cast(int, before["id"])])
    text_exchange(store, SESSION, "waiting", "obsolete reply")
    waiting = store.session_transcript(SESSION)[-1]
    app.page.evaluate("forgetConversationReads()")
    backend.hold_next = 1
    _land_without_waiting(app, [cast(int, waiting["id"])])
    assert backend.held
    assert not backend.reads[-1].delta
    app.page.evaluate(READ_AND_APPLY_INTAKES, SESSION)
    with closing(sqlite3.connect(Path(store.data_dir) / "therapy-v2.db")) as connection, connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS owner_restore_generation "
            "(id INTEGER PRIMARY KEY CHECK(id = 1), token TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO owner_restore_generation (id, token) VALUES (1, ?) "
            "ON CONFLICT(id) DO UPDATE SET token = excluded.token",
            ("0123456789abcdef0123456789abcdef",),
        )
        connection.execute("UPDATE turns SET text='replacement reply' WHERE id=?", (before["id"],))
        connection.execute("DELETE FROM turns WHERE id=?", (waiting["id"],))
    text_exchange(store, SESSION, "after", "after reply")
    after = store.session_transcript(SESSION)[-1]
    land(app, [], [cast(int, after["id"])])

    assert backend.reads[-1].delta is False, backend.reads[-1]
    assert backend.reads[-1].query.get("after")
    expect(app.page.locator("#chat")).to_contain_text("replacement reply")
    with app.page.expect_console_message(lambda msg: "[landing] boot:incarnation:9:held " in msg.text):
        release_held(backend)
    expect(app.page.locator("#chat")).not_to_contain_text("obsolete reply")
    _draw_everything(app, store)
    matches_reload(app, backend)


def test_a_persona_picked_in_another_tab_mid_conversation_does_not_repaint_it(
    app: AppHarness, backend: Backend
) -> None:
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    persona = backend.client.get(f"/api/sessions/{SESSION}").json()["session"]["persona"]
    other = "nico" if persona == "luna" else "luna"
    assert app.page.evaluate(
        "() => document.documentElement.classList.contains('conversation-settled')"
    ), "the picker is still offered in a conversation that holds turns"

    app.page.evaluate("(id) => localStorage.setItem('avatar', id)", other)
    for index in range(3):
        text_exchange(store, SESSION, f"after pick {index}", f"after pick reply {index}")
        reply = store.session_transcript(SESSION)[-1]
        land(app, [], [cast(int, reply["id"])])
    _draw_everything(app, store)
    matches_reload(app, backend)


def test_replies_that_never_got_their_voice_do_not_end_the_deltas(
    app: AppHarness, backend: Backend
) -> None:
    """An aborted reply keeps its words and no voice for good; history holds many."""
    store = backend.store
    for index in range(70):
        store.add_turn(SESSION, "user", "text", "en", f"asked {index}")
        store.add_turn(SESSION, "assistant", "voice", "en", f"cut short {index}")
    open_conversation(app, backend)
    opened = len(backend.reads)

    for index in range(3):
        text_exchange(store, SESSION, f"later {index}", f"later reply {index}")
        land(app, [], [cast(int, store.session_transcript(SESSION)[-1]["id"])])
    _draw_everything(app, store)

    per_turn = backend.reads[opened:]
    assert all(read.delta for read in per_turn), per_turn
    assert max(len(read.query.get("turn", [])) for read in per_turn) <= 8, per_turn
    matches_reload(app, backend)


def test_an_utterance_that_went_unheard_settles_through_a_landing_read(
    app: AppHarness, backend: Backend
) -> None:
    """Past its own polling, a landing read is the only read left to carry its outcome."""
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    store.accept_voice_intake(SESSION, "heard-nothing", PCM, 16_000)
    app.page.evaluate(READ_AND_APPLY_INTAKES, SESSION)
    assert _placeholder(app, "heard-nothing").get("voiceTranscribing") == "true"
    assert store.finish_voice_intake("heard-nothing", "unheard", claim_token=_claim(store, "heard-nothing"))

    text_exchange(store, SESSION, "meanwhile", "meanwhile reply")
    land(app, [], [cast(int, store.session_transcript(SESSION)[-1]["id"])])

    assert _placeholder(app, "heard-nothing").get("voiceTranscribing") is None
    _draw_everything(app, store)
    matches_reload_once_unheard_note_is_gone(app, backend)


@pytest.mark.fake_clock
def test_replies_whose_voice_never_comes_stop_being_named_after_the_horizon(
    app: AppHarness, backend: Backend
) -> None:
    """A call cut short leaves replies voiceless for good; reads stop asking past the horizon."""
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    for index in range(20):
        reply = store.add_turn(SESSION, "assistant", "voice", "en", f"cut short {index}")
        app.receive(_live_words(backend, reply, f"cut short {index}"))
    text_exchange(store, SESSION, "soon after", "soon after reply")
    land(app, [], [cast(int, store.session_transcript(SESSION)[-1]["id"])])
    assert len(backend.reads[-1].query.get("turn", [])) >= 20, backend.reads[-1]

    app.fast_forward(121)
    for index in range(2):
        text_exchange(store, SESSION, f"later {index}", f"later reply {index}")
        land(app, [], [cast(int, store.session_transcript(SESSION)[-1]["id"])])

    assert all(len(read.query.get("turn", [])) <= 4 for read in backend.reads[-2:]), backend.reads[-2:]


def test_a_typed_replys_voice_that_lands_behind_the_cursor_is_still_heard(
    app: AppHarness, backend: Backend
) -> None:
    """Nothing is being heard while a typed reply is voiced; a read meanwhile must not forget it."""
    store = backend.store
    _history(backend)
    open_conversation(app, backend)
    store.add_turn(SESSION, "user", "text", "en", "Typed question.")
    reply = store.add_turn(SESSION, "assistant", "voice", "en", "Typed reply.")
    app.receive(_live_words(backend, reply, "Typed reply."))
    reads = len(backend.reads)
    app.page.evaluate("(id) => requestDurableVoiceNoticeStatus('other', id)", SESSION)
    assert backend.reads[reads:], "the notice read did not read"
    assert backend.reads[-1].turns >= 1, backend.reads[-1]
    assert store.set_turn_audio(SESSION, reply, PCM)

    _draw_everything(app, store)

    expect(app.page.locator(f'#chat .msg[data-turn-id="{reply}"][data-audio-url]')).to_have_count(1)
    matches_reload(app, backend)


def test_many_standing_try_agains_do_not_end_the_deltas(
    app: AppHarness, backend: Backend
) -> None:
    """Each unanswered question can leave a failed reply with Try again; reads name few."""
    store = backend.store
    with closing(sqlite3.connect(Path(store.data_dir) / "therapy-v2.db")) as connection, connection:
        connection.row_factory = sqlite3.Row
        for index in range(70):
            question = connection.execute(
                "INSERT INTO turns (session_id, ts, role, modality, language, text, presentation_seq)"
                " VALUES (?, '2026-12-09T00:00:00+00:00', 'user', 'text', 'en', ?,"
                " (SELECT COALESCE(MAX(presentation_seq), 0) + 1 FROM turns WHERE session_id = ?))"
                " RETURNING id",
                (SESSION, f"unanswered {index}", SESSION),
            ).fetchone()["id"]
            assert _record_reconnect_failure(connection, SESSION, question, "en") is not None
    open_conversation(app, backend)
    assert app.page.locator("[data-retry-reply]").count() == 70
    opened = len(backend.reads)

    for index in range(3):
        text_exchange(store, SESSION, f"later {index}", f"later reply {index}")
        land(app, [], [cast(int, store.session_transcript(SESSION)[-1]["id"])])

    per_turn = backend.reads[opened:]
    assert all(read.delta for read in per_turn), per_turn
    assert all(len(read.query.get("turn", [])) <= 20 for read in per_turn), per_turn
