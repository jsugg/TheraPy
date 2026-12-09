"""AC-8 — an answer already being written survives the owner backgrounding the app.

AC-8 asks for a push when an assistant reply is generated while the app is in
the background. Before any of that can be built there has to *be* a reply, and
there was not: the client tears the peer down the moment the page goes hidden
(`app.js:2742-2762`), and `on_client_disconnected` used to cancel the pipeline
immediately, which killed the model call answering the owner mid-sentence. So
the owner spoke, switched away, and the answer died with the connection.

That is what this test pins, and it is deliberately NOT a push test: no FCM, no
service worker, no notification. Push is AC-8b-8d and it is unbuildable while
the thing it would carry does not exist, so this is the first red AC-8 owes.

**What counts as the answer surviving.** Not that the model produced tokens
somewhere — that the finished turn is *durable and retrievable*, which is the
standing ruling for AC-8: detach the full turn, TTS included, so the reply is
ready in both text and audio when the owner comes back. So the question is asked
through the app's own read API, the same surface the review UI uses: a stored
`assistant` turn, with text, with archived audio of its own.

**Why the audio is read through the app's API.** Both were tried. The journal is
SQLite in WAL mode, and WAL's shared-memory index is mapped by every connection;
the e2e lane shares `.e2e-tmp` between the host and the container over virtiofs,
so a test polling that live database from the host raced a mapping the server
held inside the VM. It killed the server with SIGBUS mid-reply — `Fatal Python
error: Bus error`, in `_Transaction.__enter__` — four runs out of four, and the
red those runs produced was the harness, not the product. Asking over HTTP
keeps the WAL mapping inside the app's VM. The publisher check also runs
inside that VM, using one read-only query after the WAV is retrieved.

**G-8 positive witness.** "The answer did not survive" must not be satisfiable
by an utterance that never reached the model at all. So the page is not
backgrounded on a timer: the run waits for `llm.attempt_started` with
`operation=reply` in the server's log, which is emitted after the durable
pre-dispatch commit and therefore means a model call is committed and in flight,
and hides the page at that moment. The absence asserted afterwards has a
positive witness that the work existed to be abandoned.

**Why it cannot pass vacuously.** A model that finished before the page hid
would make the assertion trivially true. So at the instant of hiding the run
asserts that no `llm.attempt` for that reply has completed yet. If that ever
fails, the test reports a missed window rather than a green it did not earn.

**G-17 observation windows.**

- *Witness window* — opens when the microphone is released, closes
  `_MODEL_START_BUDGET_MS` later. STT has to finish before the model call
  starts, and how long that takes is not this test's business to predict.
- *The AC's own window* — opens the instant the page is made hidden, which is
  itself gated on the model call being in flight, and closes `_ANSWER_BUDGET_MS`
  (240s) later. Inside it, the read API must show that the conversation has
  an `assistant` turn with non-empty text and its own archived audio. The
  original reply attempt must succeed during detach, and the publication of
  that row's audio must name the original peer and client turn.

No part of the audio path is replaced. The in-page audio source stands in for
the microphone driver only, which the voice-messaging spec explicitly permits;
capture, transport, STT, the model, TTS and the data channel are the real thing.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, cast

import pytest
from playwright.sync_api import CDPSession, Page
from playwright.sync_api import Error as PlaywrightError

from tests.suites.e2e.carrier_guards import model_start_observation_s
from tests.suites.e2e.test_voice_real_pipeline import (
    say_the_sentence,
    start_new_conversation,
    watch_the_wire,
)
from tests.utils import container_files
from tests.utils.gate_marker import GateMarker
from tests.utils.server_events import JsonRecord
from tests.utils.type_contracts import CdpCommands
from therapy.database import database_path

#: AC-8's own window: how long after the page is hidden the durable answer —
#: text plus its own archived audio — has to land through the read API. It
#: bounds the detach finish the pipeline caps at `_ANSWER_MAY_OUTLIVE_THE_OWNER_S`
#: (raised 30->60 at fe92f7d as a 450-char reply finishes in ~26s, up to ~50s
#: under load; raised 60->240 on 2026-08-23 after the reply-model call measured
#: >=40s on 5-14% of samples, max 174s, and 174 detached waits timed out against
#: 126 successes clipped at exactly 60s). This is NOT AC-8b's `_PUSH_BUDGET_S`,
#: which governs only the server-send -> push-landed gap over an already-finished
#: answer — what an earlier draft of this comment mistook for the whole
#: reply-to-push path.
#: This window must be >= the pipeline's own detach grace
#: (`_ANSWER_MAY_OUTLIVE_THE_OWNER_S`, 240s): a reply that legitimately takes up
#: to that long to finish must not fail the test just because the observation
#: gave up first.
_ANSWER_BUDGET_MS = 240_000

#: How long the model call is allowed to take to start after the microphone is
#: released. STT has to finish first, so this is not instant.
_MODEL_START_BUDGET_MS = round(model_start_observation_s() * 1000)

#: How often the log and the read API are consulted. Both are cheap, and neither
#: touches anything the server holds mapped.
_POLL_S = 0.5

#: How often the log is consulted while waiting for the reply call to appear.
#: A measured reply spans 94ms between `llm.attempt_started` and `llm.attempt`
#: on an uncontended box, so `_POLL_S` cannot be relied on to sample inside it
#: and the witness reads "already finished". A period shorter than the window is
#: guaranteed to land in it; this one is read through `_LogTail` so 40 polls a
#: second cost no CPU on the box running the pipeline being measured.
_WITNESS_POLL_S = 0.025


def logged_events(log_path: Path) -> list[tuple[str, str, str]]:
    """Every event the server has logged, in order, as (name, operation, outcome).

    A plain sequential read of an append-only text file. No SQLite, no mapping,
    nothing the server holds open in shared memory — which is the entire reason
    the log is what gets read here. See the module docstring.
    """
    if not log_path.exists():
        return []
    found: list[tuple[str, str, str]] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue  # a line still being written; it will be read next poll
        name = record.get("event.name")
        if isinstance(name, str):
            found.append(
                (name, str(record.get("operation", "")), str(record.get("outcome", "")))
            )
    return found


class _LogTail:
    """Read the structured server log forward without re-parsing."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._offset = 0
        self.events: list[JsonRecord] = []

    def read(self) -> list[JsonRecord]:
        """Every event so far, having parsed only what arrived since the last call."""
        if not self._log_path.exists():
            return self.events
        with self._log_path.open("rb") as handle:
            handle.seek(self._offset)
            chunk = handle.read()
        # Stop at the last newline: a record still being written is not yet a
        # record, and the next poll reads it whole.
        complete = chunk.rfind(b"\n") + 1
        if not complete:
            return self.events
        self._offset += complete
        for line in chunk[:complete].decode("utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                decoded: object = json.loads(line)
            except ValueError:
                continue
            if isinstance(decoded, dict):
                record = cast("JsonRecord", decoded)
                if isinstance(record.get("event.name"), str):
                    self.events.append(record)
        return self.events


_REPLY_ID = ("service.instance.id", "trace_id", "span_id", "turn_id")


def _is_reply_start(record: JsonRecord) -> bool:
    return (
        record.get("event.name") == "llm.attempt_started"
        and record.get("operation") == "reply"
        and all(record.get(key) for key in (*_REPLY_ID, "pc_id"))
    )


def _is_reply_terminal(record: JsonRecord, start: JsonRecord) -> bool:
    return (
        record.get("event.name") == "llm.attempt"
        and record.get("operation") == "reply"
        and all(record.get(key) == start[key] for key in _REPLY_ID)
    )


class ReplyDetachment(NamedTuple):
    session_id: str | None
    terminal_after_detach: object = None
    completed: bool = False
    events: tuple[str, ...] = ()

    @property
    def witnessed(self) -> bool:
        return self.session_id is not None


def original_reply_detachment(
    records: Sequence[JsonRecord], start: JsonRecord
) -> ReplyDetachment:
    """Follow the original attempt and its peer from the pre-hide start."""
    tail = records[records.index(start) + 1 :]
    limit = len(tail)
    terminal_at = next(
        (i for i, record in enumerate(tail) if _is_reply_terminal(record, start)),
        limit,
    )
    same_worker = [
        (i, record)
        for i, record in enumerate(tail)
        if record.get("service.instance.id") == start["service.instance.id"]
    ]
    peer_events = [
        (i, record)
        for i, record in same_worker
        if record.get("pc_id") == start["pc_id"]
    ]
    detach_at = next(
        (
            i
            for i, record in peer_events
            if record.get("event.name") == "voice.answer_detached"
            and record.get("outcome") == "started"
            and isinstance(record.get("session_id"), str)
        ),
        limit,
    )
    if detach_at >= terminal_at:
        return ReplyDetachment(None)

    session_id = cast("str", tail[detach_at]["session_id"])
    detach_events = [
        (i, record)
        for i, record in peer_events
        if i >= detach_at
        and record.get("session_id") == session_id
        and record.get("event.name") == "voice.answer_detached"
    ]
    detach_done = next(
        (i for i, record in detach_events if record.get("outcome") == "success"),
        limit,
    )
    departed = next(
        (
            i
            for i, record in peer_events
            if record.get("event.name") == "voice.departure"
            and record.get("outcome") == "completed"
        ),
        limit,
    )
    terminal = tail[terminal_at].get("outcome") if terminal_at < limit else None
    diagnostics = dict(detach_events)
    diagnostics.update(
        (i, record)
        for i, record in same_worker
        if record.get("event.name") == "voice.reply_stopped"
    )
    if terminal_at < limit:
        diagnostics[terminal_at] = tail[terminal_at]
    return ReplyDetachment(
        session_id,
        terminal,
        terminal == "success"
        and terminal_at < detach_done < limit
        and terminal_at < departed,
        tuple(
            f"{record['event.name']}:{record.get('outcome')}"
            for _, record in sorted(diagnostics.items())
        ),
    )


def _get_json(url: str) -> dict[str, object]:
    """One read through the app's own API; a refusal is not an answer."""
    try:
        with urllib.request.urlopen(url, timeout=10) as response:  # noqa: S310
            decoded: object = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, ValueError):
        return {}
    if not isinstance(decoded, dict):
        return {}
    return cast("dict[str, object]", decoded)


def _rows(payload: dict[str, object], key: str) -> list[dict[str, object]]:
    """The list of objects under `key`, or nothing if the shape is not that."""
    listed = payload.get(key)
    if not isinstance(listed, list):
        return []
    return [
        cast("dict[str, object]", row)
        for row in cast("list[object]", listed)
        if isinstance(row, dict)
    ]


class _StoredAnswer(NamedTuple):
    """A finished assistant turn, as the app's own read API reports it."""

    session_id: str
    turn_id: int
    owner_turn_ids: tuple[int, ...]


def _finished_answer(
    base_url: str,
    *,
    ignoring: set[str],
    session_id: str | None,
) -> _StoredAnswer | None:
    """The stored assistant turn of this run's conversation, once there is one.

    Asked entirely through the read API. `ignoring` holds the conversations that
    existed before this run started, so nothing an earlier test left behind can
    answer for this one.
    """
    for session in _rows(_get_json(f"{base_url}/api/sessions"), "sessions"):
        identifier = str(session.get("id", ""))
        if (
            not identifier
            or identifier in ignoring
            or (session_id and session_id != identifier)
        ):
            continue
        turns = _rows(_get_json(f"{base_url}/api/sessions/{identifier}"), "turns")
        owner = tuple(
            int(cast("int", turn["id"]))
            for turn in turns
            if turn.get("role") == "user" and isinstance(turn.get("id"), int)
        )
        for turn in turns:
            turn_id = turn.get("id")
            if not isinstance(turn_id, int):
                continue
            if (
                turn.get("role") == "assistant"
                and str(turn.get("text", "")).strip()
                and turn.get("has_audio")
            ):
                return _StoredAnswer(identifier, turn_id, owner)
    return None


def _audio_publisher(
    database: Path, answer: _StoredAnswer, client_turn_id: object
) -> str | None:
    """Return the peer recorded in the transaction that published this WAV."""
    rows = container_files.sqlite_rows(
        database,
        "SELECT session_id, client_turn_ids, published_by FROM voice_reply_publication "
        f"WHERE assistant_turn_id = {answer.turn_id:d}",
        container_only=True,
    )
    if not rows:
        return None
    ((session_id, turn_ids_json, publisher),) = rows
    if session_id != answer.session_id or not isinstance(turn_ids_json, str):
        return None
    turns: object = json.loads(turn_ids_json)
    if not isinstance(turns, list) or client_turn_id not in cast("list[object]", turns):
        return None
    # A voice claimant begins with its peer ID, followed by a claimant UUID.
    return publisher.partition(":")[0] if isinstance(publisher, str) else None


def hide_the_page(page: Page) -> tuple[CDPSession | None, str]:
    """Make the page genuinely hidden, preferring CDP over a DOM override.

    CDP is preferable because Chromium then owns the lifecycle state and the
    shipped listener sees exactly what a real background gives it. The fallback
    overrides the two getters that listener reads and dispatches the real event,
    which is the mechanism this suite already permits elsewhere.
    """
    session = page.context.new_cdp_session(page)
    commands = cast("CdpCommands", session)
    try:
        commands.send(
            "Emulation.setPageVisibilityOverride", {"visibilityState": "hidden"}
        )
        if page.evaluate("() => document.hidden === true"):
            return session, "CDP Emulation.setPageVisibilityOverride"
        commands.send(
            "Emulation.setPageVisibilityOverride", {"visibilityState": "visible"}
        )
        fallback = "CDP command returned without making document.hidden true"
    except PlaywrightError as error:
        fallback = str(error)
    session.detach()

    page.evaluate(
        """(reason) => {
          window.__forcedVisibilityState = "hidden";
          Object.defineProperty(document, "visibilityState", {
            configurable: true,
            get: () => window.__forcedVisibilityState,
          });
          Object.defineProperty(document, "hidden", {
            configurable: true,
            get: () => window.__forcedVisibilityState === "hidden",
          });
          window.__visibilityFallbackReason = reason;
          document.dispatchEvent(new Event("visibilitychange"));
        }""",
        fallback,
    )
    return None, "document visibility getters plus real visibilitychange"


@pytest.mark.browser_process_isolated
def test_an_answer_being_written_survives_the_owner_backgrounding_the_app(
    loop_aligned_speaking_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
) -> None:
    """A reply the model has started must finish, and be stored, though the owner left.

    See the module docstring for both observation windows, the positive witness,
    and why the app's own read API rather than its database is what gets asked.
    """
    page = loop_aligned_speaking_page
    watch_the_wire(page)

    # Conversations from earlier tests on this session-scoped server. Only one
    # that appears after this line can be the one this run is speaking into.
    already_there = {
        str(session.get("id", ""))
        for session in _rows(_get_json(f"{real_voice_server}/api/sessions"), "sessions")
    }

    start_new_conversation(page, real_voice_server)
    log_tail = _LogTail(real_voice_server_log_path)
    said_from = len(log_tail.read())

    say_the_sentence(page)

    # The witness window. Waiting on the model call itself, not on a duration.
    deadline = time.monotonic() + _MODEL_START_BUDGET_MS / 1000
    start: JsonRecord | None = None
    while time.monotonic() < deadline:
        records = log_tail.read()[said_from:]
        start = next((record for record in records if _is_reply_start(record)), None)
        if start is not None:
            break
        time.sleep(_WITNESS_POLL_S)

    assert start is not None, (
        "the model never started a reply for the utterance that was spoken, so "
        "there was nothing for backgrounding to abandon and this run proves "
        "nothing about AC-8. What failed is the utterance or its transcription, "
        "not the reply: no llm.attempt_started with operation=reply appeared in "
        f"{real_voice_server_log_path} within "
        f"{_MODEL_START_BUDGET_MS / 1000:.0f}s of the microphone being released."
    )

    already_done = any(
        _is_reply_terminal(record, start) for record in log_tail.read()[said_from:]
    )
    assert not already_done, (
        "the window was missed: the reply had already completed before the page "
        "was hidden, so a passing assertion below would say nothing about "
        "whether backgrounding abandons an answer. Re-run; if this persists the "
        "model is finishing faster than the log can be polled and the witness "
        "needs a tighter seam."
    )

    hidden_session, mechanism = hide_the_page(page)
    window_opened = time.monotonic()
    answer: _StoredAnswer | None = None
    detached = ReplyDetachment(None)
    while time.monotonic() - window_opened < _ANSWER_BUDGET_MS / 1000:
        detached = original_reply_detachment(log_tail.read()[said_from:], start)
        answer = _finished_answer(
            real_voice_server, ignoring=already_there, session_id=detached.session_id
        )
        if answer is not None and (
            detached.completed
            or detached.terminal_after_detach not in (None, "success")
        ):
            break
        time.sleep(_POLL_S)

    # The override has to outlive the whole window — released only now that it
    # has closed, so the page is not quietly foregrounded mid-measurement.
    if hidden_session is not None:
        hidden_session.detach()

    gate = GateMarker(
        "AC-8",
        "an-answer-in-flight-when-the-app-hides-is-stored-with-its-own-audio",
        start="the page is made hidden while the reply model call is in flight",
        end="_ANSWER_BUDGET_MS later, read API and original reply terminal",
        server=real_voice_server,
        original_reply={key: start[key] for key in (*_REPLY_ID, "pc_id")},
    )
    gate.measured.update(
        answer_budget_ms=_ANSWER_BUDGET_MS,
        hide_mechanism=mechanism,
        server_answer_events=detached.events,
        original_reply_terminal_after_detach=detached.terminal_after_detach,
    )
    gate.conjuncts.update(
        original_reply_detach_witnessed=detached.witnessed,
        original_reply_completed_after_detach=detached.completed,
    )
    gate.record({"answer_stored_with_text_and_audio": answer is not None})
    assert answer is not None, (
        "the owner backgrounded the app while their answer was being written "
        "and the answer did not survive: a reply model call was in flight when "
        f"the page was hidden via {mechanism}, and "
        f"{_ANSWER_BUDGET_MS / 1000:.0f}s later the app's own read API still "
        "reported no assistant turn with both text and archived audio. The "
        f"server logged {detached.events or 'nothing about the answer at all'}. AC-8 "
        "cannot push a reply that is never generated, so nothing further in "
        "AC-8 is reachable while this is red."
    )

    # The audio the API says is there has to actually be servable, and it has to
    # be the answer's own rather than the recording the owner made: an assistant
    # turn pointing at the owner's WAV would satisfy every check above and would
    # be nothing anyone could listen to.
    gate.witness.update(session_id=answer.session_id, answer_turn_id=answer.turn_id)
    gate.record(
        {"answer_is_not_an_owner_turn": answer.turn_id not in answer.owner_turn_ids}
    )
    assert answer.turn_id not in answer.owner_turn_ids, (
        f"the stored assistant turn {answer.turn_id} is one of the owner's own "
        f"turns {list(answer.owner_turn_ids)}, so the answer was never "
        "separately archived and what looks like a reply is the recording read "
        "back."
    )

    audio_url = (
        f"{real_voice_server}/api/sessions/{answer.session_id}"
        f"/turns/{answer.turn_id}/audio"
    )
    with urllib.request.urlopen(audio_url, timeout=30) as response:  # noqa: S310
        archived = response.read()

    gate.measured.update(archived_audio_bytes=len(archived))
    gate.record({"archived_audio_is_a_spoken_reply": len(archived) > 1024})
    assert len(archived) > 1024, (
        f"the answer's archived audio at {audio_url} came back as "
        f"{len(archived)} bytes, which is not a spoken reply. The turn was "
        "stored and its voice was not, so the owner would return to an answer "
        "they can read and cannot hear."
    )
    gate.record({"original_reply_completed_after_detach": detached.completed})
    assert detached.completed, (
        "the owner backgrounded the app while their answer was being written "
        "and the answer did not survive on the original attempt: "
        f"{detached.events!r}"
    )
    publisher = _audio_publisher(
        database_path(real_voice_server_log_path.parent), answer, start["turn_id"]
    )
    gate.measured["audio_publisher_peer"] = publisher
    gate.record({"original_peer_archived_this_reply": publisher == start["pc_id"]})
    assert publisher == start["pc_id"], (
        "the archived audio did not come from the original peer for this turn: "
        f"peer={start['pc_id']!r}, turn={start['turn_id']!r}, "
        f"assistant row={answer.turn_id}, publisher={publisher!r}"
    )
    gate.emit()
