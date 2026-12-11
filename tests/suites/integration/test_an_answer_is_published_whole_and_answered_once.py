"""An answer is published whole, once, and is the only answer its user turn gets.

C3 Part 7 and the Part 6/7 addition, at the store (and `/api/turn`'s service): a spoken
reply's publication completes the intakes it answers and records it published in one
transaction; an answer published before its completion (a legacy split) is owed work
and is completed online, once, as startup completes it; a stale claim never replaces the
archive a recovery published; and every write that answers a stored user turn goes
through one compare-and-set, so a second answer to that turn is never stored.

Each test's observation window is the store's answers to the calls it makes, in order,
on one thread: no wait is involved.
"""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest

from therapy.acceptance import AcceptanceEmbedding
from therapy.dialogue.responder import Message
from therapy.dialogue.text_turn import TextTurnService
from therapy.knowledge.context import ContextAssembler, TurnContext
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.store import StaleVoiceIntakeClaimError, VoiceReplyWriteResult

pytestmark = pytest.mark.integration

_PCM = b"\x10\x27\xf0\xd8" * 800


def _answer_being_voiced(
    store: MemoryStore, *, claimant: str = "worker", modality: str = "voice"
) -> tuple[str, str, str, VoiceReplyWriteResult]:
    """U accepted, recognized and answered in words under `claimant`'s claim, its voice
    not yet published: the session, U, the claim token and the committed reply."""
    session_id = uuid.uuid4().hex
    turn_id = str(uuid.uuid4())
    store.accept_voice_intake(session_id, turn_id, _PCM, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant=claimant)
    assert claim.claim_token is not None
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "My words.",
        client_turn_id=turn_id,
        voice_intake_claim=claim.claim_token,
    )
    reply = store.commit_voice_reply(
        session_id,
        [turn_id],
        {turn_id: claim.claim_token},
        modality,
        "en",
        "The answer.",
    )
    return session_id, turn_id, claim.claim_token, reply


def _a_note_given_while_recognized(
    store: MemoryStore,
) -> tuple[str, str, str, int]:
    """U accepted, claimed and recognized, and the intake deadline's note to it stored
    while it was (text only: no audio, so never a publication row), not yet bound to it:
    the session, U, the claim token and the note's id."""
    session_id = uuid.uuid4().hex
    turn_id = str(uuid.uuid4())
    store.accept_voice_intake(session_id, turn_id, _PCM, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert claim.claim_token is not None
    note = store.add_turn(
        session_id,
        "assistant",
        "voice",
        "en",
        "I saved your message and will answer from it.",
    )
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "Slow words.",
        client_turn_id=turn_id,
        voice_intake_claim=claim.claim_token,
    )
    return session_id, turn_id, claim.claim_token, note


def _split_stage(store: MemoryStore) -> tuple[str, str, int]:
    """A legacy split: the answer's audio row stored without its claim, the intake still
    `transcribed`, the claimant gone. The session, U and the reply's id."""
    session_id, turn_id, _claim, reply = _answer_being_voiced(store, claimant="gone")
    assert store.set_turn_audio(session_id, reply.turn_id, b"\x02\x00" * 64, 16_000)
    assert store.release_voice_intake_claims("gone") == 1
    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    assert intake.state == "transcribed", intake
    return session_id, turn_id, reply.turn_id


def _archive_digest(store: MemoryStore, session_id: str, turn_id: int) -> str:
    archive = store.turn_audio_path(session_id, turn_id)
    assert archive is not None, "no archived audio"
    return hashlib.sha256(archive.read_bytes()).hexdigest()


def _user_turn_id(store: MemoryStore, session_id: str) -> int:
    (user,) = [
        turn for turn in store.session_turns(session_id) if turn["role"] == "user"
    ]
    turn_id = user["id"]
    assert isinstance(turn_id, int)
    return turn_id


def test_a_claimed_publication_completes_its_answer_and_records_it_once(
    tmp_path: Path,
) -> None:
    """The publication that stores a spoken answer's audio completes the intake it
    answers and records it published, in one transaction: no state with the audio row
    stored and the intake still owed exists. Reddening value: the intake `transcribed`
    after the publication returned (two commits, as at `c94112c`), or no record."""
    store = MemoryStore(tmp_path)
    session_id, turn_id, claim, reply = _answer_being_voiced(store)
    before = datetime.now(UTC)

    assert store.set_turn_audio(
        session_id, reply.turn_id, b"\x02\x00" * 64, 16_000, voice_intake_claim=claim
    )

    intake = store.voice_intake(turn_id)
    assert intake is not None
    assert intake.state == "completed", f"the intake stayed {intake.state!r}"
    assert intake.pcm == b"", "the completed intake kept its recording"
    assert intake.claim_token is None
    [publication] = store.voice_reply_publications(session_id)
    assert publication.assistant_turn_id == reply.turn_id
    assert publication.session_id == session_id
    assert publication.client_turn_ids == (turn_id,)
    assert publication.published_by == "worker"
    assert datetime.fromisoformat(publication.published_at) >= before
    assert store.session_owes_voice_work(session_id) == frozenset()
    with pytest.raises(StaleVoiceIntakeClaimError):
        store.set_turn_audio(
            session_id,
            reply.turn_id,
            b"\x03\x00" * 64,
            16_000,
            voice_intake_claim=claim,
        )
    assert len(store.voice_reply_publications(session_id)) == 1


def test_a_text_reply_is_recorded_published_with_its_commit(tmp_path: Path) -> None:
    """A canonical reply in words alone completes its intake at its commit, and is
    recorded published in that same transaction. Reddening value: no record."""
    store = MemoryStore(tmp_path)
    session_id, turn_id, _claim, reply = _answer_being_voiced(store, modality="text")

    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"
    assert [
        (row.assistant_turn_id, row.client_turn_ids, row.published_by)
        for row in store.voice_reply_publications(session_id)
    ] == [(reply.turn_id, (turn_id,), "worker")]


def test_publication_discovery_pages_playable_replies_and_bound_deadline_notes(
    tmp_path: Path,
) -> None:
    """C3 R4 §1: main's durable scan is bounded, ordered and complete.

    Observation window: SQLite writes followed by three cursor reads. The first two
    pages cover each eligible assistant id once; the final read is empty. A canonical
    voice reply without audio is excluded, while a text-only deadline note becomes
    eligible only once it is bound to its user turn.
    """
    store = MemoryStore(tmp_path)
    ordinary_session, ordinary_u, _claim, ordinary = _answer_being_voiced(
        store, modality="text"
    )
    other_session, other_u, _claim, other = _answer_being_voiced(store, modality="text")
    unplayable_session, _unplayable_u, _claim, unplayable = _answer_being_voiced(store)
    note_session, note_u, note_claim, note = _a_note_given_while_recognized(store)

    first = store.push_eligible_replies(None, 2)
    assert [row.assistant_turn_id for row in first] == sorted(
        (ordinary.turn_id, other.turn_id)
    )
    assert all(row.assistant_turn_id != unplayable.turn_id for row in first)
    assert all(row.assistant_turn_id != note for row in first)

    store.answer_with_stored_reply(note_session, note, {note_u: note_claim})

    second = store.push_eligible_replies(first[-1].cursor, 2)
    combined = [*first, *second]
    identities = [row.assistant_turn_id for row in combined]
    print(
        "[publication discovery] "
        f"ids={identities} cursors={[row.cursor for row in combined]}"
    )
    assert set(identities) == {ordinary.turn_id, other.turn_id, note}
    assert len(identities) == len(set(identities))
    assert store.push_eligible_replies(second[-1].cursor, 2) == []
    discovered_note = next(row for row in combined if row.assistant_turn_id == note)
    assert discovered_note.session_id == note_session
    assert discovered_note.client_turn_ids == (note_u,)
    assert discovered_note.eligible_at
    assert {row.session_id for row in combined} == {
        ordinary_session,
        other_session,
        note_session,
    }
    assert {ordinary_u, other_u}.issubset(
        {turn for row in combined for turn in row.client_turn_ids}
    )
    assert unplayable_session not in {row.session_id for row in combined}


def test_publication_discovery_keeps_the_publisher_for_voice_and_note(
    tmp_path: Path,
) -> None:
    """Sweep rows retain who published playable audio and a no-audio deadline note.

    Observation window: synchronous SQLite transactions followed by one scan read.
    """
    store = MemoryStore(tmp_path)
    voice_session, _voice_u, voice_claim, voice = _answer_being_voiced(store)
    assert store.set_turn_audio(
        voice_session,
        voice.turn_id,
        _PCM,
        16_000,
        voice_intake_claim=voice_claim,
    )
    note_session, note_u, note_claim, note = _a_note_given_while_recognized(store)
    store.answer_with_stored_reply(note_session, note, {note_u: note_claim})

    rows = store.push_eligible_replies(None, 256)
    publishers = {row.assistant_turn_id: row.publisher for row in rows}
    print(f"[publication publishers] {publishers}")
    assert publishers[voice.turn_id] == "worker"
    assert publishers[note] == "worker"


def test_publication_discovery_finds_a_note_bound_after_a_later_answer(
    tmp_path: Path,
) -> None:
    """C3 R4 §1: a note is eligible when it is bound, not when it was stored.

    Observation window: the store's answers to its calls, in order. N, the deadline's
    note to U, is stored first; A, a later answer, is published and read by a scan,
    whose cursor then stands past N's storing; N is bound to U only after that. The
    next page holds N, once. T, a typed turn's spoken answer (no intake, its voice not
    yet published by any write), is never read as eligible. Reddening value: N missed
    (eligibility read from the note's own timestamp), or T read as eligible.
    """
    store = MemoryStore(tmp_path)
    note_session, note_u, note_claim, note = _a_note_given_while_recognized(store)
    _later_session, _later_u, _claim, later = _answer_being_voiced(
        store, modality="text"
    )
    typed_session = store.create_session()
    typed_user = store.add_turn(typed_session, "user", "text", "en", "Typed words.")
    typed = store.commit_answer(
        typed_session, typed_user, "voice", "en", "A spoken answer to typed words."
    )

    first = store.push_eligible_replies(None, 8)
    assert [row.assistant_turn_id for row in first] == [later.turn_id], first

    store.answer_with_stored_reply(note_session, note, {note_u: note_claim})
    second = store.push_eligible_replies(first[-1].cursor, 8)
    print(
        "[note bound after a later answer] "
        f"first={[row.assistant_turn_id for row in first]} "
        f"second={[row.assistant_turn_id for row in second]} note={note} "
        f"typed={typed.turn_id}"
    )
    assert [row.assistant_turn_id for row in second] == [note], second
    assert second[0].client_turn_ids == (note_u,)
    assert store.push_eligible_replies(second[-1].cursor, 8) == []
    every = store.push_eligible_replies(None, 8)
    assert typed.turn_id not in {row.assistant_turn_id for row in every}, every


def test_a_split_stage_answer_is_owed_and_completed_online_once(
    tmp_path: Path,
) -> None:
    """A legacy split is owed work, so the sweep and a live scheduler take it up, and
    its online repair completes it from what is stored, records it published, and is
    idempotent. Reddening value: the split not owed (`session_owes_voice_work` empty, as
    at `c94112c`: it waits for startup), or completed twice / recorded twice."""
    store = MemoryStore(tmp_path)
    accepted_since = datetime.now(UTC)
    session_id, turn_id, reply_id = _split_stage(store)
    digest = _archive_digest(store, session_id, reply_id)

    assert store.session_owes_voice_work(session_id) == frozenset({turn_id})
    assert store.sessions_owing_voice_work(
        accepted_since.replace(year=accepted_since.year - 1), None, 10
    ) == [session_id]
    assert store.complete_published_voice_replies(session_id) == (reply_id,)

    intake = store.voice_intake(turn_id)
    assert intake is not None
    assert intake.state == "completed"
    assert intake.pcm == b""
    assert [
        (row.assistant_turn_id, row.client_turn_ids, row.published_by)
        for row in store.voice_reply_publications(session_id)
    ] == [(reply_id, (turn_id,), None)]
    assert store.complete_published_voice_replies(session_id) == ()
    assert len(store.voice_reply_publications(session_id)) == 1
    assert store.session_owes_voice_work(session_id) == frozenset()
    assert _archive_digest(store, session_id, reply_id) == digest


def test_a_split_stage_answer_under_a_living_claim_is_left_to_its_claimant(
    tmp_path: Path,
) -> None:
    """The online repair takes only what a claimer could take up now: an unexpired
    claim's holder is alive and finishes it. Reddening value: a repair under that
    claim."""
    store = MemoryStore(tmp_path)
    session_id, turn_id, _claim, reply = _answer_being_voiced(store, claimant="alive")
    assert store.set_turn_audio(session_id, reply.turn_id, b"\x02\x00" * 64, 16_000)

    assert store.session_owes_voice_work(session_id) == frozenset()
    assert store.complete_published_voice_replies(session_id) == ()
    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    assert intake.state == "transcribed"
    assert store.voice_reply_publications(session_id) == []


def test_startup_and_online_repair_record_one_publication(tmp_path: Path) -> None:
    """Startup's recovery completes a split through the same completion, so a later
    online repair finds nothing and the record stays one. Reddening value: no record,
    or two."""
    store = MemoryStore(tmp_path)
    session_id, turn_id, reply_id = _split_stage(store)

    MemoryStore(tmp_path).recover_voice_intakes()
    MemoryStore(tmp_path).recover_voice_intakes()

    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"
    assert store.complete_published_voice_replies(session_id) == ()
    assert [
        (row.assistant_turn_id, row.client_turn_ids)
        for row in store.voice_reply_publications(session_id)
    ] == [(reply_id, (turn_id,))]


@pytest.mark.parametrize("stale_writes", ["before_recovery_publishes", "after"])
def test_a_stale_publication_cannot_replace_the_recovered_archive(
    tmp_path: Path, stale_writes: str
) -> None:
    """A dead claimant's late publication is refused in the publication's own
    transaction, before the recovered answer's voice is published or after it, and the
    archive keeps the recovery's audio. Reddening value: the stale write accepted, or
    the archive's digest changed (the in-transaction claim check removed)."""
    store = MemoryStore(tmp_path)
    session_id, turn_id, stale, reply = _answer_being_voiced(store, claimant="dead")
    assert store.release_voice_intake_claims("dead") == 1
    [recovery] = store.claim_pending_voice_replies(session_id, claimant="recovery")
    recovered, late = b"\x04\x00" * 64, b"\x05\x00" * 64

    def stale_publication() -> None:
        with pytest.raises(StaleVoiceIntakeClaimError):
            store.set_turn_audio(
                session_id, reply.turn_id, late, 16_000, voice_intake_claim=stale
            )

    if stale_writes == "before_recovery_publishes":
        stale_publication()
        assert store.turn_audio_path(session_id, reply.turn_id) is None
    assert store.set_turn_audio(
        session_id,
        reply.turn_id,
        recovered,
        16_000,
        voice_intake_claim=recovery.claim_token,
    )
    digest = _archive_digest(store, session_id, reply.turn_id)
    if stale_writes == "after":
        stale_publication()

    assert _archive_digest(store, session_id, reply.turn_id) == digest
    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    assert intake.state == "completed"
    assert [
        (row.assistant_turn_id, row.published_by)
        for row in store.voice_reply_publications(session_id)
    ] == [(reply.turn_id, "recovery")]


def test_one_answer_per_user_turn_whichever_write_comes_second(
    tmp_path: Path,
) -> None:
    """A second answer to a stored user turn is never stored: it resolves to the first,
    by whichever path either came. Reddening value: two answers to one turn."""
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    typed = store.add_turn(session_id, "user", "text", "en", "Typed words.")

    first = store.commit_answer(session_id, typed, "text", "en", "First answer.")
    second = store.commit_answer(session_id, typed, "voice", "es", "Second answer.")

    assert first.inserted
    assert not second.inserted
    assert second.turn_id == first.turn_id
    assert (second.text, second.modality, second.language) == (
        "First answer.",
        "text",
        "en",
    )
    assert [
        turn["text"]
        for turn in store.session_turns(session_id)
        if turn["role"] == "assistant"
    ] == ["First answer."]


def test_a_spoken_turn_already_answered_elsewhere_binds_to_that_answer(
    tmp_path: Path,
) -> None:
    """The canonical voice commit answers its boundary's user turn under the same key:
    when another path answered that turn first, the boundary takes that answer, and
    its intake completes with it. Reddening value: a second answer stored."""
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    turn_id = str(uuid.uuid4())
    store.accept_voice_intake(session_id, turn_id, _PCM, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert claim.claim_token is not None
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "Spoken words.",
        client_turn_id=turn_id,
        voice_intake_claim=claim.claim_token,
    )
    elsewhere = store.commit_answer(
        session_id, _user_turn_id(store, session_id), "text", "en", "Answered first."
    )

    reply = store.commit_voice_reply(
        session_id,
        [turn_id],
        {turn_id: claim.claim_token},
        "voice",
        "en",
        "A second answer.",
    )

    assert not reply.inserted
    assert (reply.turn_id, reply.text, reply.modality) == (
        elsewhere.turn_id,
        "Answered first.",
        "text",
    )
    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    assert intake.assistant_turn_id == elsewhere.turn_id
    assert intake.state == "completed"
    assert [
        turn["text"]
        for turn in store.session_turns(session_id)
        if turn["role"] == "assistant"
    ] == ["Answered first."]


class _AnsweredMeanwhile:
    """`/api/turn`'s model, which answers once another path has stored an answer to the
    same typed turn: the race a returning conversation's courtesy runs."""

    def __init__(self, store: MemoryStore, session_id: str) -> None:
        self._store = store
        self._session_id = session_id

    async def respond(
        self,
        text: str,
        context: TurnContext,
        *,
        history: list[Message],
        language: str,
        persona: str | None = None,
        style: str = "standard",
    ) -> str:
        del text, context, history, persona, style
        self._store.commit_answer(
            self._session_id,
            _user_turn_id(self._store, self._session_id),
            "voice",
            language,
            "The courtesy's answer.",
        )
        return "The typed turn's own answer."


def test_api_turn_answers_with_the_stored_reply_when_another_path_answered_first(
    tmp_path: Path,
) -> None:
    """`/api/turn` stores its answer through the same compare-and-set: losing it, it
    stores nothing and answers with the reply the store holds. Reddening value: two
    answers stored, or the dropped words returned."""
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    session_id = store.create_session()
    service = TextTurnService(
        store=store,
        model=model,
        context=ContextAssembler(model, store, embedder=AcceptanceEmbedding()),
        responder=_AnsweredMeanwhile(store, session_id),
    )

    result = asyncio.run(service.turn("Typed words.", "en", session_id=session_id))

    assert result.reply == "The courtesy's answer."
    assert [
        turn["text"]
        for turn in store.session_turns(session_id)
        if turn["role"] == "assistant"
    ] == ["The courtesy's answer."]


def _a_recognized_turn(
    store: MemoryStore, *, claimant: str = "earlier", release: bool = True
) -> tuple[str, str, int, str]:
    """U accepted, recognized and stored under `claimant`'s claim, and not answered;
    let go of unless `release` is False. The session, U's client and stored ids, and
    the claim token."""
    session_id = uuid.uuid4().hex
    turn_id = str(uuid.uuid4())
    store.accept_voice_intake(session_id, turn_id, _PCM, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant=claimant)
    assert claim.claim_token is not None
    store.add_turn_once(
        session_id,
        "user",
        "voice",
        "en",
        "My words.",
        client_turn_id=turn_id,
        voice_intake_claim=claim.claim_token,
    )
    if release:
        assert store.release_voice_intake_claims(claimant) == 1
    return session_id, turn_id, _user_turn_id(store, session_id), claim.claim_token


@pytest.mark.parametrize("modality", ["text", "voice"])
def test_an_answer_to_a_recognized_turn_settles_its_intake(
    tmp_path: Path, modality: str
) -> None:
    """Fable P1 (review-752c7f6), change 1: answering a stored user turn, by any path,
    is one store operation that binds the intake whose turn it is to that answer. U was
    recognized and let go of unanswered; another path (a return's courtesy, `/api/turn`)
    answers U. U's intake is bound to that answer in the same transaction: in words it
    completes there and is recorded published; in a voice, its voice is owed, which the
    store re-voices from the answer (Part 6), never a recognition owed a model reply.

    Reddening value: U's intake left unbound (`assistant_turn_id` None) and claimable as a
    recognition owed a reply, as at `752c7f6`, where `commit_answer` writes the answer
    alone. Mutation: drop the intake binding -> RED."""
    store = MemoryStore(tmp_path)
    session_id, turn_id, user_turn, _claim = _a_recognized_turn(store)

    answer = store.commit_answer(
        session_id, user_turn, modality, "en", "Answered elsewhere."
    )

    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    assert intake.assistant_turn_id == answer.turn_id, (
        f"the intake stayed unbound: state={intake.state!r} "
        f"assistant={intake.assistant_turn_id}"
    )
    assert store.claim_recognized_voice_intakes(session_id, claimant="scheduler") == []
    if modality == "text":
        assert intake.state == "completed"
        assert [
            (row.assistant_turn_id, row.client_turn_ids)
            for row in store.voice_reply_publications(session_id)
        ] == [(answer.turn_id, (turn_id,))]
        assert store.session_owes_voice_work(session_id) == frozenset()
    else:
        assert intake.state == "transcribed"
        [revoice] = store.claim_pending_voice_replies(session_id, claimant="scheduler")
        assert (revoice.assistant_turn_id, revoice.client_turn_ids, revoice.text) == (
            answer.turn_id,
            (turn_id,),
            "Answered elsewhere.",
        )


def test_a_spoken_reply_that_loses_its_turn_publishes_nothing_under_its_claim(
    tmp_path: Path,
) -> None:
    """Fable P1, changes 1 and 3 at the store: A holds U's recognized intake and is
    writing U's reply when another path answers U in a voice. A's commit is `lost` to
    that answer: it stores nothing, and A's claim is over, so A can publish no voice
    under it; the winner's voice is the store's to publish, from its own words.

    Reddening value: A's claim publishes the winner's voice (accepted), as at
    `752c7f6`, where A's losing commit resolves to the winner as though it were A's own
    and binds U's intake to it under A's claim."""
    store = MemoryStore(tmp_path)
    session_id, turn_id, user_turn, claim = _a_recognized_turn(
        store, claimant="alive", release=False
    )
    winner = store.commit_answer(
        session_id, user_turn, "voice", "en", "Answered elsewhere."
    )

    lost = store.commit_voice_reply(
        session_id, [turn_id], {turn_id: claim}, "voice", "en", "A's own answer."
    )

    with pytest.raises(StaleVoiceIntakeClaimError):
        store.set_turn_audio(
            session_id,
            winner.turn_id,
            b"\x02\x00" * 64,
            16_000,
            voice_intake_claim=claim,
        )
    assert store.turn_audio_path(session_id, winner.turn_id) is None
    assert (lost.verdict, lost.turn_id, lost.inserted, lost.text) == (
        "lost",
        winner.turn_id,
        False,
        "Answered elsewhere.",
    )
    assert [
        turn["text"]
        for turn in store.session_turns(session_id)
        if turn["role"] == "assistant"
    ] == ["Answered elsewhere."]
    [revoice] = store.claim_pending_voice_replies(session_id, claimant="scheduler")
    assert (revoice.assistant_turn_id, revoice.client_turn_ids) == (
        winner.turn_id,
        (turn_id,),
    )


def _claimed_beside_an_earlier_turn(
    store: MemoryStore, turn_id: str, claimant: str
) -> str:
    """Claim an intake while an earlier one of its session is unanswered: a legacy
    grouped boundary, which the scheduler's session-order fence no longer forms, seeded
    in SQL. Its claim token."""
    token = f"{claimant}:{uuid.uuid4().hex}"
    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            """
            UPDATE voice_intake
            SET state = 'transcribing', claim_token = ?, claim_expires_at = ?
            WHERE client_turn_id = ? AND state = 'pending_transcription'
            """,
            (token, time.time() + 300.0, turn_id),
        )
    return token


@pytest.mark.parametrize(
    "completed", ["two_claims_at_commit", "repaired_in_two_passes"]
)
def test_a_grouped_answer_records_every_turn_it_answers(
    tmp_path: Path, completed: str
) -> None:
    """Sol #5 (review-752c7f6): the publication row records the whole bound set. T and
    U were answered by one reply, under two claims. Completed at its commit, in words
    (`two_claims_at_commit`), the row lists both; a legacy split completed online in two
    passes, U's claim living through the first (`repaired_in_two_passes`), merges U's id
    into the row the first pass wrote without moving its `published_at`.

    Reddening value: the row lists only the first completion's ids, as at `752c7f6`,
    whose `INSERT OR IGNORE` keeps the first row as written. Mutation: `INSERT OR
    IGNORE` without the merge -> RED."""
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    store.accept_voice_intake(session_id, first, _PCM, 16_000)
    store.accept_voice_intake(session_id, second, _PCM, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="one")
    assert claim.claim_token is not None
    claims = {
        first: claim.claim_token,
        second: _claimed_beside_an_earlier_turn(store, second, "two"),
    }
    for turn_id, words in ((first, "First words."), (second, "Second words.")):
        store.add_turn_once(
            session_id,
            "user",
            "voice",
            "en",
            words,
            client_turn_id=turn_id,
            voice_intake_claim=claims[turn_id],
        )
    modality = "text" if completed == "two_claims_at_commit" else "voice"
    reply = store.commit_voice_reply(
        session_id, [first, second], claims, modality, "en", "One answer to both."
    )
    if completed == "repaired_in_two_passes":
        assert store.set_turn_audio(session_id, reply.turn_id, b"\x02\x00" * 64, 16_000)
        assert store.release_voice_intake_claims("one") == 1
        assert store.complete_published_voice_replies(session_id) == (reply.turn_id,)
        [partial] = store.voice_reply_publications(session_id)
        assert partial.client_turn_ids == (first,)
        assert store.release_voice_intake_claims("two") == 1
        assert store.complete_published_voice_replies(session_id) == (reply.turn_id,)
        [whole] = store.voice_reply_publications(session_id)
        assert whole.published_at == partial.published_at, "the publication time moved"
    [publication] = store.voice_reply_publications(session_id)
    assert publication.client_turn_ids == (first, second), (
        f"the publication records {publication.client_turn_ids}"
    )
    for turn_id in (first, second):
        intake = store.voice_intake(turn_id, include_pcm=False)
        assert intake is not None
        assert intake.state == "completed"


@pytest.mark.parametrize("held", ["live", "expired"])
def test_a_replaced_boundarys_claim_is_handed_over_to_one_claim(
    tmp_path: Path, held: str
) -> None:
    """Lead ruling 2 (C3 R3 follow-through 2): a request that replaces an unfinished one
    answers both boundaries with one reply under one claim. T and U are recognized and
    unanswered under two claims of one claimant (a grouping seeded in SQL, as the
    scheduler's fence never forms one). T's claim is handed over to U's in one
    transaction (`live`); one answer then binds both under that claim, and its
    publication completes both. A claim that expired is not taken (`expired`): its turn
    keeps its own claim, to be owed again by its holder.

    Window: synchronous store calls. Reddening value: no handover at `4d4dc92`; under
    the mutation "merge two tokens" (nothing re-keyed), the one-claim commit refused as
    stale. Mutation: merge two tokens -> RED."""
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    store.accept_voice_intake(session_id, first, _PCM, 16_000)
    store.accept_voice_intake(session_id, second, _PCM, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert claim.claim_token is not None
    first_claim = claim.claim_token
    second_claim = _claimed_beside_an_earlier_turn(store, second, "worker")
    for turn, token, words in (
        (first, first_claim, "First."),
        (second, second_claim, "Second."),
    ):
        store.add_turn_once(
            session_id,
            "user",
            "voice",
            "en",
            words,
            client_turn_id=turn,
            voice_intake_claim=token,
        )
    if held == "expired":
        with sqlite3.connect(store.db_path) as connection:
            connection.execute(
                "UPDATE voice_intake SET claim_expires_at = ? WHERE client_turn_id = ?",
                (time.time() - 1.0, first),
            )

    taken = store.hand_over_voice_intake_claims(
        {first: first_claim}, to_claim=second_claim
    )
    handed = store.voice_intake(first, include_pcm=False)
    assert handed is not None
    print(f"[handover {held}] taken={taken} first_claim={handed.claim_token}")
    if held == "expired":
        assert taken == (), f"an expired claim was taken: {taken}"
        assert handed.claim_token == first_claim
        return
    assert taken == (first,), f"taken: {taken}"
    assert handed.claim_token == second_claim
    write = store.commit_voice_reply(
        session_id,
        [first, second],
        {first: second_claim, second: second_claim},
        "voice",
        "en",
        "One answer to both.",
    )
    assert write.inserted
    assert store.set_turn_audio(
        session_id,
        write.turn_id,
        b"\x01\x00" * 800,
        16_000,
        voice_intake_claim=second_claim,
    )
    states = [
        (intake.state, intake.assistant_turn_id)
        for turn in (first, second)
        if (intake := store.voice_intake(turn, include_pcm=False)) is not None
    ]
    assert states == [("completed", write.turn_id)] * 2, states


@pytest.mark.parametrize("destination", ["expired", "answered"])
def test_a_handover_to_a_claim_that_no_longer_answers_takes_nothing(
    tmp_path: Path, destination: str
) -> None:
    """Sol #5 (review-8fed85f): a claim handover needs a live, unanswered destination
    inside its transaction, not merely one that exists. T and U are recognized and
    unanswered under two claims of one claimant (a grouping seeded in SQL); U's claim,
    the destination, has expired (`expired`) or already answers U alone (`answered`).
    The handover refuses and takes nothing: T keeps its own claim, so its holder owes
    it again (the existing release) and T is claimable.

    Window: synchronous store calls. Reddening value: DID NOT RAISE, T taken under U's
    claim, as at `8fed85f`, which reads the destination's expiry but never compares it
    with now (nor asks whether it is answered). Mutation: read the destination as at
    `8fed85f` again -> RED."""
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    store.accept_voice_intake(session_id, first, _PCM, 16_000)
    store.accept_voice_intake(session_id, second, _PCM, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="worker")
    assert claim.claim_token is not None
    first_claim = claim.claim_token
    second_claim = _claimed_beside_an_earlier_turn(store, second, "worker")
    for turn, token, words in (
        (first, first_claim, "First."),
        (second, second_claim, "Second."),
    ):
        store.add_turn_once(
            session_id,
            "user",
            "voice",
            "en",
            words,
            client_turn_id=turn,
            voice_intake_claim=token,
        )
    if destination == "expired":
        with sqlite3.connect(store.db_path) as connection:
            connection.execute(
                "UPDATE voice_intake SET claim_expires_at = ? WHERE client_turn_id = ?",
                (time.time() - 1.0, second),
            )
    else:
        # Seeded: the store refuses this answer while T is unanswered ahead of U.
        answer = store.add_turn(session_id, "assistant", "voice", "en", "An answer to the second alone.")
        with sqlite3.connect(store.db_path) as connection:
            connection.execute(
                "UPDATE voice_intake SET assistant_turn_id = ? WHERE client_turn_id = ?",
                (answer, second),
            )

    with pytest.raises(ValueError, match="holds no recognized intake"):
        store.hand_over_voice_intake_claims({first: first_claim}, to_claim=second_claim)

    handed = store.voice_intake(first, include_pcm=False)
    assert handed is not None
    print(f"[handover to {destination}] first_claim={handed.claim_token}")
    assert handed.claim_token == first_claim, "the refused handover moved T's claim"
    assert store.retry_voice_intake(first, claim_token=first_claim)
    assert first in store.session_owes_voice_work(session_id)
