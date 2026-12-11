"""The model server answers one request at a time, and I am the one waiting.

Closing a conversation queues four more model calls behind it — a summary, a
distillation, a recap, a title. Measured on the owner's machine those cost
between nine and fifty-nine seconds each, and the machine that runs them is the
same machine, with the same single queue, that has to answer the next sentence
spoken into the microphone.

So starting a new conversation and saying something took sixty-nine seconds to
come back, against thirteen for the same sentence with nothing else running.
Nothing was broken; the owner was simply standing behind the housekeeping.
These tests say the housekeeping stands behind the owner instead.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Iterator, Mapping, Sequence
from pathlib import Path

import pytest
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    CancelFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from therapy.dialogue.modality import ReplyModality
from therapy.integrations.pipecat.pipeline import PresenceRelay
from therapy.knowledge.distill import DistillResult
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore, finalizer
from therapy.memory.finalizer import generate_session_artifacts
from therapy.voice import attention, floor

DOWN = FrameDirection.DOWNSTREAM

_TURNS: Sequence[Mapping[str, object]] = ({"role": "user", "text": "hello"},)


@pytest.fixture(autouse=True)
def nobody_is_waiting() -> Iterator[None]:
    """Start and finish every test with the floor free."""
    floor.forget_everyone()
    yield
    floor.forget_everyone()


def _artifacts(
    tmp_path: Path,
    *,
    summarize: object = None,
    distill: object = None,
) -> Coroutine[object, object, object]:
    async def default_summary(_turns: Sequence[Mapping[str, object]]) -> str:
        return "summary"

    async def default_distill(
        _model: UserModel,
        _turns: Sequence[Mapping[str, object]],
        _session_id: str,
    ) -> DistillResult:
        return DistillResult(run_id="run")

    async def recap(_turns: Sequence[Mapping[str, object]]) -> str:
        return "recap"

    async def title(_turns: Sequence[Mapping[str, object]]) -> str:
        return "title"

    return generate_session_artifacts(
        _TURNS,
        UserModel(tmp_path),
        "s1",
        summarize=summarize or default_summary,  # type: ignore[arg-type]
        distill=distill or default_distill,  # type: ignore[arg-type]
        recap=recap,
        title=title,
    )


def test_the_model_is_not_taken_for_housekeeping_while_i_wait_to_be_answered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The point: my sentence does not queue behind the last conversation's paperwork.

    The one thing the owner is doing — waiting for an answer — is the one thing
    that must not be made to wait. Tidying up is worth doing and worth nobody's
    silence.
    """
    monkeypatch.setattr("therapy.memory.finalizer._YIELD_POLL_S", 0.01)
    started: list[str] = []

    async def summarize(_turns: Sequence[Mapping[str, object]]) -> str:
        started.append("summary")
        return "summary"

    async def scenario() -> None:
        holding = floor.take()
        work = asyncio.ensure_future(_artifacts(tmp_path, summarize=summarize))
        await asyncio.sleep(0.1)
        assert not started, (
            "the model was taken for the last conversation's summary while I was "
            "still waiting to be answered"
        )
        floor.give_back(holding)
        await work
        assert started == ["summary"], (
            "the housekeeping waited for me and then never ran at all"
        )

    asyncio.run(scenario())


def test_housekeeping_already_running_gives_the_model_back_when_i_speak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The point: waiting my turn is not enough when the paperwork takes a minute.

    A distillation that has already started holds the model for the best part
    of a minute, and asking politely before starting does nothing for the
    sentence spoken one second after it began. It has to let go mid-way and
    come back to it — the work is background, and re-doing it costs nobody
    anything they can feel.
    """
    monkeypatch.setattr("therapy.memory.finalizer._YIELD_POLL_S", 0.01)
    attempts: list[str] = []
    abandoned: list[str] = []

    async def distill(
        _model: UserModel,
        _turns: Sequence[Mapping[str, object]],
        _session_id: str,
    ) -> DistillResult:
        attempts.append("distill")
        if len(attempts) > 1:
            # The second go is the one that gets to finish; a real one would
            # take as long again, and this test is not about how long.
            return DistillResult(run_id="run")
        try:
            # Long enough that the owner speaks over it, the way a real
            # distillation is long enough to be spoken over.
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            abandoned.append("distill")
            raise
        return DistillResult(run_id="run")

    async def scenario() -> None:
        work = asyncio.ensure_future(_artifacts(tmp_path, distill=distill))
        while not attempts:
            await asyncio.sleep(0.01)
        holding = floor.take()
        await asyncio.sleep(0.1)
        assert abandoned == ["distill"], (
            "I spoke while the last conversation was being distilled and the "
            "model was not given back to answer me"
        )
        floor.give_back(holding)
        result = await asyncio.wait_for(work, timeout=5)
        assert attempts == ["distill", "distill"], (
            "the distillation was given up for me and then never picked up again"
        )
        assert isinstance(result, object)

    asyncio.run(scenario())


def test_paperwork_given_up_for_me_over_and_over_eventually_gets_to_finish(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The point: standing aside politely for ever is the same as never doing it.

    A long conversation is one interruption after another, and work that is
    abandoned each time is work that never lands — no title, no recap, nothing
    remembered. Worse, an abandoned generation is a generation already paid
    for. So after standing aside for a while it stops asking and takes its
    turn, and the owner waits once for something that would otherwise never be
    done at all.

    The quiet it is waiting for may simply never come, which is why the limit
    is a length of time rather than a number of goes: an app left open all day
    would otherwise never write another title.
    """
    monkeypatch.setattr("therapy.memory.finalizer._YIELD_POLL_S", 0.01)
    monkeypatch.setattr("therapy.memory.finalizer._LONGEST_TO_STAND_ASIDE_S", 0.05)
    attempts: list[str] = []

    async def distill(
        _model: UserModel,
        _turns: Sequence[Mapping[str, object]],
        _session_id: str,
    ) -> DistillResult:
        attempts.append("distill")
        await asyncio.sleep(0.1)
        return DistillResult(run_id="run")

    async def scenario() -> None:
        # Held throughout and never given back: somebody is waiting for the
        # whole of this, which is what an app left open looks like from here.
        floor.take()
        work = asyncio.ensure_future(_artifacts(tmp_path, distill=distill))
        await asyncio.wait_for(work, timeout=10)
        assert attempts, (
            "the distillation stood aside for me for ever and was never done at all"
        )

    asyncio.run(scenario())


def test_a_connection_that_died_mid_turn_does_not_hold_the_model_for_ever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: a turn nobody is waiting on any more must not stop the tidying.

    The floor is taken when I start waiting and given back when I am answered.
    A connection that drops in between never gets to give it back, and a phone
    put in a pocket mid-sentence would otherwise stop this app ever writing
    another title. Whatever else is uncertain, nobody is still waiting on a
    turn from two minutes ago.
    """
    monkeypatch.setattr(floor, "_LONGEST_ANY_TURN_TAKES_S", 0.05)
    floor.take()
    assert floor.owner_is_waiting(), (
        "I am waiting to be answered and the app does not think so"
    )

    import time

    time.sleep(0.06)

    assert not floor.owner_is_waiting(), (
        "a turn from before the connection dropped is still being treated as me "
        "standing there waiting for it"
    )


def _relay(monkeypatch: pytest.MonkeyPatch) -> PresenceRelay:
    """A presence relay driven directly, with its outgoing frames swallowed."""
    relay = PresenceRelay(ReplyModality())

    async def push(frame: object, direction: object = DOWN) -> None:
        del frame, direction

    monkeypatch.setattr(relay, "push_frame", push)
    return relay


def test_the_pipeline_says_i_am_waiting_from_my_last_word_to_its_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: the part that watches me speak is the part that says so.

    The presence relay already witnesses exactly this and tells my screen about
    it — 'thinking', then 'speaking', then 'listening'. Nothing else in the app
    knows the whole span, and a second opinion assembled from somewhere else
    would only be a worse copy of this one.
    """
    relay = _relay(monkeypatch)

    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))
    assert floor.owner_is_waiting(), (
        "I stopped speaking and nothing in the app thinks I am waiting for an answer"
    )

    asyncio.run(relay.process_frame(BotStoppedSpeakingFrame(), DOWN))
    assert not floor.owner_is_waiting(), (
        "my companion finished answering me and the app still has me down as waiting"
    )


def test_a_pipeline_torn_down_mid_answer_stops_claiming_i_am_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: hanging up mid-answer is not still waiting for it.

    A cancelled pipeline never gets its 'stopped speaking'. Left to the safety
    net the tidying would stall for two minutes each time the owner closed the
    app mid-sentence, which they do constantly.
    """
    relay = _relay(monkeypatch)

    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))
    # Named, because without it this test passes just as happily against an app
    # that never noticed I was waiting in the first place.
    assert floor.owner_is_waiting(), "there was no wait here to be let out of"

    asyncio.run(relay.process_frame(CancelFrame(), DOWN))

    assert not floor.owner_is_waiting(), (
        "I closed the app half way through an answer and it still has me waiting for it"
    )


@pytest.fixture
def a_clear_machine() -> Iterator[None]:
    """No turn owed, no conversation open, no dust from a past conversation."""

    def clear() -> None:
        attention.the_owner_was_answered()
        attention.the_owner_is_connected()
        attention.the_conversation_ended()
        attention.forget_the_last_conversation_ending()

    clear()
    yield
    clear()


def test_housekeeping_stays_out_of_an_open_conversation_until_it_goes_quiet(
    a_clear_machine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The point: a pause in a conversation is not an invitation.

    The older gates ask whether a turn is owed this instant, and between two
    turns none is — so the tidying started while I was reading the last answer,
    and was thrown off the machine a few seconds later when I spoke. The work
    was paid for twice and I still met a busy machine. An open conversation
    means somebody is here, not merely somebody mid-sentence.
    """
    monkeypatch.setattr(attention, "_QUIET_MID_CONVERSATION_S", 0.4)
    started: list[str] = []

    async def scenario() -> None:
        attention.the_owner_is_connected("the-conversation-i-have-open")
        attention.forget_the_last_conversation_ending()

        async def housekeeping() -> None:
            async with attention.my_turn_at_the_machine():
                started.append("summary")

        work = asyncio.ensure_future(housekeeping())
        await asyncio.sleep(0.15)
        assert not started, (
            "the machine was taken for tidying up during a pause in my "
            "conversation, not after it"
        )
        await asyncio.wait_for(work, timeout=5)
        assert started == ["summary"], (
            "the tidying waited for the conversation to go quiet and then "
            "never ran at all"
        )

    asyncio.run(scenario())


def test_a_conversation_that_never_closes_cannot_stop_the_tidying_for_ever(
    a_clear_machine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The point: the new note has a way back to false, like everything here.

    A conversation is closed by an announcement, and an announcement can fail
    to arrive — a crash, a connection that dies unnoticed. Two notes in this
    path have already had no way back to false and both stopped part of the app
    for the life of the process. So the wait is bounded, and a conversation
    that never goes quiet delays the tidying rather than cancelling it.
    """
    monkeypatch.setattr(attention, "_QUIET_MID_CONVERSATION_S", 3_600.0)
    monkeypatch.setattr(attention, "_HOUSEKEEPING_MAY_WAIT_S", 0.2)
    started: list[str] = []

    async def scenario() -> None:
        # Open, and by the patched reckoning it will never be quiet again.
        attention.the_owner_is_connected("the-conversation-that-never-ends")
        attention.forget_the_last_conversation_ending()

        async def housekeeping() -> None:
            async with attention.my_turn_at_the_machine():
                started.append("summary")

        await asyncio.wait_for(asyncio.ensure_future(housekeeping()), timeout=5)
        assert started == ["summary"], (
            "a conversation nobody ever closed stopped the app tidying up at all"
        )

    asyncio.run(scenario())


def test_paperwork_lost_to_a_restart_is_owed_and_picked_up_next_time(
    a_clear_machine: None, tmp_path: Path
) -> None:
    """The point: standing aside is a promise, and promises outlive the process.

    Housekeeping deferred to the owner is deferred in memory. Close the app
    while a summary is waiting its turn — or lose the process — and the
    conversation keeps no summary, no recap and no title, and until now nothing
    anywhere remembered it was owed them. `end_session` is the last step of
    finalization, so a session with turns and no ending is that debt, written
    down by the ordering rather than by a queue of its own.
    """
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "voice", "en", "i had a long day")

    owed = store.sessions_awaiting_finalization()
    assert session_id in owed, (
        "a conversation whose finalization never finished left nothing behind "
        "to say it was still owed one"
    )

    async def scenario() -> None:
        finished = await finalizer.finish_what_the_last_run_left(
            store, user_model=UserModel(tmp_path), test_mode=True
        )
        assert session_id in finished, "the debt was found and then not repaid"

    asyncio.run(scenario())

    assert store.sessions_awaiting_finalization() == [], (
        "the paperwork was done and the session is still asking for it"
    )


def test_speaking_really_does_throw_the_last_conversations_paperwork_off_the_machine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The point: the two halves are joined, and nothing synthetic stands between.

    Both halves of this were already covered and neither covered the join. One
    test drives the relay and reads `floor`; another cancels housekeeping and
    reads a `floor` a test had taken by hand. So the thing the owner actually
    depends on — that speaking, through the real relay, throws real
    finalization off the machine — was the one thing no test asserted, and a
    relay that stopped taking the floor would have left both of them green.

    Here the only thing done by hand is the speaking.
    """
    monkeypatch.setattr("therapy.memory.finalizer._YIELD_POLL_S", 0.01)
    relay = _relay(monkeypatch)
    attempts: list[str] = []
    abandoned: list[str] = []

    async def distill(
        _model: UserModel,
        _turns: Sequence[Mapping[str, object]],
        _session_id: str,
    ) -> DistillResult:
        attempts.append("distill")
        if len(attempts) > 1:
            return DistillResult(run_id="run")
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            abandoned.append("distill")
            raise
        return DistillResult(run_id="run")

    async def scenario() -> None:
        work = asyncio.ensure_future(_artifacts(tmp_path, distill=distill))
        while not attempts:
            await asyncio.sleep(0.01)

        # The only hand-made thing in this test: a person stopping speaking.
        await relay.process_frame(UserStoppedSpeakingFrame(), DOWN)
        await asyncio.sleep(0.1)
        assert abandoned == ["distill"], (
            "I stopped speaking, and the last conversation's distillation kept "
            "the model server anyway"
        )

        await relay.process_frame(BotStoppedSpeakingFrame(), DOWN)
        await asyncio.wait_for(work, timeout=5)
        assert attempts == ["distill", "distill"], (
            "the distillation was given up for me and then never picked up again"
        )

    asyncio.run(scenario())
