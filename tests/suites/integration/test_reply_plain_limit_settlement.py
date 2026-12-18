"""A successor owns its first-word clock while the old provider unwinds."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from math import isclose
from pathlib import Path
from typing import Any, cast

import pytest
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.suites.integration.test_reply_plain_limit import (
    PARTIAL,
    ReplyClock,
    ScriptedProvider,
    ask,
    assert_answer,
)
from tests.suites.integration.test_reply_plain_limit import (
    rig as rig,
)
from tests.suites.integration.test_voice_turn_pipeline import (
    _all_stored_assistant_turn_texts,  # pyright: ignore[reportPrivateUsage]
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _deliver_audio_turn,  # pyright: ignore[reportPrivateUsage]
    _recorded_assistant_transcripts,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _simulate_stt_on_release,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore, VoiceReplyWriteResult


@pytest.mark.parametrize("kind", ["typed", "recording"])
@pytest.mark.parametrize(
    "release", ["past_due", "one_ms_before", "after_apology", "during_reconciliation"]
)
def test_successor_clock_runs_while_previous_provider_cancels(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
    data_dir: Path,
    kind: str,
    release: str,
) -> None:
    del data_dir
    clock, _provider, spoken = rig
    gate = asyncio.Event()
    cancelling = asyncio.Event()
    boundaries: list[float] = []
    committed: list[tuple[float, str]] = []
    reconciliation_entered = asyncio.Event()
    release_reconciliation = asyncio.Event()
    if release == "during_reconciliation":
        deadline = pipeline._ForegroundReplyDeadline  # pyright: ignore[reportPrivateUsage]
        initialize = deadline.__init__
        reconciliations = 0

        def hold_successor(
            self: pipeline._ForegroundReplyDeadline,  # pyright: ignore[reportPrivateUsage]
            finalizer: pipeline._ForegroundReplyFinalizer,  # pyright: ignore[reportPrivateUsage]
            *,
            reconcile: Callable[[LLMContextFrame], Awaitable[None]],
            **kwargs: Any,
        ) -> None:
            async def hold(frame: LLMContextFrame) -> None:
                nonlocal reconciliations
                reconciliations += 1
                if reconciliations == 2:
                    reconciliation_entered.set()
                    await release_reconciliation.wait()
                await reconcile(frame)

            initialize(self, finalizer, reconcile=hold, **kwargs)

        monkeypatch.setattr(deadline, "__init__", hold_successor)
    dispatch = pipeline._ForegroundReplyDeadline.process_frame  # pyright: ignore[reportPrivateUsage]
    commit = MemoryStore.commit_answer
    commit_voice = MemoryStore.commit_voice_reply

    async def observe_boundary(self: FrameProcessor, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, LLMContextFrame):
            boundaries.append(clock.now)
        await dispatch(cast(pipeline._ForegroundReplyDeadline, self), frame, direction)  # pyright: ignore[reportPrivateUsage]

    def observe_commit(self: MemoryStore, *args: Any, **kwargs: Any) -> VoiceReplyWriteResult:
        result = commit(self, *args, **kwargs)
        committed.append((clock.now, str(args[4])))
        return result

    monkeypatch.setattr(pipeline._ForegroundReplyDeadline, "process_frame", observe_boundary)  # pyright: ignore[reportPrivateUsage]
    def observe_voice_commit(self: MemoryStore, *args: Any, **kwargs: Any) -> VoiceReplyWriteResult:
        result = commit_voice(self, *args, **kwargs)
        committed.append((clock.now, str(args[5])))
        return result

    monkeypatch.setattr(MemoryStore, "commit_answer", observe_commit)
    monkeypatch.setattr(MemoryStore, "commit_voice_reply", observe_voice_commit)
    if kind == "recording":
        _simulate_stt_on_release(monkeypatch, "Here is my recorded second question.")

    class SettlingProvider(ScriptedProvider):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await FrameProcessor.process_frame(self, frame, direction)
            if not isinstance(frame, LLMContextFrame):
                await self.push_frame(frame, direction)
                return
            self.calls.append(list(frame.context.get_messages()))
            await self.push_frame(LLMFullResponseStartFrame())
            self.opened.set()
            try:
                if len(self.calls) == 1:
                    await self.push_frame(LLMTextFrame(text=PARTIAL))
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if len(self.calls) == 1:
                    cancelling.set()
                    while not gate.is_set():
                        try:
                            await gate.wait()
                        except asyncio.CancelledError:
                            continue
                self.cancelled.set()
                raise

    provider = SettlingProvider()
    monkeypatch.setattr(pipeline, "make_llm_service", lambda: provider)

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        try:
            await ask(handler, transport)
            await provider.opened.wait()
            if kind == "typed":
                await handler(transport, {"type": "user_text", "text": "Here is my typed second question."}, "test-client")
            else:
                await _deliver_audio_turn(handler, transport, "second-recording")
            await _until(lambda: len(boundaries) == 2, "successor boundary entered", 2.0)
            await cancelling.wait()
            await _until(lambda: len(clock.waits) >= 2, "successor deadline armed", 2.0)
            entered = boundaries[1]
            if release == "one_ms_before":
                await clock.advance(44.999)
                gate.set()
                await _until(lambda: len(provider.calls) == 2, "successor admitted before due", 1.0)
                assert _all_stored_assistant_turn_texts() == []
                await clock.advance(0.001)
            elif release == "during_reconciliation":
                await clock.advance(44.9)
                assert _all_stored_assistant_turn_texts() == []
                gate.set()
                await _until(
                    reconciliation_entered.is_set,
                    "predecessor settled and successor is reconciling",
                    1.0,
                )
                assert len(provider.calls) == 1
                await clock.advance(0.2)
            else:
                await clock.advance(45)
            await assert_answer(pipeline.reply_deadline_note("en"), spoken, True)
            apology_commits = [at for at, args in committed if pipeline.reply_deadline_note("en") in args]
            if release == "during_reconciliation":
                assert len(apology_commits) == 1
                assert isclose(apology_commits[0] - entered, 45.1, abs_tol=1e-6)
                assert len(_recorded_assistant_transcripts()) == 1
            else:
                assert len(apology_commits) == 1
                assert isclose(apology_commits[0], entered + 45, abs_tol=1e-6)
            store = MemoryStore()
            session = str(store.sessions()[0]["id"])
            assert len([row for row in store.session_turns(session) if row["role"] == "user"]) == 2
            assert store.owed_reconnect_reply(session) is None, "the earlier question still owes an answer after the combined apology"
            assert len(provider.calls) == (2 if release == "one_ms_before" else 1)
            gate.set()
            release_reconciliation.set()
            await clock.advance(100)
            for _ in range(100):
                await asyncio.sleep(0)
            assert _all_stored_assistant_turn_texts() == [pipeline.reply_deadline_note("en")]
            assert len(provider.calls) == (2 if release == "one_ms_before" else 1)
        finally:
            gate.set()
            release_reconciliation.set()

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, scenario, runner=runner)


def _combined_crash_worker(channel: Any) -> None:
    from contextlib import suppress

    with pytest.MonkeyPatch.context() as patch:
        cast(Any, fixed_session_artifacts).__wrapped__(patch)
        clock, _, _ = cast(Any, rig).__wrapped__(patch, Path("."), None)
        cancelling = asyncio.Event()
        gate = asyncio.Event()
        original = pipeline.BotTextRelay._record  # pyright: ignore[reportPrivateUsage]

        class HeldProvider(ScriptedProvider):
            async def process_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> None:
                await FrameProcessor.process_frame(self, frame, direction)
                if not isinstance(frame, LLMContextFrame):
                    await self.push_frame(frame, direction)
                    return
                self.calls.append(list(frame.context.get_messages()))
                await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(LLMTextFrame(text=PARTIAL))
                self.opened.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelling.set()
                    while not gate.is_set():
                        with suppress(asyncio.CancelledError):
                            await gate.wait()
                    raise

        provider = HeldProvider()
        patch.setattr(pipeline, "make_llm_service", lambda: provider)

        async def record(
            self: pipeline.BotTextRelay, text: str, end: LLMFullResponseEndFrame
        ) -> pipeline.RecordedReply:
            assert text == pipeline.reply_deadline_note("en")
            stored = await original(self, text, end)
            assert len(provider.calls) == 1
            assert _recorded_assistant_transcripts() == []
            channel.send(str(MemoryStore().sessions()[0]["id"]))
            await gate.wait()
            return stored

        patch.setattr(pipeline.BotTextRelay, "_record", record)

        async def scenario(handler: _AppMessageHandler, transport: object) -> None:
            try:
                await ask(handler, transport, False)
                await provider.opened.wait()
                await handler(
                    transport,
                    {"type": "user_text", "text": "Here is my typed second question."},
                    "test-client",
                )
                await cancelling.wait()
                await clock.advance(45)
                await gate.wait()
            finally:
                gate.set()

        with finalizing_runner(5.0) as runner:
            _run_bot_with_delivery(patch, scenario, runner=runner)


def test_killed_combined_timeout_recovers_one_answer(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
) -> None:
    import multiprocessing
    import sqlite3
    from contextlib import closing

    ctx = multiprocessing.get_context("spawn")
    receive, transmit = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_combined_crash_worker, args=(transmit,))
    worker.start()
    try:
        assert receive.poll(15), "worker did not commit the apology"
        session_id = cast(str, receive.recv())
    finally:
        worker.kill()
        worker.join(3)
        receive.close()
        transmit.close()
    store = MemoryStore()
    apology = pipeline.reply_deadline_note("en")

    def rows() -> list[tuple[object, ...]]:
        with closing(sqlite3.connect(store.db_path)) as db:
            return db.execute(
                "SELECT id, role, text, answers_turn_id, covered_by_reply, "
                "reconnect_history_settled, reconnect_failure_turn FROM turns "
                "WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()

    at_cut = rows()
    assert [row[2] for row in at_cut if row[1] == "assistant"] == [apology]
    assert len([row for row in at_cut if row[1] == "user"]) == 2
    assert PARTIAL not in repr(at_cut)
    _, provider, _ = rig
    monkeypatch.setattr(pipeline, "_REPLY_OBLIGATION_GRACE_S", 0.01)

    def apology_history_shown() -> bool:
        transport = _RecordingTransport.current
        assert transport is not None
        return any(
            isinstance(message, dict)
            and cast(dict[str, object], message).get("type") == "session"
            and apology in repr(cast(dict[str, object], message))
            for message in transport.output_processor.messages
        )

    async def resume(_handler: _AppMessageHandler, _transport: object) -> None:
        await _until(
            lambda: store.owed_reconnect_reply(session_id) is None,
            "neither question is owed",
            4.0,
        )
        await _until(apology_history_shown, "committed apology shown in history", 1.0)
        # Every canonical writer precedes its transcript. Observe the full recovery.
        for _ in range(100):
            await asyncio.sleep(0)
        final_rows = rows()
        assert [row[2] for row in final_rows if row[1] == "assistant"] == [apology]
        assert provider.calls == []
        assert _recorded_assistant_transcripts() == []
        assert PARTIAL not in repr(final_rows)

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(
            monkeypatch,
            resume,
            runner=runner,
            new_session=False,
            resume_session_id=session_id,
            resume_session_resolved=True,
        )
