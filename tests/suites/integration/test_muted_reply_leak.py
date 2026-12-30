# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import wave
from collections.abc import Awaitable, Callable
from itertools import groupby
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from pipecat.frames.frames import (
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.services.kokoro.tts import KokoroTTSSettings
from pipecat.services.llm_service import LLMService
from pipecat.transcriptions.language import Language

from tests.suites.integration import test_voice_turn_pipeline as scenario
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.pipecat_frames_harness import (
    _SERVICE_DONE,
    _DelegatedSynthesis,
    _service_audio,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.extensions import AssistantTurnCommit
from therapy.inference import client as inference
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore
from therapy.observability.model import WorkloadClass
from therapy.voice import push

MUTED = "The muted reply"
AUDIBLE = "New audible reply."


class Landings:
    def __init__(self) -> None:
        self.rows: list[Any] = []
        self.ledger = push.PushLedger(lambda sid: 1)

    def landed(self, landing: Any) -> None:
        self.rows.append(landing)
        self.ledger.land(landing, push.NOBODY)

    def departing(self, slot: Any, *, quiet: bool) -> None:
        self.ledger.departing(slot, quiet=quiet)

    def departed(self, slot: Any) -> None:
        self.ledger.departed(slot)

    def shown(self, landing_id: str) -> None:
        self.ledger.shown(landing_id)

    async def settled(self, slot: Any) -> None:
        await self.ledger.settled(slot)


class Conversation:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        replies: Any,
        *,
        session_id: str | None = None,
        tagged_audio: bool = False,
    ) -> None:
        self.patch = monkeypatch
        self.store = MemoryStore()
        self.sid = session_id or self.store.create_session()
        self.landings = Landings()
        self.histories: list[Any] = []
        self.questions = [
            str(row["text"])
            for row in self.store.session_turns(self.sid)
            if row["role"] == "user"
        ]
        self.expected_model_users: list[list[str]] = []
        self.model_reply_counts: list[int] = []
        self.ends: list[Any] = []
        self.pages: list[Any] = []
        self.voices: list[Any] = []
        self.provider_frames: list[Any] = []
        self.voice_frames: list[Any] = []
        self.before_unmute: list[Any] = []
        self.replies = iter(replies)
        self.aggregations: list[Any] = []
        self.interruptions = 0
        self.held_reply_ready = False
        self.configured_skip_tts: bool | None = None
        self.archive_input_audio: list[bytes] = []
        self.archive_stops = 0
        monkeypatch.setenv("THERAPY_TEST_MODE", "1")
        monkeypatch.setattr(
            pipeline, "SmallWebRTCTransport", scenario._RecordingTransport
        )
        monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)
        conversation = self

        class Synthesis(_DelegatedSynthesis):
            def synthesize(self, text: str, **kwargs: Any) -> Any:
                stream = super().synthesize(text, **kwargs)
                loop = asyncio.get_running_loop()
                loop.call_soon(
                    stream.deliver,
                    _service_audio(
                        0,
                        np.full(
                            2400,
                            len(self.streams) / 10 if tagged_audio else 0.1,
                            dtype=np.float32,
                        ),
                    ),
                )
                loop.call_soon(stream.deliver, _SERVICE_DONE)
                return stream

        self.synthesis = Synthesis()
        monkeypatch.setattr(inference, "inference_client", lambda: self.synthesis)

        def voice() -> Any:
            service = pipeline._SharedVoiceKokoroTTSService(
                settings=KokoroTTSSettings(voice="af_heart", language=Language.EN),
            )
            self.voices.append(service)
            return service

        monkeypatch.setattr(pipeline, "_DeterministicTestTTS", voice)
        original_voice = pipeline._SharedVoiceKokoroTTSService.process_frame

        async def observe_voice(service: Any, frame: Any, direction: Any) -> Any:
            if isinstance(
                frame,
                (LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame),
            ):
                self.voice_frames.append(
                    (type(frame).__name__, frame.skip_tts, getattr(frame, "text", None))
                )
            if isinstance(frame, InterruptionFrame):
                self.interruptions += 1
            await original_voice(service, frame, direction)
            if isinstance(frame, LLMFullResponseEndFrame):
                self.ends.append(service._text_aggregator._text)

        monkeypatch.setattr(
            pipeline._SharedVoiceKokoroTTSService, "process_frame", observe_voice
        )
        original_aggregate = (
            pipeline._CanonicalReplyAwareAssistantAggregator.process_frame
        )

        async def aggregate(service: Any, frame: Any, direction: Any) -> None:
            await original_aggregate(service, frame, direction)
            if isinstance(frame, LLMFullResponseEndFrame):
                self.aggregations.append(frame)

        monkeypatch.setattr(
            pipeline._CanonicalReplyAwareAssistantAggregator,
            "process_frame",
            aggregate,
        )

        original_archive = pipeline.AssistantVoiceArchiver.process_frame

        async def observe_archive(service: Any, frame: Any, direction: Any) -> None:
            if isinstance(frame, TTSAudioRawFrame):
                self.archive_input_audio.append(frame.audio)
            await original_archive(service, frame, direction)
            if isinstance(frame, TTSStoppedFrame):
                self.archive_stops += 1

        monkeypatch.setattr(
            pipeline.AssistantVoiceArchiver, "process_frame", observe_archive
        )

        original_relay = pipeline.BotTextRelay._relay_frame

        async def observe_relay(service: Any, frame: Any, direction: Any) -> None:
            await original_relay(service, frame, direction)
            if (
                isinstance(frame, LLMTextFrame)
                and frame.text == "This unfinished reply must stop"
            ):
                self.held_reply_ready = True

        monkeypatch.setattr(pipeline.BotTextRelay, "_relay_frame", observe_relay)

        class Provider(LLMService):
            async def process_frame(self, frame: Any, direction: Any) -> Any:
                await super().process_frame(frame, direction)
                if isinstance(frame, pipeline.LLMConfigureOutputFrame):
                    conversation.configured_skip_tts = self._skip_tts
                if not isinstance(frame, LLMContextFrame):
                    await self.push_frame(frame, direction)
                    return
                conversation.expected_model_users.append(list(conversation.questions))
                conversation.model_reply_counts.append(len(conversation.ends))
                conversation.histories.append(
                    copy.deepcopy(frame.context.get_messages())
                )
                text = next(conversation.replies)
                if text == "hold":
                    await self.push_frame(LLMFullResponseStartFrame())
                    await self.push_frame(
                        LLMTextFrame(text="This unfinished reply must stop")
                    )
                    await asyncio.Event().wait()
                    return
                if text == "deadline":
                    await asyncio.Event().wait()
                    return
                for outgoing in (
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=text),
                    LLMFullResponseEndFrame(),
                ):
                    await self.push_frame(outgoing)
                    conversation.provider_frames.append(
                        (
                            type(outgoing).__name__,
                            outgoing.skip_tts,
                            getattr(outgoing, "text", None),
                        )
                    )

        monkeypatch.setattr(pipeline, "make_llm_service", Provider)

    @property
    def requests(self) -> Any:
        return [request["text"] for request in self.synthesis.requests]

    async def toggle(self, handler: Any, transport: Any, enabled: bool) -> None:
        await handler(transport, {"type": "voice_replies", "enabled": enabled}, "c")

    async def ask(
        self, handler: Any, transport: Any, text: str, *, audio: bool = False
    ) -> None:
        before = len(self.ends)
        self.questions.append(text)
        if audio:
            await scenario._deliver_audio_turn(
                handler, transport, f"{self.sid}:turn-{before}"
            )
        else:
            await handler(transport, {"type": "user_text", "text": text}, "c")
        try:
            await scenario._until(
                lambda: len(self.ends) > before, "reply reached voice", 5
            )
            await scenario._until(
                lambda: len(self.aggregations) > before, "reply entered history", 5
            )
            await scenario._until(
                lambda: len(self.landings.rows) > before, "reply landed", 5
            )
        except AssertionError:
            print(
                "MUTE-WAIT-EVIDENCE",
                json.dumps(
                    {
                        "requests": self.requests,
                        "buffers_at_end": self.ends,
                        "history_ends": len(self.aggregations),
                        "voice_frames": self.voice_frames,
                    }
                ),
                flush=True,
            )
            raise

    def run(self, delivery: Any, runner: Any) -> None:
        with self.patch.context() as local:
            scenario._run_bot_with_delivery(
                local,
                delivery,
                new_session=False,
                resume_session_id=self.sid,
                resume_session_resolved=True,
                landings=self.landings,
                runner=runner,
            )
        self.pages.extend(scenario._recorded_assistant_transcripts())

    def check(
        self, texts: Any, modalities: Any, requests: Any, *, history_texts: Any = None
    ) -> None:
        stored = [
            dict(row)
            for row in self.store.session_turns(self.sid)
            if row["role"] == "assistant"
        ]
        result = {
            "case": os.environ.get("PYTEST_CURRENT_TEST", "").split(" (")[0],
            "requests": self.requests,
            "before_unmute": self.before_unmute,
            "page": [
                {
                    key: row.get(key)
                    for key in (
                        "type",
                        "role",
                        "text",
                        "language",
                        "audio_pending",
                        "has_audio",
                    )
                }
                for row in self.pages
            ],
            "stored": [(row["text"], row["modality"]) for row in stored],
            "stored_content": [
                {
                    "text": row["text"],
                    "modality": row["modality"],
                    "language": row["language"],
                    "audio_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()
                    if (
                        path := self.store.turn_audio_path(
                            self.sid, int(str(row["id"]))
                        )
                    )
                    else None,
                }
                for row in stored
            ],
            "histories": [
                [
                    (m.get("role"), m.get("content"))
                    for m in history
                    if m.get("role") in ("assistant", "user")
                ]
                for history in self.histories
            ],
            "buffers_at_end": self.ends,
            "provider_frames": self.provider_frames,
            "voice_frames": self.voice_frames,
            "voice_instances": len(self.voices),
            "interruptions": self.interruptions,
        }
        print("MUTE-EVIDENCE", json.dumps(result, ensure_ascii=True), flush=True)
        assert [row["text"] for row in self.pages] == texts
        assert [(row["text"], row["modality"]) for row in stored] == list(
            zip(texts, modalities, strict=True)
        )
        assert all(
            row["type"] == "transcript"
            and row["role"] == "assistant"
            and row["language"] == "en"
            for row in self.pages
        )
        expected_history = texts if history_texts is None else history_texts
        for index, history in enumerate(self.histories):
            assert [
                m["content"] for m in history if m.get("role") == "user"
            ] == self.expected_model_users[index]
            assert [
                m["content"] for m in history if m.get("role") == "assistant"
            ] == expected_history[: self.model_reply_counts[index]]
        assert self.before_unmute == []
        assert self.requests == requests
        assert self.ends == [""] * len(self.ends)


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(
    "muted",
    [
        [MUTED],
        [MUTED, "Another muted reply"],
        ["A muted sentence. Another muted sentence."],
        ["Hello, I am here with you."],
    ],
    ids=["one", "two", "sentences", "greeting"],
)
def test_muted_replies_never_enter_later_speech(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, muted: Any
) -> None:
    conversation = Conversation(monkeypatch, [*muted, AUDIBLE])

    async def deliver(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, False)
        for index, _ in enumerate(muted):
            await conversation.ask(
                handler, transport, f"Please give reply number {index}."
            )
        conversation.before_unmute.extend(conversation.requests)
        await conversation.toggle(handler, transport, True)
        await conversation.ask(handler, transport, "Please give the audible reply.")

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    conversation.check([*muted, AUDIBLE], [*["text"] * len(muted), "voice"], [AUDIBLE])


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_repeated_client_ready_does_not_revoice_muted_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    conversation = Conversation(monkeypatch, [MUTED, AUDIBLE])

    async def deliver(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, False)
        await conversation.ask(handler, transport, "Please give the muted reply.")
        conversation.before_unmute.extend(conversation.requests)
        await handler(transport, {"type": "client_ready"}, "c")
        await conversation.toggle(handler, transport, True)
        await conversation.ask(handler, transport, "Please give the audible reply.")

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    conversation.check([MUTED, AUDIBLE], ["text", "voice"], [AUDIBLE])


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_new_peer_does_not_revoice_muted_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    conversation = Conversation(monkeypatch, [MUTED, AUDIBLE])

    async def first(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, False)
        await conversation.ask(handler, transport, "Please give the muted reply.")
        conversation.before_unmute.extend(conversation.requests)
        await transport.handlers["on_client_disconnected"](
            transport, transport.webrtc_connection
        )

    async def second(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, True)
        await conversation.ask(handler, transport, "Please give the audible reply.")

    with finalizing_runner(5) as runner:
        conversation.run(first, runner)
        conversation.run(second, runner)
    assert len(conversation.voices) == 2
    conversation.check([MUTED, AUDIBLE], ["text", "voice"], [AUDIBLE])


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_new_recording_after_muted_typed_reply_speaks_only_new_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    conversation = Conversation(monkeypatch, [MUTED, AUDIBLE])
    scenario._simulate_stt_on_release(monkeypatch, "Please give the audible reply.")

    async def deliver(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, False)
        await conversation.ask(handler, transport, "Please give the muted reply.")
        conversation.before_unmute.extend(conversation.requests)
        await conversation.toggle(handler, transport, True)
        await conversation.ask(
            handler, transport, "Please give the audible reply.", audio=True
        )

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    conversation.check([MUTED, AUDIBLE], ["text", "voice"], [AUDIBLE])


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_empty_model_reply_while_muted_does_not_leak_notice(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    conversation = Conversation(monkeypatch, ["", AUDIBLE])
    note = pipeline._EMPTY_REPLY_NOTES["en"]

    async def deliver(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, False)
        await conversation.ask(handler, transport, "Please give the muted reply.")
        conversation.before_unmute.extend(conversation.requests)
        await conversation.toggle(handler, transport, True)
        await conversation.ask(handler, transport, "Please give the audible reply.")

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    conversation.check([note, AUDIBLE], ["text", "voice"], [AUDIBLE])


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_apology_after_muted_reply_has_no_muted_words(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    conversation = Conversation(monkeypatch, [MUTED, "deadline", AUDIBLE])
    monkeypatch.setattr(pipeline, "_FOREGROUND_REPLY_DEADLINE_S", 0.4)
    note = pipeline.reply_deadline_note()

    async def deliver(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, False)
        await conversation.ask(handler, transport, "Please give the muted reply.")
        conversation.before_unmute.extend(conversation.requests)
        await conversation.ask(handler, transport, "Please answer the second question.")
        await conversation.toggle(handler, transport, True)
        await conversation.ask(handler, transport, "Please give the audible reply.")

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    conversation.check(
        [MUTED, note, AUDIBLE],
        ["text", "text", "voice"],
        [AUDIBLE],
    )


def _courtesy_scan(
    monkeypatch: pytest.MonkeyPatch, sid: str, store: MemoryStore, question_id: int,
) -> Callable[[], Awaitable[None]]:
    # The recorder wakes the scheduler independently of speech completion.
    committed = threading.Event()
    scan_finished = asyncio.Event()
    scans: list[object] = []
    wake = pipeline.wake_assistant_commit
    original_thread = pipeline.run_in_thread

    def observe_commit(commit: AssistantTurnCommit) -> None:
        if commit.session_id == sid:
            answer = store.reconnect_answer(sid, question_id)
            if answer is not None and commit.turn_id == answer.turn_id:
                committed.set()
            else:
                committed.clear()
        wake(commit)

    async def observe_scan(workload: Any, function: Any, *args: Any, **kw: Any) -> Any:
        task = asyncio.current_task()
        eligible = (
            committed.is_set()
            and task is not None
            and task.get_name() == f"voice-intake-scheduler-{sid}"
            and getattr(function, "__name__", "") == "owed_reconnect_reply"
            and not args
            and not kw
        )
        if not eligible:
            return await original_thread(workload, function, *args, **kw)
        scheduler = sys._getframe(1)
        scans.append("pending")
        result = await original_thread(workload, function, *args, **kw)
        scans[-1] = result
        # The scheduler discards a stale lookup. A current empty lookup clears the
        # obligation before yielding control back to the event loop.
        state = scheduler.f_locals
        if result is None and state["scan_epoch"] == state["reconnect_continuation_epoch"]:
            def accepted() -> None:
                if not scheduler.f_locals["reconnect_continuation_owed"]:
                    scan_finished.set()

            asyncio.get_running_loop().call_soon(accepted)
        return result

    async def wait() -> None:
        await scan_finished.wait()
        assert scans == [None], f"courtesy scans: {scans}"

    monkeypatch.setattr(pipeline, "wake_assistant_commit", observe_commit)
    monkeypatch.setattr(pipeline, "run_in_thread", observe_scan)
    return wait


@pytest.mark.parametrize("case", ["valid", "wrong-turn", "stale", "discarded", "nonempty", "duplicate"])
def test_only_the_post_commit_scheduler_scan_counts(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    sid = "courtesy"
    commits: list[AssistantTurnCommit] = []
    monkeypatch.setattr(pipeline, "wake_assistant_commit", commits.append)
    store = Mock(spec=MemoryStore)
    store.reconnect_answer.return_value.turn_id = 2
    wait = _courtesy_scan(monkeypatch, sid, store, 1)

    async def exercise() -> None:
        scheduler = f"voice-intake-scheduler-{sid}"
        reconnect_continuation_epoch = 3
        reconnect_continuation_owed = True

        async def scan(
            result: int | None = None, *args: str, stale: bool = False, discard: bool = False,
        ) -> None:
            nonlocal reconnect_continuation_owed
            reconnect_continuation_owed = True
            scan_epoch = reconnect_continuation_epoch - int(stale)

            def owed_reconnect_reply(session: str = sid) -> int | None:
                return result

            answer = await pipeline.run_in_thread(WorkloadClass.REALTIME, owed_reconnect_reply, *args)
            if scan_epoch == reconnect_continuation_epoch and answer is None and not discard:
                reconnect_continuation_owed = False

        async def observe() -> None:
            nonlocal reconnect_continuation_owed
            await scan()
            pipeline.wake_assistant_commit(AssistantTurnCommit("local", "g", "other", 2))
            await scan()
            pipeline.wake_assistant_commit(AssistantTurnCommit("local", "g", sid, 3 if case == "wrong-turn" else 2))
            assert [commit.session_id for commit in commits] == ["other", sid]
            await asyncio.create_task(scan(), name="other")
            await scan(None, sid)
            if case in {"nonempty", "duplicate"}:
                await scan(5 if case == "nonempty" else None)
            await scan(stale=case == "stale", discard=case == "discarded")
            if case == "stale":
                # A later epoch clearing the flag cannot validate the discarded scan.
                reconnect_continuation_owed = False

        await asyncio.create_task(observe(), name=scheduler)
        if case in {"wrong-turn", "stale", "discarded"}:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(wait(), 0.05)
        elif case in {"nonempty", "duplicate"}:
            with pytest.raises(AssertionError, match="courtesy scans"):
                await asyncio.wait_for(wait(), 1)
        else:
            await asyncio.wait_for(wait(), 1)
            store.reconnect_answer.assert_called_with(sid, 1)

    asyncio.run(exercise())


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_reconnect_courtesy_while_muted_does_not_leak(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    conversation = Conversation(monkeypatch, [MUTED, AUDIBLE])
    question_id = conversation.store.add_turn(
        conversation.sid, "user", "text", "en", "Please give the muted reply."
    )
    conversation.questions.append("Please give the muted reply.")
    monkeypatch.setattr(pipeline, "_REPLY_OBLIGATION_GRACE_S", 0.2)

    wait_for_scan = _courtesy_scan(monkeypatch, conversation.sid, conversation.store, question_id)

    async def deliver(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, False)
        await scenario._until(
            lambda: len(conversation.ends) == 1, "courtesy reached voice", 5
        )
        await scenario._until(
            lambda: len(conversation.aggregations) == 1, "courtesy in history", 5
        )
        await scenario._until(
            lambda: len(conversation.landings.rows) == 1, "courtesy landed", 5
        )
        await asyncio.wait_for(wait_for_scan(), 5)
        conversation.before_unmute.extend(conversation.requests)
        await conversation.toggle(handler, transport, True)
        await conversation.ask(handler, transport, "Please give the audible reply.")

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    conversation.check([MUTED, AUDIBLE], ["text", "voice"], [AUDIBLE])

    assert len(conversation.histories) == 2


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_recording_interrupts_muted_voice_reply_without_revoicing_it(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    conversation = Conversation(monkeypatch, [MUTED, AUDIBLE])
    scenario._simulate_stt_on_release(
        monkeypatch, ["Please give the muted reply.", "Please give the audible reply."]
    )

    async def deliver(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, False)
        await conversation.ask(
            handler, transport, "Please give the muted reply.", audio=True
        )
        conversation.before_unmute.extend(conversation.requests)
        await conversation.toggle(handler, transport, True)
        await conversation.ask(
            handler, transport, "Please give the audible reply.", audio=True
        )

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    conversation.check([MUTED, AUDIBLE], ["text", "voice"], [AUDIBLE])


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_voice_on_conversation_keeps_audio_metrics_and_transcripts(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, metric_calls: Any
) -> None:
    conversation = Conversation(monkeypatch, ["First audible reply.", AUDIBLE])
    scenario._simulate_stt_on_release(
        monkeypatch, ["Please give the first reply.", "Please give the second reply."]
    )

    def measured(_started_at: Any) -> float:
        return 0.125

    monkeypatch.setattr(pipeline.clock, "measure", measured)

    async def deliver(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, True)
        await conversation.ask(
            handler, transport, "Please give the first reply.", audio=True
        )
        await conversation.ask(
            handler, transport, "Please give the second reply.", audio=True
        )

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    conversation.check(
        ["First audible reply.", AUDIBLE],
        ["voice", "voice"],
        ["First audible reply.", AUDIBLE],
    )
    metrics = [call for call in metric_calls if call[0] == "therapy_turn_ttfa_seconds"]
    print("VOICE-ON-METRICS", json.dumps(metrics), flush=True)
    assert [(call[1], call[2]["mode"]) for call in metrics] == [
        (0.125, "cold"),
        (0.125, "warm"),
    ]


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_muted_reply_has_no_archived_audio_for_tap_to_hear(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, client: Any
) -> None:
    conversation = Conversation(monkeypatch, [MUTED])

    async def deliver(handler: Any, transport: Any) -> Any:
        await conversation.toggle(handler, transport, False)
        await conversation.ask(handler, transport, "Please give the muted reply.")
        conversation.before_unmute.extend(conversation.requests)
        await transport.handlers["on_client_disconnected"](
            transport, transport.webrtc_connection
        )

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    [reply] = [
        row
        for row in conversation.store.session_turns(conversation.sid)
        if row["role"] == "assistant"
    ]
    response = client.get(f"/api/sessions/{conversation.sid}/turns/{reply['id']}/audio")
    assert (response.status_code, response.json()) == (
        404,
        {"detail": "No audio for this turn"},
    )
    conversation.check([MUTED], ["text"], [])


def test_worker_restart_does_not_revoice_muted_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    store = MemoryStore()
    session_id = store.create_session()
    rounds: list[Any] = []
    for phase in ("muted", "audible"):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.suites.integration.test_muted_reply_leak",
                "--worker-round",
                session_id,
                phase,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=40,
            env={**os.environ, "THERAPY_DATA_DIR": str(data_dir)},
        )
        rounds.append(
            json.loads(
                next(
                    line.removeprefix("WORKER-ROUND ")
                    for line in result.stdout.splitlines()
                    if line.startswith("WORKER-ROUND ")
                )
            )
        )
    print("WORKER-RESTART", json.dumps(rounds), flush=True)
    assert rounds[0]["pid"] != rounds[1]["pid"]
    assert [row["requests"] for row in rounds] == [[], [AUDIBLE]]
    assert [row["page"] for row in rounds] == [[MUTED], [AUDIBLE]]
    assert [row["assistant_history"] for row in rounds] == [[], [MUTED]]
    assert [
        (row["text"], row["modality"])
        for row in store.session_turns(session_id)
        if row["role"] == "assistant"
    ] == [(MUTED, "text"), (AUDIBLE, "voice")]


def _worker_round(session_id: str | None, phase: str) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        fixed_session_artifacts._get_wrapped_function()(monkeypatch)
        text = MUTED if phase == "muted" else AUDIBLE
        conversation = Conversation(monkeypatch, [text], session_id=session_id)

        async def deliver(handler: Any, transport: Any) -> Any:
            await conversation.toggle(handler, transport, phase == "audible")
            await conversation.ask(handler, transport, "Please give this reply.")
            await transport.handlers["on_client_disconnected"](
                transport, transport.webrtc_connection
            )

        with finalizing_runner(5) as runner:
            conversation.run(deliver, runner)
        print(
            "WORKER-ROUND",
            json.dumps(
                {
                    "pid": os.getpid(),
                    "requests": conversation.requests,
                    "page": [row["text"] for row in conversation.pages],
                    "assistant_history": [
                        m["content"]
                        for m in conversation.histories[0]
                        if m.get("role") == "assistant"
                    ],
                    "buffers": conversation.ends,
                }
            ),
            flush=True,
        )


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_an_unheard_turn_after_a_muted_reply_adds_nothing(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    conversation = Conversation(monkeypatch, [MUTED, AUDIBLE])
    scenario._simulate_stt_on_release(monkeypatch, [None])
    turn_id = f"{conversation.sid}:unheard-muted-turn"

    def unheard() -> bool:
        outcomes: list[Any] = scenario._recorded_outcomes()
        return any(
            outcome.get("turn_id") == turn_id and outcome.get("status") == "unheard"
            for outcome in outcomes
        )

    async def deliver(handler: Any, transport: Any) -> None:
        await conversation.toggle(handler, transport, False)
        await conversation.ask(handler, transport, "Please give the muted reply.")
        conversation.before_unmute.extend(conversation.requests)
        await scenario._deliver_audio_turn(handler, transport, turn_id)
        await scenario._until(unheard, "unheard outcome", 5)
        await asyncio.sleep(0.2)
        assert len(conversation.ends) == 1
        await conversation.toggle(handler, transport, True)
        await conversation.ask(handler, transport, "Please give the audible reply.")

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    conversation.check([MUTED, AUDIBLE], ["text", "voice"], [AUDIBLE])


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_a_recording_holds_an_unfinished_muted_reply_without_revoicing_it(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    conversation = Conversation(monkeypatch, [MUTED, "hold", AUDIBLE])
    scenario._simulate_stt_on_release(monkeypatch, "Please give the audible reply.")

    async def deliver(handler: Any, transport: Any) -> None:
        await conversation.toggle(handler, transport, False)
        await conversation.ask(handler, transport, "Please give the muted reply.")
        conversation.before_unmute.extend(conversation.requests)
        conversation.questions.append("Please start another reply.")
        await handler(
            transport, {"type": "user_text", "text": "Please start another reply."}, "c"
        )
        await scenario._until(
            lambda: len(conversation.histories) == 2, "unfinished reply started", 5
        )
        await scenario._until(
            lambda: conversation.held_reply_ready,
            "unfinished words reached relay",
            5,
        )
        await handler(
            transport,
            {
                "type": "audio_turn",
                "phase": "begin",
                "seq": 0,
                "rate": 16000,
                "turn_id": f"{conversation.sid}:turn-1",
            },
            "c",
        )
        assert len(conversation.ends) == 1
        await conversation.toggle(handler, transport, True)
        await scenario._until(
            lambda: conversation.configured_skip_tts is False,
            "provider unmuted while the recording holds the floor",
            5,
        )
        await conversation.ask(
            handler, transport, "Please give the audible reply.", audio=True
        )

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    assert conversation.interruptions == 0
    conversation.check([MUTED, AUDIBLE], ["text", "voice"], [AUDIBLE])


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("kind", ["sentences", "empty_notice", "deadline_apology"])
def test_muted_reply_archive_is_text_only(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, client: Any, kind: str
) -> None:
    first = {
        "sentences": "A muted sentence. Another muted sentence.",
        "empty_notice": "",
        "deadline_apology": "deadline",
    }[kind]
    conversation = Conversation(monkeypatch, [first])
    if kind == "deadline_apology":
        monkeypatch.setattr(pipeline, "_FOREGROUND_REPLY_DEADLINE_S", 0.4)
    expected_text = {
        "sentences": first,
        "empty_notice": pipeline._EMPTY_REPLY_NOTES["en"],
        "deadline_apology": pipeline.reply_deadline_note(),
    }[kind]
    before_close: list[Any] = []

    def archived() -> Any:
        [reply] = [
            row
            for row in conversation.store.session_turns(conversation.sid)
            if row["role"] == "assistant" and row["text"] == expected_text
        ]
        detail = client.get(f"/api/sessions/{conversation.sid}")
        assert detail.status_code == 200
        [shown] = [row for row in detail.json()["turns"] if row["id"] == reply["id"]]
        response = client.get(
            f"/api/sessions/{conversation.sid}/turns/{reply['id']}/audio"
        )
        transport = scenario._RecordingTransport.current
        assert transport is not None
        result = {
            "case": kind,
            "text": reply["text"],
            "kind": reply["modality"],
            "has_audio": shown["has_audio"],
            "stored_has_audio": bool(reply["audio_path"]),
            "archive_status": response.status_code,
            "archive_body": response.json()
            if response.status_code == 404
            else hashlib.sha256(response.content).hexdigest(),
            "requests": list(conversation.requests),
            "archiver_input_audio_bytes": sum(
                map(len, conversation.archive_input_audio)
            ),
            "page_audio_frames": len(transport.output_processor.tts_audio),
        }
        print("MUTE-ARCHIVE", json.dumps(result), flush=True)
        return result

    async def deliver(handler: Any, transport: Any) -> None:
        await conversation.toggle(handler, transport, False)
        await conversation.ask(handler, transport, "Please give the muted reply.")
        # Let the real idle stop finish any incorrectly synthesized partial sentence.
        await asyncio.wait_for(conversation.voices[0]._serialization_queue.join(), 35)
        if conversation.requests:
            await scenario._until(
                lambda: conversation.archive_stops > 0,
                "synthesis stopped at archiver",
                5,
            )
        before_close.append(archived())
        await transport.handlers["on_client_disconnected"](
            transport, transport.webrtc_connection
        )

    with finalizing_runner(5) as runner:
        conversation.run(deliver, runner)
    [result] = before_close
    assert archived() == result
    assert (
        result["text"],
        result["kind"],
        result["has_audio"],
        result["stored_has_audio"],
        result["archive_status"],
        result["archive_body"],
    ) == (
        expected_text,
        "text",
        False,
        False,
        404,
        {"detail": "No audio for this turn"},
    )
    assert result["page_audio_frames"] == 0
    conversation.check([expected_text], ["text"], [])


if __name__ == "__main__":
    assert sys.argv[1] == "--worker-round"
    _worker_round(sys.argv[2], sys.argv[3])


FIRST = "First private sentence. Second private sentence."
FIRST_SENTENCES = ["First private sentence.", "Second private sentence."]


def _ownership_stages(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    stages: dict[str, Any] = {}
    for name, cls in (
        ("archive", pipeline.AssistantVoiceArchiver),
        ("supervisor", pipeline._SynthesisExecutionSupervisor),
        ("claims", pipeline._ClaimHolds),
    ):
        original = cls.__init__

        def observe(
            self: Any, *args: Any, _name: str = name, _init: Any = original, **kw: Any
        ) -> None:
            _init(self, *args, **kw)
            stages[_name] = self

        monkeypatch.setattr(cls, "__init__", observe)
    return stages


def _ownership_state(c: Conversation, stages: dict[str, Any]) -> dict[str, Any]:
    voice = c.voices[-1]
    archive = stages["archive"]
    return {
        "text": voice._text_aggregator._text,
        "voice_queue": len(voice._execution_queue),
        "voice_contexts": len(voice._context_executions),
        "supervisor_queue": len(stages["supervisor"]._execution_queue),
        "archive_queue": len(archive._execution_queue),
        "archive_contexts": len(archive._contexts),
        "pending_transcripts": len(archive._pending_transcripts),
        "claims": len(stages["claims"]._holds),
    }


EMPTY_OWNERSHIP = {
    "text": "",
    "voice_queue": 0,
    "voice_contexts": 0,
    "supervisor_queue": 0,
    "archive_queue": 0,
    "archive_contexts": 0,
    "pending_transcripts": 0,
    "claims": 0,
}


def _archives(c: Conversation, client: Any) -> list[dict[str, Any]]:
    detail = client.get(f"/api/sessions/{c.sid}")
    assert detail.status_code == 200
    public = {row["id"]: row for row in detail.json()["turns"]}
    result: list[dict[str, Any]] = []
    for row in c.store.session_turns(c.sid):
        if row["role"] != "assistant":
            continue
        url = f"/api/sessions/{c.sid}/turns/{row['id']}/audio"
        response = client.get(url)
        samples: list[tuple[int, int]] = []
        pcm_bytes = 0
        if response.status_code == 200:
            with wave.open(io.BytesIO(response.content)) as wav:
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")
            samples = [(int(value), sum(1 for _ in run)) for value, run in groupby(pcm)]
            pcm_bytes = pcm.nbytes
        result.append(
            {
                "text": row["text"],
                "kind": row["modality"],
                "has_audio": public[row["id"]]["has_audio"],
                "status": response.status_code,
                "samples": samples,
                "pcm_bytes": pcm_bytes,
                "url": url,
            }
        )
    print("MUTE-OWNERSHIP", json.dumps(result), flush=True)
    return result


def _clip(text: str, kind: str, markers: list[int]) -> dict[str, Any]:
    return {
        "text": text,
        "kind": kind,
        "has_audio": bool(markers),
        "status": 200 if markers else 404,
        "samples": [(marker, 2400) for marker in markers],
        "pcm_bytes": len(markers) * 4800,
    }


def _assert_archive_snapshots(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    expected: list[dict[str, Any]],
) -> None:
    assert len({row["url"] for row in before}) == len(expected)
    expected_by_url = {
        row["url"]: clip for row, clip in zip(before, expected, strict=True)
    }
    for snapshot in (before, after):
        assert {
            row["url"]: {key: value for key, value in row.items() if key != "url"}
            for row in snapshot
        } == expected_by_url


async def _reply_settled(
    c: Conversation, count: int, *, stops_before: int | None = None
) -> None:
    await scenario._until(lambda: len(c.ends) >= count, "voice end", 8)
    await asyncio.wait_for(c.voices[-1]._serialization_queue.join(), 8)
    await scenario._until(lambda: len(c.aggregations) >= count, "history end", 8)
    if stops_before is not None:
        await scenario._until(
            lambda: c.archive_stops > stops_before, "this reply stopped", 8
        )


async def _await_publication(c: Conversation, text: str) -> None:
    [row] = [
        row
        for row in c.store.session_turns(c.sid)
        if row["role"] == "assistant" and row["text"] == text
    ]
    await scenario._until(
        lambda: any(
            row["id"] in landing.assistant_turn_ids for landing in c.landings.rows
        ),
        f"publication of assistant turn {row['id']}",
        8,
    )


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(
    "stage", ["generation", "before_record", "after_record", "mixed_flags"]
)
@pytest.mark.parametrize("initial", [False, True], ids=["off", "on"])
def test_switch_freezes_one_speech_decision_and_clip_owner(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    client: Any,
    stage: str,
    initial: bool,
) -> None:
    c = Conversation(monkeypatch, [FIRST, AUDIBLE], tagged_audio=True)
    stages = _ownership_stages(monkeypatch)
    reached, release = asyncio.Event(), asyncio.Event()
    provider: list[Any] = []
    if stage in ("generation", "mixed_flags"):
        original = LLMService[Any].push_frame

        async def gate(self: Any, frame: Any, *args: Any, **kw: Any) -> Any:
            if isinstance(frame, LLMFullResponseEndFrame) and not reached.is_set():
                provider.append(self)
                reached.set()
                await release.wait()
            return await original(self, frame, *args, **kw)

        monkeypatch.setattr(LLMService, "push_frame", gate)
    else:
        original_record = pipeline.BotTextRelay._record

        async def record(self: Any, *args: Any, **kw: Any) -> Any:
            async def hold() -> None:
                if not reached.is_set():
                    reached.set()
                    await release.wait()

            if stage == "before_record":
                await hold()
            result = await original_record(self, *args, **kw)
            if stage == "after_record":
                await hold()
            return result

        monkeypatch.setattr(pipeline.BotTextRelay, "_record", record)
    speak = initial if stage == "after_record" else not initial
    first_state: list[dict[str, Any]] = []
    before_close: list[dict[str, Any]] = []

    async def deliver(handler: Any, transport: Any) -> None:
        await c.toggle(handler, transport, initial)
        await scenario._until(
            lambda: c.configured_skip_tts is (not initial), "initial switch", 5
        )
        c.questions.append("Question one.")
        await handler(transport, {"type": "user_text", "text": c.questions[-1]}, "c")
        await asyncio.wait_for(reached.wait(), 5)
        await c.toggle(handler, transport, not initial)
        if stage == "mixed_flags":
            await LLMService[Any].process_frame(
                provider[0],
                pipeline.LLMConfigureOutputFrame(skip_tts=initial),
                pipeline.FrameDirection.DOWNSTREAM,
            )
        if stage in ("before_record", "after_record"):
            await scenario._until(
                lambda: c.configured_skip_tts is initial, "held switch", 5
            )
        release.set()
        await _reply_settled(c, 1, stops_before=0 if speak else None)
        await _await_publication(c, FIRST)
        first_state.append(_ownership_state(c, stages))
        await c.toggle(handler, transport, True)
        await scenario._until(lambda: c.configured_skip_tts is False, "next switch", 5)
        stops_before = c.archive_stops
        c.questions.append("Question two.")
        await handler(transport, {"type": "user_text", "text": c.questions[-1]}, "c")
        await _reply_settled(c, 2, stops_before=stops_before)
        await _await_publication(c, AUDIBLE)
        before_close.extend(_archives(c, client))
        await transport.handlers["on_client_disconnected"](
            transport, transport.webrtc_connection
        )

    with finalizing_runner(5) as runner:
        c.run(deliver, runner)
    clips = _archives(c, client)
    print("MUTE-FIRST-STATE", json.dumps(first_state), flush=True)
    c.check(
        [FIRST, AUDIBLE],
        ["voice" if speak else "text", "voice"],
        [*FIRST_SENTENCES, AUDIBLE] if speak else [AUDIBLE],
    )
    assert first_state == [EMPTY_OWNERSHIP]
    _assert_archive_snapshots(
        before_close,
        clips,
        [
            _clip(FIRST, "voice" if speak else "text", [3276, 6553] if speak else []),
            _clip(AUDIBLE, "voice", [9830] if speak else [3276]),
        ],
    )
    assert len(c.histories) == 2
    assert [flag for _, flag, _ in c.voice_frames[:3]] == [not speak] * 3


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_stored_voice_recovery_owns_audio_while_page_muted(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    client: Any,
) -> None:
    c = Conversation(monkeypatch, [AUDIBLE], tagged_audio=True)
    stages = _ownership_stages(monkeypatch)
    turn = c.sid + ":owned-recovery"
    claim = scenario._seed_answer_written_elsewhere(c.sid, turn, "Stored question.")
    c.store.commit_voice_reply(c.sid, [turn], {turn: claim}, "voice", "en", FIRST)
    c.questions.append("Stored question.")
    states: list[dict[str, Any]] = []
    before_close: list[dict[str, Any]] = []
    transport_pcm: list[tuple[int, int]] = []
    claim_states: list[Any] = []

    async def deliver(handler: Any, transport: Any) -> None:
        await c.toggle(handler, transport, False)
        await scenario._until(lambda: c.configured_skip_tts is True, "muted", 5)
        assert c.store.release_voice_intake_claims("peer-a") == 1
        await _reply_settled(c, 1, stops_before=0)
        await _await_publication(c, FIRST)
        states.append(_ownership_state(c, stages))
        intake = c.store.voice_intake(turn, include_pcm=False)
        assert intake is not None
        claim_states.append(
            (intake.state, intake.claim_token, intake.assistant_turn_id)
        )
        transport_pcm.append(
            (
                len(transport.output_processor.tts_audio),
                sum(len(f.audio) for f in transport.output_processor.tts_audio),
            )
        )
        _archives(c, client)
        await c.toggle(handler, transport, True)
        stops_before = c.archive_stops
        c.questions.append("Question two.")
        await handler(transport, {"type": "user_text", "text": c.questions[-1]}, "c")
        await _reply_settled(c, 2, stops_before=stops_before)
        await _await_publication(c, AUDIBLE)
        before_close.extend(_archives(c, client))
        await transport.handlers["on_client_disconnected"](
            transport, transport.webrtc_connection
        )

    with finalizing_runner(5) as runner:
        c.run(deliver, runner)
    print("MUTE-RECOVERY-TRANSPORT", json.dumps(transport_pcm), flush=True)
    c.check([FIRST, AUDIBLE], ["voice", "voice"], [*FIRST_SENTENCES, AUDIBLE])
    assert states == [EMPTY_OWNERSHIP]
    _assert_archive_snapshots(
        before_close,
        _archives(c, client),
        [
            _clip(FIRST, "voice", [3276, 6553]),
            _clip(AUDIBLE, "voice", [9830]),
        ],
    )
    assert transport_pcm == [(2, 9600)]
    first_row = next(
        row for row in c.store.session_turns(c.sid) if row["role"] == "assistant"
    )
    assert claim_states == [("completed", None, first_row["id"])]
    assert len(c.histories) == 1


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("speak", [False, True], ids=["off", "on"])
def test_unconfigured_courtesy_uses_the_recorded_speech_decision(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, client: Any, speak: bool
) -> None:
    c = Conversation(monkeypatch, [FIRST, AUDIBLE], tagged_audio=True)
    question = "Prior unanswered question."
    question_id = c.store.add_turn(c.sid, "user", "text", "en", question)
    c.questions.append(question)
    reached, release = asyncio.Event(), asyncio.Event()
    wait_for_scan = _courtesy_scan(monkeypatch, c.sid, c.store, question_id)
    record = pipeline.BotTextRelay._record

    async def hold(self: Any, text: str, end: LLMFullResponseEndFrame) -> Any:
        if text == FIRST:
            assert end.skip_tts is None
            assert c.configured_skip_tts is None
            reached.set()
            await release.wait()
        return await record(self, text, end)

    monkeypatch.setattr(pipeline.BotTextRelay, "_record", hold)
    before_close: list[dict[str, Any]] = []
    first_requests: list[str] = []
    first_pcm_frames: list[int] = []

    async def deliver(handler: Any, transport: Any) -> None:
        await asyncio.wait_for(reached.wait(), 6)
        await c.toggle(handler, transport, speak)
        release.set()
        await _reply_settled(c, 1, stops_before=0 if speak else None)
        await _await_publication(c, FIRST)
        await asyncio.wait_for(wait_for_scan(), 6)
        first_requests.extend(c.requests)
        first_pcm_frames.append(len(transport.output_processor.tts_audio))
        stops_before = c.archive_stops
        await c.toggle(handler, transport, True)
        await c.ask(handler, transport, "Next question.")
        await _reply_settled(c, 2, stops_before=stops_before)
        await _await_publication(c, AUDIBLE)
        before_close.extend(_archives(c, client))
        await transport.handlers["on_client_disconnected"](
            transport, transport.webrtc_connection
        )

    with finalizing_runner(5) as runner:
        c.run(deliver, runner)
    assert first_requests == (FIRST_SENTENCES if speak else [])
    assert first_pcm_frames == [2 if speak else 0]
    c.check(
        [FIRST, AUDIBLE],
        ["voice" if speak else "text", "voice"],
        [*FIRST_SENTENCES, AUDIBLE] if speak else [AUDIBLE],
    )
    _assert_archive_snapshots(
        before_close,
        _archives(c, client),
        [
            _clip(FIRST, "voice" if speak else "text", [3276, 6553] if speak else []),
            _clip(AUDIBLE, "voice", [9830] if speak else [3276]),
        ],
    )
    assert len(c.histories) == 2


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_refused_reply_write_creates_no_execution_or_synthesis(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    c = Conversation(monkeypatch, [FIRST])
    init = pipeline.BotTextRelay.__init__
    push_frame = pipeline.BotTextRelay.push_frame
    writes: list[str] = []
    executions: list[Any] = []

    def refuse(text: str, *_args: Any) -> None:
        writes.append(text)

    def install(self: Any, *, recorder: Any, **kwargs: Any) -> None:
        del recorder
        init(self, recorder=refuse, **kwargs)

    async def observe(self: Any, frame: Any, *args: Any, **kwargs: Any) -> None:
        if isinstance(frame, pipeline._SynthesisExecutionFrame):
            executions.append(frame)
        await push_frame(self, frame, *args, **kwargs)

    monkeypatch.setattr(pipeline.BotTextRelay, "__init__", install)
    monkeypatch.setattr(pipeline.BotTextRelay, "push_frame", observe)

    async def deliver(handler: Any, transport: Any) -> None:
        await c.toggle(handler, transport, True)
        await handler(transport, {"type": "user_text", "text": "A test question."}, "c")
        await _reply_settled(c, 1)

    with finalizing_runner(5) as runner:
        c.run(deliver, runner)
    assert writes == [FIRST]
    assert executions == []
    assert c.requests == []


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("speak", [False, True], ids=["off", "on"])
@pytest.mark.parametrize("path", ["fresh_intake", "stored_user", "partial_generation"])
def test_deadline_reply_uses_the_recorded_speaker_setting(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    client: Any,
    speak: bool,
    path: str,
) -> None:
    fresh = path == "fresh_intake"
    partial = path == "partial_generation"
    replies = [] if fresh else ["hold" if partial else "deadline"]
    c = Conversation(monkeypatch, replies, tagged_audio=True)
    words = "My first recording is still being recognized."
    text = pipeline.reply_deadline_note()
    spoken_requests = [
        "I'm sorry, I couldn't finish that reply.",
        "Please try again.",
    ]
    turn = c.sid + ":first-intake-deadline"
    release_stt = asyncio.Event()
    if fresh:
        scenario._simulate_stt_on_release(monkeypatch, words, blocked_until=release_stt)
    monkeypatch.setattr(pipeline, "_FOREGROUND_REPLY_DEADLINE_S", 0.65)
    saved: list[dict[str, Any]] = []
    forwarded: list[list[bytes]] = []
    pcm_at_stop: list[tuple[bytes, ...]] = []
    before_record: list[list[str]] = []
    record = pipeline.BotTextRelay._record

    async def trace_record(self: Any, reply: str, end: LLMFullResponseEndFrame) -> Any:
        assert reply == text
        before_record.append(list(c.requests))
        return await record(self, reply, end)

    monkeypatch.setattr(pipeline.BotTextRelay, "_record", trace_record)

    async def deliver(handler: Any, transport: Any) -> None:
        delivery_stopped = asyncio.Event()

        async def on_output(_processor: Any, frame: Any) -> None:
            if isinstance(frame, TTSStoppedFrame):
                pcm_at_stop.append(
                    tuple(bytes(audio.audio) for audio in _processor.tts_audio)
                )
                delivery_stopped.set()

        transport.output_processor.add_event_handler(
            "on_after_process_frame", on_output
        )
        await c.toggle(handler, transport, speak)
        await scenario._until(
            lambda: c.configured_skip_tts is (not speak), "speaker configured", 5
        )
        try:
            if fresh:
                await scenario._deliver_audio_turn(handler, transport, turn)
            else:
                await handler(
                    transport, {"type": "user_text", "text": "Please answer."}, "c"
                )
                if partial:
                    await scenario._until(
                        lambda: c.held_reply_ready, "partial words held", 5
                    )
            await scenario._until(
                lambda: len(c.ends) == 1, "deadline reply at the voice", 5
            )
            if not speak and not fresh:
                assert c.requests == []
            await asyncio.wait_for(c.voices[-1]._serialization_queue.join(), 8)
            await scenario._until(
                lambda: any(
                    message.get("type") == "transcript" and message.get("text") == text
                    for message in transport.output_processor.messages
                ),
                "deadline transcript shown",
                5,
            )
            if c.requests:
                await scenario._until(
                    lambda: c.archive_stops > 0, "deadline audio stopped", 5
                )
            if speak:
                await asyncio.wait_for(delivery_stopped.wait(), 5)
            forwarded.append(
                [frame.audio for frame in transport.output_processor.tts_audio]
            )
        finally:
            release_stt.set()
        if fresh:
            await scenario._until(
                lambda: scenario._completed(turn), "late recording bound to note", 8
            )
            intake = scenario._intake(turn)
            assert intake is not None
            c.sid = intake.session_id
        elif speak:
            await _await_publication(c, text)
        saved.extend(_archives(c, client))

    with finalizing_runner(5) as runner:
        if fresh:
            scenario._run_bot_with_delivery(
                monkeypatch,
                deliver,
                new_session=True,
                landings=c.landings,
                runner=runner,
            )
        else:
            c.run(deliver, runner)
    assert before_record == [[]]
    assert c.requests == (spoken_requests if speak else [])
    markers = [3276, 6553]
    expected_pcm = (
        [np.full(2400, marker, dtype="<i2").tobytes() for marker in markers]
        if speak
        else []
    )
    assert len(c.ends) == 1
    assert len(pcm_at_stop) == int(speak)
    expected_at_stop = [tuple(expected_pcm)] if speak else []
    assert [tuple(map(len, frames)) for frames in pcm_at_stop] == [
        tuple(map(len, frames)) for frames in expected_at_stop
    ], "PCM frame lengths at the transport stop"
    assert pcm_at_stop == expected_at_stop
    assert forwarded == [expected_pcm]
    transport = scenario._RecordingTransport.current
    assert transport is not None
    assert [
        frame.audio for frame in transport.output_processor.tts_audio
    ] == expected_pcm
    _assert_archive_snapshots(
        saved,
        _archives(c, client),
        [
            _clip(
                text,
                "voice" if speak else "text",
                markers if speak and not fresh else [],
            ),
        ],
    )


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize(
    ("partial", "switch_after_record", "switch_during_wait"),
    [
        pytest.param(False, False, False, id="steady-apology"),
        pytest.param(True, False, False, id="steady-fragment"),
        pytest.param(False, True, False, id="recorded-apology"),
        pytest.param(True, True, False, id="recorded-fragment"),
        pytest.param(True, False, True, id="wait-fragment"),
    ],
)
def test_muted_deadline_preserves_the_next_model_request(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    client: Any,
    partial: bool,
    switch_after_record: bool,
    switch_during_wait: bool,
) -> None:
    c = Conversation(
        monkeypatch, ["hold" if partial else "deadline", AUDIBLE], tagged_audio=True
    )
    note = pipeline.reply_deadline_note()
    record = pipeline.BotTextRelay._record
    recorded, release = asyncio.Event(), asyncio.Event()
    before_close: list[dict[str, Any]] = []

    async def hold_record(self: Any, reply: str, end: LLMFullResponseEndFrame) -> Any:
        result = await record(self, reply, end)
        if reply == note:
            assert isinstance(result, pipeline.PersistedVoiceTurn)
            assert not result.expects_audio
            recorded.set()
            if switch_after_record:
                await release.wait()
        return result

    monkeypatch.setattr(pipeline.BotTextRelay, "_record", hold_record)
    monkeypatch.setattr(pipeline, "_FOREGROUND_REPLY_DEADLINE_S", 1.1)

    async def deliver(handler: Any, transport: Any) -> None:
        await c.toggle(handler, transport, switch_during_wait)
        await scenario._until(
            lambda: c.configured_skip_tts is not switch_during_wait,
            "initial speaker setting",
            5,
        )
        c.questions.append("Please answer.")
        await handler(transport, {"type": "user_text", "text": c.questions[-1]}, "c")
        try:
            if switch_during_wait:
                await scenario._until(
                    lambda: c.held_reply_ready, "partial words held", 5
                )
                assert not recorded.is_set()
                await c.toggle(handler, transport, False)
            await asyncio.wait_for(recorded.wait(), 6)
            if switch_after_record:
                await c.toggle(handler, transport, True)
                await scenario._until(
                    lambda: c.configured_skip_tts is False, "speaker on after record", 5
                )
        finally:
            release.set()
        await _reply_settled(c, 1)
        await _await_publication(c, note)
        assert c.requests == []
        assert transport.output_processor.tts_audio == []
        assert c.archive_input_audio == []
        await c.toggle(handler, transport, True)
        await c.ask(handler, transport, "Next question.")
        await _reply_settled(c, 2, stops_before=0)
        await _await_publication(c, AUDIBLE)
        before_close.extend(_archives(c, client))
        await transport.handlers["on_client_disconnected"](
            transport, transport.webrtc_connection
        )

    with finalizing_runner(5) as runner:
        c.run(deliver, runner)
    _assert_archive_snapshots(
        before_close,
        _archives(c, client),
        [
            _clip(note, "text", []),
            _clip(AUDIBLE, "voice", [3276]),
        ],
    )
    assert len(c.histories) == 2
    print("R73C-NEXT-REQUEST", json.dumps(c.histories[-1]), flush=True)
    dialogue = [
        (m["role"], m["content"])
        for m in c.histories[-1]
        if m["role"] in ("user", "assistant")
    ]
    expected = [("user", "Please answer.")]
    keep_in_context = True
    if keep_in_context:
        expected.append(("assistant", note))
    expected.append(("user", "Next question."))
    assert dialogue == expected
    c.check(
        [note, AUDIBLE],
        ["text", "voice"],
        [AUDIBLE],
        history_texts=[note] if keep_in_context else [],
    )
