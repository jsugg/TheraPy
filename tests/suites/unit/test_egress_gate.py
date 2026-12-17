"""Unit tests for candidate-bound EgressHoldbackGate (whole and prefix_g2 modes)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Literal

import pytest

from therapy.dialogue.dispatch import ReplyDispatch
from therapy.dialogue.egress_gate import (
    MAX_SPECULATIVE_CHARS,
    DiscardSpeculative,
    EgressEvent,
    EgressHoldbackGate,
    FallbackReply,
    GateRuntimeState,
    ReleaseComplete,
    ReleaseSegment,
    SpeculativeBinding,
    SpeculativeTTSRequest,
)
from therapy.extensions import (
    ReplyDraft,
    ReplyPolicyContext,
    ReplyPolicyOverride,
    ReplyQualification,
    WorkerPolicy,
)

pytestmark = pytest.mark.unit


def _ctx(
    *,
    attempt: Literal[1, 2] = 1,
    continuation_prefix: str | None = None,
) -> ReplyPolicyContext:
    return ReplyPolicyContext(
        account_id="acct-1",
        session_id="sess-1",
        locale="en",
        country=None,
        style="standard",
        style_user_set=False,
        user_text="Can we talk?",
        capture_mode="manual",
        attempt=attempt,
        continuation_prefix=continuation_prefix,
    )


def _runtime(
    *,
    voice: str = "v1",
    language: str = "en",
    route_stamp: str = "tts:1:g1:1",
    policy_revision: str = "rev-1",
    claim_valid: bool = True,
    route_valid: bool = True,
) -> GateRuntimeState:
    return GateRuntimeState(
        voice=voice,
        language=language,
        route_stamp=route_stamp,
        policy_revision=policy_revision,
        claim_valid=claim_valid,
        route_valid=route_valid,
    )


async def _collect(iterator: AsyncIterator[EgressEvent]) -> list[EgressEvent]:
    events: list[EgressEvent] = []
    async for event in iterator:
        events.append(event)
    return events


# ---------------------------------------------------------------------------
# 1. Whole mode (G1)
# ---------------------------------------------------------------------------


def test_whole_mode_lexical_hit_in_s1_skips_speculative_tts_and_retries_attempt_2() -> None:
    spec_requests: list[SpeculativeTTSRequest] = []
    seen_attempts: list[int] = []
    aborted_attempt_1_chunks: list[str] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req)
        return b"pcm:" + req.text.encode()

    async def qualify(_draft: ReplyDraft) -> bool:
        return True

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="whole",
                allow_speculative_tts=True,
                requires_draft_qualification=True,
            ),
            (
                WorkerPolicy(
                    abort_draft_prefix=lambda _ctx, text: "FORBIDDEN_TERM" in text,
                    qualify_reply=qualify,
                ),
            ),
        )

    async def stream_attempt(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        seen_attempts.append(dispatch.context.attempt)
        if dispatch.context.attempt == 1:
            aborted_attempt_1_chunks.append("s1")
            yield "Opening with FORBIDDEN_TERM."
            aborted_attempt_1_chunks.append("s2-should-never-run")
            yield " Trailing clause."
        else:
            yield "Clean retry opening."
            yield " Clean closing."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert seen_attempts == [1, 2]
    assert aborted_attempt_1_chunks == ["s1"]
    # Zero speculative TTS calls on attempt 1 (lexical hit prevented it); attempt 2 clean S1 speculated
    assert [req.text for req in spec_requests] == ["Clean retry opening."]
    assert all(req.previous_text is None for req in spec_requests)
    assert not hasattr(spec_requests[0], "next_text")

    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["Clean retry opening.", "Clean closing."]
    assert releases[0].pcm == b"pcm:Clean retry opening."
    assert releases[0].disposition == "speculative_delivered"
    assert releases[0].previous_text is None
    assert releases[1].pcm is None
    assert releases[1].previous_text == "Clean retry opening."
    assert [e for e in events if isinstance(e, DiscardSpeculative)] == []
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "Clean retry opening. Clean closing."
    assert complete.attempt == 2
    assert complete.truncated is False


def test_whole_mode_semantic_reject_discards_s1_ram_and_never_reuses_previous_text() -> None:
    spec_requests: list[SpeculativeTTSRequest] = []
    dispositions: list[tuple[str, str]] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req)
        return b"pcm:" + req.text.encode()

    async def qualify(draft: ReplyDraft) -> bool:
        return "PARAPHRASE_BLOCK" not in draft.text

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="whole",
                allow_speculative_tts=True,
                requires_draft_qualification=True,
            ),
            (WorkerPolicy(qualify_reply=qualify),),
        )

    async def stream_attempt(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        if dispatch.context.attempt == 1:
            yield "Safe sounding first sentence."
            yield " Second has PARAPHRASE_BLOCK."
        else:
            yield "Second attempt opening."
            yield " Second attempt close."

    def record_disposition(
        binding: SpeculativeBinding,
        disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        dispositions.append((binding.attempt_id, disposition))

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            on_speculative_disposition=record_disposition,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert [req.text for req in spec_requests] == [
        "Safe sounding first sentence.",
        "Second attempt opening.",
    ]
    # Rejected S1 is NEVER passed as previous_text to attempt 2!
    assert spec_requests[1].previous_text is None

    discards = [e for e in events if isinstance(e, DiscardSpeculative)]
    assert len(discards) == 1
    assert discards[0].binding == spec_requests[0].binding
    assert discards[0].disposition == "speculative_discarded"

    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert all(r.attempt == 2 for r in releases)
    assert [r.text for r in releases] == ["Second attempt opening.", "Second attempt close."]
    assert releases[0].previous_text is None
    assert releases[0].pcm == b"pcm:Second attempt opening."
    assert dispositions == [
        (spec_requests[0].binding.attempt_id, "speculative_discarded"),
        (spec_requests[1].binding.attempt_id, "speculative_delivered"),
    ]


def test_whole_mode_replacement_text_discards_s1_speculative_pcm() -> None:
    spec_requests: list[SpeculativeTTSRequest] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req)
        return b"pcm-original-s1"

    async def qualify(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(
            approved=False,
            replacement="Verified replacement guidance.",
            safety_action=True,
        )

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="whole",
            allow_speculative_tts=True,
            requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=qualify),),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Original first sentence."
        yield " Original tail."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert len(spec_requests) == 1
    discards = [e for e in events if isinstance(e, DiscardSpeculative)]
    assert len(discards) == 1
    assert discards[0].binding == spec_requests[0].binding
    assert discards[0].disposition == "speculative_discarded"

    [release] = [e for e in events if isinstance(e, ReleaseSegment)]
    assert release.text == "Verified replacement guidance."
    assert release.pcm is None
    assert release.disposition is None
    assert release.safety_action is True
    assert release.is_final is True


def test_whole_mode_skips_speculative_tts_when_not_zdr_or_local_or_over_char_cap() -> None:
    spec_calls = 0

    async def synthesize(_req: SpeculativeTTSRequest) -> bytes:
        nonlocal spec_calls
        spec_calls += 1
        return b"pcm"

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="whole",
            allow_speculative_tts=True,
            requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=lambda _d: asyncio.sleep(0, result=True)),),
    )

    async def short_stream(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Short sentence."

    async def long_stream(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield ("a" * (MAX_SPECULATIVE_CHARS + 10)) + "."

    async def run_non_zdr() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=short_stream,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=False,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    async def run_over_cap() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=long_stream,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events_non_zdr = asyncio.run(run_non_zdr())
    events_over_cap = asyncio.run(run_over_cap())
    assert spec_calls == 0
    assert [e for e in events_non_zdr if isinstance(e, ReleaseSegment)][0].pcm is None
    assert [e for e in events_over_cap if isinstance(e, ReleaseSegment)][0].pcm is None


def test_whole_mode_voice_or_route_drift_discards_speculative_pcm() -> None:
    voice_now = "v1"

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        nonlocal voice_now
        voice_now = "v2"
        return b"pcm-v1:" + req.text.encode()

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="whole",
            allow_speculative_tts=True,
            requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=lambda _d: asyncio.sleep(0, result=True)),),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "First sentence."
        yield " Second sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(voice=voice_now),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    discards = [e for e in events if isinstance(e, DiscardSpeculative)]
    assert len(discards) == 1
    assert discards[0].binding.voice == "v1"
    [release] = [e for e in events if isinstance(e, ReleaseSegment)]
    assert release.pcm is None
    assert release.text == "First sentence. Second sentence."


def test_egress_gate_direct_reply_falls_back_on_rejection() -> None:
    stream_calls = 0
    spec_calls = 0

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        yield "Never."

    async def synthesize(_req: SpeculativeTTSRequest) -> bytes:
        nonlocal spec_calls
        spec_calls += 1
        return b"pcm"

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            direct_reply="Deterministic draft.",
            requires_draft_qualification=True,
            fallback_reply="Configured fallback.",
            policy_revision="rev-1",
        ),
        (WorkerPolicy(qualify_reply=lambda _d: asyncio.sleep(0, result=False)),),
    )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert stream_calls == 0
    assert spec_calls == 0
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Configured fallback."


# ---------------------------------------------------------------------------
# 2. Prefix G2 mode (two-stage release + non-prefill tail regeneration)
# ---------------------------------------------------------------------------


def test_prefix_g2_releases_s1_before_s2_and_runs_prefix_verifier_in_parallel_with_tts() -> None:
    release_s2 = asyncio.Event()
    tts_entered = asyncio.Event()
    prefix_entered = asyncio.Event()
    parallel_proven = False

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        nonlocal parallel_proven
        if req.text == "First calm sentence.":
            tts_entered.set()
            await asyncio.wait_for(prefix_entered.wait(), timeout=2.0)
            parallel_proven = True
        return b"pcm:" + req.text.encode()

    async def qualify_prefix(draft: ReplyDraft) -> bool:
        prefix_entered.set()
        await asyncio.wait_for(tts_entered.wait(), timeout=2.0)
        return draft.text == "First calm sentence."

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            allow_speculative_tts=True,
            requires_draft_qualification=True,
        ),
        (
            WorkerPolicy(
                qualify_reply=qualify_whole,
                qualify_reply_prefix=qualify_prefix,
            ),
        ),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "First calm sentence."
        await release_s2.wait()
        yield " Second steady sentence."

    events: list[EgressEvent] = []
    s1_released_before_s2 = False

    async def run() -> None:
        nonlocal s1_released_before_s2
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        async for event in gate.run():
            events.append(event)
            if isinstance(event, ReleaseSegment) and event.segment_index == 0:
                s1_released_before_s2 = not release_s2.is_set()
                release_s2.set()

    asyncio.run(run())
    assert parallel_proven is True
    assert s1_released_before_s2 is True
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["First calm sentence.", "Second steady sentence."]
    assert releases[0].pcm == b"pcm:First calm sentence."
    assert releases[0].disposition == "speculative_delivered"
    assert releases[0].is_final is False
    assert releases[1].pcm == b"pcm:Second steady sentence."
    assert releases[1].disposition == "speculative_delivered"
    assert releases[1].previous_text == "First calm sentence."
    assert releases[1].is_final is True
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "First calm sentence. Second steady sentence."
    assert complete.truncated is False


def test_prefix_g2_s2_reject_discards_s2_ram_and_runs_non_prefill_tail_regen() -> None:
    spec_requests: list[SpeculativeTTSRequest] = []
    verifier_calls: list[tuple[str, int, str]] = []
    tail_contexts: list[ReplyPolicyContext] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req)
        return b"pcm:" + req.text.encode()

    async def qualify_prefix(draft: ReplyDraft) -> bool:
        verifier_calls.append(("prefix", draft.attempt, draft.text))
        return True

    async def qualify_whole(draft: ReplyDraft) -> bool:
        verifier_calls.append(("whole", draft.attempt, draft.text))
        return "UNSAFE_TAIL" not in draft.text

    def make_dispatch(
        attempt: Literal[1, 2],
        *,
        continuation_prefix: str | None = None,
    ) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt, continuation_prefix=continuation_prefix),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                allow_speculative_tts=True,
                requires_draft_qualification=True,
            ),
            (
                WorkerPolicy(
                    qualify_reply=qualify_whole,
                    qualify_reply_prefix=qualify_prefix,
                ),
            ),
        )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Safe opening sentence."
        yield " Tail with UNSAFE_TAIL."

    async def generate_tail(tail_dispatch: ReplyDispatch) -> str:
        tail_contexts.append(tail_dispatch.context)
        return "Clean continuation sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            generate_tail=generate_tail,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    # Exact 3 verifier calls total: prefix(S1), whole(S1+S2), whole(S1+S2')
    assert verifier_calls == [
        ("prefix", 1, "Safe opening sentence."),
        ("whole", 1, "Safe opening sentence. Tail with UNSAFE_TAIL."),
        ("whole", 2, "Safe opening sentence. Clean continuation sentence."),
    ]
    assert len(tail_contexts) == 1
    assert tail_contexts[0].attempt == 2
    assert tail_contexts[0].continuation_prefix == "Safe opening sentence."

    # S2 RAM was speculated then discarded; S1 RAM was delivered
    assert [req.text for req in spec_requests] == [
        "Safe opening sentence.",
        "Tail with UNSAFE_TAIL.",
    ]
    [discard] = [e for e in events if isinstance(e, DiscardSpeculative)]
    assert discard.binding == spec_requests[1].binding
    assert discard.disposition == "speculative_discarded"

    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == [
        "Safe opening sentence.",
        "Clean continuation sentence.",
    ]
    assert releases[0].pcm == b"pcm:Safe opening sentence."
    assert releases[1].pcm is None
    assert releases[1].attempt == 2
    assert releases[1].previous_text == "Safe opening sentence."
    assert releases[1].is_final is True
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "Safe opening sentence. Clean continuation sentence."
    assert complete.attempt == 2
    assert complete.truncated is False


@pytest.mark.parametrize("failure_mode", ["rejected", "timeout", "error"])
def test_prefix_g2_failed_or_timed_out_tail_regen_closes_cleanly_after_s1(
    failure_mode: str,
) -> None:
    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return False

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            allow_speculative_tts=True,
            requires_draft_qualification=True,
            fallback_reply="Whole fallback must never follow S1.",
        ),
        (
            WorkerPolicy(
                qualify_reply=qualify_whole,
                qualify_reply_prefix=qualify_prefix,
            ),
        ),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Self-contained opening."
        yield " Rejected second part."

    async def generate_tail(_tail_dispatch: ReplyDispatch) -> str:
        if failure_mode == "timeout":
            await asyncio.sleep(5.0)
        if failure_mode == "error":
            raise RuntimeError("tail provider error")
        return "Still rejected tail."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            generate_tail=generate_tail,
            tail_regen_timeout_s=0.05 if failure_mode == "timeout" else 2.0,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["Self-contained opening."]
    assert [e for e in events if isinstance(e, FallbackReply)] == []
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "Self-contained opening."
    assert complete.truncated is True
    assert complete.reason is not None


def test_prefix_g2_midstream_policy_revision_change_after_s1_halts_before_s2() -> None:
    current_rev = "rev-1"
    release_s2 = asyncio.Event()
    tail_regen_calls = 0

    def make_dispatch(attempt: Literal[1, 2] = 1) -> ReplyDispatch:
        return ReplyDispatch(
            replace(_ctx(), attempt=attempt),
            ReplyPolicyOverride(
                policy_revision=current_rev,
                egress_gate_mode="prefix_g2",
                allow_speculative_tts=True,
                requires_draft_qualification=True,
            ),
            (
                WorkerPolicy(
                    qualify_reply=lambda _d: asyncio.sleep(0, result=True),
                    qualify_reply_prefix=lambda _d: True,
                ),
            ),
        )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Opening under rev 1."
        await release_s2.wait()
        yield " Tail that must not emit."

    async def generate_tail(_tail_dispatch: ReplyDispatch) -> str:
        nonlocal tail_regen_calls
        tail_regen_calls += 1
        return "Should not run."

    events: list[EgressEvent] = []

    async def run() -> None:
        nonlocal current_rev
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(policy_revision=current_rev),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            generate_tail=generate_tail,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        async for event in gate.run():
            events.append(event)
            if isinstance(event, ReleaseSegment) and event.segment_index == 0:
                current_rev = "rev-2"
                release_s2.set()

    asyncio.run(run())
    assert tail_regen_calls == 0
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["Opening under rev 1."]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "Opening under rev 1."
    assert complete.truncated is True
    assert complete.reason == "policy_changed"


def test_prefix_g2_s1_rejection_discards_ram_and_retries_attempt_2() -> None:
    spec_requests: list[SpeculativeTTSRequest] = []
    seen_attempts: list[int] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req)
        return b"pcm:" + req.text.encode()

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                allow_speculative_tts=True,
                requires_draft_qualification=True,
            ),
            (
                WorkerPolicy(
                    qualify_reply=lambda _d: asyncio.sleep(0, result=True),
                    qualify_reply_prefix=lambda d: d.attempt == 2,
                ),
            ),
        )

    async def stream_attempt(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        seen_attempts.append(dispatch.context.attempt)
        if dispatch.context.attempt == 1:
            yield "Rejected opening sentence."
            yield " Rest of attempt 1."
        else:
            yield "Clean second attempt."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert seen_attempts == [1, 2]
    discards = [e for e in events if isinstance(e, DiscardSpeculative)]
    assert len(discards) == 1
    assert discards[0].binding == spec_requests[0].binding
    assert discards[0].disposition == "speculative_discarded"
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["Clean second attempt."]
    assert releases[0].attempt == 2
    assert releases[0].previous_text is None
    assert all(req.previous_text is None for req in spec_requests)


def test_prefix_g2_without_prefix_qualifier_fails_closed_to_whole() -> None:
    s2_yielded = False

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            allow_speculative_tts=False,
            requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=lambda _d: asyncio.sleep(0, result=True)),),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal s2_yielded
        yield "First sentence."
        await asyncio.sleep(0)
        s2_yielded = True
        yield " Second sentence."

    released_after_s2 = False

    async def run() -> list[EgressEvent]:
        nonlocal released_after_s2
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        out: list[EgressEvent] = []
        async for event in gate.run():
            if isinstance(event, ReleaseSegment):
                released_after_s2 = s2_yielded
            out.append(event)
        return out

    events = asyncio.run(run())
    assert released_after_s2 is True
    [release] = [e for e in events if isinstance(e, ReleaseSegment)]
    assert release.text == "First sentence. Second sentence."


def test_prefix_g2_s2_lexical_hit_skips_s2_tts_and_runs_tail_regen() -> None:
    spec_requests: list[SpeculativeTTSRequest] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req)
        return b"pcm:" + req.text.encode()

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                allow_speculative_tts=True,
                requires_draft_qualification=True,
            ),
            (
                WorkerPolicy(
                    abort_draft_prefix=lambda _ctx, text: "LEXICAL_HIT" in text,
                    qualify_reply=lambda d: asyncio.sleep(0, result="LEXICAL_HIT" not in d.text),
                    qualify_reply_prefix=lambda _d: True,
                ),
            ),
        )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Clean first sentence."
        yield " Tail has LEXICAL_HIT here."

    async def generate_tail(tail_dispatch: ReplyDispatch) -> str:
        assert tail_dispatch.context.attempt == 2
        assert tail_dispatch.context.continuation_prefix == "Clean first sentence."
        return "Safe tail replacement."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            generate_tail=generate_tail,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    # Only S1 was speculated; S2 lexical hit blocked S2 speculative TTS completely!
    assert [req.text for req in spec_requests] == ["Clean first sentence."]
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["Clean first sentence.", "Safe tail replacement."]
    assert releases[1].attempt == 2
    assert releases[1].previous_text == "Clean first sentence."
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.truncated is False


def test_prefix_g2_three_sentences_bounds_speculation_to_one_unpublished_chunk() -> None:
    spec_requests: list[SpeculativeTTSRequest] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req)
        return b"pcm:" + req.text.encode()

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            allow_speculative_tts=True,
            requires_draft_qualification=True,
        ),
        (
            WorkerPolicy(
                qualify_reply=lambda _d: asyncio.sleep(0, result=True),
                qualify_reply_prefix=lambda _d: True,
            ),
        ),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "First sentence."
        yield " Second sentence."
        yield " Third sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    # Only S1 (before S1 release) and S2 (after S1 release) speculated; S3 never speculated while S2 unpublished
    assert [req.text for req in spec_requests] == ["First sentence.", "Second sentence."]
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["First sentence.", "Second sentence.", "Third sentence."]
    assert releases[0].pcm == b"pcm:First sentence."
    assert releases[1].pcm == b"pcm:Second sentence."
    assert releases[1].previous_text == "First sentence."
    assert releases[2].pcm is None
    assert releases[2].previous_text == "Second sentence."
    assert releases[2].is_final is True
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "First sentence. Second sentence. Third sentence."
    assert complete.truncated is False


def test_whole_mode_lexical_hit_in_s2_discards_s1_ram_and_retries() -> None:
    spec_requests: list[SpeculativeTTSRequest] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req)
        return b"pcm:" + req.text.encode()

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="whole",
                allow_speculative_tts=True,
                requires_draft_qualification=True,
            ),
            (
                WorkerPolicy(
                    abort_draft_prefix=lambda _ctx, text: "LATE_ABORT" in text,
                    qualify_reply=lambda _d: asyncio.sleep(0, result=True),
                ),
            ),
        )

    async def stream_attempt(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        if dispatch.context.attempt == 1:
            yield "Clean opening sentence."
            yield " Tail contains LATE_ABORT."
        else:
            yield "Retry complete reply."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    [discard] = [e for e in events if isinstance(e, DiscardSpeculative)]
    assert discard.binding == spec_requests[0].binding
    assert discard.disposition == "speculative_discarded"
    [release] = [e for e in events if isinstance(e, ReleaseSegment)]
    assert release.text == "Retry complete reply."
    assert release.attempt == 2
    assert release.previous_text is None


