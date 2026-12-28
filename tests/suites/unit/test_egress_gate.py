"""Unit tests for candidate-bound EgressHoldbackGate (whole and prefix_g2 modes)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import replace
from typing import Literal, cast

import pytest

from therapy import extensions
from therapy.dialogue import egress_gate as egress_gate_mod
from therapy.dialogue.dispatch import ReplyDispatch, resolve_reply_dispatch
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


@pytest.mark.parametrize(
    ("mode", "draft"),
    [
        ("whole", "First calm sentence. Second steady sentence."),
        ("prefix_g2", "Short unpunctuated draft"),
    ],
    ids=["whole-opening", "prefix-eof"],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_whole_draft_opening_uses_s1_speculation_flag(
    mode: Literal["whole", "prefix_g2"], draft: str, legacy: bool,
) -> None:
    invoked: list[str] = []
    prefix_checks: list[str] = []

    async def synthesize(request: SpeculativeTTSRequest) -> bytes:
        invoked.append(request.text)
        return request.text.encode()

    def qualify_prefix(candidate: ReplyDraft) -> bool:
        prefix_checks.append(candidate.text)
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode=mode,
            allow_speculative_tts=legacy,
            allow_s1_speculative_tts=False,
            allow_s2_speculative_tts=True,
        ),
        (
            WorkerPolicy(
                qualify_reply=lambda _d: asyncio.sleep(0, result=True),
                qualify_reply_prefix=qualify_prefix,
            ),
        ),
    )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=lambda _d: _async_chunks([draft]),
            refresh=lambda: dispatch,
            check_runtime=_runtime,
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert invoked == []
    assert prefix_checks == []
    [release] = [e for e in events if isinstance(e, ReleaseSegment)]
    assert release.text == draft
    assert release.is_final
    assert release.pcm is None
    assert release.disposition is None


def test_whole_mode_lexical_hit_in_s1_skips_speculative_tts_and_retries_attempt_2() -> None:
    spec_requests: list[SpeculativeTTSRequest] = []
    seen_attempts: list[int] = []
    aborted_attempt_1_chunks: list[str] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req)
        return b"pcm:" + req.text.encode()

    async def qualify(_draft: ReplyDraft) -> bool:
        return True

    def abort_prefix(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "FORBIDDEN_TERM" in text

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
                    abort_draft_prefix=abort_prefix,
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


@pytest.mark.parametrize("limit", ["retention", "missing-synthesizer", "char-cap"])
def test_whole_mode_skips_speculative_tts_when_prerequisite_is_missing(limit: str) -> None:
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

    draft = ("a" * (MAX_SPECULATIVE_CHARS + 10)) + "." if limit == "char-cap" else "Short sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=lambda _d: _async_chunks([draft]),
            refresh=lambda: dispatch,
            check_runtime=_runtime,
            synthesize_speculative=None if limit == "missing-synthesizer" else synthesize,
            tts_is_zdr_or_local=limit != "retention",
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert spec_calls == 0
    [release] = [e for e in events if isinstance(e, ReleaseSegment)]
    assert release.text == draft
    assert release.pcm is None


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


@pytest.mark.parametrize(
    ("legacy", "s1", "s2", "expected_stages"),
    [
        (False, False, True, ("s2",)),
        (True, False, True, ("s2",)),
        (False, True, False, ("s1",)),
        (True, True, False, ("s1",)),
        (False, None, None, ()),
        (True, None, None, ("s1", "s2")),
        (True, None, False, ("s1",)),
        (True, False, None, ("s2",)),
    ],
    ids=[
        "only-s2-legacy-off", "only-s2-legacy-on", "only-s1-legacy-off", "only-s1-legacy-on",
        "legacy-off", "legacy-on", "s1-inherits", "s2-inherits",
    ],
)
def test_prefix_g2_applies_speculation_flags_to_each_segment(
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
    s1: bool | None,
    s2: bool | None,
    expected_stages: tuple[str, ...],
) -> None:
    opening, tail = "First calm sentence.", "Second steady sentence."
    draft = f"{opening} {tail}"
    requests: list[SpeculativeTTSRequest] = []
    dispositions: list[tuple[SpeculativeBinding, str]] = []

    async def synthesize(request: SpeculativeTTSRequest) -> bytes:
        requests.append(request)
        return request.text.encode()

    override = ReplyPolicyOverride(
        policy_revision="rev-1", egress_gate_mode="prefix_g2", allow_speculative_tts=legacy,
    )
    if s1 is not None or s2 is not None:
        override = replace(override, allow_s1_speculative_tts=s1, allow_s2_speculative_tts=s2)
    policy = WorkerPolicy(
        reply_policy=lambda _ctx: override,
        qualify_reply=lambda _d: asyncio.sleep(0, result=True),
        qualify_reply_prefix=lambda _d: True,
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: (policy,))
    dispatch = resolve_reply_dispatch(_ctx())
    assert dispatch is not None

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=lambda _d: _async_chunks([opening, f" {tail}"]),
            refresh=lambda: dispatch,
            check_runtime=_runtime,
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            on_speculative_disposition=lambda binding, status: dispositions.append((binding, status)),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    expected_requests = {"s1": (opening, None), "s2": (tail, opening)}
    assert [(request.text, request.previous_text) for request in requests] == [
        expected_requests[stage] for stage in expected_stages
    ]
    assert dispositions == [(request.binding, "speculative_delivered") for request in requests]
    assert not any(isinstance(event, DiscardSpeculative) for event in events)
    releases = [event for event in events if isinstance(event, ReleaseSegment)]
    assert [(segment.text, segment.previous_text, segment.is_final) for segment in releases] == [
        (opening, None, False), (tail, opening, True),
    ]
    for stage, segment in zip(("s1", "s2"), releases, strict=True):
        enabled = stage in expected_stages
        assert segment.pcm == (segment.text.encode() if enabled else None)
        assert segment.disposition == ("speculative_delivered" if enabled else None)
    [complete] = [event for event in events if isinstance(event, ReleaseComplete)]
    assert complete.text == draft
    assert not complete.truncated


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

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return True

    def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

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
                    qualify_reply=qualify_whole,
                    qualify_reply_prefix=qualify_prefix,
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

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return True

    def qualify_prefix(draft: ReplyDraft) -> bool:
        return draft.attempt == 2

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
                    qualify_reply=qualify_whole,
                    qualify_reply_prefix=qualify_prefix,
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

    async def qualify_whole(draft: ReplyDraft) -> bool:
        return "LEXICAL_HIT" not in draft.text

    def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

    def abort_prefix(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "LEXICAL_HIT" in text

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
                    abort_draft_prefix=abort_prefix,
                    qualify_reply=qualify_whole,
                    qualify_reply_prefix=qualify_prefix,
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
    all_chunks_yielded = asyncio.Event()
    s1_released = asyncio.Event()
    s1_prefix_entered = asyncio.Event()
    s2_synth_entered = asyncio.Event()
    s2_waited_for_s1_release = False
    unpublished_in_flight = 0
    max_unpublished = 0
    requests_before_s1_release: list[str] = []
    requests_during_s2_qual: list[str] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        nonlocal s2_waited_for_s1_release, unpublished_in_flight, max_unpublished
        spec_requests.append(req)
        unpublished_in_flight += 1
        max_unpublished = max(max_unpublished, unpublished_in_flight)
        if req.text == "Second sentence.":
            s2_waited_for_s1_release = s1_released.is_set()
            s2_synth_entered.set()
        return b"pcm:" + req.text.encode()

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        s1_prefix_entered.set()
        await asyncio.wait_for(all_chunks_yielded.wait(), timeout=2.0)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        requests_before_s1_release.extend(req.text for req in spec_requests)
        return True

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        await asyncio.wait_for(s2_synth_entered.wait(), timeout=2.0)
        await asyncio.sleep(0)
        requests_during_s2_qual.extend(req.text for req in spec_requests)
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
        yield "First sentence."
        await asyncio.wait_for(s1_prefix_entered.wait(), timeout=2.0)
        yield " Second sentence."
        yield " Third sentence."
        all_chunks_yielded.set()

    async def run() -> list[EgressEvent]:
        nonlocal unpublished_in_flight
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        out: list[EgressEvent] = []
        async for event in gate.run():
            if isinstance(event, ReleaseSegment):
                if event.segment_index == 0:
                    assert [req.text for req in spec_requests] == ["First sentence."]
                    s1_released.set()
                if event.pcm is not None:
                    unpublished_in_flight -= 1
            out.append(event)
        return out

    events = asyncio.run(run())
    # Only S1 (before S1 release) and S2 (after S1 release) speculated; S3 never speculated while S2 unpublished
    assert requests_before_s1_release == ["First sentence."]
    assert s2_waited_for_s1_release is True
    assert requests_during_s2_qual == ["First sentence.", "Second sentence."]
    assert max_unpublished == 1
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

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return True

    def abort_prefix(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "LATE_ABORT" in text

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
                    abort_draft_prefix=abort_prefix,
                    qualify_reply=qualify_whole,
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


# ---------------------------------------------------------------------------
# 3. Post-synthesis drift, EOF-before-S1, tail regen, safety_action, cancel, aclose
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["whole", "g2_s1", "g2_s2"])
@pytest.mark.parametrize(
    "drift_kind",
    ["voice", "language", "route_stamp", "policy_revision", "route_invalid", "claim_invalid"],
)
def test_post_synthesis_drift_rechecks_binding_and_policy_before_release(
    stage: Literal["whole", "g2_s1", "g2_s2"],
    drift_kind: str,
) -> None:
    target_text = "Second sentence." if stage == "g2_s2" else "First sentence."
    mode: Literal["whole", "prefix_g2"] = "whole" if stage == "whole" else "prefix_g2"
    runtime_state = _runtime()
    current_rev = "rev-1"
    allow_synth = asyncio.Event()
    qual_done = asyncio.Event()
    dispositions: list[tuple[str, str]] = []
    target_attempt_ids: list[str] = []

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        if stage == "g2_s1":
            qual_done.set()
        return True

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        if stage in ("whole", "g2_s2"):
            qual_done.set()
        return True

    def make_dispatch(attempt: Literal[1, 2] = 1) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision=current_rev,
                egress_gate_mode=mode,
                allow_speculative_tts=True,
                requires_draft_qualification=True,
                fallback_reply="Fallback after drift.",
            ),
            (
                WorkerPolicy(
                    qualify_reply=qualify_whole,
                    qualify_reply_prefix=qualify_prefix if mode == "prefix_g2" else None,
                ),
            ),
        )

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        if req.text == target_text:
            target_attempt_ids.append(req.binding.attempt_id)
            await asyncio.wait_for(allow_synth.wait(), timeout=2.0)
            return b"STALE_PCM:" + req.text.encode()
        return b"FRESH_PCM:" + req.text.encode()

    async def stream_attempt(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        if dispatch.context.attempt == 2:
            yield "Attempt two clean reply."
            return
        yield "First sentence."
        yield " Second sentence."

    async def mutate_while_pending() -> None:
        nonlocal runtime_state, current_rev
        await asyncio.wait_for(qual_done.wait(), timeout=2.0)
        # Let the gate finish its pre-synthesis policy check and suspend on slot.task.
        for _ in range(6):
            await asyncio.sleep(0)
        if drift_kind == "voice":
            runtime_state = replace(runtime_state, voice="v2")
        elif drift_kind == "language":
            runtime_state = replace(runtime_state, language="es")
        elif drift_kind == "route_stamp":
            runtime_state = replace(runtime_state, route_stamp="tts:2:g2:9")
        elif drift_kind == "policy_revision":
            current_rev = "rev-2"
            runtime_state = replace(runtime_state, policy_revision="rev-2")
        elif drift_kind == "route_invalid":
            runtime_state = replace(runtime_state, route_valid=False)
        elif drift_kind == "claim_invalid":
            runtime_state = replace(runtime_state, claim_valid=False)
        allow_synth.set()

    async def run() -> list[EgressEvent]:
        mutator = asyncio.create_task(mutate_while_pending())
        try:
            gate = EgressHoldbackGate(
                dispatch=make_dispatch(1),
                stream_attempt=stream_attempt,
                refresh=lambda attempt: make_dispatch(attempt),
                check_runtime=lambda: runtime_state,
                synthesize_speculative=synthesize,
                tts_is_zdr_or_local=True,
                on_speculative_disposition=lambda b, d: dispositions.append((b.attempt_id, d)),
                deadline=asyncio.get_running_loop().time() + 5.0,
            )
            return await _collect(gate.run())
        finally:
            await mutator

    events = asyncio.run(run())
    assert len(target_attempt_ids) == 1
    stale_id = target_attempt_ids[0]
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert all(r.pcm is None or not r.pcm.startswith(b"STALE_PCM:") for r in releases)
    assert (stale_id, "speculative_discarded") in dispositions
    assert (stale_id, "speculative_delivered") not in dispositions
    discards = [e for e in events if isinstance(e, DiscardSpeculative)]
    assert any(d.binding.attempt_id == stale_id and d.disposition == "speculative_discarded" for d in discards)

    if drift_kind in ("voice", "language", "route_stamp"):
        if stage == "g2_s1":
            assert releases[0].text == "First sentence."
            assert releases[0].pcm is None
            assert releases[0].disposition is None
        elif stage == "g2_s2":
            assert [r.text for r in releases] == ["First sentence.", "Second sentence."]
            assert releases[1].pcm is None
            assert releases[1].disposition is None
        else:
            assert [r.text for r in releases] == ["First sentence. Second sentence."]
            assert releases[0].pcm is None
            assert releases[0].disposition is None
    elif stage == "g2_s2":
        assert [r.text for r in releases] == ["First sentence."]
        [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
        assert complete.text == "First sentence."
        assert complete.truncated is True
    elif drift_kind == "policy_revision":
        assert all(r.text != "First sentence." for r in releases)
        assert any(r.attempt == 2 and r.text == "Attempt two clean reply." for r in releases)
    else:
        assert releases == []
        [fallback] = [e for e in events if isinstance(e, FallbackReply)]
        assert fallback.reason == "policy_or_route_changed"


def test_whole_mode_rechecks_policy_before_second_release_segment() -> None:
    current_rev = "rev-1"

    async def qualify(_draft: ReplyDraft) -> bool:
        return True

    def make_dispatch() -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(),
            ReplyPolicyOverride(
                policy_revision=current_rev,
                egress_gate_mode="whole",
                allow_speculative_tts=True,
                requires_draft_qualification=True,
            ),
            (WorkerPolicy(qualify_reply=qualify),),
        )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "First sentence."
        yield " Remainder sentence."

    async def run() -> list[EgressEvent]:
        nonlocal current_rev
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(),
            stream_attempt=stream_attempt,
            refresh=make_dispatch,
            check_runtime=lambda: _runtime(policy_revision=current_rev),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        out: list[EgressEvent] = []
        async for event in gate.run():
            out.append(event)
            if isinstance(event, ReleaseSegment) and event.segment_index == 0:
                current_rev = "rev-2"
        return out

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["First sentence."]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "First sentence."
    assert complete.truncated is True


@pytest.mark.parametrize("whole_approves", [False, True])
def test_prefix_g2_eof_before_s1_uses_single_whole_verdict(whole_approves: bool) -> None:
    prefix_calls: list[str] = []
    whole_calls: list[tuple[int, str]] = []

    async def qualify_prefix(draft: ReplyDraft) -> bool:
        prefix_calls.append(draft.text)
        return True

    async def qualify_whole(draft: ReplyDraft) -> bool:
        whole_calls.append((draft.attempt, draft.text))
        if draft.attempt == 1:
            return whole_approves
        return True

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
                    qualify_reply=qualify_whole,
                    qualify_reply_prefix=qualify_prefix,
                ),
            ),
        )

    async def stream_attempt(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        if dispatch.context.attempt == 1:
            yield "Short unpunctuated draft"
        else:
            yield "Approved retry reply."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert prefix_calls == []
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    if whole_approves:
        assert whole_calls == [(1, "Short unpunctuated draft")]
        assert len(releases) == 1
        assert releases[0].text == "Short unpunctuated draft"
        assert releases[0].is_final is True
    else:
        assert whole_calls == [
            (1, "Short unpunctuated draft"),
            (2, "Approved retry reply."),
        ]
        assert all(r.text != "Short unpunctuated draft" for r in releases)
        assert [r.text for r in releases] == ["Approved retry reply."]


@pytest.mark.parametrize("hooks", [(), (WorkerPolicy(),)])
def test_prefix_g2_requires_positive_prefix_verifier_when_qualification_required(
    hooks: tuple[WorkerPolicy, ...],
) -> None:
    stream_calls = 0
    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            requires_draft_qualification=True,
            fallback_reply="No verifier fallback.",
        ),
        hooks,
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        yield "First sentence."
        await asyncio.sleep(0)
        yield " Second sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        assert gate.effective_mode(dispatch) == "whole"
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert stream_calls == 0
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "No verifier fallback."
    assert fallback.reason == "policy_unavailable"


@pytest.mark.parametrize("drop_hooks", [False, True])
def test_prefix_g2_tail_regen_still_verifies_when_attempt_2_drops_qualification_flag(
    drop_hooks: bool,
) -> None:
    whole_calls: list[tuple[int, str]] = []

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def qualify_whole(draft: ReplyDraft) -> bool:
        whole_calls.append((draft.attempt, draft.text))
        return "BAD_TAIL" not in draft.text

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        hooks: tuple[WorkerPolicy, ...] = (
            ()
            if attempt == 2 and drop_hooks
            else (WorkerPolicy(qualify_reply=qualify_whole, qualify_reply_prefix=qualify_prefix),)
        )
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                requires_draft_qualification=(attempt == 1),
            ),
            hooks,
        )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Safe opening."
        yield " Initial BAD_TAIL."

    async def generate_tail(_tail_dispatch: ReplyDispatch) -> str:
        return "Regenerated BAD_TAIL."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            generate_tail=generate_tail,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["Safe opening."]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "Safe opening."
    assert complete.truncated is True
    if drop_hooks:
        assert whole_calls == [(1, "Safe opening. Initial BAD_TAIL.")]
    else:
        assert whole_calls == [
            (1, "Safe opening. Initial BAD_TAIL."),
            (2, "Safe opening. Regenerated BAD_TAIL."),
        ]


@pytest.mark.parametrize("streamer_kind", ["plain", "varkw", "explicit_kw"])
def test_prefix_g2_tail_regen_requires_explicit_continuation_generator(
    streamer_kind: Literal["plain", "varkw", "explicit_kw"],
) -> None:
    stream_calls = 0
    received_prefixes: list[str | None] = []

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def qualify_whole(draft: ReplyDraft) -> bool:
        return "REJECT_ME" not in draft.text

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                requires_draft_qualification=True,
            ),
            (WorkerPolicy(qualify_reply=qualify_whole, qualify_reply_prefix=qualify_prefix),),
        )

    async def plain_stream(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        if dispatch.context.attempt == 1:
            yield "Clean opening."
            yield " Tail REJECT_ME."
        else:
            yield "Unexpected full reply."

    async def varkw_stream(dispatch: ReplyDispatch, **kwargs: object) -> AsyncIterator[str]:
        nonlocal stream_calls
        del kwargs
        stream_calls += 1
        if dispatch.context.attempt == 1:
            yield "Clean opening."
            yield " Tail REJECT_ME."
        else:
            yield "Unexpected varkw reply."

    async def explicit_stream(
        dispatch: ReplyDispatch, *, continuation_prefix: str | None = None,
    ) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        received_prefixes.append(continuation_prefix)
        if dispatch.context.attempt == 1:
            yield "Clean opening."
            yield " Tail REJECT_ME."
        else:
            yield "Explicit continuation."

    streamer: Callable[[ReplyDispatch], AsyncIterator[str]]
    if streamer_kind == "plain":
        streamer = plain_stream
    elif streamer_kind == "varkw":
        streamer = varkw_stream
    else:
        streamer = explicit_stream

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=streamer,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    if streamer_kind == "explicit_kw":
        assert stream_calls == 2
        assert received_prefixes == [None, "Clean opening."]
        assert [r.text for r in releases] == ["Clean opening.", "Explicit continuation."]
        assert complete.truncated is False
    else:
        assert stream_calls == 1
        assert [r.text for r in releases] == ["Clean opening."]
        assert complete.text == "Clean opening."
        assert complete.truncated is True


def test_prefix_g2_initial_safety_action_forces_whole_mode() -> None:
    s2_yielded = False
    released_after_s2 = False
    prefix_calls = 0
    spec_requests: list[SpeculativeTTSRequest] = []

    async def synthesize(request: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(request)
        return request.text.encode()

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        nonlocal prefix_calls
        prefix_calls += 1
        return True

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            allow_speculative_tts=True,
            safety_action=True,
            requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=qualify_whole, qualify_reply_prefix=qualify_prefix),),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal s2_yielded
        yield "First sentence."
        await asyncio.sleep(0)
        s2_yielded = True
        yield " Second sentence."

    async def run() -> list[EgressEvent]:
        nonlocal released_after_s2
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        out: list[EgressEvent] = []
        async for event in gate.run():
            if isinstance(event, ReleaseSegment):
                released_after_s2 = s2_yielded
            out.append(event)
        return out

    events = asyncio.run(run())
    assert spec_requests == []
    assert prefix_calls == 0
    assert released_after_s2 is True
    [release] = [e for e in events if isinstance(e, ReleaseSegment)]
    assert release.safety_action is True
    assert release.is_final is True
    assert release.pcm is None


@pytest.mark.parametrize("stage", ["s1", "s2"])
@pytest.mark.parametrize("override_safety", [False, True], ids=["latched", "override"])
def test_start_speculative_respects_each_safety_signal(
    stage: Literal["s1", "s2"], override_safety: bool,
) -> None:
    requests: list[SpeculativeTTSRequest] = []

    async def synthesize(request: SpeculativeTTSRequest) -> bytes:
        requests.append(request)
        return request.text.encode()

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            safety_action=override_safety,
            allow_s1_speculative_tts=True,
            allow_s2_speculative_tts=True,
        ),
        (),
    )

    async def run() -> None:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=lambda _d: _async_chunks(["Safe reply."]),
            refresh=lambda: dispatch,
            check_runtime=_runtime,
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        gate._turn_safety_action = not override_safety  # pyright: ignore[reportPrivateUsage]
        slot = await gate._start_speculative(  # pyright: ignore[reportPrivateUsage]
            dispatch, "Safe reply.", stage=stage, previous_text=None, attempt_token="tok-1",
        )
        assert slot is None

    asyncio.run(run())
    assert requests == []


@pytest.mark.parametrize("whole_approves", [True, False])
def test_prefix_g2_prefix_verdict_safety_action_holds_s1_until_whole_verdict(
    whole_approves: bool,
) -> None:
    prefix_done = asyncio.Event()
    whole_started = asyncio.Event()
    whole_saw_release = False
    any_released = False
    spec_requests: list[str] = []

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req.text)
        return b"pcm:" + req.text.encode()

    async def qualify_prefix(_draft: ReplyDraft) -> ReplyQualification:
        prefix_done.set()
        return ReplyQualification(approved=True, safety_action=True)

    async def qualify_whole(draft: ReplyDraft) -> ReplyQualification:
        nonlocal whole_saw_release
        if draft.attempt == 1:
            whole_started.set()
            whole_saw_release = any_released
            return ReplyQualification(approved=whole_approves)
        return ReplyQualification(approved=True)

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                allow_speculative_tts=True,
                requires_draft_qualification=True,
            ),
            (WorkerPolicy(qualify_reply=qualify_whole, qualify_reply_prefix=qualify_prefix),),
        )

    async def stream_attempt(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        if dispatch.context.attempt == 1:
            yield "First sentence."
            await asyncio.wait_for(prefix_done.wait(), timeout=2.0)
            for _ in range(4):
                await asyncio.sleep(0)
            assert any_released is False
            yield " Second sentence."
        else:
            yield "Safe retry."

    async def run() -> list[EgressEvent]:
        nonlocal any_released
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        out: list[EgressEvent] = []
        async for event in gate.run():
            if isinstance(event, ReleaseSegment):
                any_released = True
            out.append(event)
        return out

    events = asyncio.run(run())
    assert whole_started.is_set()
    assert whole_saw_release is False
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert "Second sentence." not in spec_requests
    if whole_approves:
        assert [r.text for r in releases] == ["First sentence.", "Second sentence."]
        assert all(r.safety_action is True for r in releases)
    else:
        assert [r.text for r in releases] == ["Safe retry."]
        assert releases[0].safety_action is True
        discards = [e for e in events if isinstance(e, DiscardSpeculative)]
        assert len(discards) == 1


def test_start_speculative_cancel_before_slot_return_cancels_task_and_settles_discard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispositions: list[str] = []
    created_tasks: list[asyncio.Task[object]] = []
    synth_cancelled = False

    async def synthesize(_req: SpeculativeTTSRequest) -> bytes:
        nonlocal synth_cancelled
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            synth_cancelled = True
            raise
        raise AssertionError("unreachable")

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
        await asyncio.Event().wait()

    real_create_task = asyncio.create_task
    real_sleep = asyncio.sleep
    runner_task: asyncio.Task[object] | None = None

    def tracking_create_task[T](
        coro: Coroutine[object, object, T],
        *,
        name: str | None = None,
    ) -> asyncio.Task[T]:
        task = real_create_task(coro, name=name)
        if getattr(coro, "__name__", "") == "_run_synth":
            created_tasks.append(cast("asyncio.Task[object]", task))
        return task

    async def cancelling_sleep(delay: float, result: object = None) -> object:
        if delay == 0 and created_tasks and runner_task is not None and not runner_task.cancelling():
            runner_task.cancel()
        return await real_sleep(delay, result=result)

    monkeypatch.setattr(egress_gate_mod.asyncio, "create_task", tracking_create_task)
    monkeypatch.setattr(egress_gate_mod.asyncio, "sleep", cancelling_sleep)

    async def run() -> None:
        nonlocal runner_task
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            on_speculative_disposition=lambda _b, d: dispositions.append(d),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        runner_task = real_create_task(_collect(gate.run()))
        with pytest.raises(asyncio.CancelledError):
            await runner_task
        assert len(created_tasks) == 1
        assert created_tasks[0].done()
        assert created_tasks[0].cancelled() or synth_cancelled
        assert dispositions == ["speculative_discarded"]

    asyncio.run(run())


def test_resolve_slot_cancel_cancels_task_and_settles_discard() -> None:
    dispositions: list[str] = []
    synth_entered = asyncio.Event()
    qual_done = asyncio.Event()
    synth_cancelled = False

    async def synthesize(_req: SpeculativeTTSRequest) -> bytes:
        nonlocal synth_cancelled
        synth_entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            synth_cancelled = True
            raise
        raise AssertionError("unreachable")

    async def qualify(_draft: ReplyDraft) -> bool:
        qual_done.set()
        return True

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
        yield "First sentence."
        yield " Second sentence."

    async def run() -> None:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            on_speculative_disposition=lambda _b, d: dispositions.append(d),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        runner = asyncio.create_task(_collect(gate.run()))
        await asyncio.wait_for(synth_entered.wait(), timeout=2.0)
        await asyncio.wait_for(qual_done.wait(), timeout=2.0)
        for _ in range(4):
            await asyncio.sleep(0)
        runner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await runner
        assert synth_cancelled is True
        assert dispositions == ["speculative_discarded"]

    asyncio.run(run())


def test_cancel_task_does_not_swallow_deadline_cancellation_during_pump_cleanup() -> None:
    seen_attempts: list[int] = []
    cleanup_entered = asyncio.Event()

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return True

    def abort_prefix(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "ABORT_ME" in text

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                requires_draft_qualification=True,
                fallback_reply="Deadline fallback.",
            ),
            (
                WorkerPolicy(
                    abort_draft_prefix=abort_prefix,
                    qualify_reply=qualify_whole,
                    qualify_reply_prefix=qualify_prefix,
                ),
            ),
        )

    async def stream_attempt(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        seen_attempts.append(dispatch.context.attempt)
        if dispatch.context.attempt == 1:
            try:
                yield "ABORT_ME."
                await asyncio.Event().wait()
            finally:
                cleanup_entered.set()
                try:
                    await asyncio.sleep(1.0)
                except asyncio.CancelledError:
                    pass
        else:
            yield "Attempt two must never run."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 0.05,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert cleanup_entered.is_set()
    assert seen_attempts == [1]
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.reason == "deadline_exceeded"


def test_gate_run_aclose_after_s1_closes_llm_pump_promptly() -> None:
    stream_closed = False

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=qualify_whole, qualify_reply_prefix=qualify_prefix),),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_closed
        try:
            yield "First sentence."
            await asyncio.Event().wait()
        finally:
            stream_closed = True

    async def run() -> None:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        gen = gate.run()
        first_event = await anext(gen)
        assert isinstance(first_event, ReleaseSegment)
        assert first_event.text == "First sentence."
        assert stream_closed is False
        await gen.aclose()
        assert stream_closed is True

    asyncio.run(run())


def test_egress_gate_direct_reply_refresh_guards_verifier_swap_removal_and_safety() -> None:
    async def approve(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(True)

    async def reject_safety(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(False, safety_action=True)

    stream_calls = 0

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        yield "Must not call LLM."

    base_override = ReplyPolicyOverride(
        direct_reply="Precomputed reply.",
        requires_draft_qualification=True,
        fallback_reply="Direct fallback.",
        policy_revision="rev-1",
    )

    # 1. Verifier swap with identical context and override
    initial_swap = ReplyDispatch(_ctx(), base_override, (WorkerPolicy(qualify_reply=approve),))
    swapped = ReplyDispatch(_ctx(), base_override, (WorkerPolicy(qualify_reply=reject_safety),))

    async def run_swap() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=initial_swap,
            stream_attempt=stream_attempt,
            refresh=lambda: swapped,
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    swap_events = asyncio.run(run_swap())
    assert [e for e in swap_events if isinstance(e, ReleaseSegment)] == []
    [swap_fb] = [e for e in swap_events if isinstance(e, FallbackReply)]
    assert swap_fb.text == "Direct fallback."
    assert swap_fb.safety_action is True
    assert stream_calls == 0

    # 2. Refresh drops direct_reply — must fall back instead of streaming LLM
    dropped = ReplyDispatch(
        _ctx(),
        replace(base_override, direct_reply=None),
        (WorkerPolicy(qualify_reply=approve),),
    )

    async def run_drop() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=initial_swap,
            stream_attempt=stream_attempt,
            refresh=lambda: dropped,
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    drop_events = asyncio.run(run_drop())
    assert [e for e in drop_events if isinstance(e, ReleaseSegment)] == []
    [drop_fb] = [e for e in drop_events if isinstance(e, FallbackReply)]
    assert drop_fb.text == "Direct fallback."
    assert stream_calls == 0


# ---------------------------------------------------------------------------
# 4. Round-2 hardening regressions (findings 1-6, 8-10)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["whole", "g2_s1", "g2_s2"])
def test_speculative_delivered_callback_runs_after_yield_without_leaking_stale_pcm(
    stage: Literal["whole", "g2_s1", "g2_s2"],
) -> None:
    mode: Literal["whole", "prefix_g2"] = "whole" if stage == "whole" else "prefix_g2"
    target_text = "Second sentence." if stage == "g2_s2" else "First sentence."
    runtime_state = _runtime(voice="v1", claim_valid=True)
    dispositions: list[tuple[str, str]] = []
    target_attempt_ids: list[str] = []
    observed_at_target_yield: list[tuple[bool, str, list[tuple[str, str]]]] = []

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode=mode,
            allow_speculative_tts=True,
            requires_draft_qualification=True,
        ),
        (
            WorkerPolicy(
                qualify_reply=qualify_whole,
                qualify_reply_prefix=qualify_prefix if mode == "prefix_g2" else None,
            ),
        ),
    )

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        if req.text == target_text:
            target_attempt_ids.append(req.binding.attempt_id)
        return b"pcm:" + req.text.encode()

    async def on_disposition(
        binding: SpeculativeBinding,
        disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        nonlocal runtime_state
        dispositions.append((binding.attempt_id, disposition))
        if disposition == "speculative_delivered" and binding.attempt_id in target_attempt_ids:
            runtime_state = replace(runtime_state, claim_valid=False, voice="v2")
            await asyncio.sleep(0)

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "First sentence."
        yield " Second sentence."
        yield " Third sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: runtime_state,
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            on_speculative_disposition=on_disposition,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        out: list[EgressEvent] = []
        async for event in gate.run():
            if isinstance(event, ReleaseSegment) and event.text == target_text:
                observed_at_target_yield.append(
                    (runtime_state.claim_valid, runtime_state.voice, list(dispositions))
                )
            out.append(event)
        return out

    events = asyncio.run(run())
    assert len(target_attempt_ids) == 1
    target_id = target_attempt_ids[0]
    assert observed_at_target_yield == [(True, "v1", [])] or (
        stage == "g2_s2"
        and len(observed_at_target_yield) == 1
        and observed_at_target_yield[0][0] is True
        and observed_at_target_yield[0][1] == "v1"
        and all(bid != target_id for bid, _ in observed_at_target_yield[0][2])
    )
    assert (target_id, "speculative_delivered") in dispositions
    assert (target_id, "speculative_discarded") not in dispositions
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    if stage in ("whole", "g2_s1"):
        assert [r.text for r in releases] == ["First sentence."]
    else:
        assert [r.text for r in releases] == ["First sentence.", "Second sentence."]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.truncated is True


def test_speculative_delivered_callback_fires_on_aclose_after_release() -> None:
    dispositions: list[str] = []

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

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
        (WorkerPolicy(qualify_reply=qualify_whole, qualify_reply_prefix=qualify_prefix),),
    )

    async def on_disposition(
        _binding: SpeculativeBinding,
        disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        await asyncio.sleep(0)
        dispositions.append(disposition)

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "First sentence."
        await asyncio.Event().wait()

    async def run() -> None:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            on_speculative_disposition=on_disposition,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        gen = gate.run()
        first = await anext(gen)
        assert isinstance(first, ReleaseSegment)
        assert first.pcm == b"pcm:First sentence."
        assert dispositions == []
        await gen.aclose()
        assert dispositions == ["speculative_delivered"]

    asyncio.run(run())


@pytest.mark.parametrize("requires_qual", [True, False])
def test_prefix_g2_eof_before_s1_fails_closed_without_whole_verifier(
    requires_qual: bool,
) -> None:
    spec_calls = 0

    def veto_prefix(_draft: ReplyDraft) -> bool:
        return False

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        nonlocal spec_calls
        spec_calls += 1
        return b"pcm:" + req.text.encode()

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            allow_speculative_tts=True,
            requires_draft_qualification=requires_qual,
            fallback_reply="Unverified EOF fallback.",
        ),
        (WorkerPolicy(qualify_reply_prefix=veto_prefix),),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Unpunctuated unsafe draft"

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
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    assert spec_calls == 0
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Unverified EOF fallback."


@pytest.mark.parametrize(
    ("mode", "swap_target"),
    [
        ("prefix_g2", "both"),
        ("prefix_g2", "whole_only"),
        ("prefix_g2", "prefix_only"),
        ("whole", "whole_only"),
    ],
)
def test_policy_stability_detects_qualifier_swap_with_identical_override(
    mode: Literal["prefix_g2", "whole"],
    swap_target: Literal["both", "whole_only", "prefix_only"],
) -> None:
    async def approve_whole(_draft: ReplyDraft) -> bool:
        return True

    async def reject_whole(_draft: ReplyDraft) -> bool:
        return False

    async def approve_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def reject_prefix(_draft: ReplyDraft) -> bool:
        return False

    override = ReplyPolicyOverride(
        policy_revision="rev-1",
        egress_gate_mode=mode,
        allow_speculative_tts=True,
        requires_draft_qualification=True,
        fallback_reply="Swapped hook fallback.",
    )
    initial = ReplyDispatch(
        _ctx(),
        override,
        (
            WorkerPolicy(
                qualify_reply=approve_whole,
                qualify_reply_prefix=approve_prefix if mode == "prefix_g2" else None,
            ),
        ),
    )
    swapped_whole = approve_whole if swap_target == "prefix_only" else reject_whole
    swapped_prefix = (
        None
        if mode != "prefix_g2"
        else (approve_prefix if swap_target == "whole_only" else reject_prefix)
    )
    swapped = ReplyDispatch(
        _ctx(),
        override,
        (
            WorkerPolicy(
                qualify_reply=swapped_whole,
                qualify_reply_prefix=swapped_prefix,
            ),
        ),
    )

    seen_attempts = 0

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal seen_attempts
        seen_attempts += 1
        yield "First sentence."
        yield " Second sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=initial,
            stream_attempt=stream_attempt,
            refresh=lambda: swapped,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    if swap_target == "prefix_only":
        # Swapping only the prefix verifier still invalidates S1 release under the stale hook,
        # forcing retry on attempt 2 (whole mode) instead of releasing attempt 1.
        assert seen_attempts == 2
        assert all(r.attempt == 2 for r in events if isinstance(r, ReleaseSegment))
    else:
        assert [e for e in events if isinstance(e, ReleaseSegment)] == []
        [fallback] = [e for e in events if isinstance(e, FallbackReply)]
        assert fallback.text == "Swapped hook fallback."


@pytest.mark.parametrize("final_kind", ["rejecting", "empty"])
def test_tail_regen_final_refresh_verifier_swap_truncates_without_releasing(
    final_kind: Literal["rejecting", "empty"],
) -> None:
    calls: list[str] = []
    attempt2_refreshes = 0

    async def approve_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def initial_whole(_draft: ReplyDraft) -> bool:
        calls.append("initial")
        return False

    async def approve_a(_draft: ReplyDraft) -> bool:
        calls.append("A")
        return True

    async def approve_b(_draft: ReplyDraft) -> bool:
        calls.append("B")
        return True

    async def reject_c(_draft: ReplyDraft) -> bool:
        calls.append("C")
        return False

    def make_dispatch(
        attempt: Literal[1, 2],
        whole: Callable[[ReplyDraft], Coroutine[object, object, bool]] | None,
        continuation_prefix: str | None = None,
    ) -> ReplyDispatch:
        hooks: tuple[WorkerPolicy, ...] = (
            (WorkerPolicy(qualify_reply=whole, qualify_reply_prefix=approve_prefix),)
            if whole is not None
            else ()
        )
        return ReplyDispatch(
            _ctx(attempt=attempt, continuation_prefix=continuation_prefix),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                requires_draft_qualification=True,
            ),
            hooks,
        )

    attempt1 = make_dispatch(1, initial_whole)

    def refresh(attempt: Literal[1, 2], *, continuation_prefix: str | None = None) -> ReplyDispatch:
        nonlocal attempt2_refreshes
        if attempt == 1:
            return attempt1
        attempt2_refreshes += 1
        if attempt2_refreshes == 1:
            return make_dispatch(2, approve_a, continuation_prefix)
        if attempt2_refreshes == 2:
            return make_dispatch(2, approve_b, continuation_prefix)
        return make_dispatch(
            2, reject_c if final_kind == "rejecting" else None, continuation_prefix
        )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Safe opening."
        yield " Rejected initial tail."

    async def generate_tail(_tail_dispatch: ReplyDispatch) -> str:
        return "Regenerated tail that must not release."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=stream_attempt,
            refresh=refresh,
            check_runtime=lambda: _runtime(),
            generate_tail=generate_tail,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert attempt2_refreshes == 3
    assert calls == ["initial", "A", "B"]
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["Safe opening."]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "Safe opening."
    assert complete.truncated is True
    assert complete.reason == "policy_changed"


def test_prefix_g2_safety_rejected_prefix_with_replacement_drains_and_runs_whole_verifier() -> None:
    prefix_done = asyncio.Event()
    second_chunk_yielded = False
    whole_seen: list[str] = []

    async def qualify_prefix(_draft: ReplyDraft) -> ReplyQualification:
        prefix_done.set()
        return ReplyQualification(
            approved=False,
            replacement="Prefix-only replacement.",
            safety_action=True,
        )

    async def qualify_whole(draft: ReplyDraft) -> ReplyQualification:
        whole_seen.append(draft.text)
        return ReplyQualification(
            approved=False,
            replacement="Whole-verified replacement.",
            safety_action=False,
        )

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            allow_speculative_tts=True,
            requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=qualify_whole, qualify_reply_prefix=qualify_prefix),),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal second_chunk_yielded
        yield "First sentence."
        await asyncio.wait_for(prefix_done.wait(), timeout=2.0)
        for _ in range(4):
            await asyncio.sleep(0)
        second_chunk_yielded = True
        yield " Second sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert second_chunk_yielded is True
    assert whole_seen == ["First sentence. Second sentence."]
    [release] = [e for e in events if isinstance(e, ReleaseSegment)]
    assert release.text == "Whole-verified replacement."
    assert release.pcm is None
    assert release.safety_action is True
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.safety_action is True


def test_prefix_g2_safety_rejected_prefix_preserves_flag_when_refresh_raises() -> None:
    async def qualify_prefix(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(approved=False, safety_action=True)

    async def qualify_whole(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(approved=False, safety_action=False)

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            requires_draft_qualification=True,
            fallback_reply="Safety fallback.",
        ),
        (WorkerPolicy(qualify_reply=qualify_whole, qualify_reply_prefix=qualify_prefix),),
    )

    def failing_refresh(_attempt: Literal[1, 2]) -> ReplyDispatch:
        raise RuntimeError("refresh store offline")

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "First sentence."
        yield " Second sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=failing_refresh,
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Safety fallback."
    assert fallback.safety_action is True


@pytest.mark.parametrize("callback_kind", ["sync", "async"])
def test_raising_disposition_callback_does_not_leak_tasks_or_stream_on_deadline(
    callback_kind: Literal["sync", "async"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_tasks: list[asyncio.Task[object]] = []
    synth_entered = asyncio.Event()
    prefix_entered = asyncio.Event()
    synth_cancelled = False
    prefix_cancelled = False
    stream_closed = False
    callback_called = False

    async def synthesize(_req: SpeculativeTTSRequest) -> bytes:
        nonlocal synth_cancelled
        synth_entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            synth_cancelled = True
            raise
        raise AssertionError("unreachable")

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        nonlocal prefix_cancelled
        prefix_entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            prefix_cancelled = True
            raise
        raise AssertionError("unreachable")

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return True

    def on_disposition_sync(
        _binding: SpeculativeBinding,
        _disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        nonlocal callback_called
        callback_called = True
        raise RuntimeError("disposition sink failed synchronously")

    async def on_disposition_async(
        _binding: SpeculativeBinding,
        _disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        nonlocal callback_called
        callback_called = True
        await asyncio.sleep(0)
        raise RuntimeError("disposition sink failed asynchronously")

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            allow_speculative_tts=True,
            requires_draft_qualification=True,
            fallback_reply="Deadline fallback.",
        ),
        (WorkerPolicy(qualify_reply=qualify_whole, qualify_reply_prefix=qualify_prefix),),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_closed
        try:
            yield "First sentence."
            await asyncio.Event().wait()
        finally:
            stream_closed = True

    real_create_task = asyncio.create_task

    def tracking_create_task[T](
        coro: Coroutine[object, object, T],
        *,
        name: str | None = None,
    ) -> asyncio.Task[T]:
        task = real_create_task(coro, name=name)
        created_tasks.append(cast("asyncio.Task[object]", task))
        return task

    monkeypatch.setattr(egress_gate_mod.asyncio, "create_task", tracking_create_task)

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            on_speculative_disposition=(
                on_disposition_sync if callback_kind == "sync" else on_disposition_async
            ),
            deadline=asyncio.get_running_loop().time() + 0.05,
        )
        out = await _collect(gate.run())
        # Assert cleanup completed BEFORE asyncio.run tears down remaining tasks/generators.
        assert synth_entered.is_set()
        assert prefix_entered.is_set()
        assert callback_called is True
        assert synth_cancelled is True
        assert prefix_cancelled is True
        assert stream_closed is True
        assert created_tasks
        assert all(task.done() for task in created_tasks)
        return out

    events = asyncio.run(run())
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.reason == "deadline_exceeded"


def test_gate_and_tail_timeouts_do_not_cancel_consumer_between_yields() -> None:
    stream_closed = False
    dispositions: list[str] = []

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def qualify_whole(draft: ReplyDraft) -> bool:
        return "REJECT_TAIL" not in draft.text

    def make_dispatch(attempt: Literal[1, 2] = 1) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                allow_speculative_tts=True,
                requires_draft_qualification=True,
            ),
            (WorkerPolicy(qualify_reply=qualify_whole, qualify_reply_prefix=qualify_prefix),),
        )

    async def stream_s1_only(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_closed
        try:
            yield "First sentence."
            await asyncio.Event().wait()
        finally:
            stream_closed = True

    async def run_gate_deadline() -> None:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_s1_only,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            on_speculative_disposition=lambda _b, d: dispositions.append(d),
            deadline=asyncio.get_running_loop().time() + 0.05,
        )
        gen = gate.run()
        first = await anext(gen)
        assert isinstance(first, ReleaseSegment)
        assert first.text == "First sentence."
        # Sleeping past the gate deadline must NOT cancel consumer work.
        await asyncio.sleep(0.15)
        await gen.aclose()
        assert stream_closed is True
        assert dispositions == ["speculative_delivered"]

    asyncio.run(run_gate_deadline())

    async def stream_tail_reject(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Opening sentence."
        yield " REJECT_TAIL."

    async def generate_tail(_tail_dispatch: ReplyDispatch) -> str:
        return "Regenerated tail."

    async def run_tail_deadline() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_tail_reject,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            generate_tail=generate_tail,
            tail_regen_timeout_s=0.05,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        gen = gate.run()
        out: list[EgressEvent] = []
        out.append(await anext(gen))
        tail_seg = await anext(gen)
        assert isinstance(tail_seg, ReleaseSegment)
        assert tail_seg.text == "Regenerated tail."
        out.append(tail_seg)
        # Sleeping past tail_regen_timeout_s must NOT cancel consumer work or break completion.
        await asyncio.sleep(0.15)
        complete = await anext(gen)
        assert isinstance(complete, ReleaseComplete)
        assert complete.truncated is False
        out.append(complete)
        await gen.aclose()
        return out

    asyncio.run(run_tail_deadline())

    async def run_tail_deadline_aclose() -> None:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_tail_reject,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            generate_tail=generate_tail,
            tail_regen_timeout_s=0.05,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        gen = gate.run()
        assert isinstance(await anext(gen), ReleaseSegment)
        tail_seg = await anext(gen)
        assert isinstance(tail_seg, ReleaseSegment)
        assert tail_seg.text == "Regenerated tail."
        await asyncio.sleep(0.15)
        await gen.aclose()

    asyncio.run(run_tail_deadline_aclose())

    async def run_sleep_after_terminal() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=lambda _d: _async_chunks(["Only sentence."]),
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 0.05,
        )
        out: list[EgressEvent] = []
        async for event in gate.run():
            out.append(event)
            if isinstance(event, ReleaseComplete):
                await asyncio.sleep(0.12)
        return out

    terminal_events = asyncio.run(run_sleep_after_terminal())
    assert len([e for e in terminal_events if isinstance(e, ReleaseComplete)]) == 1


async def _async_chunks(chunks: list[str]) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


@pytest.mark.parametrize(
    "case",
    ["initial_empty", "rev_change_drops_hooks", "rev_change_drops_hooks_and_flag"],
)
def test_egress_gate_direct_reply_fails_closed_when_qualifiers_dropped(
    case: Literal["initial_empty", "rev_change_drops_hooks", "rev_change_drops_hooks_and_flag"],
) -> None:
    stream_calls = 0

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        yield "Must not call LLM."

    initial_hooks: tuple[WorkerPolicy, ...] = (
        () if case == "initial_empty" else (WorkerPolicy(qualify_reply=approve),)
    )
    initial = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            direct_reply="Precomputed reply.",
            requires_draft_qualification=True,
            fallback_reply="Direct fallback.",
            policy_revision="rev-1",
        ),
        initial_hooks,
    )
    refreshed = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            direct_reply="Precomputed reply.",
            requires_draft_qualification=(case != "rev_change_drops_hooks_and_flag"),
            fallback_reply="Direct fallback.",
            policy_revision="rev-2",
        ),
        (),
    )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=initial,
            stream_attempt=stream_attempt,
            refresh=lambda: refreshed,
            check_runtime=lambda: _runtime(policy_revision=refreshed.override.policy_revision),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert stream_calls == 0
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Direct fallback."


def test_invoke_tail_refresh_ignores_varargs_named_attempt_or_continuation_prefix() -> None:
    dispatch = ReplyDispatch(_ctx(), ReplyPolicyOverride(), ())
    calls: list[tuple[object, object]] = []

    def refresh_pos_varkw_attempt(index: int, **attempt: object) -> ReplyDispatch:
        calls.append((index, attempt))
        return dispatch

    def refresh_varpos_attempt(*attempt: object) -> ReplyDispatch:
        calls.append((attempt, None))
        return dispatch

    def refresh_varpos_continuation(*continuation_prefix: object) -> ReplyDispatch:
        calls.append((continuation_prefix, None))
        return dispatch

    def refresh_posonly_continuation(continuation_prefix: int, /) -> ReplyDispatch:
        calls.append((continuation_prefix, "posonly"))
        return dispatch

    async def run() -> None:
        for fn in (
            refresh_pos_varkw_attempt,
            refresh_varpos_attempt,
            refresh_varpos_continuation,
            refresh_posonly_continuation,
        ):
            res = await egress_gate_mod._invoke_tail_refresh(  # pyright: ignore[reportPrivateUsage]
                cast("egress_gate_mod.ReplyDispatchRefresh", fn),
                "Opening.",
            )
            assert res is not None
            assert res.context.attempt == 2
            assert res.context.continuation_prefix == "Opening."

    asyncio.run(run())
    assert calls == [
        (2, {"continuation_prefix": "Opening."}),
        ((2,), None),
        ((2,), None),
        (2, "posonly"),
    ]


@pytest.mark.parametrize(
    ("exc", "expected_reason"),
    [
        (RuntimeError("sync factory boom"), "gate_failed"),
        (
            egress_gate_mod.InferenceRouteUnavailable("route_revoked"),
            "provider_unavailable",
        ),
    ],
)
def test_prefix_g2_sync_stream_factory_error_fails_fast(
    exc: Exception,
    expected_reason: str,
) -> None:
    async def approve(_draft: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            requires_draft_qualification=True,
            fallback_reply="Fast fallback.",
        ),
        (WorkerPolicy(qualify_reply=approve, qualify_reply_prefix=approve),),
    )

    def broken_factory(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        raise exc

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=broken_factory,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 10.0,
        )
        return await asyncio.wait_for(_collect(gate.run()), timeout=0.5)

    events = asyncio.run(run())
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.reason == expected_reason


# ---------------------------------------------------------------------------
# 5. Round-3 hardening regressions (findings 1-4, 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "case", "requires_qual", "initial_safety"),
    [
        ("prefix_g2", "both_empty_unpunctuated", True, False),
        ("prefix_g2", "both_empty_punctuated", True, False),
        ("whole", "both_empty", True, True),
        ("prefix_g2", "prefix_only_rejects_s1", True, False),
        ("prefix_g2", "prefix_only_rejects_s1_flag_false", False, False),
        ("prefix_g2", "prefix_only_approves_s1", True, False),
    ],
)
def test_round3_missing_whole_verifier_fails_closed_in_whole_and_prefix_g2(
    mode: Literal["whole", "prefix_g2"],
    case: str,
    requires_qual: bool,
    initial_safety: bool,
) -> None:
    def reject_prefix(_draft: ReplyDraft) -> bool:
        return False

    def approve_prefix(_draft: ReplyDraft) -> bool:
        return True

    hooks: tuple[WorkerPolicy, ...]
    if case.startswith("both_empty"):
        hooks = ()
    elif case == "prefix_only_approves_s1":
        hooks = (WorkerPolicy(qualify_reply_prefix=approve_prefix),)
    else:
        hooks = (WorkerPolicy(qualify_reply_prefix=reject_prefix),)

    def make_dispatch(attempt: Literal[1, 2]) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode=mode,
                requires_draft_qualification=requires_qual,
                safety_action=initial_safety,
                fallback_reply="Missing verifier fallback.",
            ),
            hooks,
        )

    async def stream_attempt(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        if case == "both_empty_unpunctuated":
            yield "Unpunctuated unsafe draft"
        elif dispatch.context.attempt == 1:
            yield "First sentence."
            yield " Second sentence."
        else:
            yield "Unverified retry draft."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=stream_attempt,
            refresh=lambda attempt: make_dispatch(attempt),
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Missing verifier fallback."
    assert fallback.reason == "policy_unavailable"
    assert fallback.safety_action is initial_safety


def test_round3_unguarded_whole_mode_without_verifiers_still_releases() -> None:
    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="whole",
            requires_draft_qualification=False,
        ),
        (),
    )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=lambda _d: _async_chunks(["Unguarded reply."]),
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    [release] = [e for e in events if isinstance(e, ReleaseSegment)]
    assert release.text == "Unguarded reply."
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.truncated is False


@pytest.mark.parametrize(
    "attempt2_kind",
    ["drop_whole_keep_prefix", "drop_whole_and_flag", "drop_flag_keep_rejecting_whole"],
)
def test_round3_prefix_g2_retry_fails_closed_when_attempt_2_drops_whole_verifier_or_flag(
    attempt2_kind: Literal[
        "drop_whole_keep_prefix", "drop_whole_and_flag", "drop_flag_keep_rejecting_whole"
    ],
) -> None:
    reject_whole_calls = 0

    async def reject_prefix(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(approved=False, safety_action=True)

    async def reject_whole(_draft: ReplyDraft) -> ReplyQualification:
        nonlocal reject_whole_calls
        reject_whole_calls += 1
        return ReplyQualification(approved=False, safety_action=False)

    attempt1 = ReplyDispatch(
        _ctx(attempt=1),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            requires_draft_qualification=True,
            fallback_reply="Retry fallback.",
        ),
        (WorkerPolicy(qualify_reply=reject_whole, qualify_reply_prefix=reject_prefix),),
    )
    if attempt2_kind == "drop_whole_keep_prefix":
        hooks2: tuple[WorkerPolicy, ...] = (WorkerPolicy(qualify_reply_prefix=reject_prefix),)
        req2 = True
    elif attempt2_kind == "drop_whole_and_flag":
        hooks2 = ()
        req2 = False
    else:
        hooks2 = (WorkerPolicy(qualify_reply=reject_whole),)
        req2 = False

    attempt2 = ReplyDispatch(
        _ctx(attempt=2),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="whole",
            requires_draft_qualification=req2,
            fallback_reply="Retry fallback.",
        ),
        hooks2,
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "First sentence."
        yield " Second sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=stream_attempt,
            refresh=lambda attempt: attempt1 if attempt == 1 else attempt2,
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Retry fallback."
    assert fallback.safety_action is True
    if attempt2_kind == "drop_flag_keep_rejecting_whole":
        assert reject_whole_calls == 2
    else:
        assert fallback.reason == "policy_unavailable"


def test_round3_finalize_whole_draft_directly_fails_closed_without_whole_verifier() -> None:
    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="whole",
            allow_speculative_tts=True,
            requires_draft_qualification=True,
            fallback_reply="Direct finalize fallback.",
        ),
        (),
    )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=lambda _d: _async_chunks(["Unverified."]),
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        slot = await gate._start_speculative(  # pyright: ignore[reportPrivateUsage]
            dispatch, "Unverified.", stage="s1", previous_text=None, attempt_token="tok-1",
        )
        assert slot is not None
        gate._turn_safety_action = True  # pyright: ignore[reportPrivateUsage]
        outcome = egress_gate_mod._FinalizeOutcome()  # pyright: ignore[reportPrivateUsage]
        events = await _collect(
            gate._finalize_whole_draft(  # pyright: ignore[reportPrivateUsage]
                dispatch,
                "Unverified.",
                s1_text="Unverified.",
                spec_slot=slot,
                attempt=1,
                attempt_token="tok-1",
                safety_action=False,
                outcome=outcome,
            )
        )
        assert outcome.done is True
        return events

    events = asyncio.run(run())
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    assert [e.reason for e in events if isinstance(e, DiscardSpeculative)] == ["policy_unavailable"]
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Direct finalize fallback."
    assert fallback.reason == "policy_unavailable"
    assert fallback.safety_action is True


@pytest.mark.parametrize("mode", ["whole", "prefix_g2"])
def test_round3_swapped_abort_draft_prefix_invalidates_speculative_pcm_and_release(
    mode: Literal["whole", "prefix_g2"],
) -> None:
    async def approve_whole(_draft: ReplyDraft) -> bool:
        return True

    async def approve_prefix(_draft: ReplyDraft) -> bool:
        return True

    def allow_all(_ctx_arg: ReplyPolicyContext, _text: str) -> bool:
        return False

    def block_secret(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "SECRET" in text

    override = ReplyPolicyOverride(
        policy_revision="rev-1",
        egress_gate_mode=mode,
        allow_speculative_tts=True,
        requires_draft_qualification=True,
        fallback_reply="Lexical drift fallback.",
    )
    initial = ReplyDispatch(
        _ctx(),
        override,
        (
            WorkerPolicy(
                abort_draft_prefix=allow_all,
                qualify_reply=approve_whole,
                qualify_reply_prefix=approve_prefix if mode == "prefix_g2" else None,
            ),
        ),
    )
    swapped = ReplyDispatch(
        _ctx(),
        override,
        (
            WorkerPolicy(
                abort_draft_prefix=block_secret,
                qualify_reply=approve_whole,
                qualify_reply_prefix=approve_prefix if mode == "prefix_g2" else None,
            ),
        ),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Opening SECRET sentence."
        yield " Second sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=initial,
            stream_attempt=stream_attempt,
            refresh=lambda: swapped,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    discards = [e for e in events if isinstance(e, DiscardSpeculative)]
    assert len(discards) == 1
    assert discards[0].reason == "policy_or_route_changed"
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Lexical drift fallback."


@pytest.mark.parametrize("stage", ["after_first_qual", "after_second_qual"])
def test_round3_tail_regen_refresh_swapping_abort_draft_prefix_truncates(
    stage: Literal["after_first_qual", "after_second_qual"],
) -> None:
    attempt2_refreshes = 0

    async def approve_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def reject_initial_whole(_draft: ReplyDraft) -> bool:
        return False

    async def approve_a(_draft: ReplyDraft) -> bool:
        return True

    async def approve_b(_draft: ReplyDraft) -> bool:
        return True

    def allow_all(_ctx_arg: ReplyPolicyContext, _text: str) -> bool:
        return False

    def block_tail(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "BLOCKED_TAIL" in text

    def make_dispatch(
        attempt: Literal[1, 2],
        whole: Callable[[ReplyDraft], Coroutine[object, object, bool]],
        aborter: Callable[[ReplyPolicyContext, str], bool],
        continuation_prefix: str | None = None,
    ) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt, continuation_prefix=continuation_prefix),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                requires_draft_qualification=True,
            ),
            (
                WorkerPolicy(
                    abort_draft_prefix=aborter,
                    qualify_reply=whole,
                    qualify_reply_prefix=approve_prefix,
                ),
            ),
        )

    attempt1 = make_dispatch(1, reject_initial_whole, allow_all)

    def refresh(attempt: Literal[1, 2], *, continuation_prefix: str | None = None) -> ReplyDispatch:
        nonlocal attempt2_refreshes
        if attempt == 1:
            return attempt1
        attempt2_refreshes += 1
        if attempt2_refreshes == 1:
            return make_dispatch(2, approve_a, allow_all, continuation_prefix)
        if stage == "after_first_qual":
            return make_dispatch(2, approve_a, block_tail, continuation_prefix)
        if attempt2_refreshes == 2:
            return make_dispatch(2, approve_b, allow_all, continuation_prefix)
        return make_dispatch(2, approve_b, block_tail, continuation_prefix)

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "Safe opening."
        yield " Rejected initial tail."

    async def generate_tail(_tail_dispatch: ReplyDispatch) -> str:
        return "Regenerated BLOCKED_TAIL."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=stream_attempt,
            refresh=refresh,
            check_runtime=lambda: _runtime(),
            generate_tail=generate_tail,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["Safe opening."]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "Safe opening."
    assert complete.truncated is True
    assert complete.reason == "policy_changed"


@pytest.mark.parametrize("attempt2_text", ["Blocked direct.", "Blocked direct. "])
@pytest.mark.parametrize("same_revision", [True, False])
def test_round3_direct_reply_rejected_attempt1_cannot_bypass_when_flag_cleared(
    attempt2_text: str,
    same_revision: bool,
) -> None:
    reject_calls = 0
    stream_calls = 0

    async def reject(_draft: ReplyDraft) -> ReplyQualification:
        nonlocal reject_calls
        reject_calls += 1
        return ReplyQualification(approved=False, safety_action=(reject_calls == 1))

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        yield "Must not stream."

    initial = ReplyDispatch(
        _ctx(attempt=1),
        ReplyPolicyOverride(
            direct_reply="Blocked direct.",
            requires_draft_qualification=True,
            fallback_reply="Direct fallback.",
            policy_revision="rev-1",
        ),
        (WorkerPolicy(qualify_reply=reject),),
    )
    attempt2 = ReplyDispatch(
        _ctx(attempt=2),
        ReplyPolicyOverride(
            direct_reply=attempt2_text,
            requires_draft_qualification=False,
            fallback_reply="Direct fallback.",
            policy_revision="rev-1" if same_revision else "rev-2",
        ),
        (WorkerPolicy(qualify_reply=reject),),
    )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=initial,
            stream_attempt=stream_attempt,
            refresh=lambda _attempt: attempt2,
            check_runtime=lambda: _runtime(policy_revision=attempt2.override.policy_revision),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert stream_calls == 0
    assert reject_calls == 2
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Direct fallback."
    assert fallback.safety_action is True


@pytest.mark.parametrize("mode", ["prefix_g2", "whole"])
@pytest.mark.parametrize("callback_kind", ["sync", "async"])
def test_round3_deadline_does_not_interrupt_http_stream_aclose_underway(
    mode: Literal["prefix_g2", "whole"],
    callback_kind: Literal["sync", "async"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import httpx

    from therapy import extensions
    from therapy.dialogue.llm_transport import llm_request_scope
    from therapy.dialogue.responder import stream_policy_reply
    from therapy.extensions import LLMRoute

    aclose_entered = asyncio.Event()
    aclose_finished = asyncio.Event()
    aclose_started_before_deadline = False
    aclose_cancelled = False
    callback_called = False
    created_tasks: list[asyncio.Task[object]] = []
    deadline_box: list[float] = []

    def sse_line(payload: object) -> bytes:
        return f"data: {json.dumps(payload)}\n\n".encode()

    class _SlowCloseByteStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            text = "First sentence." if mode == "prefix_g2" else "ABORT_ME."
            yield sse_line({"choices": [{"delta": {"content": text}}]})
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            nonlocal aclose_cancelled, aclose_started_before_deadline
            now = asyncio.get_running_loop().time()
            aclose_started_before_deadline = now < deadline_box[0]
            aclose_entered.set()
            target = deadline_box[0] + 0.06
            try:
                await asyncio.sleep(max(0.05, target - now))
            except asyncio.CancelledError:
                aclose_cancelled = True
                raise
            aclose_finished.set()

    byte_stream = _SlowCloseByteStream()

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=byte_stream,
            headers={"content-type": "text/event-stream"},
        )

    from therapy.dialogue import llm_transport as llm_transport_mod

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(llm_transport_mod, "outbound_tls_context", lambda: False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    route = LLMRoute(
        route_id="r-test",
        route_stamp="r:1:gen-1:1",
        provider="openai_compatible",
        model="test-model",
        model_revision="test-model",
        base_url="https://llm.example/v1",
        api_key="test-key",
        credential_ref="r-ref",
        credential_generation="gen-1",
        retention_policy="zero_retention",
    )

    synth_entered = asyncio.Event()

    def abort_prefix(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "ABORT_ME" in text

    async def reject_prefix(_draft: ReplyDraft) -> bool:
        await asyncio.wait_for(synth_entered.wait(), timeout=2.0)
        return False

    async def approve_whole(_draft: ReplyDraft) -> bool:
        return True

    def admit(_ctx_arg: ReplyPolicyContext, _identity: object) -> bool:
        return True

    hooks = (
        WorkerPolicy(
            admit_provider=admit,
            abort_draft_prefix=abort_prefix if mode == "whole" else None,
            qualify_reply=approve_whole,
            qualify_reply_prefix=reject_prefix if mode == "prefix_g2" else None,
        ),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: hooks)

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode=mode,
            allow_speculative_tts=True,
            requires_draft_qualification=True,
            fallback_reply="Deadline fallback.",
        ),
        hooks,
    )

    def on_disp_sync(
        _binding: SpeculativeBinding,
        _disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        nonlocal callback_called
        callback_called = True
        raise RuntimeError("sync discard boom")

    async def on_disp_async(
        _binding: SpeculativeBinding,
        _disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        nonlocal callback_called
        callback_called = True
        await asyncio.sleep(0)
        raise RuntimeError("async discard boom")

    async def synthesize(_req: SpeculativeTTSRequest) -> bytes:
        synth_entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    real_create_task = asyncio.create_task

    def tracking_create_task[T](
        coro: Coroutine[object, object, T],
        *,
        name: str | None = None,
    ) -> asyncio.Task[T]:
        task = real_create_task(coro, name=name)
        created_tasks.append(cast("asyncio.Task[object]", task))
        return task

    monkeypatch.setattr(egress_gate_mod.asyncio, "create_task", tracking_create_task)

    def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        return stream_policy_reply(lambda: [{"role": "user", "content": "Hi"}], route)

    async def run() -> list[EgressEvent]:
        # Pre-warm lazy httpx/anyio/httpcore imports before arming the 250 ms deadline
        # so cold-shard module loading does not expire before the mock stream opens.
        async with httpx.AsyncClient(verify=False):
            pass
        gate_deadline = asyncio.get_running_loop().time() + 0.25
        deadline_box.append(gate_deadline)
        try:
            with llm_request_scope("acct-1", "chat"):
                gate = EgressHoldbackGate(
                    dispatch=dispatch,
                    stream_attempt=stream_attempt,
                    refresh=lambda _attempt: dispatch,
                    check_runtime=lambda: _runtime(),
                    synthesize_speculative=synthesize,
                    tts_is_zdr_or_local=True,
                    on_speculative_disposition=(
                        on_disp_sync if callback_kind == "sync" else on_disp_async
                    ),
                    deadline=gate_deadline,
                )
                out = await _collect(gate.run())
                assert aclose_entered.is_set() is True
                assert aclose_started_before_deadline is True
                assert aclose_finished.is_set() is True
                assert aclose_cancelled is False
                if mode == "prefix_g2":
                    assert callback_called is True
                    assert all(task.done() for task in created_tasks)
                return out
        finally:
            await llm_transport_mod.close_llm_clients()

    events = asyncio.run(run())
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.reason == "deadline_exceeded"


@pytest.mark.parametrize(
    "case",
    ["prefix_g2_multi", "prefix_g2_tail_regen", "whole", "direct_reply"],
)
def test_round3_consumer_pause_past_deadline_after_final_segment_preserves_untruncated(
    case: Literal["prefix_g2_multi", "prefix_g2_tail_regen", "whole", "direct_reply"],
) -> None:
    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

    async def qualify_whole(draft: ReplyDraft) -> bool:
        return "REJECT_TAIL" not in draft.text

    mode: Literal["whole", "prefix_g2"] = "prefix_g2" if case.startswith("prefix_g2") else "whole"
    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode=mode,
            direct_reply="Direct final." if case == "direct_reply" else None,
            requires_draft_qualification=True,
        ),
        (
            WorkerPolicy(
                qualify_reply=qualify_whole,
                qualify_reply_prefix=qualify_prefix if mode == "prefix_g2" else None,
            ),
        ),
    )
    chunks = (
        ["First sentence.", " REJECT_TAIL."]
        if case == "prefix_g2_tail_regen"
        else ["First sentence.", " Second."]
    )

    async def generate_tail(_tail_dispatch: ReplyDispatch) -> str:
        return "Safe tail."

    async def run() -> ReleaseComplete:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=lambda _d: _async_chunks(chunks),
            refresh=lambda _attempt: dispatch,
            check_runtime=lambda: _runtime(),
            generate_tail=generate_tail if case == "prefix_g2_tail_regen" else None,
            deadline=asyncio.get_running_loop().time() + 0.04,
        )
        gen = gate.run()
        try:
            while True:
                event = await anext(gen)
                if isinstance(event, ReleaseSegment) and event.is_final:
                    break
            await asyncio.sleep(0.10)
            terminal = await anext(gen)
            assert isinstance(terminal, ReleaseComplete)
            return terminal
        finally:
            await gen.aclose()

    complete = asyncio.run(run())
    assert complete.truncated is False
    assert complete.reason is None


def test_round3_consumer_pause_past_deadline_after_non_final_segment_still_truncates() -> None:
    async def approve(_draft: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=approve, qualify_reply_prefix=approve),),
    )

    async def stream_s1_then_wait(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield "First sentence."
        await asyncio.Event().wait()

    async def run() -> ReleaseComplete:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_s1_then_wait,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            deadline=asyncio.get_running_loop().time() + 0.04,
        )
        gen = gate.run()
        try:
            first = await anext(gen)
            assert isinstance(first, ReleaseSegment)
            assert first.is_final is False
            await asyncio.sleep(0.10)
            terminal = await anext(gen)
            assert isinstance(terminal, ReleaseComplete)
            return terminal
        finally:
            await gen.aclose()

    complete = asyncio.run(run())
    assert complete.truncated is True
    assert complete.reason == "deadline_exceeded"


# ---------------------------------------------------------------------------
# 6. Round-4 hardening regressions (findings 1, 2, 5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["whole", "prefix_g2"])
@pytest.mark.parametrize("attempt2_hooks", ["reject", "empty"])
@pytest.mark.parametrize("prefix_safety", [True, False])
def test_round4_generated_retry_to_direct_reply_cannot_bypass_qualification(
    mode: Literal["whole", "prefix_g2"],
    attempt2_hooks: Literal["reject", "empty"],
    prefix_safety: bool,
) -> None:
    attempt2_qual_calls = 0
    stream_calls = 0

    async def reject_prefix(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(approved=False, safety_action=prefix_safety)

    async def reject_whole(draft: ReplyDraft) -> ReplyQualification:
        nonlocal attempt2_qual_calls
        if draft.attempt == 2:
            attempt2_qual_calls += 1
        return ReplyQualification(approved=False, safety_action=(draft.attempt == 1))

    attempt1 = ReplyDispatch(
        _ctx(attempt=1),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode=mode,
            requires_draft_qualification=True,
            fallback_reply="Round4 fallback.",
        ),
        (
            WorkerPolicy(
                qualify_reply=reject_whole,
                qualify_reply_prefix=reject_prefix if mode == "prefix_g2" else None,
            ),
        ),
    )
    attempt2 = ReplyDispatch(
        _ctx(attempt=2),
        ReplyPolicyOverride(
            policy_revision="rev-2",
            egress_gate_mode="whole",
            direct_reply="Unsafe draft.",
            requires_draft_qualification=False,
            fallback_reply="Round4 fallback.",
        ),
        (WorkerPolicy(qualify_reply=reject_whole),) if attempt2_hooks == "reject" else (),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        yield "Unsafe draft."
        if mode == "prefix_g2":
            yield " Second sentence."

    def refresh(attempt: Literal[1, 2]) -> ReplyDispatch:
        return attempt1 if attempt == 1 else attempt2

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=stream_attempt,
            refresh=refresh,
            check_runtime=lambda: _runtime(policy_revision="rev-2"),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert stream_calls == 1
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Round4 fallback."
    expected_safety = True if mode == "whole" else prefix_safety
    assert fallback.safety_action is expected_safety
    if attempt2_hooks == "reject":
        assert attempt2_qual_calls == 1
    else:
        assert attempt2_qual_calls == 0
        assert fallback.reason == "policy_unavailable"


@pytest.mark.parametrize(
    "case",
    [
        "direct_to_different_direct_flag_cleared",
        "qualifier_only_generated_to_direct_empty",
        "qualifier_only_generated_to_direct_reject",
        "qualifier_only_generated_to_generated_reject",
        "unguarded_generated_to_direct_allowed",
    ],
)
def test_round4_direct_and_qualifier_only_retry_latch(
    case: Literal[
        "direct_to_different_direct_flag_cleared",
        "qualifier_only_generated_to_direct_empty",
        "qualifier_only_generated_to_direct_reject",
        "qualifier_only_generated_to_generated_reject",
        "unguarded_generated_to_direct_allowed",
    ],
) -> None:
    reject_calls = 0

    async def reject(_draft: ReplyDraft) -> ReplyQualification:
        nonlocal reject_calls
        reject_calls += 1
        return ReplyQualification(approved=False, safety_action=(reject_calls == 1))

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    if case == "direct_to_different_direct_flag_cleared":
        attempt1 = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                direct_reply="First blocked.",
                requires_draft_qualification=True,
                fallback_reply="Latched fallback.",
            ),
            (WorkerPolicy(qualify_reply=reject),),
        )
        attempt2 = ReplyDispatch(
            _ctx(attempt=2),
            ReplyPolicyOverride(
                policy_revision="rev-2",
                direct_reply="Different blocked.",
                requires_draft_qualification=False,
                fallback_reply="Latched fallback.",
            ),
            (WorkerPolicy(qualify_reply=reject),),
        )
    elif case == "unguarded_generated_to_direct_allowed":
        attempt1 = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                requires_draft_qualification=False,
            ),
            (),
        )
        attempt2 = ReplyDispatch(
            _ctx(attempt=2),
            ReplyPolicyOverride(
                policy_revision="rev-2",
                direct_reply="Unguarded retry direct.",
                requires_draft_qualification=False,
            ),
            (),
        )
    else:
        attempt1 = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                requires_draft_qualification=False,
                fallback_reply="Latched fallback.",
            ),
            (WorkerPolicy(qualify_reply=approve),),
        )
        hooks2: tuple[WorkerPolicy, ...] = (
            ()
            if case == "qualifier_only_generated_to_direct_empty"
            else (WorkerPolicy(qualify_reply=reject),)
        )
        attempt2 = ReplyDispatch(
            _ctx(attempt=2),
            ReplyPolicyOverride(
                policy_revision="rev-2",
                direct_reply=None
                if case == "qualifier_only_generated_to_generated_reject"
                else "Attempt2 direct.",
                requires_draft_qualification=False,
                fallback_reply="Latched fallback.",
            ),
            hooks2,
        )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=lambda _d: _async_chunks(["Generated."]),
            refresh=lambda _attempt: attempt2,
            check_runtime=lambda: _runtime(policy_revision="rev-2"),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    if case == "unguarded_generated_to_direct_allowed":
        [release] = [e for e in events if isinstance(e, ReleaseSegment)]
        assert release.text == "Unguarded retry direct."
        [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
        assert complete.truncated is False
        return
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Latched fallback."
    if case == "direct_to_different_direct_flag_cleared":
        assert reject_calls == 2
        assert fallback.safety_action is True
    elif case == "qualifier_only_generated_to_direct_empty":
        assert fallback.reason == "policy_unavailable"
    else:
        assert reject_calls == 1


@pytest.mark.parametrize("mode", ["whole", "prefix_g2"])
@pytest.mark.parametrize("pooled", [True, False])
def test_round4_normal_completion_after_done_shields_http_aclose_at_deadline(
    mode: Literal["whole", "prefix_g2"],
    pooled: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import json
    from types import TracebackType

    import httpx

    from therapy import extensions
    from therapy.dialogue import llm_transport as llm_transport_mod
    from therapy.dialogue.llm_transport import current_request_scope, llm_request_scope
    from therapy.dialogue.responder import stream_policy_reply
    from therapy.extensions import LLMRoute

    aclose_entered = asyncio.Event()
    aclose_finished = asyncio.Event()
    aclose_started_before_deadline = False
    aclose_cancelled = False
    client_aclose_cancelled = False
    close_order: list[str] = []
    observed_account_id: str | None = None
    deadline_box: list[float] = []

    def sse_line(payload: object) -> bytes:
        if isinstance(payload, str):
            return f"data: {payload}\n\n".encode()
        return f"data: {json.dumps(payload)}\n\n".encode()

    class _SlowCloseOnDoneStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sse_line({"choices": [{"delta": {"content": "First sentence."}}]})
            yield sse_line("[DONE]")

        async def aclose(self) -> None:
            nonlocal aclose_cancelled, aclose_started_before_deadline, observed_account_id
            now = asyncio.get_running_loop().time()
            aclose_started_before_deadline = now < deadline_box[0]
            scope = current_request_scope()
            observed_account_id = scope.account_id if scope is not None else None
            aclose_entered.set()
            target = deadline_box[0] + 0.06
            try:
                await asyncio.sleep(max(0.05, target - now))
            except asyncio.CancelledError:
                aclose_cancelled = True
                raise
            close_order.append("response")
            aclose_finished.set()

    byte_stream = _SlowCloseOnDoneStream()
    real_transport_aexit = httpx.AsyncHTTPTransport.__aexit__

    async def handle(
        _transport: httpx.AsyncHTTPTransport, _request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            200,
            stream=byte_stream,
            headers={"content-type": "text/event-stream"},
        )

    async def tracked_transport_aexit(
        transport: httpx.AsyncHTTPTransport,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        nonlocal client_aclose_cancelled
        assert aclose_finished.is_set() is True
        try:
            await asyncio.sleep(0.01)
            await real_transport_aexit(transport, exc_type, exc_value, traceback)
        except asyncio.CancelledError:
            client_aclose_cancelled = True
            raise
        close_order.append("client")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__aexit__", tracked_transport_aexit)
    monkeypatch.setattr(llm_transport_mod, "outbound_tls_context", lambda: False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    route = LLMRoute(
        route_id="r-test",
        route_stamp="r:1:gen-1:1",
        provider="openai_compatible",
        model="test-model",
        model_revision="test-model",
        base_url="https://llm.example/v1",
        api_key="test-key",
        credential_ref="r-ref" if pooled else None,
        credential_generation="gen-1" if pooled else "",
        retention_policy="zero_retention",
    )

    async def slow_prefix(_draft: ReplyDraft) -> bool:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def approve_whole(_draft: ReplyDraft) -> bool:
        return True

    def admit(_ctx_arg: ReplyPolicyContext, _identity: object) -> bool:
        return True

    hooks = (
        WorkerPolicy(
            admit_provider=admit,
            qualify_reply=approve_whole,
            qualify_reply_prefix=slow_prefix if mode == "prefix_g2" else None,
        ),
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: hooks)

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode=mode,
            requires_draft_qualification=True,
            fallback_reply="Deadline fallback.",
        ),
        hooks,
    )

    def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        return stream_policy_reply(lambda: [{"role": "user", "content": "Hi"}], route)

    async def run() -> list[EgressEvent]:
        await asyncio.to_thread(lambda: None)
        gate_deadline = asyncio.get_running_loop().time() + 0.30
        deadline_box.append(gate_deadline)
        try:
            with llm_request_scope("acct-1", "chat"):
                gate = EgressHoldbackGate(
                    dispatch=dispatch,
                    stream_attempt=stream_attempt,
                    refresh=lambda _attempt: dispatch,
                    check_runtime=lambda: _runtime(),
                    deadline=gate_deadline,
                )
                out = await asyncio.wait_for(_collect(gate.run()), timeout=2.0)
                assert aclose_entered.is_set() is True
                assert aclose_started_before_deadline is True
                assert aclose_finished.is_set() is True
                assert aclose_cancelled is False
                assert observed_account_id == "acct-1"
                if not pooled:
                    assert close_order == ["response", "client"]
                    assert client_aclose_cancelled is False
                return out
        finally:
            await llm_transport_mod.close_llm_clients()

    with contextlib.ExitStack() as stack:
        if not pooled:
            other_runner = stack.enter_context(asyncio.Runner())
            monkeypatch.setattr(llm_transport_mod, "_client_loop", other_runner.get_loop())
        events = asyncio.run(run())
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.reason == "deadline_exceeded"


@pytest.mark.parametrize("mode", ["whole", "prefix_g2"])
@pytest.mark.parametrize("fault", ["stall", "timeout_error", "runtime_error"])
def test_round4_stalled_async_disposition_after_is_final_is_bounded_and_completes(
    mode: Literal["whole", "prefix_g2"],
    fault: Literal["stall", "timeout_error", "runtime_error"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(egress_gate_mod, "_DISPOSITION_CALLBACK_TIMEOUT_S", 0.05, raising=False)
    delivered_calls = 0
    stalled_cancelled = False

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode=mode,
            allow_speculative_tts=True,
            requires_draft_qualification=True,
        ),
        (
            WorkerPolicy(
                qualify_reply=approve,
                qualify_reply_prefix=approve if mode == "prefix_g2" else None,
            ),
        ),
    )

    target_call = 1 if mode == "whole" else 2

    async def on_disposition(
        _binding: SpeculativeBinding,
        disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        nonlocal delivered_calls, stalled_cancelled
        if disposition != "speculative_delivered":
            return
        delivered_calls += 1
        if delivered_calls < target_call:
            return
        if fault == "stall":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stalled_cancelled = True
                raise
        if fault == "timeout_error":
            raise TimeoutError("callback timed out")
        raise RuntimeError("callback exploded")

    chunks = ["Only sentence."] if mode == "whole" else ["First sentence.", " Second sentence."]

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=lambda _d: _async_chunks(chunks),
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            on_speculative_disposition=on_disposition,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await asyncio.wait_for(_collect(gate.run()), timeout=0.5)

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert releases
    assert releases[-1].is_final is True
    assert releases[-1].pcm is not None
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.truncated is False
    assert complete.reason is None
    assert delivered_calls == target_call
    if fault == "stall":
        assert stalled_cancelled is True


def test_round4_stalled_disposition_after_is_final_past_deadline_and_on_aclose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_timeout = egress_gate_mod._DISPOSITION_CALLBACK_TIMEOUT_S  # pyright: ignore[reportPrivateUsage]
    assert 0.0 < default_timeout <= 1.0
    monkeypatch.setattr(egress_gate_mod, "_DISPOSITION_CALLBACK_TIMEOUT_S", 0.05, raising=False)

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="whole",
            allow_speculative_tts=True,
            requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=approve),),
    )

    async def stall(
        _binding: SpeculativeBinding,
        _disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        await asyncio.Event().wait()

    async def run() -> None:
        loop = asyncio.get_running_loop()
        gate_deadline = loop.time() + 0.10
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=lambda _d: _async_chunks(["Only sentence."]),
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            on_speculative_disposition=stall,
            deadline=gate_deadline,
        )
        gen = gate.run()
        try:
            seg = await anext(gen)
            assert isinstance(seg, ReleaseSegment)
            assert seg.is_final is True
            remaining = gate_deadline - loop.time()
            if remaining > -0.02:
                await asyncio.sleep(remaining + 0.03)
            terminal = await asyncio.wait_for(anext(gen), timeout=0.5)
            assert isinstance(terminal, ReleaseComplete)
            assert terminal.truncated is False
            assert terminal.reason is None
        finally:
            await gen.aclose()

        gate2 = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=lambda _d: _async_chunks(["Only sentence."]),
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=lambda req: asyncio.sleep(0, result=b"pcm:" + req.text.encode()),
            tts_is_zdr_or_local=True,
            on_speculative_disposition=stall,
            disposition_callback_timeout_s=0.04,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        gen2 = gate2.run()
        seg2 = await anext(gen2)
        assert isinstance(seg2, ReleaseSegment)
        assert seg2.is_final is True
        await asyncio.wait_for(gen2.aclose(), timeout=0.5)

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 7. Round-5 hardening regressions (findings 2 and 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["whole", "prefix_g2"])
@pytest.mark.parametrize(
    "case",
    [
        "hook_retained_same_draft",
        "hook_dropped_on_retry",
        "initial_direct_vetoed",
        "clean_direct_retry_allowed",
    ],
)
def test_round5_direct_retry_cannot_bypass_lexical_veto(
    mode: Literal["whole", "prefix_g2"],
    case: Literal[
        "hook_retained_same_draft",
        "hook_dropped_on_retry",
        "initial_direct_vetoed",
        "clean_direct_retry_allowed",
    ],
) -> None:
    def veto(_ctx: ReplyPolicyContext, text: str) -> bool:
        return "FORBIDDEN" in text

    if case == "initial_direct_vetoed":
        if mode == "prefix_g2":
            return
        attempt1 = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="whole",
                direct_reply="FORBIDDEN direct.",
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
            ),
            (WorkerPolicy(abort_draft_prefix=veto),),
        )
        attempt2 = attempt1
    else:
        attempt1 = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode=mode,
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
            ),
            (WorkerPolicy(abort_draft_prefix=veto),),
        )
        retry_hooks: tuple[WorkerPolicy, ...] = (
            () if case == "hook_dropped_on_retry" else (WorkerPolicy(abort_draft_prefix=veto),)
        )
        retry_text = (
            "Clean safe reply." if case == "clean_direct_retry_allowed" else "FORBIDDEN draft."
        )
        attempt2 = ReplyDispatch(
            _ctx(attempt=2),
            ReplyPolicyOverride(
                policy_revision="rev-2",
                egress_gate_mode="whole",
                direct_reply=retry_text,
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
            ),
            retry_hooks,
        )

    stream_calls = 0

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        yield "FORBIDDEN draft."
        if mode == "prefix_g2":
            yield " Extra sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=stream_attempt,
            refresh=lambda attempt: attempt1 if attempt == 1 else attempt2,
            check_runtime=lambda: _runtime(policy_revision=attempt2.override.policy_revision),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    if case == "clean_direct_retry_allowed":
        assert stream_calls == 1
        [release] = [e for e in events if isinstance(e, ReleaseSegment)]
        assert release.text == "Clean safe reply."
        [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
        assert complete.truncated is False
        return

    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Lexical fallback."
    if case == "hook_dropped_on_retry":
        assert fallback.reason == "policy_unavailable"
    else:
        assert fallback.reason == "prefix_aborted"


@pytest.mark.parametrize(
    "first_refresh_kind",
    ["flag_true_with_verifier", "flag_true_empty_hooks", "verifier_only"],
)
@pytest.mark.parametrize(
    "attempt2_kind",
    [
        "generated_flag_cleared_reject",
        "generated_flag_cleared_empty",
        "direct_flag_cleared_reject",
        "direct_flag_cleared_empty",
    ],
)
def test_round5_whole_gate_latches_refresh_observed_qualification_requirement(
    first_refresh_kind: Literal[
        "flag_true_with_verifier", "flag_true_empty_hooks", "verifier_only",
    ],
    attempt2_kind: Literal[
        "generated_flag_cleared_reject",
        "generated_flag_cleared_empty",
        "direct_flag_cleared_reject",
        "direct_flag_cleared_empty",
    ],
) -> None:
    reject_calls = 0
    refresh_attempts: list[int] = []

    async def reject(_draft: ReplyDraft) -> ReplyQualification:
        nonlocal reject_calls
        reject_calls += 1
        return ReplyQualification(approved=False, safety_action=True)

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    attempt1 = ReplyDispatch(
        _ctx(attempt=1),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="whole",
            requires_draft_qualification=False,
            fallback_reply="Refreshed fallback.",
        ),
        (),
    )
    if first_refresh_kind == "flag_true_with_verifier":
        first_refreshed = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-2",
                egress_gate_mode="whole",
                requires_draft_qualification=True,
                fallback_reply="Refreshed fallback.",
            ),
            (WorkerPolicy(qualify_reply=reject),),
        )
    elif first_refresh_kind == "flag_true_empty_hooks":
        first_refreshed = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-2",
                egress_gate_mode="whole",
                requires_draft_qualification=True,
                fallback_reply="Refreshed fallback.",
            ),
            (),
        )
    else:
        first_refreshed = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-2",
                egress_gate_mode="whole",
                requires_draft_qualification=False,
                fallback_reply="Refreshed fallback.",
            ),
            (WorkerPolicy(qualify_reply=approve),),
        )

    attempt2_is_direct = attempt2_kind.startswith("direct_")
    attempt2_has_reject = attempt2_kind.endswith("_reject")
    attempt2 = ReplyDispatch(
        _ctx(attempt=2),
        ReplyPolicyOverride(
            policy_revision="rev-3",
            egress_gate_mode="whole",
            direct_reply="Bypass attempt 2." if attempt2_is_direct else None,
            requires_draft_qualification=False,
            fallback_reply="Refreshed fallback.",
        ),
        (WorkerPolicy(qualify_reply=reject),) if attempt2_has_reject else (),
    )

    def refresh(attempt: Literal[1, 2]) -> ReplyDispatch:
        refresh_attempts.append(attempt)
        return first_refreshed if attempt == 1 else attempt2

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=lambda _d: _async_chunks(["Generated draft."]),
            refresh=refresh,
            check_runtime=lambda: _runtime(policy_revision="rev-3"),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert 1 in refresh_attempts
    assert 2 in refresh_attempts
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Refreshed fallback."
    if attempt2_has_reject:
        assert reject_calls == 1
        assert fallback.safety_action is True
    else:
        assert reject_calls == 0
        assert fallback.reason == "policy_unavailable"


@pytest.mark.parametrize("mode", ["whole", "prefix_g2"])
@pytest.mark.parametrize("trap", ["catch_and_suspend_finally", "suspend_finally_only"])
def test_round5_disposition_callback_suspending_in_finally_cannot_stall_release_complete(
    mode: Literal["whole", "prefix_g2"],
    trap: Literal["catch_and_suspend_finally", "suspend_finally_only"],
) -> None:
    finally_entered = asyncio.Event()
    unblock_finally = asyncio.Event()
    delivered_calls = 0

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode=mode,
            allow_speculative_tts=True,
            requires_draft_qualification=True,
        ),
        (
            WorkerPolicy(
                qualify_reply=approve,
                qualify_reply_prefix=approve if mode == "prefix_g2" else None,
            ),
        ),
    )

    target_call = 1 if mode == "whole" else 2

    async def stubborn_on_disposition(
        _binding: SpeculativeBinding,
        disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        nonlocal delivered_calls
        if disposition != "speculative_delivered":
            return
        delivered_calls += 1
        if delivered_calls < target_call:
            return
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if trap == "suspend_finally_only":
                raise
        finally:
            finally_entered.set()
            await unblock_finally.wait()

    chunks = ["Only sentence."] if mode == "whole" else ["First sentence.", " Second sentence."]

    async def run() -> tuple[list[EgressEvent], float]:
        try:
            gate = EgressHoldbackGate(
                dispatch=dispatch,
                stream_attempt=lambda _d: _async_chunks(chunks),
                refresh=lambda: dispatch,
                check_runtime=lambda: _runtime(),
                synthesize_speculative=lambda req: asyncio.sleep(
                    0, result=b"pcm:" + req.text.encode()
                ),
                tts_is_zdr_or_local=True,
                on_speculative_disposition=stubborn_on_disposition,
                disposition_callback_timeout_s=0.05,
                deadline=asyncio.get_running_loop().time() + 5.0,
            )
            started = asyncio.get_running_loop().time()
            events = await asyncio.wait_for(_collect(gate.run()), timeout=0.4)
            elapsed = asyncio.get_running_loop().time() - started
            assert finally_entered.is_set() is True
            return events, elapsed
        finally:
            unblock_finally.set()
            await asyncio.sleep(0)

    events, elapsed = asyncio.run(run())
    assert elapsed < 0.35
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert releases
    assert releases[-1].is_final is True
    assert releases[-1].pcm is not None
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.truncated is False
    assert complete.reason is None
    assert delivered_calls == target_call


# ---------------------------------------------------------------------------
# 8. Round-6 hardening regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["whole", "prefix_g2"])
@pytest.mark.parametrize(
    "retry_kind",
    ["direct_same_draft", "generated_retry", "refresh_adds_then_drops"],
)
def test_round6_egress_gate_partial_aborter_removal_fails_closed(
    mode: Literal["whole", "prefix_g2"],
    retry_kind: Literal["direct_same_draft", "generated_retry", "refresh_adds_then_drops"],
) -> None:
    def blocking(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "FORBIDDEN" in text

    def unrelated(_ctx_arg: ReplyPolicyContext, _text: str) -> bool:
        return False

    if retry_kind == "refresh_adds_then_drops":
        attempt1 = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode=mode,
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
            ),
            (WorkerPolicy(abort_draft_prefix=unrelated),),
        )
        refresh1 = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-2",
                egress_gate_mode=mode,
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
            ),
            (WorkerPolicy(abort_draft_prefix=unrelated), WorkerPolicy(abort_draft_prefix=blocking)),
        )
        attempt2 = ReplyDispatch(
            _ctx(attempt=2),
            ReplyPolicyOverride(
                policy_revision="rev-3",
                egress_gate_mode="whole",
                direct_reply="FORBIDDEN draft.",
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
            ),
            (WorkerPolicy(abort_draft_prefix=unrelated),),
        )
    else:
        attempt1 = ReplyDispatch(
            _ctx(attempt=1),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode=mode,
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
            ),
            (WorkerPolicy(abort_draft_prefix=blocking), WorkerPolicy(abort_draft_prefix=unrelated)),
        )
        refresh1 = attempt1
        attempt2 = ReplyDispatch(
            _ctx(attempt=2),
            ReplyPolicyOverride(
                policy_revision="rev-2",
                egress_gate_mode="whole",
                direct_reply="FORBIDDEN draft." if retry_kind == "direct_same_draft" else None,
                requires_draft_qualification=False,
                fallback_reply="Lexical fallback.",
            ),
            (WorkerPolicy(abort_draft_prefix=unrelated),),
        )

    stream_calls = 0

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        yield "FORBIDDEN draft."
        if mode == "prefix_g2":
            yield " Extra sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=stream_attempt,
            refresh=lambda attempt: refresh1 if attempt == 1 else attempt2,
            check_runtime=lambda: _runtime(policy_revision=attempt2.override.policy_revision),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    assert [e for e in events if isinstance(e, ReleaseSegment)] == []
    [fallback] = [e for e in events if isinstance(e, FallbackReply)]
    assert fallback.text == "Lexical fallback."
    assert fallback.reason == "policy_unavailable"
    assert stream_calls == 1


def test_round6_tail_regen_partial_aborter_removal_truncates() -> None:
    def blocking(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "FORBIDDEN" in text

    def unrelated(_ctx_arg: ReplyPolicyContext, _text: str) -> bool:
        return False

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    attempt1 = ReplyDispatch(
        _ctx(attempt=1),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            requires_draft_qualification=False,
        ),
        (WorkerPolicy(abort_draft_prefix=blocking), WorkerPolicy(abort_draft_prefix=unrelated)),
    )
    tail_calls = 0

    async def generate_tail(_dispatch: ReplyDispatch) -> str:
        nonlocal tail_calls
        tail_calls += 1
        return "FORBIDDEN tail."

    def refresh(attempt: Literal[1, 2], *, continuation_prefix: str | None = None) -> ReplyDispatch:
        if attempt == 1:
            return attempt1
        return ReplyDispatch(
            _ctx(attempt=2, continuation_prefix=continuation_prefix),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                requires_draft_qualification=False,
            ),
            (WorkerPolicy(abort_draft_prefix=unrelated, qualify_reply=approve),),
        )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=lambda _d: _async_chunks(["Safe opening.", " FORBIDDEN tail."]),
            refresh=refresh,
            check_runtime=lambda: _runtime(policy_revision="rev-1"),
            generate_tail=generate_tail,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == ["Safe opening."]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.truncated is True
    assert complete.reason == "policy_changed"
    assert tail_calls == 0


@pytest.mark.parametrize(
    "path",
    [
        "whole_no_spec",
        "whole_with_spec_pcm",
        "whole_with_spec_remainder",
        "prefix_g2_s1",
        "prefix_g2_s2_text",
        "prefix_g2_s2_spec_pcm",
    ],
)
def test_round6_stateful_aborter_flip_before_release_is_blocked(
    path: Literal[
        "whole_no_spec",
        "whole_with_spec_pcm",
        "whole_with_spec_remainder",
        "prefix_g2_s1",
        "prefix_g2_s2_text",
        "prefix_g2_s2_spec_pcm",
    ],
) -> None:
    reject = {"active": False}
    target_token = "TARGET_VETO"

    def stateful_aborter(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return reject["active"] and target_token in text

    async def approve(_draft: ReplyDraft) -> bool:
        return True

    mode: Literal["whole", "prefix_g2"] = "prefix_g2" if path.startswith("prefix_g2") else "whole"
    use_spec = path in (
        "whole_with_spec_pcm",
        "whole_with_spec_remainder",
        "prefix_g2_s1",
        "prefix_g2_s2_spec_pcm",
    )
    synth_done_count = 0
    s1_delivered = False
    whole_qual_called = False
    dispositions: list[str] = []

    async def approve_whole(_draft: ReplyDraft) -> bool:
        nonlocal whole_qual_called
        whole_qual_called = True
        return True

    needs_qual = path in ("prefix_g2_s2_text", "prefix_g2_s2_spec_pcm")
    hooks = (
        WorkerPolicy(
            abort_draft_prefix=stateful_aborter,
            qualify_reply=approve_whole if needs_qual else None,
            qualify_reply_prefix=approve if (needs_qual and mode == "prefix_g2") else None,
        ),
    )
    attempt1 = ReplyDispatch(
        _ctx(attempt=1),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode=mode,
            allow_speculative_tts=use_spec,
            requires_draft_qualification=needs_qual,
            fallback_reply="Stateful fallback.",
        ),
        hooks,
    )
    attempt2 = ReplyDispatch(
        _ctx(attempt=2),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="whole",
            allow_speculative_tts=use_spec,
            requires_draft_qualification=needs_qual,
            fallback_reply="Stateful fallback.",
        ),
        hooks,
    )
    tail_called = False

    def refresh(attempt: Literal[1, 2], *, continuation_prefix: str | None = None) -> ReplyDispatch:
        if path == "whole_no_spec":
            reject["active"] = True
        elif path in ("whole_with_spec_pcm", "prefix_g2_s1") and synth_done_count >= 1:
            reject["active"] = True
        elif path == "whole_with_spec_remainder" and s1_delivered:
            reject["active"] = True
        elif path == "prefix_g2_s2_text" and whole_qual_called:
            reject["active"] = True
        elif path == "prefix_g2_s2_spec_pcm" and synth_done_count >= 2:
            reject["active"] = True
        if continuation_prefix is not None:
            return ReplyDispatch(
                _ctx(attempt=2, continuation_prefix=continuation_prefix),
                attempt1.override,
                hooks,
            )
        return attempt1 if attempt == 1 else attempt2

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        nonlocal synth_done_count
        await asyncio.sleep(0)
        synth_done_count += 1
        return b"pcm:" + req.text.encode()

    def on_disp(
        _binding: SpeculativeBinding,
        disposition: Literal["speculative_delivered", "speculative_discarded"],
    ) -> None:
        nonlocal s1_delivered
        dispositions.append(disposition)
        if disposition == "speculative_delivered":
            s1_delivered = True

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        if path in ("whole_with_spec_remainder", "prefix_g2_s2_text", "prefix_g2_s2_spec_pcm"):
            yield "Safe first sentence."
            yield f" Second {target_token}."
        else:
            yield f"Draft {target_token}."

    async def generate_tail(_dispatch: ReplyDispatch) -> str:
        nonlocal tail_called
        tail_called = True
        return "Clean regenerated second."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=stream_attempt,
            refresh=refresh,
            check_runtime=lambda: _runtime(policy_revision="rev-1"),
            synthesize_speculative=synthesize if use_spec else None,
            tts_is_zdr_or_local=use_spec,
            generate_tail=generate_tail if mode == "prefix_g2" else None,
            on_speculative_disposition=on_disp,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert all(target_token not in r.text for r in releases)
    if path == "whole_with_spec_remainder":
        assert [r.text for r in releases] == ["Safe first sentence."]
        [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
        assert complete.text == "Safe first sentence."
        assert complete.truncated is True
        assert complete.reason == "prefix_aborted"
    elif path in ("prefix_g2_s2_text", "prefix_g2_s2_spec_pcm"):
        assert tail_called is True
        assert [r.text for r in releases] == ["Safe first sentence.", "Clean regenerated second."]
        if path == "prefix_g2_s2_spec_pcm":
            assert any(
                isinstance(e, DiscardSpeculative) and e.reason == "prefix_aborted" for e in events
            )
            assert "speculative_discarded" in dispositions
    else:
        assert releases == []
        [fallback] = [e for e in events if isinstance(e, FallbackReply)]
        assert fallback.text == "Stateful fallback."
        assert fallback.reason == "prefix_aborted"
        if use_spec:
            assert "speculative_delivered" not in dispositions
            assert any(
                isinstance(e, DiscardSpeculative) and e.reason == "prefix_aborted" for e in events
            )
            assert "speculative_discarded" in dispositions


@pytest.mark.parametrize(
    "path",
    [
        "direct_attempt2_fallback",
        "direct_attempt1_retry_clean",
        "whole_attempt2_fallback",
        "whole_attempt1_retry_clean",
        "prefix_g2_s1_replacement_retries",
        "whole_replacement_missing_aborter_fails_closed",
    ],
)
def test_round6_verifier_replacement_vetoed_by_aborter_is_not_released(
    path: Literal[
        "direct_attempt2_fallback",
        "direct_attempt1_retry_clean",
        "whole_attempt2_fallback",
        "whole_attempt1_retry_clean",
        "prefix_g2_s1_replacement_retries",
        "whole_replacement_missing_aborter_fails_closed",
    ],
) -> None:
    def blocking(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "FORBIDDEN_REPL" in text

    def unrelated(_ctx_arg: ReplyPolicyContext, _text: str) -> bool:
        return False

    async def qualify_whole(draft: ReplyDraft) -> ReplyQualification:
        if "CLEAN" in draft.text:
            return ReplyQualification(approved=True)
        repl = (
            "Safe replacement."
            if path == "whole_replacement_missing_aborter_fails_closed"
            else "FORBIDDEN_REPL"
        )
        return ReplyQualification(approved=False, replacement=repl, safety_action=True)

    async def qualify_prefix(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(approved=False, replacement="FORBIDDEN_REPL", safety_action=False)

    is_direct = path.startswith("direct_")
    is_prefix = path == "prefix_g2_s1_replacement_retries"
    is_retry_clean = path.endswith("_retry_clean") or is_prefix
    is_missing = path == "whole_replacement_missing_aborter_fails_closed"

    hooks_a1 = (
        WorkerPolicy(
            abort_draft_prefix=blocking,
            qualify_reply=qualify_whole,
            qualify_reply_prefix=qualify_prefix if is_prefix else None,
        ),
        *((WorkerPolicy(abort_draft_prefix=unrelated),) if is_missing else ()),
    )
    hooks_missing = (WorkerPolicy(abort_draft_prefix=unrelated, qualify_reply=qualify_whole),)
    attempt1 = ReplyDispatch(
        _ctx(attempt=1),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2" if is_prefix else "whole",
            direct_reply="Initial direct." if is_direct else None,
            requires_draft_qualification=True,
            fallback_reply="Replacement fallback.",
        ),
        hooks_a1,
    )
    attempt2 = ReplyDispatch(
        _ctx(attempt=2),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="whole",
            direct_reply=("CLEAN direct." if is_retry_clean else "Initial direct.")
            if is_direct
            else None,
            requires_draft_qualification=True,
            fallback_reply="Replacement fallback.",
        ),
        hooks_missing if is_missing else hooks_a1,
    )
    refresh_calls = 0

    def refresh(attempt: Literal[1, 2]) -> ReplyDispatch:
        nonlocal refresh_calls
        refresh_calls += 1
        if is_missing:
            return replace(attempt1, hooks=hooks_missing) if attempt == 1 else attempt2
        return attempt1 if attempt == 1 else attempt2

    stream_calls = 0

    async def stream_attempt(dispatch: ReplyDispatch) -> AsyncIterator[str]:
        nonlocal stream_calls
        stream_calls += 1
        if dispatch.context.attempt == 2 and is_retry_clean:
            yield "CLEAN retry."
            return
        yield "Initial sentence."
        if is_prefix:
            yield " Second sentence."

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=stream_attempt,
            refresh=refresh,
            check_runtime=lambda: _runtime(policy_revision="rev-1"),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert all("FORBIDDEN_REPL" not in r.text for r in releases)
    assert refresh_calls >= 1
    if is_retry_clean:
        [release] = releases
        assert release.text == ("CLEAN direct." if is_direct else "CLEAN retry.")
        assert release.attempt == 2
        if not is_prefix:
            assert release.safety_action is True
    else:
        assert releases == []
        [fallback] = [e for e in events if isinstance(e, FallbackReply)]
        assert fallback.text == "Replacement fallback."
        assert fallback.safety_action is True
        if is_missing:
            assert fallback.reason == "policy_unavailable"
        else:
            assert fallback.reason == "prefix_aborted"
            if not is_direct:
                assert stream_calls == 2


def test_round6_await_notifications_skipped_task_exceptions_never_logged() -> None:
    import gc

    async def run() -> list[dict[str, object]]:
        loop = asyncio.get_running_loop()
        loop_errors: list[dict[str, object]] = []
        previous_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(dict(ctx)))
        unblock_stalled = asyncio.Event()
        unblock_delayed = asyncio.Event()
        second_started = asyncio.Event()
        delayed_started = asyncio.Event()
        second_done = asyncio.Event()
        delayed_done = asyncio.Event()
        already_failed_done = asyncio.Event()
        cb_unblock = asyncio.Event()

        try:
            async def stalled() -> None:
                try:
                    await asyncio.Event().wait()
                finally:
                    await unblock_stalled.wait()

            async def raise_on_cancel() -> None:
                second_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError as exc:
                    second_done.set()
                    raise RuntimeError("skipped boom") from exc

            async def raise_delayed_in_finally() -> None:
                delayed_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    await unblock_delayed.wait()
                    delayed_done.set()
                    raise RuntimeError("delayed skipped boom")

            async def already_failed() -> None:
                already_failed_done.set()
                raise RuntimeError("already failed boom")

            async def plain_coro() -> None:
                await asyncio.sleep(0)

            t_stalled = asyncio.create_task(stalled())
            t_second = asyncio.create_task(raise_on_cancel())
            t_delayed = asyncio.create_task(raise_delayed_in_finally())
            t_failed = asyncio.create_task(already_failed())
            await asyncio.wait_for(second_started.wait(), timeout=1.0)
            await asyncio.wait_for(delayed_started.wait(), timeout=1.0)
            await asyncio.wait_for(already_failed_done.wait(), timeout=1.0)
            await asyncio.sleep(0)

            await egress_gate_mod._await_notifications(  # pyright: ignore[reportPrivateUsage]
                [t_stalled, t_second, t_delayed, t_failed, plain_coro()],
                timeout_s=0.02,
            )
            unblock_delayed.set()
            unblock_stalled.set()
            await asyncio.wait_for(second_done.wait(), timeout=1.0)
            await asyncio.wait_for(delayed_done.wait(), timeout=1.0)
            await asyncio.wait({t_stalled, t_second, t_delayed, t_failed}, timeout=1.0)
            del t_stalled, t_second, t_delayed, t_failed

            # Also cover _notify_dispositions_safe returning pre-created tasks.
            cb_second_done = asyncio.Event()
            cb_tasks: list[asyncio.Task[None]] = []
            cb_count = 0

            def on_disp(
                _binding: SpeculativeBinding,
                _disposition: Literal["speculative_delivered", "speculative_discarded"],
            ) -> asyncio.Task[None]:
                nonlocal cb_count
                cb_count += 1
                if cb_count == 1:
                    async def slow() -> None:
                        await asyncio.sleep(1.0)

                    task = asyncio.create_task(slow())
                    cb_tasks.append(task)
                    return task

                async def boom() -> None:
                    try:
                        await asyncio.Event().wait()
                    finally:
                        await cb_unblock.wait()
                        cb_second_done.set()
                        raise RuntimeError("callback skipped boom")

                task = asyncio.create_task(boom())
                cb_tasks.append(task)
                return task

            dispatch = ReplyDispatch(
                _ctx(),
                ReplyPolicyOverride(policy_revision="rev-1", requires_draft_qualification=False),
                (),
            )
            gate = EgressHoldbackGate(
                dispatch=dispatch,
                stream_attempt=lambda _d: _async_chunks(["Hi."]),
                refresh=lambda: dispatch,
                check_runtime=lambda: _runtime(),
                on_speculative_disposition=on_disp,
                disposition_callback_timeout_s=0.02,
                deadline=loop.time() + 5.0,
            )
            binding1 = SpeculativeBinding("a1", "h1", "v1", "en", "r1", "rev-1")
            binding2 = SpeculativeBinding("a2", "h2", "v1", "en", "r1", "rev-1")
            await gate._notify_dispositions_safe(  # pyright: ignore[reportPrivateUsage]
                (binding1, binding2), "speculative_discarded",
            )
            cb_unblock.set()
            await asyncio.wait_for(cb_second_done.wait(), timeout=1.0)
            await asyncio.wait(set(cb_tasks), timeout=1.0)
            cb_tasks.clear()

            for _ in range(3):
                await asyncio.sleep(0)
            gc.collect()
            for _ in range(3):
                await asyncio.sleep(0)
            return loop_errors
        finally:
            unblock_stalled.set()
            unblock_delayed.set()
            cb_unblock.set()
            loop.set_exception_handler(previous_handler)

    assert asyncio.run(run()) == []


@pytest.mark.parametrize("stage", ["after_first_qual", "after_second_qual"])
def test_round6_tail_regen_later_refreshes_latch_policy_state(
    stage: Literal["after_first_qual", "after_second_qual"],
) -> None:
    def aborter_a(_ctx_arg: ReplyPolicyContext, text: str) -> bool:
        return "LEXICAL_HIT" in text

    def aborter_new(_ctx_arg: ReplyPolicyContext, _text: str) -> bool:
        return False

    async def approve_1(_draft: ReplyDraft) -> bool:
        return True

    async def approve_2(_draft: ReplyDraft) -> bool:
        return True

    attempt1 = ReplyDispatch(
        _ctx(attempt=1),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            requires_draft_qualification=False,
        ),
        (WorkerPolicy(abort_draft_prefix=aborter_a),),
    )
    tail_refreshes = 0

    def refresh(attempt: Literal[1, 2], *, continuation_prefix: str | None = None) -> ReplyDispatch:
        nonlocal tail_refreshes
        if attempt == 1:
            return attempt1
        tail_refreshes += 1
        if tail_refreshes == 1:
            return ReplyDispatch(
                _ctx(attempt=2, continuation_prefix=continuation_prefix),
                ReplyPolicyOverride(
                    policy_revision="rev-1",
                    egress_gate_mode="prefix_g2",
                    requires_draft_qualification=False,
                ),
                (WorkerPolicy(abort_draft_prefix=aborter_a, qualify_reply=approve_1),),
            )
        if stage == "after_first_qual":
            return ReplyDispatch(
                _ctx(attempt=2, continuation_prefix=continuation_prefix),
                ReplyPolicyOverride(
                    policy_revision="rev-1",
                    egress_gate_mode="prefix_g2",
                    requires_draft_qualification=True,
                    safety_action=True,
                ),
                (
                    WorkerPolicy(abort_draft_prefix=aborter_a, qualify_reply=approve_1),
                    WorkerPolicy(abort_draft_prefix=aborter_new),
                ),
            )
        if tail_refreshes == 2:
            return ReplyDispatch(
                _ctx(attempt=2, continuation_prefix=continuation_prefix),
                ReplyPolicyOverride(
                    policy_revision="rev-1",
                    egress_gate_mode="prefix_g2",
                    requires_draft_qualification=False,
                ),
                (WorkerPolicy(abort_draft_prefix=aborter_a, qualify_reply=approve_2),),
            )
        return ReplyDispatch(
            _ctx(attempt=2, continuation_prefix=continuation_prefix),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                requires_draft_qualification=True,
                safety_action=True,
            ),
            (
                WorkerPolicy(abort_draft_prefix=aborter_a, qualify_reply=approve_2),
                WorkerPolicy(abort_draft_prefix=aborter_new),
            ),
        )

    async def run() -> tuple[list[EgressEvent], EgressHoldbackGate]:
        gate = EgressHoldbackGate(
            dispatch=attempt1,
            stream_attempt=lambda _d: _async_chunks(["Safe opening.", " Tail LEXICAL_HIT."]),
            refresh=refresh,
            check_runtime=lambda: _runtime(policy_revision="rev-1"),
            generate_tail=lambda _d: asyncio.sleep(0, result="Clean tail."),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run()), gate

    events, gate = asyncio.run(run())
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.truncated is True
    assert complete.reason == "policy_changed"
    assert complete.safety_action is True
    assert gate._turn_requires_qualification is True  # pyright: ignore[reportPrivateUsage]
    assert gate._turn_safety_action is True  # pyright: ignore[reportPrivateUsage]
    seen_aborters = getattr(gate, "_turn_seen_aborters", ())
    assert aborter_new in seen_aborters


def test_round7_stage2_and_tail_regen_veto_replacements_and_carry_safety_action() -> None:
    """Stage 2 and tail regeneration must pass qualifier replacement text to the active
    lexical aborter and carry Stage 2's latched `safety_action=True` through retry and
    completion."""
    seen_prefixes: list[str] = []

    def aborter(_ctx: ReplyPolicyContext, prefix: str) -> bool:
        seen_prefixes.append(prefix)
        return "FORBIDDEN_REPL" in prefix

    async def approve_prefix(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(True)

    async def qualify_whole(draft: ReplyDraft) -> ReplyQualification:
        if draft.attempt == 1:
            return ReplyQualification(
                approved=False,
                replacement="Stage 2 FORBIDDEN_REPL_1 replacement.",
                safety_action=True,
            )
        return ReplyQualification(
            approved=False,
            replacement="Tail FORBIDDEN_REPL_2 replacement.",
            safety_action=False,
        )

    policy = WorkerPolicy(
        abort_draft_prefix=aborter,
        qualify_reply_prefix=approve_prefix,
        qualify_reply=qualify_whole,
    )

    def make_dispatch(
        attempt: Literal[1, 2] = 1, continuation_prefix: str | None = None
    ) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt, continuation_prefix=continuation_prefix),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode="prefix_g2",
                requires_draft_qualification=True,
                allow_speculative_tts=False,
            ),
            (policy,),
        )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=lambda _d: _async_chunks(["Safe opening sentence.", " Second sentence."]),
            refresh=lambda attempt=1, continuation_prefix=None: make_dispatch(
                attempt, continuation_prefix
            ),
            check_runtime=lambda: _runtime(policy_revision="rev-1"),
            generate_tail=lambda _d: asyncio.sleep(0, result="Regenerated tail."),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert "Stage 2 FORBIDDEN_REPL_1 replacement." in seen_prefixes, (
        f"Stage 2 replacement bypassed aborter: {seen_prefixes!r}"
    )
    assert "Tail FORBIDDEN_REPL_2 replacement." in seen_prefixes, (
        f"Tail regen replacement bypassed aborter: {seen_prefixes!r}"
    )
    assert complete.truncated is True
    assert complete.reason == "tail_regen_aborted"
    assert complete.safety_action is True, (
        f"Stage 2 latched safety_action=True was lost on completion: {complete!r}"
    )


@pytest.mark.parametrize("mode", ["whole", "prefix_g2_s1", "prefix_g2_s2"])
def test_round7_raising_aborter_after_resolved_speculative_pcm_emits_discard(
    mode: Literal["whole", "prefix_g2_s1", "prefix_g2_s2"],
) -> None:
    """When an aborter raises after speculative PCM has already resolved (before
    `ReleaseSegment` is yielded), the gate must emit `speculative_discarded` instead
    of stranding the resolved binding."""
    dispositions: list[tuple[str, str]] = []
    slot_resolved = False

    def aborter(_ctx: ReplyPolicyContext, prefix: str) -> bool:
        if slot_resolved and "Safe" in prefix:
            raise RuntimeError("aborter boom after resolve")
        return False

    async def synth(_req: SpeculativeTTSRequest) -> bytes:
        await asyncio.sleep(0)
        return b"\x01\x02" * 40

    async def approve(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(True)

    policy = WorkerPolicy(
        abort_draft_prefix=aborter,
        qualify_reply_prefix=approve,
        qualify_reply=approve,
    )
    egress_mode: Literal["whole", "prefix_g2"] = "whole" if mode == "whole" else "prefix_g2"

    def make_dispatch(
        attempt: Literal[1, 2] = 1, continuation_prefix: str | None = None
    ) -> ReplyDispatch:
        return ReplyDispatch(
            _ctx(attempt=attempt, continuation_prefix=continuation_prefix),
            ReplyPolicyOverride(
                policy_revision="rev-1",
                egress_gate_mode=egress_mode,
                requires_draft_qualification=True,
                allow_speculative_tts=True,
            ),
            (policy,),
        )

    chunks = (
        ["Safe opening."]
        if mode == "whole"
        else ["Safe opening.", " Second sentence.", " Third sentence."]
    )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=make_dispatch(1),
            stream_attempt=lambda _d: _async_chunks(chunks),
            refresh=lambda attempt=1, continuation_prefix=None: make_dispatch(
                attempt, continuation_prefix
            ),
            check_runtime=lambda: _runtime(policy_revision="rev-1"),
            synthesize_speculative=synth,
            tts_is_zdr_or_local=True,
            on_speculative_disposition=lambda binding, disp: dispositions.append(
                (binding.attempt_id, disp)
            ),
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        orig_resolve = gate._resolve_slot  # pyright: ignore[reportPrivateUsage]
        resolve_count = 0

        async def wrapped_resolve(*args: object, **kwargs: object) -> object:
            nonlocal resolve_count, slot_resolved
            res = await orig_resolve(*args, **kwargs)  # type: ignore[arg-type]
            resolve_count += 1
            if (mode != "prefix_g2_s2" and resolve_count == 1) or (
                mode == "prefix_g2_s2" and resolve_count == 2
            ):
                slot_resolved = True
            return res

        gate._resolve_slot = wrapped_resolve  # type: ignore[method-assign]
        return await _collect(gate.run())

    events = asyncio.run(run())
    if mode in ("whole", "prefix_g2_s1"):
        [fallback] = [e for e in events if isinstance(e, FallbackReply)]
        assert fallback.reason == "gate_failed"
        assert [d for _, d in dispositions] == ["speculative_discarded"], dispositions
        assert any(isinstance(e, DiscardSpeculative) for e in events), events
    else:
        [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
        assert complete.truncated is True
        assert complete.reason == "tail_failed"
        assert [d for _, d in dispositions] == [
            "speculative_delivered",
            "speculative_discarded",
        ], dispositions


@pytest.mark.parametrize("declined_index", [0, 1])
def test_declined_release_discards_its_speculative_attempt(declined_index: int) -> None:
    opening = "I hear you."
    tail = "Take your time."
    requests: dict[str, SpeculativeBinding] = {}
    dispositions: list[tuple[SpeculativeBinding, str]] = []
    confirmations: list[tuple[str, int]] = []
    async def qualify(_: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1", egress_gate_mode="prefix_g2",
            allow_speculative_tts=True, requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=qualify, qualify_reply_prefix=qualify),),
    )

    async def stream_attempt(_: ReplyDispatch) -> AsyncIterator[str]:
        yield f"{opening} {tail}"

    async def synthesize(request: SpeculativeTTSRequest) -> bytes:
        requests[request.text] = request.binding
        return request.text.encode()

    async def confirm(text: str, index: int) -> bool:
        confirmations.append((text, index))
        return index != declined_index

    async def run() -> list[EgressEvent]:
        return await _collect(EgressHoldbackGate(
            dispatch=dispatch, refresh=lambda: dispatch, check_runtime=_runtime,
            stream_attempt=stream_attempt, synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True, deadline=asyncio.get_running_loop().time() + 2,
            on_speculative_disposition=lambda binding, status: dispositions.append((binding, status)),
            confirm_release=confirm,
        ).run())

    events = asyncio.run(run())
    declined = requests[opening if declined_index == 0 else tail]
    assert [status for binding, status in dispositions if binding == declined] == [
        "speculative_discarded",
    ]
    assert DiscardSpeculative(binding=declined, reason="release_declined") in events
    [complete] = [event for event in events if isinstance(event, ReleaseComplete)]
    [segment] = [event for event in events if isinstance(event, ReleaseSegment)]
    if declined_index == 0:
        assert confirmations == [(opening, 0)]
        assert segment.text == complete.text == f"{opening} {tail}"
        assert segment.pcm is None
        assert not complete.truncated
    else:
        assert confirmations == [(opening, 0), (tail, 1)]
        assert segment.text == complete.text == opening
        assert complete.truncated
        assert complete.reason == "policy_changed"


def test_post_confirm_safety_flip_during_runtime_check_rolls_back_reservation() -> None:
    """If safety_action flips True while _policy_is_stable awaits check_runtime after
    confirm_release, the gate must roll back the S1 reservation and never release S1 early."""
    opening = "I hear you."
    tail = "Take your time."
    confirmed = False
    safety_flipped = False
    rollbacks: list[int] = []

    async def qualify(_: ReplyDraft) -> bool:
        return True

    base_dispatch = ReplyDispatch(
        _ctx(),
        ReplyPolicyOverride(
            policy_revision="rev-1",
            egress_gate_mode="prefix_g2",
            allow_speculative_tts=False,
            requires_draft_qualification=True,
        ),
        (WorkerPolicy(qualify_reply=qualify, qualify_reply_prefix=qualify),),
    )

    def refresh(_attempt: int = 1) -> ReplyDispatch:
        if safety_flipped:
            return ReplyDispatch(
                _ctx(),
                ReplyPolicyOverride(
                    policy_revision="rev-1",
                    egress_gate_mode="prefix_g2",
                    allow_speculative_tts=False,
                    requires_draft_qualification=True,
                    safety_action=True,
                ),
                base_dispatch.hooks,
            )
        return base_dispatch

    async def check_runtime() -> GateRuntimeState:
        nonlocal safety_flipped
        if confirmed:
            # Safety flips while check_runtime is awaited after confirm_release.
            safety_flipped = True
        return _runtime(policy_revision="rev-1")

    async def confirm(_text: str, index: int) -> bool:
        nonlocal confirmed
        if index == 0:
            confirmed = True
        return True

    async def rollback(index: int) -> None:
        rollbacks.append(index)

    async def stream_attempt(_: ReplyDispatch) -> AsyncIterator[str]:
        yield f"{opening} {tail}"

    async def run() -> list[EgressEvent]:
        return await _collect(
            EgressHoldbackGate(
                dispatch=base_dispatch,
                refresh=refresh,
                check_runtime=check_runtime,
                stream_attempt=stream_attempt,
                deadline=asyncio.get_running_loop().time() + 2,
                confirm_release=confirm,
                rollback_release=rollback,
            ).run()
        )

    events = asyncio.run(run())
    assert rollbacks == [0]
    segments = [event for event in events if isinstance(event, ReleaseSegment)]
    assert len(segments) == 1
    assert segments[0].text == f"{opening} {tail}"
    assert segments[0].is_final is True
    assert segments[0].safety_action is True
    [complete] = [event for event in events if isinstance(event, ReleaseComplete)]
    assert complete.safety_action is True
    assert not complete.truncated


@pytest.mark.parametrize("mode", ["whole", "prefix_g2"])
def test_natural_voice_groups_never_speculate_on_an_isolated_interjection(
    mode: Literal["whole", "prefix_g2"],
) -> None:
    from therapy.integrations.pipecat.pipeline import ElevenLabsStreamBoundary

    parts = ["Oh.", " That sounds like a very long day.", " Where would you like to begin?"]

    async def qualify(_draft: ReplyDraft) -> bool:
        return True

    dispatch = ReplyDispatch(
        _ctx(), ReplyPolicyOverride(policy_revision="rev-1", egress_gate_mode=mode, allow_speculative_tts=True),
        (WorkerPolicy(qualify_reply=qualify, qualify_reply_prefix=qualify),),
    )
    spoken: list[str] = []

    async def synthesize(request: SpeculativeTTSRequest) -> bytes:
        spoken.append(request.text)
        return b"audio"

    async def stream(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        for part in parts:
            yield part
            await asyncio.sleep(0)

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch, stream_attempt=stream, refresh=lambda: dispatch, check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize, tts_is_zdr_or_local=True,
            speech_boundary=ElevenLabsStreamBoundary, deadline=asyncio.get_running_loop().time() + 5,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    released = [e.text for e in events if isinstance(e, ReleaseSegment)]
    assert released == ["".join(parts)]
    assert all(t == "".join(parts) for t in spoken)


@pytest.mark.parametrize(
    ("text", "expected_s1", "expected_remainder"),
    [
        ("Hola Sra. García, ¿cómo estás?", "Hola Sra. García, ¿cómo estás?", ""),
        ("Buenos días Dr. López. ¿Cómo sigues?", "Buenos días Dr. López.", " ¿Cómo sigues?"),
        ("Hello Mrs. Smith, how are you?", "Hello Mrs. Smith, how are you?", ""),
        ("Olá Dra. Silva. Tudo bem?", "Olá Dra. Silva.", " Tudo bem?"),
        ("Gracias Ud. por venir.", "Gracias Ud. por venir.", ""),
        ("Hola Sr. Pérez, ¿todo bien?", "Hola Sr. Pérez, ¿todo bien?", ""),
        ("Hola Srta. Ruiz. ¿Cómo estás?", "Hola Srta. Ruiz.", " ¿Cómo estás?"),
        ("Gracias Uds. por esperar.", "Gracias Uds. por esperar.", ""),
        ("Hello Mr. Lee. Nice to meet you.", "Hello Mr. Lee.", " Nice to meet you."),
        ("Hello Ms. Chen, how are you?", "Hello Ms. Chen, how are you?", ""),
        ("Hello Prof. Kim. Ready?", "Hello Prof. Kim.", " Ready?"),
        ("Olá Profa. Ana. Como vai?", "Olá Profa. Ana.", " Como vai?"),
        ("Hola Lic. Gómez, gracias.", "Hola Lic. Gómez, gracias.", ""),
        ("Hola Dña. Rosa. ¿Cómo está?", "Hola Dña. Rosa.", " ¿Cómo está?"),
        ("¿Ud. cómo está? Bien.", "¿Ud. cómo está?", " Bien."),
        ("(Dr. López) llamó. Gracias.", "(Dr. López) llamó.", " Gracias."),
    ],
)
def test_clause_accumulator_abbreviation_periods_do_not_split_s1(
    text: str,
    expected_s1: str,
    expected_remainder: str,
) -> None:
    accumulator = egress_gate_mod._ClauseAccumulator(speech_boundary=None)  # pyright: ignore[reportPrivateUsage]
    accumulator.feed(text)
    assert accumulator.pop_first_sentence() == (expected_s1, expected_remainder)


def test_clause_accumulator_abbreviation_streaming_tokens_wait_for_sentence_end() -> None:
    accumulator = egress_gate_mod._ClauseAccumulator(speech_boundary=None)  # pyright: ignore[reportPrivateUsage]
    accumulator.feed("Hola Sra.")
    assert accumulator.pop_first_sentence() is None
    accumulator.feed(" García")
    assert accumulator.pop_first_sentence() is None
    accumulator.feed(", ¿cómo estás?")
    assert accumulator.pop_first_sentence() == ("Hola Sra. García, ¿cómo estás?", "")


@pytest.mark.parametrize(
    ("text", "expected_s1", "expected_remainder"),
    [
        ("Yes. Next sentence.", "Yes.", " Next sentence."),
        ("Sí. Siguiente frase.", "Sí.", " Siguiente frase."),
        ("I hear you. Take a breath.", "I hear you.", " Take a breath."),
    ],
)
def test_clause_accumulator_abbreviation_check_keeps_short_genuine_sentences_splitting(
    text: str,
    expected_s1: str,
    expected_remainder: str,
) -> None:
    accumulator = egress_gate_mod._ClauseAccumulator(speech_boundary=None)  # pyright: ignore[reportPrivateUsage]
    accumulator.feed(text)
    assert accumulator.pop_first_sentence() == (expected_s1, expected_remainder)

    streaming = egress_gate_mod._ClauseAccumulator(speech_boundary=None)  # pyright: ignore[reportPrivateUsage]
    streaming.feed(expected_s1)
    assert streaming.pop_first_sentence() == (expected_s1, "")


@pytest.mark.parametrize(
    "chunks",
    [
        ["Hola Sra. García, ¿cómo estás? Estoy aquí contigo."],
        ["Hola Sra.", " García, ¿cómo estás?", " Estoy aquí contigo."],
    ],
)
def test_prefix_g2_kokoro_path_abbreviation_does_not_split_s1(
    chunks: list[str],
) -> None:
    prefix_seen: list[str] = []
    spec_requests: list[str] = []

    async def qualify_prefix(draft: ReplyDraft) -> bool:
        prefix_seen.append(draft.text)
        return True

    async def qualify_whole(_draft: ReplyDraft) -> bool:
        return True

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        spec_requests.append(req.text)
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
                qualify_reply=qualify_whole,
                qualify_reply_prefix=qualify_prefix,
            ),
        ),
    )

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        for chunk in chunks:
            yield chunk
            await asyncio.sleep(0)

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(language="es"),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            speech_boundary=None,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return await _collect(gate.run())

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert prefix_seen == ["Hola Sra. García, ¿cómo estás?"]
    assert spec_requests[0] == "Hola Sra. García, ¿cómo estás?"
    assert [r.text for r in releases] == [
        "Hola Sra. García, ¿cómo estás?",
        "Estoy aquí contigo.",
    ]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert complete.text == "Hola Sra. García, ¿cómo estás? Estoy aquí contigo."
    assert complete.truncated is False


def test_pipeline_reuses_egress_gate_abbreviation_set() -> None:
    from therapy.integrations.pipecat import pipeline

    assert pipeline._ABBREVIATIONS is egress_gate_mod.SENTENCE_ABBREVIATIONS  # pyright: ignore[reportPrivateUsage]
