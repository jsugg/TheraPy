# pyright: reportPrivateUsage=false
"""Unit tests for Wave 2c dual-path TTS tail coalescing kill-switch and egress gate Path 2."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Literal

import pytest

from therapy import extensions
from therapy.dialogue.dispatch import ReplyDispatch, resolve_reply_dispatch
from therapy.dialogue.egress_gate import (
    DiscardSpeculative,
    EgressEvent,
    EgressHoldbackGate,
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
from therapy.speech.chunking import (
    MIN_TAIL_CHARS,
    TTS_TAIL_COALESCE_ENV,
    tts_tail_coalesce_enabled,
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
        locale="pt",
        country="BR",
        style="standard",
        style_user_set=False,
        user_text="Essa semana foi bem corrida.",
        capture_mode="manual",
        attempt=attempt,
        continuation_prefix=continuation_prefix,
    )


def _runtime(policy_revision: str = "rev-1") -> GateRuntimeState:
    return GateRuntimeState(
        voice="KHmfNHtEjHhLK9eER20w",
        language="pt",
        route_stamp="route-el-1",
        policy_revision=policy_revision,
        claim_valid=True,
        route_valid=True,
    )


def _make_policy(
    *,
    policy_revision: Callable[[], str] | str = "rev-1",
    abort_draft_prefix: Callable[[ReplyPolicyContext, str], bool] | None = None,
    qualify_reply: Callable[[ReplyDraft], object] | None = None,
) -> WorkerPolicy:
    async def _default_qualify(_draft: ReplyDraft) -> ReplyQualification:
        return ReplyQualification(True)

    def _reply_policy(_ctx: ReplyPolicyContext) -> ReplyPolicyOverride:
        rev = policy_revision() if callable(policy_revision) else policy_revision
        return ReplyPolicyOverride(
            policy_revision=rev,
            egress_gate_mode="prefix_g2",
            allow_s1_speculative_tts=False,
            allow_s2_speculative_tts=True,
            requires_draft_qualification=True,
        )

    return WorkerPolicy(
        reply_policy=_reply_policy,
        qualify_reply=qualify_reply or _default_qualify,  # type: ignore[arg-type]
        qualify_reply_prefix=lambda _draft: True,
        abort_draft_prefix=abort_draft_prefix or (lambda _ctx, _text: False),
    )


def _resolve_prefix_g2(
    monkeypatch: pytest.MonkeyPatch,
    *,
    policy: WorkerPolicy | None = None,
    policy_revision: str = "rev-1",
    attempt: Literal[1, 2] = 1,
    continuation_prefix: str | None = None,
    abort_draft_prefix: Callable[[ReplyPolicyContext, str], bool] | None = None,
    qualify_reply: Callable[[ReplyDraft], object] | None = None,
) -> ReplyDispatch:
    active_policy = policy or _make_policy(
        policy_revision=policy_revision,
        abort_draft_prefix=abort_draft_prefix,
        qualify_reply=qualify_reply,
    )
    monkeypatch.setattr(extensions, "worker_policies", lambda: (active_policy,))
    dispatch = resolve_reply_dispatch(
        _ctx(attempt=attempt, continuation_prefix=continuation_prefix)
    )
    assert dispatch is not None
    return dispatch


def test_tts_tail_coalesce_env_defaults_off_and_fails_closed() -> None:
    assert TTS_TAIL_COALESCE_ENV == "THERAPY_TTS_TAIL_COALESCE"
    assert tts_tail_coalesce_enabled({}) is False
    for raw in ("", "0", "false", "FALSE", "off", "no", "maybe", "2"):
        assert tts_tail_coalesce_enabled({TTS_TAIL_COALESCE_ENV: raw}) is False
    for raw in ("1", "true", "TRUE", "yes", "on", "  On  "):
        assert tts_tail_coalesce_enabled({TTS_TAIL_COALESCE_ENV: raw}) is True


def test_prefix_g2_orphan_tail_coalesces_when_enabled_and_preserves_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When THERAPY_TTS_TAIL_COALESCE=1 and 0 < len(tail_remainder) < MIN_TAIL_CHARS,
    egress_gate discards speculative S2 before confirming S2 release, rechecks policy,
    and yields ONE coalesced tail_text segment (segment_index=1, pcm=None, is_final=True)."""
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Eu entendo como essa semana foi pesada para voce em tantos momentos."
    s2 = "Quando a gente acumula esse cansaco por dias seguidos, qualquer pequena cobranca parece grande demais."
    s3 = "O que mais pesou hoje?"  # 22 chars < MIN_TAIL_CHARS (100)
    assert 0 < len(s3) < MIN_TAIL_CHARS

    spec_requests: list[SpeculativeTTSRequest] = []
    dispositions: list[tuple[str, str]] = []
    confirmed_segments: list[tuple[str, int]] = []
    regen_called = False

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        assert not hasattr(req, "next_text")
        spec_requests.append(req)
        return b"pcm:" + req.text.encode()

    async def on_disposition(binding: SpeculativeBinding, status: str) -> None:
        dispositions.append((binding.attempt_id, status))

    async def confirm_release(text: str, seg_index: int) -> bool:
        confirmed_segments.append((text, seg_index))
        return True

    async def generate_tail(_dispatch: ReplyDispatch) -> str:
        nonlocal regen_called
        regen_called = True
        return "Regenerated tail."

    dispatch = _resolve_prefix_g2(monkeypatch)

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield s1 + " "
        yield s2 + " "
        yield s3

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            confirm_release=confirm_release,
            on_speculative_disposition=on_disposition,
            generate_tail=generate_tail,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return [event async for event in gate.run()]

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    discards = [e for e in events if isinstance(e, DiscardSpeculative)]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]

    assert [req.text for req in spec_requests] == [s2]
    assert len(discards) == 1
    assert discards[0].reason == "orphan_tail_coalesced"
    assert len(dispositions) == 1
    assert dispositions[0][1] == "speculative_discarded"

    assert len(releases) == 2
    assert releases[0].segment_index == 0
    assert releases[0].text == s1
    assert releases[1].segment_index == 1
    assert releases[1].text == f"{s2} {s3}"
    assert releases[1].pcm is None
    assert releases[1].is_final is True
    assert releases[1].previous_text == s1

    assert confirmed_segments == [(s1, 0), (f"{s2} {s3}", 1)]
    assert complete.text == f"{s1} {s2} {s3}"
    assert complete.truncated is False
    assert regen_called is False


def test_prefix_g2_orphan_tail_preserved_when_flag_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With THERAPY_TTS_TAIL_COALESCE=0 (default), existing 3-segment speculative S2 behavior is untouched."""
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "0")

    s1 = "Eu entendo como essa semana foi pesada para voce em tantos momentos."
    s2 = "Quando a gente acumula esse cansaco por dias seguidos, qualquer pequena cobranca parece grande demais."
    s3 = "O que mais pesou hoje?"

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        return b"pcm:" + req.text.encode()

    dispatch = _resolve_prefix_g2(monkeypatch)

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield s1 + " "
        yield s2 + " "
        yield s3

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
        return [event async for event in gate.run()]

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert [r.text for r in releases] == [s1, s2, s3]
    assert releases[1].pcm == b"pcm:" + s2.encode()
    assert releases[2].pcm is None


def test_prefix_g2_substantial_remainder_and_empty_remainder_preserve_care_s2_speculation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Care #63 speculative S2 PCM MUST remain delivered when remainder is empty or >= MIN_TAIL_CHARS."""
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Eu entendo como essa semana foi pesada para voce em tantos momentos."
    s2 = "Quando a gente acumula esse cansaco por dias seguidos, tudo fica mais denso."
    s3_long = (
        "Se fizer sentido para voce agora, podemos olhar com calma para qual parte dessa rotina "
        "mais drenou a sua energia hoje e escolher um passo bem pequeno."
    )
    assert len(s3_long) >= MIN_TAIL_CHARS

    async def run_case(third: str | None) -> list[EgressEvent]:
        dispositions: list[str] = []

        async def synthesize(req: SpeculativeTTSRequest) -> bytes:
            return b"pcm:" + req.text.encode()

        async def on_disposition(_binding: SpeculativeBinding, status: str) -> None:
            dispositions.append(status)

        dispatch = _resolve_prefix_g2(monkeypatch)

        async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
            yield s1 + " "
            yield s2 + (" " + third if third else "")

        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            on_speculative_disposition=on_disposition,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        events = [event async for event in gate.run()]
        assert dispositions == ["speculative_delivered"]
        return events

    events_long = asyncio.run(run_case(s3_long))
    rel_long = [e for e in events_long if isinstance(e, ReleaseSegment)]
    assert [r.text for r in rel_long] == [s1, s2, s3_long]
    assert rel_long[1].pcm == b"pcm:" + s2.encode()
    assert rel_long[1].disposition == "speculative_delivered"
    assert rel_long[2].pcm is None
    assert not any(isinstance(e, DiscardSpeculative) for e in events_long)

    events_empty = asyncio.run(run_case(None))
    rel_empty = [e for e in events_empty if isinstance(e, ReleaseSegment)]
    assert [r.text for r in rel_empty] == [s1, s2]
    assert rel_empty[1].pcm == b"pcm:" + s2.encode()
    assert rel_empty[1].is_final is True
    assert not any(isinstance(e, DiscardSpeculative) for e in events_empty)


def test_prefix_g2_orphan_discard_followed_by_lexical_abort_does_not_double_discard_and_regenerates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If lexical abort fires on the post-discard recheck, S2 must be discarded ONCE (never twice)
    and _run_tail_regeneration must run cleanly."""
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Eu entendo como essa semana foi pesada para voce em tantos momentos."
    s2 = "Quando a gente acumula esse cansaco por dias seguidos, tudo fica mais denso."
    s3 = "O que mais pesou?"

    dispositions: list[str] = []
    regen_called = False

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        return b"pcm:" + req.text.encode()

    async def on_disposition(_binding: SpeculativeBinding, status: str) -> None:
        dispositions.append(status)

    def abort_prefix(_ctx: ReplyPolicyContext, text: str) -> bool:
        return text == f"{s2} {s3}"

    policy = _make_policy(abort_draft_prefix=abort_prefix)
    dispatch = _resolve_prefix_g2(monkeypatch, policy=policy)

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield s1 + " "
        yield s2 + " "
        yield s3

    async def generate_tail(_dispatch: ReplyDispatch) -> str:
        nonlocal regen_called
        regen_called = True
        return "Vamos olhar para isso no seu ritmo, com calma."

    def refresh(
        attempt: Literal[1, 2] = 1,
        *,
        continuation_prefix: str | None = None,
    ) -> ReplyDispatch:
        return _resolve_prefix_g2(
            monkeypatch,
            policy=policy,
            attempt=attempt,
            continuation_prefix=continuation_prefix,
        )

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=refresh,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            on_speculative_disposition=on_disposition,
            generate_tail=generate_tail,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return [event async for event in gate.run()]

    events = asyncio.run(run())
    discards = [e for e in events if isinstance(e, DiscardSpeculative)]
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    assert len(discards) == 1
    assert discards[0].reason == "orphan_tail_coalesced"
    assert dispositions == ["speculative_discarded"]
    assert regen_called is True
    assert releases[-1].attempt == 2
    assert releases[-1].text == "Vamos olhar para isso no seu ritmo, com calma."


def test_prefix_g2_orphan_discard_detects_policy_drift_and_truncates_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If policy revision changes right during the post-discard stability check,
    the gate must truncate cleanly at S1 without releasing coalesced tail_text."""
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Eu entendo como essa semana foi pesada para voce em tantos momentos."
    s2 = "Quando a gente acumula esse cansaco por dias seguidos, tudo fica mais denso."
    s3 = "O que mais pesou?"

    drifted = False

    def check_runtime() -> GateRuntimeState:
        return _runtime("rev-2" if drifted else "rev-1")

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        return b"pcm:" + req.text.encode()

    async def on_disposition(_binding: SpeculativeBinding, status: str) -> None:
        nonlocal drifted
        if status == "speculative_discarded":
            drifted = True

    policy = _make_policy(policy_revision=lambda: "rev-2" if drifted else "rev-1")
    base_dispatch = _resolve_prefix_g2(monkeypatch, policy=policy)

    def refresh() -> ReplyDispatch:
        return _resolve_prefix_g2(monkeypatch, policy=policy)

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield s1 + " "
        yield s2 + " "
        yield s3

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=base_dispatch,
            stream_attempt=stream_attempt,
            refresh=refresh,
            check_runtime=check_runtime,
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            on_speculative_disposition=on_disposition,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return [event async for event in gate.run()]

    events = asyncio.run(run())
    discards = [e for e in events if isinstance(e, DiscardSpeculative)]
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]
    assert len(discards) == 1
    assert discards[0].reason == "orphan_tail_coalesced"
    assert [r.text for r in releases] == [s1]
    assert complete.truncated is True
    assert complete.reason == "policy_changed"
    assert complete.text == s1


def test_prefix_g2_orphan_coalescing_does_not_bypass_pinned_language_enforcement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces Sol P1-3: a 164-char Portuguese S2 followed by a 69-char English S3
    must NOT coalesce and bypass per-segment pinned-language enforcement; the English
    ending must still be rejected and truncated cleanly at S2."""
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Eu entendo como essa semana foi pesada para voce em tantos momentos."
    s2 = (
        "Quando voce acumula esse cansaco por dias seguidos no trabalho, a cabeca continua "
        "rodando sem parar e qualquer pequena cobranca no fim da tarde ja parece pesada."
    )  # 164 chars PT
    s3 = "Let me know if you want to explore this further in our next session."  # 68 chars EN (< 100)
    assert 150 <= len(s2) <= 175
    assert 60 <= len(s3) < MIN_TAIL_CHARS

    from therapy.dialogue.language_choice import SUPPORTED_LANGUAGES, label_language

    confirmed: list[tuple[str, int, bool]] = []

    async def confirm_release(text: str, seg_index: int) -> bool:
        actual = label_language(text, fallback="pt")
        ok = actual in SUPPORTED_LANGUAGES and actual == "pt"
        confirmed.append((text, seg_index, ok))
        return ok

    async def synthesize(req: SpeculativeTTSRequest) -> bytes:
        return b"pcm:" + req.text.encode()

    dispatch = _resolve_prefix_g2(monkeypatch)

    async def stream_attempt(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        yield s1 + " "
        yield s2 + " "
        yield s3

    async def run() -> list[EgressEvent]:
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=lambda: dispatch,
            check_runtime=lambda: _runtime(),
            synthesize_speculative=synthesize,
            tts_is_zdr_or_local=True,
            confirm_release=confirm_release,
            deadline=asyncio.get_running_loop().time() + 5.0,
        )
        return [event async for event in gate.run()]

    events = asyncio.run(run())
    releases = [e for e in events if isinstance(e, ReleaseSegment)]
    [complete] = [e for e in events if isinstance(e, ReleaseComplete)]

    # English ending must NEVER be released; reply truncates cleanly at PT S2!
    assert [r.text for r in releases] == [s1, s2]
    assert all("Let me know" not in r.text for r in releases)
    assert complete.truncated is True
    assert complete.reason == "policy_changed"
    assert complete.text == f"{s1} {s2}"
    assert confirmed[-1] == (s3, 2, False)

