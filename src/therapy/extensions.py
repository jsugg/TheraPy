"""Typed hooks for trusted, explicitly configured installation extensions.

Modules named in THERAPY_EXTENSIONS export create_extension() for the server
and optionally create_worker_policy() for a voice worker. Importing a module
and creating either descriptor must be free of startup side effects.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

if TYPE_CHECKING:
    from fastapi import FastAPI

    from therapy.dialogue.styles import ConversationStyle
    from therapy.perception.stt import TranscriptQuality


@dataclass(frozen=True, slots=True)
class ExtensionRouteDescriptor:
    method: str
    path: str
    name: str
    handler: Callable[..., object]
    access: Literal["public", "account", "owner"] = "account"
    lock_exempt: bool = False
    no_touch_session: bool = False
    recent_unlock: bool = False
    broad_traced: bool = True
    mutation_audit: bool = False
    test_only: bool = False


type VoiceTiming = Literal["quick", "normal", "patient", "extra_patient"]
type ReadingComfort = Literal["normal", "spacious"]
type MemorySearchSetting = Literal["off", "on"]


@dataclass(frozen=True, slots=True)
class ExtensionPushType:
    type: str
    protocol: int
    display_check_url: str


@dataclass(frozen=True, slots=True)
class ExtensionAsset:
    url: str
    file: Path
    synchronous_script: bool = False
    required: bool = True


class CaptureEnvelope(TypedDict):
    template_id: str
    schema_version: int
    policy_revision: str
    outcome: str
    timing_ms: int


@dataclass(frozen=True, slots=True)
class CapturePolicy:
    metadata_only: bool = False
    template_id: str = "reply"
    policy_revision: str = ""

    def envelope(self, *, policy_revision: str, outcome: str, timing_ms: int) -> CaptureEnvelope:
        return {
            "template_id": self.template_id,
            "schema_version": 1,
            "policy_revision": policy_revision,
            "outcome": outcome,
            "timing_ms": timing_ms,
        }


type EgressGateMode = Literal["whole", "prefix_g2"]
type TTSUsageDisposition = Literal[
    "delivered", "speculative", "speculative_delivered", "speculative_discarded",
]
type STTUsageDisposition = Literal[
    "delivered", "cancelled", "retried", "discarded", "unknown_billability",
]
type STTUsageSlot = Literal["live_stt", "batch_stt"]


@dataclass(frozen=True, slots=True)
class ReplyPolicyContext:
    account_id: str
    session_id: str
    locale: str
    country: str | None
    style: ConversationStyle
    style_user_set: bool
    user_text: str | None = None
    capture_mode: Literal["manual", "hands_free", "text"] = "text"
    user_turn_id: int | None = None
    generation: str | None = None
    attempt: Literal[1, 2] = field(default=1, kw_only=True)
    continuation_prefix: str | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class CrisisMoment:
    session_id: str
    recorded_at: str
    severity: str
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ReplyPolicyOverride:
    external_contact_clause: str | None = None
    extra_prompt_sections: tuple[str, ...] = ()
    suppress_standard_coaching_register: bool = False
    policy_revision: str = ""
    capture_policy: CapturePolicy = field(default_factory=CapturePolicy)
    allow_opaque_failover: bool = True
    fallback_reply: str | None = None
    safety_action: bool = False
    #: The person is in distress, whether or not this reply is one the policy writes.
    elevated: bool = field(default=False, kw_only=True)
    direct_reply: str | None = field(default=None, kw_only=True)
    requires_draft_qualification: bool = field(default=True, kw_only=True)
    egress_gate_mode: EgressGateMode = field(default="whole", kw_only=True)
    allow_speculative_tts: bool = field(default=False, kw_only=True)
    allow_s1_speculative_tts: bool | None = field(default=None, kw_only=True)
    allow_s2_speculative_tts: bool | None = field(default=None, kw_only=True)
    allow_memory_search: bool = field(default=False, kw_only=True)

    @property
    def effective_s1_speculative_tts(self) -> bool:
        if self.allow_s1_speculative_tts is None:
            return self.allow_speculative_tts
        return self.allow_s1_speculative_tts

    @property
    def effective_s2_speculative_tts(self) -> bool:
        if self.allow_s2_speculative_tts is None:
            return self.allow_speculative_tts
        return self.allow_s2_speculative_tts


type InferencePurpose = Literal["chat", "background"]
type SpeechSlot = Literal["tts", "live_stt", "batch_stt"]
type RetentionPolicy = Literal["local_only", "zero_retention", "zero_retention_cache_approved", "standard"]
type RouteSlot = Literal["chat", "background", "tts", "live_stt", "batch_stt"]
type CredentialSlot = Literal["llm", "tts", "stt"]
type ProviderDenialStatus = Literal[401, 402, 403, 429]


type UnavailableReason = Literal[
    "profile_missing", "profile_unhealthy", "credential_unavailable",
    "route_revoked", "not_admitted", "multiple_routes", "resolver_error",
]


class InferenceRouteUnavailable(RuntimeError):
    def __init__(
        self,
        reason: UnavailableReason,
        *,
        allow_local_fallback: bool = True,
        route_stamp: str | None = None,
    ) -> None:
        self.reason: UnavailableReason = reason
        self.allow_local_fallback = allow_local_fallback
        self.route_stamp = route_stamp
        super().__init__(reason)


class ProviderQuotaOrAuthError(RuntimeError):
    def __init__(self, status: ProviderDenialStatus, *, retry_after_s: float | None = None) -> None:
        self.status: ProviderDenialStatus = status
        self.retry_after_s = retry_after_s
        super().__init__(f"provider_http_{status}")


@dataclass(frozen=True, slots=True)
class LLMRoute:
    provider: Literal["anthropic", "openrouter", "openai_compatible", "ollama"]
    model: str
    api_key: str | None = field(default=None, repr=False)
    credential_ref: str | None = None
    credential_generation: str = ""
    base_url: str | None = None
    model_revision: str | None = None
    retention_policy: RetentionPolicy | None = None
    provider_tag: str | None = None
    provider_name: str | None = None
    allow_opaque_failover: bool = True
    thinking_mode: Literal["default", "off", "adaptive"] = "default"
    max_tokens: int | None = None
    route_id: str = ""
    route_revision: str = ""
    route_stamp: str = ""
    fallback_base_url: str | None = field(default=None, kw_only=True)
    validated_server_model: str | None = field(default=None, kw_only=True)
    validated_server_origins: tuple[str, ...] | None = field(default=None, kw_only=True)
    credential_pool: bool = field(default=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class LLMUsageReport:
    """Token counts as reported by the provider, including its cache counting rules."""

    account_id: str
    purpose: InferencePurpose
    provider: str
    model: str
    credential_ref: str | None = None
    route_id: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    reported_cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class TTSRoute:
    provider: Literal["kokoro", "elevenlabs"]
    api_key: str | None = field(default=None, repr=False)
    credential_ref: str | None = None
    credential_generation: str = ""
    model: str | None = None
    voices: Mapping[str, str] | None = None
    retention_policy: RetentionPolicy | None = None
    zero_retention_params: Mapping[str, str | bool] | None = None
    allow_local_fallback: bool = True
    route_id: str = ""
    route_revision: str = ""
    route_stamp: str = ""
    voice_settings: Mapping[str, Mapping[str, float]] | None = field(default=None, kw_only=True)
    credential_pool: bool = field(default=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class TTSUsageReport:
    """One accepted text-to-speech request, reported when its status line arrives."""

    account_id: str
    attempt_id: str
    provider: str
    model: str
    credential_ref: str
    route_id: str
    route_stamp: str
    characters: int
    provider_cost_units: float | None = None
    provider_request_id: str | None = None
    disposition: TTSUsageDisposition = field(default="delivered", kw_only=True)


@dataclass(frozen=True, slots=True)
class STTRoute:
    provider: Literal["local", "elevenlabs"]
    api_key: str | None = field(default=None, repr=False)
    credential_ref: str | None = None
    credential_generation: str = ""
    model: str | None = None
    retention_policy: RetentionPolicy | None = None
    zero_retention_params: Mapping[str, str | bool] | None = None
    allow_local_fallback: bool = True
    route_id: str = ""
    route_revision: str = ""
    route_stamp: str = ""
    credential_pool: bool = field(default=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class STTUsageReport:
    """One speech-to-text provider attempt, reported when its session closes or fails."""

    account_id: str
    attempt_id: str
    slot: STTUsageSlot
    provider: str
    model: str
    credential_ref: str
    route_id: str
    route_stamp: str
    audio_seconds: float
    disposition: STTUsageDisposition = field(default="delivered", kw_only=True)
    turn_id: str | None = field(default=None, kw_only=True)
    session_id: str | None = field(default=None, kw_only=True)
    redecode: bool = field(default=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class SpeechProviderIdentity:
    slot: SpeechSlot
    endpoint: str | None
    model: str | None
    retention_policy: RetentionPolicy | None
    credential_ref: str | None
    credential_generation: str = ""
    zero_retention_enforced: bool = False


@dataclass(frozen=True, slots=True)
class ProviderIdentity:
    endpoint: str
    resolved_model_revision: str | None
    retention_policy: str | None
    pinned_backend: str | None = None
    gateway_pinned: bool = False
    pinned_provider_name: str | None = None
    credential_ref: str | None = None
    credential_generation: str = ""
    credential_matches: Callable[[bytes], bool] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ReplyDraft:
    context: ReplyPolicyContext
    text: str
    attempt_token: str
    attempt: Literal[1, 2]


@dataclass(frozen=True, slots=True)
class ReplyQualification:
    approved: bool
    replacement: str | None = None
    safety_action: bool = False


@dataclass(frozen=True, slots=True)
class UnheardCapture:
    account_id: str
    session_id: str
    client_turn_id: str
    generation: str
    quality: Literal["low", "empty", "unknown"]
    claim_token: str | None = None
    locale: str = "en"
    capture_mode: Literal["manual", "hands_free"] = "manual"
    transcript_text: str | None = None


@dataclass(frozen=True, slots=True)
class WorkerPolicy:
    reply_policy: Callable[[ReplyPolicyContext], ReplyPolicyOverride | None] | None = None
    qualify_reply: Callable[[ReplyDraft], Awaitable[bool | ReplyQualification]] | None = None
    admit_provider: Callable[[ReplyPolicyContext, ProviderIdentity], bool] | None = None
    before_unheard: Callable[[UnheardCapture], Awaitable[str | None]] | None = None
    background_capture_policy: Callable[[str], CapturePolicy] | None = None
    on_user_turn_committed: Callable[[UserTurnCommit], None] | None = None
    on_capture_onset: Callable[[CaptureOnset], None] | None = None
    on_assistant_turn_committed: Callable[[AssistantTurnCommit], None] | None = field(default=None, kw_only=True)
    resolve_llm: Callable[[str, InferencePurpose], LLMRoute | None] | None = field(default=None, kw_only=True)
    resolve_tts: Callable[[str], TTSRoute | None] | None = field(default=None, kw_only=True)
    resolve_stt: Callable[[str], STTRoute | None] | None = field(default=None, kw_only=True)
    admit_speech_provider: Callable[[str, SpeechProviderIdentity], bool] | None = field(default=None, kw_only=True)
    is_route_current: Callable[[str, RouteSlot, str], bool] | None = field(default=None, kw_only=True)
    is_credential_available: Callable[[CredentialSlot, str, str], bool] | None = field(default=None, kw_only=True)
    report_provider_status: Callable[[CredentialSlot, str, str, int, float | None], None] | None = field(
        default=None, kw_only=True,
    )
    record_llm_usage: Callable[[LLMUsageReport], None] | None = field(default=None, kw_only=True)
    record_tts_usage: Callable[[TTSUsageReport], None] | None = field(default=None, kw_only=True)
    record_stt_usage: Callable[[STTUsageReport], None] | None = field(default=None, kw_only=True)
    abort_draft_prefix: Callable[[ReplyPolicyContext, str], bool] | None = field(default=None, kw_only=True)
    qualify_reply_prefix: (
        Callable[[ReplyDraft], Awaitable[bool | ReplyQualification] | bool | ReplyQualification]
        | None
    ) = field(default=None, kw_only=True)
    recent_crisis_moments: Callable[[str, str], tuple[CrisisMoment, ...]] | None = field(
        default=None, kw_only=True
    )
    advanced_crisis_active: Callable[[str], bool] | None = field(
        default=None, kw_only=True
    )


@dataclass(frozen=True, slots=True)
class SessionTransition:
    installation_id: str | None
    account_id: str
    session_id: str | None = None
    previous_account_id: str | None = None
    previous_session_id: str | None = None


@dataclass(frozen=True, slots=True)
class LifecycleOperation:
    operation_id: str
    kind: Literal["session_delete", "account_erase", "owner_wipe", "transcript_restore"]
    account_id: str
    session_id: str | None = None
    delete_mode: Literal["keep_knowledge", "remove_derived"] | None = None
    source_restore_token: str | None = None
    target_restore_token: str | None = None
    imported_max_turn_id: int | None = None
    imported_voice_ids: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class PresentationReceipt:
    account_id: str
    generation: str
    session_id: str
    answer_turn_id: int
    kind: Literal["text_displayed", "audio_completed"]
    client_session_epoch_id: str
    event_mono_ms: float
    server_received_at_ms: int


@dataclass(frozen=True, slots=True)
class CaptureOnset:
    account_id: str
    generation: str
    session_id: str
    client_turn_id: str
    client_session_epoch_id: str
    onset_mono_ms: float
    server_received_at_ms: int


@dataclass(frozen=True, slots=True)
class UserTurnCommit:
    account_id: str
    generation: str
    session_id: str
    turn_id: int
    stt_quality: TranscriptQuality = "unknown"
    recognizer: str | None = None


@dataclass(frozen=True, slots=True)
class AssistantTurnCommit:
    account_id: str
    generation: str
    session_id: str
    turn_id: int
    safety_action: bool = False


@dataclass(frozen=True, slots=True)
class Extension(WorkerPolicy):
    routes: tuple[ExtensionRouteDescriptor, ...] = ()
    assets: tuple[ExtensionAsset, ...] = ()
    push_types: tuple[ExtensionPushType, ...] = ()
    start: Callable[[FastAPI], Awaitable[None]] | None = None
    stop: Callable[[FastAPI], Awaitable[None]] | None = None
    personal_device: Callable[[SessionTransition], bool] | None = field(default=None, kw_only=True)
    on_sign_in_switch: Callable[[SessionTransition], None] | None = None
    on_sign_out: Callable[[SessionTransition], None] | None = None
    on_account_removed: Callable[[SessionTransition], None] | None = None
    before_lifecycle: Callable[[LifecycleOperation], None] | None = None
    after_lifecycle: Callable[[LifecycleOperation], None] | None = None
    recover_lifecycle: Callable[[], None] | None = None
    pending_account_erases: Callable[[], frozenset[str]] | None = None
    on_presentation_receipt: Callable[[PresentationReceipt], None] | None = None
    default_preferences: Callable[[str], Mapping[str, object] | None] | None = None
    turn_safety_actions: Callable[[str, str], frozenset[int]] | None = None
    ser_stream_limit: Callable[[Mapping[str, str]], int] | None = field(
        default=None, kw_only=True
    )
    ser_sidecar_entrypoint: Callable[[], str] | None = field(default=None, kw_only=True)
    prepare_drain: Callable[[FastAPI], Awaitable[None]] | None = field(default=None, kw_only=True)
    activate: Callable[[FastAPI], Awaitable[None]] | None = field(default=None, kw_only=True)
    resume_active: Callable[[FastAPI], Awaitable[None]] | None = field(default=None, kw_only=True)
    on_boot_died: Callable[[str], Awaitable[None]] | None = field(default=None, kw_only=True)
    on_evict_account: Callable[[str], Awaitable[None]] | None = field(default=None, kw_only=True)
    is_quiescent: Callable[[], bool] | None = field(default=None, kw_only=True)
    compatibility_manifest: Callable[[], Mapping[str, object]] | None = field(default=None, kw_only=True)

_extensions: tuple[Extension, ...] = ()
_worker_policies: tuple[WorkerPolicy, ...] = ()
_worker_tts_resolvers_cache: (
    tuple[tuple[str, ...], dict[str, Callable[[str], TTSRoute | None] | None]] | None
) = None


def _modules() -> tuple[str, ...]:
    names = os.environ.get("THERAPY_EXTENSIONS", "").split(",")
    return tuple(dict.fromkeys(name.strip() for name in names if name.strip()))


def load_extensions() -> tuple[Extension, ...]:
    """Read main-process descriptors before routes and middleware are frozen."""
    extensions: list[Extension] = []
    for name in _modules():
        factory = import_module(name).create_extension
        extension = factory()
        if not isinstance(extension, Extension):
            raise TypeError(f"{name}.create_extension must return Extension")
        extensions.append(extension)
    return tuple(extensions)


def install_extensions(extensions: tuple[Extension, ...]) -> None:
    global _extensions
    _extensions = extensions


def get_extensions() -> tuple[Extension, ...]:
    return _extensions


def safety_action_turns(account_id: str, session_id: str) -> frozenset[int]:
    return frozenset(
        turn_id
        for extension in get_extensions() if extension.turn_safety_actions is not None
        for turn_id in extension.turn_safety_actions(account_id, session_id)
    )


def recent_crisis_moments(account_id: str, since_iso: str) -> tuple[CrisisMoment, ...]:
    moments: list[CrisisMoment] = []
    for policy in _worker_policies:
        if policy.recent_crisis_moments is not None:
            moments.extend(policy.recent_crisis_moments(account_id, since_iso))
    return tuple(moments)


def has_advanced_crisis_hook() -> bool:
    """Return True when any installed extension implements `advanced_crisis_active`."""
    return any(policy.advanced_crisis_active is not None for policy in _worker_policies)


def advanced_crisis_active(account_id: str) -> bool:
    """Return True when an extension owns Tier 2 crisis detection for `account_id`."""
    return any(
        policy.advanced_crisis_active(account_id)
        for policy in _worker_policies
        if policy.advanced_crisis_active is not None
    )


def load_worker_policy_extensions() -> tuple[WorkerPolicy, ...]:
    """Load only policy descriptors. Never invoke a server factory or startup hook."""
    global _worker_policies
    policies: list[WorkerPolicy] = []
    for name in _modules():
        factory = getattr(import_module(name), "create_worker_policy", None)
        if factory is None:
            continue
        policy = factory()
        if type(policy) is not WorkerPolicy:
            raise TypeError(f"{name}.create_worker_policy must return WorkerPolicy")
        policies.append(policy)
    _worker_policies = tuple(policies)
    return _worker_policies


def worker_policies() -> tuple[WorkerPolicy, ...]:
    return (*_extensions, *_worker_policies)


def _worker_policy_tts_by_module() -> dict[str, Callable[[str], TTSRoute | None] | None]:
    """Map each configured module that defines `create_worker_policy` to its `resolve_tts` hook."""
    global _worker_tts_resolvers_cache
    names = _modules()
    if not names:
        return {}
    if _worker_tts_resolvers_cache is not None and _worker_tts_resolvers_cache[0] == names:
        return _worker_tts_resolvers_cache[1]
    by_module: dict[str, Callable[[str], TTSRoute | None] | None] = {}
    for name in names:
        factory = getattr(import_module(name), "create_worker_policy", None)
        if factory is None:
            continue
        policy = factory()
        if type(policy) is not WorkerPolicy:
            raise TypeError(f"{name}.create_worker_policy must return WorkerPolicy")
        by_module[name] = policy.resolve_tts
    _worker_tts_resolvers_cache = (names, by_module)
    return by_module


def tts_route_resolvers() -> tuple[Callable[[str], TTSRoute | None], ...]:
    """Return the exact TTS resolver set the voice worker evaluates.

    Voice workers load `create_worker_policy()` exclusively from
    `THERAPY_EXTENSIONS`. When `_worker_policies` is populated (voice worker or
    worker-policy test), read `worker_policies()`. In the HTTP server process
    with `THERAPY_EXTENSIONS` configured, read exclusively from
    `create_worker_policy()` so a server-only `Extension.resolve_tts` that the
    voice worker never loads cannot override or collide with worker routes.
    Without `THERAPY_EXTENSIONS` (in-process tests installing `Extension`
    directly), fall back to installed `worker_policies()`.
    """
    if _worker_policies:
        return tuple(
            hook
            for policy in worker_policies()
            if (hook := policy.resolve_tts) is not None
        )
    if _modules():
        return tuple(
            hook
            for hook in _worker_policy_tts_by_module().values()
            if hook is not None
        )
    return tuple(
        hook
        for policy in worker_policies()
        if (hook := policy.resolve_tts) is not None
    )


@asynccontextmanager
async def run_extensions(app: FastAPI) -> AsyncGenerator[None]:
    async with AsyncExitStack() as stack:
        for extension in get_extensions():
            if extension.stop is not None:
                stack.push_async_callback(extension.stop, app)
            if extension.start is not None:
                await extension.start(app)
        yield
