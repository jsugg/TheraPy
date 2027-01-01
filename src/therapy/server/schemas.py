"""Validated HTTP request contracts for the local owner API."""

from datetime import datetime
from typing import Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from therapy.dialogue.profile import clean_name, parse_birthday
from therapy.dialogue.styles import ConversationStyle


class APIRequest(BaseModel):
    """Forbid accidental or model-invented request fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class RenameSessionRequest(APIRequest):
    """Owner-selected session title."""

    title: str = Field(min_length=1, max_length=80)


class SetPinRequest(APIRequest):
    """Owner pin or unpin of a session."""

    pinned: StrictBool


class GraphVersion(APIRequest):
    expected_statement: str | None = Field(default=None, min_length=1)
    expected_last_seen: str | None = Field(default=None, min_length=1)

    @property
    def version(self) -> tuple[str | None, str | None]:
        return self.expected_statement, self.expected_last_seen


class ObservationReview(APIRequest):
    expected_last_seen: str | None = Field(default=None, min_length=1)
    decision: Literal["save", "decline"]
    statement: str = Field(min_length=1)


class TranslationItem(APIRequest):
    kind: Literal["node", "edge"]
    id: int = Field(strict=True, gt=0, le=2**63 - 1)
    statement: str = Field(min_length=1, max_length=4_000)


class MemoryTranslation(APIRequest):
    language: Literal["en", "es", "pt"]
    revision: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    items: list[TranslationItem] = Field(min_length=1, max_length=10)

    @model_validator(mode="after")
    def check_batch(self) -> "MemoryTranslation":
        if len({(item.kind, item.id) for item in self.items}) != len(self.items):
            raise ValueError("Duplicate item")
        if sum(len(item.statement) for item in self.items) > 6_000:
            raise ValueError("Translation batch too large")
        return self


class GraphNodePatch(GraphVersion):
    """Editable node fields."""

    statement: str | None = Field(default=None, min_length=1, max_length=2_000)
    never_initiate: StrictBool | None = None

    @model_validator(mode="after")
    def require_change(self) -> "GraphNodePatch":
        """Require at least one explicit field."""
        if self.statement is None and self.never_initiate is None:
            raise ValueError("at least one editable field is required")
        return self


class GraphEdgePatch(GraphVersion):
    """Editable edge claim fields."""

    statement: str = Field(min_length=1, max_length=2_000)


class BoundaryRequest(APIRequest):
    """Privacy boundary write contract."""

    kind: Literal["never_store", "never_initiate"]
    value: str = Field(min_length=1, max_length=500)
    expected_total: int | None = Field(default=None, ge=0)
    expected_research_documents: int | None = Field(default=None, ge=0)
    expected_research_document_ids: list[int] | None = None
    expected_unverified_research_documents: int | None = Field(default=None, ge=0)
    expected_cleanup: dict[str, int] | None = None
    expected_approval_token: str | None = Field(default=None, max_length=128)


class InsightSnoozeRequest(APIRequest):
    """Bounded pending-insight snooze."""

    days: int = Field(default=7, ge=1, le=365)


class TopicSuppressionRequest(APIRequest):
    """One proactive-outreach topic the owner wants muted."""

    topic: str = Field(min_length=1, max_length=500)


class ResearchBlockCorrection(APIRequest):
    """Owner correction for one stable OCR block anchor."""

    text: str = Field(min_length=1, max_length=20_000)
    expected_text: str | None = None
    expected_document_token: str | None = Field(default=None, min_length=1, max_length=128)


class DeleteAllRequest(APIRequest):
    """Explicit data wipe confirmation."""

    confirmation: Literal["DELETE EVERYTHING"]


class DeleteAccountRequest(APIRequest):
    """Explicit guest account deletion confirmation."""

    confirmation: Literal["DELETE MY ACCOUNT"]


class AcceptanceAgentTurn(APIRequest):
    """Deterministic test-only agent turn."""

    session_id: str | None = Field(default=None, min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=5_000)
    language: Literal["es", "en", "pt"] = "en"
    finalize: StrictBool = False


class TurnRequest(APIRequest):
    """One production text turn: a message in, the whole reply out.

    ``client_turn_id`` is the caller's own id for this submission; a retry that
    reuses it replays the first reply instead of speaking twice.
    """

    session_id: str | None = Field(default=None, min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=5_000)
    language: Literal["es", "en", "pt"] | None = None
    client_turn_id: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9:_-]+$"
    )
    display_receipts: StrictBool = False


class TurnDisplayReceipt(APIRequest):
    session_id: str = Field(min_length=1, max_length=64)
    answer_id: int = Field(strict=True, gt=0, le=2**63 - 1)
    owner_generation: str = Field(min_length=1, max_length=64)
    display_token: str = Field(pattern=r"^http:[0-9a-f]{32}$")


class AcceptanceOutreachRun(APIRequest):
    """Deterministic test-only invocation of the persistent delivery boundary."""

    channel: Literal["push", "greeting", "check_in", "digest"]
    due_at: datetime
    now: datetime
    idempotency_key: str = Field(
        min_length=1, max_length=300, pattern=r"^[A-Za-z0-9:_-]+$"
    )
    topic: str | None = Field(default=None, max_length=500)

    @field_validator("due_at", "now")
    @classmethod
    def require_aware_datetime(cls, value: datetime) -> datetime:
        """Reject local-time ambiguity at the scheduler test boundary."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("datetime must include a UTC offset")
        return value


class PushSubscriptionRequest(APIRequest):
    """Browser push subscription; endpoint and keys stay owner-local."""

    endpoint: str = Field(min_length=1, max_length=4_096)
    p256dh: str = Field(min_length=1, max_length=512)
    auth: str = Field(min_length=1, max_length=512)

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        """Accept only encrypted web-push endpoints."""
        if not value.startswith("https://"):
            raise ValueError("push endpoint must use https")
        return value


class PushTestRequest(APIRequest):
    """Target one active browser subscription by its SHA-256 endpoint id."""

    subscription_id: str = Field(pattern=r"^[a-f0-9]{64}$")


class ProactivityChannelPatch(APIRequest):
    """Owner-controlled channel settings."""

    enabled: StrictBool
    timezone: str = Field(min_length=1, max_length=100)
    quiet_start: str = Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    quiet_end: str = Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    schedule_time: str = Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    schedule_day: int = Field(default=6, ge=0, le=6)
    frequency: Literal["daily", "weekly"] = "weekly"
    topic: str | None = Field(default=None, max_length=500)


class ConversationStylePut(APIRequest):
    style: ConversationStyle


class CrisisCountryPatch(APIRequest):
    country: str | None = Field(pattern=r"^[A-Z]{2}$")


class TimezoneReport(APIRequest):
    """What the browser says the clock is, and what to do about it.

    `action` distinguishes the three moments in the manual-override rule:
    `detect` is the silent launch report, `accept` and `decline` are answers
    to the one prompt a manually-set zone is allowed to raise.

    The pattern bounds the field to something IANA-shaped before it reaches
    `ZoneInfo`; the zone itself is still validated there, since a well-shaped
    string is not necessarily a real zone.
    """

    timezone: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z][A-Za-z0-9+_\-]*(?:/[A-Za-z0-9+_\-]+)*$",
    )
    action: Literal["detect", "accept", "decline"] = "detect"


class ProfilePatch(APIRequest):
    """The answers being saved; an absent one keeps what it had."""

    name: str | None = None
    birthday: str | None = None
    celebrate: StrictBool | None = None

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str | None) -> str | None:
        return None if value is None else clean_name(value)

    @field_validator("birthday")
    @classmethod
    def _possible_birthday(cls, value: str | None) -> str | None:
        return None if value is None else parse_birthday(value).isoformat()


PUSH_LIFECYCLE_OUTCOMES: Final[frozenset[str]] = frozenset(
    {
        "received",
        "shown",
        "clicked",
        "refreshed",
        "deactivated",
        "auto_healed",
        "auto_heal_failed",
        "permission_default",
        "permission_denied",
        "granted_no_sub",
        "foreign_key",
    }
)
_PUSH_ONLY_OUTCOMES: Final[frozenset[str]] = frozenset(
    {
        "auto_healed",
        "auto_heal_failed",
        "permission_default",
        "permission_denied",
        "granted_no_sub",
        "foreign_key",
    }
)


class ClientTelemetryEvent(APIRequest):
    """One strict first-party browser event.

    Names/enums are finite; numbers are finite and range-bound; free text,
    URLs, IDs, stacks, SDP, and media/device data are unrepresentable.
    Strict mode: lax coercions (numeric strings, booleans as numbers,
    integral floats as ints) are rejected at this untrusted boundary
    """

    model_config = ConfigDict(strict=True)

    name: Literal[
        "media_permission",
        "signaling_state",
        "ice_state",
        "data_channel_state",
        "peer_state",
        "transcript_echo_timeout",
        "playback_failure",
        "disconnect",
        "webrtc_sample",
        "sw_lifecycle",
        "shell_fetch",
        "cache_fallback",
        "cache_recovery",
        "push_lifecycle",
        "transport_state",
        "transport_probe",
        "audio_turn_undelivered",
        "client_ttfa",
        "audio_capture_graph",
        "audio_capture_backend",
        "audio_capture_dropout",
        "voice_turn_check",
    ]
    outcome: Literal[
        "success",
        "error",
        "timeout",
        "fallback",
        "recovered",
        "denied",
        "granted",
        "received",
        "shown",
        "clicked",
        "connected",
        "disconnected",
        "failed",
        "installed",
        "activated",
        "refreshed",
        "deactivated",
        "auto_healed",
        "auto_heal_failed",
        "permission_default",
        "permission_denied",
        "granted_no_sub",
        "foreign_key",
        "offline",
        "connecting",
        "degraded",
        "healthy",
        # A turn that never became a recording, as distinct from one recorded
        # and undeliverable. The client sends it from the capture path; without
        # it here the event is refused at the boundary.
        "not_recorded",
    ] = "success"
    duration_ms: float | None = Field(
        default=None, ge=0, le=600_000, allow_inf_nan=False
    )
    rtt_ms: float | None = Field(default=None, ge=0, le=60_000, allow_inf_nan=False)
    jitter_ms: float | None = Field(default=None, ge=0, le=10_000, allow_inf_nan=False)
    packet_loss_ratio: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    bitrate_kbps: float | None = Field(
        default=None, ge=0, le=1_000_000, allow_inf_nan=False
    )
    bytes_delta: int | None = Field(default=None, ge=0, le=10_000_000_000)
    concealed_samples: int | None = Field(default=None, ge=0, le=1_000_000_000)
    candidate_type: Literal["relay", "host", "srflx"] | None = None
    ice_state: (
        Literal[
            "new",
            "checking",
            "connected",
            "completed",
            "disconnected",
            "failed",
            "closed",
            "other",
        ]
        | None
    ) = None
    dtls_state: (
        Literal["new", "connecting", "connected", "closed", "failed", "none", "other"]
        | None
    ) = None
    sctp_state: Literal["connecting", "connected", "closed", "none", "other"] | None = (
        None
    )
    data_channel_state: (
        Literal["connecting", "open", "closing", "closed", "none", "other"] | None
    ) = None
    local_candidate_type: (
        Literal["host", "srflx", "prflx", "relay", "none", "other"] | None
    ) = None
    relay_protocol: Literal["udp", "tcp", "tls", "none", "other"] | None = None
    dropped_events: int = Field(default=0, ge=0, le=10_000)
    capture_producer: Literal["native-marked", "render"] | None = None
    capture_reason: (
        Literal[
            "pinned",
            "missing_mstp",
            "missing_generator",
            "missing_audio_data",
            "missing_worker",
            "missing_worklet",
            "construction_failed",
            "worklet_unavailable",
            "attach_failed",
            "resume_failed",
            "startup_timeout",
            "worker_failed",
            "producer_fault",
        ]
        | None
    ) = None
    capture_ua_ch: Literal["present", "missing"] | None = None
    track_rate_hz: int | None = Field(default=None, ge=8000, le=192000)
    context_rate_hz: int | None = Field(default=None, ge=8000, le=192000)

    dropout_count: int | None = Field(default=None, ge=1, le=10_000)
    provenance: Literal[
        "model", "legacy", "timeout", "offline", "abort", "unavailable", "error", "circuit_open"
    ] | None = None

    @model_validator(mode="after")
    def require_turn_check_provenance(self) -> "ClientTelemetryEvent":
        if (self.name == "voice_turn_check") != (self.provenance is not None):
            raise ValueError("provenance belongs to voice_turn_check")
        return self

    @model_validator(mode="after")
    def require_capture_dropout_count(self) -> "ClientTelemetryEvent":
        if self.name == "audio_capture_dropout":
            if self.dropout_count is None or self.outcome != "success":
                raise ValueError("audio_capture_dropout requires a successful sample and count")
        elif self.dropout_count is not None:
            raise ValueError("dropout_count is reserved for audio_capture_dropout")
        return self

    @model_validator(mode="after")
    def require_push_lifecycle_outcome(self) -> "ClientTelemetryEvent":
        """Keep push_lifecycle outcomes bounded to its explicit vocabulary."""
        if self.name == "push_lifecycle":
            if self.outcome not in PUSH_LIFECYCLE_OUTCOMES:
                raise ValueError("push_lifecycle outcome is not in the allowlist")
        elif self.outcome in _PUSH_ONLY_OUTCOMES:
            raise ValueError("push diagnostic outcome is reserved for push_lifecycle")
        return self

    @model_validator(mode="after")
    def require_complete_transport_probe(self) -> "ClientTelemetryEvent":
        """Keep the probe outcome and dimensions closed as one atomic sample."""
        if self.name != "transport_probe":
            if self.outcome == "healthy":
                raise ValueError("healthy is reserved for transport probes")
            return self
        if self.outcome not in ("healthy", "failed"):
            raise ValueError("transport probe outcome must be healthy or failed")
        if any(
            value is None
            for value in (
                self.ice_state,
                self.dtls_state,
                self.sctp_state,
                self.data_channel_state,
                self.local_candidate_type,
                self.relay_protocol,
            )
        ):
            raise ValueError("transport probe dimensions are required")
        return self


class ClientTelemetryBatch(APIRequest):
    """Bounded batch: schema v1, at most 20 events."""

    model_config = ConfigDict(strict=True)

    schema_version: Literal[1]
    events: list[ClientTelemetryEvent] = Field(min_length=1, max_length=20)

    @field_validator("schema_version", mode="before")
    @classmethod
    def reject_boolean_version(cls, value: object) -> object:
        """`Literal[1]` admits `True` (bool subclasses int) even in strict mode."""
        if isinstance(value, bool):
            raise ValueError("schema_version must be the integer 1")
        return value


class VoiceSegmentFinalizeRequest(APIRequest):
    """Finalize staged segments `0..total_segments-1` into one stitched voice turn."""

    total_segments: int = Field(strict=True, ge=1, le=60)
    segment_sha256s: list[str] = Field(min_length=1, max_length=60)
    stitched_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    turn_id: str | None = Field(default=None, min_length=1, max_length=256)
    persona: str | None = Field(default=None, min_length=1, max_length=64)
    capture_mode: Literal["manual", "hands_free"] | None = "manual"
    existing: StrictBool = False
    client_session_epoch_id: str | None = Field(default=None, min_length=1, max_length=128)
    onset_mono_ms: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def validate_segments(self) -> "VoiceSegmentFinalizeRequest":
        if len(self.segment_sha256s) != self.total_segments:
            raise ValueError("segment_sha256s count must equal total_segments")
        for digest in self.segment_sha256s:
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("segment_sha256s must contain lowercase hex sha256 digests")
        return self
