"""Logical instrument manifest with bounded attribute sets.

Frozen declarations only — real instruments are created from this manifest
by `telemetry.py` when broad OTel is enabled. Freezing names/attributes here
lets tests catch accidental renames and cardinality growth before they ship
Their final names are frozen here before use.

Every attribute set is finite and documented; labels never carry IDs, model
names under dynamic routing, timestamps, URLs, content, exception bodies, or
concrete paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from therapy.observability.model import (
    Component,
    Destination,
    InteractionOperation,
    LanguageGroup,
    Modality,
    Outcome,
    Provider,
    WorkloadClass,
)
from therapy.observability.routing import BROAD_SCOPES


class InstrumentKind(StrEnum):
    COUNTER = "counter"
    HISTOGRAM = "histogram"
    GAUGE = "gauge"


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    name: str
    kind: InstrumentKind
    unit: str
    #: Attribute name -> complete allowed values. Every label is closed-world;
    #: callers cannot create a new series merely by matching a string shape.
    attributes: dict[str, tuple[str, ...]] = field(default_factory=lambda: {})
    #: Explicit histogram bucket boundaries, in this instrument's own unit.
    #:
    #: Required for every histogram, and the reason is that the SDK default is
    #: actively wrong for all of them. With no boundaries OTel uses
    #: `[0, 5, 10, 25, 50, 75, 100, 250, 500, 750, 1000, 2500, 5000, 7500,
    #: 10000]`, interpreted in whatever unit the instrument declares -- so for a
    #: histogram in SECONDS the first boundary is 5 s and every healthy reply,
    #: turn and request falls into a single bucket. `histogram_quantile` then
    #: interpolates inside that bucket and reports a number that is arithmetic
    #: on one edge rather than a measurement. A p95 computed that way is not
    #: merely imprecise, it is unrelated to the data. The same ladder is just as
    #: wrong at the other end: a ratio bounded by 1 never leaves its first
    #: bucket, and a payload size in bytes never leaves its last.
    #:
    #: Ignored for counters and gauges, which have no buckets.
    buckets: tuple[float, ...] | None = None


# --------------------------------------------------------------------------
# Bucket ladders.
#
# Shared rather than bespoke per instrument, because the useful question is
# almost never "what is the p95 of this one histogram" but "which stage of the
# turn moved". Comparing two percentiles is only meaningful when both were
# interpolated over the same boundaries, so instruments that get compared to
# each other are deliberately given the same ladder. Bespoke tuples would make
# every such comparison an artefact of two different bucket layouts.
#
# Every ladder is read in its instrument's declared unit. They are chosen to
# put boundaries where the decisions are -- densest across the range a healthy
# system actually occupies -- and to have a top boundary above the worst value
# seen in the field, since everything past the last boundary lands in `+Inf`
# where a percentile can only be reported as "at least this".
# --------------------------------------------------------------------------

#: Work that should complete within a frame or two, where a whole second is
#: already a fault rather than a slow success: storage calls, context stages,
#: executor hops, event-loop lag. Dense below 100 ms, and it keeps a tail out
#: to 10 s so a stall is measured instead of merely being over the edge.
_SECONDS_FAST = (
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)
#: Round-trip and jitter on the peer connection. A separate, tighter ladder
#: than `_SECONDS_FAST` because these two are the only measurements here whose
#: healthy range sits almost entirely under 100 ms; on the fast ladder a good
#: connection and a bad one would share their top two occupied buckets.
_SECONDS_NETWORK = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
#: Anything the owner waits through: time to first audio, an LLM's first
#: token, a synthesis, an outbound request. This is the ladder the product's
#: latency objectives are written against, so its boundaries are placed at the
#: numbers a person would name -- one second, two, five, ten. The 60 s top is
#: well past the worst turn seen in the field (23.5 s), which keeps the slowest
#: real turns inside a measurable bucket rather than in `+Inf`.
_SECONDS_TURN = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    5.0,
    7.5,
    10.0,
    15.0,
    20.0,
    30.0,
    60.0,
)
#: Loading a model off disk into memory. Starts at half a second because
#: nothing here is ever faster, and runs to five minutes because a cold first
#: load on a slow volume genuinely takes minutes and is the case worth seeing.
_SECONDS_MODEL_LOAD = (
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    20.0,
    30.0,
    45.0,
    60.0,
    90.0,
    120.0,
    300.0,
)
#: How long a subscription's payload stays valid at the push service. Measured
#: in seconds but reasoned about in hours and days, hence its own ladder.
_SECONDS_TTL = (60, 300, 900, 3600, 10800, 21600, 43200, 86400, 259200, 604800)
#: Unitless values bounded by 0 and 1: a confidence, a normalised amplitude, a
#: relevance score. Spread evenly, with extra resolution at the top where the
#: difference between "confident" and "certain" is the one that matters.
_RATIO = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
#: Packet loss, which is a ratio whose entire interesting range is the bottom
#: percent of `_RATIO`. On that ladder a flawless call and an unlistenable one
#: would both report their p95 in the first bucket.
_RATIO_LOSS = (0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
#: Processing time over media duration. 1.0 is the boundary between keeping up
#: and falling behind, so it is an explicit edge; the range either side of it
#: is what says whether headroom is comfortable or about to run out.
_REALTIME_FACTOR = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
#: Payload sizes, in bytes, on binary powers from 1 KiB to 256 MiB. The OTel
#: default stops at 10 000, which is under 10 KiB -- so on the default ladder
#: every audio payload this app has ever served fell into `+Inf` together.
_BYTES = (
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
    268435456,
)
#: Item counts of the size a single operation returns: selected context items,
#: retrieved documents, blocks in a page.
_COUNT_SMALL = (1, 2, 5, 10, 25, 50, 100, 250, 500, 1000)
#: Counts that run to millions: characters rendered, pixels scanned, and
#: throughput expressed per second.
_COUNT_LARGE = (
    100,
    1000,
    5000,
    10000,
    50000,
    100000,
    500000,
    1000000,
    5000000,
    50000000,
)
#: Retries of one outbound request. Bounded by the retry policy itself, so the
#: ladder is enumeration rather than estimation and 0 gets a bucket of its own
#: -- the share of requests that needed no retry at all is the point of it.
_COUNT_RETRY = (0, 1, 2, 3, 5, 10)
#: Encoded audio bitrate in kbps. Opus at conversational quality sits between
#: 16 and 64, and the boundaries below that range are what catch a connection
#: quietly degrading its encoder rather than dropping.
_KBPS = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024)


#: The stages a turn's own clock hands its wait to, in the order the turn
#: passes through them. Frozen here and mirrored by `TurnClock` in the Pipecat
#: pipeline, which is their only producer: they are landmarks this app stamps
#: itself, not third-party processor timings recognised by class name, so the
#: intervals partition the wait between end-of-speech and first spoken audio
#: instead of sampling parts of it.
_STAGES = (
    "endpoint",
    "stt",
    "context",
    "persist_user",
    "llm",
    "reply_gate",
    "tts",
    "output",
)
#: Legs of the offer handler, which is the server's half of negotiating and is
#: budgeted separately from a turn. Kept out of `_STAGES` deliberately: a
#: connect leg with a sub-second budget and a turn stage measured in seconds do
#: not belong in one histogram, and merging them would make either the buckets
#: or the label set wrong for one of the two.
#: No `total` member: the request middleware already emits `api.request` with
#: `duration_ms` for every `/api` path, so the handler's own total is observable
#: without a second instrument. What was missing, and is what this adds, is
#: which leg inside it spent the time.
_OFFER_STAGES = (
    "validate",
    "snapshot",
    "negotiate",
)
#: Scopes a broad-plane drop can name. Derived from the routing allowlist so
#: the two cannot drift: any scope outside it is, by definition, the
#: `unknown_scope` reason and must never reach a label as itself.
_BROAD_SCOPE_LABELS = (*sorted(BROAD_SCOPES), "unknown")
_CAPTURE_STATUS = ("journaled", "exported", "incomplete", "failed")
_LLM_RESULT = ("ok", "empty", "truncated", "language_mismatch", "invalid_structured")
_COUNT_BUCKETS = ("0", "1-9", "10-99", "100-999", "1000+")
_OUTCOME_BASIC = ("success", "error", "timeout", "rejected")
_OUTCOMES = tuple(item.value for item in Outcome)
_PROVIDERS = tuple(item.value for item in Provider)
_OPERATIONS = tuple(item.value for item in InteractionOperation) + ("unknown",)
_COMPONENTS = tuple(item.value for item in Component)
_LANGUAGE_GROUPS = tuple(item.value for item in LanguageGroup)
_MODALITIES = tuple(item.value for item in Modality)
_WORKLOAD_CLASSES = tuple(item.value for item in WorkloadClass)
_EXECUTOR_KINDS = ("task", "hop", "final_tail")
_DESTINATIONS = tuple(item.value for item in Destination)
_CLIENT_EVENT_NAMES = (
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
    # Accepted by the schema and sent by the browser since it was added, but
    # missing here, so every one of these was refused by `record_metric` as an
    # undeclared label value and silently uncounted in the two instruments
    # below. The manifest test cannot see it: the call site writes
    # `{"name": event.name}`, not a literal, so there is nothing for it to
    # parse. `test_static.py` now ties the three lists together instead.
    "transport_state",
    "transport_probe",
    "audio_turn_undelivered",
    "client_ttfa",
    "audio_capture_graph",
    "audio_capture_backend",
    "audio_capture_dropout",
    "voice_turn_check",
)
_CLIENT_OUTCOMES = (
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
    "healthy",
    # The three unhealthy transport states, and they were the ones missing.
    # `transport_state` sends `Transport.STATES` verbatim (`ui/transport.js`):
    # offline / connecting / connected / degraded / failed. Only two of those
    # five were declared here, so adding the event's NAME to
    # `_CLIENT_EVENT_NAMES` closed half the hole -- `record_metric` went on
    # dropping the observation on an undeclared *value*, and
    # `therapy_client_events_total` declares no `unknown` to clamp to.
    #
    # Scope, stated precisely because it is narrower than it first looks: the
    # transitions themselves were never lost. `therapy_transport_state_total`
    # declares all five under `state` and has counted them correctly the whole
    # time. What dropped was each of those events' row in the *generic*
    # `therapy_client_events_total`, whose `outcome` dimension is this tuple --
    # so the by-name view of client telemetry showed a transport that only ever
    # connects or fails, never tries and never degrades, while the dedicated
    # counter beside it told the truth. Two instruments disagreeing about the
    # same event is worse than either being wrong alone.
    "offline",
    "connecting",
    "degraded",
    # `audio_turn_undelivered`'s third reason: the turn never became a recording
    # at all. The same half-closed hole as the transport states above -- the
    # name was declared and the value was not, so `record_metric` dropped the
    # row on an undeclared value. It reached here as "success" until 2026-08-10,
    # because the client rewrote what it could not name into the one outcome
    # that means the opposite of what happened.
    "not_recorded",
)
_STORAGE_OPERATIONS = (
    "create_session",
    "ensure_session",
    "end_session",
    "delete_session",
    "reopen_session",
    "commit_session_lease",
    "add_turn",
    "add_emotion_reading",
    "accept_voice_intake",
    "claim_voice_intake",
    "recover_voice_intakes",
    "finish_voice_intake",
    "commit_voice_reply",
    "complete_voice_reply",
    "set_auto_title",
    "ensure_recap",
    "ingest_bytes",
    "reindex",
    "query",
    "unknown",
)
_SOVEREIGNTY_STAGES = (
    "tables",
    "files",
    "json",
    "validate",
    "stage_files",
    "database_clear",
    "activate",
    "refresh_keys",
    "cleanup_staged_files",
    "table_sessions",
    "table_turns",
    "table_nodes",
    "table_edges",
    "table_node_aliases",
    "table_claim_evidence",
    "table_lifecycle_events",
    "table_boundaries",
    "table_privacy_purge_events",
    "table_tombstones",
    "table_distillation_runs",
    "table_observation_inbox",
    "table_pending_insights",
    "table_insight_history",
    "table_semantic_embeddings",
    "table_proactivity_settings",
    "table_proactivity_jobs",
    "table_push_subscriptions",
    "table_in_app_messages",
    "table_digests",
    "table_research_documents",
    "table_research_blocks",
    "table_research_index",
    "table_answer_display_outbox",
    "table_voice_intake",
    "table_voice_reply_publication",
    "table_session_deletions",
    "table_turn_emotion_reading",
    "table_crisis_arcs",
    "proactivity",
    "research",
    "model",
    "sessions_audio",
    "journal",
    "private_files_backups",
    "wal_checkpoint",
    "vacuum",
)

INSTRUMENTS: tuple[InstrumentSpec, ...] = (
    # --- voice/service ---
    InstrumentSpec(
        "therapy_voice_connections_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "outcome": (
                "success",
                "conflict",
                "invalid",
                "no_answer",
                "unavailable",
                "unknown",
            ),
            "reason": ("negotiate", "unknown"),
        },
    ),
    InstrumentSpec("therapy_voice_active_connections", InstrumentKind.GAUGE, "1"),
    InstrumentSpec("therapy_voice_pipeline_active", InstrumentKind.GAUGE, "1"),
    InstrumentSpec(
        "therapy_voice_pipeline_transitions_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "transition": (
                "claim",
                # A pipeline start's own entry in the session lease (C2 §6.2):
                # registered at start, committed once it has started, abandoned
                # when it failed first.
                "register",
                "commit",
                "abandon",
                "owns",
                "release",
                "replace",
                "stop",
                "disconnect",
                "close",
                # A peer parked in the pending slot reaching its live pipeline.
                # Answering an offer stopped starting a pipeline when trickle ICE
                # landed; a background promoter installs it once the transport
                # connects, and it has been emitting this transition undeclared
                # ever since -- so the single most load-bearing step in getting a
                # caller connected was being counted as `unknown`, exactly as the
                # `detached` outcome below was.
                "promote",
                # An offer replacing the peer pending before it, and one held
                # beside a conversation that stays live until it commits.
                "supersede",
                "hold",
                "retire",
                "unknown",
            ),
            "outcome": (
                "success",
                "preemption",
                "mismatch",
                "stale",
                "drain_timeout",
                "startup_failed",
                "cancel_timeout",
                "peer_timeout",
                "peer_error",
                # The pipeline outlived the peer that owned it and was let go of
                # rather than stopped. Emitted since the detached-stop path was
                # written and undeclared the whole time, so every one of them was
                # rewritten to `unknown` on the way out -- the transition was
                # counted, under a name that says nothing about it.
                "detached",
                # The other half of `promote`: a pending peer whose transport
                # never reached `connected` inside the budget, so it was reaped
                # and its slot cleared. Distinct from `peer_timeout`, which is a
                # live pipeline's peer going away -- this one never got that far.
                # Without it, a relay outage and a healthy connect look the same
                # from the outside, both counted as `unknown`.
                "timeout",
                "error",
                "unknown",
            ),
        },
    ),
    InstrumentSpec(
        "therapy_voice_pipeline_shutdown_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {
            "outcome": (
                "success",
                # The replaced pipeline's peer was closed on the caller's clock and
                # its unwind was handed to a background drain, so this observation
                # is only what the next connection actually waited for.
                "detached",
                "cancel_timeout",
                "peer_timeout",
                "peer_error",
                "error",
                "unknown",
            )
        },
        buckets=_SECONDS_TURN,
    ),
    # How long a pending peer was watched before the watcher let go of it,
    # emitted from the watcher's `finally` and therefore covering every exit:
    # promoted, timed out, superseded, or abandoned because the slot was no
    # longer ours.
    #
    # The single `watched` outcome is honest about what the call site currently
    # knows and no more — the `finally` sees the elapsed time, not which of the
    # four ways it got there — which makes this a duration that cannot answer
    # "promoted, reaped or superseded?". Declaring it is what unblocks the
    # manifest; giving it that answer is the peer-lifecycle event owed by spec
    # r14, and this label set is expected to be replaced by it.
    InstrumentSpec(
        "therapy_voice_pending_promote_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("watched",)},
        buckets=_SECONDS_TURN,
    ),
    # The other half of a detached stop: how long the cancelled pipeline really
    # took to unwind, after the caller stopped waiting for it. Recorded so that
    # taking that cost off the request path cannot turn a regression in it into
    # an unmeasured one.
    InstrumentSpec(
        "therapy_voice_pipeline_drain_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("success", "cancel_timeout", "unknown")},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_conversation_turns_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "modality": _MODALITIES,
            "language_group": _LANGUAGE_GROUPS,
            "outcome": _OUTCOMES,
        },
    ),
    InstrumentSpec(
        "therapy_ser_boundary_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"result": ("hit", "pending", "miss")},
        buckets=_SECONDS_FAST,
    ),
    InstrumentSpec(
        "therapy_ser_turns_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "path": ("stream", "offline", "none"),
            "status": (
                "ok", "too_short", "too_long", "silent", "unreadable", "timeout",
                "model_error", "low_confidence", "language_unproven", "unavailable",
                "unusable", "shed",
            ),
        },
    ),
    # Zero-cost analytical operating-point shadow counts derived from live
    # v1.8.1 `nat` readings without running a second model or exporting any
    # emotion label or user content to the broad telemetry plane.
    InstrumentSpec(
        "therapy_ser_shadow_projections_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "variant": ("conv04", "raw"),
            "status": ("ok", "low_confidence"),
            "agreement": ("same_tier", "different_tier", "not_applicable"),
        },
    ),
    InstrumentSpec(
        "therapy_ser_shed_total",
        InstrumentKind.COUNTER,
        "1",
        {"reason": (
            "capacity", "queue_full", "deadline", "cancelled", "not_accepted",
            "digest_mismatch", "language_unavailable", "sidecar_down",
            "stale_claim", "store_busy",
        )},
    ),
    InstrumentSpec(
        "therapy_ser_stream_slots", InstrumentKind.GAUGE, "1", {"kind": ("used", "limit")},
    ),
    InstrumentSpec("therapy_ser_fallback_queue_depth", InstrumentKind.GAUGE, "1"),
    InstrumentSpec("therapy_ser_sidecar_ready", InstrumentKind.GAUGE, "1"),
    InstrumentSpec(
        "therapy_turn_stage_duration_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"stage": _STAGES, "outcome": _OUTCOMES},
        buckets=_SECONDS_TURN,
    ),
    # Where the server's half of negotiating actually goes. The e2e lane
    # measures `offer_post -> answer` from the browser and can only say the
    # total was over budget; these say which leg spent it. Network buckets, not
    # turn buckets: the budget for this whole handler is 500 ms, which is a
    # boundary in `_SECONDS_NETWORK`.
    InstrumentSpec(
        "therapy_offer_stage_duration_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"stage": _OFFER_STAGES, "outcome": _OUTCOMES},
        buckets=_SECONDS_NETWORK,
    ),
    InstrumentSpec(
        "therapy_offer_stage_clock_incoherent_total",
        InstrumentKind.COUNTER,
        "1",
        {"stage": _OFFER_STAGES, "outcome": _OUTCOMES},
    ),
    # Every interval anywhere in the app that could not be measured because the
    # clock disagreed with itself. Unlabelled on purpose -- see
    # `observability/clock.py`, which owns the reason this exists at all.
    InstrumentSpec(
        "therapy_clock_incoherent_reads_total",
        InstrumentKind.COUNTER,
        "1",
    ),
    # How often a stage could not be measured because the clock disagreed with
    # itself. Non-zero means the histogram above is missing that many
    # observations -- read the two together or the histogram looks complete.
    # See `TurnClock.mark` for what makes this possible on a virtualised host.
    InstrumentSpec(
        "therapy_turn_stage_clock_incoherent_total",
        InstrumentKind.COUNTER,
        "1",
        {"stage": _STAGES, "outcome": _OUTCOMES},
    ),
    InstrumentSpec(
        "therapy_turn_ttfa_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"provider": _PROVIDERS, "mode": ("cold", "warm")},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_llm_time_to_first_token_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"provider": _PROVIDERS, "operation": _OPERATIONS, "outcome": _OUTCOMES},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_stt_realtime_factor",
        InstrumentKind.HISTOGRAM,
        "1",
        {"outcome": _OUTCOMES},
        buckets=_REALTIME_FACTOR,
    ),
    InstrumentSpec(
        "therapy_stt_redecode_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "reason": (
                "unsupported_detection",
                "low_confidence",
                "quiet_recovery",
                "unknown",
            )
        },
    ),
    InstrumentSpec(
        "therapy_stt_empty_total",
        InstrumentKind.COUNTER,
        "1",
        {"reason": ("no_speech", "empty", "unknown")},
    ),
    # The utterance is the unit, so these count segments per decode and
    # are mutually exclusive — a decode is kept whole or rejected whole. `mixed`
    # is the interesting series: those are the segments the old per-segment
    # filter deleted from the owner's transcript without saying so.
    InstrumentSpec(
        "therapy_stt_segments_kept_total",
        InstrumentKind.COUNTER,
        "1",
        {"confidence": ("plausible", "mixed", "unknown")},
    ),
    InstrumentSpec(
        "therapy_stt_segments_dropped_total",
        InstrumentKind.COUNTER,
        "1",
        {"reason": ("hallucinated_decode", "foreign_script", "unknown")},
    ),
    # Received audio vs decoded audio — the transport-vs-VAD triage. `_seconds_total`
    # counts every input-audio second the pipeline is handed (silence included); the
    # RMS histogram is its level. Against therapy_utterance_audio_seconds (what VAD/STT
    # decoded), speech-level seconds that arrive but are not decoded mean VAD dropped
    # real speech; near-zero RMS means the audio never arrived. (Field: a long spoken
    # message decoded as a single ~3.9 s utterance.)
    InstrumentSpec("therapy_input_audio_seconds_total", InstrumentKind.COUNTER, "s"),
    InstrumentSpec(
        "therapy_input_audio_rms", InstrumentKind.HISTOGRAM, "1", buckets=_RATIO
    ),
    InstrumentSpec(
        "therapy_stt_model_load_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": _OUTCOMES},
        buckets=_SECONDS_MODEL_LOAD,
    ),
    InstrumentSpec(
        "therapy_llm_requests_total",
        InstrumentKind.COUNTER,
        "1",
        {"provider": _PROVIDERS, "operation": _OPERATIONS, "outcome": _OUTCOMES},
    ),
    InstrumentSpec(
        "therapy_llm_input_tokens_total",
        InstrumentKind.COUNTER,
        "1",
        {"provider": _PROVIDERS, "operation": _OPERATIONS},
    ),
    InstrumentSpec(
        "therapy_llm_output_tokens_total",
        InstrumentKind.COUNTER,
        "1",
        {"provider": _PROVIDERS, "operation": _OPERATIONS},
    ),
    InstrumentSpec(
        "therapy_llm_retries_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "provider": _PROVIDERS,
            "operation": _OPERATIONS,
            "reason": ("rate_limit", "transient", "fallback", "unknown"),
        },
    ),
    InstrumentSpec(
        "therapy_llm_rate_limits_total",
        InstrumentKind.COUNTER,
        "1",
        {"provider": _PROVIDERS, "operation": _OPERATIONS},
    ),
    InstrumentSpec(
        "therapy_llm_output_total",
        InstrumentKind.COUNTER,
        "1",
        {"provider": _PROVIDERS, "operation": _OPERATIONS, "result": _LLM_RESULT},
    ),
    InstrumentSpec(
        "therapy_tts_requests_total",
        InstrumentKind.COUNTER,
        "1",
        {"language_group": _LANGUAGE_GROUPS, "outcome": _OUTCOMES},
    ),
    InstrumentSpec(
        "therapy_tts_characters_total",
        InstrumentKind.COUNTER,
        "1",
        {"language_group": _LANGUAGE_GROUPS},
    ),
    InstrumentSpec(
        "therapy_tts_synthesis_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"language_group": _LANGUAGE_GROUPS, "outcome": _OUTCOMES},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_tts_time_to_first_audio_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"language_group": _LANGUAGE_GROUPS, "outcome": _OUTCOMES},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_tts_realtime_factor",
        InstrumentKind.HISTOGRAM,
        "1",
        {"language_group": _LANGUAGE_GROUPS, "outcome": _OUTCOMES},
        buckets=_REALTIME_FACTOR,
    ),
    InstrumentSpec(
        "therapy_barge_ins_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("success", "timeout", "error", "unknown")},
    ),
    InstrumentSpec(
        "therapy_barge_in_stop_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("success", "timeout", "error", "unknown")},
        buckets=_SECONDS_FAST,
    ),
    InstrumentSpec(
        "therapy_webrtc_data_channel_open_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": _CLIENT_OUTCOMES + ("unknown",)},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_webrtc_rtt_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"candidate_type": ("relay", "host", "srflx")},
        buckets=_SECONDS_NETWORK,
    ),
    InstrumentSpec(
        "therapy_webrtc_jitter_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"candidate_type": ("relay", "host", "srflx")},
        buckets=_SECONDS_NETWORK,
    ),
    InstrumentSpec(
        "therapy_webrtc_packet_loss_ratio",
        InstrumentKind.HISTOGRAM,
        "1",
        {"candidate_type": ("relay", "host", "srflx")},
        buckets=_RATIO_LOSS,
    ),
    InstrumentSpec(
        "therapy_webrtc_connection_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "candidate_type": ("relay", "host", "srflx"),
            "outcome": _CLIENT_OUTCOMES + ("unknown",),
        },
    ),
    InstrumentSpec(
        "therapy_transport_state_total",
        InstrumentKind.COUNTER,
        "1",
        {"state": ("offline", "connecting", "connected", "degraded", "failed")},
    ),
    # Three dimensions, not seven. The seven-way cross product was 100,800 of
    # this manifest's 109,666 potential series -- 92% of the whole budget in one
    # counter. It was never unbounded (the allowlist guarantees that), so this
    # was a cost, not an incident; but the four transport-layer states are
    # near-perfectly correlated on a healthy connection, so the tuple bought
    # almost nothing that `failed_layer` does not say outright. The question
    # anyone actually brings to this counter is "which layer stopped working".
    #
    # Be honest about what that costs: the four raw states are NOT kept
    # anywhere else. `_ingest_client_telemetry` logs nothing for an event it
    # accepts, and the endpoint persists none of them, so the tuple is read by
    # `_failed_transport_layer` and then discarded. This is a deliberate loss of
    # that dimension, not a move of it to somewhere cheaper. If a question ever
    # needs the full combination, it needs a new signal, not a query.
    # 2 x 6 x 5 = 60 series.
    InstrumentSpec(
        "therapy_transport_probe_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "outcome": ("healthy", "failed"),
            # Derived on the server from the states the client reported, never
            # taken from the client as a name of its own.
            "failed_layer": (
                "ice",
                "dtls",
                "sctp",
                "data_channel",
                "none",
                "unknown",
            ),
            "relay_protocol": ("udp", "tcp", "tls", "none", "other"),
        },
    ),
    InstrumentSpec(
        "therapy_webrtc_bitrate_kbps",
        InstrumentKind.HISTOGRAM,
        "1",
        {"candidate_type": ("relay", "host", "srflx")},
        buckets=_KBPS,
    ),
    InstrumentSpec(
        "therapy_webrtc_bytes_total",
        InstrumentKind.COUNTER,
        "By",
        {"candidate_type": ("relay", "host", "srflx")},
    ),
    InstrumentSpec(
        "therapy_webrtc_concealed_samples_total",
        InstrumentKind.COUNTER,
        "1",
        {"candidate_type": ("relay", "host", "srflx")},
    ),
    # --- persistence/longitudinal ---
    InstrumentSpec(
        "therapy_storage_operations_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "component": _COMPONENTS,
            "operation": _STORAGE_OPERATIONS,
            "outcome": _OUTCOMES,
        },
    ),
    InstrumentSpec(
        "therapy_storage_operation_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {
            "component": _COMPONENTS,
            "operation": _STORAGE_OPERATIONS,
            "outcome": _OUTCOMES,
        },
        buckets=_SECONDS_FAST,
    ),
    InstrumentSpec(
        "therapy_storage_result_rows_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "component": _COMPONENTS,
            "operation": _STORAGE_OPERATIONS,
            "bucket": _COUNT_BUCKETS,
        },
    ),
    InstrumentSpec(
        "therapy_sqlite_busy_total",
        InstrumentKind.COUNTER,
        "1",
        {"component": _COMPONENTS},
    ),
    InstrumentSpec(
        "therapy_sqlite_checkpoint_last_success_unixtime",
        InstrumentKind.GAUGE,
        "s",
        {"component": _COMPONENTS},
    ),
    InstrumentSpec(
        "therapy_sqlite_integrity_last_success_unixtime",
        InstrumentKind.GAUGE,
        "s",
        {"component": _COMPONENTS},
    ),
    InstrumentSpec(
        "therapy_sqlite_wal_bytes",
        InstrumentKind.GAUGE,
        "By",
        {"component": _COMPONENTS},
    ),
    InstrumentSpec(
        "therapy_schema_version", InstrumentKind.GAUGE, "1", {"component": _COMPONENTS}
    ),
    InstrumentSpec(
        "therapy_data_bytes",
        InstrumentKind.GAUGE,
        "By",
        {"kind": ("db", "wal", "audio", "research", "model_cache", "backups")},
    ),
    InstrumentSpec(
        "therapy_session_finalizations_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "artifact": ("summary", "distill", "recap", "title", "session", "unknown"),
            "outcome": (
                "success",
                "error",
                "ownership_skip",
                "cancelled",
                "empty_deleted",
                "intake_preserved",
                "lease_revoked",
                "unknown",
            ),
        },
    ),
    InstrumentSpec(
        "therapy_session_finalization_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": _OUTCOMES},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec("therapy_session_finalizers_pending", InstrumentKind.GAUGE, "1"),
    InstrumentSpec(
        "therapy_context_assembly_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": _OUTCOMES},
        buckets=_SECONDS_FAST,
    ),
    InstrumentSpec(
        "therapy_context_stage_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {
            "stage": ("graph", "episode", "insight", "research", "embed"),
            "outcome": ("success", "error"),
        },
        buckets=_SECONDS_FAST,
    ),
    InstrumentSpec(
        "therapy_context_selected_items",
        InstrumentKind.HISTOGRAM,
        "1",
        {"source": ("graph", "edge", "episode", "insight", "research")},
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec(
        "therapy_context_filtered_items_total",
        InstrumentKind.COUNTER,
        "1",
        {"source": ("graph", "episode"), "reason": ("status", "boundary", "selection")},
    ),
    InstrumentSpec(
        "therapy_context_rendered_chars",
        InstrumentKind.HISTOGRAM,
        "1",
        buckets=_COUNT_LARGE,
    ),
    InstrumentSpec(
        "therapy_distillation_runs_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": _OUTCOMES, "idempotent": ("true", "false")},
    ),
    InstrumentSpec(
        "therapy_distillation_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("success", "error")},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_distillation_candidate_count",
        InstrumentKind.HISTOGRAM,
        "1",
        {"disposition": ("candidate", "promoted", "proposed", "deferred")},
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec(
        "therapy_distillation_validation_failures_total",
        InstrumentKind.COUNTER,
        "1",
        {"category": ("schema", "json", "value")},
    ),
    InstrumentSpec(
        "therapy_distillation_dropped_candidates_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "kind": ("node", "edge", "unknown"),
            "reason": (
                "unknown_kind",
                "unknown_field",
                "unknown_type",
                "invalid_field",
                "endpoint_missing",
                "quote_not_verbatim",
                "evidence_unsupported",
                "evidence_ambiguous",
                "evidence_scenario",
                "evidence_attribution",
                "evidence_question",
                "evidence_condition",
                "evidence_polarity",
                "evidence_qualifier",
                "endpoint_dropped",
                "endpoint_unresolved",
                "self_loop",
            ),
        },
    ),
    # --- research/proactivity ---
    InstrumentSpec(
        "therapy_research_ingests_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "format": ("pdf", "image", "html", "markdown", "text", "unknown"),
            "outcome": _OUTCOME_BASIC,
            "deduplicated": ("true", "false"),
        },
    ),
    InstrumentSpec(
        "therapy_research_ingest_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {
            "format": ("pdf", "image", "html", "markdown", "text", "unknown"),
            "outcome": _OUTCOME_BASIC,
        },
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_research_source_bytes",
        InstrumentKind.HISTOGRAM,
        "By",
        {"format": ("pdf", "image", "html", "markdown", "text", "unknown")},
        buckets=_BYTES,
    ),
    InstrumentSpec(
        "therapy_research_pages",
        InstrumentKind.HISTOGRAM,
        "1",
        {"format": ("pdf", "image", "html", "markdown", "text", "unknown")},
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec(
        "therapy_research_blocks",
        InstrumentKind.HISTOGRAM,
        "1",
        {"kind": ("total", "review")},
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec(
        "therapy_proactivity_scheduler_last_tick_unixtime", InstrumentKind.GAUGE, "s"
    ),
    # --- observer health ---
    InstrumentSpec(
        "therapy_llm_capture_records_total",
        InstrumentKind.COUNTER,
        "1",
        {"operation": _OPERATIONS, "status": _CAPTURE_STATUS},
    ),
    InstrumentSpec(
        "therapy_llm_capture_append_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": _OUTCOMES},
        buckets=_SECONDS_FAST,
    ),
    InstrumentSpec(
        "therapy_llm_capture_append_bytes",
        InstrumentKind.HISTOGRAM,
        "By",
        buckets=_BYTES,
    ),
    InstrumentSpec(
        "therapy_llm_capture_group_commits_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("success", "error")},
    ),
    InstrumentSpec(
        "therapy_llm_capture_group_commit_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("success", "error")},
        buckets=_SECONDS_FAST,
    ),
    InstrumentSpec(
        "therapy_llm_capture_group_commit_records",
        InstrumentKind.HISTOGRAM,
        "1",
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec("therapy_llm_capture_queue_depth", InstrumentKind.GAUGE, "1"),
    InstrumentSpec(
        "therapy_llm_capture_export_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": _OUTCOMES},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_llm_capture_exports_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "backend": ("phoenix", "unknown"),
            "outcome": ("accepted", "rejected", "failure"),
        },
    ),
    InstrumentSpec(
        "therapy_llm_capture_oldest_unexported_unixtime", InstrumentKind.GAUGE, "s"
    ),
    InstrumentSpec(
        "therapy_llm_capture_last_export_success_unixtime", InstrumentKind.GAUGE, "s"
    ),
    InstrumentSpec("therapy_llm_capture_journal_bytes", InstrumentKind.GAUGE, "By"),
    InstrumentSpec(
        "therapy_event_loop_lag_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        buckets=_SECONDS_FAST,
    ),
    # The count to alert on. *Where* it stalled is high-cardinality by
    # nature and lives on the `event_loop.stalled` event instead, which is the
    # plane that can carry a code location without exploding a time series.
    InstrumentSpec(
        "therapy_event_loop_stalls_total",
        InstrumentKind.COUNTER,
        "1",
        {"component": ("runtime", "unknown")},
    ),
    InstrumentSpec(
        "therapy_executor_queue_wait_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"workload_class": _WORKLOAD_CLASSES, "kind": _EXECUTOR_KINDS},
        buckets=_SECONDS_FAST,
    ),
    InstrumentSpec(
        "therapy_executor_active",
        InstrumentKind.GAUGE,
        "1",
        {"workload_class": _WORKLOAD_CLASSES, "kind": _EXECUTOR_KINDS},
    ),
    InstrumentSpec(
        "therapy_executor_completed_total",
        InstrumentKind.COUNTER,
        "1",
        {"workload_class": _WORKLOAD_CLASSES, "kind": _EXECUTOR_KINDS, "outcome": ("success", "error")},
    ),
    InstrumentSpec(
        "therapy_executor_task_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"workload_class": _WORKLOAD_CLASSES, "kind": _EXECUTOR_KINDS, "outcome": ("success", "error")},
        buckets=_SECONDS_FAST,
    ),
    InstrumentSpec("therapy_event_loop_tasks", InstrumentKind.GAUGE, "1"),
    # `reason` alone cannot separate signal from routine third-party noise. A
    # drop on a vendor instrumentation scope is the guard rail doing its job.
    # A drop on `therapy.broad` is the interesting one: owned spans set only
    # `component` and `operation`, neither denylisted, so today they cannot
    # produce one at all. If one appears, our own instrumentation is trying to
    # carry something this plane forbids — a question about where that data
    # belongs (restricted plane? a bounded derivative that survives the scrub?
    # a denylist miscalibrated for the case?), not an accusation against the
    # call site. The scope is what makes that question askable.
    #
    # Two instruments rather than one, because they count different things.
    # A single `therapy_broad_span_drops_total` was incremented once per
    # dropped attribute KEY on the scrub path and once per dropped SPAN on the
    # routing path, told apart only by the `reason` label — one instrument
    # carrying two incompatible units, so summing it produced a number with no
    # meaning at all, and a dashboard reading "drops" could not say whether
    # anything had been lost. Keys scrubbed off a span that still ships and
    # spans that never ship are not the same event and must not share a series.
    InstrumentSpec(
        "therapy_broad_span_attribute_drops_total",
        InstrumentKind.COUNTER,
        "1",
        # Keys removed from spans that still went out. Not a loss of telemetry:
        # the span survives, minus what this plane forbids it to carry.
        {"reason": ("forbidden_attribute",), "scope": _BROAD_SCOPE_LABELS},
    ),
    InstrumentSpec(
        "therapy_broad_spans_dropped_total",
        InstrumentKind.COUNTER,
        "1",
        # Whole spans that never reached the exporter. This one is a loss, and
        # is the series worth alerting on.
        {"reason": ("unknown_scope", "queue_full"), "scope": _BROAD_SCOPE_LABELS},
    ),
    InstrumentSpec(
        "therapy_client_events_total",
        InstrumentKind.COUNTER,
        "1",
        {"name": _CLIENT_EVENT_NAMES, "outcome": _CLIENT_OUTCOMES},
    ),
    InstrumentSpec(
        "therapy_client_capture_dropout_packets_total",
        InstrumentKind.COUNTER,
        "1",
        {},
    ),
    InstrumentSpec(
        "therapy_client_dropped_events_total",
        InstrumentKind.COUNTER,
        "1",
        {"name": _CLIENT_EVENT_NAMES},
    ),
    InstrumentSpec(
        "therapy_client_turn_ttfa_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        # "How long after I let go of the button did I actually hear
        # something?" -- the only form of that question the owner asks.
        #
        # `therapy_turn_ttfa_seconds` is a proxy for this and always reads low:
        # it is stamped before the last three processors and before the
        # transport writes a byte, so it excludes the relay, the jitter buffer
        # and playback. This one is measured by the peer that did the hearing,
        # which makes it the SLI and the server-side one its lower bound.
        #
        # No labels, deliberately. A turn that was never heard has no duration
        # to record and so is not in here at all; it is counted as
        # `therapy_client_events_total{name="client_ttfa", outcome="timeout"}`,
        # which keeps this histogram's every observation an utterance the owner
        # genuinely heard. One series.
        {},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_outbound_requests_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "destination": _DESTINATIONS,
            "operation": (
                "get",
                "post",
                "put",
                "patch",
                "delete",
                "head",
                "options",
                "other",
            ),
            "status_class": ("2xx", "3xx", "4xx", "5xx", "none"),
            "tls": ("true", "false"),
            "outcome": ("success", "error", "timeout"),
        },
    ),
    InstrumentSpec(
        "therapy_outbound_request_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {
            "destination": _DESTINATIONS,
            "operation": (
                "get",
                "post",
                "put",
                "patch",
                "delete",
                "head",
                "options",
                "other",
            ),
            "outcome": ("success", "error", "timeout"),
        },
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_outbound_bytes",
        InstrumentKind.HISTOGRAM,
        "By",
        {"destination": _DESTINATIONS, "direction": ("request", "response")},
        buckets=_BYTES,
    ),
    InstrumentSpec(
        "therapy_outbound_retry_count",
        InstrumentKind.HISTOGRAM,
        "1",
        {"destination": _DESTINATIONS},
        buckets=_COUNT_RETRY,
    ),
    # --- server routes ---
    InstrumentSpec(
        "therapy_offers_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("fresh", "resumed", "rejected", "conflict", "unavailable")},
    ),
    InstrumentSpec(
        "therapy_voice_signal_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "operation": (
                "disconnect",
                "ice_config",
                "resumable",
                "ice_candidate",
            ),
            # One outcome vocabulary across four operations, so the values read
            # oddly next to each other: `attached`/`rejected` belong to the
            # candidate route, `disconnected` to the hang-up, and so on. Every
            # value any of the four can emit has to appear here — a label value
            # outside the declared set is dropped before collection, which is
            # exactly how the candidate route came to report nothing at all.
            "outcome": (
                "disconnected",
                "stale",
                "unavailable",
                "success",
                "resumable",
                "none",
                "attached",
                "rejected",
            ),
        },
    ),
    InstrumentSpec(
        "therapy_http_read_rows_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "route_class": (
                "sessions",
                "session_detail",
                "graph",
                "graph_pending",
                "research_documents",
                "research_query",
                "proactivity_settings",
                "proactivity_digests",
            ),
            "bucket": _COUNT_BUCKETS,
        },
    ),
    InstrumentSpec(
        "therapy_audio_serve_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("range", "full", "missing")},
    ),
    InstrumentSpec(
        "therapy_audio_serve_bytes", InstrumentKind.HISTOGRAM, "By", buckets=_BYTES
    ),
    # --- voice/speech/context ---
    InstrumentSpec(
        "therapy_app_messages_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "type_class": (
                "client_ready",
                "text",
                "voice_reply",
                "reply_language",
                "conversation_style",
                "audio_turn",
                "answer_shown",
                "turn_hold",
                "user_speaking",
                "unknown",
                "invalid",
            ),
            "outcome": (
                "accepted", "rejected", "queued", "duplicate", "released", "expired",
            ),
        },
    ),
    InstrumentSpec(
        "therapy_turn_unanswered_total",
        InstrumentKind.COUNTER,
        "1",
        {
            # Every way a voice message the app took in can end without an
            # answer to it, named by cause. `therapy_app_messages_total`
            # already counts these, but under one `outcome="rejected"` that
            # also carries malformed audio and messages that were never turns,
            # so it cannot answer "how often does a recording go unanswered,
            # and why" — which is the promise the product is judged on.
            #
            # `no_progress` is the app losing a turn and is the only one of
            # these that is a defect; the rest are the app telling the owner
            # something honest about what it received.
            "reason": (
                "no_progress",
                "processing_failed",
                "no_words",
                "empty",
                "incomplete",
                "invalid_session",
                "unsupported_rate",
                "too_long",
                "locked",
            )
        },
    ),
    InstrumentSpec(
        "therapy_turn_answered_total",
        InstrumentKind.COUNTER,
        "1",
        {
            # The mirror of `therapy_turn_unanswered_total`, and the pair is the
            # point: between them every durably persisted user turn reaches
            # exactly one terminal state, so the turn-completion SLI can ask
            # whether any turn reached none of them.
            #
            # Counted where the reply is durably written, not where it is
            # generated or spoken. A reply the owner heard but that never
            # reached storage is exactly the turn this is meant to catch, and
            # counting it at synthesis would report that turn as answered.
            #
            # `modality` because the SLI's denominator is the `persist_user`
            # stage of the voice turn clock, which typed turns never enter.
            # Without the split a text reply would be counted against a voice
            # denominator and push the ratio above 1, which reads as "better
            # than perfect" rather than as the mismatch it is.
            "modality": _MODALITIES,
        },
    ),
    InstrumentSpec(
        "therapy_language_transitions_total",
        InstrumentKind.COUNTER,
        "1",
        {
            # `reply_language` is the language we chose to answer in;
            # `reply_output` is the language the answer actually came out in,
            # which is the series that shows a model drifting away from it.
            "kind": ("reply_language", "modality", "tts_config", "reply_output"),
            "outcome": (
                "pinned",
                "auto",
                "unsupported",
                "changed",
                "mismatch",
                "invalid",
            ),
        },
    ),
    InstrumentSpec(
        "therapy_prompt_builds_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("success", "truncated", "fallback"), "sections": _COUNT_BUCKETS},
    ),
    InstrumentSpec(
        "therapy_vad_window_total",
        InstrumentKind.COUNTER,
        "1",
        {"verdict": ("quiet", "starting", "speaking", "stopping", "unknown")},
    ),
    InstrumentSpec(
        "therapy_vad_utterances_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("speech", "silence", "timeout")},
    ),
    InstrumentSpec(
        "therapy_archive_audio_recordings_total",
        InstrumentKind.COUNTER,
        "1",
        {"capture_kind": ("unknown",), "browser_family": ("unknown",)},
    ),
    InstrumentSpec(
        "therapy_archive_audio_seconds_total",
        InstrumentKind.COUNTER,
        "s",
        {"capture_kind": ("unknown",), "browser_family": ("unknown",)},
    ),
    InstrumentSpec(
        "therapy_archive_audio_defects_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "capture_kind": ("unknown",),
            "browser_family": ("unknown",),
            "defect": ("silence",),
        },
    ),
    InstrumentSpec(
        "therapy_archive_audio_grid_steps_total",
        InstrumentKind.COUNTER,
        "1",
        {"capture_kind": ("unknown",), "browser_family": ("unknown",)},
    ),
    InstrumentSpec(
        "therapy_archive_audio_wake_failures_total",
        InstrumentKind.COUNTER,
        "1",
        {"reason": ("full", "unavailable", "error")},
    ),
    InstrumentSpec(
        "therapy_audio_quality_coverage",
        InstrumentKind.GAUGE,
        "1",
        {"stage": ("committed", "analyzed", "failed")},
    ),
    InstrumentSpec(
        "therapy_utterance_audio_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_stt_language_probability",
        InstrumentKind.HISTOGRAM,
        "1",
        {"language_group": _LANGUAGE_GROUPS},
        buckets=_RATIO,
    ),
    InstrumentSpec(
        "therapy_persist_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "artifact": ("session", "turn", "audio", "observation", "inbox"),
            "outcome": _OUTCOME_BASIC,
        },
    ),
    InstrumentSpec(
        "therapy_persist_bytes",
        InstrumentKind.HISTOGRAM,
        "By",
        {"artifact": ("session", "turn", "audio", "observation", "inbox")},
        buckets=_BYTES,
    ),
    InstrumentSpec(
        "therapy_context_items_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "source": ("graph", "edge", "episode", "insight", "research"),
            "bucket": _COUNT_BUCKETS,
        },
    ),
    InstrumentSpec(
        "therapy_context_truncations_total",
        InstrumentKind.COUNTER,
        "1",
        {"source": ("graph", "episode", "insight", "research")},
    ),
    InstrumentSpec(
        "therapy_tts_model_load_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("success", "error")},
        buckets=_SECONDS_MODEL_LOAD,
    ),
    InstrumentSpec(
        "therapy_data_channel_messages_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "type_class": ("presence", "session", "transcript", "turn", "other"),
            # `sent`/`queued` are claimed where a message is handed to the
            # pipeline; `written`/`gate_closed` are what the data channel itself
            # did with it, five processors later. The pair is the point.
            "outcome": (
                "sent",
                "queued",
                "replayed",
                "dropped",
                "written",
                "gate_closed",
            ),
        },
    ),
    # --- persistence/graph/research/proactivity/sovereignty ---
    InstrumentSpec(
        "therapy_schema_migrations_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("success", "error", "rolled_back")},
    ),
    InstrumentSpec(
        "therapy_schema_migration_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("success", "error")},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_backups_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("created", "skipped", "error")},
    ),
    InstrumentSpec(
        "therapy_graph_mutations_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "operation": (
                "add_node",
                "add_edge",
                "edit",
                "delete",
                "purge",
                "revalidate",
                "distill_apply",
            ),
            "outcome": _OUTCOME_BASIC,
        },
    ),
    InstrumentSpec(
        "therapy_never_store_suppressions_total",
        InstrumentKind.COUNTER,
        "1",
        {"table_class": ("node", "edge", "file", "turn")},
    ),
    InstrumentSpec(
        "therapy_distillation_attempts_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("success", "invalid", "retry", "error")},
    ),
    InstrumentSpec(
        "therapy_distillation_candidates_total",
        InstrumentKind.COUNTER,
        "1",
        {"disposition": ("candidate", "promoted", "proposed", "deferred")},
    ),
    InstrumentSpec(
        "therapy_distillation_resolutions_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "outcome": (
                "exact",
                "merged",
                "new",
                "rejected_quote_gate",
                "dropped_rejected",
                "dropped_changed",
                "embedder_unavailable",
                "error",
            )
        },
    ),
    InstrumentSpec(
        "therapy_insight_transitions_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "state": (
                "proposed",
                "delivered",
                "shown",
                "snoozed",
                "dismissed",
                "confirmed",
                "rejected",
            )
        },
    ),
    InstrumentSpec("therapy_insight_queue_depth", InstrumentKind.GAUGE, "1"),
    InstrumentSpec("therapy_observation_backlog", InstrumentKind.GAUGE, "1"),
    InstrumentSpec(
        "therapy_observation_oldest_pending_unixtime", InstrumentKind.GAUGE, "s"
    ),
    InstrumentSpec(
        "therapy_insight_backlog",
        InstrumentKind.GAUGE,
        "1",
        {"state": ("queued", "delivered", "shown", "snoozed")},
    ),
    InstrumentSpec(
        "therapy_insight_oldest_pending_unixtime",
        InstrumentKind.GAUGE,
        "s",
        {"state": ("queued", "delivered", "shown", "snoozed")},
    ),
    InstrumentSpec(
        "therapy_graph_revalidation_backlog",
        InstrumentKind.GAUGE,
        "1",
        {"kind": ("node", "edge")},
    ),
    InstrumentSpec("therapy_disk_free_bytes", InstrumentKind.GAUGE, "By"),
    InstrumentSpec("therapy_disk_free_inodes", InstrumentKind.GAUGE, "1"),
    InstrumentSpec(
        "therapy_storage_inspections_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("success", "error")},
    ),
    InstrumentSpec(
        "therapy_research_stage_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {
            "stage": ("validate", "extract", "ocr", "artifact", "db", "embed", "index"),
            "outcome": _OUTCOME_BASIC,
        },
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_research_queries_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("hit", "no_hit", "error")},
    ),
    InstrumentSpec(
        "therapy_research_query_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("hit", "no_hit", "error")},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_research_query_candidates",
        InstrumentKind.HISTOGRAM,
        "1",
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec(
        "therapy_research_query_results",
        InstrumentKind.HISTOGRAM,
        "1",
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec(
        "therapy_research_query_top_score",
        InstrumentKind.HISTOGRAM,
        "1",
        buckets=_RATIO,
    ),
    InstrumentSpec(
        "therapy_research_reindex_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": _OUTCOME_BASIC},
    ),
    InstrumentSpec(
        "therapy_research_reindex_documents",
        InstrumentKind.HISTOGRAM,
        "1",
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec(
        "therapy_research_reindex_blocks",
        InstrumentKind.HISTOGRAM,
        "1",
        {"kind": ("total", "indexed", "review_excluded")},
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec("therapy_research_unindexed_documents", InstrumentKind.GAUGE, "1"),
    InstrumentSpec(
        "therapy_research_divergence_total",
        InstrumentKind.COUNTER,
        "1",
        {"kind": ("db_without_file", "file_without_db")},
    ),
    InstrumentSpec(
        "therapy_ocr_runs_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("success", "timeout", "error", "skipped")},
    ),
    InstrumentSpec(
        "therapy_ocr_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("success", "timeout", "error")},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_ocr_pages_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("success", "timeout", "error", "skipped")},
    ),
    InstrumentSpec(
        "therapy_ocr_pixels", InstrumentKind.HISTOGRAM, "1", buckets=_COUNT_LARGE
    ),
    InstrumentSpec(
        "therapy_ocr_blocks",
        InstrumentKind.HISTOGRAM,
        "1",
        {"kind": ("total", "review")},
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec(
        "therapy_embedding_batches_total",
        InstrumentKind.COUNTER,
        "1",
        {"cache": ("cold", "warm"), "outcome": ("success", "error")},
    ),
    InstrumentSpec(
        "therapy_embedding_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"cache": ("cold", "warm")},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_embedding_model_load_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("success", "error")},
        buckets=_SECONDS_MODEL_LOAD,
    ),
    InstrumentSpec(
        "therapy_embedding_items",
        InstrumentKind.HISTOGRAM,
        "1",
        {"cache": ("cold", "warm")},
        buckets=_COUNT_SMALL,
    ),
    InstrumentSpec(
        "therapy_embedding_characters",
        InstrumentKind.HISTOGRAM,
        "1",
        {"cache": ("cold", "warm")},
        buckets=_COUNT_LARGE,
    ),
    InstrumentSpec(
        "therapy_embedding_characters_per_second",
        InstrumentKind.HISTOGRAM,
        "1",
        {"cache": ("cold", "warm")},
        buckets=_COUNT_LARGE,
    ),
    InstrumentSpec(
        "therapy_proactivity_ticks_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("success", "error")},
    ),
    InstrumentSpec(
        "therapy_proactivity_tick_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        {"outcome": ("success", "error")},
        buckets=_SECONDS_TURN,
    ),
    InstrumentSpec(
        "therapy_proactivity_jobs_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "stage": (
                "due",
                "claimed",
                "delivered",
                "retry",
                "finalized",
                "suppressed",
                "opened",
            ),
            "channel": ("push", "greeting", "check_in", "digest", "unknown"),
        },
    ),
    InstrumentSpec(
        "therapy_proactivity_oldest_due_age_seconds", InstrumentKind.GAUGE, "s"
    ),
    InstrumentSpec(
        "therapy_proactivity_queue_jobs",
        InstrumentKind.GAUGE,
        "1",
        {
            "state": ("pending", "retry", "processing"),
            "channel": ("push", "greeting", "check_in", "digest"),
        },
    ),
    InstrumentSpec(
        "therapy_proactivity_suppressions_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "reason": (
                "channel_disabled",
                "crisis_hold",
                "never_initiate",
                "nothing_due",
                "skipped",
                "topic_suppressed",
                "unknown",
            ),
            "channel": ("push", "greeting", "check_in", "digest", "unknown"),
        },
    ),
    InstrumentSpec(
        "therapy_webpush_deliveries_total",
        InstrumentKind.COUNTER,
        "1",
        {"status_class": ("2xx", "4xx", "5xx", "timeout", "invalid")},
    ),
    InstrumentSpec(
        "therapy_webpush_ttl_seconds",
        InstrumentKind.HISTOGRAM,
        "s",
        buckets=_SECONDS_TTL,
    ),
    InstrumentSpec("therapy_webpush_active_subscriptions", InstrumentKind.GAUGE, "1"),
    InstrumentSpec(
        "therapy_webpush_subscription_events_total",
        InstrumentKind.COUNTER,
        "1",
        {"event": ("created", "refreshed", "invalidated", "key_created")},
    ),
    InstrumentSpec(
        "therapy_sovereignty_stages_total",
        InstrumentKind.COUNTER,
        "1",
        {
            "operation": ("export", "restore", "delete"),
            "stage": _SOVEREIGNTY_STAGES,
            "outcome": _OUTCOME_BASIC,
        },
    ),
    InstrumentSpec(
        "therapy_sovereignty_rollbacks_total",
        InstrumentKind.COUNTER,
        "1",
        {"outcome": ("attempted", "succeeded", "failed")},
    ),
)

#: Fast lookup by name; duplicate names are a manifest bug caught by tests.
INSTRUMENT_INDEX: dict[str, InstrumentSpec] = {spec.name: spec for spec in INSTRUMENTS}
