"""Plane classification, denylist, and canary scanning.

Framework-free: the OTel `PlaneRoutingSpanProcessor` in `telemetry.py` wraps
`classify_scope()`; tests and scripts use the scanner directly.

Default-deny: an unknown instrumentation scope routes NOWHERE. It is counted
by the caller (rate-limited diagnostic), never fanned out to both planes.
"""

from __future__ import annotations

from dataclasses import dataclass

from therapy.observability.model import TelemetryPlane

#: Audited scopes whose spans may carry exact content (restricted plane only).
#: `pipecat`/`pipecat.turn` come from the pinned 1.5.0 snapshot
#: (tests/data/observability/pipecat/snapshot-1.5.0.json).
RESTRICTED_SCOPES: frozenset[str] = frozenset(
    {
        "pipecat",
        "pipecat.turn",
        "therapy.interactions",
    }
)

#: Allowlisted content-free scopes (broad plane).
BROAD_SCOPES: frozenset[str] = frozenset(
    {
        "therapy.broad",
        "opentelemetry.instrumentation.fastapi",
        "opentelemetry.instrumentation.asgi",
        "opentelemetry.instrumentation.httpx",
        "opentelemetry.instrumentation.system_metrics",
    }
)


def classify_scope(scope_name: str | None) -> TelemetryPlane | None:
    """Route a span's instrumentation scope; None means drop (default-deny)."""
    if not scope_name:
        return None
    if scope_name in RESTRICTED_SCOPES or scope_name.startswith("pipecat."):
        return TelemetryPlane.RESTRICTED
    if scope_name in BROAD_SCOPES:
        return TelemetryPlane.BROAD
    return None


#: Span attribute keys that may NEVER appear on a broad span (the forbidden list). Exact keys plus prefix rules below.
BROAD_DENYLIST_KEYS: frozenset[str] = frozenset(
    {
        "url.query",
        "url.full",
        "url.path",  # concrete request paths carry product IDs (audit C-01)
        "http.target",
        "http.url",
        "client.address",
        "client.port",
        "net.peer.ip",
        "net.sock.peer.addr",
        "user_agent.original",
        "enduser.id",
        "session.id",
        "db.statement",
        "db.query.text",
        "exception.message",
        "api_key",
        "authorization",
        "cookie",
        "sdp",
        "ice_candidates",
        "authorization_header",
        "cookie_header",
        "db_path",
        "device_id",
        "environment_dump",
        "exception_repr",
        "ip_address",
        "provider_request_headers",
        "provider_response_headers",
        "signing_key",
        "sql_statement",
        "ssh_key",
        "ssrc",
        "tls_key",
        "turn_secret",
        "url_query",
        "user_agent",
        "vapid_private_key",
    }
)

BROAD_DENYLIST_PREFIXES: tuple[str, ...] = (
    "http.request.header",
    "http.response.header",
)

#: Content fields from the canonical interaction record and pinned Pipecat snapshot.
#: They belong only on restricted spans and must never survive a broad scrub.
CONTENT_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    {
        "transcript",
        "text",
        "text_output",
        "input",
        "output",
        "messages",
        "context_messages",
        "context_system_instruction",
        "instructions",
        "gen_ai.system_instructions",
        "tools",
        "tools.definitions",
        "arguments",
        "function_calls",
        "gen_ai.prompt",
        "gen_ai.completion",
        "input.value",
        "output.value",
        "request.transcript",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "raw_audio",
        "audio.data",
        "audio.samples",
        "audio.base64",
        "actual_model",
        "error.provider_code",
        "error.provider_error_body",
        "error.provider_request_id",
        "error.provider_type",
        "provider_native",
        "request.context_order",
        "request.memory_notes",
        "request.messages",
        "request.parameters",
        "request.response_schema",
        "request.retrieved_documents",
        "request.system_instructions",
        "request.tools",
        "request.truncation",
        "response.completion",
        "response.finish_reason",
        "response.messages",
        "response.tool_calls",
        "response.tool_results",
        "session_id",
        "stream",
        "turn_id",
    }
)


def is_forbidden_broad_key(key: str) -> bool:
    if key in BROAD_DENYLIST_KEYS or key in CONTENT_ATTRIBUTE_KEYS:
        return True
    return any(key.startswith(prefix) for prefix in BROAD_DENYLIST_PREFIXES)


@dataclass(frozen=True, slots=True)
class ScrubResult:
    attributes: dict[str, object]
    dropped_keys: tuple[str, ...]


def scrub_broad_attributes(attributes: dict[str, object]) -> ScrubResult:
    """Drop every denylisted/content key from a broad-bound attribute map.

    The dropped keys are returned so the caller can emit a rate-limited
    diagnostic (a drop on a broad span is a routing bug to surface, not
    silently normal).
    """
    clean: dict[str, object] = {}
    dropped: list[str] = []
    for key, value in attributes.items():
        if is_forbidden_broad_key(key):
            dropped.append(key)
        else:
            clean[key] = value
    return ScrubResult(attributes=clean, dropped_keys=tuple(dropped))


def find_canaries(text: str, canaries: dict[str, str]) -> list[str]:
    """Names of canaries present in `text` (runtime twin of the O0 scanner)."""
    return [name for name, value in canaries.items() if value in text]
