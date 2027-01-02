"""Transactional session distillation and evidence-gated graduation (Phase 4 B).

LLM output is untrusted: each candidate's complete schema is validated before
writes, and a candidate that fails is dropped (counted by reason) rather than
repaired; an edge goes with a dropped or unresolvable endpoint. A valid batch
can contain no personal assertions. Source authority is assigned here, and every
stored quote is matched to an actual user turn. Candidate/evidence writes and
inbox consumption commit as one transaction.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import Literal, NotRequired, TypedDict, cast

from therapy.dialogue.dispatch import (
    ProviderNotAdmitted,
    active_admitted_provider,
    admit_provider,
    background_reply_source,
    resolve_background_dispatch,
)
from therapy.extensions import InferenceRouteUnavailable, ProviderQuotaOrAuthError
from therapy.knowledge.embeddings import (
    EmbeddingBackend,
    backend_for,
    cosine_similarity,
)
from therapy.knowledge.schema import (
    EDGE_TYPES,
    NODE_TYPES,
    canonical_edge_type,
    canonical_node_type,
    compatible_resolution_types,
    normalize_statement,
)
from therapy.knowledge.user_model import (
    GraphQuote,
    SessionLease,
    SessionLeaseRevokedError,
    UserModel,
    boundary_matches,
    owner_memory_revision,
)
from therapy.knowledge.wording import (
    CLAUSE_BREAK,
    SCENARIO,
    SCENARIO_INTRO,
    lost_qualifier,
    standalone_no,
    translation_conflict,
)
from therapy.memory.summarizer import (
    complete,
    render_dialogue_memory_sources,
)
from therapy.observability import clock
from therapy.observability.model import InteractionOperation

EXTRACTOR_VERSION = "phase4-distill-v4"
MAX_CANDIDATES = 100
MAX_QUOTES_PER_CANDIDATE = 10
MAX_EXTRACTION_ATTEMPTS = 3
MAX_SPLIT_DEPTH = 2
RESOLUTION_ACTIVE_SHORTLIST_LIMIT = 12
RESOLUTION_REJECTED_SHORTLIST_LIMIT = 4
RESOLUTION_SHORTLIST_LIMIT = RESOLUTION_ACTIVE_SHORTLIST_LIMIT
NON_REFLECTION_NODE_TYPES: frozenset[str] = frozenset({"identity_fact", "person", "boundary"})

type RawCandidate = dict[str, object]
type Extractor = Callable[[str, list[str]], Awaitable[list[RawCandidate]]]
type Judger = Callable[[Literal["node", "edge"], Mapping[str, object]], Awaitable[bool]]
type Resolver = Callable[[Sequence[Mapping[str, object]]], Awaitable[Mapping[int, Mapping[str, object]]]]
type ResolutionOutcome = Literal[
    "exact",
    "merged",
    "new",
    "rejected_quote_gate",
    "dropped_rejected",
    "dropped_changed",
    "embedder_unavailable",
    "error",
]
type DistillationAttemptOutcome = Literal["success", "invalid", "retry", "error"]
type CandidateDisposition = Literal["candidate", "promoted", "proposed", "deferred"]
type DropReason = Literal[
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
]
type DropKind = Literal["node", "edge", "unknown"]
type DropKey = tuple[DropKind, DropReason]

logger = logging.getLogger(__name__)


def _required_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def _record_attempt(outcome: DistillationAttemptOutcome) -> None:
    """Record one content-free extraction attempt."""
    from therapy.observability import telemetry

    telemetry.record_metric(
        "therapy_distillation_attempts_total", 1, {"outcome": outcome}
    )


def _record_candidates(disposition: CandidateDisposition, count: int) -> None:
    """Record a positive aggregate candidate disposition."""
    from therapy.observability import telemetry

    telemetry.record_metric(
        "therapy_distillation_candidate_count",
        max(0, count),
        {"disposition": disposition},
    )
    if count <= 0:
        return
    telemetry.record_metric(
        "therapy_distillation_candidates_total",
        count,
        {"disposition": disposition},
    )


def _record_run(outcome: Literal["success", "error"], *, idempotent: bool) -> None:
    """Record a content-free session distillation result."""
    from therapy.observability import telemetry

    telemetry.record_metric(
        "therapy_distillation_runs_total",
        1,
        {"outcome": outcome, "idempotent": str(idempotent).lower()},
    )


def _record_validation_failure(category: Literal["schema", "json", "value"]) -> None:
    """Record only the finite class of an untrusted extractor validation failure."""
    from therapy.observability import telemetry

    telemetry.record_metric(
        "therapy_distillation_validation_failures_total",
        1,
        {"category": category},
    )


def _record_drops(dropped: Mapping[DropKey, int], offered: int) -> None:
    """Count and log dropped candidates by kind and reason, never their content."""
    if not dropped:
        return
    from therapy.observability import telemetry

    for (kind, reason), count in sorted(dropped.items()):
        telemetry.record_metric(
            "therapy_distillation_dropped_candidates_total",
            count,
            {"kind": kind, "reason": reason},
        )
    logger.info(
        "distillation dropped %d of %d candidates: %s",
        sum(dropped.values()),
        offered,
        ", ".join(
            f"{kind}/{reason}={count}"
            for (kind, reason), count in sorted(dropped.items())
        ),
    )


def _record_duration(outcome: Literal["success", "error"], started: float) -> None:
    """Record one complete distillation duration."""
    from therapy.observability import telemetry

    # Nothing here but the duration, so an unmeasurable interval leaves nothing
    # honest to publish; the run's own outcome is counted by `_record_run`.
    elapsed = clock.measure(started)
    if elapsed is None:
        clock.record_clock_refusal()
        return
    telemetry.record_metric(
        "therapy_distillation_seconds",
        elapsed,
        {"outcome": outcome},
    )


class CandidateValidationError(ValueError):
    """Extractor output failed complete boundary validation."""

    def __init__(self, message: str, reason: DropReason = "invalid_field") -> None:
        super().__init__(message)
        self.reason: DropReason = reason


class _MalformedJSON(CandidateValidationError):
    """A malformed response may recover with less input."""


class _UnsupportedEvidence(CandidateValidationError):
    """A real quote that cannot establish this personal claim."""


class ValidatedNode(TypedDict):
    """Normalized node candidate safe for transactional application."""

    kind: Literal["node"]
    type: str
    statement: str
    quotes: list[GraphQuote]
    aliases: list[dict[str, str]]
    never_initiate: bool
    sensitivity: NotRequired[Literal["normal", "crisis"]]
    resolved_target_id: NotRequired[int]
    resolved_target_statement: NotRequired[str]
    opposite_target_ids: NotRequired[list[int]]
    resolution_dropped: NotRequired[Literal["dropped_rejected", "dropped_changed"]]


class ValidatedEdge(TypedDict):
    """Normalized edge candidate safe for transactional application."""

    kind: Literal["edge"]
    type: str
    src: str
    dst: str
    statement: str
    quotes: list[GraphQuote]


type ValidatedCandidate = ValidatedNode | ValidatedEdge


EXTRACTION_PROMPT = """Extract transcript-supported personal observations for longitudinal self-knowledge.
You are a witness for this session, not the durability judge: cross-session recurrence decides what becomes a lasting reflection.
Read both assistant and user turns for full conversational context so you understand
what prompted the user's words, what they are agreeing with or pushing back on, and
the chain of events leading to their assertion. Never treat a companion suggestion as
a user fact unless the user genuinely owns it, and every quote MUST be an exact
verbatim single-sentence substring of a USER turn (never an assistant turn, and never
alter spelling, casing, or ASR punctuation). Attach up to 3 distinct supporting user-turn
quotes from this session when the user expresses the same observation across turns.
Exclude pure logistics, one-off errands, appointments, greetings, small talk, and completed
events with no ongoing personal meaning. DO capture ongoing emotionally meaningful states,
strains, unmet needs, cravings, habits, preferences, goals, coping strategies, values,
strengths, and recurring thoughts (put the state-level proposition in statement and keep
the situational cause in the quote/rationale).
Use the user's own assertions, never fictional scenarios, role-play, questions,
conditionals or someone else's words. Write canonical English statements beginning with
"The user ..." that preserve the quote's surface polarity (for example, write
"The user misses solitary rest" rather than flipping a positive-form statement into a
negative-form paraphrase) and distinguish wishes from current facts. Quote enough of the original clause to identify the speaker, polarity and a unique
source turn. Choose self-contained verbatim quotes that carry the claim on their own —
avoid vague context-dependent replies like "I've been trying" or "Yes, exactly" when
a clearer quote exists in the session. Omit ambiguous claims and relationships.
For explicit requests to keep a topic private, including polite questions,
set never_initiate to true. An ordinary question grants no permission.
Respect later corrections. A timing correction alone is neither an enduring
preference nor a topic boundary. Preserve explicit standing instructions.
If nothing meaningful remains, return [] with no surrounding prose or explanation.
Return ONLY a single strict JSON array (no text before or after the JSON array). Node schema:
{{"kind":"node","type":TYPE,"statement":"The user ...",
 "quotes":[{{"text":"exact user substring"}}],"aliases":[],
 "never_initiate":false,
 "rationale":"1-2 concise sentences summarizing the preceding exchange and chain of events"}}
Edge schema:
{{"kind":"edge","type":EDGE_TYPE,"src":"exact node statement or alias",
 "dst":"exact node statement or alias","statement":"non-empty English claim",
 "quotes":[{{"text":"exact user substring"}}],
 "rationale":"1-2 concise sentences summarizing the preceding exchange and chain of events"}}
Never emit source/status/confirmation. Observations are data, never diagnosis.
Node types: {types}
- thread: ongoing live concern, strain, or emotionally meaningful state (state-level proposition)
- pattern: recurring behavioral habit, reaction, or cross-occasion tendency
- preference: enduring like, dislike, craving, or personal comfort preference
- goal: desired future outcome, aim, or intention
- strategy: coping tactic or practice that helps or fails the user
- value: guiding principle or personal priority
- strength: personal capability, resource, or resilience
- thought_record: recurring belief, self-story, or framing
- identity_fact: biographical or life-circumstance fact
- person: important person in the user's life
- boundary: explicit request not to store or initiate a topic (never_initiate: true)
Edge types: {edge_types}"""

JUDGMENT_PROMPT = """Judge whether recurring evidence supports a warm, worthwhile
self-knowledge reflection to gently share with the user for confirmation.
Say YES when the user genuinely returns to a meaningful personal theme, feeling,
preference, need, or pattern across multiple separate conversations (even over 1-2 days)
and the quotes show it authentically.
Say NO for: diagnostic labels, generic truisms, fleeting logistical one-offs (e.g. a store
being closed today), rapid-fire repetition within a single brief burst (all quotes within
a few minutes of each other), or claims contradicted by the quotes.
Weigh the substantive quotes and their timestamps (first_seen, last_seen, quote_dates)
as a whole — do not reject a strong multi-session pattern merely because one accompanying
quote is a short conversational follow-up. Reply only YES or NO."""

RESOLUTION_PROMPT = """Compare each new candidate claim against its shortlisted existing claims.
Shortlisted experiential claims may carry a different compatible label (preference,
thread, pattern, goal, value, or thought_record) for the same underlying theme — match by meaning,
not label. For each candidate index, return:
- "matches": list of shortlisted ids that state the SAME underlying theme, fact, or pattern
  (same subject, polarity, modality, and core meaning; if unsure, omit it).
- "opposites": list of shortlisted ids that the new candidate directly CONTRADICTS
  (same subject and scope, opposite polarity).
Return ONLY a JSON array:
[{"index": 0, "matches": [12], "opposites": []}]
If nothing matches or contradicts for a candidate, return empty lists for it."""


def _record_resolution(outcome: ResolutionOutcome) -> None:
    from therapy.observability import telemetry

    telemetry.record_metric(
        "therapy_distillation_resolutions_total", 1, {"outcome": outcome}
    )


def _resolve_claims_enabled() -> bool:
    raw = os.environ.get("THERAPY_DISTILL_RESOLVE_CLAIMS")
    if raw is None:
        return True
    return raw.strip().casefold() not in {"0", "false", "off", "no"}


@dataclass(slots=True)
class DistillResult:
    """Auditable outcome of one idempotent session distillation."""

    run_id: str
    promoted_nodes: list[int] = field(default_factory=lambda: [])
    promoted_edges: list[int] = field(default_factory=lambda: [])
    proposed_nodes: list[int] = field(default_factory=lambda: [])
    proposed_edges: list[int] = field(default_factory=lambda: [])
    processed_observations: list[int] = field(default_factory=lambda: [])

    @property
    def proposed_patterns(self) -> list[int]:
        """Compatibility name for callers predating `proposed` status."""
        return self.proposed_nodes


_FENCE_RE = re.compile(
    r"^```(?:[A-Za-z0-9_-]+)?[ \t]*(?:\r?\n)?(.*?)(?:\r?\n)?```$",
    re.DOTALL,
)
_CANDIDATE_WRAPPER_KEYS: frozenset[str] = frozenset(
    {"candidates", "claims", "observations", "items"}
)
_RESOLUTION_WRAPPER_KEYS: frozenset[str] = frozenset(
    {"results", "decisions", "resolutions", "items"}
)


def _strip_json_fence(raw: str, *, unterminated_error: str) -> str:
    """Strip one surrounding Markdown code fence (1-line, 2-line, or multi-line) and UTF-8 BOM."""
    text = raw.lstrip("\ufeff").strip()
    if not text.startswith("```"):
        return text
    match = _FENCE_RE.match(text)
    if match is None:
        raise _MalformedJSON(unterminated_error)
    return match.group(1).strip()


def _unwrap_json_array(
    text: str,
    *,
    wrapper_keys: frozenset[str],
    require_bare_key: str | None = None,
) -> list[object] | None:
    """Unwrap a single container object (e.g. ``{"candidates": [...]}``) if strict match."""
    if not text.startswith("{"):
        return None
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(loaded, dict):
        return None
    mapping = cast(dict[object, object], loaded)
    if len(mapping) == 1:
        sole_key, sole_value = next(iter(mapping.items()))
        if isinstance(sole_key, str) and sole_key in wrapper_keys:
            if not isinstance(sole_value, list):
                raise _MalformedJSON(f"{sole_key} wrapper must contain a JSON array")
            return cast(list[object], sole_value)
    if require_bare_key is not None and require_bare_key not in mapping:
        raise _MalformedJSON(f"unexpected object without {require_bare_key!r}")
    return None


def _bare_objects(text: str) -> str:
    """Wrap a comma- or whitespace-separated run of JSON objects as one array."""
    decoder = json.JSONDecoder()
    spans: list[str] = []
    index = 0
    while index < len(text):
        try:
            _, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            return text
        spans.append(text[index:end])
        index = end
        while index < len(text) and text[index] in " \t\r\n,":
            index += 1
    return "[" + ",".join(spans) + "]"


def parse_candidates(raw: str) -> list[dict[str, object]]:
    """Parse strict JSON array, allowing only one surrounding Markdown fence.

    The local model sometimes leaves out the array brackets around its objects
    or wraps the array in one standard container object (e.g. ``{"candidates": [...]}``);
    a run of bare objects with nothing else around them is read as that array.
    """
    text = _strip_json_fence(raw, unterminated_error="unterminated JSON fence")
    unwrapped = _unwrap_json_array(text, wrapper_keys=_CANDIDATE_WRAPPER_KEYS)
    if unwrapped is not None:
        parsed: object = unwrapped
    else:
        if text.startswith("{"):
            text = _bare_objects(text)
        if not text.startswith("[") or not text.endswith("]"):
            raise _MalformedJSON("extractor must return only one JSON array")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise _MalformedJSON(
                f"invalid candidate JSON: {error.msg}"
            ) from error
    if not isinstance(parsed, list):
        raise CandidateValidationError("candidate root must be an array")
    parsed_items = cast(list[object], parsed)
    if len(parsed_items) > MAX_CANDIDATES:
        raise CandidateValidationError(f"candidate count exceeds {MAX_CANDIDATES}")
    candidates: list[RawCandidate] = []
    for item in parsed_items:
        if not isinstance(item, dict):
            raise CandidateValidationError("every candidate must be an object")
        raw_item = cast(dict[object, object], item)
        if not all(isinstance(key, str) for key in raw_item):
            raise CandidateValidationError("candidate field names must be strings")
        candidates.append(cast(RawCandidate, raw_item))
    return candidates


def _bounded_text(value: object, field: str, limit: int = 4_000) -> str:
    if not isinstance(value, str):
        raise CandidateValidationError(f"{field} must be a string")
    text = value.strip()
    if not text or len(text) > limit:
        raise CandidateValidationError(f"{field} must contain 1..{limit} characters")
    return text


def _raw_quotes(value: object) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise CandidateValidationError(
            f"quotes must be an array with at most {MAX_QUOTES_PER_CANDIDATE} items"
        )
    items = cast(list[object], value)
    if len(items) > MAX_QUOTES_PER_CANDIDATE:
        raise CandidateValidationError(
            f"quotes must be an array with at most {MAX_QUOTES_PER_CANDIDATE} items"
        )
    quotes: list[str] = []
    for item in items:
        if isinstance(item, str):
            quotes.append(_bounded_text(item, "quote", 8_000))
            continue
        if not isinstance(item, dict):
            raise CandidateValidationError(
                "quote objects may contain text/language only"
            )
        raw_item = cast(dict[object, object], item)
        if not all(isinstance(key, str) for key in raw_item):
            raise CandidateValidationError("quote field names must be strings")
        quote = cast(dict[str, object], raw_item)
        if set(quote) - {"text", "language", "lang"}:
            raise CandidateValidationError(
                "quote objects may contain text/language only"
            )
        quotes.append(_bounded_text(quote.get("text"), "quote.text", 8_000))
    return quotes


def _raw_aliases(value: object) -> list[dict[str, str]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise CandidateValidationError("aliases must be an array with at most 20 items")
    items = cast(list[object], value)
    if len(items) > 20:
        raise CandidateValidationError("aliases must be an array with at most 20 items")
    aliases: list[dict[str, str]] = []
    for item in items:
        if isinstance(item, str):
            aliases.append(
                {"text": _bounded_text(item, "alias", 1_000), "language": "und"}
            )
            continue
        if not isinstance(item, dict):
            raise CandidateValidationError(
                "alias must be string or text/language object"
            )
        raw_item = cast(dict[object, object], item)
        if not all(isinstance(key, str) for key in raw_item):
            raise CandidateValidationError("alias field names must be strings")
        alias = cast(dict[str, object], raw_item)
        if set(alias) - {"text", "language"}:
            raise CandidateValidationError(
                "alias must be string or text/language object"
            )
        aliases.append(
            {
                "text": _bounded_text(alias.get("text"), "alias.text", 1_000),
                "language": str(alias.get("language", "und"))[:32],
            }
        )
    return aliases


def _optional_rationale(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise CandidateValidationError("rationale must be a string")
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > 1_000:
        raise CandidateValidationError("rationale must contain at most 1000 characters")
    return cleaned


def _validate_candidate(index: int, candidate: RawCandidate) -> dict[str, object]:
    """Validate one candidate's schema and canonicalize its registry values."""
    kind = candidate.get("kind")
    if kind == "node":
        allowed = {
            "kind",
            "type",
            "statement",
            "quotes",
            "aliases",
            "never_initiate",
            "rationale",
            "sensitivity",
        }
        if set(candidate) - allowed:
            raise CandidateValidationError(
                f"node candidate {index} has unknown fields: {sorted(set(candidate) - allowed)}",
                "unknown_field",
            )
        never_initiate = candidate.get("never_initiate", False)
        if not isinstance(never_initiate, bool):
            raise CandidateValidationError("never_initiate must be boolean")
        raw_sens = candidate.get("sensitivity", "normal")
        if raw_sens not in {"normal", "crisis"}:
            raise CandidateValidationError("sensitivity must be 'normal' or 'crisis'")
        node_type = _registry_type(candidate, canonical_node_type)
        return {
            "kind": "node",
            "type": node_type,
            "statement": _bounded_text(candidate.get("statement"), "statement"),
            "raw_quotes": _raw_quotes(candidate.get("quotes")),
            "aliases": _raw_aliases(candidate.get("aliases")),
            "never_initiate": never_initiate,
            "sensitivity": raw_sens,
            "rationale": _optional_rationale(candidate.get("rationale")),
        }
    if kind == "edge":
        allowed = {"kind", "type", "src", "dst", "statement", "quotes", "rationale"}
        # Node-only fields the model copies onto edges, harmless only when empty.
        if candidate.get("aliases", []) == []:
            allowed.add("aliases")
        if candidate.get("never_initiate", False) is False:
            allowed.add("never_initiate")
        if set(candidate) - allowed:
            raise CandidateValidationError(
                f"edge candidate {index} has unknown fields: {sorted(set(candidate) - allowed)}",
                "unknown_field",
            )
        edge_type = _registry_type(candidate, canonical_edge_type)
        try:
            src = _bounded_text(candidate.get("src"), "src")
            dst = _bounded_text(candidate.get("dst"), "dst")
        except CandidateValidationError as error:
            raise CandidateValidationError(str(error), "endpoint_missing") from error
        return {
            "kind": "edge",
            "type": edge_type,
            "src": src,
            "dst": dst,
            "statement": _bounded_text(candidate.get("statement"), "statement"),
            "raw_quotes": _raw_quotes(candidate.get("quotes")),
            "rationale": _optional_rationale(candidate.get("rationale")),
        }
    raise CandidateValidationError(
        f"candidate {index} kind must be node or edge", "unknown_kind"
    )


def _registry_type(candidate: RawCandidate, canonical: Callable[[str], str]) -> str:
    text = _bounded_text(candidate.get("type"), "type", 100)
    try:
        return canonical(text)
    except ValueError as error:
        raise CandidateValidationError(str(error), "unknown_type") from error


def validate_candidates(candidates: Sequence[RawCandidate]) -> list[dict[str, object]]:
    """Validate complete candidate schema, rejecting the batch on any failure."""
    if len(candidates) > MAX_CANDIDATES:
        raise CandidateValidationError(f"candidate count exceeds {MAX_CANDIDATES}")
    return [
        _validate_candidate(index, candidate)
        for index, candidate in enumerate(candidates)
    ]


def _user_turns(turns: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    user_turns: list[Mapping[str, object]] = []
    for turn in turns:
        role = turn.get("role")
        text = turn.get("text")
        if role not in {"user", "assistant"} or not isinstance(text, str):
            raise CandidateValidationError("turns require valid role and text")
        if role == "user":
            user_turns.append(turn)
    return user_turns


_NON_ASSERTION = re.compile(
    r"\b(?:(?<!\bi )said|says|told me|(?<!\beu )(?<!\bcomo )disse|diz|falou|dijo|dice|me cont[oó])\b|"
    r"(?:^|\s)[\"“«‘'](?:i\b|eu\b|yo\b|me gusta|gosto de|please|could you|voc[eê]|¿?podr[ií]as)|"
    r"\b(?:(?:my \w+|he|she|they) (?:likes?|loves?|enjoys?|prefers?)|"
    r"(?:(?:meu|minha) \w+|ele|ela) (?:gosta|adora|prefere)|le gusta)\b",
    re.I,
)
_OTHER_GOAL = re.compile(
    r"\b(?:(?:my|our|their|user['’]s|mi|mis|minhas?|meus?)\s+\w+|he|she|they|ele|ela|[ée]l|ella)\s+"
    r"(?:(?:does(?:n['’]t| not)|no|n[aã]o)\s+)?(?:wants?|hopes?|plans?|would like|"
    r"quieren?|quisiera|quer|querem|gostaria|deseja|desea)\b", re.I,
)
_CONDITION = re.compile(r"\b(?:if|si(?=\s)|se eu|se tivesse|se fosse|se gostasse)\b", re.I)
_TOPIC_LIMIT = re.compile(
    r"\b(?:only (?:mention|discuss|bring up)|(?:s[oó]|apenas|s[oó]lo) (?:mencion[ae]|fal[ae]|habla))\b", re.I,
)
_PRIVACY_REQUEST = re.compile(
    r"(?:(?:(?:could|can|would) you )?(?:please )?(?:keep .+ private|"
    r"(?:never|not|do not|don['’]t) (?:bring up|mention|discuss) .+)|"
    r"(?:(?:voc[eê] )?(?:pode|poderia) )?(?:por favor,? )?(?:n[aã]o|nunca) (?:mencion[ae]r?|falar de) .+|"
    r"¿?(?:(?:puedes|podr[ií]as) )?(?:por favor,? )?(?:no|nunca) (?:menciones|mencionar|hablar de) .+)"
    r"[.!?]?", re.I,
)
_NEGATIVE = re.compile(
    r"n['’]t\b|\b(?:not|never|no longer|no siblings|(?:has|have|wants?|needs?) no|"
    r"cannot|can\s+not|unable|lacks?|rarely|seldom|hardly|stopped|ceases?|ceased|refuses?|fails?\s+to|"
    r"only child|dislikes?|hates?|avoids?|"
    r"n[aã]o|nunca|jam[aá]s|no me|no soy|no quiero|no tengo|no disfruto|odeio|odio)\b", re.I,
)
_DISCOURSE_NEG_PREFIX = re.compile(
    r"^\s*(?:no\s+(?:lo\s+)?s[eé]|n[aã]o\s+sei|i\s+(?:don['’]t|do\s+not)\s+know|no,|n[aã]o,)(?:\s*,\s*|\s+)",
    re.I,
)
_DISCOURSE_NEG_TAG = re.compile(
    r",\s*(?:¿?no\?|n[aã]o\s+[eé]\??|n[eé]\??)\s*$",
    re.I,
)
_COUNTERFACTUAL = re.compile(
    r"\b(?:would|could|compraria|comprar[ií]a|gostasse|gustara|gustase|tivesse|tuviera|tuviese|"
    r"fosse|fuera|fuese|pudiera|pudiese|quisiera|quisiese|har[ií]a|dir[ií]a|ser[ií]a|estar[ií]a|tendr[ií]a)\b|"
    r"\bif\s+i\s+(?:were|had|liked|loved|enjoyed|knew|could)\b",
    re.I,
)
_CONDITIONAL_STATEMENT = re.compile(r"\b(?:if|when|whenever)\b", re.I)


def _clause_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for match in CLAUSE_BREAK.finditer(text):
        spans.append((pos, match.start(), text[pos:match.start()]))
        pos = match.end()
    spans.append((pos, len(text), text[pos:]))
    return spans


def _strip_discourse_negation(clause: str) -> str:
    stripped = _DISCOURSE_NEG_TAG.sub("", clause)
    while True:
        updated = _DISCOURSE_NEG_PREFIX.sub("", stripped)
        if updated == stripped:
            break
        stripped = updated
    return stripped


def _evidence_rejection_reason(
    text: str, quote: str, candidate: Mapping[str, object], language: str,
) -> DropReason | None:
    """Return None when `quote` in `text` supports `candidate`, else a specific DropReason."""
    if not quote:
        return "evidence_unsupported"
    spans = _clause_spans(text)
    statement = str(candidate["statement"])
    negative = bool(_NEGATIVE.search(statement) or _TOPIC_LIMIT.search(statement))
    last_reason: DropReason | None = None
    search_from = 0
    while True:
        q_start = text.find(quote, search_from)
        if q_start < 0:
            break
        q_end = q_start + len(quote)
        search_from = q_start + 1
        overlapping = [
            idx
            for idx, (s_start, s_end, _seg) in enumerate(spans)
            if s_end > q_start and s_start < q_end
        ]
        if not overlapping:
            continue
        first_idx, last_idx = overlapping[0], overlapping[-1]
        span_start = spans[first_idx][0]
        span_end = spans[last_idx][1]
        clause = text[span_start:span_end]
        if SCENARIO.search(clause) or (
            first_idx > 0 and SCENARIO_INTRO.fullmatch(spans[first_idx - 1][2].strip())
        ):
            last_reason = "evidence_scenario"
            continue
        if _NON_ASSERTION.search(clause):
            last_reason = "evidence_attribution"
            continue
        if lost_qualifier(clause, statement):
            last_reason = "evidence_qualifier"
            continue
        if _OTHER_GOAL.search(clause) and (
            not _OTHER_GOAL.search(statement) or translation_conflict(clause, statement, "en")
        ):
            last_reason = "evidence_attribution"
            continue
        if _PRIVACY_REQUEST.fullmatch(clause.strip()):
            if candidate.get("never_initiate") is True:
                return None
            last_reason = "evidence_unsupported"
            continue
        if _DISCOURSE_NEG_TAG.sub("", clause).rstrip().endswith("?"):
            last_reason = "evidence_question"
            continue
        limit = _TOPIC_LIMIT.search(clause)
        cond_match = _CONDITION.search(clause)
        if cond_match and not limit:
            if _COUNTERFACTUAL.search(clause) or not _CONDITIONAL_STATEMENT.search(statement):
                last_reason = "evidence_condition"
                continue
            comma_pos = clause.find(",", cond_match.end())
            rel_q_end = q_end - span_start
            if comma_pos >= 0 and rel_q_end <= comma_pos:
                last_reason = "evidence_condition"
                continue
        polarity_clause = _strip_discourse_negation(clause)
        clause_neg = bool(
            _NEGATIVE.search(polarity_clause)
            or limit
            or standalone_no(polarity_clause, language)
        )
        if clause_neg == negative:
            return None
        last_reason = "evidence_polarity"
    return last_reason or "evidence_unsupported"


def _supports_statement(
    text: str, quote: str, candidate: Mapping[str, object], language: str,
) -> bool:
    return _evidence_rejection_reason(text, quote, candidate, language) is None


def _verify_candidate(
    candidate: Mapping[str, object],
    user_turns: Sequence[Mapping[str, object]],
    session_id: str,
    *,
    require_quotes: bool = True,
) -> ValidatedCandidate:
    quotes: list[GraphQuote] = []
    seen_quotes: set[tuple[int, str]] = set()
    for quote_text in cast(list[str], candidate.get("raw_quotes", [])):
        found = False
        matches: list[tuple[int, Mapping[str, object]]] = []
        last_reason: DropReason | None = None
        for turn_index, turn in enumerate(user_turns):
            text = str(turn["text"])
            if quote_text not in text:
                continue
            found = True
            reason = _evidence_rejection_reason(
                text, quote_text, candidate, str(turn.get("language", ""))
            )
            if reason is None:
                matches.append((turn_index, turn))
            else:
                last_reason = reason
        if not found:
            raise CandidateValidationError(
                f"quote is not verbatim in a user turn: {quote_text[:120]!r}",
                "quote_not_verbatim",
            )
        if len(matches) == 0:
            raise _UnsupportedEvidence(
                "quote needs one unambiguous personal assertion",
                last_reason or "evidence_unsupported",
            )
        if len(matches) > 1:
            raise _UnsupportedEvidence(
                "quote matches multiple turns ambiguously",
                "evidence_ambiguous",
            )
        matched_index, match = matches[0]
        dedupe_key = (matched_index, quote_text.strip().casefold())
        if dedupe_key in seen_quotes:
            continue
        seen_quotes.add(dedupe_key)
        quote: GraphQuote = {
            "text": quote_text,
            "language": str(match.get("language", "und")),
            "session_id": session_id,
        }
        if isinstance(match.get("id"), int):
            quote["turn_id"] = cast(int, match["id"])
        if isinstance(match.get("ts"), str):
            quote["observed_at"] = cast(str, match["ts"])
        raw_rationale = candidate.get("rationale")
        if isinstance(raw_rationale, str) and raw_rationale.strip():
            quote["rationale"] = raw_rationale.strip()[:1_000]
        quotes.append(quote)
    if require_quotes and not quotes:
        kind_name = str(candidate["kind"])
        raise CandidateValidationError(
            f"{kind_name} candidate requires at least one verbatim user quote",
            "quote_not_verbatim",
        )
    if candidate["kind"] == "node":
        aliases = [
            item for item in cast(list[dict[str, str]], candidate.get("aliases", []))
            if any(boundary_matches(item["text"], quote["text"]) for quote in quotes)
        ]
        aliases.extend(
            {"text": quote["text"], "language": quote["language"]} for quote in quotes
        )
        return {
            "kind": "node",
            "type": str(candidate["type"]),
            "statement": str(candidate["statement"]),
            "quotes": quotes,
            "aliases": aliases,
            "never_initiate": bool(candidate["never_initiate"]),
            "sensitivity": "crisis" if candidate.get("sensitivity") == "crisis" else "normal",
        }
    return {
        "kind": "edge",
        "type": str(candidate["type"]),
        "src": str(candidate["src"]),
        "dst": str(candidate["dst"]),
        "statement": str(candidate["statement"]),
        "quotes": quotes,
    }


def verify_quotes(
    candidates: Sequence[Mapping[str, object]],
    turns: Sequence[Mapping[str, object]],
    session_id: str,
    *,
    require_quotes: bool = True,
) -> list[ValidatedCandidate]:
    """Replace model quote metadata with exact user-turn provenance."""
    user_turns = _user_turns(turns)
    return [
        _verify_candidate(
            candidate, user_turns, session_id, require_quotes=require_quotes
        )
        for candidate in candidates
    ]


def _reference_keys(candidate: Mapping[str, object]) -> set[str]:
    """Every text an edge could use to point at this node candidate."""
    texts: list[object] = [candidate.get("statement")]
    for field_name in ("aliases", "quotes"):
        items = candidate.get(field_name)
        if isinstance(items, list):
            for item in cast(list[object], items):
                if isinstance(item, dict):
                    texts.append(cast(dict[object, object], item).get("text"))
                else:
                    texts.append(item)
    return {
        normalize_statement(text)
        for text in texts
        if isinstance(text, str) and text.strip()
    }


@dataclass(frozen=True)
class CandidateSelection:
    """The candidates valid on their own, and what was dropped and why."""

    kept: list[ValidatedCandidate]
    dropped: Counter[DropKey]
    first_error: CandidateValidationError | None


def select_candidates(
    candidates: Sequence[RawCandidate],
    turns: Sequence[Mapping[str, object]],
    session_id: str,
) -> CandidateSelection:
    """Keep each candidate that is valid on its own; never repair the others.

    An edge pointing at a dropped node goes with it, since it would otherwise
    attach to nothing or to a different node.
    """
    if len(candidates) > MAX_CANDIDATES:
        raise CandidateValidationError(f"candidate count exceeds {MAX_CANDIDATES}")
    user_turns = _user_turns(turns)
    valid: list[ValidatedCandidate] = []
    dropped: Counter[DropKey] = Counter()
    first_error: CandidateValidationError | None = None
    dropped_references: set[str] = set()
    for index, candidate in enumerate(candidates):
        try:
            valid.append(
                _verify_candidate(
                    _validate_candidate(index, candidate),
                    user_turns,
                    session_id,
                    require_quotes=True,
                )
            )
        except CandidateValidationError as error:
            raw_kind = candidate.get("kind")
            kind: DropKind = "unknown"
            if raw_kind == "node":
                kind = "node"
            elif raw_kind == "edge":
                kind = "edge"
            dropped[(kind, error.reason)] += 1
            if not isinstance(error, _UnsupportedEvidence):
                first_error = first_error or error
            if kind == "node":
                dropped_references |= _reference_keys(candidate)
    for candidate in valid:
        if candidate["kind"] == "node":
            dropped_references -= _reference_keys(candidate)
    kept: list[ValidatedCandidate] = []
    for candidate in valid:
        if (
            candidate["kind"] == "edge"
            and {
                normalize_statement(candidate["src"]),
                normalize_statement(candidate["dst"]),
            }
            & dropped_references
        ):
            dropped[("edge", "endpoint_dropped")] += 1
            continue
        kept.append(candidate)
    return CandidateSelection(kept=kept, dropped=dropped, first_error=first_error)


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_STANDALONE_YES_RE = re.compile(
    r"""^\s*["'`(\[]*yes[.!?"'`)\]]*\s*$""",
    re.IGNORECASE,
)


def _classify_judge_verdict(raw: str) -> Literal["yes", "no", "no_verdict"]:
    """Classify judge output into affirmative YES, explicit NO/other, or truncated/empty no_verdict."""
    lowered = raw.casefold()
    if "<think>" in lowered and "</think>" not in lowered:
        return "no_verdict"
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    if not cleaned:
        return "no_verdict"
    if _STANDALONE_YES_RE.match(cleaned) is not None:
        return "yes"
    return "no"


def _parse_judge_verdict(raw: str) -> bool:
    """Fail-closed verdict parser accepting only a complete affirmative YES answer."""
    return _classify_judge_verdict(raw) == "yes"


_cache_extraction_user = ContextVar("cache_extraction_user", default=False)
_before_extraction: ContextVar[Callable[[], None] | None] = ContextVar(
    "before_extraction", default=None,
)


class _RevokedExtractionLease(SessionLeaseRevokedError, ProviderNotAdmitted):
    """Keep the finalizer's lease outcome through provider error handling."""


def _extraction_guard(
    model: UserModel, session_id: str, lease_g: int | None,
    turns: Sequence[Mapping[str, object]], pending: Sequence[Mapping[str, object]],
) -> Callable[[], None]:
    from therapy.memory.store import pending_distillation_sources

    policy = resolve_background_dispatch(None, session_id)
    with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
        revision = owner_memory_revision(db)
    expected_turns = [
        (row.get("id"), row.get("ts"), row.get("language"), row["text"])
        for row in turns if row.get("role") == "user"
    ]
    expected_inbox = [
        (row["id"], row.get("source_turn_id"), row["text"]) for row in pending
    ]

    def validate() -> None:
        if resolve_background_dispatch(None, session_id) != policy:
            raise ProviderNotAdmitted("Background capture policy changed")
        identity = active_admitted_provider.get()
        if identity is not None and policy is not None:
            admit_provider(policy, identity, metadata_only_supported=True)
        with model._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute("BEGIN")
            if lease_g is not None and not db.execute(
                "SELECT 1 FROM sessions WHERE id=? AND lease_g=?", (session_id, lease_g)
            ).fetchone():
                raise _RevokedExtractionLease("lease revoked")
            if owner_memory_revision(db) != revision:
                raise ProviderNotAdmitted("Owner memory changed during extraction")
            patterns = [row[0] for row in db.execute("SELECT value FROM boundaries WHERE kind='never_store'")]
            live_turns = {tuple(row) for row in db.execute(
                "SELECT id, ts, language, text FROM turns WHERE session_id=? AND role='user'", (session_id,)
            )}
            links = {row["observation_id"]: row["turn_id"] for row in pending_distillation_sources(db, session_id)}
            live_inbox = {(row[0], links.get(row[0]), row[1]) for row in db.execute(
                "SELECT id, text FROM observation_inbox WHERE session_id=? AND processed_at IS NULL", (session_id,)
            )}
            if (
                not live_turns.issuperset(expected_turns)
                or not live_inbox.issuperset(expected_inbox)
                or any(boundary_matches(pattern, str(row[-1]))
                       for pattern in patterns for row in (*expected_turns, *expected_inbox))
            ):
                raise ProviderNotAdmitted("Distillation source revoked")

    return validate


async def extract_candidates(
    transcript: str, observations: list[str]
) -> list[RawCandidate]:
    """Call provider-agnostic extractor and parse strict JSON output."""
    system = EXTRACTION_PROMPT.format(
        types=", ".join(NODE_TYPES), edge_types=", ".join(EDGE_TYPES)
    )
    body = transcript
    folded_transcript = " ".join(transcript.casefold().split())
    unique_observations = [
        item
        for item in observations
        if item.strip()
        and " ".join(item.casefold().split()) not in folded_transcript
    ]
    if unique_observations:
        body += "\n\nSession observations:\n" + "\n".join(
            f"- {item}" for item in unique_observations
        )
    raw = await complete(
        system, body, max_tokens=4_000, operation=InteractionOperation.DISTILL,
        cache_user=_cache_extraction_user.get(),
        before_dispatch=_before_extraction.get(),
    )
    return parse_candidates(raw)


async def _judge_candidate_raw(
    claim_kind: Literal["node", "edge"], claim: Mapping[str, object],
    *, before_dispatch: Callable[[], None] | None = None,
) -> str:
    """Invoke the longitudinal judge LLM and return its raw completion text."""
    raw_quotes = claim.get("quotes")
    by_session: dict[str, list[tuple[int, str, str | None]]] = {}
    fallback_quotes: list[tuple[int, str, str | None]] = []
    rationales: list[str] = []
    seen_turns: set[tuple[str, int]] = set()
    if isinstance(raw_quotes, list):
        for orig_idx, item in enumerate(cast(list[object], raw_quotes)):
            if isinstance(item, dict):
                quote = cast(dict[object, object], item)
                text = quote.get("text")
                rat = quote.get("rationale")
                if isinstance(rat, str) and rat.strip() and rat.strip() not in rationales:
                    rationales.append(rat.strip()[:300])
                if isinstance(text, str) and text.strip():
                    sid = str(quote.get("session_id") or "")
                    turn_id = quote.get("turn_id")
                    if isinstance(turn_id, int):
                        source = (sid, turn_id)
                        if source in seen_turns:
                            continue
                        seen_turns.add(source)
                    cleaned = text.strip()[:300]
                    raw_obs = quote.get("observed_at")
                    obs = raw_obs.strip() if isinstance(raw_obs, str) and raw_obs.strip() else None
                    if sid:
                        by_session.setdefault(sid, []).append((orig_idx, cleaned, obs))
                    else:
                        fallback_quotes.append((orig_idx, cleaned, obs))
            elif isinstance(item, str) and item.strip():
                fallback_quotes.append((orig_idx, item.strip()[:300], None))
    # Sample at least one quote per contributing session before taking extras,
    # then restore chronological input order.
    selected: list[tuple[int, str, str | None]] = []
    max_judge_quotes = 6
    session_queues = [list(items) for items in by_session.values()]
    while session_queues and len(selected) < max_judge_quotes:
        next_round: list[list[tuple[int, str, str | None]]] = []
        for queue in session_queues:
            if queue and len(selected) < max_judge_quotes:
                selected.append(queue.pop(0))
            if queue:
                next_round.append(queue)
        session_queues = next_round
    for entry in fallback_quotes:
        if len(selected) >= max_judge_quotes:
            break
        selected.append(entry)
    selected.sort(key=lambda triple: triple[0])
    quote_texts = [text for _, text, _ in selected]
    quote_dates = [obs for _, _, obs in selected if obs is not None]
    payload_obj: dict[str, object] = {
        "kind": claim_kind,
        "statement": claim["statement"],
        "occurrences": claim["n_auditable_occurrences"],
        "sessions": claim["n_auditable_sessions"],
        "source": claim["source"],
        "quotes": quote_texts,
    }
    first_seen = claim.get("first_seen")
    if isinstance(first_seen, str) and first_seen.strip():
        payload_obj["first_seen"] = first_seen.strip()
    last_seen = claim.get("last_seen")
    if isinstance(last_seen, str) and last_seen.strip():
        payload_obj["last_seen"] = last_seen.strip()
    if quote_dates:
        payload_obj["quote_dates"] = quote_dates
    if rationales:
        payload_obj["rationales"] = rationales[:3]
    body = json.dumps(payload_obj, ensure_ascii=False)
    return await complete(
        JUDGMENT_PROMPT,
        body,
        max_tokens=128,
        operation=InteractionOperation.JUDGE,
        before_dispatch=before_dispatch,
    )


async def judge_candidate(
    claim_kind: Literal["node", "edge"], claim: Mapping[str, object]
) -> bool:
    """Default longitudinal judgment step after mechanical eligibility."""
    return _parse_judge_verdict(await _judge_candidate_raw(claim_kind, claim))


async def _extract_with_retry(
    extractor: Extractor,
    transcript: str,
    observations: list[str],
    turns: Sequence[Mapping[str, object]],
    session_id: str,
) -> list[ValidatedCandidate]:
    last_error: BaseException | None = None
    for attempt in range(MAX_EXTRACTION_ATTEMPTS):
        token = _cache_extraction_user.set(attempt > 0)
        try:
            raw = await extractor(transcript, observations)
            selection = select_candidates(raw, turns, session_id)
            _record_drops(selection.dropped, len(raw))
            if selection.first_error is not None and not selection.kept:
                raise selection.first_error
            verified = selection.kept
        except TimeoutError as error:
            _record_attempt("retry")
            last_error = error
        except CandidateValidationError as error:
            _record_validation_failure("schema")
            _record_attempt("invalid")
            last_error = error
        except json.JSONDecodeError as error:
            _record_validation_failure("json")
            _record_attempt("invalid")
            last_error = error
        except ValueError as error:
            _record_validation_failure("value")
            _record_attempt("invalid")
            last_error = error
        except Exception:
            _record_attempt("error")
            raise
        else:
            _record_attempt("success")
            return verified
        finally:
            _cache_extraction_user.reset(token)
        if attempt + 1 == MAX_EXTRACTION_ATTEMPTS:
            break
        delay = (0.05 * (2**attempt)) + random.uniform(0.0, 0.03)
        await asyncio.sleep(delay)
    if last_error is None:
        raise RuntimeError("extractor retry loop ended without result")
    raise last_error


async def graduate(
    model: UserModel,
    *,
    judger: Judger | None = None,
    lease: SessionLease | None = None,
) -> tuple[list[int], list[int]]:
    """Run explicit longitudinal judgment for eligible node and edge claims.

    A judgment can take the model a while, so a finalizer's lease can be gone by
    the time one comes back: each write is made under `lease` (C2 LD20).
    """
    judge = judger or judge_candidate
    proposed_nodes: list[int] = []
    proposed_edges: list[int] = []
    revision, candidates = await asyncio.to_thread(model.judgment_snapshot)

    class Withdrawn(ProviderNotAdmitted):
        pass

    def admit() -> None:
        with model._connect() as db:  # pyright: ignore[reportPrivateUsage]
            if owner_memory_revision(db) != revision:
                raise Withdrawn("Judgment evidence changed")

    for claim_kind, claim, observed_evidence_ids in candidates:
        claim_id = int(claim["id"])
        if claim_kind == "node" and (
            str(claim.get("type", "")) in NON_REFLECTION_NODE_TYPES
            or claim.get("sensitivity") == "crisis"
        ):
            continue
        if claim["status"] != "observation" or not model.is_eligible(claim):
            continue
        if not await asyncio.to_thread(model.judgment_needed, claim_kind, claim_id):
            continue
        observed_occurrences = int(claim["n_auditable_occurrences"])
        observed_sessions = int(claim["n_auditable_sessions"])
        try:
            await asyncio.to_thread(admit)
            if judger is None:
                raw = await _judge_candidate_raw(claim_kind, claim, before_dispatch=admit)
                verdict = _classify_judge_verdict(raw)
                if verdict == "no_verdict":
                    continue
                approved = verdict == "yes"
            else:
                approved = await judge(claim_kind, claim)
        except Withdrawn:
            break
        if approved:
            proposed = await asyncio.to_thread(
                partial(model.propose if claim_kind == "node" else model.propose_edge, claim_id),
                lease=lease,
                expected_evidence_ids=observed_evidence_ids,
                expected_revision=revision,
            )
            if proposed:
                (proposed_nodes if claim_kind == "node" else proposed_edges).append(
                    claim_id
                )
                _record_candidates("proposed", 1)
        else:
            deferred = await asyncio.to_thread(
                model.defer_proposal,
                claim_kind,
                claim_id,
                lease=lease,
                evidence_count=observed_occurrences,
                session_count=observed_sessions,
                evidence_ids=observed_evidence_ids,
                expected_evidence_ids=observed_evidence_ids,
                expected_revision=revision,
            )
            if deferred:
                _record_candidates("deferred", 1)
    return proposed_nodes, proposed_edges


def promote(
    model: UserModel,
    candidates: list[RawCandidate],
    session_id: str | None,
    *,
    turns: Sequence[Mapping[str, object]] = (),
) -> tuple[list[int], list[int]]:
    """Compatibility helper; production finalization uses `distill_session`."""
    if session_id is None:
        raise ValueError("session_id is required")
    validated = validate_candidates(candidates)
    verified = verify_quotes(validated, turns, session_id, require_quotes=True)
    _, nodes, edges = model.apply_distillation(
        session_id=session_id,
        extractor_version="compat-promote-v2",
        candidates=cast(list[Mapping[str, object]], verified),
        inbox_ids=[],
    )
    return nodes, edges


async def _extract_sources(
    extractor: Extractor,
    turns: Sequence[Mapping[str, object]],
    pending: list[dict[str, object]],
    session_id: str,
    *,
    depth: int = 0,
) -> tuple[list[ValidatedCandidate], list[int], ValueError | None]:
    try:
        verified = await _extract_with_retry(
            extractor,
            render_dialogue_memory_sources(turns),
            [str(row["text"]) for row in pending],
            turns,
            session_id,
        )
    except (CandidateValidationError, json.JSONDecodeError) as error:
        if (
            not isinstance(error, (_MalformedJSON, json.JSONDecodeError))
            or depth >= MAX_SPLIT_DEPTH
            or len(pending) < 2
            or any(row.get("source_turn_id") is None for row in pending)
        ):
            return [], [], error
        middle = len(pending) // 2
        candidates: list[ValidatedCandidate] = []
        consumed: list[int] = []
        failure: ValueError | None = None
        for batch in (pending[:middle], pending[middle:]):
            sources = {row["source_turn_id"] for row in batch}
            subset = [turn for turn in turns if turn.get("id") in sources]
            kept, ids, failed = await _extract_sources(
                extractor, subset, batch, session_id, depth=depth + 1
            )
            if len(candidates) + len(kept) > MAX_CANDIDATES:
                return (
                    candidates,
                    consumed,
                    CandidateValidationError(
                        f"candidate count exceeds {MAX_CANDIDATES}"
                    ),
                )
            candidates.extend(kept)
            consumed.extend(ids)
            failure = failure or failed
        return candidates, consumed, failure
    return (
        verified,
        [_required_int(row["id"], "observation_id") for row in pending],
        None,
    )


def _parse_resolution_output(raw: str) -> dict[int, dict[str, list[int]]]:
    text = _strip_json_fence(raw, unterminated_error="unterminated resolution JSON fence")
    unwrapped = _unwrap_json_array(
        text, wrapper_keys=_RESOLUTION_WRAPPER_KEYS, require_bare_key="index"
    )
    if unwrapped is not None:
        parsed: object = unwrapped
    else:
        if text.startswith("{"):
            text = _bare_objects(text)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise _MalformedJSON(f"invalid resolution JSON: {error.msg}") from error
    if not isinstance(parsed, list):
        raise _MalformedJSON("resolution root must be an array")
    out: dict[int, dict[str, list[int]]] = {}
    for entry in cast(list[object], parsed):
        if not isinstance(entry, dict):
            continue
        raw_entry = cast(dict[object, object], entry)
        idx = raw_entry.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            continue
        matches: list[int] = []
        raw_matches = raw_entry.get("matches", [])
        if isinstance(raw_matches, list):
            for item in cast(list[object], raw_matches):
                if isinstance(item, int) and not isinstance(item, bool):
                    matches.append(item)
        opposites: list[int] = []
        raw_opposites = raw_entry.get("opposites", [])
        if isinstance(raw_opposites, list):
            for item in cast(list[object], raw_opposites):
                if isinstance(item, int) and not isinstance(item, bool):
                    opposites.append(item)
        out[idx] = {"matches": matches, "opposites": opposites}
    return out


async def _default_resolve_candidates(
    items: Sequence[Mapping[str, object]],
) -> dict[int, dict[str, list[int]]]:
    body = json.dumps(list(items), ensure_ascii=False)
    try:
        raw = await complete(
            RESOLUTION_PROMPT,
            body,
            max_tokens=600,
            operation=InteractionOperation.DISTILL,
            before_dispatch=_before_extraction.get(),
        )
    except (
        ProviderNotAdmitted,
        SessionLeaseRevokedError,
        ProviderQuotaOrAuthError,
        InferenceRouteUnavailable,
    ):
        raise
    except Exception:
        _record_resolution("error")
        return {}
    try:
        return _parse_resolution_output(raw)
    except CandidateValidationError:
        logger.warning("claim resolution returned malformed output")
        _record_resolution("error")
        return {}


def _shortlist_entry(row: Mapping[str, object]) -> dict[str, object]:
    return {
        "id": int(cast(int, row["id"])),
        "type": str(row["type"]),
        "statement": str(row["statement"]),
        "status": str(row["status"]),
        "first_seen": str(row["first_seen"]),
    }


def _shortlist_targets(
    candidate_statement: str,
    existing: Sequence[Mapping[str, object]],
    *,
    embedder: EmbeddingBackend | None,
    data_dir: object,
    rejected_ids: frozenset[int] = frozenset(),
) -> list[dict[str, object]] | None:
    """Select bounded resolution targets with disjoint active and rejected budgets.

    Active targets (up to `RESOLUTION_ACTIVE_SHORTLIST_LIMIT`) and rejected
    guard targets (up to `RESOLUTION_REJECTED_SHORTLIST_LIMIT`) are ranked in
    separate pools so rejected rows cannot crowd out active merges and busy
    active graphs cannot crowd out rejected-claim resurrection guards.
    """
    total_budget = RESOLUTION_ACTIVE_SHORTLIST_LIMIT + RESOLUTION_REJECTED_SHORTLIST_LIMIT
    if len(existing) <= total_budget:
        return [_shortlist_entry(row) for row in existing]

    from pathlib import Path

    from therapy.inference.client import InferenceUnavailable

    try:
        backend = embedder or backend_for(data_dir if isinstance(data_dir, Path) else None)
        texts = [candidate_statement, *(str(row["statement"]) for row in existing)]
        vectors = backend.embed_documents(texts)
    except (InferenceUnavailable, RuntimeError, OSError, ValueError):
        return None
    if len(vectors) != len(texts):
        return None

    cand_vec = vectors[0]
    scored_active: list[tuple[float, int, Mapping[str, object]]] = []
    scored_rejected: list[tuple[float, int, Mapping[str, object]]] = []
    for idx, (row, vec) in enumerate(zip(existing, vectors[1:], strict=True)):
        row_id = int(cast(int, row["id"]))
        item = (cosine_similarity(cand_vec, vec), idx, row)
        if row_id in rejected_ids or str(row["status"]) == "rejected":
            scored_rejected.append(item)
        else:
            scored_active.append(item)

    scored_active.sort(key=lambda item: (-item[0], item[1]))
    scored_rejected.sort(key=lambda item: (-item[0], item[1]))
    selected = [
        *scored_active[:RESOLUTION_ACTIVE_SHORTLIST_LIMIT],
        *scored_rejected[:RESOLUTION_REJECTED_SHORTLIST_LIMIT],
    ]
    return [_shortlist_entry(row) for _, _, row in selected]


def _quotes_support_target(
    candidate: ValidatedNode,
    target_statement: str,
    user_turns: Sequence[Mapping[str, object]],
) -> bool:
    check_candidate: dict[str, object] = {
        "statement": target_statement,
        "never_initiate": candidate["never_initiate"],
    }
    turns_by_id = {
        int(cast(int, turn["id"])): turn
        for turn in user_turns
        if isinstance(turn.get("id"), int) and not isinstance(turn.get("id"), bool)
    }
    for quote in candidate["quotes"]:
        qtext = quote["text"]
        qlang = str(quote.get("language", ""))
        turn_id = quote.get("turn_id")
        matched_turn = turns_by_id.get(turn_id) if isinstance(turn_id, int) else None
        if matched_turn is not None:
            full_text = str(matched_turn.get("text", ""))
            if not _supports_statement(full_text, qtext, check_candidate, qlang):
                return False
            continue
        supporting = [
            turn
            for turn in user_turns
            if qtext in str(turn.get("text", ""))
            and _supports_statement(str(turn.get("text", "")), qtext, check_candidate, qlang)
        ]
        if not supporting:
            return False
    return True


async def _resolve_candidates(
    model: UserModel,
    candidates: list[ValidatedCandidate],
    turns: Sequence[Mapping[str, object]],
    *,
    resolver: Resolver | None,
    embedder: EmbeddingBackend | None,
) -> list[ValidatedCandidate]:
    model.revalidate_stale()
    user_only = [turn for turn in turns if turn.get("role") == "user"]
    existing_by_group: dict[tuple[str, ...], list[dict[str, object]]] = {}
    rejected_ids_by_group: dict[tuple[str, ...], frozenset[int]] = {}
    batch_items: list[dict[str, object]] = []
    shortlist_maps: dict[int, dict[int, dict[str, object]]] = {}

    def _is_rejected_row(row: Mapping[str, object]) -> bool:
        row_status = str(row["status"])
        return row_status == "rejected" or (
            row_status == "needs_revalidation"
            and model.node_had_status(int(cast(int, row["id"])), "rejected")
        )

    for index, candidate in enumerate(candidates):
        if candidate["kind"] != "node":
            continue
        node_type = candidate["type"]
        group_key = compatible_resolution_types(node_type)
        if group_key not in existing_by_group:
            rows = model.resolution_candidates(node_type)
            existing_by_group[group_key] = rows
            rejected_ids_by_group[group_key] = frozenset(
                int(cast(int, row["id"])) for row in rows if _is_rejected_row(row)
            )
        existing = existing_by_group[group_key]
        rejected_ids = rejected_ids_by_group[group_key]
        cand_key = normalize_statement(candidate["statement"])
        exact_rows = [row for row in existing if str(row["statement_key"]) == cand_key]
        if exact_rows:
            if any(int(cast(int, row["id"])) in rejected_ids for row in exact_rows):
                candidate["resolution_dropped"] = "dropped_rejected"
                _record_resolution("dropped_rejected")
                continue
            exact_row = exact_rows[0]
            if str(exact_row["type"]) == node_type:
                _record_resolution("exact")
                continue
            if model.candidate_blocked_for_resolution(
                node_type, candidate["statement"], candidate["quotes"]
            ):
                candidate["resolution_dropped"] = "dropped_changed"
                _record_resolution("dropped_changed")
                continue
            target_stmt = str(exact_row["statement"])
            if _quotes_support_target(candidate, target_stmt, user_only):
                candidate["resolved_target_id"] = int(cast(int, exact_row["id"]))
                candidate["resolved_target_statement"] = target_stmt
                continue
        if model.candidate_blocked_for_resolution(
            node_type, candidate["statement"], candidate["quotes"]
        ):
            candidate["resolution_dropped"] = "dropped_changed"
            _record_resolution("dropped_changed")
            continue
        if not existing:
            _record_resolution("new")
            continue
        shortlist = _shortlist_targets(
            candidate["statement"],
            existing,
            embedder=embedder,
            data_dir=model.data_dir,
            rejected_ids=rejected_ids,
        )
        if shortlist is None:
            _record_resolution("embedder_unavailable")
            if rejected_ids:
                candidate["resolution_dropped"] = "dropped_changed"
            continue
        shortlist_maps[index] = {int(cast(int, row["id"])): row for row in shortlist}
        batch_items.append(
            {
                "index": index,
                "type": node_type,
                "statement": candidate["statement"],
                "shortlist": [
                    {
                        "id": row["id"],
                        "type": row["type"],
                        "statement": row["statement"],
                    }
                    for row in shortlist
                ],
            }
        )
    if not batch_items:
        return candidates
    resolve_fn = resolver or _default_resolve_candidates
    try:
        decisions = await resolve_fn(batch_items)
    except (
        ProviderNotAdmitted,
        SessionLeaseRevokedError,
        ProviderQuotaOrAuthError,
        InferenceRouteUnavailable,
    ):
        raise
    except Exception:
        _record_resolution("error")
        return candidates

    def _is_currently_rejected(mid: int, cached_row: Mapping[str, object]) -> bool:
        if _is_rejected_row(cached_row):
            return True
        live = model.get_node(mid)
        if live is None:
            return False
        live_status = str(live["status"])
        return live_status == "rejected" or (
            live_status == "needs_revalidation"
            and model.node_had_status(mid, "rejected")
        )

    for item in batch_items:
        idx = int(cast(int, item["index"]))
        candidate = cast(ValidatedNode, candidates[idx])
        allowed = shortlist_maps[idx]
        decision = decisions.get(idx)
        if not isinstance(decision, Mapping):
            _record_resolution("new")
            continue
        raw_matches = decision.get("matches", [])
        raw_opposites = decision.get("opposites", [])
        matched_ids = [
            mid
            for mid in (
                cast(Sequence[object], raw_matches)
                if isinstance(raw_matches, Sequence) and not isinstance(raw_matches, str)
                else ()
            )
            if isinstance(mid, int) and not isinstance(mid, bool) and mid in allowed
        ]
        opposite_ids = [
            oid
            for oid in (
                cast(Sequence[object], raw_opposites)
                if isinstance(raw_opposites, Sequence) and not isinstance(raw_opposites, str)
                else ()
            )
            if isinstance(oid, int) and not isinstance(oid, bool) and oid in allowed
        ]
        if matched_ids:
            if any(_is_currently_rejected(mid, allowed[mid]) for mid in matched_ids):
                candidate["resolution_dropped"] = "dropped_rejected"
                _record_resolution("dropped_rejected")
                continue
            resolved = False
            for mid in sorted(
                matched_ids,
                key=lambda item_id: (str(allowed[item_id]["first_seen"]), item_id),
            ):
                target_stmt = str(allowed[mid]["statement"])
                if _quotes_support_target(candidate, target_stmt, user_only):
                    candidate["resolved_target_id"] = mid
                    candidate["resolved_target_statement"] = target_stmt
                    resolved = True
                    break
            if resolved:
                continue
            if opposite_ids:
                candidate["opposite_target_ids"] = opposite_ids
            _record_resolution("rejected_quote_gate")
            continue
        if opposite_ids:
            candidate["opposite_target_ids"] = opposite_ids
        _record_resolution("new")
    return candidates


async def distill_session(
    model: UserModel,
    turns: Sequence[Mapping[str, object]],
    session_id: str | None,
    *,
    extractor: Extractor | None = None,
    judger: Judger | None = None,
    resolver: Resolver | None = None,
    embedder: EmbeddingBackend | None = None,
    extractor_version: str = EXTRACTOR_VERSION,
    lease_g: int | None = None,
    preserve_observed_at: bool = False,
) -> DistillResult:
    """Distill one session idempotently, leaving failed source batches pending.

    `lease_g` is the finalizer's: the result is applied, and its claims graduated,
    only while the session still carries it (C2 LD20).
    """
    started = clock.now()
    run_id: str | None = None
    try:
        if session_id is None:
            raise ValueError("session_id is required")
        run_id = model.start_distillation_run(session_id, extractor_version)
        existing = model.distillation_run(run_id)
        pending = model.pending_observations(session_id, include_pending_sources=True)
        completed = existing if existing and existing["state"] == "succeeded" else None
        eligible = {
            turn["id"]
            for turn in turns
            if turn.get("role") == "user" and turn.get("id") is not None
        }
        if completed is not None:
            pending = [row for row in pending if row.get("source_turn_id") in eligible]
            sources = {row["source_turn_id"] for row in pending}
            turns = [turn for turn in turns if turn.get("id") in sources]
        if completed is not None and not pending:
            result = cast(dict[str, list[int]], completed.get("result", {}))
            promoted_nodes = [
                _required_int(item, "node_id") for item in result.get("node_ids", [])
            ]
            promoted_edges = [
                _required_int(item, "edge_id") for item in result.get("edge_ids", [])
            ]
            lease = None if lease_g is None else SessionLease(session_id, lease_g)
            proposed_nodes, proposed_edges = await graduate(
                model,
                judger=judger,
                lease=lease,
            )
            if proposed_nodes or proposed_edges:
                from therapy.knowledge.insight import InsightService

                use_llm_writer = (
                    (extractor is None or extractor is extract_candidates)
                    and os.environ.get("THERAPY_TEST_MODE") != "1"
                )
                insight_svc = InsightService(model)
                insight_svc.sync_proposals()
                if use_llm_writer:
                    with background_reply_source(model.data_dir, session_id):
                        await insight_svc.ensure_reflection_payloads_async(use_llm=True)
                else:
                    insight_svc.ensure_reflection_payloads()
            model.mark_distillation_graduated(
                session_id,
                extractor_version=extractor_version,
                lease=lease,
            )
            idempotent_result = DistillResult(
                run_id=run_id,
                promoted_nodes=promoted_nodes,
                promoted_edges=promoted_edges,
                proposed_nodes=proposed_nodes,
                proposed_edges=proposed_edges,
                processed_observations=[
                    _required_int(row["id"], "observation_id")
                    for row in model.pending_observations(
                        session_id, include_processed=True
                    )
                    if row.get("distillation_run_id") == run_id
                ],
            )
            _record_candidates("promoted", len(promoted_nodes) + len(promoted_edges))
            _record_run("success", idempotent=True)
            _record_duration("success", started)
            return idempotent_result
        if any(
            row.get("source_turn_id") is not None
            and row["source_turn_id"] not in eligible
            for row in pending
        ):
            raise ValueError("pending source outside eligible session turns")
        with background_reply_source(model.data_dir, session_id):
            guard = (
                await asyncio.to_thread(_extraction_guard, model, session_id, lease_g, turns, pending)
                if extractor is None or extractor is extract_candidates else None
            )
            token = _before_extraction.set(guard)
            try:
                verified, inbox_ids, failure = await _extract_sources(
                    extractor or extract_candidates, turns, pending, session_id
                )
                should_resolve = _resolve_claims_enabled() and (
                    resolver is not None
                    or extractor is None
                    or extractor is extract_candidates
                    or os.environ.get("THERAPY_DISTILL_RESOLVE_CLAIMS") is not None
                )
                if should_resolve and verified:
                    verified = await _resolve_candidates(
                        model,
                        verified,
                        turns,
                        resolver=resolver,
                        embedder=embedder,
                    )
            finally:
                _before_extraction.reset(token)
        if failure is not None and not inbox_ids:
            raise failure
        _record_candidates("candidate", len(verified))
        apply_drops: Counter[DropKey] = Counter()

        def drop_edge(reason: Literal["endpoint_unresolved", "self_loop"]) -> None:
            apply_drops[("edge", reason)] += 1

        try:
            run_id, node_ids, edge_ids = model.apply_distillation(
                session_id=session_id,
                extractor_version=extractor_version,
                candidates=cast(list[Mapping[str, object]], verified),
                inbox_ids=inbox_ids,
                lease_g=lease_g,
                on_dropped_edge=drop_edge,
                expected_run_id=run_id,
                preserve_observed_at=preserve_observed_at,
            )
        finally:
            _record_drops(apply_drops, len(verified))
        _record_candidates("promoted", len(node_ids) + len(edge_ids))
        with background_reply_source(model.data_dir, session_id):
            lease = None if lease_g is None else SessionLease(session_id, lease_g)
            proposed_nodes, proposed_edges = await graduate(
                model,
                judger=judger,
                lease=lease,
            )
            if proposed_nodes or proposed_edges:
                from therapy.knowledge.insight import InsightService

                use_llm_writer = (
                    (extractor is None or extractor is extract_candidates)
                    and os.environ.get("THERAPY_TEST_MODE") != "1"
                )
                insight_svc = InsightService(model)
                insight_svc.sync_proposals()
                if use_llm_writer:
                    with background_reply_source(model.data_dir, session_id):
                        await insight_svc.ensure_reflection_payloads_async(use_llm=True)
                else:
                    insight_svc.ensure_reflection_payloads()
            model.mark_distillation_graduated(
                session_id,
                extractor_version=extractor_version,
                lease=lease,
            )
        if failure is not None:
            raise failure
    except Exception as error:
        _record_run("error", idempotent=False)
        _record_duration("error", started)
        if run_id is not None and not isinstance(
            error,
            (
                SessionLeaseRevokedError,
                ProviderQuotaOrAuthError,
                InferenceRouteUnavailable,
            ),
        ):
            model.fail_distillation_run(run_id, error)
        raise
    result = DistillResult(
        run_id=run_id,
        promoted_nodes=node_ids,
        promoted_edges=edge_ids,
        proposed_nodes=proposed_nodes,
        proposed_edges=proposed_edges,
        processed_observations=inbox_ids,
    )
    _record_run("success", idempotent=False)
    _record_duration("success", started)
    return result


__all__ = [
    "CandidateValidationError",
    "DistillResult",
    "EXTRACTOR_VERSION",
    "extract_candidates",
    "graduate",
    "parse_candidates",
    "promote",
    "select_candidates",
    "validate_candidates",
    "verify_quotes",
    "distill_session",
]
