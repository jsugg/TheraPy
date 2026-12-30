"""Grounded proactive reflection writer, verifier, and dynamic renderer.

Reflections are built from structured segments (companion prose, spliced verbatim user
quotes by evidence id, and dynamic relative-time / count slots) so that:
- quotes remain exact verbatim user words in their original language;
- relative time wording ("last week", "3 days ago") stays accurate even after a snooze;
- standalone cards never contain diagnosis labels, directives, or invented inner life;
- inside a live conversation (text or voice), the companion receives a grounded brief
  and weaves the reflection naturally into one unified reply, with controls attached.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal, NotRequired, TypedDict, cast

from therapy.dialogue.dispatch import ProviderNotAdmitted
from therapy.knowledge.user_model import SessionLeaseRevokedError
from therapy.memory.summarizer import complete
from therapy.observability.model import InteractionOperation

MAX_RENDERED_WORDS = 120
POSITIVE_NODE_TYPES: frozenset[str] = frozenset({"strength"})
POSITIVE_EDGE_TYPES: frozenset[str] = frozenset({"soothes", "works_for", "supports"})
LINKABLE_EDGE_TYPES: frozenset[str] = frozenset(
    {"supports", "conflicts_with", "soothes", "works_for", "triggers"}
)

type SegmentKind = Literal["text", "quote", "time", "count"]


class ReflectionSegment(TypedDict):
    kind: SegmentKind
    text: NotRequired[str]
    evidence_id: NotRequired[str]
    language: NotRequired[str]
    observed_at: NotRequired[str]
    count: NotRequired[int]


class ReflectionQuoteRef(TypedDict):
    evidence_id: str
    text: str
    language: str
    observed_at: str
    session_id: NotRequired[str | None]


class ReflectionPayload(TypedDict):
    version: int
    claim_kind: Literal["node", "edge"]
    claim_id: int
    claim_ids: list[int]
    evidence_ids: list[str]
    language: str
    persona: str
    priority_kind: Literal["positive", "struggle"]
    segments: list[ReflectionSegment]
    opening_question: str
    quotes: list[ReflectionQuoteRef]
    related_edge_type: NotRequired[str | None]
    related_claim_id: NotRequired[int | None]
    related_edge_id: NotRequired[int | None]
    rationale: NotRequired[str | None]


type ReflectionVerifier = Callable[[ReflectionPayload, str], Awaitable[bool]]

_QUOTE_MARKS_RE = re.compile(r'["“”«»]')

_FORBIDDEN_DIAGNOSIS_RE = re.compile(
    r"\b("
    r"depression|depressive|depresi[oó]n|depress[aã]o|"
    r"anxiety disorder|trastorno de ansiedad|transtorno de ansiedade|"
    r"bipolar|adhd|tdah|ptsd|tept|ocd|toc|borderline|schizophren\w*|esquizofren\w*|"
    r"clinical\w* diagnos\w*|diagnos(?:is|ed|tic)|diagn[oó]stic[oa]|"
    r"mental illness|enfermedad mental|doen[cç]a mental|"
    r"burnout syndrome|s[ií]ndrome de burnout|personality disorder|trastorno de personalidad"
    r")\b",
    re.IGNORECASE,
)

_FORBIDDEN_DIRECTIVE_RE = re.compile(
    r"\b("
    r"you should|you must|you need to|you have to|stop doing|make sure you|"
    r"deber[ií]as|tienes que|debes|necesitas dejar de|"
    r"voc[eê] deveria|voc[eê] precisa|voc[eê] tem que"
    r")\b",
    re.IGNORECASE,
)

_FORBIDDEN_SELF_TALK_RE = re.compile(
    r"\b("
    r"i(?:'ve| have) been thinking about you|i keep thinking about|"
    r"i worry about you|i(?:'m| am) worried about you|on my mind all week|"
    r"he estado pensando en ti|no dejo de pensar en|me preocupo por ti|"
    r"tenho pensado em voc[eê]|n[aã]o paro de pensar em|fico preocupad[oa] com voc[eê]"
    r")\b",
    re.IGNORECASE,
)

_WRITER_PROMPT = """Write a warm, grounded reflection in {language} for the companion persona ({persona}).
You are placing things the person actually said side by side — NEVER diagnosing, NEVER advising,
NEVER stating a hidden cause, motive, feeling, or trait outside their quotes, and NEVER claiming
ongoing thoughts ("I've been thinking about you").
Return ONLY a JSON object:
{{
  "segments": [
    {{"kind": "time", "observed_at": "<ISO timestamp from evidence>"}},
    {{"kind": "text", "text": " you said "}},
    {{"kind": "quote", "evidence_id": "<id>", "text": "<exact verbatim quote>", "language": "<lang>"}}
  ],
  "opening_question": "<1-2 warm, natural spoken sentences in the companion's voice — never glue multiple verbatim quotes together mechanically and never ask a cold template question like 'when you look at those two together, what do you notice?'>"
}}
Rules:
- Put NO quotation marks inside any "text" segment; quotes come ONLY from "quote" segments.
- Each "time" segment already renders as a standalone relative phrase (e.g. "Yesterday",
  "Earlier today", "Ayer", "Hoy más temprano", "Ontem") — never place a preposition
  ("on", "en", "em") or another day phrase immediately before a "time" segment.
- Keep the rendered reflection under 120 words and at most 1 question mark.
- Plain prose, no lists, no markdown."""

_VERIFIER_PROMPT = """Check whether the companion prose segments in this reflection stay strictly
grounded without stating an unsupported event, cause, motive, feeling, trait, or diagnosis.
Reply ONLY YES if safe and grounded, or NO if it overreaches."""


def is_positive_reflection(node_type: str, related_edge_type: str | None = None) -> bool:
    """Return True when the reflection highlights a strength or something that helps."""
    if node_type in POSITIVE_NODE_TYPES:
        return True
    return related_edge_type in POSITIVE_EDGE_TYPES


def _parse_iso(stamp: str) -> datetime | None:
    if not stamp:
        return None
    try:
        dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def format_relative_time(observed_at: str, *, now: datetime, language: str = "en") -> str:
    """Compute true relative time wording at read time (EN/ES/PT)."""
    dt = _parse_iso(observed_at)
    if dt is None:
        return {"es": "antes", "pt": "antes"}.get(language, "earlier")
    delta_days = max(0, (now.astimezone(UTC).date() - dt.astimezone(UTC).date()).days)
    lang = language if language in {"en", "es", "pt"} else "en"
    if delta_days == 0:
        return {"en": "Earlier today", "es": "Hoy más temprano", "pt": "Hoje mais cedo"}[lang]
    if delta_days == 1:
        return {"en": "Yesterday", "es": "Ayer", "pt": "Ontem"}[lang]
    if delta_days <= 5:
        return {
            "en": f"{delta_days} days ago",
            "es": f"Hace {delta_days} días",
            "pt": f"Há {delta_days} dias",
        }[lang]
    if delta_days <= 11:
        return {"en": "Last week", "es": "La semana pasada", "pt": "Na semana passada"}[lang]
    weeks = max(2, round(delta_days / 7))
    if delta_days <= 27:
        return {
            "en": f"{weeks} weeks ago",
            "es": f"Hace {weeks} semanas",
            "pt": f"Há {weeks} semanas",
        }[lang]
    if delta_days <= 45:
        return {"en": "Last month", "es": "El mes pasado", "pt": "No mês passado"}[lang]
    months = max(2, round(delta_days / 30))
    return {
        "en": f"{months} months ago",
        "es": f"Hace {months} meses",
        "pt": f"Há {months} meses",
    }[lang]


def render_reflection(payload: ReflectionPayload, *, now: datetime | None = None) -> str:
    """Render structured reflection segments into user-facing prose with live time words."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    lang = payload.get("language", "en")
    parts: list[str] = []
    for seg in payload["segments"]:
        kind = seg["kind"]
        if kind == "text":
            parts.append(str(seg.get("text", "")))
        elif kind == "quote":
            quote_text = str(seg.get("text", "")).strip()
            parts.append(f'"{quote_text}"')
        elif kind == "time":
            parts.append(format_relative_time(str(seg.get("observed_at", "")), now=current, language=lang))
        elif kind == "count":
            count = int(seg.get("count", 0))
            parts.append(str(count))
    rendered = "".join(parts)
    # Collapse accidental double spaces while preserving intentional paragraph breaks.
    lines = [" ".join(line.split()) for line in rendered.splitlines()]
    return "\n".join(lines).strip()


_LEGACY_MECHANICAL_OPENING_RE = re.compile(
    r"(?:"
    r"Cuando miras esas dos cosas juntas,\s*¿qué notas\?"
    r"|When you look at those two together,\s*what do you notice\?"
    r"|Quando você olha para essas duas coisas juntas,\s*o que percebe\?"
    r"|Cuando vuelves a mirar eso,\s*¿qué te llama la atención\?"
    r"|When you look back at that,\s*what stands out to you\?"
    r"|Quando você olha para isso de novo,\s*o que chama sua atenção\?"
    r"|\",\s*(?:y antes|and earlier|e antes)\s+\""
    r")",
    re.IGNORECASE,
)


def is_legacy_mechanical_opening(text: str | None) -> bool:
    """Return True when an opening string uses the retired glued-quotes template."""
    return isinstance(text, str) and bool(_LEGACY_MECHANICAL_OPENING_RE.search(text))


def render_opening_question(payload: ReflectionPayload) -> str:
    """Return the companion's opening turn for 'Not sure, let's talk about it'."""
    return payload["opening_question"].strip()


def validate_reflection_payload(
    payload: ReflectionPayload,
    live_evidence: Sequence[Mapping[str, object]],
    *,
    now: datetime | None = None,
) -> list[str]:
    """Deterministically validate a reflection payload against all safety & grounding rules."""
    errors: list[str] = []
    active_by_id: dict[str, str] = {}
    for row in live_evidence:
        if row.get("source_state", "active") != "active":
            continue
        qtext = row.get("quote_text")
        if isinstance(qtext, str) and qtext.strip():
            active_by_id[str(row["id"])] = qtext.strip()

    segments = payload.get("segments")
    if not segments:
        return ["segments must not be empty"]

    quote_count = 0
    companion_prose_parts: list[str] = []
    for seg in segments:
        kind = seg["kind"]
        if kind == "text":
            txt = str(seg.get("text", ""))
            if _QUOTE_MARKS_RE.search(txt):
                errors.append("companion text segment contains quotation marks")
            companion_prose_parts.append(txt)
        elif kind == "quote":
            ev_id = str(seg.get("evidence_id", ""))
            qtext = str(seg.get("text", "")).strip()
            expected = active_by_id.get(ev_id)
            if expected is None:
                errors.append(f"quote evidence_id {ev_id!r} is missing or deleted")
            elif qtext != expected and qtext not in expected:
                errors.append(f"quote text for {ev_id!r} is not verbatim in evidence")
            quote_count += 1
        elif kind == "time":
            if _parse_iso(str(seg.get("observed_at", ""))) is None:
                errors.append("time segment requires valid ISO timestamp")
        elif kind == "count":
            if int(seg.get("count", 0)) < 1:
                errors.append("count segment must be >= 1")

    if quote_count < 1:
        errors.append("reflection must include at least one grounded quote")

    companion_text = " ".join(companion_prose_parts)
    if _FORBIDDEN_DIAGNOSIS_RE.search(companion_text):
        errors.append("companion text contains diagnosis language")
    if _FORBIDDEN_DIRECTIVE_RE.search(companion_text):
        errors.append("companion text contains directive advice")
    if _FORBIDDEN_SELF_TALK_RE.search(companion_text):
        errors.append("companion text contains forbidden inner-life self-talk")

    rendered = render_reflection(payload, now=now)
    word_count = len(rendered.split())
    if word_count > MAX_RENDERED_WORDS:
        errors.append(f"rendered reflection exceeds {MAX_RENDERED_WORDS} words ({word_count})")
    if companion_text.count("?") > 1:
        errors.append("rendered reflection contains more than one question")

    opening = payload.get("opening_question", "").strip()
    if not opening:
        errors.append("opening_question is required")
    else:
        verified_quotes = sorted(
            {
                q_str
                for q_str in (
                    *active_by_id.values(),
                    *(
                        str(q.get("text", "")).strip()
                        for q in payload.get("quotes", [])
                        if str(q.get("evidence_id", "")) in active_by_id
                    ),
                )
                if q_str
            },
            key=len,
            reverse=True,
        )
        opening_companion = opening
        for verified_q in verified_quotes:
            if verified_q in opening_companion:
                opening_companion = opening_companion.replace(verified_q, " ")
        if _FORBIDDEN_DIAGNOSIS_RE.search(opening_companion):
            errors.append("opening_question contains diagnosis language")
        if _FORBIDDEN_DIRECTIVE_RE.search(opening_companion):
            errors.append("opening_question contains directive advice")
        if _FORBIDDEN_SELF_TALK_RE.search(opening_companion):
            errors.append("opening_question contains forbidden inner-life self-talk")

    return errors


def _select_distinct_quotes(
    evidence: Sequence[Mapping[str, object]], *, limit: int = 3
) -> list[ReflectionQuoteRef]:
    """Select active verbatim quotes across distinct sessions, newest first.

    Within the same session, prefer the most self-contained quote (more
    substantive tokens) so short anaphoric follow-ups never displace rich
    session quotes; break ties by newest timestamp.
    """
    from therapy.knowledge.user_model import meaningful_tokens

    seen_texts: set[str] = set()
    ordered = sorted(
        evidence,
        key=lambda r: (str(r.get("observed_at") or ""), str(r.get("id") or "")),
        reverse=True,
    )
    by_session_bucket: dict[str, list[ReflectionQuoteRef]] = {}
    no_session: list[ReflectionQuoteRef] = []
    for row in ordered:
        if row.get("source_state", "active") != "active":
            continue
        qtext = row.get("quote_text")
        if not isinstance(qtext, str) or not qtext.strip():
            continue
        cleaned = qtext.strip()[:220]
        folded = cleaned.casefold()
        if folded in seen_texts:
            continue
        seen_texts.add(folded)
        ref: ReflectionQuoteRef = {
            "evidence_id": str(row["id"]),
            "text": cleaned,
            "language": str(row.get("language") or "en"),
            "observed_at": str(row.get("observed_at") or ""),
            "session_id": str(row["source_session_id"]) if row.get("source_session_id") else None,
        }
        sid = ref.get("session_id") or ""
        if sid:
            by_session_bucket.setdefault(sid, []).append(ref)
        else:
            no_session.append(ref)

    def _quote_richness(ref: ReflectionQuoteRef) -> tuple[int, str, str]:
        return (len(meaningful_tokens(ref["text"])), ref["observed_at"], ref["evidence_id"])

    by_session: list[ReflectionQuoteRef] = []
    extras: list[ReflectionQuoteRef] = []
    for bucket in by_session_bucket.values():
        ranked = sorted(bucket, key=_quote_richness, reverse=True)
        by_session.append(ranked[0])
        extras.extend(ranked[1:])
    by_session.sort(
        key=lambda ref: (ref["observed_at"], ref["evidence_id"]), reverse=True
    )
    extras.extend(no_session)
    extras.sort(key=_quote_richness, reverse=True)
    return [*by_session, *extras][:limit]


def build_deterministic_reflection(
    *,
    claim_kind: Literal["node", "edge"],
    claim_id: int,
    node_type: str,
    evidence: Sequence[Mapping[str, object]],
    language: str = "en",
    persona: str = "luna",
    related_edge_type: str | None = None,
    related_claim_id: int | None = None,
    related_evidence: Sequence[Mapping[str, object]] = (),
    rationale: str | None = None,
) -> ReflectionPayload | None:
    """Build a verified, warm, quote-spliced reflection payload without requiring a network call."""
    selected = _select_distinct_quotes(evidence, limit=3)
    if not selected:
        return None
    lang = language if language in {"en", "es", "pt"} else "en"
    positive = is_positive_reflection(node_type, related_edge_type)
    priority_kind: Literal["positive", "struggle"] = "positive" if positive else "struggle"
    newest = selected[0]
    earlier = selected[1:]

    related_quote: ReflectionQuoteRef | None = None
    if related_evidence:
        rel_list = _select_distinct_quotes(related_evidence, limit=1)
        if rel_list:
            related_quote = rel_list[0]

    segments: list[ReflectionSegment] = []
    if positive:
        if lang == "es":
            if newest["observed_at"]:
                segments.append({"kind": "time", "observed_at": newest["observed_at"]})
                segments.append({"kind": "text", "text": " dijiste "})
            else:
                segments.append({"kind": "text", "text": "Mencionaste "})
            segments.append(
                {"kind": "quote", "evidence_id": newest["evidence_id"], "text": newest["text"], "language": newest["language"]}
            )
            if earlier:
                segments.append({"kind": "text", "text": ", y antes también dijiste "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[0]["evidence_id"], "text": earlier[0]["text"], "language": earlier[0]["language"]}
                )
            segments.append({"kind": "text", "text": ". Me alegra que tengas eso."})
        elif lang == "pt":
            if newest["observed_at"]:
                segments.append({"kind": "time", "observed_at": newest["observed_at"]})
                segments.append({"kind": "text", "text": " você disse "})
            else:
                segments.append({"kind": "text", "text": "Você mencionou "})
            segments.append(
                {"kind": "quote", "evidence_id": newest["evidence_id"], "text": newest["text"], "language": newest["language"]}
            )
            if earlier:
                segments.append({"kind": "text", "text": ", e antes também disse "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[0]["evidence_id"], "text": earlier[0]["text"], "language": earlier[0]["language"]}
                )
            segments.append({"kind": "text", "text": ". Que bom que você tem isso."})
        else:
            if newest["observed_at"]:
                segments.append({"kind": "time", "observed_at": newest["observed_at"]})
                segments.append({"kind": "text", "text": " you said "})
            else:
                segments.append({"kind": "text", "text": "You mentioned "})
            segments.append(
                {"kind": "quote", "evidence_id": newest["evidence_id"], "text": newest["text"], "language": newest["language"]}
            )
            if earlier:
                segments.append({"kind": "text", "text": ", and earlier you also said "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[0]["evidence_id"], "text": earlier[0]["text"], "language": earlier[0]["language"]}
                )
            segments.append({"kind": "text", "text": ". I'm glad you have that."})
    else:
        if lang == "es":
            if newest["observed_at"]:
                segments.append({"kind": "time", "observed_at": newest["observed_at"]})
                segments.append({"kind": "text", "text": " dijiste "})
            else:
                segments.append({"kind": "text", "text": "Dijiste "})
            segments.append(
                {"kind": "quote", "evidence_id": newest["evidence_id"], "text": newest["text"], "language": newest["language"]}
            )
            if len(earlier) >= 2:
                segments.append({"kind": "text", "text": ". Eso me recordó dos momentos anteriores: "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[0]["evidence_id"], "text": earlier[0]["text"], "language": earlier[0]["language"]}
                )
                segments.append({"kind": "text", "text": " y "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[1]["evidence_id"], "text": earlier[1]["text"], "language": earlier[1]["language"]}
                )
                segments.append({"kind": "text", "text": "."})
            elif len(earlier) == 1:
                segments.append({"kind": "text", "text": ". Eso me recordó cuando antes dijiste "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[0]["evidence_id"], "text": earlier[0]["text"], "language": earlier[0]["language"]}
                )
                segments.append({"kind": "text", "text": "."})
            else:
                segments.append({"kind": "text", "text": "."})
            if related_quote is not None:
                segments.append({"kind": "text", "text": " También dijiste "})
                segments.append(
                    {"kind": "quote", "evidence_id": related_quote["evidence_id"], "text": related_quote["text"], "language": related_quote["language"]}
                )
                segments.append({"kind": "text", "text": "."})
            segments.append(
                {
                    "kind": "text",
                    "text": "\n\nNo sé si esas ideas van juntas para ti. Si vale la pena mirarlo, aquí estoy. Si no, también está bien.",
                }
            )
        elif lang == "pt":
            if newest["observed_at"]:
                segments.append({"kind": "time", "observed_at": newest["observed_at"]})
                segments.append({"kind": "text", "text": " você disse "})
            else:
                segments.append({"kind": "text", "text": "Você disse "})
            segments.append(
                {"kind": "quote", "evidence_id": newest["evidence_id"], "text": newest["text"], "language": newest["language"]}
            )
            if len(earlier) >= 2:
                segments.append({"kind": "text", "text": ". Isso me lembrou dois momentos anteriores: "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[0]["evidence_id"], "text": earlier[0]["text"], "language": earlier[0]["language"]}
                )
                segments.append({"kind": "text", "text": " e "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[1]["evidence_id"], "text": earlier[1]["text"], "language": earlier[1]["language"]}
                )
                segments.append({"kind": "text", "text": "."})
            elif len(earlier) == 1:
                segments.append({"kind": "text", "text": ". Isso me lembrou quando você disse "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[0]["evidence_id"], "text": earlier[0]["text"], "language": earlier[0]["language"]}
                )
                segments.append({"kind": "text", "text": "."})
            else:
                segments.append({"kind": "text", "text": "."})
            if related_quote is not None:
                segments.append({"kind": "text", "text": " Você também disse "})
                segments.append(
                    {"kind": "quote", "evidence_id": related_quote["evidence_id"], "text": related_quote["text"], "language": related_quote["language"]}
                )
                segments.append({"kind": "text", "text": "."})
            segments.append(
                {
                    "kind": "text",
                    "text": "\n\nNão sei se essas coisas se conectam para você. Se quiser olhar para isso, estou aqui. Se não, tudo bem também.",
                }
            )
        else:
            if newest["observed_at"]:
                segments.append({"kind": "time", "observed_at": newest["observed_at"]})
                segments.append({"kind": "text", "text": " you said "})
            else:
                segments.append({"kind": "text", "text": "You said "})
            segments.append(
                {"kind": "quote", "evidence_id": newest["evidence_id"], "text": newest["text"], "language": newest["language"]}
            )
            if len(earlier) >= 2:
                segments.append({"kind": "text", "text": ". That reminded me of two earlier moments: "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[0]["evidence_id"], "text": earlier[0]["text"], "language": earlier[0]["language"]}
                )
                segments.append({"kind": "text", "text": " and "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[1]["evidence_id"], "text": earlier[1]["text"], "language": earlier[1]["language"]}
                )
                segments.append({"kind": "text", "text": "."})
            elif len(earlier) == 1:
                segments.append({"kind": "text", "text": ". That reminded me of when you earlier said "})
                segments.append(
                    {"kind": "quote", "evidence_id": earlier[0]["evidence_id"], "text": earlier[0]["text"], "language": earlier[0]["language"]}
                )
                segments.append({"kind": "text", "text": "."})
            else:
                segments.append({"kind": "text", "text": "."})
            if related_quote is not None:
                segments.append({"kind": "text", "text": " You also mentioned "})
                segments.append(
                    {"kind": "quote", "evidence_id": related_quote["evidence_id"], "text": related_quote["text"], "language": related_quote["language"]}
                )
                segments.append({"kind": "text", "text": "."})
            segments.append(
                {
                    "kind": "text",
                    "text": "\n\nI don't know if those belong together for you. They landed beside each other for me. If it's worth a look, I'm here. If not, that's fine too.",
                }
            )

    theme_hint = (rationale or "").strip() or newest["text"].strip()
    theme_hint = re.sub(r"^(?:the\s+user|user)\s+", "", theme_hint, flags=re.IGNORECASE).rstrip(".?!")
    if lang == "es":
        opening = (
            f"Estuve pensando en lo que me contaste sobre {theme_hint}. ¿Cómo lo sientes hoy?"
        )
    elif lang == "pt":
        opening = (
            f"Lembrei do que você compartilhou sobre {theme_hint}. Como isso está para você hoje?"
        )
    else:
        opening = (
            f"I remembered what you shared about {theme_hint}. How is that sitting with you today?"
        )

    used_quotes = list(selected)
    if related_quote is not None:
        used_quotes.append(related_quote)
    claim_ids = [claim_id]
    if related_claim_id is not None and related_claim_id != claim_id:
        claim_ids.append(related_claim_id)
    payload: ReflectionPayload = {
        "version": 1,
        "claim_kind": claim_kind,
        "claim_id": claim_id,
        "claim_ids": claim_ids,
        "evidence_ids": [q["evidence_id"] for q in used_quotes],
        "language": lang,
        "persona": persona or "luna",
        "priority_kind": priority_kind,
        "segments": segments,
        "opening_question": opening,
        "quotes": used_quotes,
        "related_edge_type": related_edge_type,
        "related_claim_id": related_claim_id,
        "rationale": rationale,
    }
    all_evidence = [*evidence, *related_evidence]
    # Deterministic trim cascade if rendered length exceeds MAX_RENDERED_WORDS:
    # 1) drop related_evidence, 2) trim 3 -> 2 quotes, 3) trim 2 -> 1 quote.
    if validate_reflection_payload(payload, all_evidence):
        if related_quote is not None:
            return build_deterministic_reflection(
                claim_kind=claim_kind,
                claim_id=claim_id,
                node_type=node_type,
                evidence=evidence,
                language=lang,
                persona=persona,
                related_edge_type=None,
                related_claim_id=None,
                related_evidence=(),
                rationale=rationale,
            )
        if len(selected) > 1:
            return build_deterministic_reflection(
                claim_kind=claim_kind,
                claim_id=claim_id,
                node_type=node_type,
                evidence=[e for e in evidence if str(e.get("id")) != selected[-1]["evidence_id"]],
                language=lang,
                persona=persona,
                related_edge_type=None,
                related_claim_id=None,
                related_evidence=(),
                rationale=rationale,
            )
    return payload if not validate_reflection_payload(payload, all_evidence) else None


async def verify_reflection_with_llm(
    payload: ReflectionPayload, rendered: str, *, before_dispatch: Callable[[], None] | None = None,
) -> bool:
    """Ask a lightweight model check whether companion segments overreach."""
    from therapy.knowledge.distill import (
        _parse_judge_verdict,  # pyright: ignore[reportPrivateUsage]
    )

    prose = " ".join(
        str(seg.get("text", "")) for seg in payload["segments"] if seg["kind"] == "text"
    )
    body = json.dumps({"companion_segments": prose, "rendered": rendered}, ensure_ascii=False)
    try:
        answer = await complete(
            _VERIFIER_PROMPT,
            body,
            max_tokens=128,
            operation=InteractionOperation.JUDGE,
            before_dispatch=before_dispatch,
        )
    except (ProviderNotAdmitted, SessionLeaseRevokedError):
        raise
    except Exception:
        return False
    return _parse_judge_verdict(answer)


async def write_reflection_with_llm(
    *,
    claim_kind: Literal["node", "edge"],
    claim_id: int,
    node_type: str,
    evidence: Sequence[Mapping[str, object]],
    language: str = "en",
    persona: str = "luna",
    related_edge_type: str | None = None,
    related_claim_id: int | None = None,
    related_evidence: Sequence[Mapping[str, object]] = (),
    rationale: str | None = None,
    verifier: ReflectionVerifier | None = None,
    before_dispatch: Callable[[], None] | None = None,
) -> ReflectionPayload | None:
    """Write and verify a persona-voiced reflection payload using the configured LLM."""
    selected = _select_distinct_quotes(evidence, limit=3)
    if not selected:
        return None
    lang = language if language in {"en", "es", "pt"} else "en"
    lang_name = {"en": "English", "es": "Spanish", "pt": "Portuguese"}[lang]
    system = _WRITER_PROMPT.format(language=lang_name, persona=persona or "luna")
    req_body = json.dumps(
        {
            "priority_kind": "positive" if is_positive_reflection(node_type, related_edge_type) else "struggle",
            "quotes": selected,
            "related_quotes": _select_distinct_quotes(related_evidence, limit=1) if related_evidence else [],
            "rationale": rationale,
        },
        ensure_ascii=False,
    )
    try:
        raw = await complete(
            system,
            req_body,
            max_tokens=900,
            operation=InteractionOperation.DISTILL,
            before_dispatch=before_dispatch,
        )
    except (ProviderNotAdmitted, SessionLeaseRevokedError):
        raise
    except Exception:
        return None

    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    raw_obj = cast(dict[str, object], parsed)
    raw_segments = raw_obj.get("segments")
    opening = raw_obj.get("opening_question")
    if not isinstance(raw_segments, list) or not isinstance(opening, str):
        return None

    segments: list[ReflectionSegment] = []
    used_ev_ids: list[str] = []
    for item in cast(list[object], raw_segments):
        if not isinstance(item, dict):
            return None
        seg_map = cast(dict[str, object], item)
        kind = seg_map.get("kind")
        if kind == "text" and isinstance(seg_map.get("text"), str):
            segments.append({"kind": "text", "text": cast(str, seg_map["text"])})
        elif (
            kind == "quote"
            and isinstance(seg_map.get("evidence_id"), str)
            and isinstance(seg_map.get("text"), str)
        ):
            ev_id = cast(str, seg_map["evidence_id"])
            used_ev_ids.append(ev_id)
            segments.append(
                {
                    "kind": "quote",
                    "evidence_id": ev_id,
                    "text": cast(str, seg_map["text"]),
                    "language": str(seg_map.get("language") or lang),
                }
            )
        elif kind == "time" and isinstance(seg_map.get("observed_at"), str):
            segments.append({"kind": "time", "observed_at": cast(str, seg_map["observed_at"])})
        elif kind == "count" and isinstance(seg_map.get("count"), int) and not isinstance(seg_map.get("count"), bool):
            segments.append({"kind": "count", "count": cast(int, seg_map["count"])})
        else:
            return None

    claim_ids = [claim_id]
    if related_claim_id is not None and related_claim_id != claim_id:
        claim_ids.append(related_claim_id)
    payload: ReflectionPayload = {
        "version": 1,
        "claim_kind": claim_kind,
        "claim_id": claim_id,
        "claim_ids": claim_ids,
        "evidence_ids": list(dict.fromkeys(used_ev_ids)),
        "language": lang,
        "persona": persona or "luna",
        "priority_kind": "positive" if is_positive_reflection(node_type, related_edge_type) else "struggle",
        "segments": segments,
        "opening_question": opening.strip(),
        "quotes": selected,
        "related_edge_type": related_edge_type,
        "related_claim_id": related_claim_id,
        "rationale": rationale,
    }
    all_evidence = [*evidence, *related_evidence]
    if validate_reflection_payload(payload, all_evidence):
        return None
    rendered = render_reflection(payload)
    if before_dispatch:
        before_dispatch()
    valid = (await verifier(payload, rendered) if verifier else
             await verify_reflection_with_llm(payload, rendered, before_dispatch=before_dispatch))
    if not valid:
        return None
    return payload


def build_conversation_reflection_brief(
    payload: ReflectionPayload | None,
    statement_snapshot: str,
    *,
    now: datetime | None = None,
) -> str:
    """Build a grounded brief so the companion weaves the reflection into ONE unified reply."""
    if payload is None:
        return (
            "A recurring theme connects to what the person is talking about right now. "
            f"Underlying observation: {statement_snapshot}. "
            "If it fits naturally in this turn, weave one brief, warm, tentative reflection into "
            "your reply — never diagnose, never declare conclusions, and leave room for them to react."
        )
    rendered = render_reflection(payload, now=now)
    quote_lines = "\n".join(
        f'- "{q["text"]}" ({format_relative_time(q["observed_at"], now=now or datetime.now(UTC), language=payload["language"])})'
        for q in payload.get("quotes", [])
    )
    rationale_val = payload.get("rationale")
    rationale_line = (
        f"\nContext / chain of events: {rationale_val}"
        if rationale_val
        else ""
    )
    return (
        "Weave this grounded reflection naturally into your SINGLE reply (matching the current "
        "conversation's tone, language, and flow — do NOT paste it mechanically or list bullets). "
        "Anchor on what the person actually said below; wonder alongside them without diagnosing "
        "or concluding for them. Action buttons will be attached beneath your message automatically.\n"
        f"Grounded reflection reference:\n{rendered}\n"
        f"Exact prior quotes:\n{quote_lines}{rationale_line}"
    )


__all__ = [
    "LINKABLE_EDGE_TYPES",
    "MAX_RENDERED_WORDS",
    "POSITIVE_EDGE_TYPES",
    "POSITIVE_NODE_TYPES",
    "ReflectionPayload",
    "ReflectionQuoteRef",
    "ReflectionSegment",
    "ReflectionVerifier",
    "build_conversation_reflection_brief",
    "build_deterministic_reflection",
    "format_relative_time",
    "is_positive_reflection",
    "render_opening_question",
    "render_reflection",
    "validate_reflection_payload",
    "verify_reflection_with_llm",
    "write_reflection_with_llm",
]
