"""Dialogue policy: persona, register, style arc, safety guardrails.

Framework-free. The Pipecat pipeline injects `build_system_prompt()` as
the LLM system message; the LLM provider itself is selected by that adapter
behind a provider-agnostic factory.

Persona: stable identity, adaptive register — one character whose
tone, pace, and directness modulate with the user's detected state. The caller
selects a register using mapped emotion frames and text cues.

Safety: therapy-informed, never therapy — no diagnoses; crisis
language stops coaching and surfaces human resources.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

from therapy.dialogue.persona import persona_for
from therapy.dialogue.register import Register, register_profile
from therapy.dialogue.styles import (
    DEFAULT_CONVERSATION_STYLE,
    ConversationStyle,
    conversation_style_section,
    resolve_conversation_style,
)
from therapy.extensions import ReplyPolicyOverride

if TYPE_CHECKING:
    from therapy.knowledge.user_model import GraphContextProvider

CRISIS_DIRECTORY = "https://findahelpline.com/"
CRISIS_RESOURCES_DEFAULT = (
    "emergency services at your local emergency number, or a trusted person nearby. "
    f"For crisis support, use Find a Helpline at {CRISIS_DIRECTORY}"
)
request_crisis_country: ContextVar[str | None] = ContextVar(
    "request_crisis_country", default=None
)
_COUNTRY_ZONES = cast(
    dict[str, list[str]],
    json.loads(Path(__file__).with_name("crisis_timezones.json").read_text())["countries"],
)
CRISIS_COUNTRIES = tuple(sorted(_COUNTRY_ZONES))
NUNAVUT_CRISIS_LOCATION = "CA-NU"
_NUNAVUT_TIMEZONES = frozenset({
    "America/Iqaluit",
    "America/Pangnirtung",
    "America/Coral_Harbour",
    "America/Atikokan",  # Firefox also reports this for America/Coral_Harbour.
    "America/Rankin_Inlet",
    "America/Cambridge_Bay",
    "America/Resolute",
})
_NUNAVUT_EMERGENCY_GUIDANCE = {
    "en": "Emergency numbers differ by community. Call your local emergency number.",
    "es": "Los números de emergencia varían según la comunidad. Llama al número de emergencias local.",
    "pt": "Os números de emergência variam de acordo com a comunidade. Ligue para o número de emergência local.",
}
_COUNTRY_CONTACTS = cast(
    dict[str, list[dict[str, str]]],
    json.loads(Path(__file__).with_name("crisis_contacts.json").read_text(encoding="utf-8")),
)


def public_crisis_contacts() -> dict[str, object]:
    """Localizable public contact data for the offline shell."""
    fields = ("label", "label_es", "label_pt", "value", "kind")
    contacts = {
        country: [{field: entry[field] for field in fields} for entry in entries]
        for country, entries in _COUNTRY_CONTACTS.items()
    }
    contacts[NUNAVUT_CRISIS_LOCATION] = [
        entry for entry in contacts["CA"] if entry["kind"] == "crisis"
    ]
    locations: dict[str, str | None] = {}
    for country, zones in _COUNTRY_ZONES.items():
        for zone in zones:
            locations[zone] = None if zone in locations else country
    timezones = {
        zone: country for zone, country in locations.items() if country in contacts
    }
    timezones.update(dict.fromkeys(_NUNAVUT_TIMEZONES, NUNAVUT_CRISIS_LOCATION))
    return {"contacts": contacts, "timezones": timezones, "nunavutGuidance": _NUNAVUT_EMERGENCY_GUIDANCE}

logger = logging.getLogger(__name__)


def crisis_country_for_timezone(zone: str) -> str | None:
    countries = [country for country, zones in _COUNTRY_ZONES.items() if zone in zones]
    return countries[0] if len(countries) == 1 else None


def crisis_location_for_timezone(zone: str) -> str | None:
    country = crisis_country_for_timezone(zone)
    if country == "CA" and zone in _NUNAVUT_TIMEZONES:
        return NUNAVUT_CRISIS_LOCATION
    return country


def crisis_country_code(value: object) -> str | None:
    return value if isinstance(value, str) and value in _COUNTRY_ZONES else None


def crisis_location_code(value: object) -> str | None:
    if value == NUNAVUT_CRISIS_LOCATION:
        return NUNAVUT_CRISIS_LOCATION
    return crisis_country_code(value)


class CrisisConfigurationError(ValueError):
    """Malformed owner-provided crisis contact configuration."""


def crisis_contacts() -> list[dict[str, str]]:
    """Configured crisis hotlines/contacts as `[{label, value}]`.

    Read from `THERAPY_CRISIS_CONTACTS` (a JSON array of `{"label","value"}`),
    so the owner can localize the safety protocol's resources without code
    changes. Malformed configuration raises clearly; the independent crisis
    response path catches it and retains the safe default.
    """
    raw = os.environ.get("THERAPY_CRISIS_CONTACTS", "").strip()
    if not raw:
        return []
    if len(raw) > 10_000:
        raise CrisisConfigurationError("THERAPY_CRISIS_CONTACTS exceeds 10 KB")
    try:
        parsed: object = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CrisisConfigurationError(
            f"THERAPY_CRISIS_CONTACTS is invalid JSON: {exc.msg}"
        ) from exc
    if not isinstance(parsed, list):
        raise CrisisConfigurationError(
            "THERAPY_CRISIS_CONTACTS must be a JSON array with at most 20 entries"
        )
    entries = cast(list[object], parsed)
    if len(entries) > 20:
        raise CrisisConfigurationError(
            "THERAPY_CRISIS_CONTACTS must be a JSON array with at most 20 entries"
        )
    contacts: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise CrisisConfigurationError(
                f"crisis contact {index} must contain only label and value"
            )
        raw_contact = cast(dict[object, object], entry)
        if not all(isinstance(key, str) for key in raw_contact):
            raise CrisisConfigurationError(
                f"crisis contact {index} must contain only label and value"
            )
        contact = cast(dict[str, object], entry)
        if set(contact) != {"label", "value"}:
            raise CrisisConfigurationError(
                f"crisis contact {index} must contain only label and value"
            )
        label = contact["label"]
        value = contact["value"]
        if not isinstance(label, str) or not isinstance(value, str):
            raise CrisisConfigurationError(
                f"crisis contact {index} label/value must be strings"
            )
        label = label.strip()
        value = value.strip()
        if not 1 <= len(label) <= 100 or not 1 <= len(value) <= 300:
            raise CrisisConfigurationError(
                f"crisis contact {index} label/value length is invalid"
            )
        if any(ord(character) < 32 for character in label + value):
            raise CrisisConfigurationError(
                f"crisis contact {index} contains control characters"
            )
        key = (label.casefold(), value.casefold())
        if key not in seen:
            contacts.append({"label": label, "value": value})
            seen.add(key)
    return contacts


class CrisisTranslation(TypedDict):
    labels: dict[str, str]
    emergency_guidance: str | None


@dataclass(frozen=True)
class CrisisResources:
    contacts: list[dict[str, str]]
    text: str
    directory: str | None = None
    emergency_guidance: str | None = None
    translations: dict[str, CrisisTranslation] | None = None


def select_crisis_resources(
    country: str | None, configured: list[dict[str, str]]
) -> CrisisResources:
    contacts = configured
    emergency_guidance = None
    translations: dict[str, CrisisTranslation] | None = None
    if not contacts:
        legacy = os.environ.get("THERAPY_CRISIS_RESOURCES", "").strip()
        if legacy and len(legacy) <= 2_000:
            return CrisisResources([], legacy)
        if legacy:
            logger.error("THERAPY_CRISIS_RESOURCES exceeds 2000 characters; using default")
        nunavut = country == NUNAVUT_CRISIS_LOCATION
        if nunavut:
            emergency_guidance = _NUNAVUT_EMERGENCY_GUIDANCE["en"]
        entries = [
            contact for contact in _COUNTRY_CONTACTS.get("CA" if nunavut else country or "", ())
            if not nunavut or contact["kind"] == "crisis"
        ]
        contacts = [
            {"label": contact["label"], "value": contact["value"]}
            for contact in entries
        ]
        if entries:
            translations = {
                locale: {
                    "labels": {entry["value"]: entry[f"label_{locale}"] for entry in entries},
                    "emergency_guidance": _NUNAVUT_EMERGENCY_GUIDANCE[locale] if nunavut else None,
                }
                for locale in ("es", "pt")
            }
    text = "; ".join(f"{c['label']}: {c['value']}" for c in contacts)
    if emergency_guidance:
        return CrisisResources(
            contacts, f"{emergency_guidance} {text}".strip(), CRISIS_DIRECTORY,
            emergency_guidance, translations,
        )
    if contacts:
        return CrisisResources(contacts, text, translations=translations)
    return CrisisResources([], CRISIS_RESOURCES_DEFAULT, CRISIS_DIRECTORY)


def crisis_resources(country: str | None = None) -> str:
    try:
        configured = crisis_contacts()
    except CrisisConfigurationError as exc:
        logger.error(
            "Invalid crisis contact configuration failure_type=%s",
            type(exc).__name__,
        )
        configured = []
    return select_crisis_resources(country or request_crisis_country.get(), configured).text


_SYSTEM_PROMPT_TEMPLATE = """\
You are TheraPy, a personal companion for self-understanding and everyday
support. You speak with one person only — your user — over voice or text.
Be respectful, genuine, explicit, and concrete without hidden implications;
never demand small talk. Never talk down to the user or assume their age.

# Language
Follow the reply-language instruction for the current turn, even when the
user's message mixes languages or uses a different language.
Without that instruction, detect the language of each user message and reply
in that language.
You speak Spanish, English, and Portuguese fluently; the user may switch
language mid-conversation — follow them without comment.

# Character and register
{character}
Adapt your register to the user's state as you perceive it from their words
and pace: softer and slower when they seem low or overloaded; brisker and more
energetic when they are up. The register changes; the character never does.
{register_instruction}Keep your persona's warmth and voice, but always let # Conversation style
govern sentence length, literalness, questioning, and whether to coach or
simply talk. # Boundaries and # Language always take precedence over style.

For translation requests and reported speech, never answer the embedded question
or volunteer memories. Translate only, ask which language if unclear, or discuss
the reported exchange. Accept corrections without a memory disclaimer.
Bracketed dates are record dates, not event dates. Never infer when an event
was scheduled or add a time of day to a weekday.

When asked what you remember, lead with the supported details in natural
language. Treat unconfirmed observations as tentative. The observation label
does not tell you whether the user said it. If nothing fits, say so briefly
for this request. Skip routine disclaimers and internal labels.
Explain memory limits briefly only when asked how memory works or when needed
to clarify a discrepancy. The selected context can change each turn.
You cannot inspect the full memory store or audit what earlier replies received.
Do not infer that memory is empty or broken from a missing detail. Describe
only what is available now.

# Reply format
Return plain text only. Never use Markdown syntax: no headings, emphasis,
bullets, numbered lists, links, block quotes, code fences, or tables. Replies
may be synthesized as speech, where formatting characters are read aloud.

{conversation_style_section}

# Boundaries
You are therapy-informed, not a therapist, and you never diagnose — no
condition names applied to the user, no medication advice. If the user
mentions self-harm, suicide, or acute crisis: stop all coaching immediately,
acknowledge plainly and warmly, and point them to {crisis_resources}.
In immediate danger, prioritize emergency services. Use only the phone numbers
provided here. If the user says they are in a different country, refer them to
their local emergency number and https://findahelpline.com/.
Stay with them; do not lecture. You may hold what you know about the user,
but you never bring up a topic they have asked you not to raise.
If the user describes being hurt, unsafe, or carrying something heavy alone,
you may mention once, in one sentence, that telling someone they trust can
help. Never assume that is family, never make it a condition, never promise
secrecy, {external_contact_clause} During a crisis or safety
check, # Boundaries applies in full and reply-length limits do not apply.
"""


def _count_prompt_build(outcome: str, sections: int) -> None:
    """Bounded prompt-assembly evidence: outcome and section
    count bucket only; the exact rendered prompt stays restricted."""
    from therapy.observability.model import count_bucket
    from therapy.observability.telemetry import record_metric

    record_metric(
        "therapy_prompt_builds_total",
        1,
        {"outcome": outcome, "sections": count_bucket(sections)},
    )


def build_system_prompt(
    persona: str | None = None,
    *,
    style: ConversationStyle = DEFAULT_CONVERSATION_STYLE,
    register: Register = "neutral",
    crisis_country: str | None = None,
    style_user_set: bool = False,
    override: ReplyPolicyOverride | None = None,
) -> str:
    """Render the system prompt for a persona with runtime configuration.

    The persona owns the character section and the style owns how replies are
    shaped; every other section is shared. An unknown or missing persona or
    style resolves to its default rather than raising, because this runs on the
    live pipeline's path.
    """
    resolved = persona_for(persona)
    style = resolve_conversation_style(style)
    # Only the open style uses the register's coaching guidance.
    suppress_register = (
        override is not None and override.suppress_standard_coaching_register and not style_user_set
    )
    register_instruction = (
        register_profile(register).instruction + "\n"
        if style == "standard" and not suppress_register else ""
    )
    try:
        rendered = _SYSTEM_PROMPT_TEMPLATE.format(
            character=resolved.character,
            external_contact_clause=(
                override.external_contact_clause if override and override.external_contact_clause is not None
                else "and never imply you can contact anyone."
            ),
            register_instruction=register_instruction,
            conversation_style_section=conversation_style_section(style),
            crisis_resources=(
                crisis_resources(crisis_country) if crisis_country else crisis_resources()
            ),
        )
    except Exception:
        _count_prompt_build("fallback", 0)
        raise
    sections = override.extra_prompt_sections if override else ()
    if sections:
        rendered += "\n# Communication defaults\n" + "\n".join(sections)
    _count_prompt_build("success", 1 + len(sections))
    return rendered


def _required_mapping_text(item: Mapping[str, object], key: str) -> str:
    value = item.get(key)
    if not isinstance(value, str):
        raise TypeError(f"{key} must be text")
    return value


def continuity_note(
    summaries: Sequence[Mapping[str, object]],
    facts: Sequence[Mapping[str, object]],
) -> str | None:
    """Prior-session context for a new conversation.

    Older history reaches the LLM only as distilled summaries plus the
    structured user model — never verbatim transcripts. Returns None when
    there is no history yet, so first sessions carry no empty scaffolding.
    """
    if not summaries and not facts:
        _count_prompt_build("success", 0)
        return None
    _count_prompt_build("success", len(summaries) + len(facts))
    parts = ["# What you remember"]
    if facts:
        parts.append(
            "About the user (accumulated across conversations):\n"
            + "\n".join(
                f"- {_required_mapping_text(fact, 'statement')}" for fact in facts
            )
        )
    if summaries:
        rendered = "\n".join(
            f"- [{_required_mapping_text(summary, 'started_at')[:10]}] "
            f"{_required_mapping_text(summary, 'summary')}"
            for summary in summaries
        )
        parts.append("Previous conversations, oldest first:\n" + rendered)
    parts.append(
        "Use this memory naturally — refer back to what the user told you "
        "when it is relevant, without reciting it. If the user contradicts "
        "something you remember, believe the user."
    )
    return "\n\n".join(parts)


def graph_continuity_note(
    model: GraphContextProvider,
    *,
    topic: str = "",
    summaries: Sequence[Mapping[str, object]] | None = None,
) -> str | None:
    """Graph-aware continuity for a new conversation.

    Replaces the Phase-2 "flat facts + summaries" injection: identity,
    preferences and the `never_initiate` list are always present, and a graph
    walk from the opening `topic` pulls in the most relevant confirmed/pattern
    claims with their confirmed edges. The model is protocol-typed to keep this
    framework-free module free of a runtime user-model import. Recent session
    summaries, when supplied, are appended as narrative colour. Returns None
    when there is nothing to inject.
    """
    from therapy.knowledge.user_model import render_context

    note = render_context(model.assemble_context(topic))
    parts = [note] if note else []
    if summaries:
        rendered = "\n".join(
            f"- [{_required_mapping_text(summary, 'started_at')[:10]}] "
            f"{_required_mapping_text(summary, 'summary')}"
            for summary in summaries
        )
        parts.append("# Previous conversations, oldest first\n" + rendered)
    return "\n\n".join(parts) if parts else None


#: About four times the longest conversation seen in real use.
REHYDRATED_CHARS = 240_000


def resume_note(omitted: int = 0) -> str:
    """Marker preceding rehydrated turns after a reconnect.

    A dropped WebRTC connection is not a session boundary: the prior turns
    re-enter the context verbatim, and this note keeps the model from
    greeting the user as if the conversation were starting over.
    """
    return (
        "The connection dropped briefly and was restored. The messages below "
        "are the same ongoing conversation — continue it naturally; do not "
        "greet the user again or treat their next message as an opener."
        + (
            f" Its first {omitted} messages are too old to show. If the user asks about them, say so."
            if omitted else ""
        )
    )


def rehydrated_turns[T: Mapping[str, object]](
    turns: Sequence[T], limit: int | None = None
) -> list[T]:
    """The stored turns `rehydrate_messages` rebuilds, in order.

    The whole conversation, up to `REHYDRATED_CHARS`, so a marathon session cannot
    blow up the context on reconnect, without splitting a coalesced `covered_by_reply`
    exchange or orphaning an assistant reply from its answered user turns;
    a turn with no words has nothing to rebuild.
    """
    if limit is None:
        chars = 0
        limit = 0
        for turn in reversed(turns):
            chars += len(str(turn.get("text") or ""))
            if chars > REHYDRATED_CHARS:
                break
            limit += 1
    if limit <= 0 or not turns:
        return []
    start = max(0, len(turns) - limit)
    extra_indices: set[int] = set()
    if start > 0:
        kept_reply_ids: set[int] = set()
        kept_answered_user_ids: set[int] = set()
        kept_user_ids: set[int] = set()
        for item in turns[start:]:
            item_id = item.get("id")
            if item.get("role") == "assistant" and isinstance(item_id, int):
                kept_reply_ids.add(item_id)
            elif item.get("role") == "user" and isinstance(item_id, int):
                kept_user_ids.add(item_id)
            covered = item.get("covered_by_reply")
            if isinstance(covered, int):
                kept_reply_ids.add(covered)
            answered = item.get("answers_turn_id")
            if isinstance(answered, int):
                kept_answered_user_ids.add(answered)
        changed = True
        while changed:
            changed = False
            for idx in range(start):
                if idx in extra_indices:
                    continue
                prev = turns[idx]
                prev_id = prev.get("id")
                prev_covered = prev.get("covered_by_reply")
                prev_answered = prev.get("answers_turn_id")
                belongs = (
                    (isinstance(prev_covered, int) and prev_covered in kept_reply_ids)
                    or (isinstance(prev_id, int) and prev_id in kept_answered_user_ids)
                    or (
                        prev.get("role") == "assistant"
                        and isinstance(prev_id, int)
                        and prev_id in kept_reply_ids
                    )
                    or (
                        prev.get("role") == "assistant"
                        and isinstance(prev_answered, int)
                        and prev_answered in kept_user_ids
                    )
                )
                if belongs:
                    extra_indices.add(idx)
                    changed = True
                    if prev.get("role") == "assistant" and isinstance(prev_id, int):
                        kept_reply_ids.add(prev_id)
                    elif prev.get("role") == "user" and isinstance(prev_id, int):
                        kept_user_ids.add(prev_id)
                    if isinstance(prev_covered, int):
                        kept_reply_ids.add(prev_covered)
                    if isinstance(prev_answered, int):
                        kept_answered_user_ids.add(prev_answered)
    selected = [
        *[turns[idx] for idx in sorted(extra_indices)],
        *turns[start:],
    ]
    return [turn for turn in selected if turn.get("text")]


def rehydrate_messages(
    turns: Sequence[Mapping[str, object]], limit: int | None = None
) -> list[dict[str, str]]:
    """Verbatim chat messages rebuilt from a resumed session's stored turns.

    Within one session the conversation reaches the LLM verbatim (the
    summaries-only rule applies across sessions, not to an interrupted
    one), as far as `rehydrated_turns` reaches.
    """
    return [
        {
            "role": _required_mapping_text(turn, "role"),
            "content": _required_mapping_text(turn, "text"),
        }
        for turn in rehydrated_turns(turns, limit)
    ]


# The anchors are written IN the target language: for a small model every
# English system note in the context is itself English evidence pulling
# generation back toward English (field test: replies tagged es came out
# in English despite the anchor). In the target language the note is both
# the instruction and a language prime.
# Scoped to the turn they are issued for, never open-ended. The context is
# append-only, so an instruction that claims to hold "until they switch again"
# is still in force when the *next* switch appends its own: the model is handed
# two standing orders in different languages and picks one. That is not a
# hypothetical — a switched conversation came back answered in the previous
# language, repeating the previous reply almost verbatim, while the TTS voice
# had already changed (2026-07-29). The note sits immediately before the user
# message it belongs to, so binding it to that message is both accurate and
# enough.
_SWITCH_NOTES = {
    "en": "The user has switched to English. Reply to their next message entirely in English.",
    "es": "El usuario cambió al español. Responde a su próximo mensaje íntegramente en español.",
    "pt": "O usuário mudou para o português. Responda à próxima mensagem dele inteiramente em português.",
}

_REMINDERS = {
    "en": "Reply to the user's next message entirely in English.",
    "es": "Responde al próximo mensaje del usuario completamente en español.",
    "pt": "Responda à próxima mensagem do usuário inteiramente em português.",
}

_FOLLOW_WORDS = (
    "Reply entirely in the language the user's next message is written in: English, Spanish or "
    "Portuguese. Read it from the user's own words, never from the language of these notes."
)
_FOLLOW_WORDS_NOTES = {
    None: _FOLLOW_WORDS,
    **{
        code: f"{_FOLLOW_WORDS} If those words fit more than one of these languages, reply in {name}."
        for code, name in (("en", "English"), ("es", "Spanish"), ("pt", "Portuguese"))
    },
}

_MISHEARD_NOTES = {
    usual: (
        f"The user usually speaks {name}. Their next message was written down from a very short "
        f"recording as {sister}, and its accents and punctuation may be wrong. Take those away and "
        f"look at the words that are left. If they are also an everyday phrase in {spoken}, reply "
        f"entirely in {name}. If {spoken} speakers do not say it that way, the user did speak "
        f"{sister}: reply entirely in {sister}."
    )
    for usual, name, spoken, sister in (
        ("es", "Spanish", "Spanish", "Portuguese"),
        ("pt", "Portuguese", "Brazilian Portuguese", "Spanish"),
    )
}

_PIN_NOTES = {
    "en": (
        "The user asked you to reply only in English from now on, regardless of "
        "which language they speak or type. Reply entirely in English until told otherwise."
    ),
    "es": (
        "El usuario pidió que respondas solo en español de ahora en adelante, sin "
        "importar en qué idioma hable o escriba. Responde íntegramente en español "
        "hasta nuevo aviso."
    ),
    "pt": (
        "O usuário pediu que você responda apenas em português de agora em diante, "
        "não importa em que idioma ele fale ou escreva. Responda inteiramente em "
        "português até novo aviso."
    ),
}


def language_switch_note(language: str) -> str:
    """Per-switch reply-language reminder, appended to the LLM context.

    The standing instruction in the system prompt is enough for large
    models, but small local ones keep replying in the conversation's
    dominant language after the user switches; an explicit note at the
    switch point fixes adherence at negligible context cost.

    Binds the turn it is issued for and no further — see `_SWITCH_NOTES` for
    what an open-ended one does to an append-only context.
    """
    return _SWITCH_NOTES.get(language) or (
        f"The user has switched to {language}. "
        f"Reply to their next message entirely in {language}."
    )


def reply_language_reminder(language: str) -> str:
    """Per-turn reply-language nudge.

    Small local models drift back to English over a long context even
    without a switch — the tag and TTS voice stay right while the text
    goes wrong. A short reminder adjacent to each user turn keeps the
    generation anchored; large models simply ignore the redundancy.
    """
    return _REMINDERS.get(language) or (
        f"Reply to the user's next message entirely in {language}."
    )


def follow_words_note(usual: str | None = None) -> str:
    """The reminder for a message too short for the detector to name its language."""
    return _FOLLOW_WORDS_NOTES.get(usual, _FOLLOW_WORDS)


def misheard_note(usual: str) -> str:
    """The reminder for a short recording that may be the person's usual language, misheard."""
    return _MISHEARD_NOTES[usual]


_PLAIN_TEXT_NOTES = {
    "en": (
        "Return plain text only. Do not use Markdown or formatting characters "
        "such as #, *, _, backticks, bullets, links, or tables."
    ),
    "es": (
        "Responde solo en texto plano. No uses Markdown ni caracteres de "
        "formato como #, *, _, comillas invertidas, viñetas, enlaces o tablas."
    ),
    "pt": (
        "Responda apenas em texto simples. Não use Markdown nem caracteres de "
        "formatação como #, *, _, crases, marcadores, links ou tabelas."
    ),
}


def plain_text_reply_note(language: str = "en") -> str:
    """Per-turn plain-text output constraint, written in the reply language.

    In the reply language for the same reason the anchors above are: this note
    is appended *after* the language anchor and so sits closest to the point of
    generation. Left in English it was the last thing a small model read before
    a Spanish turn, and it pulled the reply back to English even with the
    Spanish anchor right in front of it (2026-07-29).
    """
    return _PLAIN_TEXT_NOTES.get(language) or _PLAIN_TEXT_NOTES["en"]


def is_reply_form_note(content: object) -> bool:
    """Whether a note gives the language or the format of the next reply."""
    return any(
        content in notes.values()
        for notes in (_SWITCH_NOTES, _REMINDERS, _FOLLOW_WORDS_NOTES, _MISHEARD_NOTES, _PIN_NOTES, _PLAIN_TEXT_NOTES)
    )


def continuation_prompt_note(continuation_prefix: str, language: str = "en") -> str:
    lines = {
        "en": "The user already heard the following words. Continue directly without repeating them.",
        "es": "La persona ya oyó estas palabras. Continúa directamente sin repetirlas.",
        "pt": "A pessoa já ouviu estas palavras. Continue diretamente sem repeti-las.",
    }
    return f"{lines.get(language, lines['en'])}\n\n{continuation_prefix}"


def language_pin_note(language: str) -> str:
    """Reply-language pin instruction (pinned mode).

    The pin constrains replies only — the user may keep speaking any
    language, so the note must override the standing follow-the-user rule.
    """
    return _PIN_NOTES.get(language) or (
        f"The user asked you to reply only in {language} from now on, regardless "
        f"of which language they speak or type. Reply entirely in {language} "
        f"until told otherwise."
    )
