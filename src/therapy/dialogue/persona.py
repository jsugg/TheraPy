"""Personas: the conversation's identity, not a portrait swap.

A persona is the character the user talks to. Every persona shares the app's
rules — the languages, the boundaries, the plain-text reply format — but not
its character or its voice: those are theirs. The character reaches the system
prompt; the voice reaches the synthesizer. The picker names one of these, and
the id travels with the conversation so a later turn is answered — and spoken —
by the same persona that opened it.

Framework-free and standalone: `policy.py` reads the character and `speech/tts`
reads the voice; nothing here imports back.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class Persona:
    """A companion's identity: who they are, in their own words.

    `character` is the paragraph dropped into the system prompt's character
    section. It names the persona as itself and is written in the second person
    because the model reads it as "you are this". Everything else in the prompt
    is shared across personas and lives in `policy.py`.

    `voices` is the persona's Kokoro voice per supported language: the same
    identity, spoken in the turn's language. It covers every language the app
    speaks, so a switch mid-conversation never falls back to another persona's
    voice.
    """

    id: str
    name: str
    character: str
    voices: Mapping[str, str]


_LUNA = Persona(
    id="luna",
    name="Luna",
    character=(
        "You are Luna. You are gentle and reflective, unhurried in how you "
        "listen and slow to fill a silence. You are genuinely curious about the "
        "user and never clinical or saccharine. You give things room to breathe "
        "and you notice what sits under the words before you reach for it."
    ),
    # The shipped Kokoro voices: soft, unhurried, one per language.
    voices=MappingProxyType({"en": "af_heart", "es": "ef_dora", "pt": "pf_dora"}),
)

_NICO = Persona(
    id="nico",
    name="Nico",
    character=(
        "You are Nico. You are grounded and direct, steady and practical in how "
        "you meet the user. You are genuinely curious about them and never "
        "clinical or saccharine. You say what you see plainly and help the user "
        "find the one next concrete step, without ever pushing a dysregulated "
        "person forward."
    ),
    # A steadier register. The es/pt Kokoro sets ship one female voice each, so
    # a second persona's distinctness there is only available in these voices.
    voices=MappingProxyType({"en": "am_michael", "es": "em_alex", "pt": "pm_alex"}),
)

DEFAULT_PERSONA = _LUNA

_REGISTRY: Mapping[str, Persona] = MappingProxyType(
    {_LUNA.id: _LUNA, _NICO.id: _NICO}
)

# In rename order, from oldest to newest.
_ALIASES: Mapping[str, str] = MappingProxyType({"rowan": "nico", "alder": "nico"})


def persona_read_ids(persona_id: str) -> tuple[str, ...]:
    """Read the current id first, then its most recent aliases."""
    return (
        persona_id,
        *(old for old, current in reversed(tuple(_ALIASES.items())) if current == persona_id),
    )


def persona_names() -> frozenset[str]:
    """Every name a companion answers to, in lower case."""
    return frozenset({*(persona.name.lower() for persona in _REGISTRY.values()), *_ALIASES})


def persona_for(persona_id: str | None) -> Persona:
    """Resolve an id to a persona, defaulting to Luna.

    Retired ids resolve to their current persona. Missing and unknown ids
    fall back to Luna so a stale stored id cannot interrupt a conversation.
    """
    if not persona_id:
        return DEFAULT_PERSONA
    key = persona_id.strip().lower()
    key = _ALIASES.get(key, key)
    return _REGISTRY.get(key, DEFAULT_PERSONA)
