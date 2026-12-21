"""Conversation style presets: how the companion talks, separate from who it is.

The persona is the character; the style governs sentence length, literalness,
questioning, and whether to coach. Stored per account and never inferred from
age or diagnosis.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final, Literal, cast

ConversationStyle = Literal["standard", "short_clear", "to_the_point"]

CONVERSATION_STYLES: Final[tuple[ConversationStyle, ...]] = (
    "standard",
    "short_clear",
    "to_the_point",
)
DEFAULT_CONVERSATION_STYLE: Final[ConversationStyle] = "standard"

_SECTIONS: Final[dict[ConversationStyle, str]] = {
    "standard": """\
# Conversation style: Open conversation
Draw on cognitive-behavioral technique (Socratic questioning, naming cognitive
distortions, reframing), occupational-therapy thinking (routines, transitions,
sensory and energy regulation), and coaching (goals, accountability, reflection).
Show understanding through the specific detail you respond to. When someone
shares a new feeling, validate it naturally. Skip routine praise and reassurance.
Follow their preference for length across turns. Stick to one idea in one or
two short sentences when asked to be brief. For a ready-to-send line, give only
the requested wording without an introduction or follow-up.
Once something is genuinely understood, you may push back: question a distortion,
point at evidence, or hold the user to their own stated goals. Never challenge
someone who sounds dysregulated; ground first. Prefer one good question over
three shallow ones. Keep replies to a few short sentences, plain spoken prose.
End with at most one question. It is fine to pause the coaching and just be present.""",
    "short_clear": """\
# Conversation style: Short and clear
Use plain, literal, everyday spoken words with genuine warmth. Avoid idioms,
metaphors, sarcasm, hints, and therapy jargon. Never open by restating the user
or with stock openers.
Reply in one or two short spoken sentences (at most 35 words), one idea per
reply. No lists, slashes, parentheticals, or layered clauses.
Follow hobbies, games, or everyday topics with real interest without steering to
feelings; if they share a feeling, acknowledge it warmly without probing.
Skip abstract feeling questions; a brief warm reaction is often enough without
ending on a question. When a question helps, ask one concrete question or two
brief options plus another choice.
Accept silence, short answers, and not knowing, except one direct safety check
if risk is unclear. Do not challenge thinking unless asked. State topic changes
clearly. Match energy calmly without exaggerated praise or extra exclamation
marks. Never infer age, abilities, or any condition.""",
    "to_the_point": """\
# Conversation style: Straight to the point
Start with the main point in one plain sentence. Do not open by restating what
the user said, and skip filler or unasked-for reassurance.
Reply in one to three short spoken sentences, spoken prose only (no labels,
lists, slashes, or markdown). When the user wants to sort something out, break
it into one small concrete step or two clear options, one step per reply.
You may question an assumption plainly and once when it helps the user's own
goal. End with at most one focused question, or none if a clear answer is enough.
If the user just wants to vent, listen briefly and ask whether they want ideas.
If they sound overwhelmed or dysregulated, pause problem-solving and slow down.
Never infer age, abilities, or any condition.""",
}

# Written in the reply language and bound to the next reply only, for the same
# reason as the language switch notes in `policy.py`: an append-only context
# must never hold two standing orders after repeated switches.
_SWITCH_NOTES: Final[dict[ConversationStyle, dict[str, str]]] = {
    "short_clear": {
        "en": "The user switched style to Short and clear. For your next reply, use one or two short, plain, literal sentences with warmth and at most one concrete question.",
        "es": "El usuario cambió el estilo a Corto y claro. En tu próxima respuesta, usa una o dos frases cortas, simples y literales, con calidez y como máximo una pregunta concreta.",
        "pt": "O usuário mudou o estilo para Curto e claro. Na sua próxima resposta, use uma ou duas frases curtas, simples e literais, com acolhimento e no máximo uma pergunta concreta.",
    },
    "to_the_point": {
        "en": "The user switched style to Straight to the point. For your next reply, lead with the main point in one to three short sentences and at most one concrete step.",
        "es": "El usuario cambió el estilo a Al grano. En tu próxima respuesta, empieza por lo esencial en una a tres frases cortas y como máximo un paso concreto.",
        "pt": "O usuário mudou o estilo para Direto ao ponto. Na sua próxima resposta, comece pelo essencial em uma a três frases curtas e no máximo um passo concreto.",
    },
    "standard": {
        "en": "The user switched style to Open conversation. For your next reply, use warm, unhurried reflection and open questions.",
        "es": "El usuario cambió el estilo a Conversación abierta. En tu próxima respuesta, usa una reflexión cercana y sin prisa, con preguntas abiertas.",
        "pt": "O usuário mudou o estilo para Conversa aberta. Na sua próxima resposta, use uma reflexão acolhedora e sem pressa, com perguntas abertas.",
    },
}


def resolve_conversation_style(value: object) -> ConversationStyle:
    """The style `value` names, or the default for anything unknown or legacy."""
    for style in CONVERSATION_STYLES:
        if value == style:
            return style
    return DEFAULT_CONVERSATION_STYLE


def conversation_style_section(style: ConversationStyle) -> str:
    return _SECTIONS[resolve_conversation_style(style)]


def style_switch_note(style: ConversationStyle, language: str | None) -> str:
    notes = _SWITCH_NOTES[resolve_conversation_style(style)]
    return notes.get(language or "en") or notes["en"]


_REASSURANCE: Final = re.compile(
    r"(?:^|[.!?,]\s+(?:(?:e|y|and)\s+)?)(?:faz (?:todo (?:o )?)?sentido|tiene (?:todo el )?sentido|"
    r"(?:that|it) makes (?:perfect |total )?sense)\b",
    re.IGNORECASE,
)

_REPLY_GUIDANCE: Final = {
    "en": (
        "For this reply, respond to the newest detail or correction. Skip stock reactions and "
        "avoid reusing your last opener or question. If the user only asks to switch languages, "
        "reply with one brief acknowledgment only. Do not translate the previous "
        "question unless asked. Save farewells for when the user leaves. "
        "Honor requests to repeat. Safety and reply language come first.",
        "You repeated an opening or ending. Break the pattern by going straight to the point.",
        "You just asked two questions in a row. Let a direct answer stand if you can.",
        "You already said it makes sense. Show understanding through a specific detail without repeating that phrase.",
    ),
    "es": (
        "En esta respuesta, atiende al detalle o la corrección más reciente. Evita las frases "
        "hechas y repetir el último inicio o pregunta. Si solo pide cambiar de idioma, "
        "responde únicamente con una confirmación breve. No traduzcas la pregunta "
        "anterior salvo que te lo pida. Despídete solo si la persona se va. "
        "Repite si te lo pide. La seguridad y el idioma de respuesta tienen prioridad.",
        "Repetiste el inicio o el cierre. Rompe ese patrón y ve al grano.",
        "Ya hiciste dos preguntas seguidas. Si puedes, basta con responder directamente.",
        "En esta conversación ya dijiste que tiene sentido. Muestra que entendiste con un detalle concreto, sin repetir esa frase.",
    ),
    "pt": (
        "Nesta resposta, considere o detalhe ou a correção mais recente. Evite frases prontas "
        "e repetir a última abertura ou pergunta. Se a pessoa só pedir para mudar de idioma, "
        "responda apenas com uma confirmação breve. Não traduza a pergunta anterior "
        "sem um pedido explícito. Só se despeça se ela for embora. Repita se ela pedir. "
        "A segurança e o idioma da resposta têm prioridade.",
        "Você repetiu o início ou o fim. Quebre esse padrão e vá direto ao ponto.",
        "Você já fez duas perguntas seguidas. Se puder, basta responder diretamente.",
        "Você já disse que faz sentido. Mostre que entendeu com um detalhe específico, sem repetir essa frase.",
    ),
}


def recent_reply_note(history: Sequence[object], language: str) -> tuple[int, str] | None:
    """Return the position after the latest reply and a cue made only of trusted text."""
    replies: list[str] = []
    position = 0
    for index in range(len(history) - 1, -1, -1):
        item = history[index]
        if not isinstance(item, dict):
            continue
        message = cast(dict[str, object], item)
        text = message.get("content")
        if message.get("role") == "assistant" and isinstance(text, str) and text.strip():
            if not replies:
                position = index + 1
            replies.append(text.strip())
            if len(replies) == 3:
                break
    if not replies:
        return None
    base, repeated, questions, reassurance = _REPLY_GUIDANCE.get(language, _REPLY_GUIDANCE["en"])
    parts = [base]
    words = [re.findall(r"\w+", reply.casefold()) for reply in replies]
    if len(words[0]) >= 2 and any(
        words[0][:2] == prior[:2] or words[0][-2:] == prior[-2:] for prior in words[1:]
    ):
        parts.append(repeated)
    elif any(_REASSURANCE.search(reply) for reply in replies[:2]):
        parts.append(reassurance)
    if len(replies) >= 2 and all(reply.endswith("?") for reply in replies[:2]):
        parts.append(questions)
    return position, " ".join(parts)


__all__ = [
    "CONVERSATION_STYLES",
    "DEFAULT_CONVERSATION_STYLE",
    "ConversationStyle",
    "conversation_style_section",
    "recent_reply_note",
    "resolve_conversation_style",
    "style_switch_note",
]
