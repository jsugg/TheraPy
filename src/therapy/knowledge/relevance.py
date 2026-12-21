"""Ground a turn's historical context in what the owner actually raised."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from therapy.knowledge.embeddings import EmbeddingBackend, cosine_similarity
from therapy.knowledge.user_model import (
    fold_boundary_text,
    meaningful_tokens,
    meaningful_topic_overlap,
)

# Canonical multilingual concept families (EN / ES / PT) for paraphrase & cross-lingual grounding.
_CONCEPT_FAMILIES: tuple[tuple[str, frozenset[str]], ...] = (
    ("skip_miss", frozenset({
        "skip", "skips", "skipping", "skipped", "miss", "misses", "missing", "missed",
        "salta", "saltas", "saltar", "saltarte", "salto", "omite", "omites", "omitir",
        "pula", "pulas", "pular", "pulo", "deixa", "deixar",
    })),
    ("avoid", frozenset({
        "avoid", "avoids", "avoiding", "avoided",
        "evita", "evitas", "evitar", "evito", "evitando",
    })),
    ("lunch_meal", frozenset({
        "lunch", "midday", "meal", "meals", "noon",
        "almuerzo", "comida", "mediodia",
        "almoco", "refeicao", "meiodia",
    })),
    ("breakfast", frozenset({"breakfast", "desayuno", "cafe", "manha"})),
    ("dinner", frozenset({"dinner", "supper", "cena", "jantar"})),
    ("train", frozenset({"train", "trains", "subway", "metro", "tren", "trenes", "trem", "trens"})),
    ("crowded", frozenset({
        "crowded", "packed", "busy", "full",
        "lleno", "llenos", "llena", "llenas", "abarrotado", "abarrotados",
        "lotado", "lotados", "lotada", "lotadas", "cheio", "cheios",
    })),
    ("sleep", frozenset({
        "sleep", "sleeping", "slept", "insomnia", "rest", "bedtime", "awake",
        "dormir", "duermo", "duermes", "sueno", "insomnio", "descanso",
        "sono", "acordado", "insonia",
    })),
    ("work", frozenset({
        "work", "working", "job", "office", "boss", "meeting", "meetings",
        "trabajo", "trabajar", "oficina", "jefe", "reunion", "reuniones",
        "trabalho", "trabalhar", "escritorio", "chefe", "reuniao", "reunioes",
    })),
    ("family", frozenset({
        "family", "mother", "father", "mom", "dad", "parents", "brother", "sister",
        "familia", "madre", "padre", "mama", "papa", "padres", "hermano", "hermana",
        "mae", "pai", "pais", "irmao", "irma",
    })),
    ("stress_anxiety", frozenset({
        "stress", "stressed", "anxiety", "anxious", "worried", "worry", "overwhelmed", "tense",
        "estres", "estresado", "ansiedad", "ansioso", "preocupado", "abrumado",
        "estresse", "estressado", "ansiedade", "sobrecarregado",
    })),
    ("walk_exercise", frozenset({
        "walk", "walks", "walking", "exercise", "run", "running", "gym",
        "caminar", "camina", "caminata", "ejercicio", "correr",
        "caminhar", "caminhada", "exercicio", "academia",
    })),
    ("music", frozenset({
        "music", "musical", "piano", "violin", "guitar", "recital", "concert",
        "musica", "concierto", "concerto", "violao",
    })),
)

TOKEN_TO_CONCEPT: dict[str, str] = {
    word: family
    for family, words in _CONCEPT_FAMILIES
    for word in words
}


# Exclude conversational markers even when an old summary quotes the greeting,
# acknowledges a correction, or discusses which voice/language was used.
_NON_TOPICAL = frozenset(
    """
    hello hey hola ola bom boa buenas buenos tardes tal okay yes yeah sure thanks thank
    gracias obrigado obrigada vale sim nao certo entendi claro favor please
    english spanish portuguese ingles espanol espanhol portugues language idioma lingua
    voice voz audio faster slower louder softly despacio devagar fale respond answer
    else another different otro otra outro outra mudar cambiar change subject
    session conversation conversa conversacion sessao sesion contei acuerdas hablamos
    responder responda cambia switch
    one two three four five six seven eight nine ten plus minus
    dos tres cuatro cinco seis siete ocho nueve diez menos
    dois duas quatro sete oito nove dez
    """.split()
)
_CORRECTION = re.compile(
    r"\b(?:already (?:happened|passed|over|finished)|(?:ja|ya) (?:aconteceu|passou|"
    r"paso|ocurrio|terminou|termino)|stop (?:bringing up|mentioning|asking|talking)|"
    r"(?:do not|don't|never) (?:ask|bring|discuss|mention|talk)|"
    r"(?:nao|no) (?:(?:quero|quiero) (?:falar|hablar)|fale|hables|mencione|menciones)|"
    r"(?:pare|para|deja) de (?:falar|hablar|perguntar|preguntar|mencionar))\b"
)
_PERSONAL_OVERVIEW = re.compile(
    r"\b(?:what (?:do you (?:remember|know)|have you (?:learned|learnt)) about me(?: over time)?|"
    r"(?:o )?que (?:voce )?(?:lembra|sabe|aprendeu) (?:de|sobre) mim(?: ao longo do tempo)?|"
    r"que (?:recuerdas|sabes|has aprendido) (?:de|sobre) mi(?: con el tiempo)?)$"
)
_OPENING = re.compile(
    r"(?:(?:nico|luna|oi|ola|e ai|beleza|tudo bem|bom dia|boa tarde|boa noite|me conta|"
    r"(?:es)?to(?:u)? testando(?: aqui)?|por favor|hi|hey|hello|how are you|good morning|"
    r"tell me|please|hola|que tal|como estas|buenos dias|cuentame|dime)\b[ ¿¡?!.,]*)+"
)
_PRIOR_CONVERSATION = re.compile(
    r"\b(?:do you remember|remind me|what did (?:we|i) (?:say|discuss|talk|tell)|"
    r"(?:our|the) last (?:conversation|session)|recuerdas|te acuerdas|recuerdame|"
    r"lembra|me lembre|te contei|que (?:hablamos|falamos|conversamos)|"
    r"ultima (?:conversa|conversacion|sessao|sesion))\b"
)

# Use only the narrow concept families for retrieval. For example, a sibling
# and a parent are both family, but one is not an invitation to raise the other.
_SPECIFIC = {"lunch_meal", "dinner", "sleep"}
_PERSONAL_TOPIC = re.compile(
    r"\b(?:talk about my|discuss my|hablar (?:sobre|de) mi|"
    r"falar (?:sobre (?:[ao] )?|d[ao] )(?:meu|minha))\b"
)


def _subjects(terms: set[str]) -> set[str]:
    subjects = {TOKEN_TO_CONCEPT.get(term, "") for term in terms - {"rest"}} & _SPECIFIC
    # Long cognates with different number or gender inflections (e.g.
    # "ceramics" and "cerámica") can still anchor a translated claim.
    for term in terms:
        if len(term) >= 7:
            subjects.add(term.removesuffix("s").removesuffix("a"))
    return subjects


@dataclass(frozen=True, slots=True)
class RecallCue:
    topic: str
    terms: set[str]
    subjects: set[str]
    previous_session: bool
    personal_overview: bool = False

    @classmethod
    def from_turn(cls, topic: str) -> RecallCue:
        folded = fold_boundary_text(topic)
        if _CORRECTION.search(folded):
            return cls(topic, set(), set(), False)
        spoken = folded.strip(" ¿¡?!.,")
        if overview := _PERSONAL_OVERVIEW.search(spoken):
            # A quoted, negated or otherwise qualified question is not an invitation.
            prefix = spoken[:overview.start()]
            if prefix and not _OPENING.fullmatch(prefix):
                return cls(topic, set(), set(), False)
            return cls(overview.group(), set(), set(), False, personal_overview=True)
        terms = meaningful_tokens(folded) - _NON_TOPICAL
        if terms in ({"luna"}, {"nico"}) and re.search(r"\b(?:oi|ola|hola|hello|hi|hey|bom|boa|buenos|buenas|good)\b", folded):
            return cls(topic, set(), set(), False)
        previous_session = not terms and bool(_PRIOR_CONVERSATION.search(folded))
        return cls(topic, terms, _subjects(terms), previous_session)

    def matches(self, text: str) -> bool:
        if not self.terms:
            return False
        candidate = meaningful_tokens(text)
        common = self.terms & candidate
        if common:
            return (
                common == self.terms
                or len(common) > 1
                or meaningful_topic_overlap(self.topic, text)
            )
        return bool(self.subjects and self.subjects & _subjects(candidate))

    def episode_excerpt(self, summary: str) -> str:
        if self.previous_session:
            return summary
        return " ".join(
            sentence
            for sentence in re.split(r"(?<=[.!?])\s+", summary)
            if self.matches(sentence)
        )

    @property
    def personal_invitation(self) -> bool:
        return len(self.terms) == 1 and bool(_PERSONAL_TOPIC.search(fold_boundary_text(self.topic)))

    def translated_subject(
        self, summaries: Sequence[str], embedder: EmbeddingBackend
    ) -> RecallCue | None:
        """Validate a cross-language invitation without guessing from rank alone."""
        if len(summaries) < 4:
            return None
        leaders = summaries[:3]
        shared = meaningful_tokens(leaders[0]).intersection(
            *(meaningful_tokens(text) for text in leaders[1:])
        )
        other = [meaningful_tokens(text) for text in summaries[3:]]
        specific = {
            term for term in shared - _NON_TOPICAL
            if sum(term in terms for terms in other) * 2 < len(other)
        }
        if not specific:
            return None
        # Keep original accents for the multilingual encoder. Compare short
        # subjects directly, without the high similarity of conversational framing.
        words = [
            word for word in re.findall(r"\w+", leaders[0])
            if fold_boundary_text(word) in specific
        ][:8]
        subject = next(
            (word for word in re.findall(r"\w+", self.topic) if fold_boundary_text(word) in self.terms),
            None,
        )
        if not words or not subject:
            return None
        target, *vectors = embedder.embed_documents([subject, *words])
        best = max(
            (cosine_similarity(target, vector), word)
            for word, vector in zip(words, vectors, strict=True)
        )
        return RecallCue.from_turn(best[1]) if best[0] >= 0.93 else None
