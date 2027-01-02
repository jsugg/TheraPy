"""Durable longitudinal insight queue and conversational validation (Phase 4 D).

Only evidence-gated graph proposals enter this queue. One adjacent insight may
be delivered at a time; explicit es/en/pt responses resolve only the claim most
recently raised in that session, with full delivery/resolution history.
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast
from uuid import uuid4

import regex

from therapy.database import (
    bump_owner_memory_revision,
    open_database_path,
    owner_generation,
    owner_memory_revision,
)
from therapy.knowledge import derived
from therapy.knowledge.reflection_writer import (
    LINKABLE_EDGE_TYPES,
    ReflectionPayload,
    build_conversation_reflection_brief,
    build_deterministic_reflection,
    is_positive_reflection,
    render_opening_question,
    render_reflection,
    write_reflection_with_llm,
)
from therapy.knowledge.relevance import TOKEN_TO_CONCEPT as _TOKEN_TO_CONCEPT
from therapy.knowledge.relevance import RecallCue
from therapy.knowledge.user_model import (
    GRADUATION_MIN_SESSIONS,
    ClaimKind,
    ClaimVersion,
    UserModel,
    boundary_matches,
    fold_boundary_text,
    meaningful_tokens,
    meaningful_topic_overlap,
)
from therapy.memory.summarizer import (
    complete,
    dominant_turn_language,
    render_transcript,
)
from therapy.observability.model import InteractionOperation
from therapy.server.data_marker import confined_sqlite_path
from therapy.write_fence import FencedConnection

type _ReflectionCandidate = tuple[
    str, ClaimKind, int, str, list[dict[str, object]], str,
    int | None, str | None, int | None, list[dict[str, object]], str | None,
]
type Recapper = Callable[[str], Awaitable[str]]
type InsightState = Literal[
    "queued", "delivered", "shown", "snoozed", "confirmed", "rejected", "dismissed"
]
type InsightMetricState = Literal[
    "proposed", "delivered", "shown", "snoozed", "dismissed", "confirmed", "rejected"
]

_DISCLAIMER_CUES: tuple[str, ...] = (
    "never say",
    "wouldnt say",
    "would not say",
    "not saying",
    "didnt say",
    "did not say",
    "never meant to say",
    "nunca diria",
    "no diria",
    "no digo que",
    "nao diria",
    "nao estou dizendo",
    "nunca disse",
)

_CONFIRMATION_CUES: tuple[str, ...] = (
    # English
    "does that feel accurate",
    "does that sound accurate",
    "does that fit",
    "does that sound right",
    "does that feel right",
    "does that ring true",
    "does that resonate",
    "does that match",
    "does that seem right",
    "does that seem accurate",
    "is that right",
    "is that accurate",
    "is that true",
    "is that fair",
    "is that how it",
    "is that what happens",
    "am i getting that right",
    "did i get that right",
    "did i understand",
    "am i understanding",
    "do i have that right",
    "have i got that right",
    "would you say that",
    "does that happen",
    "is that familiar",
    # Spanish
    "es correcto",
    "es asi",
    "es cierto",
    "te pasa eso",
    "te suena",
    "encaja",
    "te parece preciso",
    "te parece correcto",
    "dirias que",
    "te sientes identificado",
    "te resuena",
    "tiene sentido",
    "estoy en lo cierto",
    "lo entendi bien",
    "entendi bien",
    "te entendi bien",
    "lo comprendi bien",
    "te ocurre eso",
    "te sucede eso",
    # Portuguese
    "e isso mesmo",
    "isso esta certo",
    "esta certo",
    "isso faz sentido",
    "faz sentido",
    "isso soa",
    "isso encaixa",
    "e verdade",
    "e assim mesmo",
    "acontece isso",
    "voce diria",
    "isso bate",
    "estou certo",
    "entendi direito",
    "entendi bem",
    "entendi certo",
    "eu entendi",
    "compreendi bem",
    "acontece com voce",
)

_REFLECTIVE_FRAMING_CUES: tuple[str, ...] = (
    # English
    "it sounds like you",
    "sounds like you",
    "seems like you",
    "feels like you",
    "i notice",
    "i have noticed",
    "ive noticed",
    "you often",
    "you tend to",
    "you usually",
    "you sometimes",
    "you frequently",
    "you always",
    "you rarely",
    "you keep",
    # Spanish
    "parece que",
    "he notado",
    "noto que",
    "a menudo te",
    "sueles",
    "frecuentemente",
    "siempre te",
    "tiendes a",
    "te pasa que",
    "has mencionado",
    # Portuguese
    "parece que voce",
    "tenho notado",
    "notei que",
    "voce costuma",
    "voce frequentemente",
    "voce sempre",
    "voce tende",
    "muitas vezes voce",
    "voce mencionou",
)

_PRIOR_QUOTE_FRAMING_CUES: tuple[str, ...] = (
    # English
    "earlier you",
    "you mentioned",
    "you said",
    "you told me",
    "last time you",
    "across our",
    # Spanish
    "antes dijiste",
    "dijiste",
    "mencionaste",
    "contaste",
    "la otra vez",
    "varias veces",
    # Portuguese
    "antes disse",
    "voce disse",
    "voce falou",
    "voce comentou",
    "da outra vez",
    "varias vezes",
)

_GROUNDED_REFLECTION_FRAMING_CUES: tuple[str, ...] = (
    *_REFLECTIVE_FRAMING_CUES,
    *_PRIOR_QUOTE_FRAMING_CUES,
)

_AVOIDANCE_STANCE_WORDS: frozenset[str] = frozenset(
    {
        "avoid", "avoids", "avoiding", "avoided",
        "evita", "evitar", "evito", "evitas", "evitando",
        "skip", "skips", "skipping", "skipped",
        "saltas", "salta", "saltar", "saltarte", "salto", "omite", "omites", "omitir",
        "pular", "pula", "pulas", "pulo",
        "hate", "hates", "odia", "odeia",
        "dislike", "dislikes", "fear", "fears", "teme", "dread", "dreads",
        "miss", "misses", "missing", "missed",
        "cancel", "cancels", "cancelled", "canceled", "cancelling",
        "stop", "stops", "stopped", "quit", "quits", "ended", "dropped",
        "cancela", "cancelas", "cancelo", "cancelou", "cancelaste",
        "dejaste", "deixou", "parou",
    }
)

_POSITIVE_PREFERENCE_WORDS: frozenset[str] = frozenset(
    {
        "enjoy", "enjoys", "enjoying", "like", "likes", "love", "loves",
        "gusta", "gustan", "encanta", "gosta", "gostam", "ama", "adora",
        "eat", "eats", "eating", "come", "comes", "comer",
    }
)

_NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "never", "not", "dont", "doesnt", "didnt", "wont", "cannot", "cant",
        "arent", "isnt", "wasnt", "werent", "havent", "hasnt", "hadnt",
        "wouldnt", "couldnt", "shouldnt", "mustnt", "neednt", "aint",
        "without", "sin", "sem",
        "no", "nunca", "nao", "nem", "jamais", "jamas",
    }
)

_THIRD_PERSON_SUBJECTS: tuple[tuple[str, str], ...] = (
    ("your brother", "brother"),
    ("your sister", "sister"),
    ("your mother", "mother"),
    ("your father", "father"),
    ("your mom", "mom"),
    ("your dad", "dad"),
    ("your friend", "friend"),
    ("your partner", "partner"),
    ("your boss", "boss"),
    ("your coworker", "coworker"),
    ("your wife", "wife"),
    ("your husband", "husband"),
    ("your son", "son"),
    ("your daughter", "daughter"),
    ("tu hermano", "hermano"),
    ("tu hermana", "hermana"),
    ("tu madre", "madre"),
    ("tu padre", "padre"),
    ("tu amigo", "amigo"),
    ("tu pareja", "pareja"),
    ("seu irmao", "irmao"),
    ("sua irma", "irma"),
    ("sua mae", "mae"),
    ("seu pai", "pai"),
    ("seu amigo", "amigo"),
    ("sua amiga", "amiga"),
)

_THIRD_PERSON_SUBJECT_PRONOUNS: frozenset[str] = frozenset(
    {
        "she", "they", "someone", "everyone", "anyone", "nobody",
        "ella", "ellos", "ellas", "ele", "ela", "eles", "elas",
    }
)
_ES_IRREGULAR_PARTICIPLES: frozenset[str] = frozenset(
    {
        "visto", "hecho", "dicho", "puesto", "escrito", "abierto", "roto",
        "vuelto", "cubierto", "muerto", "resuelto", "descubierto",
    }
)
_ACCENTED_ES_HE_RE = re.compile(r"\bél\b", re.IGNORECASE)
_PUNCT_CLAUSE_SPLIT_RE = re.compile(r"[.!?;,]+")
_CONTRAST_CONJ_RE = re.compile(
    r"\b(?:but|while|whereas|pero|mientras|mas|enquanto)\b",
    re.IGNORECASE,
)
_COORD_CONJ_RE = re.compile(r"\b(?:and|y|e)\b", re.IGNORECASE)
_COORD_ITEM_SPLIT_RE = re.compile(r"\s*(?:,|\b(?:and|y|e)\b)\s*", re.IGNORECASE)
_CLAUSE_SUBJECT_OPENERS: frozenset[str] = frozenset(
    {
        "you", "your", "i", "my", "we", "our", "he", "she", "they", "it",
        "there", "that", "this", "tu", "tus", "mi", "mis", "su", "sus",
        "usted", "voce", "seu", "sua", "meu", "minha", "ele", "ela",
        "ella", "ellos", "ellas", "eles",
    }
)
_CLAUSE_FINITE_VERBS: frozenset[str] = frozenset(
    {
        "is", "are", "was", "were", "am", "will", "would", "can", "could",
        "should", "have", "has", "had", "do", "does", "did",
        "es", "son", "esta", "estan", "fue", "era", "va", "vas", "vamos",
        "tiene", "tienes", "hay", "sera",
        "sao", "estao", "foi", "vai", "tem",
    }
)
_CONFIRMATION_TAG_GLUE: frozenset[str] = frozenset(
    {
        "to", "for", "you", "me", "it", "that", "this", "right", "true",
        "accurate", "accurately", "correctly", "fair", "fit", "sound", "feel",
        "seem", "match", "sense", "is", "are", "was", "am", "do", "does",
        "did", "would", "a", "an", "the", "or", "not", "so", "well",
        "bien", "es", "asi", "eso", "cierto", "correcto", "preciso", "verdad",
        "te", "lo", "tu", "usted", "parece", "sentido", "o", "no",
        "direito", "certo", "correto", "mesmo", "isso", "verdade", "voce",
        "acha", "ne", "nao", "sim", "e", "esta",
    }
)
_PT_ARTICLE_PRECEDERS: frozenset[str] = frozenset(
    {
        "pular", "pula", "pulas", "pulo", "come", "comes", "comer", "evita",
        "evitas", "evitar", "deixa", "deixar", "de", "para", "com", "sobre",
        "sem", "em", "que", "todo", "todos", "mais", "menos",
    }
)


def _has_disjunctive_alternative(
    statement: str, clause_words: list[str], clause_set: set[str]
) -> bool:
    stmt_words = set(_normalize_reply(statement).split())
    if ("or" in clause_set or "ou" in clause_set) and not ({"or", "ou"} & stmt_words):
        return True
    if "o" in clause_set and "o" not in stmt_words:
        # Ignore Portuguese masculine article "o" (e.g. "pular o almoco").
        pt_markers = {"voce", "almoco", "nao", "entendi", "costuma", "pular", "pula"}
        if not (clause_set & pt_markers):
            for idx, word in enumerate(clause_words):
                if (
                    word == "o"
                    and 0 < idx < len(clause_words) - 1
                    and clause_words[idx - 1] not in _PT_ARTICLE_PRECEDERS
                ):
                    return True
    return False

_SENTENCE_SPLIT_RE = re.compile(r"[.!?;]+")
_NAME_TITLE_PERIOD_RE = re.compile(r"\b(dr|mr|mrs|ms|prof|sr|sra|dra)\.(?=\s+[^.!?;])", re.IGNORECASE)
_INITIAL_PERIOD_RE: regex.Pattern[str] = regex.compile(r"(?<![\p{L}\p{M}\p{N}])(\p{Script=Latin}\p{M}*)\.(?=\s+\S)")


def _split_sentences(text: str) -> list[str]:
    """Split at sentence punctuation, keeping titles and initials such as `Dr. Peña` or `J. P. Peña` whole."""
    return _SENTENCE_SPLIT_RE.split(_INITIAL_PERIOD_RE.sub(r"\1", _NAME_TITLE_PERIOD_RE.sub(r"\1", text)))


def _contains_phrase(normalized_text: str, phrase: str) -> bool:
    return f" {phrase} " in f" {normalized_text} "


def _concept_tokens(text: str) -> set[str]:
    terms = meaningful_tokens(text)
    normalized = set(_normalize_reply(text).split())
    result: set[str] = set()
    for word in terms | normalized:
        concept = _TOKEN_TO_CONCEPT.get(word)
        if concept is not None:
            result.add(concept)
    return result


def _stemmed_terms(text: str) -> set[str]:
    result: set[str] = set()
    for tok in meaningful_tokens(text):
        result.add(tok)
        if len(tok) >= 5 and tok.endswith("s"):
            result.add(tok[:-1])
        if len(tok) >= 6 and tok.endswith("es"):
            result.add(tok[:-2])
    return result


_TEMPORAL_PROPER_NOUNS: frozenset[str] = frozenset(
    {
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "mondays", "tuesdays", "wednesdays", "thursdays", "fridays", "saturdays", "sundays",
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
        "lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo",
        "enero", "febrero", "marzo", "abril", "mayo", "junio",
        "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
        "segunda", "terca", "quarta", "quinta", "sexta",
        "janeiro", "fevereiro", "marco", "maio", "junho",
        "julho", "setembro", "outubro", "novembro", "dezembro",
    }
)

_SECOND_PERSON_MARKERS: frozenset[str] = frozenset(
    {
        "you", "your", "youre", "youve", "yourself",
        "tu", "te", "ti", "tus", "usted", "ustedes", "sueles", "tiendes",
        "voce", "voces", "seu", "sua", "seus", "suas", "costuma", "costumas",
    }
)

_COMMON_OPENERS: frozenset[str] = frozenset(
    {
        "you", "your", "youre", "youve", "i", "ive", "im", "id", "it", "its",
        "sounds", "seems", "feels", "looks", "often", "usually", "sometimes",
        "always", "never", "rarely", "frequently", "lately", "recently", "when",
        "whenever", "if", "that", "this", "there", "here", "do", "does", "did",
        "are", "have", "has", "would", "could", "might", "may", "can", "will",
        "so", "also", "still", "almost", "every", "most", "many", "some", "each",
        "all", "on", "at", "in", "by", "for", "during", "after", "before",
        "since", "until", "while", "although", "though", "even", "overall",
        "somehow", "perhaps", "maybe", "generally", "typically",
        # Spanish
        "tu", "te", "ti", "usted", "parece", "he", "noto", "a", "menudo",
        "sueles", "siempre", "nunca", "frecuentemente", "ultimamente", "cuando",
        "que", "es", "estabas", "estas", "en", "con", "por", "para", "casi",
        "cada", "muchos", "muchas", "algunos", "algunas", "durante", "despues",
        "antes", "desde", "mientras", "aunque", "incluso", "quizas", "tal",
        "si", "de", "tiendes", "sientes",
        # Portuguese
        "voce", "voces", "tenho", "notei", "costuma", "costumas", "sempre",
        "frequentemente", "muitas", "vezes", "quando", "em", "com", "o", "os",
        "as", "um", "uma", "quase", "muitos", "alguns", "algumas", "depois",
        "embora", "talvez", "na", "no", "nos", "nas", "ao",
        "aos", "pelo", "pela", "tende", "tendes", "sente", "tem",
    }
)

_APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02bc\u2032]")
_RAW_WORD_RE: regex.Pattern[str] = regex.compile(
    r"\p{L}[\p{L}\p{M}]*(?:['\u2018\u2019\u02bc\u2032\u2010-]\p{L}[\p{L}\p{M}]*)*"
)


def _has_unexpected_named_subject(statement: str, raw_clause: str) -> bool:
    """Return True when `raw_clause` attributes the claim to an unnamed/unexpected proper noun."""
    raw_words = _RAW_WORD_RE.findall(raw_clause)
    if not raw_words:
        return False
    stmt_words = set(_normalize_reply(statement).split())
    stmt_stems = _stemmed_terms(statement)
    stmt_concepts = _concept_tokens(statement)
    clause_norm_words = [_normalize_reply(w) for w in raw_words]
    has_second_person = any(w in _SECOND_PERSON_MARKERS for w in clause_norm_words)

    def _matches_claim(low: str) -> bool:
        return (
            low in stmt_words
            or low in stmt_stems
            or (
                len(low) >= 5
                and low.endswith("s")
                and (low[:-1] in stmt_words or low[:-1] in stmt_stems)
            )
            or (
                len(low) >= 6
                and low.endswith("es")
                and (low[:-2] in stmt_words or low[:-2] in stmt_stems)
            )
            or (
                _TOKEN_TO_CONCEPT.get(low) is not None
                and _TOKEN_TO_CONCEPT.get(low) in stmt_concepts
            )
        )

    for idx, word in enumerate(raw_words):
        if not _is_capitalized_name_form(word):
            continue
        low = clause_norm_words[idx]
        if not low or low in {"i", "ive", "im", "id"}:
            continue
        if low in _TEMPORAL_PROPER_NOUNS or _matches_claim(low):
            continue
        if idx > 0:
            # Mid-clause capitalized word not in the claim or temporal nouns
            # (e.g. "I notice Sam skips lunch") names a third-party entity.
            return True
        # Clause-initial capitalization is ordinary sentence case: allow standard
        # openers, adverbs (-ly / -mente), and clauses with a clear 2nd-person
        # owner subject where the lead word is not acting as a 3rd-person subject.
        if low in _COMMON_OPENERS or low.endswith(("ly", "mente")):
            continue
        if not has_second_person:
            return True
        # Even if "you" appears later ("Sam skips lunch for you"), a capitalized
        # lead word directly followed by a claim verb is a named subject.
        if len(clause_norm_words) > 1 and _matches_claim(clause_norm_words[1]):
            return True
    return False


_POSSESSIVE_SUBJECT_DETS: frozenset[str] = frozenset(
    {"your", "tu", "tus", "seu", "sua", "seus", "suas"}
)
_POSSESSIVE_SUBJECT_PRECEDERS: frozenset[str] = frozenset(
    {
        "that", "que", "like", "notice", "noticed", "seems", "sounds", "feels",
        "parece", "notado", "notei", "think", "hear", "heard", "when", "if",
        "because", "whenever", "since", "cuando", "quando", "porque",
        "and", "y", "e",
    }
)
_NON_POSSESSIVE_AFTER_TU: frozenset[str] = frozenset(
    {
        "own", "self", "esta", "estas", "eres", "tienes", "sueles", "tiendes",
        "vas", "puedes", "quieres", "sientes", "haces", "dices", "hablas",
    }
)


_POSSESSIVE_OBJECT_PREPS: frozenset[str] = frozenset(
    {
        "to", "for", "of", "in", "at", "on", "with", "about", "from", "by",
        "a", "de", "en", "em", "con", "com", "para", "por", "sobre",
        "no", "na", "nos", "nas", "do", "da", "dos", "das", "del", "al",
    }
)
_ARTICLE_A_CLAUSE_OPENERS: frozenset[str] = frozenset(
    {
        "que", "e", "y", "mas", "pero", "porque", "quando", "cuando",
        "se", "si", "como", "onde", "donde", "entao", "tambem", "agora",
        "hoje", "ontem", "sempre", "talvez", "realmente", "aparentemente",
        "parece", "sinto", "notei", "notado", "acho", "penso", "disse",
        "diz", "fala", "verdade", "claro", "certo", "pois", "ou", "nem",
    }
)
_STATEMENT_NP_DETS: frozenset[str] = frozenset(
    {
        "your", "my", "our", "his", "her", "their", "its",
        "tu", "tus", "mi", "mis", "su", "sus",
        "seu", "seus", "sua", "suas", "meu", "meus", "minha", "minhas",
        "teu", "teus", "tua", "tuas", "nosso", "nossa", "nossos", "nossas",
        "the", "a", "an", "el", "la", "los", "las", "o", "os", "as",
        "un", "una", "unos", "unas", "um", "uma", "uns", "umas",
    }
)


def _term_is_subject_in_statement(head: str, statement: str) -> bool:
    """Return True only when ``head`` occupies grammatical subject position in ``statement``.

    Rejects both prepositional objects (``Learning French with your teacher``) and
    direct/indirect verb objects (``Teaching your brother French``). Allows at
    most one pre-nominal modifier between a leading determiner and ``head``
    (e.g. ``Your older brother``).
    """
    clauses = _split_sentences(statement)
    for clause in clauses:
        for subclause in _COORD_CONJ_RE.split(clause):
            s_toks = _normalize_reply(subclause).split()
            if not s_toks:
                continue
            for idx, tok in enumerate(s_toks):
                if not _term_matches_clause(
                    head, {tok}, _stemmed_terms(tok), _concept_tokens(tok)
                ):
                    continue
                prefix = s_toks[:idx]
                if all(
                    w in _STATEMENT_NP_DETS or w in _ARTICLE_A_CLAUSE_OPENERS
                    for w in prefix
                ):
                    return True
                # Allow one pre-nominal modifier directly after a leading
                # determiner/possessive (e.g. "your older brother", "my younger sister").
                if (
                    len(prefix) >= 2
                    and all(
                        w in _STATEMENT_NP_DETS or w in _ARTICLE_A_CLAUSE_OPENERS
                        for w in prefix[:-1]
                    )
                    and prefix[-2] in _STATEMENT_NP_DETS
                    and prefix[-1] not in _POSSESSIVE_OBJECT_PREPS
                ):
                    return True
    return False


_SUBJECT_NP_STOP_WORDS: frozenset[str] = frozenset(
    {
        "is", "are", "was", "were", "has", "have", "had", "will", "would",
        "can", "could", "should", "may", "might", "must", "does", "do", "did",
        "te", "me", "se", "le", "lo", "la", "nos", "lhe", "lhes",
        "esta", "estan", "estao", "estaba", "estava", "es", "son", "sao",
        "era", "foi", "vai", "va", "tem", "tiene", "pode", "puede",
        "and", "or", "but", "that", "who", "which", "y", "o", "pero", "que",
        "e", "ou", "mas",
    }
)
_SUBJECT_NP_PRE_MODIFIERS: frozenset[str] = frozenset(
    {
        "older", "younger", "elder", "big", "little", "best", "close",
        "favorite", "favourite", "new", "old", "other", "first", "second",
        "mayor", "menor", "mejor", "querido", "querida", "nuevo", "nueva",
        "viejo", "vieja", "gran", "otro", "otra",
        "melhor", "velho", "velha", "novo", "nova", "outro", "outra",
    }
)
_SUBJECT_NP_POST_MODIFIERS: frozenset[str] = frozenset(
    {
        "mayor", "menor", "mejor", "querido", "querida", "nuevo", "nueva",
        "viejo", "vieja", "mais", "mas", "velho", "velha", "novo", "nova",
        "melhor", "junior", "senior", "older", "younger",
    }
)


_LANGUAGE_PROPER_NOUNS: frozenset[str] = frozenset(
    {
        "english", "spanish", "portuguese", "french", "german", "italian",
        "japanese", "chinese", "mandarin", "korean", "russian", "arabic",
        "hindi", "dutch", "swedish", "polish", "greek", "turkish", "latin",
        "ingles", "espanol", "portugues", "frances", "aleman", "alemao",
        "italiano", "japones", "chino", "chines", "coreano", "ruso", "russo",
        "arabe",
    }
)
_NAME_PARTICLES: frozenset[str] = frozenset(
    {
        "da", "de", "do", "das", "dos", "del", "di", "du",
        "la", "las", "los", "el", "van", "von", "mc", "mac",
        "der", "den", "ter", "ten", "des", "le",
    }
)


def _is_uncased_letter(letter: str) -> bool:
    return letter.isalpha() and not letter.islower() and not letter.isupper() and letter not in {"ª", "º"}


def _is_capitalized_name_form(raw: str) -> bool:
    if not raw:
        return False
    if raw[0].isupper() or any(_is_uncased_letter(letter) for letter in raw):
        return True
    normalized = _APOSTROPHE_RE.sub("'", raw)
    return (
        len(normalized) >= 3
        and normalized[:2].casefold() in {"d'", "l'", "o'"}
        and normalized[2].isupper()
    )


def _is_name_token(raw: str, norm: str) -> bool:
    return (
        _is_capitalized_name_form(raw)
        and norm not in _SUBJECT_NP_STOP_WORDS
        and norm not in _POSSESSIVE_OBJECT_PREPS
        and norm not in _STATEMENT_NP_DETS
        and norm not in _TEMPORAL_PROPER_NOUNS
        and norm not in _LANGUAGE_PROPER_NOUNS
    )


def _consume_participant_name(
    raw_tokens: list[str], norm_tokens: list[str], start: int
) -> tuple[tuple[str, ...], int]:
    """Consume an ordered multi-word participant name (including surname particles)."""
    parts: list[str] = []
    k = start
    while k < len(norm_tokens):
        if _is_name_token(raw_tokens[k], norm_tokens[k]):
            parts.append(norm_tokens[k])
            k += 1
            continue
        if parts and norm_tokens[k] in _NAME_PARTICLES:
            look = k + 1
            while (
                look < len(norm_tokens)
                and look - k < 2
                and norm_tokens[look] in _NAME_PARTICLES
            ):
                look += 1
            if look < len(norm_tokens) and _is_name_token(
                raw_tokens[look], norm_tokens[look]
            ):
                parts.extend(norm_tokens[k : look + 1])
                k = look + 1
                continue
        break
    return tuple(parts), k


def _extract_possessive_subject_nps(
    text: str, *, allow_framing: bool = False
) -> list[tuple[set[str], tuple[str, ...]]]:
    """Extract ``(role_tokens, ordered_name_tokens)`` pairs for possessive subject NPs in ``text``.

    Captures pre-nominal modifiers (``your older brother`` -> ``({'older', 'brother'}, ())``),
    post-nominal modifiers (``tu hermano mayor`` -> ``({'hermano', 'mayor'}, ())``,
    ``seu irmão mais velho`` -> ``({'irmao', 'velho'}, ())``), and ordered multi-word
    participant names separately (``your friend Alex da Silva`` ->
    ``({'friend'}, ('alex', 'da', 'silva'))``) so names are matched by exact ordered
    equality rather than singular/plural stemming or unordered token sets.
    """
    nps: list[tuple[set[str], tuple[str, ...]]] = []
    for clause in _split_sentences(text):
        for subclause in _COORD_CONJ_RE.split(clause):
            raw_tokens = _RAW_WORD_RE.findall(subclause)
            norm_tokens = [_normalize_reply(w) for w in raw_tokens]
            if len(norm_tokens) < 2:
                continue
            for idx in range(len(norm_tokens) - 1):
                det = norm_tokens[idx]
                if det not in _POSSESSIVE_SUBJECT_DETS:
                    continue
                if det == "tu" and raw_tokens[idx].casefold() == "tú":
                    continue
                prefix = norm_tokens[:idx]
                at_clause_start = all(
                    w in _STATEMENT_NP_DETS or w in _ARTICLE_A_CLAUSE_OPENERS
                    for w in prefix
                )
                after_framing = False
                if allow_framing and not at_clause_start and idx > 0:
                    prev = norm_tokens[idx - 1]
                    if prev in _POSSESSIVE_SUBJECT_PRECEDERS:
                        after_framing = True
                    elif (
                        prev in {"a", "o", "as", "os", "el", "la", "los", "las"}
                        and raw_tokens[idx - 1].casefold() == prev
                        and idx >= 2
                        and norm_tokens[idx - 2]
                        in (_POSSESSIVE_SUBJECT_PRECEDERS | _ARTICLE_A_CLAUSE_OPENERS)
                    ):
                        after_framing = True
                if not (at_clause_start or after_framing):
                    continue
                head = norm_tokens[idx + 1]
                if head in _NON_POSSESSIVE_AFTER_TU:
                    continue
                role_tokens: set[str] = {head}
                name_parts: list[str] = []
                j = idx + 2
                # Pre-nominal modifier + noun (e.g. "older brother").
                if (
                    head in _SUBJECT_NP_PRE_MODIFIERS
                    and j < len(norm_tokens)
                    and norm_tokens[j] not in _SUBJECT_NP_STOP_WORDS
                    and norm_tokens[j] not in _POSSESSIVE_OBJECT_PREPS
                ):
                    noun = norm_tokens[j]
                    role_tokens.add(noun)
                    j += 1
                    head = noun
                # Optional ordered participant name right after a role noun.
                first_name, j = _consume_participant_name(raw_tokens, norm_tokens, j)
                name_parts.extend(first_name)
                # Optional post-nominal qualifiers (e.g. "mayor", "menor",
                # "mais velho", "mais novo").
                post_steps = 0
                while (
                    j < len(norm_tokens)
                    and post_steps < 2
                    and norm_tokens[j] in _SUBJECT_NP_POST_MODIFIERS
                ):
                    if norm_tokens[j] not in {"mais", "mas"}:
                        role_tokens.add(norm_tokens[j])
                    j += 1
                    post_steps += 1
                # Optional ordered participant name after post-nominal qualifiers.
                post_name, j = _consume_participant_name(raw_tokens, norm_tokens, j)
                name_parts.extend(post_name)
                nps.append((role_tokens, tuple(name_parts)))
                break
    return nps


def _mid_clause_proper_names(text: str) -> set[str]:
    """Return accent-folded capitalized participant names appearing mid-clause."""
    names: set[str] = set()
    for clause in _split_sentences(text):
        raw_tokens = _RAW_WORD_RE.findall(clause)
        for idx, raw in enumerate(raw_tokens):
            if idx == 0 or not _is_capitalized_name_form(raw):
                continue
            low = _normalize_reply(raw)
            if (
                not low
                or low in {"i", "ive", "im", "id"}
                or low in _TEMPORAL_PROPER_NOUNS
                or low in _LANGUAGE_PROPER_NOUNS
            ):
                continue
            names.add(low)
    return names


def _extract_plain_named_subjects(
    text: str, known_names: set[str], *, allow_framing: bool = False
) -> list[tuple[str, ...]]:
    """Extract ordered plain proper-name subject tuples (e.g. ``('alex', 'da', 'silva')``)."""
    if not known_names:
        return []
    subjects: list[tuple[str, ...]] = []
    for clause in _split_sentences(text):
        for subclause in _COORD_CONJ_RE.split(clause):
            raw_tokens = _RAW_WORD_RE.findall(subclause)
            norm_tokens = [_normalize_reply(w) for w in raw_tokens]
            if len(norm_tokens) < 2:
                continue
            for idx, low in enumerate(norm_tokens):
                if low not in known_names or not _is_capitalized_name_form(
                    raw_tokens[idx]
                ):
                    continue
                prefix = norm_tokens[:idx]
                at_clause_start = all(
                    w in _STATEMENT_NP_DETS or w in _ARTICLE_A_CLAUSE_OPENERS
                    for w in prefix
                )
                after_framing = False
                if allow_framing and not at_clause_start and idx > 0:
                    prev = norm_tokens[idx - 1]
                    if prev in _POSSESSIVE_SUBJECT_PRECEDERS:
                        after_framing = True
                    elif (
                        prev in {"a", "o", "as", "os", "el", "la", "los", "las"}
                        and raw_tokens[idx - 1].casefold() == prev
                        and idx >= 2
                        and norm_tokens[idx - 2]
                        in (_POSSESSIVE_SUBJECT_PRECEDERS | _ARTICLE_A_CLAUSE_OPENERS)
                    ):
                        after_framing = True
                if at_clause_start or after_framing:
                    ordered_name, _end = _consume_participant_name(
                        raw_tokens, norm_tokens, idx
                    )
                    subjects.append(ordered_name or (low,))
                    break
    return subjects


def _canonical_identity_text(value: str) -> str:
    """Case-fold for comparison while keeping every diacritic that tells two names apart."""
    folded = unicodedata.normalize("NFC", _APOSTROPHE_RE.sub("'", value)).casefold()
    return " ".join(unicodedata.normalize("NFC", folded).split())


# Spanish and Portuguese function words whose accented and plain forms differ in meaning, not person.
_ACCENT_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "el", "tu", "si", "mas", "mi", "te", "se", "de", "que", "como", "cuando",
        "donde", "quien", "cual", "cuanto", "solo", "aun", "esta", "este", "esa",
        "ese", "e", "a", "por", "tem", "vem", "pelo", "pode", "para", "o", "as",
        "nos", "da",
    }
)


def _accent_words(text: str) -> list[tuple[str, str]]:
    """Every word of `text` as (case- and accent-folded, case-folded) forms."""
    words: list[tuple[str, str]] = []
    for raw in _RAW_WORD_RE.findall(text):
        identity = _canonical_identity_text(raw)
        words.append((_fold_reply_marks(identity), identity))
    return words


def _accent_collisions(words: Sequence[tuple[str, str]]) -> set[str]:
    spellings: dict[str, set[str]] = {}
    for folded, identity in words:
        if folded not in _ACCENT_FUNCTION_WORDS:
            spellings.setdefault(folded, set()).add(identity)
    return {folded for folded, forms in spellings.items() if len(forms) > 1}


def _has_accent_colliding_role_mismatch(statement: str, reply: str) -> bool:
    """Whether words told apart only by accents appear in another order than in the claim.

    Applies when the claim or the reply alone spells one folded word two ways, as with two
    people called Peña and Pena, in any case, with initials or titles, NFC or NFD. One
    person's name written without its accent stays tolerated.
    """
    claim = _accent_words(statement)
    answer = _accent_words(reply)
    colliding = _accent_collisions(claim) | _accent_collisions(answer)
    if not colliding:
        return False
    return [identity for folded, identity in claim if folded in colliding] != [
        identity for folded, identity in answer if folded in colliding
    ]


def _np_matches(
    left: tuple[set[str], tuple[str, ...]], right: tuple[set[str], tuple[str, ...]]
) -> bool:
    """Return True when ordered participant names match exactly and role tokens align in both directions."""
    left_roles, left_names = left
    right_roles, right_names = right
    if left_names != right_names:
        return False
    right_text = " ".join(sorted(right_roles))
    right_stems = _stemmed_terms(right_text)
    right_concepts = _concept_tokens(right_text)
    left_text = " ".join(sorted(left_roles))
    left_stems = _stemmed_terms(left_text)
    left_concepts = _concept_tokens(left_text)
    return all(
        _term_matches_clause(tok, right_roles, right_stems, right_concepts)
        for tok in left_roles
    ) and all(
        _term_matches_clause(tok, left_roles, left_stems, left_concepts)
        for tok in right_roles
    )


def _has_third_person_possessive_subject(
    statement: str, clause_words: list[str], raw_clause: str
) -> bool:
    """Return True when third-person possessive subject roles or qualifiers disagree between claim and reply."""
    stmt_words = set(_normalize_reply(statement).split())
    stmt_stems = _stemmed_terms(statement)
    stmt_concepts = _concept_tokens(statement)
    # Use raw-word tokenization so each occurrence of Spanish "tú" vs "tu"
    # is inspected at its own exact position (e.g. "Tú dices que tu profesor").
    if raw_clause:
        raw_tokens = _RAW_WORD_RE.findall(raw_clause)
        norm_tokens = [_normalize_reply(w) for w in raw_tokens]
    else:
        raw_tokens = list(clause_words)
        norm_tokens = list(clause_words)
    if len(norm_tokens) < 2:
        return False
    reply_text = raw_clause or " ".join(clause_words)
    stmt_nps = _extract_possessive_subject_nps(statement)
    reply_nps = _extract_possessive_subject_nps(reply_text, allow_framing=True)
    # Direction 1: reply puts 'your/tu/seu <role>' at subject position, but claim does not
    # (or claim has a different name/age qualifier on its subject NP, e.g. Alex vs Sam or
    # older/mayor/mais velho vs younger/menor/mais novo).
    for idx in range(len(norm_tokens) - 1):
        det = norm_tokens[idx]
        if det not in _POSSESSIVE_SUBJECT_DETS:
            continue
        if det == "tu" and raw_tokens[idx].casefold() == "tú":
            continue
        prev = norm_tokens[idx - 1] if idx > 0 else ""
        if prev in _POSSESSIVE_OBJECT_PREPS:
            # In Portuguese, clause-initial "A sua professora..." or
            # "que a sua professora..." uses feminine definite article "a",
            # NOT the object preposition "a" (which contracts to "à" before "sua").
            if not (
                prev == "a"
                and raw_tokens[idx - 1].casefold() == "a"
                and (
                    idx == 1
                    or norm_tokens[idx - 2] in _ARTICLE_A_CLAUSE_OPENERS
                )
            ):
                continue
        if prev and _term_matches_clause(prev, stmt_words, stmt_stems, stmt_concepts):
            continue
        head = norm_tokens[idx + 1]
        if head in _NON_POSSESSIVE_AFTER_TU:
            continue
        if not _term_is_subject_in_statement(head, statement):
            return True
    # Compare full distinguishing subject NPs in both directions whenever either side
    # has a possessive subject NP.
    if stmt_nps:
        if not reply_nps:
            return True
        if not all(
            any(_np_matches(s_np, r_np) for r_np in reply_nps) for s_np in stmt_nps
        ):
            return True
    if reply_nps and stmt_nps:
        if not all(
            any(_np_matches(r_np, s_np) for s_np in stmt_nps) for r_np in reply_nps
        ):
            return True
    # Also compare plain proper-name subjects (e.g. "Alex teaches Sam French" vs
    # "Sam teaches Alex French") when neither side uses possessive role phrases.
    if not stmt_nps and not reply_nps:
        known_names = _mid_clause_proper_names(statement) | _mid_clause_proper_names(
            reply_text
        )
        if known_names:
            stmt_plain = _extract_plain_named_subjects(statement, known_names)
            reply_plain = _extract_plain_named_subjects(
                reply_text, known_names, allow_framing=True
            )
            if stmt_plain and (
                not reply_plain
                or not all(sp in reply_plain for sp in stmt_plain)
                or not all(rp in stmt_plain for rp in reply_plain)
            ):
                return True
            if reply_plain and not stmt_plain:
                return True
    return False


def _clause_contradicts_claim(
    statement: str, normalized_clause: str, *, raw_clause: str = ""
) -> bool:
    stmt_words = set(_normalize_reply(statement).split())
    cleaned = normalized_clause
    for idiom in ("sounds like", "feels like", "seems like", "looks like"):
        cleaned = cleaned.replace(idiom, " ")
    clause_words = cleaned.split()
    clause_set = set(clause_words)
    stmt_avoids = bool(stmt_words & _AVOIDANCE_STANCE_WORDS)
    stmt_likes = bool(stmt_words & _POSITIVE_PREFERENCE_WORDS)
    clause_avoids = bool(clause_set & _AVOIDANCE_STANCE_WORDS)
    clause_likes = bool(clause_set & _POSITIVE_PREFERENCE_WORDS)
    if stmt_avoids and (clause_likes or not clause_avoids):
        return True
    if stmt_likes and (clause_avoids or not clause_likes):
        return True
    # Reject polarity inversion across negation in either direction.
    stmt_negated = bool(stmt_words & _NEGATION_WORDS)
    clause_negated = bool(clause_set & _NEGATION_WORDS)
    if stmt_negated != clause_negated:
        return True
    # Reject third-person subject attribution when the claim is about the owner.
    for phrase, noun in _THIRD_PERSON_SUBJECTS:
        if _contains_phrase(normalized_clause, phrase) and noun not in stmt_words:
            return True
    if _has_third_person_possessive_subject(statement, clause_words, raw_clause):
        return True
    if (
        clause_words
        and clause_words[0] == "el"
        and "el" not in stmt_words
    ):
        return True
    if any(
        pron in clause_set and pron not in stmt_words
        for pron in _THIRD_PERSON_SUBJECT_PRONOUNS
    ):
        return True
    if "he" in clause_set and "he" not in stmt_words:
        # Distinguish English 3rd-person "he" from Spanish 1st-person auxiliary "he"
        # (e.g. "Hoy he notado que te saltas el almuerzo").
        for idx, tok in enumerate(clause_words):
            if tok != "he":
                continue
            next_tok = clause_words[idx + 1] if idx + 1 < len(clause_words) else ""
            is_spanish_aux = bool(
                next_tok
                and (
                    next_tok.endswith(("ado", "ido"))
                    or next_tok in _ES_IRREGULAR_PARTICIPLES
                )
            )
            if not is_spanish_aux:
                return True
    if (
        raw_clause
        and _ACCENTED_ES_HE_RE.search(raw_clause)
        and not _ACCENTED_ES_HE_RE.search(statement)
    ):
        return True
    if _has_disjunctive_alternative(statement, clause_words, clause_set):
        return True
    if raw_clause and _has_unexpected_named_subject(statement, raw_clause):
        return True
    return False


def _semantic_reflection_match(
    statement: str, text: str, embedder: object | None
) -> bool:
    if embedder is None:
        return False
    embed_query = getattr(embedder, "embed_query", None)
    if not callable(embed_query):
        return False
    try:
        import numpy as np

        from therapy.knowledge.embeddings import cosine_similarity

        v_stmt = np.asarray(embed_query(statement), dtype=np.float32)
        v_reply = np.asarray(embed_query(text), dtype=np.float32)
        if v_stmt.size < 2 or v_reply.size != v_stmt.size:
            return False
        # Ignore constant fallback vectors (e.g., uniform placeholder embeddings).
        if bool(np.allclose(v_stmt, v_stmt[0])) or bool(
            np.allclose(v_reply, v_reply[0])
        ):
            return False
        return float(cosine_similarity(v_stmt, v_reply)) >= 0.65
    except Exception:
        return False


def _required_coordinated_operands(statement: str) -> list[set[str]]:
    """Return required substantive operand groups for coordinated claims (e.g. 'painting and pottery')."""
    stmt_words = set(_normalize_reply(statement).split())
    if not ({"and", "y", "e"} & stmt_words):
        return []
    parts = [p.strip() for p in _COORD_ITEM_SPLIT_RE.split(statement) if p.strip()]
    if len(parts) < 2:
        return []
    from therapy.knowledge.user_model import (
        _TOKEN_RE,  # pyright: ignore[reportPrivateUsage]
        _TOPIC_STOPWORDS,  # pyright: ignore[reportPrivateUsage]
    )

    groups: list[set[str]] = []
    for part in parts:
        toks = [
            tok
            for tok in _TOKEN_RE.findall(fold_boundary_text(part))
            if len(tok) >= 3 and tok not in _TOPIC_STOPWORDS
        ]
        if not toks:
            continue
        # Require the head object noun of each coordinated clause, and when a
        # clause carries its own non-preference predicate (e.g. "studying Japanese"
        # or "teaches pottery"), require that predicate too.
        groups.append({toks[-1]})
        if len(toks) >= 2 and toks[0] not in _POSITIVE_PREFERENCE_WORDS:
            groups.append({toks[0]})
    return groups if len(groups) >= 2 else []


def _term_matches_clause(
    term: str,
    clause_terms: set[str],
    clause_stems: set[str],
    clause_concepts: set[str],
) -> bool:
    if (
        term in clause_terms
        or term in clause_stems
        or (len(term) >= 5 and term.endswith("s") and term[:-1] in clause_stems)
        or (len(term) >= 6 and term.endswith("es") and term[:-2] in clause_stems)
        or (
            len(term) >= 5
            and term.endswith("ies")
            and (term[:-3] + "y") in clause_stems
        )
        or (
            len(term) >= 4
            and term.endswith("y")
            and (term[:-1] + "ies") in clause_stems
        )
    ):
        return True
    term_concepts = _concept_tokens(term)
    return bool(term_concepts and (term_concepts & clause_concepts))


def _coordinated_clauses_align(clause: str, statement: str) -> bool:
    """For multi-predicate coordinated claims, verify 1-to-1 predicate+object pairing per clause."""
    stmt_parts = [p.strip() for p in _COORD_CONJ_RE.split(statement) if p.strip()]
    if len(stmt_parts) < 2:
        return True
    reply_parts = [p.strip() for p in _COORD_CONJ_RE.split(clause) if p.strip()]
    if len(reply_parts) < len(stmt_parts):
        return True
    from therapy.knowledge.user_model import (
        _TOKEN_RE,  # pyright: ignore[reportPrivateUsage]
        _TOPIC_STOPWORDS,  # pyright: ignore[reportPrivateUsage]
    )

    # Each branch requires (obj_tokens, pred_term, pred_is_positive_pref).
    stmt_branch_reqs: list[tuple[tuple[str, ...], str | None, bool]] = []
    for part in stmt_parts:
        part_norm_words = _normalize_reply(part).split()
        toks = [
            tok
            for tok in _TOKEN_RE.findall(fold_boundary_text(part))
            if len(tok) >= 3 and tok not in _TOPIC_STOPWORDS
        ]
        if not toks:
            continue
        has_pref = bool(set(part_norm_words) & _POSITIVE_PREFERENCE_WORDS)
        pred: str | None = None
        obj_slice = toks
        if has_pref and len(toks) >= 2:
            pref_idx = next(
                (i for i, t in enumerate(toks[:-1]) if t in _POSITIVE_PREFERENCE_WORDS),
                0,
            )
            pred = toks[pref_idx]
            obj_slice = toks[pref_idx + 1 :]
        elif len(toks) >= 2:
            pred = toks[0]
            obj_slice = toks[1:]
        obj_tokens = tuple(
            t for t in obj_slice if t not in _POSSESSIVE_OBJECT_PREPS
        ) or (toks[-1],)
        stmt_branch_reqs.append((obj_tokens, pred, has_pref))
    # Enforce 1-to-1 branch alignment whenever >=2 coordinated claim branches
    # each carry both a predicate (including preference predicates like
    # "enjoys"/"disfrutas"/"te gusta"/"gosta") and an object.
    if sum(1 for _o, pred, pref in stmt_branch_reqs if pred is not None or pref) < 2:
        return True
    reply_views = [
        (
            meaningful_tokens(rp),
            _stemmed_terms(rp),
            _concept_tokens(rp),
            set(_normalize_reply(rp).split()),
        )
        for rp in reply_parts
    ]
    used_reply_indices: set[int] = set()

    def _branch_matches(
        req: tuple[tuple[str, ...], str | None, bool],
        view: tuple[set[str], set[str], set[str], set[str]],
    ) -> bool:
        obj_tokens, pred, has_pref = req
        r_terms, r_stems, r_concepts, r_words = view
        if not all(
            _term_matches_clause(obj, r_terms, r_stems, r_concepts)
            for obj in obj_tokens
        ):
            return False
        if has_pref:
            return bool(r_words & _POSITIVE_PREFERENCE_WORDS) or (
                pred is not None
                and _term_matches_clause(pred, r_terms, r_stems, r_concepts)
            )
        if pred is not None:
            return _term_matches_clause(pred, r_terms, r_stems, r_concepts)
        return True

    def _assign(s_idx: int) -> bool:
        if s_idx == len(stmt_branch_reqs):
            return True
        req = stmt_branch_reqs[s_idx]
        for r_idx, view in enumerate(reply_views):
            if r_idx in used_reply_indices:
                continue
            if _branch_matches(req, view):
                used_reply_indices.add(r_idx)
                if _assign(s_idx + 1):
                    return True
                used_reply_indices.remove(r_idx)
        return False

    return _assign(0)


def _is_trailing_proposition(
    part: str,
    statement: str,
    *,
    claim_has_coord: bool,
    extra_coord: bool = False,
) -> bool:
    """Whether a trailing coordinated segment introduces a separate proposition."""
    words = _normalize_reply(part).split()
    if not words:
        return False
    if extra_coord:
        # Reply introduces more coordinated clauses than the claim itself
        # (e.g. "and sell pottery" or "and teach pottery"): treat as a separate
        # trailing assertion so "Yes" never rubber-stamps an extended claim.
        return True
    part_terms = meaningful_tokens(part)
    claim_terms = meaningful_tokens(statement)
    part_stems = _stemmed_terms(part)
    claim_stems = _stemmed_terms(statement)
    stmt_concepts = _concept_tokens(statement)
    part_concepts = _concept_tokens(part)
    shares_claim = bool(
        (part_terms & claim_terms)
        or (part_stems & claim_stems)
        or (part_concepts & stmt_concepts)
    )
    if claim_has_coord:
        return not shares_claim
    if len(words) <= 2:
        return False
    if words[0] in _CLAUSE_SUBJECT_OPENERS or bool(set(words) & _CLAUSE_FINITE_VERBS):
        return True
    return True


def _clause_grounds_claim(
    clause: str,
    statement: str,
    *,
    has_reflective_framing: bool,
    embedder: object | None,
) -> bool:
    normalized_clause = _normalize_reply(clause)
    if not normalized_clause:
        return False
    if _clause_contradicts_claim(statement, normalized_clause, raw_clause=clause):
        return False
    claim_terms = meaningful_tokens(statement)
    clause_terms = meaningful_tokens(clause)
    clause_stems = _stemmed_terms(clause)
    stmt_concepts = _concept_tokens(statement)
    clause_concepts = _concept_tokens(clause)
    coord_groups = _required_coordinated_operands(statement)
    if coord_groups:
        all_coord_matched = all(
            any(
                _term_matches_clause(term, clause_terms, clause_stems, clause_concepts)
                for term in group
            )
            for group in coord_groups
        )
        if not all_coord_matched:
            clause_has_coord = bool({"and", "y", "e"} & set(normalized_clause.split()))
            has_same_lang_overlap = any(
                _term_matches_clause(term, clause_terms, clause_stems, clause_concepts)
                for term in claim_terms
            )
            if has_same_lang_overlap or not clause_has_coord:
                return False
        if not _coordinated_clauses_align(clause, statement):
            return False
    if len(claim_terms) >= 2:
        if boundary_matches(statement, clause):
            return True
        overlap = sum(
            1
            for term in claim_terms
            if _term_matches_clause(term, clause_terms, clause_stems, clause_concepts)
        )
        if overlap >= max(2, (len(claim_terms) * 2 + 2) // 3):
            return True
    elif len(claim_terms) == 1:
        return bool(claim_terms <= clause_terms and has_reflective_framing)
    if stmt_concepts:
        concept_overlap = len(stmt_concepts & clause_concepts)
        if len(stmt_concepts) >= 2 and concept_overlap >= max(
            2, (len(stmt_concepts) * 2 + 2) // 3
        ):
            return True
        if len(stmt_concepts) == 1 and concept_overlap == 1 and has_reflective_framing:
            return True
    if len(claim_terms) >= 2:
        return _semantic_reflection_match(statement, clause, embedder)
    return False


def _is_standalone_confirmation_sentence(normalized_sentence: str) -> bool:
    """Whether `normalized_sentence` is purely a confirmation check without a new substantive subject."""
    remainder = f" {normalized_sentence} "
    matched = False
    for cue in sorted(_CONFIRMATION_CUES, key=len, reverse=True):
        needle = f" {cue} "
        if needle in remainder:
            remainder = remainder.replace(needle, " ")
            matched = True
    if not matched:
        return False
    leftover = [tok for tok in remainder.split() if tok not in _CONFIRMATION_TAG_GLUE]
    return len(leftover) == 0


def _reflection_statement(reflection: str) -> str:
    statement = reflection
    if ":" in statement:
        statement = statement.split(":", 1)[1]
    suffix = "Does that feel accurate to you?"
    if statement.rstrip().endswith(suffix):
        statement = statement.rstrip()[: -len(suffix)]
    return statement.strip()


def _confirmation_target(sentences: Sequence[str]) -> str:
    """The sentences an owner's "Yes" answers.

    After a pure confirmation tag ("Is that right?") that is the preceding sentence too; a final
    sentence with its own substantive question ("Is your appointment on Friday, is that right?")
    stands alone.
    """
    if len(sentences) >= 2 and _is_standalone_confirmation_sentence(_normalize_reply(sentences[-1])):
        return ". ".join([sentences[-2], sentences[-1]])
    return sentences[-1]


def _reply_sentences(reply: str) -> list[str]:
    return [s.strip() for s in _split_sentences(reply) if s.strip()]


def reflection_surfaced_in_reply(
    reply: str,
    insight: DeliveredInsight,
    *,
    embedder: object | None = None,
) -> bool:
    """Return True only when the committed reply actually raised `insight`."""
    cleaned_reply = _canonical_identity_text(reply)
    if not cleaned_reply:
        return False
    normalized_reply = _normalize_reply(reply)
    if any(_contains_phrase(normalized_reply, cue) for cue in _DISCLAIMER_CUES):
        return False
    reflection = str(insight.get("reflection") or "")
    cleaned_reflection = _canonical_identity_text(reflection)
    if cleaned_reflection and cleaned_reply.rstrip().endswith(cleaned_reflection):
        return True
    stmt_for_legacy = str(insight.get("statement_snapshot") or "").strip() or _reflection_statement(reflection)
    if stmt_for_legacy and re.search(
        rf"i have noticed this across \d+ conversations:\s*{re.escape(stmt_for_legacy)}\s+does that feel accurate to you\?\s*$",
        cleaned_reply.strip(),
        re.IGNORECASE,
    ):
        return True
    # Unified single-turn grounded reflections (Phase 1): detect when the companion
    # wove at least one of the reflection's grounded quotes or core theme into its reply.
    grounded_quotes = insight.get("quotes")
    if isinstance(grounded_quotes, list) and grounded_quotes:
        reply_tokens = meaningful_tokens(reply)
        for quote in grounded_quotes:
            if not quote.strip():
                continue
            q_norm = _normalize_reply(quote)
            if q_norm and q_norm in normalized_reply:
                return True
            q_tokens = meaningful_tokens(quote)
            if len(q_tokens) >= 2 and len(q_tokens & reply_tokens) >= 2:
                return True
        stmt_snap = str(insight.get("statement_snapshot") or "")
        if stmt_snap and meaningful_topic_overlap(reply, stmt_snap):
            return True
        if embedder is not None and any(
            _contains_phrase(normalized_reply, cue)
            for cue in _GROUNDED_REFLECTION_FRAMING_CUES
        ):
            targets = [q for q in grounded_quotes if q.strip()]
            if stmt_snap:
                targets.append(stmt_snap)
            sentences = _reply_sentences(reply) or [reply]
            for sent in sentences:
                sent_norm = _normalize_reply(sent)
                if not sent_norm:
                    continue
                if any(
                    not _clause_contradicts_claim(target, sent_norm, raw_clause=sent)
                    and _semantic_reflection_match(target, sent, embedder)
                    for target in targets
                ):
                    return True
        return False
    if not reply.rstrip().endswith("?"):
        return False
    sentences = _reply_sentences(reply)
    if not sentences:
        return False
    last_sentence_norm = _normalize_reply(sentences[-1])
    if not any(_contains_phrase(last_sentence_norm, cue) for cue in _CONFIRMATION_CUES):
        return False
    statement = str(insight.get("statement_snapshot") or "").strip() or _reflection_statement(reflection)
    target_text = _confirmation_target(sentences)
    if statement and _has_accent_colliding_role_mismatch(statement, target_text):
        return False
    if not statement:
        return False
    target_norm = _normalize_reply(target_text)
    has_reflective_framing = any(
        _contains_phrase(target_norm, cue) for cue in _REFLECTIVE_FRAMING_CUES
    )
    punct_clauses = [
        c.strip() for c in _PUNCT_CLAUSE_SPLIT_RE.split(target_text) if c.strip()
    ]
    substantive = list(punct_clauses)
    while len(substantive) > 1 and _is_standalone_confirmation_sentence(
        _normalize_reply(substantive[-1])
    ):
        substantive.pop()
    if not substantive:
        return False
    selected_punct = [substantive[-1]]
    last_words = _normalize_reply(substantive[-1]).split()
    if (
        len(substantive) >= 2
        and last_words
        and last_words[0]
        in {
            "when",
            "whenever",
            "because",
            "since",
            "especially",
            "cuando",
            "porque",
            "quando",
        }
    ):
        selected_punct.append(substantive[-2])
    stmt_coord_count = len(
        [p.strip() for p in _COORD_CONJ_RE.split(statement) if p.strip()]
    )
    claim_has_coord = stmt_coord_count > 1
    candidate_clauses: list[str] = []
    for clause in selected_punct:
        contrast_parts = [
            p.strip() for p in _CONTRAST_CONJ_RE.split(clause) if p.strip()
        ]
        active_clause = contrast_parts[-1] if contrast_parts else clause
        coord_parts = [
            p.strip() for p in _COORD_CONJ_RE.split(active_clause) if p.strip()
        ]
        if len(coord_parts) <= 1:
            candidate_clauses.append(active_clause)
        elif any(
            _is_trailing_proposition(
                part,
                statement,
                claim_has_coord=claim_has_coord,
                extra_coord=idx >= stmt_coord_count,
            )
            for idx, part in enumerate(coord_parts[1:], start=1)
        ):
            candidate_clauses.append(coord_parts[-1])
        else:
            # Preserve coordinated object phrases (e.g. "painting and pottery")
            # when no separate trailing proposition was introduced.
            candidate_clauses.append(active_clause)
    return any(
        _clause_grounds_claim(
            clause,
            statement,
            has_reflective_framing=has_reflective_framing,
            embedder=embedder,
        )
        for clause in candidate_clauses
    )


class _GenerationMismatch(Exception):
    """Internal rollback signal when an archive restore replaced the DB generation."""


class _DeliveryRejected(Exception):
    """Internal rollback signal when an insight claim or endpoint became ineligible."""


#: When True (set by HTTP/data-channel recall), `next_for_topic` and `resolve_conversational`
#: stay read-only; the caller commits delivery/resolution only after the reply wins.
_DEFER_INSIGHT_DELIVERY: ContextVar[bool] = ContextVar(
    "_DEFER_INSIGHT_DELIVERY", default=False
)
_DEFER_INSIGHT_GENERATION: ContextVar[str | None] = ContextVar(
    "_DEFER_INSIGHT_GENERATION", default=None
)
_EXPECTED_INSIGHT_GENERATION: ContextVar[str | None] = ContextVar(
    "_EXPECTED_INSIGHT_GENERATION", default=None
)


@contextmanager
def deferred_insight_delivery(
    expected_generation: str | None = None,
) -> Generator[None, None, None]:
    """Keep insight delivery and resolution read-only until reply commit wins."""
    token = _DEFER_INSIGHT_DELIVERY.set(True)
    gen_token = _DEFER_INSIGHT_GENERATION.set(expected_generation)
    try:
        yield
    finally:
        _DEFER_INSIGHT_DELIVERY.reset(token)
        _DEFER_INSIGHT_GENERATION.reset(gen_token)


@contextmanager
def expected_insight_generation(
    expected_generation: str | None,
) -> Generator[None, None, None]:
    """Bind proposal materialization calls to a specific database generation."""
    token = _EXPECTED_INSIGHT_GENERATION.set(expected_generation)
    try:
        yield
    finally:
        _EXPECTED_INSIGHT_GENERATION.reset(token)


def _required_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def _record_transition(state: InsightMetricState) -> None:
    """Record one content-free insight state transition."""
    from therapy.observability import telemetry

    telemetry.record_metric("therapy_insight_transitions_total", 1, {"state": state})


class InsightRecord(TypedDict):
    """Decoded owner-visible insight queue record."""

    id: str
    claim_kind: ClaimKind
    claim_id: int
    proposal_event_id: int
    statement_snapshot: str
    evidence_snapshot: dict[str, object]
    proposed_at: str
    state: InsightState
    delivery_token: str | None
    delivery_session_id: str | None
    delivery_turn_id: NotRequired[int | None]
    delivered_at: str | None
    snoozed_until: str | None
    snooze_count: NotRequired[int]
    resolved_at: str | None
    note_payload: NotRequired[ReflectionPayload | None]
    rendered_text: NotRequired[str | None]
    opening_question: NotRequired[str | None]
    quotes: NotRequired[list[str]]
    priority_kind: NotRequired[Literal["positive", "struggle"]]
    conversational_action: NotRequired[Literal["discuss"] | None]
    created_at: str
    updated_at: str


class DeliveredInsight(TypedDict):
    """Reflection payload appended immediately before current user turn."""

    insight_id: str
    delivery_token: str
    claim_kind: ClaimKind
    claim_id: int
    reflection: str
    statement_snapshot: NotRequired[str]
    rendered_text: NotRequired[str]
    quotes: NotRequired[list[str]]


RECAP_PROMPT = """Write a brief end-of-session reflection for the user in {language}: two or
three sentences naming what came up and any thread left open. Address the user
as "you". Phrase observations as data, never as diagnosis. No advice unless the
user asked. Plain prose, no lists."""

_RECAP_LANGUAGES = {"en": "English", "es": "Spanish", "pt": "Portuguese"}

_CONFIRM = {
    "yes",
    "yes that fits",
    "that fits",
    "that is accurate",
    "thats accurate",
    "correct",
    "si",
    "eso encaja",
    "es correcto",
    "sim",
    "isso faz sentido",
    "isso esta certo",
}
_REJECT = {
    "no",
    "not really",
    "that is not accurate",
    "thats not accurate",
    "incorrect",
    "no encaja",
    "eso no es correcto",
    "nao",
    "isso nao faz sentido",
}
_SNOOZE = {
    "later",
    "not now",
    "ask me later",
    "snooze",
    "snooze that",
    "snooze it",
    "remind me later",
    "despues",
    "ahora no",
    "mas tarde",
    "posponer",
    "mais tarde",
    "agora nao",
    "depois",
    "adiar",
}
_DISCUSS = {
    "lets talk about it",
    "not sure lets talk about it",
    "talk about it",
    "tell me more about that",
    "lets explore that",
    "hablemos de eso",
    "hablemos de esto",
    "no estoy seguro hablemos de esto",
    "no estoy segura hablemos de esto",
    "vamos conversar",
    "vamos conversar sobre isso",
    "nao tenho certeza vamos conversar",
}
_PUNCTUATION_RE: regex.Pattern[str] = regex.compile(r"[^\w\s\p{M}]")
_ACCENT_FOLDING_SCRIPT_RE: regex.Pattern[str] = regex.compile(
    r"[\p{Script=Latin}\p{Script=Greek}\p{Script=Cyrillic}]"
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _fold_reply_marks(value: str) -> str:
    value = _APOSTROPHE_RE.sub("'", value)
    output: list[str] = []
    fold_marks = False
    for char in unicodedata.normalize("NFKD", value):
        category = unicodedata.category(char)
        if category == "Mn" and fold_marks:
            continue
        if not category.startswith("M"):
            fold_marks = bool(_ACCENT_FOLDING_SCRIPT_RE.fullmatch(char))
        output.append(char)
    return unicodedata.normalize("NFC", "".join(output))


def _normalize_reply(value: str) -> str:
    folded = _fold_reply_marks(value).casefold()
    return " ".join(_PUNCTUATION_RE.sub("", folded).split())


def cross_session_patterns(model: UserModel) -> list[dict[str, object]]:
    """Return recurring non-private claims ranked by auditable evidence."""
    recurring = [
        cast(dict[str, object], node)
        for node in model.nodes()
        if not node["never_initiate"]
        and node["status"] not in {"rejected", "superseded"}
        and node["n_auditable_sessions"] >= GRADUATION_MIN_SESSIONS
    ]
    recurring.sort(
        key=lambda node: (
            _required_int(node["n_auditable_sessions"], "auditable_sessions"),
            _required_int(node["n_auditable_occurrences"], "auditable_occurrences"),
        ),
        reverse=True,
    )
    return recurring


class InsightService:
    """Persistent proposal delivery and exact conversational resolution."""

    def __init__(self, model: UserModel, data_dir: Path | None = None) -> None:
        self.model = model
        self.data_dir = data_dir or model.data_dir
        self._db_path = open_database_path(self.data_dir)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(
            confined_sqlite_path(self._db_path), timeout=30.0, factory=FencedConnection
        )
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=30000")
            yield connection
        finally:
            connection.close()

    def _record_queue_depth(self) -> None:
        """Record the number of records currently eligible for delivery."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT count(*) AS count FROM pending_insights WHERE state = 'queued'"
            ).fetchone()
        from therapy.observability import telemetry

        telemetry.record_metric("therapy_insight_queue_depth", int(row["count"]), {})

    @staticmethod
    def _materialize_tx(
        connection: sqlite3.Connection, kind: ClaimKind, claim_id: int, event_id: int, now: str,
    ) -> bool:
        locked_event = connection.execute(
            """
            SELECT id, created_at FROM lifecycle_events
            WHERE id = ? AND claim_kind = ? AND claim_id = ?
              AND event_type = 'longitudinal_judgment'
              AND to_status = 'proposed'
            """,
            (event_id, kind, claim_id),
        ).fetchone()
        if locked_event is None:
            return False
        table = "nodes" if kind == "node" else "edges"
        locked_claim = connection.execute(
            f"SELECT statement, status, n_auditable_occurrences, n_auditable_sessions "
            f"FROM {table} WHERE id = ?",
            (claim_id,),
        ).fetchone()
        if locked_claim is None or locked_claim["status"] != "proposed":
            return False
        locked_evidence = connection.execute(
            """
            SELECT id, source_state FROM claim_evidence
            WHERE claim_kind = ? AND claim_id = ?
            ORDER BY observed_at, id
            """,
            (kind, claim_id),
        ).fetchall()
        snapshot = {
            "evidence_ids": [str(item["id"]) for item in locked_evidence],
            "auditable_occurrences": int(
                locked_claim["n_auditable_occurrences"]
            ),
            "auditable_sessions": int(locked_claim["n_auditable_sessions"]),
            "source_states": [
                str(item["source_state"]) for item in locked_evidence
            ],
        }
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO pending_insights (
                id, claim_kind, claim_id, proposal_event_id,
                statement_snapshot, evidence_snapshot_json,
                proposed_at, state, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)
            """,
            (
                uuid4().hex,
                kind,
                claim_id,
                event_id,
                str(locked_claim["statement"]),
                json.dumps(snapshot, separators=(",", ":")),
                str(locked_event["created_at"]),
                now,
                now,
            ),
        )
        return cursor.rowcount > 0

    @classmethod
    def dismiss_for_edit(cls, connection: sqlite3.Connection, kind: ClaimKind, claim_id: int) -> None:
        """Snapshot outstanding proposals before replacing the statement, in the edit transaction."""
        now = _utc_now()
        for event in connection.execute(
            """SELECT id FROM lifecycle_events WHERE claim_kind=? AND claim_id=?
               AND event_type='longitudinal_judgment' AND to_status='proposed'
               AND NOT EXISTS (SELECT 1 FROM pending_insights WHERE proposal_event_id=lifecycle_events.id)""",
            (kind, claim_id),
        ).fetchall():
            cls._materialize_tx(connection, kind, claim_id, event["id"], now)
        for row in connection.execute(
            """UPDATE pending_insights SET state='dismissed', resolved_at=?, updated_at=?
               WHERE claim_kind=? AND claim_id=? AND state IN ('queued','delivered','shown','snoozed')
               RETURNING id""", (now, now, kind, claim_id),
        ).fetchall():
            cls._history(connection, row["id"], "dismissed", None)

    def sync_proposals(self, *, expected_generation: str | None = None) -> int:
        """Materialize unsynced graph proposal events into durable queue records."""
        effective_gen = (
            expected_generation
            if expected_generation is not None
            else _EXPECTED_INSIGHT_GENERATION.get()
        )
        if effective_gen is None:
            with self._connect() as connection:
                effective_gen = owner_generation(connection)
        created = 0
        for event in self.model.lifecycle_events(
            event_type="longitudinal_judgment", unsynced_proposals=True
        ):
            if event["event_type"] != "longitudinal_judgment":
                continue
            kind = cast(ClaimKind, event["claim_kind"])
            claim_id = _required_int(event["claim_id"], "claim_id")
            event_id = _required_int(event["id"], "event_id")
            claim = (
                self.model.get_node(claim_id)
                if kind == "node"
                else self.model.get_edge(claim_id)
            )
            if claim is None or claim["status"] != "proposed":
                continue
            # Keep pre-transaction evidence observation visible for readers/hooks,
            # then re-read generation, event, claim, and evidence inside BEGIN IMMEDIATE.
            self.model.evidence(kind, claim_id)
            now = _utc_now()
            inserted = False
            with self._connect() as connection:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    if owner_generation(connection) != effective_gen:
                        return created
                    inserted = self._materialize_tx(connection, kind, claim_id, event_id, now)
                    created += int(inserted)
            if inserted:
                _record_transition("proposed")
                self._record_queue_depth()
        return created

    def list(
        self,
        *,
        state: InsightState | None = None,
        offered_only: bool = False,
        now: datetime | None = None,
        transaction: sqlite3.Connection | None = None,
    ) -> list[InsightRecord]:
        """Return queue records, oldest proposal first."""
        query = "SELECT * FROM pending_insights"
        params: list[str] = []
        clauses: list[str] = []
        if state is not None:
            clauses.append("state = ?")
            params.append(state)
        if offered_only:
            clauses.append(
                "(state IN ('delivered', 'shown', 'snoozed') AND (delivered_at IS NOT NULL OR state = 'snoozed'))"
            )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY proposed_at, id"
        with (self._connect() if transaction is None else nullcontext(transaction)) as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        return [self._shape(row, now=now) for row in rows]

    def get(self, insight_id: str, *, now: datetime | None = None) -> InsightRecord | None:
        """Keep the decision in the ledger while a withdrawn reflection is unavailable."""
        with self._connect() as connection:
            row = connection.execute(
                """SELECT p.* FROM pending_insights p WHERE p.id=? AND NOT (
                       p.state IN ('queued','delivered','shown') AND EXISTS (
                           SELECT 1 FROM lifecycle_events e WHERE e.claim_id=p.claim_id
                           AND e.claim_kind=p.claim_kind AND e.event_type='source_deleted'
                           AND e.to_status='needs_revalidation' AND e.id>p.proposal_event_id
                       ))""", (insight_id,)
            ).fetchone()
        return self._shape(row, now=now) if row is not None else None

    def get_for_turn(
        self, session_id: str, turn_id: int, *, now: datetime | None = None
    ) -> InsightRecord | None:
        """Return the reflection attached to a specific assistant turn, if any."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM pending_insights
                WHERE delivery_session_id = ? AND delivery_turn_id = ?
                  AND state IN ('delivered', 'shown', 'snoozed', 'confirmed')
                ORDER BY updated_at DESC LIMIT 1
                """,
                (session_id, turn_id),
            ).fetchone()
        return self._shape(row, now=now) if row is not None else None

    def attached_for_session(
        self, session_id: str, *, now: datetime | None = None
    ) -> dict[int, InsightRecord]:
        """Return turn_id -> reflection record map for all attached turns in a session."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM pending_insights
                WHERE delivery_session_id = ? AND delivery_turn_id IS NOT NULL
                  AND state IN ('delivered', 'shown', 'snoozed', 'confirmed')
                """,
                (session_id,),
            ).fetchall()
        attached: dict[int, InsightRecord] = {}
        for row in rows:
            rec = self._shape(row, now=now)
            tid = rec.get("delivery_turn_id")
            if isinstance(tid, int):
                attached[tid] = rec
        return attached

    @staticmethod
    def _shape(row: sqlite3.Row, *, now: datetime | None = None) -> InsightRecord:
        item = dict(row)
        item["evidence_snapshot"] = json.loads(str(item.pop("evidence_snapshot_json")))
        raw_payload = item.pop("note_payload_json", None)
        payload: ReflectionPayload | None = None
        if isinstance(raw_payload, str) and raw_payload.strip():
            try:
                loaded = json.loads(raw_payload)
                if isinstance(loaded, dict):
                    payload = cast(ReflectionPayload, loaded)
            except json.JSONDecodeError:
                payload = None
        item["note_payload"] = payload
        if payload is not None:
            item["rendered_text"] = render_reflection(payload, now=now)
            item["opening_question"] = render_opening_question(payload)
            item["quotes"] = [str(q["text"]) for q in payload.get("quotes", []) if q.get("text")]
            item["priority_kind"] = payload.get("priority_kind", "struggle")
        else:
            item["rendered_text"] = None
            item["opening_question"] = None
            item["quotes"] = []
            item["priority_kind"] = "struggle"
        return cast(InsightRecord, item)

    def _latest_session_persona_and_language(self, connection: sqlite3.Connection) -> tuple[str, str]:
        persona = "luna"
        language = "en"
        try:
            row = connection.execute(
                "SELECT id, persona FROM sessions ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            if row is not None:
                if row["persona"]:
                    persona = str(row["persona"])
                turns = connection.execute(
                    "SELECT role, language FROM turns WHERE session_id = ? AND role = 'user'",
                    (row["id"],),
                ).fetchall()
                if turns:
                    language = dominant_turn_language([dict(t) for t in turns])
        except sqlite3.OperationalError:
            pass
        return persona, language

    def _related_claim_for(
        self, connection: sqlite3.Connection, claim_kind: ClaimKind, claim_id: int
    ) -> tuple[int | None, str | None, int | None, list[dict[str, object]]]:
        if claim_kind != "node":
            return None, None, None, []
        placeholders = ",".join("?" for _ in LINKABLE_EDGE_TYPES)
        edge = connection.execute(
            f"""
            SELECT id, type, src, dst FROM edges
            WHERE status IN ('observation', 'proposed', 'confirmed')
              AND type IN ({placeholders})
              AND (src = ? OR dst = ?)
            ORDER BY n_auditable_sessions DESC, id ASC LIMIT 1
            """,
            (*sorted(LINKABLE_EDGE_TYPES), claim_id, claim_id),
        ).fetchone()
        if edge is None:
            return None, None, None, []
        other_id = int(edge["dst"]) if int(edge["src"]) == claim_id else int(edge["src"])
        other = connection.execute(
            "SELECT id, type, status, never_initiate FROM nodes WHERE id = ?", (other_id,)
        ).fetchone()
        if (
            other is None
            or str(other["status"]) not in {"observation", "proposed", "confirmed"}
            or bool(other["never_initiate"])
            or str(other["type"]) not in {"goal", "value", "strength", "strategy"}
        ):
            return None, None, None, []
        from therapy.dialogue.outreach import ProactivityService

        note = {"related_claim_id": other_id, "related_edge_type": edge["type"], "related_edge_id": edge["id"]}
        if not ProactivityService._related_allowed(  # pyright: ignore[reportPrivateUsage]
            connection, claim_id, note, ProactivityService._blocked_terms(connection), datetime.now(UTC),  # pyright: ignore[reportPrivateUsage]
        ):
            return None, None, None, []
        ev_rows = [
            dict(r)
            for r in connection.execute(
                """
                SELECT * FROM claim_evidence
                WHERE claim_kind = 'node' AND claim_id = ? AND source_state = 'active'
                ORDER BY observed_at DESC, id DESC
                """,
                (other_id,),
            ).fetchall()
        ]
        return edge["id"], str(edge["type"]), other_id, ev_rows

    def _build_payload_for_row(
        self, connection: sqlite3.Connection, row: sqlite3.Row
    ) -> ReflectionPayload | None:
        kind = cast(ClaimKind, row["claim_kind"])
        claim_id = int(row["claim_id"])
        table = "nodes" if kind == "node" else "edges"
        claim = connection.execute(
            f"SELECT type, statement FROM {table} WHERE id = ? AND status IN ('proposed','confirmed')", (claim_id,)
        ).fetchone()
        if claim is None:
            return None
        node_type = str(claim["type"])
        evidence = [
            dict(r)
            for r in connection.execute(
                """
                SELECT * FROM claim_evidence
                WHERE claim_kind = ? AND claim_id = ? AND source_state = 'active'
                ORDER BY observed_at DESC, id DESC
                """,
                (kind, claim_id),
            ).fetchall()
        ]
        if not evidence:
            return None
        persona, language = self._latest_session_persona_and_language(connection)
        # Prefer dominant language of the evidence quotes when present.
        ev_langs = [str(e.get("language") or "") for e in evidence if e.get("language") in {"en", "es", "pt"}]
        if ev_langs:
            language = max(set(ev_langs), key=ev_langs.count)
        rel_edge_id, rel_edge_type, rel_claim_id, rel_ev = self._related_claim_for(connection, kind, claim_id)
        rationale = next(
            (
                str(e["rationale"]).strip()
                for e in evidence
                if isinstance(e.get("rationale"), str) and str(e["rationale"]).strip()
            ),
            None,
        )
        payload = build_deterministic_reflection(
            claim_kind=kind,
            claim_id=claim_id,
            node_type=node_type,
            evidence=evidence,
            language=language,
            persona=persona,
            related_edge_type=rel_edge_type,
            related_claim_id=rel_claim_id,
            related_evidence=rel_ev,
            rationale=rationale,
        )

        if payload and payload.get("related_claim_id") is not None:
            payload["related_edge_id"] = rel_edge_id
        return payload

    def ensure_reflection_payloads(self) -> int:
        """Build verified reflection payloads for queued/snoozed insights missing one."""
        updated = 0
        with self._connect() as connection, connection:
            if not connection.execute(
                "SELECT 1 FROM pending_insights WHERE state IN ('queued','delivered','shown','snoozed') "
                "AND coalesce(note_payload_json,'')='' LIMIT 1"
            ).fetchone():
                return 0
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT * FROM pending_insights
                WHERE state IN ('queued', 'delivered', 'shown', 'snoozed')
                  AND (note_payload_json IS NULL OR note_payload_json = '')
                ORDER BY proposed_at, id
                """
            ).fetchall()
            now = _utc_now()
            for row in rows:
                payload = self._build_payload_for_row(connection, row)
                if payload is None:
                    continue
                connection.execute(
                    "UPDATE pending_insights SET note_payload_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(payload, ensure_ascii=False, separators=(",", ":")), now, row["id"]),
                )
                updated += 1
        return updated

    async def ensure_reflection_payloads_async(self, *, use_llm: bool = False) -> int:
        """Background helper to generate verified reflection payloads (LLM + deterministic fallback)."""
        if not use_llm:
            return self.ensure_reflection_payloads()
        updated = 0
        with self._connect() as connection:
            connection.execute("BEGIN")
            revision = owner_memory_revision(connection)
            rows = connection.execute(
                """
                SELECT * FROM pending_insights
                WHERE state IN ('queued', 'snoozed')
                  AND (note_payload_json IS NULL OR note_payload_json = '')
                ORDER BY proposed_at, id
                """
            ).fetchall()
            persona, default_lang = self._latest_session_persona_and_language(connection)
            candidates: list[_ReflectionCandidate] = []
            for row in rows:
                kind = cast(ClaimKind, row["claim_kind"])
                claim_id = int(row["claim_id"])
                table = "nodes" if kind == "node" else "edges"
                claim = connection.execute(f"SELECT type FROM {table} WHERE id = ?", (claim_id,)).fetchone()
                if claim is None:
                    continue
                evidence = [
                    dict(r)
                    for r in connection.execute(
                        """
                        SELECT * FROM claim_evidence
                        WHERE claim_kind = ? AND claim_id = ? AND source_state = 'active'
                        ORDER BY observed_at DESC, id DESC
                        """,
                        (kind, claim_id),
                    ).fetchall()
                ]
                if not evidence:
                    continue
                ev_langs = [str(e.get("language") or "") for e in evidence if e.get("language") in {"en", "es", "pt"}]
                lang = max(set(ev_langs), key=ev_langs.count) if ev_langs else default_lang
                rel_edge_id, rel_edge_type, rel_claim_id, rel_ev = self._related_claim_for(connection, kind, claim_id)
                rationale = next(
                    (
                        str(e["rationale"]).strip()
                        for e in evidence
                        if isinstance(e.get("rationale"), str) and str(e["rationale"]).strip()
                    ),
                    None,
                )
                candidates.append(
                    (str(row["id"]), kind, claim_id, str(claim["type"]), evidence, lang, rel_edge_id, rel_edge_type, rel_claim_id, rel_ev, rationale)
                )
            versions = {r["id"]: (r["state"], r["updated_at"], r["proposal_event_id"]) for r in rows}

        from therapy.dialogue.dispatch import (
            ProviderNotAdmitted,
            resolve_background_dispatch,
        )

        class Withdrawn(ProviderNotAdmitted):
            pass

        policy = resolve_background_dispatch(None, None)

        async def write(candidate: _ReflectionCandidate) -> int:
            insight_id, kind, claim_id, node_type, evidence, lang, rel_edge_id, rel_edge_type, rel_claim_id, rel_ev, rationale = candidate

            def current(db: sqlite3.Connection) -> bool:
                row = db.execute(
                    "SELECT state,updated_at,proposal_event_id FROM pending_insights WHERE id=? "
                    "AND coalesce(note_payload_json,'')=''", (insight_id,),
                ).fetchone()
                if not row or tuple(row) != versions[insight_id] or owner_memory_revision(db) != revision:
                    return False
                if not self._claim_valid_for_insight_tx(db, kind, claim_id):
                    return False
                live = [dict(r) for r in db.execute(
                    "SELECT * FROM claim_evidence WHERE claim_kind=? AND claim_id=? AND source_state='active' "
                    "ORDER BY observed_at DESC, id DESC", (kind, claim_id),
                )]
                return live == evidence and self._related_claim_for(db, kind, claim_id) == (
                    rel_edge_id, rel_edge_type, rel_claim_id, rel_ev,
                )

            def admit() -> None:
                with self._connect() as db:
                    db.execute("BEGIN")
                    if not current(db) or resolve_background_dispatch(None, None) != policy:
                        raise Withdrawn("Reflection source changed")

            try:
                admit()
                payload = await write_reflection_with_llm(
                    claim_kind=kind,
                    claim_id=claim_id,
                    node_type=node_type,
                    evidence=evidence,
                    language=lang,
                    persona=persona,
                    related_edge_type=rel_edge_type,
                    related_claim_id=rel_claim_id,
                    related_evidence=rel_ev,
                    rationale=rationale,
                    before_dispatch=admit,
                )
                admit()
            except Withdrawn:
                return 0
            if payload is None:
                payload = build_deterministic_reflection(
                    claim_kind=kind,
                    claim_id=claim_id,
                    node_type=node_type,
                    evidence=evidence,
                    language=lang,
                    persona=persona,
                    related_edge_type=rel_edge_type,
                    related_claim_id=rel_claim_id,
                    related_evidence=rel_ev,
                    rationale=rationale,
                )
            if payload is None:
                return 0
            if payload.get("related_claim_id") is not None:
                payload["related_edge_id"] = rel_edge_id
            with self._connect() as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                if not current(connection):
                    return 0
                cursor = connection.execute(
                    """
                    UPDATE pending_insights SET note_payload_json = ?, updated_at = ?
                    WHERE id = ? AND (note_payload_json IS NULL OR note_payload_json = '')
                    """,
                    (json.dumps(payload, ensure_ascii=False, separators=(",", ":")), _utc_now(), insight_id),
                )
                return int(cursor.rowcount > 0)

        for candidate in candidates:
            updated += await write(candidate)
        return updated

    def prioritized_eligible(self, *, readonly: bool = False) -> list[InsightRecord]:
        """Return eligible queued/due-snoozed reflections, positive/helpful ones first."""
        items = self._eligible_queue_readonly() if readonly else self._eligible_queue()
        with self._connect() as connection:
            node_types = {
                int(r["id"]): str(r["type"])
                for r in connection.execute("SELECT id, type FROM nodes").fetchall()
            }
            edge_types = {
                int(r["id"]): str(r["type"])
                for r in connection.execute("SELECT id, type FROM edges").fetchall()
            }

        def _priority_key(rec: InsightRecord) -> tuple[int, str, str]:
            payload = rec.get("note_payload")
            if payload is not None and payload.get("priority_kind") == "positive":
                rank = 0
            elif rec["claim_kind"] == "node" and is_positive_reflection(node_types.get(rec["claim_id"], "")):
                rank = 0
            elif rec["claim_kind"] == "edge" and is_positive_reflection("", edge_types.get(rec["claim_id"], "")):
                rank = 0
            else:
                rank = 1
            return (rank, rec["proposed_at"], rec["id"])

        return sorted(items, key=_priority_key)

    def mark_shown(
        self,
        insight_id: str,
        *,
        delivery_turn_id: int | None = None,
        session_id: str | None = None,
    ) -> bool:
        """Mark one reflection as shown (delivered with no verdict yet)."""
        now = _utc_now()
        with self._connect() as connection, connection:
            cursor = connection.execute(
                """
                UPDATE pending_insights
                SET state = 'shown',
                    delivered_at = COALESCE(delivered_at, ?),
                    delivery_session_id = COALESCE(?, delivery_session_id),
                    delivery_turn_id = COALESCE(?, delivery_turn_id),
                    snoozed_until = NULL,
                    updated_at = ?
                WHERE id = ? AND state IN ('queued', 'delivered', 'snoozed')
                """,
                (now, session_id, delivery_turn_id, now, insight_id),
            )
            if cursor.rowcount != 1:
                return False
            details = {"turn_id": delivery_turn_id} if delivery_turn_id is not None else None
            self._history(connection, insight_id, "shown", session_id, details=details)
        _record_transition("shown")
        self._record_queue_depth()
        return True

    def never_raise(self, insight_id: str) -> InsightRecord | None:
        """'Never bring this up again': mute theme via never_initiate without rejecting claim."""
        now = _utc_now()
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM pending_insights WHERE id = ?", (insight_id,)
            ).fetchone()
            if row is None:
                return None
            claim_kind = cast(ClaimKind, row["claim_kind"])
            claim_id = int(row["claim_id"])
            if claim_kind == "node":
                connection.execute(
                    "UPDATE nodes SET never_initiate = 1 WHERE id = ?", (claim_id,)
                )
            else:
                edge = connection.execute(
                    "SELECT src FROM edges WHERE id = ?", (claim_id,)
                ).fetchone()
                if edge is not None:
                    connection.execute(
                        "UPDATE nodes SET never_initiate = 1 WHERE id = ?",
                        (int(edge["src"]),),
                    )
            connection.execute(
                """
                UPDATE pending_insights
                SET state = 'dismissed', resolved_at = ?, snoozed_until = NULL, updated_at = ?
                WHERE id = ?
                """,
                (now, now, insight_id),
            )
            try:
                connection.execute(
                    "DELETE FROM in_app_messages WHERE insight_id = ?", (insight_id,)
                )
            except sqlite3.OperationalError:
                pass
            derived.withdraw(connection, insight=insight_id)
            bump_owner_memory_revision(connection)
            self._history(connection, insight_id, "never_raise", None)
            updated = connection.execute(
                "SELECT * FROM pending_insights WHERE id = ?", (insight_id,)
            ).fetchone()
        _record_transition("dismissed")
        self._record_queue_depth()
        return self._shape(updated) if updated is not None else None

    def record_discussion_started(self, insight_id: str, session_id: str) -> InsightRecord | None:
        """Record that 'Not sure, let's talk about it' opened `session_id` for this reflection."""
        now = _utc_now()
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM pending_insights WHERE id = ?", (insight_id,)
            ).fetchone()
            if row is None:
                return None
            self.record_discussion_tx(connection, insight_id, session_id, now)
            updated = connection.execute(
                "SELECT * FROM pending_insights WHERE id = ?", (insight_id,)
            ).fetchone()
        self._record_queue_depth()
        return self._shape(updated) if updated is not None else None

    @staticmethod
    def record_discussion_tx(connection: sqlite3.Connection, insight_id: str, session_id: str, now: str) -> None:
        connection.execute(
            """
            UPDATE pending_insights
            SET state = CASE WHEN state IN ('queued', 'delivered', 'snoozed') THEN 'shown' ELSE state END,
                delivered_at = COALESCE(delivered_at, ?),
                snoozed_until = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (now, now, insight_id),
        )
        InsightService._history(connection, insight_id, "discussion_started", session_id)

    def discussion_context(self, session_id: str) -> str | None:
        """Return exploration-only guidance when `session_id` was opened via 'let's talk about it'."""
        if not session_id:
            return None
        from therapy.dialogue.outreach import ProactivityService

        with self._connect() as connection:
            connection.execute("BEGIN")
            hist = connection.execute(
                """
                SELECT insight_id FROM insight_history
                WHERE session_id = ? AND event_type = 'discussion_started'
                ORDER BY id DESC LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            if hist is None or not ProactivityService.reflection_allowed(connection, hist["insight_id"]):
                return None
            row = connection.execute(
                "SELECT * FROM pending_insights WHERE id = ?", (hist["insight_id"],)
            ).fetchone()
        if row is None:
            return None
        rec = self._shape(row)
        quotes = rec.get("quotes") or []
        quote_block = " | ".join(f'"{q}"' for q in quotes) if quotes else rec["statement_snapshot"]
        return (
            "# Reflection exploration conversation\n"
            "The person opened this conversation to explore a reflection you raised. "
            f"What the reflection placed side by side: {quote_block}. "
            "Explore gently by asking open questions and listening. NEVER state the stored theme "
            "as an established fact about the person, and NEVER pressure them to agree or disagree."
        )

    def _eligible_queue_readonly(self) -> list[InsightRecord]:
        now = _utc_now()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM pending_insights
                WHERE state = 'queued'
                   OR (state = 'snoozed' AND snoozed_until <= ?)
                ORDER BY proposed_at, id
                """,
                (now,),
            ).fetchall()
            existing_events = {
                (str(r["claim_kind"]), int(r["claim_id"]), int(r["proposal_event_id"]))
                for r in connection.execute(
                    "SELECT claim_kind, claim_id, proposal_event_id FROM pending_insights"
                ).fetchall()
            }
            records = [self._shape(row) for row in rows]
            for kind, claims in (
                ("node", self.model.nodes(status="proposed")),
                ("edge", self.model.edges(status="proposed")),
            ):
                for claim in claims:
                    claim_id = int(claim["id"])
                    if int(claim["n_auditable_sessions"]) < GRADUATION_MIN_SESSIONS:
                        continue
                    event = connection.execute(
                        """
                        SELECT id, created_at FROM lifecycle_events
                        WHERE claim_kind = ? AND claim_id = ?
                          AND event_type = 'longitudinal_judgment'
                          AND to_status = 'proposed'
                        ORDER BY id DESC LIMIT 1
                        """,
                        (kind, claim_id),
                    ).fetchone()
                    if event is None:
                        continue
                    event_id = int(event["id"])
                    if (kind, claim_id, event_id) in existing_events:
                        continue
                    evidence = self.model.evidence(cast(ClaimKind, kind), claim_id)
                    snapshot = {
                        "evidence_ids": [item["id"] for item in evidence],
                        "auditable_occurrences": claim["n_auditable_occurrences"],
                        "auditable_sessions": claim["n_auditable_sessions"],
                        "source_states": [item["source_state"] for item in evidence],
                    }
                    records.append(
                        cast(
                            InsightRecord,
                            {
                                "id": f"__unsynced__:{kind}:{claim_id}:{event_id}",
                                "claim_kind": kind,
                                "claim_id": claim_id,
                                "proposal_event_id": event_id,
                                "statement_snapshot": str(claim["statement"]),
                                "evidence_snapshot": snapshot,
                                "proposed_at": str(event["created_at"]),
                                "state": "queued",
                                "delivery_token": None,
                                "delivery_session_id": None,
                                "delivered_at": None,
                                "snoozed_until": None,
                                "resolved_at": None,
                                "created_at": str(event["created_at"]),
                                "updated_at": str(event["created_at"]),
                            },
                        )
                    )
        records.sort(key=lambda item: (item["proposed_at"], item["id"]))
        return records

    def _eligible_queue(self) -> list[InsightRecord]:
        now = _utc_now()
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE pending_insights SET state = 'queued', updated_at = ?
                    WHERE state = 'snoozed' AND snoozed_until <= ?
                    """,
                    (now, now),
                )
        if cursor.rowcount:
            self._record_queue_depth()
        return self.list(state="queued")

    def next_for_topic(
        self,
        topic: str,
        session_id: str,
        *,
        adjacent_claim_ids: set[int] | set[tuple[ClaimKind, int]] | None = None,
        require_stored_session: bool = False,
        commit_delivery: bool | None = None,
    ) -> DeliveredInsight | None:
        """Select or deliver one adjacent queued proposal, never a second unresolved one."""
        if not topic.strip() or not session_id:
            return None
        should_commit = (
            not _DEFER_INSIGHT_DELIVERY.get()
            if commit_delivery is None
            else commit_delivery
        )
        expected_gen = _DEFER_INSIGHT_GENERATION.get()
        if expected_gen is not None:
            with self._connect() as connection:
                if owner_generation(connection) != expected_gen:
                    return None
        if should_commit:
            self.sync_proposals()
        with self._connect() as connection:
            if expected_gen is not None and owner_generation(connection) != expected_gen:
                return None
            outstanding = connection.execute(
                """
                SELECT 1 FROM pending_insights
                WHERE state IN ('delivered', 'shown') AND delivery_session_id = ?
                """,
                (session_id,),
            ).fetchone()
        if outstanding is not None:
            return None
        cue = RecallCue.from_turn(topic)
        never_initiate = self.model.never_initiate_topics()
        never_store = self.model.never_store_topics()
        raised_private = [
            pattern for pattern in never_initiate if boundary_matches(pattern, topic)
        ]
        unraised_private = [
            pattern for pattern in never_initiate if not boundary_matches(pattern, topic)
        ]

        def _text_allowed(stmt: str, *, node_private: bool = False) -> bool:
            if any(boundary_matches(pattern, stmt) for pattern in never_store):
                return False
            if any(boundary_matches(pattern, stmt) for pattern in unraised_private):
                return False
            if node_private:
                if any(boundary_matches(pattern, stmt) for pattern in raised_private):
                    return True
                return meaningful_topic_overlap(topic, stmt)
            return True

        def _insight_permitted(item: InsightRecord) -> bool:
            stmt = item["statement_snapshot"]
            note = item.get("note_payload")
            if note and any(not _text_allowed(text) for text in derived.strings(note)):
                return False
            if note and note.get("related_claim_id") is not None:
                from therapy.dialogue.outreach import ProactivityService

                with self._connect() as db:
                    if not ProactivityService.reflection_allowed(db, item["id"]):
                        return False
            if not _text_allowed(stmt):
                return False
            if item["claim_kind"] == "node":
                node = self.model.get_node(item["claim_id"])
                if node is None or node["status"] != "proposed":
                    return False
                return _text_allowed(
                    node["statement"], node_private=bool(node["never_initiate"])
                )
            edge = self.model.get_edge(item["claim_id"])
            if edge is None or edge["status"] != "proposed":
                return False
            if not _text_allowed(edge["statement"]):
                return False
            src = self.model.get_node(edge["src"])
            dst = self.model.get_node(edge["dst"])
            if src is None or dst is None:
                return False
            if src["status"] in {"rejected", "superseded", "needs_revalidation"}:
                return False
            if dst["status"] in {"rejected", "superseded", "needs_revalidation"}:
                return False
            return _text_allowed(
                src["statement"], node_private=bool(src["never_initiate"])
            ) and _text_allowed(
                dst["statement"], node_private=bool(dst["never_initiate"])
            )

        def _active_evidence_quotes(item: InsightRecord) -> list[str]:
            stored = [q for q in (item.get("quotes") or ()) if q.strip()]
            if stored:
                return stored
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT quote_text FROM claim_evidence
                    WHERE claim_kind = ? AND claim_id = ?
                      AND source_state = 'active' AND quote_text IS NOT NULL
                      AND TRIM(quote_text) != ''
                    ORDER BY observed_at DESC, id DESC
                    """,
                    (item["claim_kind"], item["claim_id"]),
                ).fetchall()
            return [
                str(r["quote_text"])
                for r in rows
                if _text_allowed(str(r["quote_text"]))
            ]

        def _is_adjacent(item: InsightRecord) -> bool:
            if cue.matches(item["statement_snapshot"]):
                return True
            if any(cue.matches(q) for q in _active_evidence_quotes(item)):
                return True
            if adjacent_claim_ids is None:
                return False
            typed_key: tuple[ClaimKind, int] = (item["claim_kind"], item["claim_id"])
            if typed_key in adjacent_claim_ids:
                return True
            return (
                item["claim_kind"] == "node"
                and item["claim_id"] in adjacent_claim_ids
            )

        candidates = self.prioritized_eligible(readonly=not should_commit)
        selected = next(
            (
                insight
                for insight in candidates
                if _insight_permitted(insight) and _is_adjacent(insight)
            ),
            None,
        )
        if selected is None:
            return None
        payload = selected.get("note_payload")
        if payload is None and not selected["id"].startswith("__unsynced__:"):
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT * FROM pending_insights WHERE id = ?", (selected["id"],)
                ).fetchone()
                if row is not None:
                    payload = self._build_payload_for_row(connection, row)
        token = uuid4().hex
        if should_commit:
            if not self.commit_delivery(
                selected["id"],
                token,
                session_id,
                require_stored_session=require_stored_session,
            ):
                return None
        reflection = build_conversation_reflection_brief(
            payload, selected["statement_snapshot"]
        )
        rendered_text = render_reflection(payload) if payload is not None else selected["statement_snapshot"]
        quotes = [str(q["text"]) for q in payload.get("quotes", []) if q.get("text")] if payload is not None else []
        return {
            "insight_id": selected["id"],
            "delivery_token": token,
            "claim_kind": selected["claim_kind"],
            "claim_id": selected["claim_id"],
            "reflection": reflection,
            "statement_snapshot": selected["statement_snapshot"],
            "rendered_text": rendered_text,
            "quotes": quotes,
        }

    @staticmethod
    def _claim_valid_for_insight_tx(
        connection: sqlite3.Connection,
        claim_kind: ClaimKind,
        claim_id: int,
        *,
        defer_endpoint_status: bool = False,
    ) -> bool:
        """Verify inside an active transaction that a claim and its edge endpoints stay eligible."""
        never_store = [
            str(row["value"])
            for row in connection.execute(
                "SELECT value FROM boundaries WHERE kind = 'never_store'"
            )
            if str(row["value"]).strip()
        ]

        def _blocked(text: str) -> bool:
            return any(boundary_matches(pattern, text) for pattern in never_store)

        if claim_kind == "node":
            node = connection.execute(
                "SELECT status, statement FROM nodes WHERE id = ?", (claim_id,)
            ).fetchone()
            return (
                node is not None
                and str(node["status"]) == "proposed"
                and not _blocked(str(node["statement"]))
            )
        edge = connection.execute(
            "SELECT src, dst, status, statement FROM edges WHERE id = ?", (claim_id,)
        ).fetchone()
        if (
            edge is None
            or str(edge["status"]) != "proposed"
            or _blocked(str(edge["statement"]))
        ):
            return False
        src = connection.execute(
            "SELECT status, statement FROM nodes WHERE id = ?", (int(edge["src"]),)
        ).fetchone()
        dst = connection.execute(
            "SELECT status, statement FROM nodes WHERE id = ?", (int(edge["dst"]),)
        ).fetchone()
        disallowed = {"rejected", "superseded", "needs_revalidation"}
        for endpoint in (src, dst):
            if not defer_endpoint_status and (endpoint is None or endpoint["status"] in disallowed):
                return False
            if endpoint is not None and _blocked(str(endpoint["statement"])):
                return False
        return True

    @staticmethod
    def _delivery_is_immediately_preceding_tx(
        connection: sqlite3.Connection,
        session_id: str,
        insight: InsightRecord,
        *,
        exclude_reply_turn_id: int | None = None,
        user_text: str | None = None,
        require_stored_assistant: bool = False,
    ) -> bool:
        """Return False if another assistant or user turn intervened after the reflection."""
        has_turns = (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'turns'"
            ).fetchone()
            is not None
        )
        if not has_turns:
            return True
        if exclude_reply_turn_id is not None:
            latest_assistant = connection.execute(
                """
                SELECT id, ts, text FROM turns
                WHERE session_id = ? AND role = 'assistant' AND id != ?
                ORDER BY id DESC LIMIT 1
                """,
                (session_id, exclude_reply_turn_id),
            ).fetchone()
        else:
            latest_assistant = connection.execute(
                """
                SELECT id, ts, text FROM turns
                WHERE session_id = ? AND role = 'assistant'
                ORDER BY id DESC LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        if latest_assistant is None:
            if require_stored_assistant:
                return False
            delivered_at = insight.get("delivered_at")
            if delivered_at:
                user_turn_after_delivery = (
                    connection.execute(
                        "SELECT 1 FROM turns WHERE session_id = ? AND role = 'user' "
                        "AND ts >= ? LIMIT 1",
                        (session_id, str(delivered_at)),
                    ).fetchone()
                    is not None
                )
                return not user_turn_after_delivery
            return False

        def _no_intervening_user_turns(after_assistant_id: int) -> bool:
            if exclude_reply_turn_id is not None:
                users_after = connection.execute(
                    """
                    SELECT id, text FROM turns
                    WHERE session_id = ? AND role = 'user' AND id > ? AND id < ?
                    ORDER BY id ASC
                    """,
                    (session_id, after_assistant_id, exclude_reply_turn_id),
                ).fetchall()
            else:
                users_after = connection.execute(
                    """
                    SELECT id, text FROM turns
                    WHERE session_id = ? AND role = 'user' AND id > ?
                    ORDER BY id ASC
                    """,
                    (session_id, after_assistant_id),
                ).fetchall()
            if len(users_after) > 1:
                return False
            if len(users_after) == 1 and user_text is not None:
                stored_text = str(users_after[0]["text"] or "")
                if fold_boundary_text(stored_text) != fold_boundary_text(user_text):
                    return False
            return True

        hist = connection.execute(
            """
            SELECT details_json FROM insight_history
            WHERE insight_id = ? AND event_type = 'delivered'
            ORDER BY id DESC LIMIT 1
            """,
            (insight["id"],),
        ).fetchone()
        delivered_turn_id: int | None = None
        if hist is not None:
            try:
                details = json.loads(str(hist["details_json"] or "{}"))
                raw_tid = details.get("turn_id")
                if isinstance(raw_tid, int) and not isinstance(raw_tid, bool):
                    delivered_turn_id = raw_tid
            except Exception:
                delivered_turn_id = None
        if delivered_turn_id is not None:
            if int(latest_assistant["id"]) != delivered_turn_id:
                return False
            if not _no_intervening_user_turns(delivered_turn_id):
                return False
            # Receipts recorded before accent-distinguished names were compared are rechecked.
            sentences = _reply_sentences(str(latest_assistant["text"] or ""))
            return not sentences or not _has_accent_colliding_role_mismatch(
                str(insight["statement_snapshot"]), _confirmation_target(sentences)
            )
        delivered_at = insight.get("delivered_at")
        if delivered_at and str(latest_assistant["ts"]) > str(delivered_at):
            return False
        if not _no_intervening_user_turns(int(latest_assistant["id"])):
            return False
        # Legacy delivery receipt without turn_id: require the stored prior
        # assistant reply to actually surface this reflection before confirming.
        count = insight["evidence_snapshot"].get("auditable_sessions", 2)
        legacy_payload: DeliveredInsight = {
            "insight_id": insight["id"],
            "delivery_token": str(insight.get("delivery_token") or ""),
            "claim_kind": insight["claim_kind"],
            "claim_id": insight["claim_id"],
            "reflection": (
                f"I have noticed this across {count} conversations: "
                f"{insight['statement_snapshot']} Does that feel accurate to you?"
            ),
        }
        return reflection_surfaced_in_reply(
            str(latest_assistant["text"] or ""), legacy_payload
        )

    def commit_delivery(
        self,
        insight_id: str,
        delivery_token: str,
        session_id: str,
        *,
        require_stored_session: bool = False,
        expected_generation: str | None = None,
        delivery_turn_id: int | None = None,
    ) -> bool:
        """Atomically transition one queued insight to `delivered` once actually surfaced."""
        if not insight_id or not delivery_token or not session_id:
            return False
        if insight_id.startswith("__unsynced__:"):
            parts = insight_id.split(":")
            if len(parts) != 4:
                return False
            _, raw_kind, raw_cid, raw_eid = parts
            if raw_kind not in ("node", "edge"):
                return False
            if expected_generation is not None:
                with self._connect() as connection:
                    if owner_generation(connection) != expected_generation:
                        return False
            with expected_insight_generation(expected_generation):
                self.sync_proposals()
            with self._connect() as connection:
                if (
                    expected_generation is not None
                    and owner_generation(connection) != expected_generation
                ):
                    return False
                synced = connection.execute(
                    """
                    SELECT id FROM pending_insights
                    WHERE claim_kind = ? AND claim_id = ? AND proposal_event_id = ?
                    """,
                    (raw_kind, int(raw_cid), int(raw_eid)),
                ).fetchone()
            if synced is None:
                return False
            insight_id = str(synced["id"])
        now = _utc_now()
        session_check = (
            " AND EXISTS (SELECT 1 FROM sessions WHERE id = ?)"
            if require_stored_session
            else ""
        )
        try:
            with self._connect() as connection:
                with connection:
                    cursor = connection.execute(
                        """
                        UPDATE pending_insights SET state = 'shown',
                            delivery_token = ?, delivery_session_id = ?,
                            delivery_turn_id = COALESCE(?, delivery_turn_id),
                            delivered_at = ?, snoozed_until = NULL, updated_at = ?
                        WHERE id = ?
                          AND (
                              state = 'queued'
                              OR (state = 'snoozed' AND snoozed_until <= ?)
                          )
                          AND NOT EXISTS (
                              SELECT 1 FROM pending_insights
                              WHERE state IN ('delivered', 'shown') AND delivery_session_id = ?
                          )
                        """
                        + session_check,
                        (
                            delivery_token,
                            session_id,
                            delivery_turn_id,
                            now,
                            now,
                            insight_id,
                            now,
                            session_id,
                            *((session_id,) if require_stored_session else ()),
                        ),
                    )
                    if cursor.rowcount != 1:
                        return False
                    if (
                        expected_generation is not None
                        and owner_generation(connection) != expected_generation
                    ):
                        raise _GenerationMismatch
                    claim_row = connection.execute(
                        "SELECT claim_kind, claim_id FROM pending_insights WHERE id = ?",
                        (insight_id,),
                    ).fetchone()
                    if claim_row is None or not self._claim_valid_for_insight_tx(
                        connection,
                        cast(ClaimKind, claim_row["claim_kind"]),
                        int(claim_row["claim_id"]),
                    ):
                        raise _DeliveryRejected
                    details = (
                        {"turn_id": delivery_turn_id}
                        if delivery_turn_id is not None
                        else None
                    )
                    self._history(
                        connection, insight_id, "delivered", session_id, details=details
                    )
        except (_GenerationMismatch, _DeliveryRejected):
            return False
        _record_transition("shown")
        self._record_queue_depth()
        return True

    def resolve_conversational(
        self,
        session_id: str,
        user_text: str,
        *,
        commit: bool | None = None,
        expected_generation: str | None = None,
        require_stored_assistant: bool = False,
    ) -> InsightRecord | None:
        """Handle explicit non-destructive voice/text reflection commands.

        Words spoken or typed in conversation NEVER confirm or reject a theme
        ('yes'/'no' return None). Only explicit non-destructive commands
        ('not now' -> snooze 7 days; 'let's talk about it' -> discussion posture)
        are acted on hands-free.
        """
        normalized = _normalize_reply(user_text)
        action: Literal["snoozed", "discuss"] | None = None
        if normalized in _SNOOZE:
            action = "snoozed"
        elif normalized in _DISCUSS:
            action = "discuss"
        else:
            return None
        should_commit = (
            not _DEFER_INSIGHT_DELIVERY.get() if commit is None else commit
        )
        effective_gen = (
            _DEFER_INSIGHT_GENERATION.get()
            if expected_generation is None
            else expected_generation
        )
        with self._connect() as connection:
            if (
                effective_gen is not None
                and owner_generation(connection) != effective_gen
            ):
                return None
            row = connection.execute(
                """
                SELECT * FROM pending_insights
                WHERE state IN ('delivered', 'shown') AND delivery_session_id = ?
                ORDER BY delivered_at DESC, id DESC LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            insight = self._shape(row)
            if not self._delivery_is_immediately_preceding_tx(
                connection,
                session_id,
                insight,
                user_text=user_text,
                require_stored_assistant=require_stored_assistant,
            ):
                return None
        if action == "discuss":
            preview = dict(insight)
            preview["state"] = "shown"
            preview["conversational_action"] = "discuss"
            if should_commit:
                with self._connect() as connection, connection:
                    self._history(connection, insight["id"], "discussion_started", session_id)
            return cast(InsightRecord, preview)
        if not should_commit:
            preview = dict(insight)
            preview["state"] = "snoozed"
            return cast(InsightRecord, preview)
        return self.commit_resolution(
            insight["id"],
            "snoozed",
            session_id,
            expected_generation=effective_gen,
            user_text=user_text,
            require_stored_assistant=require_stored_assistant,
        )

    def commit_resolution(
        self,
        insight_id: str,
        target: Literal["confirmed", "rejected", "snoozed"],
        session_id: str,
        *,
        expected_generation: str | None = None,
        reply_turn_id: int | None = None,
        user_text: str | None = None,
        require_stored_assistant: bool = False,
    ) -> InsightRecord | None:
        """Commit claim resolution and queue receipt in one generation-fenced transaction."""
        now = _utc_now()
        snoozed_until = (
            (datetime.now(UTC) + timedelta(days=7)).isoformat()
            if target == "snoozed"
            else None
        )
        try:
            with self._connect() as connection:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    if (
                        expected_generation is not None
                        and owner_generation(connection) != expected_generation
                    ):
                        raise _GenerationMismatch
                    row = connection.execute(
                        """
                        SELECT * FROM pending_insights
                        WHERE id = ? AND state IN ('delivered', 'shown') AND delivery_session_id = ?
                        """,
                        (insight_id, session_id),
                    ).fetchone()
                    if row is None:
                        return None
                    insight = self._shape(row)
                    if not self._delivery_is_immediately_preceding_tx(
                        connection,
                        session_id,
                        insight,
                        exclude_reply_turn_id=reply_turn_id,
                        user_text=user_text,
                        require_stored_assistant=require_stored_assistant,
                    ):
                        return None
                    if target in {"confirmed", "rejected"}:
                        if not self._claim_valid_for_insight_tx(
                            connection, insight["claim_kind"], insight["claim_id"]
                        ):
                            return None
                        resolved = self.model.resolve_claim_tx(
                            connection,
                            insight["claim_kind"],
                            insight["claim_id"],
                            cast(Literal["confirmed", "rejected"], target),
                            session_id=session_id,
                            delivery_id=insight["delivery_token"],
                            require_proposed=True,
                            expected=(insight["statement_snapshot"], None),
                        )
                        if not resolved:
                            return None
                    cursor = connection.execute(
                        """
                        UPDATE pending_insights SET state = ?, snoozed_until = ?,
                            snooze_count = CASE WHEN ? = 'snoozed' THEN snooze_count + 1 ELSE snooze_count END,
                            resolved_at = ?, updated_at = ?
                        WHERE id = ? AND state IN ('delivered', 'shown') AND delivery_session_id = ?
                        """,
                        (
                            target,
                            snoozed_until,
                            target,
                            None if target == "snoozed" else now,
                            now,
                            insight["id"],
                            session_id,
                        ),
                    )
                    if cursor.rowcount != 1:
                        raise _GenerationMismatch
                    if target == "snoozed":
                        derived.withdraw(connection, insight=insight["id"])
                        bump_owner_memory_revision(connection)
                    self._history(connection, insight["id"], target, session_id)
                    updated = connection.execute(
                        "SELECT * FROM pending_insights WHERE id = ?", (insight["id"],)
                    ).fetchone()
        except _GenerationMismatch:
            return None
        _record_transition(cast(InsightMetricState, target))
        self._record_queue_depth()
        return self._shape(updated)

    def snooze(self, insight_id: str, *, days: int = 7) -> bool:
        """Snooze queued/delivered/shown proposal for bounded owner-selected period."""
        if not 1 <= days <= 365:
            raise ValueError("days must be between 1 and 365")
        until = (datetime.now(UTC) + timedelta(days=days)).isoformat()
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE pending_insights SET state = 'snoozed',
                        snoozed_until = ?, snooze_count = snooze_count + 1, updated_at = ?
                    WHERE id = ? AND state IN ('queued','delivered','shown')
                    """,
                    (until, _utc_now(), insight_id),
                )
                if cursor.rowcount:
                    derived.withdraw(connection, insight=insight_id)
                    bump_owner_memory_revision(connection)
                    self._history(connection, insight_id, "snoozed", None)
        changed = cursor.rowcount > 0
        if changed:
            _record_transition("snoozed")
            self._record_queue_depth()
        return changed

    def resolve(
        self,
        insight_id: str,
        target: Literal["confirmed", "rejected"],
        *,
        session_id: str | None = None,
        expected: ClaimVersion | None = None,
        direct_edge_confirmation: bool = False,
        raise_endpoint_error: bool = False,
    ) -> InsightRecord | None:
        """Resolve one owner-selected queue record and its exact graph claim."""
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM pending_insights WHERE id = ?", (insight_id,)
            ).fetchone()
            if row is None or row["state"] not in {"queued", "delivered", "shown", "snoozed"}:
                return None
            insight = self._shape(row)
            kind, claim_id = insight["claim_kind"], insight["claim_id"]
            if not self._claim_valid_for_insight_tx(connection, kind, claim_id):
                # Memories checks endpoint status at the write, retaining the proposal and boundary checks.
                if not direct_edge_confirmation or not self._claim_valid_for_insight_tx(
                    connection, kind, claim_id, defer_endpoint_status=True,
                ):
                    return None
            snapshot = insight["statement_snapshot"]
            if expected is not None and expected[0] not in (None, snapshot):
                return None
            if not self.model.resolve_claim_tx(
                connection, insight["claim_kind"], insight["claim_id"], target,
                session_id=session_id, delivery_id=insight["delivery_token"],
                require_proposed=not direct_edge_confirmation,
                raise_endpoint_error=raise_endpoint_error,
                expected=(snapshot, expected[1] if expected is not None else None),
            ):
                return None
            now = _utc_now()
            connection.execute(
                """
                UPDATE pending_insights SET state = ?, resolved_at = ?,
                    snoozed_until = NULL, updated_at = ? WHERE id = ?
                """,
                (target, now, now, insight_id),
            )
            self._history(connection, insight_id, target, session_id)
            updated = connection.execute(
                "SELECT * FROM pending_insights WHERE id = ?", (insight_id,)
            ).fetchone()
        _record_transition(target)
        self._record_queue_depth()
        return self._shape(updated)

    def resolve_claim(
        self,
        claim_kind: ClaimKind,
        claim_id: int,
        target: Literal["confirmed", "rejected"],
        *,
        expected: ClaimVersion | None = None,
        raise_endpoint_error: bool = False,
    ) -> bool:
        """Resolve the active queue record for a claim, or the bare proposal."""
        self.sync_proposals()
        active = next(
            (
                insight
                for insight in reversed(self.list())
                if insight["claim_kind"] == claim_kind
                and insight["claim_id"] == claim_id
                and insight["state"] in {"queued", "delivered", "shown", "snoozed"}
            ),
            None,
        )
        claim = (
            self.model.get_node(claim_id)
            if claim_kind == "node"
            else self.model.get_edge(claim_id)
        )
        if active is not None and claim is not None and claim["status"] == "proposed":
            return self.resolve(
                active["id"], target, expected=expected,
                direct_edge_confirmation=claim_kind == "edge" and target == "confirmed",
                raise_endpoint_error=raise_endpoint_error,
            ) is not None
        changed = self.model.resolve_claim(
            claim_kind, claim_id, target, session_id=None, delivery_id=None, expected=expected,
            raise_endpoint_error=raise_endpoint_error,
        )
        if changed:
            if active is not None:
                self.dismiss(active["id"])
            _record_transition(target)
            self._record_queue_depth()
        return changed

    def dismiss_claim(self, claim_kind: ClaimKind, claim_id: int) -> int:
        """Dismiss active queue snapshots superseded by an authoritative edit."""
        self.sync_proposals()
        return sum(
            self.dismiss(insight["id"])
            for insight in self.list()
            if insight["claim_kind"] == claim_kind
            and insight["claim_id"] == claim_id
            and insight["state"] in {"queued", "delivered", "shown", "snoozed"}
        )

    def dismiss(self, insight_id: str) -> bool:
        """Dismiss delivery without changing graph claim lifecycle."""
        now = _utc_now()
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE pending_insights SET state = 'dismissed',
                        resolved_at = ?, updated_at = ?
                    WHERE id = ? AND state IN ('queued','delivered','shown','snoozed')
                    """,
                    (now, now, insight_id),
                )
                if cursor.rowcount:
                    derived.withdraw(connection, insight=insight_id)
                    bump_owner_memory_revision(connection)
                    self._history(connection, insight_id, "dismissed", None)
        changed = cursor.rowcount > 0
        if changed:
            _record_transition("dismissed")
            self._record_queue_depth()
        return changed

    def history(self, insight_id: str) -> list[dict[str, object]]:
        """Return delivery/snooze/resolution audit history."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM insight_history WHERE insight_id = ? ORDER BY id",
                (insight_id,),
            ).fetchall()
        result: list[dict[str, object]] = []
        for row in rows:
            item = dict(row)
            item["details"] = json.loads(str(item.pop("details_json")))
            result.append(item)
        return result

    @staticmethod
    def _history(
        connection: sqlite3.Connection,
        insight_id: str,
        event_type: str,
        session_id: str | None,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        encoded = (
            json.dumps(dict(details), separators=(",", ":"))
            if details is not None
            else "{}"
        )
        connection.execute(
            """
            INSERT INTO insight_history (
                insight_id, event_type, session_id, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (insight_id, event_type, session_id, encoded, _utc_now()),
        )


def pending_insights(model: UserModel) -> list[InsightRecord]:
    """Return durable pending queue after syncing proposal events."""
    service = InsightService(model)
    service.sync_proposals()
    return service.list(state="queued")


def should_raise_now(insight: InsightRecord, topic: str) -> bool:
    """Return lexical adjacency result; semantic retrieval augments this in context."""
    return RecallCue.from_turn(topic).matches(insight["statement_snapshot"])


def next_insight_for_topic(
    model: UserModel, topic: str, *, session_id: str = "preview"
) -> DeliveredInsight | None:
    """Deliver one adjacent insight for a concrete session."""
    return InsightService(model).next_for_topic(topic, session_id)


async def session_recap(
    turns: Sequence[Mapping[str, object]], *, recapper: Recapper | None = None
) -> str:
    """Generate owner-facing recap independently from internal summary."""
    if not turns:
        return ""
    transcript = render_transcript(turns)
    language_code = dominant_turn_language(turns)
    language_name = _RECAP_LANGUAGES.get(language_code, "the user's language")
    return (
        await recapper(transcript)
        if recapper is not None
        else await complete(
            RECAP_PROMPT.format(language=language_name),
            transcript,
            max_tokens=160,
            operation=InteractionOperation.RECAP,
        )
    )


__all__ = [
    "DeliveredInsight",
    "InsightRecord",
    "InsightService",
    "cross_session_patterns",
    "deferred_insight_delivery",
    "expected_insight_generation",
    "next_insight_for_topic",
    "pending_insights",
    "reflection_surfaced_in_reply",
    "session_recap",
    "should_raise_now",
]
