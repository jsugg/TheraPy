"""Privacy-safe property-graph self-model.

Nodes and edges share one evidence-gated lifecycle. Evidence is normalized and
auditable; model-supplied source authority is rejected; deletions create keyed
digests that survive endpoint recreation without retaining deleted prose.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import unicodedata
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, NotRequired, Protocol, TypedDict, cast
from uuid import uuid4

from therapy.control_format import check_compatibility
from therapy.database import open_database_path, owner_key_directory
from therapy.knowledge.research_ingest import SEARCHABLE_PROFILE_SEPARATOR
from therapy.knowledge.schema import (
    CLAIM_STATUSES,
    EDGE_TYPES,
    LEGACY_EDGE_TYPE_MAP,
    LEGACY_NODE_TYPE_MAP,
    NODE_TYPES,
    TOMBSTONE_KEY_FILE,
    canonical_edge_type,
    canonical_node_type,
    edge_base_tombstone_signature,
    load_or_create_tombstone_key,
    migrate_database,
    normalize_statement,
    tombstone_digest,
)
from therapy.server.data_marker import confined_sqlite_path
from therapy.write_fence import FencedConnection

STATUSES = CLAIM_STATUSES
SOURCES: tuple[str, ...] = ("conversation", "user-stated", "ser")
GRADUATION_MIN_OCCURRENCES = 3
GRADUATION_MIN_SESSIONS = 2
MIN_BOUNDARY_ALNUM_CHARS = 2


_BOUNDARY_APOSTROPHES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'"})
_BOUNDARY_DASHES = re.compile(r"[\-\u2010-\u2015]")


def fold_boundary_text(value: str) -> str:
    """Fold case, NFKD diacritics, apostrophes, hyphens, and whitespace for privacy matching."""
    decomposed = unicodedata.normalize("NFKD", value)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    normalized = _BOUNDARY_DASHES.sub(" ", stripped.translate(_BOUNDARY_APOSTROPHES))
    return " ".join(normalized.casefold().split())


def boundary_matches(pattern: str, text: str) -> bool:
    """Return True iff folded `pattern` occurs on whole-word boundaries in `text`."""
    folded_pattern = fold_boundary_text(pattern)
    if not folded_pattern or not text:
        return False
    if SEARCHABLE_PROFILE_SEPARATOR in text:
        # Each unit of HTML source text is matched alone, so words from two units never join.
        return any(
            boundary_matches(pattern, profile)
            for profile in text.split(SEARCHABLE_PROFILE_SEPARATOR)
        )
    folded_text = fold_boundary_text(text)
    if folded_pattern not in folded_text:
        return False
    regex = re.compile(rf"(?<!\w){re.escape(folded_pattern)}(?!\w)", re.UNICODE)
    return regex.search(folded_text) is not None


class BoundaryPreview(TypedDict):
    """Read-only dry-run impact report for adding a privacy boundary."""

    kind: Literal["never_store", "never_initiate"]
    value: str
    graph_claims: int
    inbox_rows: int
    summaries: int
    research_documents: int
    research_document_ids: list[int]
    html_documents: int
    approval_token: str
    matching_sessions_kept: int
    total: int
    sample_statements: list[str]


class BoundaryPreviewMismatch(RuntimeError):
    """Raised when live boundary matches changed or lacked original-file approval."""

    def __init__(
        self, preview: BoundaryPreview, message: str | None = None
    ) -> None:
        super().__init__(
            message
            or f"boundary match count changed since preview (now {preview['total']})"
        )
        self.preview = preview


class BoundaryEvaluationUnavailableError(RuntimeError):
    """Raised when a preserved research original cannot be evaluated (e.g. OCR offline)."""

_STATUS_WEIGHT = {
    "confirmed": 4.0,
    "proposed": 2.5,
    "observation": 1.0,
    "needs_revalidation": 0.5,
    "rejected": 0.0,
    "superseded": 0.0,
}
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_MAX_STATEMENT_CHARS = 4_000
_MAX_QUOTE_CHARS = 8_000

type ClaimKind = Literal["node", "edge"]
type GraphMutationOperation = Literal[
    "add_node",
    "add_edge",
    "edit",
    "delete",
    "purge",
    "revalidate",
    "distill_apply",
]
type GraphMutationOutcome = Literal["success", "error", "timeout", "rejected"]
type SuppressionTableClass = Literal["node", "edge", "file", "turn"]
type DroppedEdgeReason = Literal["endpoint_unresolved", "self_loop"]


def _record_graph_mutation(
    operation: GraphMutationOperation, outcome: GraphMutationOutcome
) -> None:
    """Record a content-free graph mutation outcome."""
    from therapy.observability import telemetry

    telemetry.record_metric(
        "therapy_graph_mutations_total",
        1,
        {"operation": operation, "outcome": outcome},
    )


def _record_suppression(table_class: SuppressionTableClass, count: int = 1) -> None:
    """Record never-store suppression by bounded storage class only."""
    if count <= 0:
        return
    from therapy.observability import telemetry

    telemetry.record_metric(
        "therapy_never_store_suppressions_total",
        count,
        {"table_class": table_class},
    )


def _graph_error_outcome(error: BaseException) -> Literal["error", "timeout"]:
    """Classify timeouts without inspecting or exposing exception text."""
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, sqlite3.OperationalError) and getattr(
        error, "sqlite_errorcode", None
    ) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
        return "timeout"
    return "error"


class SessionLeaseRevokedError(RuntimeError):
    """A finalizer's lease was revoked by a start that committed since (C2 LD20)."""


@dataclass(frozen=True, slots=True)
class SessionLease:
    """What a finalizer writes under: a graph write names no session of its own."""

    session_id: str
    lease_g: int


class GraphQuote(TypedDict):
    """Verified source quotation attached to claim evidence."""

    text: str
    language: str
    session_id: NotRequired[str]
    turn_id: NotRequired[int]
    observed_at: NotRequired[str]


class ClaimEvidence(TypedDict):
    """Decoded provenance row."""

    id: str
    claim_kind: ClaimKind
    claim_id: int
    source_type: str
    source_session_id: str | None
    source_turn_id: int | None
    observed_at: str
    language: str | None
    quote_text: str | None
    source_state: str
    source_deleted_at: str | None
    source_marker: str | None
    extractor_version: str
    validation_event_id: int | None
    evidence_key: str


class GraphNode(TypedDict):
    """Owner-visible node plus derived evidence counters."""

    id: int
    type: str
    statement: str
    statement_key: str
    status: str
    source: str
    never_initiate: bool
    user_edited: bool
    first_seen: str
    last_seen: str
    n_occurrences: int
    n_sessions: int
    n_auditable_occurrences: int
    n_auditable_sessions: int
    revalidation_due_at: str | None
    superseded_by: int | None
    quotes: list[GraphQuote]
    sessions: list[str]


class GraphEdge(TypedDict):
    """Owner-visible edge claim plus derived evidence counters."""

    id: int
    src: int
    dst: int
    type: str
    statement: str
    statement_key: str
    status: str
    source: str
    user_edited: bool
    first_seen: str
    last_seen: str
    n_occurrences: int
    n_sessions: int
    n_auditable_occurrences: int
    n_auditable_sessions: int
    revalidation_due_at: str | None
    superseded_by: int | None
    quotes: list[GraphQuote]
    sessions: list[str]


class GraphWalk(TypedDict):
    """Topic-relevant graph slice plus initiation boundaries."""

    nodes: list[GraphNode]
    edges: list[GraphEdge]
    never_initiate: list[str]


class GraphContext(TypedDict):
    """Bounded continuity context rendered into dialogue policy."""

    identity: list[GraphNode]
    preferences: list[GraphNode]
    goals: list[GraphNode]
    threads: list[GraphNode]
    never_initiate: list[str]
    walk_nodes: list[GraphNode]
    walk_edges: list[GraphEdge]


class GraphContextProvider(Protocol):
    """Port for per-turn graph context assembly."""

    def assemble_context(self, topic: str = "", *, k: int = 8) -> GraphContext:
        """Build bounded context for current topic."""
        ...


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


_TOPIC_STOPWORDS: frozenset[str] = frozenset(
    {
        # English function words and generic conversational verbs/nouns
        "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
        "are", "was", "were", "been", "being", "will", "would", "could", "should",
        "can", "may", "might", "must", "not", "but", "what", "when", "where", "which",
        "who", "whom", "whose", "why", "how", "about", "into", "over", "after",
        "before", "under", "again", "then", "once", "here", "there", "all", "any",
        "both", "each", "few", "more", "most", "other", "some", "such", "only",
        "own", "same", "than", "too", "very", "just", "now", "your", "yours", "our",
        "ours", "their", "theirs", "his", "her", "hers", "its", "they", "them",
        "you", "she", "him", "did", "does", "doing", "done", "get", "got", "also",
        "talk", "talking", "talked", "speak", "speaking", "spoke", "say", "saying",
        "said", "tell", "telling", "told", "ask", "asking", "asked", "discuss",
        "discussing", "mention", "mentioned", "chat", "want", "wants", "wanted",
        "need", "needs", "needed", "like", "likes", "liked", "think", "thinking",
        "thought", "feel", "feeling", "felt", "know", "knowing", "knew", "make",
        "making", "made", "take", "taking", "took", "come", "coming", "came",
        "going", "goes", "went", "let", "lets", "give", "gave", "keep", "kept",
        "thing", "things", "something", "anything", "nothing", "everything",
        "someone", "anyone", "really", "maybe", "please", "today", "yesterday",
        "tomorrow", "time", "day", "days", "week", "weeks", "well", "still", "even",
        "much", "many", "lot", "way", "back", "new", "good", "bad", "right",
        "always", "never", "often", "sometimes", "usually", "try", "trying", "tried",
        "start", "started", "starting", "help", "helping", "helped", "use", "using", "used",
        "remind", "reminds", "reminded", "reminding", "remember", "remembers",
        "remembered", "remembering", "forget", "forgets", "forgot", "schedule",
        "check", "checking", "bring", "bringing", "hear", "heard", "listen",
        "listening", "share", "sharing", "update", "plan", "planning",
        "question", "questions", "matter", "topic", "subject",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "june", "july", "august",
        "september", "october", "november", "december",
        "morning", "afternoon", "evening", "night", "tonight", "weekend",
        "month", "months", "year", "years", "next", "last", "soon",
        "later", "hour", "hours", "minute", "minutes",
        # Spanish function words and generic conversational verbs/nouns
        "los", "las", "una", "uno", "unos", "unas", "del", "con", "por", "para",
        "que", "como", "cuando", "donde", "quien", "cual", "pero", "mas", "muy",
        "sin", "sobre", "entre", "hasta", "desde", "todo", "toda", "todos", "todas",
        "esto", "esta", "este", "esos", "esas", "ese", "esa", "son", "fue", "era",
        "ser", "estar", "hay", "tiene", "tengo", "mis", "tus", "sus", "nos",
        "hablar", "hablo", "hablas", "habla", "hablamos", "hablan", "hablando",
        "decir", "digo", "dices", "dice", "decimos", "dicen", "contar", "cuento",
        "cuentas", "cuenta", "preguntar", "comentar", "conversar", "platicar",
        "charlar", "poder", "puedo", "puedes", "puede", "podemos", "pueden",
        "podria", "podrias", "querer", "quiero", "quieres", "quiere", "queremos",
        "quieren", "quisiera", "necesitar", "necesito", "necesitas", "necesita",
        "pensar", "pienso", "saber", "sentir", "siento", "hacer", "hago", "haces",
        "hace", "hacemos", "tener", "tienes", "tenemos", "tienen", "deber", "debo",
        "debes", "debe", "debemos", "voy", "vas", "vamos", "van", "cosa", "cosas",
        "algo", "nada", "alguien", "nadie", "hoy", "ayer", "manana", "siempre",
        "nunca", "aqui", "ahi", "alli", "bien", "mal", "mejor", "peor", "vez",
        "veces", "dia", "dias", "semana", "tiempo", "solo", "ahora", "despues",
        "antes", "tambien", "tampoco", "porque", "mio", "mia", "tuyo", "tuya",
        "suyo", "suya", "nuestro", "nuestra", "nosotros", "ustedes", "ellos",
        "ellas", "usted", "recordar", "recuerdo", "recuerda", "recuerdas",
        "recordarme", "recordarte", "acordar", "acordarme", "olvidar", "olvidarme",
        "revisar", "escuchar", "compartir", "tema", "asunto", "pregunta", "preguntas",
        "lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo",
        "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
        "septiembre", "octubre", "noviembre", "diciembre",
        "tarde", "noche", "anoche", "mes", "meses", "ano", "anos", "proximo",
        "proxima", "ultimo", "ultima", "pronto", "luego", "hora", "horas",
        "minuto", "minutos",
        # Portuguese function words and generic conversational verbs/nouns
        "uma", "uns", "umas", "dos", "das", "nas", "pelo", "pela", "pelos",
        "pelas", "com", "sem", "sob", "quando", "onde",
        "quem", "qual", "quais", "mais", "muito", "muita", "muitos", "muitas",
        "isso", "isto", "esse", "essa", "eles", "elas", "voce",
        "voces", "meu", "minha", "meus", "minhas", "seu", "sua", "seus", "suas",
        "nosso", "nossa", "sao", "foi", "tem", "tenho", "ter", "estou",
        "falar", "falo", "falas", "fala", "falamos", "falam", "falando", "dizer",
        "diz", "dizemos", "dizem", "conta", "posso", "poderia", "quero", "quer",
        "querem", "queria", "precisar", "preciso", "precisa", "sei",
        "fazer", "faco", "faz", "fazemos", "fazem", "temos", "devo", "deve",
        "devemos", "vou", "vai", "vao", "coisa", "coisas", "tudo", "alguem",
        "ninguem", "hoje", "ontem", "amanha", "sempre", "ali", "bem", "melhor",
        "pior", "tempo", "agora", "depois", "tambem", "dele", "dela", "deles",
        "delas", "estes", "estas", "esses", "essas", "aquele", "aquela", "aquilo",
        "pouco", "menos", "ainda", "entao", "lembrar", "lembro", "lembra",
        "lembras", "lembrarme", "esquecer", "esqueci", "ouvir", "escutar",
        "compartilhar", "pergunta", "perguntas",
        "segunda", "terca", "quarta", "quinta", "sexta", "feira",
        "janeiro", "fevereiro", "marco", "maio", "junho", "julho", "setembro",
        "outubro", "novembro", "dezembro", "manha", "noite",
        "fim", "logo", "cedo",
    }
)


def tokens(text: str) -> set[str]:
    return {token.casefold() for token in _TOKEN_RE.findall(text)}


def meaningful_tokens(text: str) -> set[str]:
    """Folded content tokens excluding short words and EN/ES/PT stopwords."""
    folded = fold_boundary_text(text)
    return {
        tok
        for tok in _TOKEN_RE.findall(folded)
        if len(tok) >= 3 and tok not in _TOPIC_STOPWORDS
    }


_ADJUNCT_PREPS: frozenset[str] = frozenset(
    {
        "in", "at", "on", "near", "with",
        "en", "em", "no", "na", "nos", "nas", "con", "com",
    }
)
_COMITATIVE_PREPS: frozenset[str] = frozenset({"with", "con", "com"})
_TOPIC_INTRO_WORDS: frozenset[str] = frozenset(
    {
        "think", "thinking", "thought", "focus", "focused", "focusing",
        "interested", "interest", "interests",
        "cope", "coping", "deal", "dealing", "struggle", "struggling",
        "help", "helping",
        "pensar", "pensando", "penso", "pienso", "concentrar", "enfocar",
        "focar", "focando", "hablar", "hablando", "falar", "falando",
        "interes", "interesado", "interesada", "interesse", "interessado", "interessada",
        "lidar", "lidando", "lidiar", "lidiando", "manejar",
    }
)
_POSSESSIVE_WORDS: frozenset[str] = frozenset(
    {
        "my", "your", "our", "his", "her", "their",
        "mi", "mis", "tu", "tus", "su", "sus", "nuestro", "nuestra",
        "meu", "meus", "minha", "minhas", "seu", "seus", "sua", "suas",
        "nosso", "nossa",
    }
)
_ARTICLE_WORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an",
        "el", "la", "los", "las", "un", "una", "unos", "unas",
        "o", "os", "as", "um", "uma", "uns", "umas",
    }
)
_RAW_TOPIC_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+")


_PRIVATE_TOPIC_GENERIC_WORDS: frozenset[str] = frozenset(
    {
        # Activity/aspectual/relational words too generic to surface a private
        # memory on their own when the actual subject differs.
        "learn", "learning", "learned", "learnt",
        "manage", "managing", "managed",
        "handle", "handling", "deal", "dealing", "cope", "coping",
        "work", "working", "worked",
        "practice", "practicing", "practiced",
        "play", "plays", "playing", "played",
        "drive", "drives", "driving", "drove",
        "enjoy", "enjoys", "enjoying", "enjoyed",
        "love", "loves", "loving", "loved",
        "hate", "hates", "hating", "hated",
        "prefer", "prefers", "preferring", "preferred",
        "get", "gets", "getting", "got",
        "buy", "buys", "buying", "bought",
        "friend", "friends", "coworker", "coworkers",
        "colleague", "colleagues", "neighbor", "neighbors",
        "neighbour", "neighbours", "boss", "roommate", "roommates",
        "person", "people", "hobby", "hobbies",
        "gift", "gifts", "present", "presents", "birthday",
        "relax", "relaxes", "relaxing", "relaxed", "unwind", "unwinding",
        "class", "classes", "lesson", "lessons",
        "study", "studies", "studying", "studied",
        # Spanish
        "aprender", "aprendiendo", "aprendo",
        "manejar", "manejando", "manejo",
        "intentar", "intentando", "intento",
        "lidiar", "lidiando", "trabajar", "trabajando",
        "practicar", "practicando",
        "jugar", "juego", "juega", "juegas", "jugando",
        "conducir", "conduce", "lleva", "llevar", "llevando", "llevas", "llevan",
        "tomar", "tomo", "tomas", "toma", "tomamos", "tomando",
        "disfrutar", "disfruto", "disfruta",
        "gusta", "gustan", "encanta", "encantan",
        "amo", "ama", "odio", "odia", "prefiero", "prefiere",
        "comprar", "compro", "compra", "amigo", "amiga", "amigos", "amigas",
        "companero", "companera", "vecino", "vecina",
        "jefe", "jefa", "persona", "personas",
        "pasatiempo", "regalo", "cumpleanos",
        "relajar", "relajarme", "relajarse", "relajando", "descansar",
        "clase", "clases", "estudiar", "estudio", "estudia",
        # Portuguese
        "aprendendo", "lidar", "lidando",
        "tentar", "tentando", "tento",
        "trabalhar", "trabalhando", "praticar", "praticando",
        "jogar", "joga", "jogando", "jogo",
        "dirigir", "dirige", "leva", "levar", "levando", "levas", "levam",
        "curtir", "curto", "gosto", "gosta", "gostam",
        "adoro", "adora", "odeio", "odeia", "prefiro",
        "colega", "colegas", "vizinho", "vizinha",
        "chefe", "pessoa", "pessoas",
        "passatempo", "presente", "aniversario",
        "relaxar", "relaxando", "aula", "aulas",
        "estudar", "estudo", "estuda",
    }
)
_PERSON_ROLE_NOUNS: frozenset[str] = frozenset(
    {
        "friend", "friends", "sister", "brother", "mother", "father", "mom", "dad",
        "partner", "spouse", "wife", "husband", "coworker", "colleague", "neighbor",
        "neighbour", "boss", "roommate", "doctor", "therapist",
        "amigo", "amiga", "hermano", "hermana", "madre", "padre", "pareja",
        "companero", "companera", "vecino", "vecina", "jefe", "jefa",
        "irmao", "irma", "mae", "pai", "colega", "vizinho", "vizinha", "chefe",
    }
)
_AGENT_FOLLOW_WORDS: frozenset[str] = frozenset(
    {
        "me", "us", "him", "her", "them", "te", "nos", "le", "les", "lhe",
        "drives", "drove", "takes", "took", "brings", "brought", "helps", "helped",
        "gives", "gave", "tells", "told", "asks", "asked", "calls", "called",
        "invited", "sent", "sends", "picks", "picked", "teaches", "taught",
        "coaches", "coached", "meets", "met", "joins", "joined", "shows", "showed",
        "lleva", "leva", "ayuda", "ajuda", "trae", "traz", "dio", "deu", "dijo",
        "disse", "ensena", "ensina", "acompana", "acompanha", "recoge", "busca",
        "llama", "chama", "invita", "convida", "manda", "envia", "encontra",
        "lives", "works", "visited", "came", "went",
        "plays", "reads", "watches", "is", "was", "has", "had", "es", "esta",
        "tem", "tiene",
    }
)


_COMITATIVE_BOUNDARY_WORDS: frozenset[str] = frozenset(
    {
        "and", "or", "but", "for", "to", "in", "at", "on", "near", "from",
        "about", "after", "before", "when", "while", "because", "since",
        "y", "o", "pero", "para", "por", "de", "en", "cuando", "mientras", "porque",
        "e", "ou", "mas", "em", "quando", "enquanto",
    }
)


_EXPLICIT_TOPIC_PHRASES: tuple[str, ...] = (
    "talk about", "talking about", "discuss", "discussing", "about my",
    "tell me about", "ask about", "mention", "focus on", "think about",
    "hablar de", "hablar sobre", "hablando de", "hablando sobre",
    "conversar sobre", "conversar de", "cuentame sobre", "cuentame de",
    "falar de", "falar do", "falar da", "falar dos", "falar das",
    "falar sobre", "falando de", "falando sobre", "fale sobre", "fale de",
)
_INCIDENTAL_GIFT_WORDS: frozenset[str] = frozenset(
    {
        "gift", "gifts", "birthday", "present", "presents",
        "regalo", "regalos", "cumpleanos", "presente", "presentes", "aniversario",
    }
)
_STIMULUS_VERBS: frozenset[str] = frozenset(
    {
        "calm", "calms", "calma", "acalma",
        "relax", "relaxes", "relaja", "relaxa",
        "soothe", "soothes", "ground", "grounds",
        "comfort", "comforts", "reconforta",
        "relieve", "relieves", "alivia",
        "ease", "eases", "quiet", "quiets", "steady", "steadies",
        "distract", "distracts", "distrae", "distrai",
        "inspire", "inspires", "inspira",
        "energize", "energizes", "absorb", "absorbs", "engage", "engages",
    }
)
_HELP_STIMULUS_VERBS: frozenset[str] = frozenset(
    {"help", "helps", "ayuda", "ajuda", "makes", "make", "hace", "faz"}
)
_WELLBEING_STATE_WORDS: frozenset[str] = frozenset(
    {
        "unwind", "unwinding", "relax", "relaxing", "calm", "calming",
        "decompress", "destress", "focus", "focusing", "sleep", "sleeping",
        "breathe", "breathing", "cope", "coping", "rest", "resting",
        "relajar", "relajarme", "relajarse", "calmar", "calmarme", "descansar",
        "despejar", "despejarme", "desconectar", "desconectarme",
        "concentrar", "concentrarme", "dormir", "respirar", "lidiar",
        "relaxar", "acalmar", "focar", "lidar",
    }
)


def _is_stimulus_subject_statement(raw_words: list[str]) -> bool:
    """Return True when word 0 is an experiential/wellbeing stimulus rather than an incidental person."""
    if len(raw_words) < 2:
        return False
    folded_tail = [fold_boundary_text(w) for w in raw_words[1:]]
    if folded_tail[0] in _STIMULUS_VERBS:
        return True
    # Handle pronoun-fronted and periphrastic forms such as:
    # "Minecraft helps me unwind", "Minecraft me ayuda a relajarme",
    # "Minecraft me ajuda a relaxar", "Minecraft me calma".
    tail_head = folded_tail[:3]
    if any(w in _STIMULUS_VERBS for w in tail_head[:2]):
        return True
    return bool(
        any(w in _HELP_STIMULUS_VERBS for w in tail_head)
        and any(w in _WELLBEING_STATE_WORDS for w in folded_tail)
    )


def _explicit_topic_heads(topic: str) -> set[str]:
    """Return subject tokens explicitly named as the direct head of a topic opener."""
    folded = fold_boundary_text(topic)
    words = _TOKEN_RE.findall(folded)
    if set(words) & _INCIDENTAL_GIFT_WORDS:
        return set()
    mtoks = meaningful_tokens(topic)
    if len(mtoks) == 1:
        return set(mtoks)
    heads: set[str] = set()
    for phrase in _EXPLICIT_TOPIC_PHRASES:
        pwords = phrase.split()
        plen = len(pwords)
        for idx in range(len(words) - plen + 1):
            if words[idx : idx + plen] == pwords:
                j = idx + plen
                while j < len(words) and (
                    words[j] in _ARTICLE_WORDS or words[j] in _POSSESSIVE_WORDS
                ):
                    j += 1
                if j < len(words) and len(words[j]) >= 3:
                    heads.add(words[j])
    return heads


def _core_meaningful_tokens(
    text: str,
    *,
    drop_incidental_proper: bool = False,
    allow_initial_subjects: frozenset[str] | set[str] = frozenset(),
) -> set[str]:
    """Substantive topic tokens excluding adjuncts, generic light verbs, and incidental people."""
    raw_words = _RAW_TOPIC_WORD_RE.findall(text)
    if not raw_words:
        return set()
    core: set[str] = set()
    incidental_persons: set[str] = set()
    i = 0
    n = len(raw_words)
    while i < n:
        raw = raw_words[i]
        low = fold_boundary_text(raw)
        prev_low = fold_boundary_text(raw_words[i - 1]) if i > 0 else ""
        if low in _ADJUNCT_PREPS and prev_low not in _TOPIC_INTRO_WORDS:
            j = i + 1
            if j < n:
                next_folded = fold_boundary_text(raw_words[j])
                if low in _COMITATIVE_PREPS or next_folded not in _POSSESSIVE_WORDS:
                    has_comitative_det = low in _COMITATIVE_PREPS and (
                        next_folded in _POSSESSIVE_WORDS
                        or next_folded in _ARTICLE_WORDS
                    )
                    if next_folded in _ARTICLE_WORDS or has_comitative_det:
                        j += 1
                    if j < n:
                        j += 1
                        if has_comitative_det:
                            # Consume short modified companion NPs such as
                            # "with my/an older aunt", "con mi/una querida tía",
                            # "com minha/uma querida tia".
                            extra = 0
                            while (
                                j < n
                                and extra < 2
                                and fold_boundary_text(raw_words[j])
                                not in _COMITATIVE_BOUNDARY_WORDS
                            ):
                                j += 1
                                extra += 1
                        else:
                            while j < n and raw_words[j][0].isupper():
                                j += 1
                        i = j
                        continue
        if (
            len(low) >= 3
            and low not in _TOPIC_STOPWORDS
            and low not in _PRIVATE_TOPIC_GENERIC_WORDS
        ):
            core.add(low)
            prev2_low = fold_boundary_text(raw_words[i - 2]) if i >= 2 else ""
            is_stimulus_subject = i == 0 and _is_stimulus_subject_statement(raw_words)
            if (
                (i > 0 and raw[0].isupper() and prev_low in _PERSON_ROLE_NOUNS)
                or (i >= 2 and raw[0].isupper() and prev2_low in _POSSESSIVE_WORDS)
                or (
                    i == 0
                    and not is_stimulus_subject
                    and low not in allow_initial_subjects
                )
            ):
                incidental_persons.add(low)
        i += 1
    if drop_incidental_proper:
        non_person = core - incidental_persons
        if non_person:
            return non_person
    if core:
        return core
    return meaningful_tokens(text) - _PRIVATE_TOPIC_GENERIC_WORDS


def meaningful_topic_overlap(topic: str, statement: str) -> bool:
    """Whether `topic` explicitly raises substantive content of `statement`."""
    if not topic.strip() or not statement.strip():
        return False
    if boundary_matches(statement, topic):
        return True
    explicit_heads = _explicit_topic_heads(topic)
    topic_core = _core_meaningful_tokens(topic, drop_incidental_proper=False)
    stmt_core = _core_meaningful_tokens(
        statement,
        drop_incidental_proper=True,
        allow_initial_subjects=explicit_heads,
    )
    if not topic_core or not stmt_core:
        return False
    return bool(topic_core & stmt_core)


def owner_memory_revision(connection: sqlite3.Connection) -> tuple[str, int, int]:
    """O(1) snapshot of owner-controlled memory and privacy state."""
    from therapy.database import owner_memory_revision as db_owner_memory_revision

    return db_owner_memory_revision(connection)


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _fact_kind_to_type(kind: str) -> str:
    mapping = {
        "identity": "identity_fact",
        "identity_fact": "identity_fact",
        "preference": "preference",
        "value": "value",
        "goal": "goal",
        "relationship": "person",
        "person": "person",
        "strength": "strength",
        "strategy": "strategy",
    }
    return mapping.get(kind, "pattern")


class UserModel:
    """SQLite property graph with evidence, lifecycle, and privacy invariants."""

    def __init__(self, data_dir: Path | None = None) -> None:
        """Open graph store and apply ordered migrations."""
        self.data_dir = data_dir or Path(os.environ.get("THERAPY_DATA_DIR", "./data"))
        check_compatibility(self.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = open_database_path(self.data_dir)
        self.schema_backup_path = migrate_database(self._db_path)
        self._thread_local = threading.local()
        self._tombstone_generation: str | None = None
        from therapy.database import owner_generation

        with self._connect() as connection:
            gen_before = owner_generation(connection)
        self._tombstone_key = self._load_tombstone_key()
        with self._connect() as connection:
            gen_after = owner_generation(connection)
        self._tombstone_generation = gen_after if gen_before == gen_after else None
        self.migrate_v1_facts()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a per-thread SQLite connection, reused across calls.

        AC-1 P1-a: one connection per worker thread instead of one per read.
        `journal_mode=WAL` is declared once in `migrate_database`; the only
        connection-scoped pragmas left here are `foreign_keys`, `busy_timeout`,
        and `synchronous=NORMAL` (durable under WAL). A connection that raises is
        dropped so a corrupted or locked handle cannot poison later calls on the
        same thread.
        """
        connection = getattr(self._thread_local, "conn", None)
        if connection is None:
            connection = sqlite3.connect(
                confined_sqlite_path(self._db_path), timeout=30.0, factory=FencedConnection
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=30000")
            connection.execute("PRAGMA synchronous=NORMAL")
            # Disable auto-checkpoint; maintenance truncates the WAL explicitly.
            connection.execute("PRAGMA wal_autocheckpoint=0")
            self._thread_local.conn = connection
        try:
            yield connection
        except Exception:
            # Drop a handle that may be locked or corrupted; the next call
            # reopens clean. Swallowing the error would leave a bad conn cached.
            self._invalidate_connection()
            raise

    def _invalidate_connection(self) -> None:
        """Close and discard the current thread's cached connection."""
        connection = getattr(self._thread_local, "conn", None)
        if connection is not None:
            self._thread_local.conn = None
            with suppress(sqlite3.Error):
                connection.close()

    def invalidate_connections(self) -> None:
        """Flush every cached per-thread connection to the graph database.

        AC-1 P1-a: after a validated owner-data restore replaces `therapy.db`
        on disk, a handle cached on a live worker thread still points at the old
        inode. Drop it so the next call reopens the restored file.
        """
        self._invalidate_connection()

    def _load_tombstone_key(self) -> bytes:
        return load_or_create_tombstone_key(self.data_dir)

    def _active_tombstone_key_tx(self, connection: sqlite3.Connection) -> bytes:
        """Resolve the tombstone key for the active DB generation inside an open connection."""
        from therapy.database import owner_generation

        gen = owner_generation(connection)
        if self._tombstone_generation == gen:
            return self._tombstone_key
        key_dir = owner_key_directory(self.data_dir, connection)
        key_path = key_dir / TOMBSTONE_KEY_FILE
        key = (
            key_path.read_bytes()
            if key_path.is_file()
            else load_or_create_tombstone_key(self.data_dir)
        )
        self._tombstone_key = key
        self._tombstone_generation = gen
        return key

    def reload_tombstone_key(self) -> None:
        """Reload keyed deletion identity after a validated owner-data restore."""
        from therapy.database import owner_generation

        with self._connect() as connection:
            gen_before = owner_generation(connection)
        key = self._load_tombstone_key()
        with self._connect() as connection:
            gen_after = owner_generation(connection)
        if gen_before == gen_after:
            self._tombstone_key = key
            self._tombstone_generation = gen_after
        else:
            # Another restore rotated the generation during refresh; re-resolve on next read/write.
            self._tombstone_generation = None

    def digest(self, value: str) -> str:
        """`value` under the active generation's tombstone key, as a tombstone records it."""
        with self._connect() as connection:
            key = self._active_tombstone_key_tx(connection)
        return tombstone_digest(key, value)

    def _node_signature(self, type_: str, statement: str) -> str:
        return f"node:{canonical_node_type(type_)}:{normalize_statement(statement)}"

    def _edge_signature(
        self,
        connection: sqlite3.Connection,
        src: int,
        dst: int,
        type_: str,
        statement: str,
    ) -> str:
        return ":".join(
            (
                self._edge_base_signature(connection, src, dst, type_),
                normalize_statement(statement),
            )
        )

    def _edge_base_signature(
        self,
        connection: sqlite3.Connection,
        src: int,
        dst: int,
        type_: str,
    ) -> str:
        endpoints = connection.execute(
            "SELECT id, type, statement FROM nodes WHERE id IN (?, ?)", (src, dst)
        ).fetchall()
        by_id = {int(row["id"]): row for row in endpoints}
        if src not in by_id or dst not in by_id:
            raise ValueError("Edge endpoints must both exist")
        src_row = by_id[src]
        dst_row = by_id[dst]
        return edge_base_tombstone_signature(
            type_,
            str(src_row["type"]),
            str(src_row["statement"]),
            str(dst_row["type"]),
            str(dst_row["statement"]),
        )

    def _is_tombstoned(
        self, connection: sqlite3.Connection, claim_kind: ClaimKind, signature: str
    ) -> bool:
        digest = tombstone_digest(
            self._active_tombstone_key_tx(connection), signature
        )
        row = connection.execute(
            "SELECT 1 FROM tombstones WHERE digest = ? AND claim_kind = ?",
            (digest, claim_kind),
        ).fetchone()
        return row is not None

    def _tombstone(
        self, connection: sqlite3.Connection, claim_kind: ClaimKind, signature: str
    ) -> None:
        digest = tombstone_digest(
            self._active_tombstone_key_tx(connection), signature
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO tombstones (digest, claim_kind, created_at)
            VALUES (?, ?, ?)
            """,
            (digest, claim_kind, _utc_now()),
        )

    # ------------------------------------------------------------------
    # Boundaries and privacy purge
    # ------------------------------------------------------------------

    def boundaries(self, kind: str | None = None) -> list[dict[str, object]]:
        """Return boundaries, optionally filtered by tier."""
        query = "SELECT id, kind, value, created_at FROM boundaries"
        params: tuple[str, ...] = ()
        if kind is not None:
            if kind not in {"never_store", "never_initiate"}:
                raise ValueError(f"Unknown boundary kind: {kind!r}")
            query += " WHERE kind = ?"
            params = (kind,)
        query += " ORDER BY kind, value"
        with self._connect() as connection:
            return [dict(row) for row in connection.execute(query, params)]

    def _never_store_patterns(self) -> list[str]:
        return [
            str(item["value"]).casefold() for item in self.boundaries("never_store")
        ]

    def never_store_topics(self) -> list[str]:
        """Return owner-configured storage exclusions."""
        return [str(item["value"]) for item in self.boundaries("never_store")]

    def is_never_store(self, text: str) -> bool:
        """Return whether text matches an owner `never_store` boundary."""
        return any(
            boundary_matches(pattern, text) for pattern in self.never_store_topics()
        )

    def never_initiate_topics(self) -> list[str]:
        """Return topics assistant must not raise unsolicited."""
        return [str(item["value"]) for item in self.boundaries("never_initiate")]

    @staticmethod
    def _validate_boundary_inputs(
        kind: str, value: str
    ) -> tuple[Literal["never_store", "never_initiate"], str]:
        if kind not in {"never_store", "never_initiate"}:
            raise ValueError(f"Unknown boundary kind: {kind!r}")
        cleaned = value.strip()
        if not cleaned or len(cleaned) > 1_000:
            raise ValueError("Boundary value must contain 1..1000 characters")
        folded = fold_boundary_text(cleaned)
        if sum(ch.isalnum() for ch in folded) < MIN_BOUNDARY_ALNUM_CHARS:
            raise ValueError(
                f"Boundary value must contain at least {MIN_BOUNDARY_ALNUM_CHARS} letters or digits"
            )
        return cast(Literal["never_store", "never_initiate"], kind), cleaned

    def _scan_boundary_matches(
        self, connection: sqlite3.Connection, value: str
    ) -> tuple[
        set[int],
        set[int],
        list[int],
        dict[str, set[str]],
        list[object],
        int,
        list[str],
    ]:
        """Compute exact derived-memory targets matched by `value` using whole-word folding."""
        node_statements: dict[int, str] = {}
        node_ids: set[int] = set()
        for row in connection.execute("SELECT id, statement FROM nodes ORDER BY id"):
            nid = int(row["id"])
            stmt = str(row["statement"])
            node_statements[nid] = stmt
            if boundary_matches(value, stmt):
                node_ids.add(nid)
        for row in connection.execute("SELECT node_id, alias FROM node_aliases"):
            if boundary_matches(value, str(row["alias"])):
                node_ids.add(int(row["node_id"]))
        edge_statements: dict[int, str] = {}
        edge_ids: set[int] = set()
        for row in connection.execute("SELECT id, statement FROM edges ORDER BY id"):
            eid = int(row["id"])
            stmt = str(row["statement"])
            edge_statements[eid] = stmt
            if boundary_matches(value, stmt):
                edge_ids.add(eid)
        for evidence in connection.execute(
            """
            SELECT claim_kind, claim_id, quote_text FROM claim_evidence
            WHERE quote_text IS NOT NULL
            """
        ):
            if not boundary_matches(value, str(evidence["quote_text"])):
                continue
            if evidence["claim_kind"] == "node":
                node_ids.add(int(evidence["claim_id"]))
            else:
                edge_ids.add(int(evidence["claim_id"]))
        if node_ids:
            placeholders = ",".join("?" for _ in node_ids)
            edge_ids.update(
                int(row["id"])
                for row in connection.execute(
                    f"SELECT id FROM edges WHERE src IN ({placeholders}) "
                    f"OR dst IN ({placeholders})",
                    (*node_ids, *node_ids),
                )
            )
        inbox_ids = [
            int(row["id"])
            for row in connection.execute("SELECT id, text FROM observation_inbox")
            if boundary_matches(value, str(row["text"]))
        ]
        session_field_matches: dict[str, set[str]] = {}
        matching_sessions_kept = 0
        if self._table_exists(connection, "sessions"):
            session_cols = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(sessions)")
            }
            recap_expr = "recap" if "recap" in session_cols else "NULL AS recap"
            for row in connection.execute(
                f"SELECT id, summary, title, {recap_expr} FROM sessions"
            ):
                matched_cols: set[str] = set()
                for col in ("summary", "title", "recap"):
                    text = str(row[col] or "")
                    if text and boundary_matches(value, text):
                        matched_cols.add(col)
                if matched_cols:
                    session_field_matches[str(row["id"])] = matched_cols
        if self._table_exists(connection, "turns"):
            kept_sessions: set[str] = set()
            for row in connection.execute("SELECT session_id, text FROM turns"):
                if boundary_matches(value, str(row["text"] or "")):
                    kept_sessions.add(str(row["session_id"]))
            matching_sessions_kept = len(kept_sessions)
        research_ids = self._matching_research_ids(connection, value)
        samples: list[str] = []
        for nid in sorted(node_ids):
            stmt = node_statements.get(nid)
            if stmt and stmt not in samples:
                samples.append(stmt)
            if len(samples) >= 5:
                break
        if len(samples) < 5:
            for eid in sorted(edge_ids):
                stmt = edge_statements.get(eid)
                if stmt and stmt not in samples:
                    samples.append(stmt)
                if len(samples) >= 5:
                    break
        return (
            node_ids,
            edge_ids,
            inbox_ids,
            session_field_matches,
            research_ids,
            matching_sessions_kept,
            samples,
        )

    def _build_preview(
        self,
        connection: sqlite3.Connection,
        kind: Literal["never_store", "never_initiate"],
        value: str,
    ) -> BoundaryPreview:
        (
            node_ids,
            edge_ids,
            inbox_ids,
            session_field_matches,
            research_ids,
            matching_sessions_kept,
            samples,
        ) = self._scan_boundary_matches(connection, value)
        graph_claims = len(node_ids) + len(edge_ids)
        summaries = len(session_field_matches)
        research_documents = len(research_ids)
        inbox_rows = len(inbox_ids)
        total = (
            graph_claims + inbox_rows + summaries + research_documents
            if kind == "never_store"
            else 0
        )
        research_doc_ids = sorted(
            int(doc_id) for doc_id in research_ids if isinstance(doc_id, int)
        )
        doc_fingerprints: list[tuple[object, ...]] = []
        html_documents = 0
        if research_doc_ids and self._table_exists(connection, "research_documents"):
            doc_cols = {
                str(r["name"])
                for r in connection.execute("PRAGMA table_info(research_documents)")
            }
            select_cols = [
                col
                for col in ("id", "content_hash", "filename", "original_size")
                if col in doc_cols
            ]
            kind_cols = [col for col in ("format", "filename", "media_type") if col in doc_cols]
            read_cols = [*select_cols, *(col for col in kind_cols if col not in select_cols)]
            # Read in chunks to avoid SQLite's SQLITE_MAX_VARIABLE_NUMBER limit
            # when thousands of documents match.
            for start in range(0, len(research_doc_ids), 500):
                chunk = research_doc_ids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                for drow in connection.execute(
                    f"SELECT {', '.join(read_cols)} FROM research_documents "
                    f"WHERE id IN ({placeholders}) ORDER BY id",
                    tuple(chunk),
                ):
                    doc_fingerprints.append(
                        tuple(drow[c] for c in select_cols)
                    )
                    kinds = {c: str(drow[c] or "").casefold() for c in kind_cols}
                    if (
                        kinds.get("format") == "html"
                        or kinds.get("filename", "").endswith((".html", ".htm"))
                        or kinds.get("media_type") == "text/html"
                    ):
                        html_documents += 1
            doc_fingerprints.sort()
        from hashlib import sha256

        from therapy.database import owner_generation

        def _hash_text(raw: object) -> str:
            return sha256(str(raw or "").encode("utf-8")).hexdigest()[:16]

        node_fingerprints: list[tuple[int, str]] = []
        sorted_node_ids = sorted(int(nid) for nid in node_ids)
        for start in range(0, len(sorted_node_ids), 500):
            chunk = sorted_node_ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            for nrow in connection.execute(
                f"SELECT id, statement FROM nodes WHERE id IN ({placeholders}) ORDER BY id",
                tuple(chunk),
            ):
                node_fingerprints.append((int(nrow["id"]), _hash_text(nrow["statement"])))

        edge_fingerprints: list[tuple[int, str]] = []
        sorted_edge_ids = sorted(int(eid) for eid in edge_ids)
        for start in range(0, len(sorted_edge_ids), 500):
            chunk = sorted_edge_ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            for erow in connection.execute(
                f"SELECT id, statement FROM edges WHERE id IN ({placeholders}) ORDER BY id",
                tuple(chunk),
            ):
                edge_fingerprints.append((int(erow["id"]), _hash_text(erow["statement"])))

        inbox_fingerprints: list[tuple[int, str]] = []
        sorted_inbox_ids = sorted(int(iid) for iid in inbox_ids)
        for start in range(0, len(sorted_inbox_ids), 500):
            chunk = sorted_inbox_ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            for irow in connection.execute(
                f"SELECT id, text FROM observation_inbox WHERE id IN ({placeholders}) ORDER BY id",
                tuple(chunk),
            ):
                inbox_fingerprints.append((int(irow["id"]), _hash_text(irow["text"])))

        summary_fingerprints: list[tuple[str, list[tuple[str, str]]]] = []
        if session_field_matches and self._table_exists(connection, "sessions"):
            session_cols = {
                str(r["name"])
                for r in connection.execute("PRAGMA table_info(sessions)")
            }
            recap_expr = "recap" if "recap" in session_cols else "NULL AS recap"
            sorted_sids = sorted(session_field_matches)
            for start in range(0, len(sorted_sids), 500):
                chunk = sorted_sids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                for srow in connection.execute(
                    f"SELECT id, summary, title, {recap_expr} FROM sessions "
                    f"WHERE id IN ({placeholders}) ORDER BY id",
                    tuple(chunk),
                ):
                    sid = str(srow["id"])
                    cols = sorted(session_field_matches.get(sid, set()))
                    summary_fingerprints.append(
                        (sid, [(col, _hash_text(srow[col])) for col in cols])
                    )

        # Include matched uploaded filenames in sample_statements so confirmation
        # and post-409 re-confirmation dialogs identify which files will be erased
        # (e.g. notes.txt vs draft.txt). When both derived memories and uploaded
        # documents match, reserve a slot inside the first 3 displayed samples for
        # at least one uploaded filename so 3+ claims never hide the sole file.
        if research_doc_ids and self._table_exists(connection, "research_documents"):
            doc_cols_sample = {
                str(r["name"])
                for r in connection.execute("PRAGMA table_info(research_documents)")
            }
            if "filename" in doc_cols_sample:
                sample_ids = research_doc_ids[:5]
                placeholders = ",".join("?" for _ in sample_ids)
                doc_samples: list[str] = []
                for sdoc in connection.execute(
                    f"SELECT filename FROM research_documents WHERE id IN ({placeholders}) ORDER BY id",
                    tuple(sample_ids),
                ):
                    fname = str(sdoc["filename"] or "").strip()
                    if fname and fname not in doc_samples:
                        doc_samples.append(fname)
                if doc_samples:
                    lead_doc = doc_samples[0]
                    other_derived = [s for s in samples if s != lead_doc]
                    if other_derived:
                        merged_samples = [
                            *other_derived[:2],
                            lead_doc,
                            *other_derived[2:],
                            *(d for d in doc_samples[1:] if d not in other_derived),
                        ]
                        samples = merged_samples[:5]
                    else:
                        samples = doc_samples[:5]

        derived_count = graph_claims + inbox_rows + summaries
        from therapy.knowledge.research_ingest import ERASURE_TEXT_VERSION

        token_payload = json.dumps(
            {
                "generation": owner_generation(connection),
                "erasure_text_version": ERASURE_TEXT_VERSION,
                "kind": kind,
                "value": value,
                "derived": derived_count,
                "nodes": node_fingerprints,
                "edges": edge_fingerprints,
                "inbox": inbox_fingerprints,
                "summaries": summary_fingerprints,
                "research_documents": research_documents,
                "docs": doc_fingerprints,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        approval_token = sha256(token_payload.encode("utf-8")).hexdigest()
        return {
            "kind": kind,
            "value": value,
            "graph_claims": graph_claims,
            "inbox_rows": inbox_rows,
            "summaries": summaries,
            "research_documents": research_documents,
            "research_document_ids": research_doc_ids,
            "html_documents": html_documents,
            "approval_token": approval_token,
            "matching_sessions_kept": matching_sessions_kept,
            "total": total,
            "sample_statements": samples,
        }

    def preview_boundary(self, kind: str, value: str) -> BoundaryPreview:
        """Read-only preview of what adding a boundary would match/purge."""
        valid_kind, cleaned = self._validate_boundary_inputs(kind, value)
        with self._connect() as connection:
            return self._build_preview(connection, valid_kind, cleaned)

    def add_boundary(
        self,
        kind: str,
        value: str,
        *,
        expected_total: int | None = None,
        expected_research_documents: int | None = None,
        expected_research_document_ids: Sequence[int] | None = None,
        expected_approval_token: str | None = None,
        require_original_approval: bool = False,
    ) -> dict[str, int]:
        """Add boundary and synchronously purge matching data for `never_store`."""
        counts, _created = self.add_boundary_with_status(
            kind,
            value,
            expected_total=expected_total,
            expected_research_documents=expected_research_documents,
            expected_research_document_ids=expected_research_document_ids,
            expected_approval_token=expected_approval_token,
            require_original_approval=require_original_approval,
        )
        return counts

    def add_boundary_with_status(
        self,
        kind: str,
        value: str,
        *,
        expected_total: int | None = None,
        expected_research_documents: int | None = None,
        expected_research_document_ids: Sequence[int] | None = None,
        expected_approval_token: str | None = None,
        require_original_approval: bool = False,
    ) -> tuple[dict[str, int], bool]:
        """Add boundary, returning `(purge_counts, created)` where `created` is False on duplicates."""
        try:
            valid_kind, cleaned = self._validate_boundary_inputs(kind, value)
        except ValueError:
            if kind == "never_store":
                _record_graph_mutation("purge", "rejected")
            raise
        value = cleaned
        suppression_counts: dict[SuppressionTableClass, int] = {
            "node": 0,
            "edge": 0,
            "file": 0,
            "turn": 0,
        }
        paths_to_unlink: list[Path] = []
        created = False
        try:
            with self._connect() as connection:
                if valid_kind == "never_store":
                    connection.execute("PRAGMA secure_delete=ON")
                with connection:
                    if valid_kind == "never_store":
                        connection.execute("BEGIN IMMEDIATE")
                        if (
                            require_original_approval
                            or expected_approval_token is not None
                            or expected_total is not None
                            or expected_research_documents is not None
                            or expected_research_document_ids is not None
                        ):
                            live_preview = self._build_preview(
                                connection, valid_kind, value
                            )
                            live_derived = (
                                live_preview["graph_claims"]
                                + live_preview["inbox_rows"]
                                + live_preview["summaries"]
                            )
                            # At the HTTP boundary, ANY destructive never_store purge
                            # (whether uploaded originals or derived memories) requires
                            # an affirmative, generation-and-content-bound approval_token
                            # so older tabs (release-base/R15/R16), post-restore ID reuse,
                            # category swaps, and edited statements cannot erase
                            # unreviewed items.
                            missing_orig_approval = (
                                require_original_approval
                                and live_preview["total"] > 0
                                and expected_approval_token is None
                            )
                            token_mismatch = (
                                expected_approval_token is not None
                                and expected_approval_token
                                != live_preview["approval_token"]
                            )
                            total_grew = (
                                expected_total is not None
                                and live_preview["total"] > expected_total
                            )
                            docs_grew = (
                                expected_research_documents is not None
                                and live_preview["research_documents"]
                                > expected_research_documents
                            )
                            derived_grew = (
                                expected_total is not None
                                and expected_research_documents is not None
                                and live_derived
                                > max(0, expected_total - expected_research_documents)
                            )
                            new_doc_ids = (
                                expected_research_document_ids is not None
                                and not set(live_preview["research_document_ids"]).issubset(
                                    set(expected_research_document_ids)
                                )
                            )
                            if (
                                missing_orig_approval
                                or token_mismatch
                                or total_grew
                                or docs_grew
                                or derived_grew
                                or new_doc_ids
                            ):
                                reason = (
                                    "refresh and review matching uploaded originals before erasing"
                                    if missing_orig_approval
                                    else None
                                )
                                raise BoundaryPreviewMismatch(live_preview, reason)
                    cursor = connection.execute(
                        """
                        INSERT INTO boundaries (kind, value, created_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(kind, value) DO NOTHING
                        """,
                        (valid_kind, value, _utc_now()),
                    )
                    created = cursor.rowcount > 0
                    counts = {
                        "graph_claims_removed": 0,
                        "inbox_rows_removed": 0,
                        "summaries_removed": 0,
                        "research_documents_removed": 0,
                    }
                    if valid_kind == "never_store":
                        counts, paths_to_unlink = self._purge_boundary(
                            connection, value, suppression_counts
                        )
                        if paths_to_unlink:
                            self._queue_pending_research_unlinks_tx(
                                connection, paths_to_unlink
                            )
                        connection.execute(
                            """
                            INSERT INTO privacy_purge_events (
                                boundary_digest, graph_claims_removed,
                                inbox_rows_removed, summaries_removed,
                                research_documents_removed, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                tombstone_digest(
                                    self._active_tombstone_key_tx(connection),
                                    f"boundary:{value}",
                                ),
                                counts["graph_claims_removed"],
                                counts["inbox_rows_removed"],
                                counts["summaries_removed"],
                                counts["research_documents_removed"],
                                _utc_now(),
                            ),
                        )
                    from therapy.database import bump_owner_memory_revision

                    bump_owner_memory_revision(connection)
        except Exception as error:
            if valid_kind == "never_store":
                _record_graph_mutation(
                    "purge",
                    "rejected"
                    if isinstance(error, BoundaryPreviewMismatch)
                    else _graph_error_outcome(error),
                )
            raise
        if valid_kind == "never_store":
            self._drain_pending_research_unlinks(paths_to_unlink)
            for table_class, count in suppression_counts.items():
                _record_suppression(table_class, count)
            _record_graph_mutation("purge", "success")
        return counts, created

    def _queue_pending_research_unlinks_tx(
        self, connection: sqlite3.Connection, paths: Sequence[Path]
    ) -> None:
        """Persist purged research artifact paths inside the purge writer transaction."""
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_research_unlinks (
                path TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            )
            """
        )
        now = _utc_now()
        data_root = self.data_dir.resolve()
        for artifact in paths:
            try:
                rel = str(artifact.resolve().relative_to(data_root))
            except ValueError:
                continue
            connection.execute(
                """
                INSERT OR IGNORE INTO pending_research_unlinks (path, created_at)
                VALUES (?, ?)
                """,
                (rel, now),
            )

    def _drain_pending_research_unlinks(
        self, immediate_paths: Sequence[Path] = ()
    ) -> None:
        """Unlink durably recorded purged research artifacts that are no longer referenced."""
        sources_root = (self.data_dir / "research" / "sources").resolve()
        data_root = self.data_dir.resolve()
        pending_rels: list[str] = []
        with self._connect() as connection:
            has_pending = self._table_exists(connection, "pending_research_unlinks")
            if has_pending:
                pending_rels = [
                    str(row["path"])
                    for row in connection.execute(
                        "SELECT path FROM pending_research_unlinks ORDER BY created_at, path"
                    )
                ]
            referenced: set[Path] = set()
            if self._table_exists(connection, "research_documents"):
                columns = {
                    str(row["name"])
                    for row in connection.execute("PRAGMA table_info(research_documents)")
                }
                if "artifact_path" in columns:
                    referenced = {
                        (self.data_dir / str(row["artifact_path"])).resolve()
                        for row in connection.execute(
                            "SELECT artifact_path FROM research_documents "
                            "WHERE artifact_path IS NOT NULL"
                        )
                    }
        for artifact in immediate_paths:
            try:
                rel = str(artifact.resolve().relative_to(data_root))
            except ValueError:
                continue
            if rel not in pending_rels:
                pending_rels.append(rel)
        if not pending_rels:
            return
        completed: list[str] = []
        try:
            for rel in pending_rels:
                target = (self.data_dir / rel).resolve()
                if not target.is_relative_to(sources_root) or target in referenced:
                    completed.append(rel)
                    continue
                target.unlink(missing_ok=True)
                completed.append(rel)
        finally:
            if completed:
                with self._connect() as connection:
                    if self._table_exists(connection, "pending_research_unlinks"):
                        with connection:
                            connection.executemany(
                                "DELETE FROM pending_research_unlinks WHERE path = ?",
                                [(rel,) for rel in completed],
                            )

    def enforce_never_store_boundaries(
        self, extra_values: Sequence[str] = ()
    ) -> dict[str, int]:
        """Re-apply active (plus optional preserved) `never_store` rules after restore."""
        totals = {
            "graph_claims_removed": 0,
            "inbox_rows_removed": 0,
            "summaries_removed": 0,
            "research_documents_removed": 0,
        }
        values = list(dict.fromkeys([*self.never_store_topics(), *extra_values]))
        for value in values:
            counts = self.add_boundary("never_store", value)
            for key, amount in counts.items():
                totals[key] += amount
        return totals

    def _purge_boundary(
        self,
        connection: sqlite3.Connection,
        value: str,
        suppression_counts: dict[SuppressionTableClass, int],
    ) -> tuple[dict[str, int], list[Path]]:
        (
            node_ids,
            edge_ids,
            inbox_ids,
            session_field_matches,
            research_ids,
            _matching_sessions_kept,
            _samples,
        ) = self._scan_boundary_matches(connection, value)
        for node_id in node_ids:
            row = connection.execute(
                "SELECT type, statement FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()
            if row is not None:
                self._tombstone(
                    connection,
                    "node",
                    self._node_signature(str(row["type"]), str(row["statement"])),
                )
        for edge_id in edge_ids:
            row = connection.execute(
                "SELECT * FROM edges WHERE id = ?", (edge_id,)
            ).fetchone()
            if row is not None:
                src = int(row["src"])
                dst = int(row["dst"])
                type_ = str(row["type"])
                self._tombstone(
                    connection,
                    "edge",
                    self._edge_signature(
                        connection, src, dst, type_, str(row["statement"])
                    ),
                )
                self._tombstone(
                    connection,
                    "edge",
                    self._edge_base_signature(connection, src, dst, type_),
                )
        if node_ids:
            placeholders = ",".join("?" for _ in node_ids)
            connection.execute(
                f"DELETE FROM pending_insights WHERE claim_kind = 'node' "
                f"AND claim_id IN ({placeholders})",
                tuple(node_ids),
            )
            connection.execute(
                f"DELETE FROM claim_evidence WHERE claim_kind = 'node' "
                f"AND claim_id IN ({placeholders})",
                tuple(node_ids),
            )
            connection.execute(
                f"DELETE FROM lifecycle_events WHERE claim_kind = 'node' "
                f"AND claim_id IN ({placeholders})",
                tuple(node_ids),
            )
            connection.execute(
                f"DELETE FROM semantic_embeddings WHERE entity_kind = 'node' "
                f"AND entity_id IN ({placeholders})",
                tuple(str(node_id) for node_id in node_ids),
            )
            connection.execute(
                f"DELETE FROM nodes WHERE id IN ({placeholders})", tuple(node_ids)
            )
        if edge_ids:
            placeholders = ",".join("?" for _ in edge_ids)
            connection.execute(
                f"DELETE FROM pending_insights WHERE claim_kind = 'edge' "
                f"AND claim_id IN ({placeholders})",
                tuple(edge_ids),
            )
            connection.execute(
                f"DELETE FROM claim_evidence WHERE claim_kind = 'edge' "
                f"AND claim_id IN ({placeholders})",
                tuple(edge_ids),
            )
            connection.execute(
                f"DELETE FROM lifecycle_events WHERE claim_kind = 'edge' "
                f"AND claim_id IN ({placeholders})",
                tuple(edge_ids),
            )
            connection.execute(
                f"DELETE FROM edges WHERE id IN ({placeholders})", tuple(edge_ids)
            )
        if inbox_ids:
            placeholders = ",".join("?" for _ in inbox_ids)
            connection.execute(
                f"DELETE FROM observation_inbox WHERE id IN ({placeholders})",
                tuple(inbox_ids),
            )
        summaries_removed = 0
        if session_field_matches and self._table_exists(connection, "sessions"):
            from therapy.memory.store import record_session_artifact_state_tx

            session_cols = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(sessions)")
            }
            episode_summary_ids: list[str] = []
            for sid, matched_cols in session_field_matches.items():
                cols_to_clear = [
                    col for col in ("summary", "title", "recap")
                    if col in matched_cols and col in session_cols
                ]
                if not cols_to_clear:
                    continue
                set_clause = ", ".join(f"{col} = NULL" for col in cols_to_clear)
                connection.execute(
                    f"UPDATE sessions SET {set_clause} WHERE id = ?",
                    (sid,),
                )
                for col in cols_to_clear:
                    artifact_name = cast(
                        Literal["summary", "recap", "title"], col
                    )
                    record_session_artifact_state_tx(
                        connection, sid, artifact_name, "suppressed"
                    )
                if "summary" in cols_to_clear:
                    episode_summary_ids.append(sid)
                summaries_removed += 1
            if episode_summary_ids and self._table_exists(
                connection, "semantic_embeddings"
            ):
                placeholders = ",".join("?" for _ in episode_summary_ids)
                connection.execute(
                    f"DELETE FROM semantic_embeddings WHERE entity_kind = 'episode' "
                    f"AND entity_id IN ({placeholders})",
                    tuple(episode_summary_ids),
                )
        research_removed, paths_to_unlink = self._delete_research_ids(
            connection, research_ids
        )
        suppression_counts.update(
            {
                "node": len(node_ids),
                "edge": len(edge_ids),
                "file": research_removed,
                "turn": len(inbox_ids) + summaries_removed,
            }
        )
        return (
            {
                "graph_claims_removed": len(node_ids) + len(edge_ids),
                "inbox_rows_removed": len(inbox_ids),
                "summaries_removed": summaries_removed,
                "research_documents_removed": research_removed,
            },
            paths_to_unlink,
        )

    @staticmethod
    def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
        return (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ).fetchone()
            is not None
        )

    def _artifact_matches_boundary(
        self,
        artifact_root: Path,
        artifact_path: str,
        filename: str,
        media_type: str,
        value: str,
        *,
        raise_on_error: bool = False,
    ) -> bool:
        artifact = (self.data_dir / artifact_path).resolve()
        if not artifact.is_relative_to(artifact_root) or not artifact.is_file():
            return False
        try:
            raw = artifact.read_bytes()
        except OSError:
            if raise_on_error:
                raise BoundaryEvaluationUnavailableError(
                    f"Cannot read preserved research document {filename or artifact.name!r} to evaluate privacy boundary"
                ) from None
            return False
        from therapy.knowledge.research_ingest import extract_searchable_source_text

        try:
            searchable = extract_searchable_source_text(
                raw,
                filename or artifact.name,
                media_type or None,
                raise_on_error=raise_on_error,
            )
        except Exception as exc:
            if raise_on_error:
                raise BoundaryEvaluationUnavailableError(
                    f"Cannot evaluate preserved research document {filename or artifact.name!r}: {exc}"
                ) from exc
            return False
        return bool(searchable and boundary_matches(value, searchable))

    def _matching_research_ids(
        self, connection: sqlite3.Connection, value: str
    ) -> list[object]:
        if not self._table_exists(connection, "research_documents"):
            return []
        columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(research_documents)")
        }
        text_columns = [
            name
            for name in (
                "title",
                "source",
                "content",
                "extracted_text",
                "source_title",
                "source_ref",
                "filename",
                "extracted_markdown",
            )
            if name in columns
        ]
        if not text_columns and "artifact_path" not in columns:
            return []
        from therapy.knowledge.research_ingest import (
            min_trusted_original_text_version,
            strip_generated_markdown_markup,
        )

        artifact_root = (self.data_dir / "research" / "sources").resolve()
        has_artifact_path = "artifact_path" in columns
        has_blocks_table = self._table_exists(connection, "research_blocks")
        block_cols: set[str] = (
            {
                str(r["name"])
                for r in connection.execute("PRAGMA table_info(research_blocks)")
            }
            if has_blocks_table
            else set()
        )
        has_block_heading = "heading" in block_cols
        has_block_method = "extraction_method" in block_cols
        has_block_edited = "edited_at" in block_cols
        has_original_text = self._table_exists(connection, "research_original_text")
        has_orig_version = (
            has_original_text
            and "extractor_version"
            in {
                str(r["name"])
                for r in connection.execute("PRAGMA table_info(research_original_text)")
            }
        )
        matched: list[object] = []
        for row in connection.execute("SELECT * FROM research_documents"):
            orig_row = (
                connection.execute(
                    (
                        "SELECT text, extractor_version FROM research_original_text WHERE doc_id = ?"
                        if has_orig_version
                        else "SELECT text FROM research_original_text WHERE doc_id = ?"
                    ),
                    (row["id"],),
                ).fetchone()
                if has_original_text
                else None
            )
            orig_ver = (
                int(orig_row["extractor_version"])
                if orig_row is not None and has_orig_version
                else 1
            )
            doc_fmt = str(row["format"] or "").casefold() if "format" in columns else ""
            doc_fname = str(row["filename"] or "").casefold() if "filename" in columns else ""
            doc_mtype = str(row["media_type"] or "").casefold() if "media_type" in columns else ""
            min_ver = min_trusted_original_text_version(
                fmt=doc_fmt, filename=doc_fname, media_type=doc_mtype
            )
            is_html_doc = (
                doc_fmt == "html"
                or doc_fname.endswith((".html", ".htm"))
                or doc_mtype == "text/html"
            )
            has_disk_artifact = False
            if has_artifact_path and row["artifact_path"]:
                art_check_path = (self.data_dir / str(row["artifact_path"])).resolve()
                has_disk_artifact = (
                    art_check_path.is_relative_to(artifact_root)
                    and art_check_path.is_file()
                )
            cache_is_current = orig_row is not None and orig_ver >= min_ver
            # For HTML documents with either a current original-text cache or
            # artifact bytes on disk, ignore unedited generated blocks (which may
            # predate an HTML extractor upgrade and survive export/restore) and
            # keep only owner-edited blocks plus authoritative visible HTML text.
            html_authoritative_orig = is_html_doc and (
                cache_is_current or has_disk_artifact
            )
            block_match = False
            doc_has_blocks = False
            if has_blocks_table:
                block_select = ["text"]
                if has_block_heading:
                    block_select.append("heading")
                if has_block_method:
                    block_select.append("extraction_method")
                if has_block_edited:
                    block_select.append("edited_at")
                block_rows = connection.execute(
                    f"SELECT {', '.join(block_select)} FROM research_blocks WHERE doc_id = ?",
                    (row["id"],),
                ).fetchall()
                doc_has_blocks = bool(block_rows)
                for block in block_rows:
                    if html_authoritative_orig:
                        is_owner_edit = (
                            has_block_method
                            and str(block["extraction_method"] or "") == "owner_edit"
                        ) or (has_block_edited and bool(block["edited_at"]))
                        if not is_owner_edit:
                            continue
                        # Owner corrections edit only block text, never the inherited
                        # generated heading (which could come from a hidden <template>).
                        # Visible HTML headings are already covered by visible original text.
                        if boundary_matches(value, str(block["text"] or "")):
                            block_match = True
                            break
                        continue
                    if boundary_matches(value, str(block["text"] or "")):
                        block_match = True
                        break
                    if (
                        has_block_heading
                        and block["heading"]
                        and boundary_matches(value, str(block["heading"]))
                    ):
                        block_match = True
                        break
            doc_text_match = False
            if not block_match:
                # Evaluate conclusive metadata and available text matches BEFORE
                # invoking OCR/re-extraction on stale artifacts (e.g. a file named
                # "cobalt.pdf" already matches "cobalt" even when OCR is offline).
                for name in text_columns:
                    if name == "extracted_markdown" and (
                        doc_has_blocks or html_authoritative_orig
                    ):
                        continue
                    raw_val = str(row[name] or "")
                    if not raw_val:
                        continue
                    candidate = (
                        strip_generated_markdown_markup(raw_val)
                        if name == "extracted_markdown"
                        else raw_val
                    )
                    if boundary_matches(value, candidate):
                        doc_text_match = True
                        break
            artifact_match = False
            if not block_match and not doc_text_match:
                if cache_is_current and orig_row is not None:
                    artifact_match = boundary_matches(value, str(orig_row["text"]))
                else:
                    # Stale pre-current cache or missing cache: re-extract the
                    # preserved artifact via the current format-aware extractor
                    # rather than trusting stale positives (e.g. v3 HTML joining
                    # "Car"+"pet" -> "Carpet") or stale negatives, and fail closed
                    # if extraction/OCR is unavailable on disk.
                    artifact_checked = False
                    if has_disk_artifact:
                        artifact_checked = True
                        artifact_match = self._artifact_matches_boundary(
                            artifact_root,
                            str(row["artifact_path"]),
                            str(row["filename"] or "") if "filename" in columns else "",
                            str(row["media_type"] or "") if "media_type" in columns else "",
                            value,
                            raise_on_error=True,
                        )
                    if not artifact_checked and orig_row is not None:
                        artifact_match = boundary_matches(value, str(orig_row["text"]))
            if block_match or artifact_match or doc_text_match:
                matched.append(row["id"])
        return matched

    def _delete_research_ids(
        self, connection: sqlite3.Connection, matched: Sequence[object]
    ) -> tuple[int, list[Path]]:
        if not matched or not self._table_exists(connection, "research_documents"):
            return 0, []
        columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(research_documents)")
        }
        paths_to_unlink: list[Path] = []
        if "artifact_path" in columns:
            artifact_root = (self.data_dir / "research" / "sources").resolve()
            for document_id in matched:
                row = connection.execute(
                    "SELECT artifact_path FROM research_documents WHERE id = ?",
                    (document_id,),
                ).fetchone()
                if row is not None and row["artifact_path"]:
                    artifact = (self.data_dir / str(row["artifact_path"])).resolve()
                    if artifact.is_relative_to(artifact_root):
                        paths_to_unlink.append(artifact)
        placeholders = ",".join("?" for _ in matched)
        connection.execute(
            f"DELETE FROM research_documents WHERE id IN ({placeholders})",
            tuple(matched),
        )
        from therapy.database import bump_owner_research_revision

        bump_owner_research_revision(connection)
        return len(matched), paths_to_unlink

    def remove_boundary(self, kind: str, value: str) -> bool:
        """Remove one boundary."""
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    "DELETE FROM boundaries WHERE kind = ? AND value = ?", (kind, value)
                )
                if cursor.rowcount > 0:
                    from therapy.database import bump_owner_memory_revision

                    bump_owner_memory_revision(connection)
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Inbox and distillation runs
    # ------------------------------------------------------------------

    @staticmethod
    def _is_never_store_tx(
        connection: sqlite3.Connection,
        text: str,
        quotes: Sequence[GraphQuote] = (),
    ) -> bool:
        """Check live `never_store` boundaries inside an active write transaction."""
        patterns = [
            str(row["value"])
            for row in connection.execute(
                "SELECT value FROM boundaries WHERE kind = 'never_store'"
            )
        ]
        if not patterns:
            return False
        if any(boundary_matches(pattern, text) for pattern in patterns):
            return True
        return any(
            boundary_matches(pattern, str(quote.get("text", "")))
            for quote in quotes
            for pattern in patterns
        )

    def add_observation(
        self,
        text: str,
        *,
        session_id: str | None = None,
        language: str | None = None,
        client_turn_id: str | None = None,
    ) -> int | None:
        """Append or resolve a session-scoped observation unless blocked."""
        text = text.strip()
        if not text or len(text) > _MAX_QUOTE_CHARS:
            return None
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if self._is_never_store_tx(connection, text):
                    _record_suppression("turn")
                    return None
                cursor = connection.execute(
                    """
                    INSERT INTO observation_inbox
                        (session_id, text, language, client_turn_id, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(client_turn_id) WHERE client_turn_id IS NOT NULL
                    DO NOTHING
                    RETURNING id
                    """,
                    (session_id, text, language, client_turn_id, _utc_now()),
                )
                inserted = cursor.fetchone()
                if inserted is not None:
                    return cast(int, inserted["id"])
                if client_turn_id is None:
                    raise RuntimeError("SQLite did not return an observation id")
                existing = connection.execute(
                    "SELECT id FROM observation_inbox WHERE client_turn_id = ?",
                    (client_turn_id,),
                ).fetchone()
                if existing is None:
                    raise RuntimeError(
                        "SQLite did not resolve the existing observation id"
                    )
                return cast(int, existing["id"])

    def pending_observations(
        self,
        session_id: str | None = None,
        *,
        include_processed: bool = False,
    ) -> list[dict[str, object]]:
        """Return unconsumed observations, scoped to session when provided."""
        clauses: list[str] = []
        params: list[object] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if not include_processed:
            clauses.append("processed_at IS NULL")
        query = (
            "SELECT id, session_id, text, language, created_at, processed_at, "
            "distillation_run_id FROM observation_inbox"
        )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        with self._connect() as connection:
            return [dict(row) for row in connection.execute(query, tuple(params))]

    def mark_observations_processed(
        self, ids: Sequence[int], *, run_id: str | None = None
    ) -> None:
        """Mark observations consumed; retained for audit until pruning."""
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as connection:
            with connection:
                connection.execute(
                    f"UPDATE observation_inbox SET processed_at = ?, "
                    f"distillation_run_id = ? WHERE id IN ({placeholders})",
                    (_utc_now(), run_id, *ids),
                )

    def prune_processed_observations(self, *, older_than_days: int = 30) -> int:
        """Delete processed inbox audit rows after bounded retention."""
        if older_than_days < 1:
            raise ValueError("older_than_days must be >= 1")
        threshold = (datetime.now(UTC) - timedelta(days=older_than_days)).isoformat()
        with self._connect() as connection:
            with connection:
                cursor = connection.execute(
                    "DELETE FROM observation_inbox "
                    "WHERE processed_at IS NOT NULL AND processed_at < ?",
                    (threshold,),
                )
        return cursor.rowcount

    # ------------------------------------------------------------------
    # Evidence and claim writes
    # ------------------------------------------------------------------

    def _validate_content(self, statement: str, quotes: Sequence[GraphQuote]) -> str:
        statement = statement.strip()
        if not statement or len(statement) > _MAX_STATEMENT_CHARS:
            raise ValueError("statement must contain 1..4000 characters")
        if self.is_never_store(statement):
            raise PermissionError("statement matches a never_store boundary")
        for quote in quotes:
            text = quote.get("text", "").strip()
            language = quote.get("language", "").strip()
            if not text or len(text) > _MAX_QUOTE_CHARS or not language:
                raise ValueError("quotes require bounded text and language")
            if self.is_never_store(text):
                raise PermissionError("quote matches a never_store boundary")
        return statement

    def _insert_evidence(
        self,
        connection: sqlite3.Connection,
        *,
        claim_kind: ClaimKind,
        claim_id: int,
        source_type: str,
        session_id: str | None,
        quote: GraphQuote | None,
        extractor_version: str,
        evidence_key: str,
    ) -> bool:
        quote_text = quote["text"].strip() if quote is not None else None
        language = quote["language"].strip() if quote is not None else None
        turn_id = quote.get("turn_id") if quote is not None else None
        observed_at = (
            quote.get("observed_at", _utc_now()) if quote is not None else _utc_now()
        )
        if quote_text:
            duplicate = connection.execute(
                """
                SELECT 1 FROM claim_evidence
                WHERE claim_kind = ? AND claim_id = ?
                  AND source_session_id IS ?
                  AND source_turn_id IS ?
                  AND LOWER(TRIM(quote_text)) = LOWER(TRIM(?))
                  AND source_state = 'active'
                LIMIT 1
                """,
                (claim_kind, claim_id, session_id, turn_id, quote_text),
            ).fetchone()
            if duplicate is not None:
                return False
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO claim_evidence (
                id, claim_kind, claim_id, source_type, source_session_id,
                source_turn_id, observed_at, language, quote_text,
                source_state, extractor_version, evidence_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                uuid4().hex,
                claim_kind,
                claim_id,
                source_type,
                session_id,
                turn_id,
                observed_at,
                language,
                quote_text,
                extractor_version,
                evidence_key,
            ),
        )
        return cursor.rowcount > 0

    def _refresh_counts(
        self, connection: sqlite3.Connection, claim_kind: ClaimKind, claim_id: int
    ) -> None:
        table = "nodes" if claim_kind == "node" else "edges"
        row = connection.execute(
            """
            SELECT count(*) AS total,
                   count(DISTINCT coalesce(source_session_id, source_marker)) AS sessions,
                   sum(CASE WHEN source_state = 'active' THEN 1 ELSE 0 END) AS auditable,
                   count(DISTINCT CASE WHEN source_state = 'active'
                                      THEN source_session_id END) AS auditable_sessions
            FROM claim_evidence
            WHERE claim_kind = ? AND claim_id = ?
            """,
            (claim_kind, claim_id),
        ).fetchone()
        connection.execute(
            f"""
            UPDATE {table}
            SET n_occurrences = ?, n_sessions = ?,
                n_auditable_occurrences = ?, n_auditable_sessions = ?
            WHERE id = ?
            """,
            (
                int(row["total"] or 0),
                int(row["sessions"] or 0),
                int(row["auditable"] or 0),
                int(row["auditable_sessions"] or 0),
                claim_id,
            ),
        )

    def _revalidation_due(self, type_: str, seen_at: str) -> str | None:
        days = {"thread": 14, "pattern": 56, "strategy": 90}.get(type_)
        if days is None:
            return None
        return (_parse_timestamp(seen_at) + timedelta(days=days)).isoformat()

    def upsert_node(
        self,
        type_: str,
        statement: str,
        *,
        source: str = "conversation",
        quotes: list[GraphQuote] | None = None,
        session_id: str | None = None,
        never_initiate: bool = False,
        extractor_version: str = "application-v1",
        evidence_key: str | None = None,
    ) -> int | None:
        """Insert/reinforce inferred claim; source authority stays application-owned."""
        try:
            if source == "user-stated":
                raise ValueError("Use add_user_statement for trusted direct knowledge")
            if source not in {"conversation", "ser"}:
                raise ValueError(f"Unknown source: {source!r}")
            node_id = self._upsert_node(
                type_,
                statement,
                source=source,
                quotes=quotes or [],
                session_id=session_id,
                never_initiate=never_initiate,
                extractor_version=extractor_version,
                evidence_key=evidence_key,
                direct=False,
            )
        except (PermissionError, ValueError):
            _record_graph_mutation("add_node", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("add_node", _graph_error_outcome(error))
            raise
        _record_graph_mutation(
            "add_node", "success" if node_id is not None else "rejected"
        )
        return node_id

    def add_user_statement(
        self,
        type_: str,
        statement: str,
        *,
        session_id: str | None = None,
        quote: GraphQuote | None = None,
        never_initiate: bool = False,
    ) -> int | None:
        """Store explicit owner statement as confirmed through trusted path."""
        try:
            node_id = self._upsert_node(
                type_,
                statement,
                source="user-stated",
                quotes=[quote] if quote is not None else [],
                session_id=session_id,
                never_initiate=never_initiate,
                extractor_version="direct-user-stated-v1",
                evidence_key=None,
                direct=True,
            )
        except (PermissionError, ValueError):
            _record_graph_mutation("add_node", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("add_node", _graph_error_outcome(error))
            raise
        _record_graph_mutation(
            "add_node", "success" if node_id is not None else "rejected"
        )
        return node_id

    def _upsert_node(
        self,
        type_: str,
        statement: str,
        *,
        source: str,
        quotes: list[GraphQuote],
        session_id: str | None,
        never_initiate: bool,
        extractor_version: str,
        evidence_key: str | None,
        direct: bool,
    ) -> int | None:
        node_type = canonical_node_type(type_)
        try:
            statement = self._validate_content(statement, quotes)
        except PermissionError:
            _record_suppression("node")
            return None
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                return self._upsert_node_tx(
                    connection,
                    node_type,
                    statement,
                    source=source,
                    quotes=quotes,
                    session_id=session_id,
                    never_initiate=never_initiate,
                    extractor_version=extractor_version,
                    evidence_key=evidence_key,
                    direct=direct,
                )

    def _upsert_node_tx(
        self,
        connection: sqlite3.Connection,
        node_type: str,
        statement: str,
        *,
        source: str,
        quotes: list[GraphQuote],
        session_id: str | None,
        never_initiate: bool,
        extractor_version: str,
        evidence_key: str | None,
        direct: bool,
    ) -> int | None:
        if self._is_never_store_tx(connection, statement, quotes):
            _record_suppression("node")
            return None
        signature = self._node_signature(node_type, statement)
        if self._is_tombstoned(connection, "node", signature):
            return None
        now = _utc_now()
        row = connection.execute(
            "SELECT * FROM nodes WHERE type = ? AND statement_key = ?",
            (node_type, normalize_statement(statement)),
        ).fetchone()
        if row is None:
            status = "confirmed" if direct else "observation"
            cursor = connection.execute(
                """
                INSERT INTO nodes (
                    type, statement, statement_key, status, source,
                    never_initiate, user_edited, first_seen, last_seen,
                    revalidation_due_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    node_type,
                    statement,
                    normalize_statement(statement),
                    status,
                    source,
                    int(never_initiate),
                    now,
                    now,
                    self._revalidation_due(node_type, now),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a node id")
            node_id = int(cursor.lastrowid)
            self._record_event(
                connection,
                "node",
                node_id,
                None,
                status,
                "direct_user_statement" if direct else "observed",
                session_id=session_id,
            )
        else:
            node_id = int(row["id"])
            status = "confirmed" if direct else str(row["status"])
            source_value = "user-stated" if direct else str(row["source"])
            prev_never_initiate = int(bool(row["never_initiate"]))
            next_never_initiate = int(never_initiate or bool(row["never_initiate"]))
            connection.execute(
                """
                UPDATE nodes SET last_seen = ?, never_initiate = ?,
                    status = ?, source = ?, revalidation_due_at = ?
                WHERE id = ?
                """,
                (
                    now,
                    next_never_initiate,
                    status,
                    source_value,
                    self._revalidation_due(node_type, now),
                    node_id,
                ),
            )
            if next_never_initiate != prev_never_initiate or (
                direct and str(row["status"]) != "confirmed"
            ):
                from therapy.database import bump_owner_memory_revision

                bump_owner_memory_revision(connection)
            if direct and row["status"] != "confirmed":
                self._record_event(
                    connection,
                    "node",
                    node_id,
                    str(row["status"]),
                    "confirmed",
                    "direct_user_statement",
                    session_id=session_id,
                )
        connection.execute(
            """
            INSERT OR IGNORE INTO node_aliases (
                node_id, alias, alias_key, language, created_at
            ) VALUES (?, ?, ?, 'en', ?)
            """,
            (node_id, statement, normalize_statement(statement), now),
        )
        evidence_items: list[GraphQuote | None] = list(quotes) or [None]
        base_key = evidence_key or uuid4().hex
        for index, quote in enumerate(evidence_items):
            self._insert_evidence(
                connection,
                claim_kind="node",
                claim_id=node_id,
                source_type=source,
                session_id=session_id,
                quote=quote,
                extractor_version=extractor_version,
                evidence_key=f"{base_key}:{index}",
            )
        self._refresh_counts(connection, "node", node_id)
        return node_id

    def upsert_edge(
        self,
        src: int,
        dst: int,
        type_: str,
        *,
        statement: str,
        source: str = "conversation",
        quotes: list[GraphQuote] | None = None,
        session_id: str | None = None,
        extractor_version: str = "application-v1",
        evidence_key: str | None = None,
    ) -> int | None:
        """Insert/reinforce inferred edge; empty statements are forbidden."""
        try:
            if source == "user-stated":
                raise ValueError("Use add_user_edge for trusted direct knowledge")
            if source not in {"conversation", "ser"}:
                raise ValueError(f"Unknown source: {source!r}")
            edge_id = self._upsert_edge(
                src,
                dst,
                type_,
                statement,
                source=source,
                quotes=quotes or [],
                session_id=session_id,
                extractor_version=extractor_version,
                evidence_key=evidence_key,
                direct=False,
            )
        except (PermissionError, ValueError):
            _record_graph_mutation("add_edge", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("add_edge", _graph_error_outcome(error))
            raise
        _record_graph_mutation(
            "add_edge", "success" if edge_id is not None else "rejected"
        )
        return edge_id

    def add_user_edge(
        self,
        src: int,
        dst: int,
        type_: str,
        statement: str,
        *,
        session_id: str | None = None,
        quote: GraphQuote | None = None,
    ) -> int | None:
        """Store explicit owner relationship as confirmed through trusted path."""
        try:
            edge_id = self._upsert_edge(
                src,
                dst,
                type_,
                statement,
                source="user-stated",
                quotes=[quote] if quote is not None else [],
                session_id=session_id,
                extractor_version="direct-user-stated-v1",
                evidence_key=None,
                direct=True,
            )
        except (PermissionError, ValueError):
            _record_graph_mutation("add_edge", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("add_edge", _graph_error_outcome(error))
            raise
        _record_graph_mutation(
            "add_edge", "success" if edge_id is not None else "rejected"
        )
        return edge_id

    def _upsert_edge(
        self,
        src: int,
        dst: int,
        type_: str,
        statement: str,
        *,
        source: str,
        quotes: list[GraphQuote],
        session_id: str | None,
        extractor_version: str,
        evidence_key: str | None,
        direct: bool,
    ) -> int | None:
        edge_type = canonical_edge_type(type_)
        try:
            statement = self._validate_content(statement, quotes)
        except PermissionError:
            _record_suppression("edge")
            return None
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                return self._upsert_edge_tx(
                    connection,
                    src,
                    dst,
                    edge_type,
                    statement,
                    source=source,
                    quotes=quotes,
                    session_id=session_id,
                    extractor_version=extractor_version,
                    evidence_key=evidence_key,
                    direct=direct,
                )

    def _upsert_edge_tx(
        self,
        connection: sqlite3.Connection,
        src: int,
        dst: int,
        edge_type: str,
        statement: str,
        *,
        source: str,
        quotes: list[GraphQuote],
        session_id: str | None,
        extractor_version: str,
        evidence_key: str | None,
        direct: bool,
    ) -> int | None:
        if self._is_never_store_tx(connection, statement, quotes):
            _record_suppression("edge")
            return None
        signature = self._edge_signature(connection, src, dst, edge_type, statement)
        base_signature = self._edge_base_signature(connection, src, dst, edge_type)
        if self._is_tombstoned(connection, "edge", signature) or self._is_tombstoned(
            connection, "edge", base_signature
        ):
            return None
        now = _utc_now()
        row = connection.execute(
            """
            SELECT * FROM edges
            WHERE src = ? AND dst = ? AND type = ? AND statement_key = ?
            """,
            (src, dst, edge_type, normalize_statement(statement)),
        ).fetchone()
        if row is None:
            status = "confirmed" if direct else "observation"
            cursor = connection.execute(
                """
                INSERT INTO edges (
                    src, dst, type, statement, statement_key, status,
                    source, user_edited, first_seen, last_seen,
                    revalidation_due_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    src,
                    dst,
                    edge_type,
                    statement,
                    normalize_statement(statement),
                    status,
                    source,
                    now,
                    now,
                    (datetime.now(UTC) + timedelta(days=56)).isoformat(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an edge id")
            edge_id = int(cursor.lastrowid)
            self._record_event(
                connection,
                "edge",
                edge_id,
                None,
                status,
                "direct_user_statement" if direct else "observed",
                session_id=session_id,
            )
        else:
            edge_id = int(row["id"])
            status = "confirmed" if direct else str(row["status"])
            source_value = "user-stated" if direct else str(row["source"])
            connection.execute(
                """
                UPDATE edges SET last_seen = ?, status = ?, source = ?,
                    revalidation_due_at = ? WHERE id = ?
                """,
                (
                    now,
                    status,
                    source_value,
                    (datetime.now(UTC) + timedelta(days=56)).isoformat(),
                    edge_id,
                ),
            )
            if direct and row["status"] != "confirmed":
                self._record_event(
                    connection,
                    "edge",
                    edge_id,
                    str(row["status"]),
                    "confirmed",
                    "direct_user_statement",
                    session_id=session_id,
                )
        evidence_items: list[GraphQuote | None] = list(quotes) or [None]
        base_key = evidence_key or uuid4().hex
        for index, quote in enumerate(evidence_items):
            self._insert_evidence(
                connection,
                claim_kind="edge",
                claim_id=edge_id,
                source_type=source,
                session_id=session_id,
                quote=quote,
                extractor_version=extractor_version,
                evidence_key=f"{base_key}:{index}",
            )
        self._refresh_counts(connection, "edge", edge_id)
        return edge_id

    def apply_distillation(
        self,
        *,
        session_id: str,
        extractor_version: str,
        candidates: Sequence[Mapping[str, object]],
        inbox_ids: Sequence[int],
        lease_g: int | None = None,
        on_dropped_edge: Callable[[DroppedEdgeReason], None] | None = None,
    ) -> tuple[str, list[int], list[int]]:
        """Apply one distillation transaction with a bounded mutation outcome.

        A finalizer passes the lease it started with: the transaction applies
        only while the session still carries it, and otherwise raises
        `SessionLeaseRevokedError` having written nothing (C2 LD20).

        Without `on_dropped_edge` an unresolvable or self-referencing edge
        rejects the whole batch. With it, such an edge is skipped and reported,
        unless every candidate is such an edge, which still rejects the batch.
        """
        try:
            result = self._apply_distillation(
                session_id=session_id,
                extractor_version=extractor_version,
                candidates=candidates,
                inbox_ids=inbox_ids,
                lease_g=lease_g,
                on_dropped_edge=on_dropped_edge,
            )
        except (KeyError, PermissionError, ValueError, SessionLeaseRevokedError):
            _record_graph_mutation("distill_apply", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("distill_apply", _graph_error_outcome(error))
            raise
        _record_graph_mutation("distill_apply", "success")
        return result

    def _apply_distillation(
        self,
        *,
        session_id: str,
        extractor_version: str,
        candidates: Sequence[Mapping[str, object]],
        inbox_ids: Sequence[int],
        lease_g: int | None,
        on_dropped_edge: Callable[[DroppedEdgeReason], None] | None,
    ) -> tuple[str, list[int], list[int]]:
        """Atomically apply validated candidates, evidence, and inbox consumption."""
        if not session_id:
            raise ValueError("session_id is required for distillation")
        if not extractor_version or len(extractor_version) > 200:
            raise ValueError("extractor_version must contain 1..200 characters")
        run_id = self._begin_distillation_run(session_id, extractor_version)
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT state, result_json FROM distillation_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if existing is not None and existing["state"] == "succeeded":
                result = json.loads(str(existing["result_json"] or "{}"))
                return (
                    run_id,
                    [int(item) for item in result.get("node_ids", [])],
                    [int(item) for item in result.get("edge_ids", [])],
                )
        try:
            with self._connect() as connection:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    self._require_lease(
                        connection,
                        None if lease_g is None else SessionLease(session_id, lease_g),
                    )
                    locked_run = connection.execute(
                        "SELECT state, result_json FROM distillation_runs WHERE id = ?",
                        (run_id,),
                    ).fetchone()
                    if locked_run is not None and locked_run["state"] == "succeeded":
                        locked_result = json.loads(
                            str(locked_run["result_json"] or "{}")
                        )
                        return (
                            run_id,
                            [int(item) for item in locked_result.get("node_ids", [])],
                            [int(item) for item in locked_result.get("edge_ids", [])],
                        )
                    node_ids: list[int] = []
                    edge_ids: list[int] = []
                    references: dict[str, int] = {}
                    for index, candidate in enumerate(candidates):
                        if candidate["kind"] != "node":
                            continue
                        raw_quotes = candidate.get("quotes", [])
                        quotes = [
                            cast(GraphQuote, q)
                            for q in (
                                cast(Sequence[object], raw_quotes)
                                if isinstance(raw_quotes, Sequence)
                                and not isinstance(raw_quotes, str)
                                else ()
                            )
                            if isinstance(q, Mapping)
                            and str(cast(Mapping[str, object], q).get("text", "")).strip()
                        ]
                        if not quotes:
                            raise ValueError(
                                "inferred node candidate requires at least one verbatim quote"
                            )
                        try:
                            statement = self._validate_content(
                                str(candidate["statement"]), quotes
                            )
                        except PermissionError:
                            _record_suppression("node")
                            continue
                        node_id = self._upsert_node_tx(
                            connection,
                            canonical_node_type(str(candidate["type"])),
                            statement,
                            source="conversation",
                            quotes=quotes,
                            session_id=session_id,
                            never_initiate=bool(candidate.get("never_initiate", False)),
                            extractor_version=extractor_version,
                            evidence_key=f"{run_id}:node:{index}",
                            direct=False,
                        )
                        if node_id is None:
                            continue
                        node_ids.append(node_id)
                        references[normalize_statement(statement)] = node_id
                        for alias in cast(
                            Sequence[Mapping[str, object]], candidate.get("aliases", [])
                        ):
                            alias_text = str(alias["text"]).strip()
                            if not alias_text or self._is_never_store_tx(
                                connection, alias_text
                            ):
                                if alias_text:
                                    _record_suppression("node")
                                continue
                            connection.execute(
                                """
                                INSERT OR IGNORE INTO node_aliases (
                                    node_id, alias, alias_key, language, created_at
                                ) VALUES (?, ?, ?, ?, ?)
                                """,
                                (
                                    node_id,
                                    alias_text,
                                    normalize_statement(alias_text),
                                    str(alias.get("language", "und")),
                                    _utc_now(),
                                ),
                            )
                    endpoint_errors: list[ValueError] = []
                    for index, candidate in enumerate(candidates):
                        if candidate["kind"] != "edge":
                            continue
                        try:
                            src = self._resolve_node_reference(
                                connection, str(candidate["src"]), references
                            )
                            dst = self._resolve_node_reference(
                                connection, str(candidate["dst"]), references
                            )
                        except ValueError as error:
                            if on_dropped_edge is None:
                                raise
                            endpoint_errors.append(error)
                            on_dropped_edge("endpoint_unresolved")
                            continue
                        if src == dst:
                            error = ValueError("edge endpoints must be different")
                            if on_dropped_edge is None:
                                raise error
                            endpoint_errors.append(error)
                            on_dropped_edge("self_loop")
                            continue
                        raw_quotes = candidate.get("quotes", [])
                        quotes = [
                            cast(GraphQuote, q)
                            for q in (
                                cast(Sequence[object], raw_quotes)
                                if isinstance(raw_quotes, Sequence)
                                and not isinstance(raw_quotes, str)
                                else ()
                            )
                            if isinstance(q, Mapping)
                            and str(cast(Mapping[str, object], q).get("text", "")).strip()
                        ]
                        if not quotes:
                            raise ValueError(
                                "inferred edge candidate requires at least one verbatim quote"
                            )
                        try:
                            edge_statement = self._validate_content(
                                str(candidate["statement"]), quotes
                            )
                        except PermissionError:
                            _record_suppression("edge")
                            continue
                        edge_id = self._upsert_edge_tx(
                            connection,
                            src,
                            dst,
                            canonical_edge_type(str(candidate["type"])),
                            edge_statement,
                            source="conversation",
                            quotes=quotes,
                            session_id=session_id,
                            extractor_version=extractor_version,
                            evidence_key=f"{run_id}:edge:{index}",
                            direct=False,
                        )
                        if edge_id is not None:
                            edge_ids.append(edge_id)
                    if endpoint_errors and len(endpoint_errors) == len(candidates):
                        raise endpoint_errors[0]
                    if inbox_ids:
                        placeholders = ",".join("?" for _ in inbox_ids)
                        matching = connection.execute(
                            f"""
                            SELECT count(*) AS count FROM observation_inbox
                            WHERE id IN ({placeholders}) AND session_id = ?
                              AND processed_at IS NULL
                            """,
                            (*inbox_ids, session_id),
                        ).fetchone()
                        if int(matching["count"]) != len(set(inbox_ids)):
                            raise ValueError(
                                "inbox rows must be unprocessed and belong to the session"
                            )
                        connection.execute(
                            f"""
                            UPDATE observation_inbox SET processed_at = ?,
                                distillation_run_id = ?
                            WHERE id IN ({placeholders})
                            """,
                            (_utc_now(), run_id, *inbox_ids),
                        )
                    result = json.dumps(
                        {"node_ids": node_ids, "edge_ids": edge_ids},
                        separators=(",", ":"),
                    )
                    connection.execute(
                        """
                        UPDATE distillation_runs SET state = 'succeeded',
                            finished_at = ?, error = NULL, result_json = ?
                        WHERE id = ?
                        """,
                        (_utc_now(), result, run_id),
                    )
                    from therapy.memory.store import record_session_artifact_state_tx

                    record_session_artifact_state_tx(
                        connection,
                        session_id,
                        "distill",
                        "pending_graduation",
                        extractor_version=extractor_version,
                    )
            return run_id, node_ids, edge_ids
        except SessionLeaseRevokedError:
            # Not a failed run: the run is the new lease holder's to finish.
            raise
        except Exception as error:
            with self._connect() as connection:
                with connection:
                    connection.execute(
                        """
                        UPDATE distillation_runs SET state = 'failed',
                            finished_at = ?, error = ? WHERE id = ?
                        """,
                        (
                            _utc_now(),
                            f"{type(error).__name__}: {error}"[:1_000],
                            run_id,
                        ),
                    )
            raise

    def _begin_distillation_run(self, session_id: str, extractor_version: str) -> str:
        with self._connect() as connection:
            with connection:
                row = connection.execute(
                    """
                    SELECT id, state FROM distillation_runs
                    WHERE session_id = ? AND extractor_version = ?
                    """,
                    (session_id, extractor_version),
                ).fetchone()
                if row is not None:
                    run_id = str(row["id"])
                    if row["state"] == "succeeded":
                        return run_id
                    if row["state"] == "running":
                        return run_id
                    connection.execute(
                        """
                        UPDATE distillation_runs SET state = 'running',
                            attempt_count = attempt_count + 1, started_at = ?,
                            finished_at = NULL, error = NULL
                        WHERE id = ?
                        """,
                        (_utc_now(), run_id),
                    )
                    return run_id
                run_id = uuid4().hex
                connection.execute(
                    """
                    INSERT INTO distillation_runs (
                        id, session_id, extractor_version, state, started_at
                    ) VALUES (?, ?, ?, 'running', ?)
                    """,
                    (run_id, session_id, extractor_version, _utc_now()),
                )
                return run_id

    def start_distillation_run(self, session_id: str, extractor_version: str) -> str:
        """Start/retry idempotent run before invoking external extraction."""
        if not session_id or not extractor_version:
            raise ValueError("session_id and extractor_version are required")
        return self._begin_distillation_run(session_id, extractor_version)

    def distillation_run(self, run_id: str) -> dict[str, object] | None:
        """Return one run record for idempotent finalization."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM distillation_runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        if result.get("result_json"):
            result["result"] = json.loads(str(result["result_json"]))
        return result

    def fail_distillation_run(self, run_id: str, error: BaseException) -> None:
        """Persist bounded actionable failure without consuming source inbox rows."""
        with self._connect() as connection:
            with connection:
                connection.execute(
                    """
                    UPDATE distillation_runs SET state = 'failed', finished_at = ?,
                        error = ? WHERE id = ? AND state != 'succeeded'
                    """,
                    (_utc_now(), f"{type(error).__name__}: {error}"[:1_000], run_id),
                )

    @staticmethod
    def _resolve_node_reference(
        connection: sqlite3.Connection,
        reference: str,
        batch: Mapping[str, int],
    ) -> int:
        key = normalize_statement(reference)
        if key in batch:
            return batch[key]
        matches = connection.execute(
            """
            SELECT DISTINCT node_id FROM node_aliases WHERE alias_key = ?
            UNION
            SELECT id FROM nodes WHERE statement_key = ?
            """,
            (key, key),
        ).fetchall()
        if len(matches) != 1:
            raise ValueError(
                f"edge endpoint reference is unresolved or ambiguous: {reference!r}"
            )
        return int(matches[0]["node_id"])

    # ------------------------------------------------------------------
    # Reads, edits, deletes
    # ------------------------------------------------------------------

    def evidence(self, claim_kind: ClaimKind, claim_id: int) -> list[ClaimEvidence]:
        """Return complete provenance for one claim."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM claim_evidence
                WHERE claim_kind = ? AND claim_id = ?
                ORDER BY observed_at, id
                """,
                (claim_kind, claim_id),
            ).fetchall()
        return [cast(ClaimEvidence, dict(row)) for row in rows]

    def _shape_node(
        self,
        row: sqlite3.Row,
        *,
        evidence_items: list[ClaimEvidence] | None = None,
    ) -> GraphNode:
        node = dict(row)
        evidence = (
            self.evidence("node", int(row["id"]))
            if evidence_items is None
            else evidence_items
        )
        node["quotes"] = [
            cast(
                GraphQuote,
                {
                    "text": item["quote_text"],
                    "language": item["language"] or "und",
                    **(
                        {"session_id": item["source_session_id"]}
                        if item["source_session_id"] is not None
                        else {}
                    ),
                    **(
                        {"turn_id": item["source_turn_id"]}
                        if item["source_turn_id"] is not None
                        else {}
                    ),
                    "observed_at": item["observed_at"],
                },
            )
            for item in evidence
            if item["quote_text"] is not None and item["source_state"] == "active"
        ]
        node["sessions"] = sorted(
            {
                item["source_session_id"]
                for item in evidence
                if item["source_session_id"] is not None
            }
        )
        node["never_initiate"] = bool(node["never_initiate"])
        node["user_edited"] = bool(node["user_edited"])
        return cast(GraphNode, node)

    def _shape_edge(
        self,
        row: sqlite3.Row,
        *,
        evidence_items: list[ClaimEvidence] | None = None,
    ) -> GraphEdge:
        edge = dict(row)
        evidence = (
            self.evidence("edge", int(row["id"]))
            if evidence_items is None
            else evidence_items
        )
        edge["quotes"] = [
            cast(
                GraphQuote,
                {
                    "text": item["quote_text"],
                    "language": item["language"] or "und",
                    **(
                        {"session_id": item["source_session_id"]}
                        if item["source_session_id"] is not None
                        else {}
                    ),
                    **(
                        {"turn_id": item["source_turn_id"]}
                        if item["source_turn_id"] is not None
                        else {}
                    ),
                    "observed_at": item["observed_at"],
                },
            )
            for item in evidence
            if item["quote_text"] is not None and item["source_state"] == "active"
        ]
        edge["sessions"] = sorted(
            {
                item["source_session_id"]
                for item in evidence
                if item["source_session_id"] is not None
            }
        )
        edge["user_edited"] = bool(edge["user_edited"])
        return cast(GraphEdge, edge)

    def _bulk_evidence(
        self,
        connection: sqlite3.Connection,
        claim_kind: ClaimKind,
        claim_ids: Sequence[int],
    ) -> dict[int, list[ClaimEvidence]]:
        grouped: dict[int, list[ClaimEvidence]] = {cid: [] for cid in claim_ids}
        if not claim_ids:
            return grouped
        chunk_size = 500
        for start in range(0, len(claim_ids), chunk_size):
            chunk = claim_ids[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = connection.execute(
                f"""
                SELECT * FROM claim_evidence
                WHERE claim_kind = ? AND claim_id IN ({placeholders})
                ORDER BY observed_at, id
                """,
                (claim_kind, *chunk),
            ).fetchall()
            for row in rows:
                grouped[int(row["claim_id"])].append(cast(ClaimEvidence, dict(row)))
        return grouped

    def get_node(self, node_id: int) -> GraphNode | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()
        return self._shape_node(row) if row is not None else None

    def get_edge(self, edge_id: int) -> GraphEdge | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM edges WHERE id = ?", (edge_id,)
            ).fetchone()
        return self._shape_edge(row) if row is not None else None

    def nodes(
        self,
        *,
        type_: str | None = None,
        status: str | None = None,
        include_evidence: bool = True,
    ) -> list[GraphNode]:
        """Return graph nodes with canonical registry/status filters."""
        self.revalidate_stale()
        query = "SELECT * FROM nodes"
        clauses: list[str] = []
        params: list[object] = []
        if type_ is not None:
            clauses.append("type = ?")
            params.append(canonical_node_type(type_))
        if status is not None:
            mapped_status = "proposed" if status == "pattern" else status
            if mapped_status not in CLAIM_STATUSES:
                raise ValueError(f"Unknown claim status: {status!r}")
            clauses.append("status = ?")
            params.append(mapped_status)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        with self._connect() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
            if include_evidence:
                evidence_by_id = self._bulk_evidence(
                    connection, "node", [int(row["id"]) for row in rows]
                )
            else:
                evidence_by_id = {}
        return [
            self._shape_node(
                row,
                evidence_items=(
                    evidence_by_id.get(int(row["id"]), []) if include_evidence else []
                ),
            )
            for row in rows
        ]

    def edges(
        self,
        *,
        type_: str | None = None,
        status: str | None = None,
        include_evidence: bool = True,
    ) -> list[GraphEdge]:
        """Return graph edges with canonical registry/status filters."""
        self.revalidate_stale()
        query = "SELECT * FROM edges"
        clauses: list[str] = []
        params: list[object] = []
        if type_ is not None:
            clauses.append("type = ?")
            params.append(canonical_edge_type(type_))
        if status is not None:
            mapped_status = "proposed" if status == "pattern" else status
            if mapped_status not in CLAIM_STATUSES:
                raise ValueError(f"Unknown claim status: {status!r}")
            clauses.append("status = ?")
            params.append(mapped_status)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        with self._connect() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
            if include_evidence:
                evidence_by_id = self._bulk_evidence(
                    connection, "edge", [int(row["id"]) for row in rows]
                )
            else:
                evidence_by_id = {}
        return [
            self._shape_edge(
                row,
                evidence_items=(
                    evidence_by_id.get(int(row["id"]), []) if include_evidence else []
                ),
            )
            for row in rows
        ]

    def edit_node(
        self,
        node_id: int,
        *,
        statement: str | None = None,
        never_initiate: bool | None = None,
    ) -> bool:
        """Apply an owner edit and record its bounded mutation outcome."""
        try:
            changed = self._edit_node(
                node_id,
                statement=statement,
                never_initiate=never_initiate,
            )
        except (PermissionError, ValueError, sqlite3.IntegrityError):
            _record_graph_mutation("edit", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("edit", _graph_error_outcome(error))
            raise
        _record_graph_mutation("edit", "success" if changed else "rejected")
        return changed

    def _edit_node(
        self,
        node_id: int,
        *,
        statement: str | None = None,
        never_initiate: bool | None = None,
    ) -> bool:
        """Apply authoritative owner edit, tombstoning prior identity."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM nodes WHERE id = ?", (node_id,)
                ).fetchone()
                if row is None:
                    return False
                new_statement = str(row["statement"])
                if statement is not None:
                    try:
                        new_statement = self._validate_content(statement, [])
                    except PermissionError:
                        _record_suppression("node")
                        return False
                    if self._is_never_store_tx(connection, new_statement):
                        _record_suppression("node")
                        return False
                    new_key = normalize_statement(new_statement)
                    conflict = connection.execute(
                        "SELECT id FROM nodes WHERE type = ? AND statement_key = ? AND id != ?",
                        (row["type"], new_key, node_id),
                    ).fetchone()
                    if conflict is not None:
                        raise sqlite3.IntegrityError(
                            "edited statement conflicts with existing node"
                        )
                    self._tombstone(
                        connection,
                        "node",
                        self._node_signature(str(row["type"]), str(row["statement"])),
                    )
                now = _utc_now()
                next_never_initiate = int(
                    bool(row["never_initiate"])
                    if never_initiate is None
                    else never_initiate
                )
                if statement is None:
                    # Privacy-only toggle: preserve existing claim status/source/user_edited
                    # so toggling never_initiate never promotes an unconfirmed observation.
                    connection.execute(
                        "UPDATE nodes SET never_initiate = ? WHERE id = ?",
                        (next_never_initiate, node_id),
                    )
                    self._record_event(
                        connection,
                        "node",
                        node_id,
                        str(row["status"]),
                        str(row["status"]),
                        "owner_edit",
                        details={"never_initiate": bool(next_never_initiate)},
                    )
                    from therapy.database import bump_owner_memory_revision

                    bump_owner_memory_revision(connection)
                    return True
                connection.execute(
                    """
                    UPDATE nodes SET statement = ?, statement_key = ?,
                        never_initiate = ?, user_edited = 1, status = 'confirmed',
                        source = 'user-stated', last_seen = ?,
                        revalidation_due_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_statement,
                        normalize_statement(new_statement),
                        next_never_initiate,
                        now,
                        self._revalidation_due(str(row["type"]), now),
                        node_id,
                    ),
                )
                self._insert_evidence(
                    connection,
                    claim_kind="node",
                    claim_id=node_id,
                    source_type="user-stated",
                    session_id=None,
                    quote=None,
                    extractor_version="owner-edit-v1",
                    evidence_key=f"owner-edit:{now}",
                )
                self._refresh_counts(connection, "node", node_id)
                self._record_event(
                    connection,
                    "node",
                    node_id,
                    str(row["status"]),
                    "confirmed",
                    "owner_edit",
                )
                from therapy.database import bump_owner_memory_revision

                bump_owner_memory_revision(connection)
        return True

    def edit_edge(self, edge_id: int, *, statement: str) -> bool:
        """Apply an owner edge edit and record its bounded mutation outcome."""
        try:
            changed = self._edit_edge(edge_id, statement=statement)
        except (PermissionError, ValueError, sqlite3.IntegrityError):
            _record_graph_mutation("edit", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("edit", _graph_error_outcome(error))
            raise
        _record_graph_mutation("edit", "success" if changed else "rejected")
        return changed

    def _edit_edge(self, edge_id: int, *, statement: str) -> bool:
        """Apply authoritative owner edit to an edge claim."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    new_statement = self._validate_content(statement, [])
                except PermissionError:
                    _record_suppression("edge")
                    return False
                if self._is_never_store_tx(connection, new_statement):
                    _record_suppression("edge")
                    return False
                row = connection.execute(
                    "SELECT * FROM edges WHERE id = ?", (edge_id,)
                ).fetchone()
                if row is None:
                    return False
                self._tombstone(
                    connection,
                    "edge",
                    self._edge_signature(
                        connection,
                        int(row["src"]),
                        int(row["dst"]),
                        str(row["type"]),
                        str(row["statement"]),
                    ),
                )
                now = _utc_now()
                connection.execute(
                    """
                    UPDATE edges SET statement = ?, statement_key = ?,
                        user_edited = 1, status = 'confirmed',
                        source = 'user-stated', last_seen = ? WHERE id = ?
                    """,
                    (new_statement, normalize_statement(new_statement), now, edge_id),
                )
                self._insert_evidence(
                    connection,
                    claim_kind="edge",
                    claim_id=edge_id,
                    source_type="user-stated",
                    session_id=None,
                    quote=None,
                    extractor_version="owner-edit-v1",
                    evidence_key=f"owner-edit:{now}",
                )
                self._refresh_counts(connection, "edge", edge_id)
                self._record_event(
                    connection,
                    "edge",
                    edge_id,
                    str(row["status"]),
                    "confirmed",
                    "owner_edit",
                )
                from therapy.database import bump_owner_memory_revision

                bump_owner_memory_revision(connection)
        return True

    def delete_edge(self, edge_id: int) -> bool:
        """Delete an edge and record its bounded mutation outcome."""
        try:
            changed = self._delete_edge(edge_id)
        except Exception as error:
            _record_graph_mutation("delete", _graph_error_outcome(error))
            raise
        _record_graph_mutation("delete", "success" if changed else "rejected")
        return changed

    def _delete_edge(self, edge_id: int) -> bool:
        """Delete edge and write endpoint-stable keyed tombstone."""
        with self._connect() as connection:
            with connection:
                if connection.execute(
                    "SELECT 1 FROM edges WHERE id = ?", (edge_id,)
                ).fetchone() is None:
                    return False
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM edges WHERE id = ?", (edge_id,)
                ).fetchone()
                if row is None:
                    return False
                self._tombstone(
                    connection,
                    "edge",
                    self._edge_signature(
                        connection,
                        int(row["src"]),
                        int(row["dst"]),
                        str(row["type"]),
                        str(row["statement"]),
                    ),
                )
                self._tombstone(
                    connection,
                    "edge",
                    self._edge_base_signature(
                        connection,
                        int(row["src"]),
                        int(row["dst"]),
                        str(row["type"]),
                    ),
                )
                connection.execute(
                    "DELETE FROM claim_evidence WHERE claim_kind = 'edge' AND claim_id = ?",
                    (edge_id,),
                )
                connection.execute(
                    "DELETE FROM pending_insights "
                    "WHERE claim_kind = 'edge' AND claim_id = ?",
                    (edge_id,),
                )
                connection.execute(
                    "DELETE FROM lifecycle_events "
                    "WHERE claim_kind = 'edge' AND claim_id = ?",
                    (edge_id,),
                )
                connection.execute("DELETE FROM edges WHERE id = ?", (edge_id,))
                from therapy.database import bump_owner_memory_revision

                bump_owner_memory_revision(connection)
        return True

    def delete_node(self, node_id: int) -> bool:
        """Delete a node and record its bounded mutation outcome."""
        try:
            changed = self._delete_node(node_id)
        except Exception as error:
            _record_graph_mutation("delete", _graph_error_outcome(error))
            raise
        _record_graph_mutation("delete", "success" if changed else "rejected")
        return changed

    def _delete_node(self, node_id: int) -> bool:
        """Delete node/incident edges and write privacy-safe tombstones."""
        with self._connect() as connection:
            with connection:
                row = connection.execute(
                    "SELECT * FROM nodes WHERE id = ?", (node_id,)
                ).fetchone()
                if row is None:
                    return False
                incident = connection.execute(
                    "SELECT * FROM edges WHERE src = ? OR dst = ?", (node_id, node_id)
                ).fetchall()
                for edge in incident:
                    self._tombstone(
                        connection,
                        "edge",
                        self._edge_signature(
                            connection,
                            int(edge["src"]),
                            int(edge["dst"]),
                            str(edge["type"]),
                            str(edge["statement"]),
                        ),
                    )
                    self._tombstone(
                        connection,
                        "edge",
                        self._edge_base_signature(
                            connection,
                            int(edge["src"]),
                            int(edge["dst"]),
                            str(edge["type"]),
                        ),
                    )
                    connection.execute(
                        "DELETE FROM claim_evidence "
                        "WHERE claim_kind = 'edge' AND claim_id = ?",
                        (edge["id"],),
                    )
                    connection.execute(
                        "DELETE FROM pending_insights "
                        "WHERE claim_kind = 'edge' AND claim_id = ?",
                        (edge["id"],),
                    )
                    connection.execute(
                        "DELETE FROM lifecycle_events "
                        "WHERE claim_kind = 'edge' AND claim_id = ?",
                        (edge["id"],),
                    )
                self._tombstone(
                    connection,
                    "node",
                    self._node_signature(str(row["type"]), str(row["statement"])),
                )
                connection.execute(
                    "DELETE FROM claim_evidence WHERE claim_kind = 'node' AND claim_id = ?",
                    (node_id,),
                )
                connection.execute(
                    "DELETE FROM pending_insights "
                    "WHERE claim_kind = 'node' AND claim_id = ?",
                    (node_id,),
                )
                connection.execute(
                    "DELETE FROM lifecycle_events "
                    "WHERE claim_kind = 'node' AND claim_id = ?",
                    (node_id,),
                )
                connection.execute(
                    "DELETE FROM semantic_embeddings "
                    "WHERE entity_kind = 'node' AND entity_id = ?",
                    (str(node_id),),
                )
                connection.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
                from therapy.database import bump_owner_memory_revision

                bump_owner_memory_revision(connection)
        return True

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _record_event(
        self,
        connection: sqlite3.Connection,
        claim_kind: ClaimKind,
        claim_id: int,
        from_status: str | None,
        to_status: str,
        event_type: str,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> int:
        cursor = connection.execute(
            """
            INSERT INTO lifecycle_events (
                claim_kind, claim_id, from_status, to_status, event_type,
                session_id, delivery_id, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                claim_kind,
                claim_id,
                from_status,
                to_status,
                event_type,
                session_id,
                delivery_id,
                json.dumps(details or {}, ensure_ascii=False, sort_keys=True),
                _utc_now(),
            ),
        )
        if cursor.lastrowid is None:
            raise RuntimeError("SQLite did not return lifecycle event id")
        return int(cursor.lastrowid)

    @staticmethod
    def is_eligible(claim: Mapping[str, object]) -> bool:
        """Check mechanical floor using currently auditable evidence only."""
        occurrences = claim.get("n_auditable_occurrences", 0)
        sessions = claim.get("n_auditable_sessions", 0)
        if (
            isinstance(occurrences, bool)
            or not isinstance(occurrences, int)
            or isinstance(sessions, bool)
            or not isinstance(sessions, int)
        ):
            return False
        return (
            occurrences >= GRADUATION_MIN_OCCURRENCES
            and sessions >= GRADUATION_MIN_SESSIONS
        )

    @staticmethod
    def _require_lease(
        connection: sqlite3.Connection, lease: SessionLease | None
    ) -> None:
        """Refuse a finalizer's write once its lease is gone (C2 LD20).

        Called inside the write transaction, after `BEGIN IMMEDIATE`: a commit
        can then neither land between this check and the write nor be missed.
        None is a caller that is not a finalizer.
        """
        if lease is not None and (
            connection.execute(
                "SELECT 1 FROM sessions WHERE id = ? AND lease_g = ?",
                (lease.session_id, lease.lease_g),
            ).fetchone()
            is None
        ):
            raise SessionLeaseRevokedError("lease revoked")

    def observation_claims_with_evidence(
        self,
    ) -> list[tuple[ClaimKind, GraphNode | GraphEdge, list[str]]]:
        """Read observation claims and their active evidence IDs from one snapshot."""
        self.revalidate_stale()
        results: list[tuple[ClaimKind, GraphNode | GraphEdge, list[str]]] = []
        with self._connect() as connection:
            connection.execute("BEGIN")
            try:
                node_rows = connection.execute(
                    "SELECT * FROM nodes WHERE status = 'observation' ORDER BY id"
                ).fetchall()
                node_evidence = self._bulk_evidence(
                    connection, "node", [int(row["id"]) for row in node_rows]
                )
                for row in node_rows:
                    nid = int(row["id"])
                    items = node_evidence.get(nid, [])
                    active_ids = sorted(
                        str(item["id"])
                        for item in items
                        if item.get("source_state") == "active"
                    )
                    results.append(
                        ("node", self._shape_node(row, evidence_items=items), active_ids)
                    )
                edge_rows = connection.execute(
                    "SELECT * FROM edges WHERE status = 'observation' ORDER BY id"
                ).fetchall()
                edge_evidence = self._bulk_evidence(
                    connection, "edge", [int(row["id"]) for row in edge_rows]
                )
                for row in edge_rows:
                    eid = int(row["id"])
                    items = edge_evidence.get(eid, [])
                    active_ids = sorted(
                        str(item["id"])
                        for item in items
                        if item.get("source_state") == "active"
                    )
                    results.append(
                        ("edge", self._shape_edge(row, evidence_items=items), active_ids)
                    )
            finally:
                connection.rollback()
        return results

    def _propose(
        self,
        claim_kind: ClaimKind,
        claim_id: int,
        lease: SessionLease | None,
        *,
        expected_evidence_ids: Sequence[str] | None = None,
    ) -> bool:
        table = "nodes" if claim_kind == "node" else "edges"
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                self._require_lease(connection, lease)
                row = connection.execute(
                    f"SELECT * FROM {table} WHERE id = ?", (claim_id,)
                ).fetchone()
                if row is None or row["status"] not in {
                    "observation",
                    "rejected",
                    "needs_revalidation",
                }:
                    return False
                if expected_evidence_ids is not None:
                    current_ids = self._active_evidence_ids_tx(
                        connection, claim_kind, claim_id
                    )
                    if current_ids != sorted(str(item) for item in expected_evidence_ids):
                        return False
                claim = dict(row)
                if not self.is_eligible(claim):
                    return False
                if row["status"] == "rejected":
                    event = connection.execute(
                        """
                        SELECT details_json FROM lifecycle_events
                        WHERE claim_kind = ? AND claim_id = ?
                          AND event_type = 'user_rejected'
                        ORDER BY id DESC LIMIT 1
                        """,
                        (claim_kind, claim_id),
                    ).fetchone()
                    if event is not None:
                        details = json.loads(str(event["details_json"]))
                        if int(details.get("evidence_count", -1)) == int(
                            row["n_auditable_occurrences"]
                        ):
                            return False
                connection.execute(
                    f"UPDATE {table} SET status = 'proposed' WHERE id = ?", (claim_id,)
                )
                self._record_event(
                    connection,
                    claim_kind,
                    claim_id,
                    str(row["status"]),
                    "proposed",
                    "longitudinal_judgment",
                    details={
                        "evidence_count": int(row["n_auditable_occurrences"]),
                        "session_count": int(row["n_auditable_sessions"]),
                    },
                )
        return True

    def active_evidence_ids(
        self, claim_kind: ClaimKind, claim_id: int
    ) -> list[str]:
        """Return sorted active auditable evidence IDs for one claim."""
        with self._connect() as connection:
            return self._active_evidence_ids_tx(connection, claim_kind, claim_id)

    @staticmethod
    def _active_evidence_ids_tx(
        connection: sqlite3.Connection, claim_kind: ClaimKind, claim_id: int
    ) -> list[str]:
        rows = connection.execute(
            """
            SELECT id FROM claim_evidence
            WHERE claim_kind = ? AND claim_id = ? AND source_state = 'active'
            ORDER BY id
            """,
            (claim_kind, claim_id),
        ).fetchall()
        return [str(row["id"]) for row in rows]

    def judgment_needed(self, claim_kind: ClaimKind, claim_id: int) -> bool:
        """Return false when unchanged evidence already failed proposal judgment."""
        table = "nodes" if claim_kind == "node" else "edges"
        with self._connect() as connection:
            claim = connection.execute(
                f"SELECT n_auditable_occurrences FROM {table} WHERE id = ?",
                (claim_id,),
            ).fetchone()
            if claim is None:
                return False
            current_ids = self._active_evidence_ids_tx(connection, claim_kind, claim_id)
            event = connection.execute(
                """
                SELECT details_json FROM lifecycle_events
                WHERE claim_kind = ? AND claim_id = ?
                  AND event_type = 'judgment_deferred'
                ORDER BY id DESC LIMIT 1
                """,
                (claim_kind, claim_id),
            ).fetchone()
        if event is None:
            return True
        details = json.loads(str(event["details_json"]))
        if int(details.get("evidence_count", -1)) != int(
            claim["n_auditable_occurrences"]
        ):
            return True
        if "evidence_ids" in details:
            recorded_ids = [str(item) for item in details["evidence_ids"]]
            return recorded_ids != current_ids
        return False

    def mark_distillation_graduated(
        self,
        session_id: str,
        *,
        extractor_version: str = "",
        lease: SessionLease | None = None,
    ) -> None:
        """Record that longitudinal graduation completed for this session's distillation."""
        from therapy.memory.store import record_session_artifact_state_tx

        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                self._require_lease(connection, lease)
                record_session_artifact_state_tx(
                    connection,
                    session_id,
                    "distill",
                    "succeeded",
                    extractor_version=extractor_version,
                )

    def defer_proposal(
        self,
        claim_kind: ClaimKind,
        claim_id: int,
        *,
        lease: SessionLease | None = None,
        evidence_count: int | None = None,
        session_count: int | None = None,
        evidence_ids: Sequence[str] | None = None,
        expected_evidence_ids: Sequence[str] | None = None,
    ) -> bool:
        """Durably record negative longitudinal judgment for the observed evidence snapshot."""
        table = "nodes" if claim_kind == "node" else "edges"
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                self._require_lease(connection, lease)
                row = connection.execute(
                    f"SELECT * FROM {table} WHERE id = ?", (claim_id,)
                ).fetchone()
                if row is None or row["status"] != "observation":
                    return False
                current_ids = self._active_evidence_ids_tx(
                    connection, claim_kind, claim_id
                )
                if expected_evidence_ids is not None and current_ids != sorted(
                    str(item) for item in expected_evidence_ids
                ):
                    return False
                recorded_evidence = (
                    int(row["n_auditable_occurrences"])
                    if evidence_count is None
                    else int(evidence_count)
                )
                recorded_sessions = (
                    int(row["n_auditable_sessions"])
                    if session_count is None
                    else int(session_count)
                )
                recorded_ids = (
                    current_ids
                    if evidence_ids is None
                    else sorted(str(item) for item in evidence_ids)
                )
                self._record_event(
                    connection,
                    claim_kind,
                    claim_id,
                    "observation",
                    "observation",
                    "judgment_deferred",
                    details={
                        "evidence_count": recorded_evidence,
                        "session_count": recorded_sessions,
                        "evidence_ids": recorded_ids,
                    },
                )
        return True

    def propose(
        self,
        node_id: int,
        *,
        lease: SessionLease | None = None,
        expected_evidence_ids: Sequence[str] | None = None,
    ) -> bool:
        """Compatibility alias for evidence-gated node proposal."""
        return self._propose(
            "node", node_id, lease, expected_evidence_ids=expected_evidence_ids
        )

    def propose_edge(
        self,
        edge_id: int,
        *,
        lease: SessionLease | None = None,
        expected_evidence_ids: Sequence[str] | None = None,
    ) -> bool:
        """Propose eligible edge after explicit longitudinal judgment."""
        return self._propose(
            "edge", edge_id, lease, expected_evidence_ids=expected_evidence_ids
        )

    def resolve_claim_tx(
        self,
        connection: sqlite3.Connection,
        claim_kind: ClaimKind,
        claim_id: int,
        target: Literal["confirmed", "rejected"],
        *,
        session_id: str | None,
        delivery_id: str | None,
        require_proposed: bool = False,
    ) -> bool:
        """Resolve one claim + validation evidence inside a caller-owned transaction."""
        table = "nodes" if claim_kind == "node" else "edges"
        row = connection.execute(
            f"SELECT * FROM {table} WHERE id = ?", (claim_id,)
        ).fetchone()
        allowed_from = (
            {"proposed"}
            if require_proposed
            else (
                {"proposed", "needs_revalidation"}
                if target == "confirmed"
                else {"proposed"}
            )
        )
        if row is None or str(row["status"]) not in allowed_from:
            return False
        if claim_kind == "edge" and target == "confirmed":
            src = connection.execute(
                "SELECT status FROM nodes WHERE id = ?", (int(row["src"]),)
            ).fetchone()
            dst = connection.execute(
                "SELECT status FROM nodes WHERE id = ?", (int(row["dst"]),)
            ).fetchone()
            disallowed = (
                {"rejected", "superseded", "needs_revalidation"}
                if require_proposed or str(row["status"]) == "proposed"
                else {"rejected", "superseded"}
            )
            if (
                src is None
                or dst is None
                or str(src["status"]) in disallowed
                or str(dst["status"]) in disallowed
            ):
                return False
        previous_status = str(row["status"])
        now = _utc_now()
        if target == "confirmed":
            due = (
                self._revalidation_due(str(row["type"]), now)
                if claim_kind == "node"
                else (_parse_timestamp(now) + timedelta(days=56)).isoformat()
            )
            connection.execute(
                f"UPDATE {table} SET status = ?, last_seen = ?, revalidation_due_at = ? WHERE id = ?",
                (target, now, due, claim_id),
            )
        else:
            connection.execute(
                f"UPDATE {table} SET status = ?, last_seen = ? WHERE id = ?",
                (target, now, claim_id),
            )
        event_id = self._record_event(
            connection,
            claim_kind,
            claim_id,
            previous_status,
            target,
            "user_confirmed" if target == "confirmed" else "user_rejected",
            session_id=session_id,
            delivery_id=delivery_id,
            details={
                "evidence_count": int(row["n_auditable_occurrences"]),
                "session_count": int(row["n_auditable_sessions"]),
            },
        )
        if target == "confirmed":
            connection.execute(
                """
                INSERT INTO claim_evidence (
                    id, claim_kind, claim_id, source_type,
                    source_session_id, observed_at, source_state,
                    extractor_version, validation_event_id, evidence_key
                ) VALUES (?, ?, ?, 'user-stated', ?, ?, 'active',
                          'conversational-validation-v1', ?, ?)
                """,
                (
                    uuid4().hex,
                    claim_kind,
                    claim_id,
                    session_id,
                    _utc_now(),
                    event_id,
                    f"validation:{event_id}",
                ),
            )
            self._refresh_counts(connection, claim_kind, claim_id)
        from therapy.database import bump_owner_memory_revision

        bump_owner_memory_revision(connection)
        return True

    def _resolve(
        self,
        claim_kind: ClaimKind,
        claim_id: int,
        target: Literal["confirmed", "rejected"],
        *,
        session_id: str | None,
        delivery_id: str | None,
    ) -> bool:
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                return self.resolve_claim_tx(
                    connection,
                    claim_kind,
                    claim_id,
                    target,
                    session_id=session_id,
                    delivery_id=delivery_id,
                )

    def confirm_node(
        self,
        node_id: int,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
    ) -> bool:
        """Confirm only the proposed node explicitly raised to owner."""
        return self._resolve(
            "node", node_id, "confirmed", session_id=session_id, delivery_id=delivery_id
        )

    def reject_node(
        self,
        node_id: int,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
    ) -> bool:
        """Durably reject proposed node at current evidence snapshot."""
        return self._resolve(
            "node", node_id, "rejected", session_id=session_id, delivery_id=delivery_id
        )

    def confirm_edge(
        self,
        edge_id: int,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
    ) -> bool:
        """Confirm only the proposed edge explicitly raised to owner."""
        return self._resolve(
            "edge", edge_id, "confirmed", session_id=session_id, delivery_id=delivery_id
        )

    def reject_edge(
        self,
        edge_id: int,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
    ) -> bool:
        """Durably reject proposed edge at current evidence snapshot."""
        return self._resolve(
            "edge", edge_id, "rejected", session_id=session_id, delivery_id=delivery_id
        )

    def pending_insights(self) -> list[GraphNode]:
        """Return node proposals awaiting owner response."""
        return self.nodes(status="proposed")

    def pending_edge_insights(self) -> list[GraphEdge]:
        """Return edge proposals awaiting owner response."""
        return self.edges(status="proposed")

    def lifecycle_events(
        self,
        claim_kind: ClaimKind | None = None,
        claim_id: int | None = None,
        *,
        event_type: str | None = None,
        unsynced_proposals: bool = False,
    ) -> list[dict[str, object]]:
        """Return auditable claim transition history."""
        query = "SELECT * FROM lifecycle_events"
        clauses: list[str] = []
        params: list[object] = []
        if claim_kind is not None:
            clauses.append("claim_kind = ?")
            params.append(claim_kind)
        if claim_id is not None:
            clauses.append("claim_id = ?")
            params.append(claim_id)
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        if unsynced_proposals:
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM pending_insights AS pi "
                "WHERE pi.proposal_event_id = lifecycle_events.id)"
            )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        with self._connect() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        result: list[dict[str, object]] = []
        for row in rows:
            item = dict(row)
            item["details"] = json.loads(str(item.pop("details_json")))
            result.append(item)
        return result

    def revalidate_stale(self, now: datetime | None = None) -> int:
        """Revalidate stale claims and record only actual mutation work."""
        try:
            changed = self._revalidate_stale(now)
        except Exception as error:
            _record_graph_mutation("revalidate", _graph_error_outcome(error))
            raise
        if changed:
            _record_graph_mutation("revalidate", "success")
        return changed

    def _revalidate_stale(self, now: datetime | None = None) -> int:
        """Flag decayed thread/pattern/strategy and edge claims for review."""
        current = now or datetime.now(UTC)
        changed = 0
        with self._connect() as connection:
            with connection:
                for table, kind in (("nodes", "node"), ("edges", "edge")):
                    rows = connection.execute(
                        f"""
                        SELECT id, status FROM {table}
                        WHERE revalidation_due_at IS NOT NULL
                          AND revalidation_due_at <= ?
                          AND status IN ('observation','proposed','confirmed')
                        """,
                        (current.isoformat(),),
                    ).fetchall()
                    for row in rows:
                        connection.execute(
                            f"UPDATE {table} SET status = 'needs_revalidation' WHERE id = ?",
                            (row["id"],),
                        )
                        self._record_event(
                            connection,
                            cast(ClaimKind, kind),
                            int(row["id"]),
                            str(row["status"]),
                            "needs_revalidation",
                            "decay",
                        )
                        changed += 1
                if changed > 0:
                    from therapy.database import bump_owner_memory_revision

                    bump_owner_memory_revision(connection)
        return changed

    # ------------------------------------------------------------------
    # Session deletion and source availability
    # ------------------------------------------------------------------

    def delete_session_evidence(
        self, session_id: str, *, remove_derived: bool = False
    ) -> dict[str, int]:
        """Sanitize or remove knowledge provenance before transcript deletion."""
        now = _utc_now()
        affected: set[tuple[ClaimKind, int]] = set()
        with self._connect() as connection:
            with connection:
                rows = connection.execute(
                    """
                    SELECT id, claim_kind, claim_id FROM claim_evidence
                    WHERE source_session_id = ?
                    """,
                    (session_id,),
                ).fetchall()
                for row in rows:
                    affected.add(
                        (cast(ClaimKind, row["claim_kind"]), int(row["claim_id"]))
                    )
                    if remove_derived:
                        connection.execute(
                            "DELETE FROM claim_evidence WHERE id = ?", (row["id"],)
                        )
                    else:
                        connection.execute(
                            """
                            UPDATE claim_evidence SET quote_text = NULL,
                                source_state = 'deleted', source_deleted_at = ?,
                                source_marker = ? WHERE id = ?
                            """,
                            (
                                now,
                                self.digest(f"deleted-source:{session_id}:{row['id']}"),
                                row["id"],
                            ),
                        )
                removed_claims = 0
                revalidation = 0
                for kind, claim_id in affected:
                    table = "nodes" if kind == "node" else "edges"
                    self._refresh_counts(connection, kind, claim_id)
                    claim = connection.execute(
                        f"SELECT * FROM {table} WHERE id = ?", (claim_id,)
                    ).fetchone()
                    if claim is None:
                        continue
                    remaining = int(claim["n_occurrences"])
                    if remove_derived and remaining == 0:
                        connection.execute(
                            "DELETE FROM pending_insights "
                            "WHERE claim_kind = ? AND claim_id = ?",
                            (kind, claim_id),
                        )
                        connection.execute(
                            f"DELETE FROM {table} WHERE id = ?", (claim_id,)
                        )
                        removed_claims += 1
                        continue
                    if claim["status"] != "confirmed" and not self.is_eligible(
                        dict(claim)
                    ):
                        connection.execute(
                            f"UPDATE {table} SET status = 'needs_revalidation' WHERE id = ?",
                            (claim_id,),
                        )
                        self._record_event(
                            connection,
                            kind,
                            claim_id,
                            str(claim["status"]),
                            "needs_revalidation",
                            "source_deleted",
                            session_id=session_id,
                        )
                        revalidation += 1
                connection.execute(
                    "DELETE FROM observation_inbox WHERE session_id = ?", (session_id,)
                )
                connection.execute(
                    "DELETE FROM distillation_runs WHERE session_id = ?", (session_id,)
                )
                connection.execute(
                    "UPDATE lifecycle_events SET session_id = NULL WHERE session_id = ?",
                    (session_id,),
                )
                connection.execute(
                    "UPDATE insight_history SET session_id = NULL WHERE session_id = ?",
                    (session_id,),
                )
                connection.execute(
                    "UPDATE pending_insights SET delivery_session_id = NULL "
                    "WHERE delivery_session_id = ?",
                    (session_id,),
                )
                connection.execute(
                    "DELETE FROM semantic_embeddings "
                    "WHERE entity_kind = 'episode' AND entity_id = ?",
                    (session_id,),
                )
                connection.execute(
                    "DELETE FROM claim_evidence WHERE claim_kind = 'node' "
                    "AND NOT EXISTS (SELECT 1 FROM nodes WHERE nodes.id = claim_id)"
                )
                connection.execute(
                    "DELETE FROM claim_evidence WHERE claim_kind = 'edge' "
                    "AND NOT EXISTS (SELECT 1 FROM edges WHERE edges.id = claim_id)"
                )
                connection.execute(
                    "DELETE FROM lifecycle_events WHERE claim_kind = 'node' "
                    "AND NOT EXISTS (SELECT 1 FROM nodes WHERE nodes.id = claim_id)"
                )
                connection.execute(
                    "DELETE FROM lifecycle_events WHERE claim_kind = 'edge' "
                    "AND NOT EXISTS (SELECT 1 FROM edges WHERE edges.id = claim_id)"
                )
                from therapy.database import bump_owner_memory_revision

                bump_owner_memory_revision(connection)
        return {
            "evidence_affected": len(rows),
            "claims_removed": removed_claims,
            "claims_needing_revalidation": revalidation,
        }

    # ------------------------------------------------------------------
    # Context
    # ------------------------------------------------------------------

    def _topic_explicitly_raises_boundary(self, topic: str) -> bool:
        return any(
            boundary_matches(value, topic) for value in self.never_initiate_topics()
        )

    def graph_walk(
        self,
        topic: str,
        *,
        k: int = 8,
        now: datetime | None = None,
        allow_never_initiate: bool | None = None,
    ) -> GraphWalk:
        """Select relevant nodes then traverse confirmed outward edges under cap."""
        if not 1 <= k <= 50:
            raise ValueError("k must be between 1 and 50")
        self.revalidate_stale(now)
        topic_tokens = tokens(topic)
        never_initiate = self.never_initiate_topics()
        never_store = self.never_store_topics()
        unraised_private = (
            []
            if allow_never_initiate is True
            else [
                pattern
                for pattern in never_initiate
                if allow_never_initiate is False or not boundary_matches(pattern, topic)
            ]
        )
        allow_private = (
            any(boundary_matches(pattern, topic) for pattern in never_initiate)
            if allow_never_initiate is None
            else allow_never_initiate
        )

        def statement_allowed(statement: str, *, node_private: bool = False) -> bool:
            if any(boundary_matches(pattern, statement) for pattern in never_store):
                return False
            if any(boundary_matches(pattern, statement) for pattern in unraised_private):
                return False
            if node_private and not allow_private:
                return False
            return True

        scored: list[tuple[float, GraphNode]] = []
        for node in self.nodes(include_evidence=False):
            if node["status"] in {"rejected", "superseded", "needs_revalidation"}:
                continue
            if not statement_allowed(
                node["statement"], node_private=bool(node["never_initiate"])
            ):
                continue
            overlap = len(topic_tokens & tokens(node["statement"]))
            if overlap == 0:
                continue
            score = overlap * _STATUS_WEIGHT.get(node["status"], 0.0)
            scored.append((score, node))
        scored.sort(key=lambda item: (-item[0], item[1]["id"]))
        selected = [node for _, node in scored[:k]]
        selected_ids = {node["id"] for node in selected}
        candidate_edges = [
            edge
            for edge in self.edges(status="confirmed", include_evidence=False)
            if (edge["src"] in selected_ids or edge["dst"] in selected_ids)
            and statement_allowed(edge["statement"])
        ]
        by_id = {
            node["id"]: node
            for node in self.nodes(status="confirmed", include_evidence=False)
            if statement_allowed(
                node["statement"], node_private=bool(node["never_initiate"])
            )
        }
        for edge in candidate_edges:
            for endpoint in (edge["src"], edge["dst"]):
                if len(selected) >= k or endpoint in selected_ids:
                    continue
                node = by_id.get(endpoint)
                if node is not None:
                    selected.append(node)
                    selected_ids.add(endpoint)
        edges = [
            edge
            for edge in candidate_edges
            if edge["src"] in selected_ids and edge["dst"] in selected_ids
        ][:k]
        return {
            "nodes": selected,
            "edges": edges,
            "never_initiate": never_initiate,
        }

    def assemble_context(
        self,
        topic: str = "",
        *,
        k: int = 8,
        now: datetime | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
    ) -> GraphContext:
        """Build bounded per-turn graph context with standing goals/threads."""
        allowed = {"confirmed", "proposed"}
        never_initiate = self.never_initiate_topics()
        never_store = self.never_store_topics()
        raised = [
            pattern for pattern in never_initiate if boundary_matches(pattern, topic)
        ]
        unraised = [
            pattern
            for pattern in never_initiate
            if not boundary_matches(pattern, topic)
        ]

        def visible(node: GraphNode) -> bool:
            stmt = node["statement"]
            if any(boundary_matches(pattern, stmt) for pattern in never_store):
                return False
            if any(boundary_matches(pattern, stmt) for pattern in unraised):
                return False
            if node["never_initiate"]:
                return any(
                    boundary_matches(pattern, stmt) for pattern in raised
                ) or meaningful_topic_overlap(topic, stmt)
            return True

        all_standing = [
            node
            for node in self.nodes(include_evidence=False)
            if node["status"] in allowed and visible(node)
        ]
        buckets: dict[str, list[GraphNode]] = {
            "identity_fact": [n for n in all_standing if n["type"] == "identity_fact"][:4],
            "preference": [n for n in all_standing if n["type"] == "preference"][:4],
            "goal": [n for n in all_standing if n["type"] == "goal"][:4],
            "thread": [n for n in all_standing if n["type"] == "thread"][:4],
        }
        if max_nodes is not None:
            kept: dict[str, list[GraphNode]] = {key: [] for key in buckets}
            used = 0
            for idx in range(4):
                for key in ("identity_fact", "preference", "goal", "thread"):
                    if used >= max_nodes:
                        break
                    items = buckets[key]
                    if idx < len(items):
                        kept[key].append(items[idx])
                        used += 1
            buckets = kept
        identity = buckets["identity_fact"]
        preferences = buckets["preference"]
        goals = buckets["goal"]
        threads = buckets["thread"]
        standing_count = len(identity) + len(preferences) + len(goals) + len(threads)
        walk_k = k if max_nodes is None else max(0, max_nodes - standing_count)
        walk = (
            self.graph_walk(topic, k=walk_k, now=now)
            if topic.strip() and walk_k > 0
            else cast(
                GraphWalk,
                {
                    "nodes": [],
                    "edges": [],
                    "never_initiate": never_initiate,
                },
            )
        )
        walk_edges = walk["edges"][:max_edges] if max_edges is not None else walk["edges"]
        return {
            "identity": identity,
            "preferences": preferences,
            "goals": goals,
            "threads": threads,
            "never_initiate": walk["never_initiate"],
            "walk_nodes": walk["nodes"],
            "walk_edges": walk_edges,
        }

    # ------------------------------------------------------------------
    # Migration/export/delete
    # ------------------------------------------------------------------

    def migrate_v1_facts(self) -> int:
        """Import legacy flat facts once, then retire their table."""
        with self._connect() as connection:
            if not self._table_exists(connection, "facts"):
                return 0
            facts = connection.execute("SELECT * FROM facts ORDER BY id").fetchall()
        migrated = 0
        for fact in facts:
            statement = str(fact["statement"]).strip()
            if not statement or self.is_never_store(statement):
                continue
            count = max(int(fact["n_occurrences"]), 1)
            node_id: int | None = None
            for index in range(count):
                node_id = self.upsert_node(
                    _fact_kind_to_type(str(fact["kind"])),
                    statement,
                    extractor_version="flat-fact-migration-v1",
                    evidence_key=f"flat-fact:{fact['id']}:{index}",
                )
            if node_id is not None:
                with self._connect() as connection:
                    with connection:
                        connection.execute(
                            "UPDATE nodes SET first_seen = ?, last_seen = ? WHERE id = ?",
                            (fact["first_seen"], fact["last_seen"], node_id),
                        )
                migrated += 1
        with self._connect() as connection:
            with connection:
                connection.execute("DROP TABLE facts")
        return migrated

    def schema_version(self) -> int:
        """Return applied knowledge schema version."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT version FROM schema_migrations WHERE component = 'knowledge'"
            ).fetchone()
        return int(row["version"]) if row is not None else 0

    def export_all(self) -> dict[str, object]:
        """Export complete graph, provenance, inbox state, and deletion audit."""
        table_names = (
            "claim_evidence",
            "lifecycle_events",
            "observation_inbox",
            "distillation_runs",
            "privacy_purge_events",
            "tombstones",
            "pending_insights",
            "insight_history",
            "semantic_embeddings",
        )
        with self._connect() as connection:
            tables = {
                name: [dict(row) for row in connection.execute(f"SELECT * FROM {name}")]
                for name in table_names
            }
        return {
            "schema_version": self.schema_version(),
            "node_types": list(NODE_TYPES),
            "edge_types": list(EDGE_TYPES),
            "nodes": self.nodes(),
            "edges": self.edges(),
            "boundaries": self.boundaries(),
            **tables,
        }

    def delete_all(self) -> None:
        """Erase every graph/personal audit table and local tombstone key."""
        tables = (
            "insight_history",
            "pending_insights",
            "semantic_embeddings",
            "claim_evidence",
            "lifecycle_events",
            "observation_inbox",
            "distillation_runs",
            "privacy_purge_events",
            "edges",
            "nodes",
            "boundaries",
            "tombstones",
        )
        with self._connect() as connection:
            with connection:
                for table in tables:
                    connection.execute(f"DELETE FROM {table}")
        key_path = owner_key_directory(self.data_dir) / TOMBSTONE_KEY_FILE
        key_path.unlink(missing_ok=True)
        self._tombstone_generation = None
        self._tombstone_key = self._load_tombstone_key()


def render_context(assembled: GraphContext) -> str | None:
    """Render role-separated graph context without making episodic claims truth."""
    sections = (
        ("Identity", assembled["identity"]),
        ("Preferences", assembled["preferences"]),
        ("Active goals", assembled["goals"]),
        ("Active threads", assembled["threads"]),
    )
    if not any(nodes for _, nodes in sections) and not any(
        (assembled["never_initiate"], assembled["walk_nodes"])
    ):
        return None
    parts = ["# Confirmed and evidence-gated knowledge about the user"]
    seen: set[int] = set()
    for heading, nodes in sections:
        if not nodes:
            continue
        parts.append(
            heading
            + ":\n"
            + "\n".join(f"- ({node['status']}) {node['statement']}" for node in nodes)
        )
        seen.update(node["id"] for node in nodes)
    by_id: dict[int, GraphNode] = {}
    for _, nodes in sections:
        for node in nodes:
            by_id[node["id"]] = node
    for node in assembled["walk_nodes"]:
        by_id[node["id"]] = node
    walk_nodes = [node for node in assembled["walk_nodes"] if node["id"] not in seen]
    edge_lines: list[str] = []
    for edge in assembled["walk_edges"]:
        src = by_id.get(edge["src"])
        dst = by_id.get(edge["dst"])
        if src is not None and dst is not None:
            edge_lines.append(
                f"- {src['statement']} - {edge['statement']} -> {dst['statement']}"
            )
    if walk_nodes or edge_lines:
        lines = [f"- ({node['status']}) {node['statement']}" for node in walk_nodes]
        lines.extend(edge_lines)
        parts.append("Relevant now:\n" + "\n".join(lines))
    if assembled["never_initiate"]:
        parts.append(
            "Never initiate protected topics unless the current user text explicitly "
            "raises one. Application filtering has already omitted their private values."
        )
    parts.append(
        "Precedence: current explicit user statement > owner edit/direct statement > "
        "confirmed graph > proposed claim > observation. Never diagnose from patterns."
    )
    return "\n\n".join(parts)


__all__ = [
    "EDGE_TYPES",
    "GRADUATION_MIN_OCCURRENCES",
    "GRADUATION_MIN_SESSIONS",
    "LEGACY_EDGE_TYPE_MAP",
    "LEGACY_NODE_TYPE_MAP",
    "NODE_TYPES",
    "STATUSES",
    "BoundaryPreview",
    "BoundaryPreviewMismatch",
    "ClaimEvidence",
    "GraphContext",
    "GraphContextProvider",
    "GraphEdge",
    "GraphNode",
    "GraphQuote",
    "GraphWalk",
    "UserModel",
    "boundary_matches",
    "fold_boundary_text",
    "render_context",
]
