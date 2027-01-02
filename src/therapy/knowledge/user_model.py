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
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, NotRequired, Protocol, TypedDict, cast
from uuid import uuid4

from therapy.control_format import check_compatibility
from therapy.database import (
    open_database_path,
    owner_key_directory,
    release_same_thread_handoff,
    sqlite_busy_timeout,
    sqlite_timeout,
)
from therapy.knowledge import derived
from therapy.knowledge.research_ingest import SEARCHABLE_PROFILE_SEPARATOR
from therapy.knowledge.schema import (
    CLAIM_STATUSES,
    EDGE_TYPES,
    LEGACY_EDGE_TYPE_MAP,
    LEGACY_NODE_TYPE_MAP,
    MAX_BOUNDARY_CHARS,
    MAX_QUOTE_CHARS,
    NODE_TYPES,
    TOMBSTONE_KEY_FILE,
    TombstoneKeyUnavailable,
    canonical_edge_type,
    canonical_node_type,
    compatible_resolution_types,
    edge_base_tombstone_signature,
    load_or_create_tombstone_key,
    migrate_database,
    normalize_statement,
    read_existing_tombstone_key,
    read_verified_tombstone_key,
    tombstone_digest,
)
from therapy.server.data_marker import confined_sqlite_path
from therapy.write_fence import FencedConnection

STATUSES = CLAIM_STATUSES
SOURCES: tuple[str, ...] = ("conversation", "user-stated", "ser")
GRADUATION_MIN_OCCURRENCES = 3
GRADUATION_MIN_SESSIONS = 2
MIN_BOUNDARY_ALNUM_CHARS = 2
GRAPH_PRECEDENCE = (
    "Precedence: current explicit user statement > owner edit/direct statement > "
    "confirmed graph > proposed claim > observation. Never diagnose from patterns."
)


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
    unverified_research_documents: int
    unverified_research_document_ids: list[int]
    unverified_research_filenames: list[str]
    html_documents: int
    approval_token: str
    cleanup: dict[str, int]
    matching_sessions_kept: int
    total: int
    sample_statements: list[str]


class UnverifiedResearchDocument(TypedDict):
    id: int
    filename: str


type _UnverifiedFingerprint = tuple[int, str, str, str]


class DuplicateClaimError(sqlite3.IntegrityError):
    """An owner edit would collide with another claim's normalized identity."""


class EndpointUnavailableError(ValueError):
    """Raised when an edge's endpoint node is missing, rejected, or superseded."""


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


def _forgotten_source(session_id: str) -> str:
    return f"forgotten-source:{session_id}"


_MAX_STATEMENT_CHARS = 4_000

type ClaimKind = Literal["node", "edge"]
type ClaimVersion = tuple[str | None, str | None]


def _matches_card(row: sqlite3.Row, expected: ClaimVersion | None) -> bool:
    if expected is None:
        return True
    statement, last_seen = expected
    return (statement is None or row["statement"] == statement) and (
        last_seen is None or row["last_seen"] == last_seen
    )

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
    rationale: NotRequired[str | None]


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
    rationale: NotRequired[str | None]
    source_state: str
    source_deleted_at: str | None
    source_marker: str | None
    extractor_version: str
    validation_event_id: int | None
    evidence_key: str


def _occurrence_counts(evidence: Sequence[ClaimEvidence | sqlite3.Row]) -> tuple[int, int]:
    """Retain every quote, counting each source turn as one occasion."""
    total: set[str | tuple[str | None, int]] = set()
    active: set[str | tuple[str | None, int]] = set()
    for item in evidence:
        turn_id = item["source_turn_id"]
        key = item["id"] if turn_id is None else (item["source_session_id"], turn_id)
        total.add(key)
        if item["source_state"] == "active":
            active.add(key)
    return len(total), len(active)


class GraphNode(TypedDict):
    """Owner-visible node plus derived evidence counters."""

    id: int
    type: str
    statement: str
    statement_key: str
    status: str
    source: str
    never_initiate: bool
    sensitivity: NotRequired[Literal["normal", "crisis"]]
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
    latest_source_at: NotRequired[str | None]
    latest_source_session_id: NotRequired[str | None]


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


def _matching_size(
    adjacency: Mapping[int, Sequence[int]],
    turns: Iterable[int],
    *,
    skip_edge: tuple[int, int] | None = None,
) -> int:
    """Size of a maximum matching of these turns to their candidate rows."""
    owner: dict[int, int] = {}

    def augment(turn: int, seen: set[int]) -> bool:
        for row in adjacency[turn]:
            if row in seen or (turn, row) == skip_edge:
                continue
            seen.add(row)
            if row not in owner or augment(owner[row], seen):
                owner[row] = turn
                return True
        return False

    return sum(1 for turn in turns if augment(turn, set()))


def _components(
    adjacency: Mapping[int, Sequence[int]], turns: Sequence[int]
) -> list[list[int]]:
    """Group the turns that share a candidate row, directly or through others."""
    groups: list[tuple[set[int], list[int]]] = []
    for turn in turns:
        rows = set(adjacency[turn])
        merged_rows, merged_turns = set(rows), [turn]
        kept: list[tuple[set[int], list[int]]] = []
        for group_rows, group_turns in groups:
            if group_rows & rows:
                merged_rows |= group_rows
                merged_turns.extend(group_turns)
            else:
                kept.append((group_rows, group_turns))
        groups = [*kept, (merged_rows, merged_turns)]
    return [group_turns for _, group_turns in groups]


_ORPHAN_NODE_VECTORS = (
    "FROM semantic_embeddings WHERE entity_kind = 'node' "
    "AND NOT EXISTS (SELECT 1 FROM nodes WHERE nodes.id = semantic_embeddings.entity_id)"
)


def limit_observations(nodes: Iterable[GraphNode]) -> list[GraphNode]:
    """Keep at most two unreviewed observations in a turn, preserving relevance order."""
    remaining = 2
    selected: list[GraphNode] = []
    for node in nodes:
        if node["status"] == "observation":
            if not remaining:
                continue
            remaining -= 1
        selected.append(node)
    return selected


def prune_orphan_node_vectors(connection: sqlite3.Connection) -> None:
    connection.execute("DELETE " + _ORPHAN_NODE_VECTORS)


class UserModel:
    """SQLite property graph with evidence, lifecycle, and privacy invariants."""

    def __init__(self, data_dir: Path | None = None) -> None:
        """Open graph store and apply ordered migrations."""
        self.data_dir = data_dir or Path(os.environ.get("THERAPY_DATA_DIR", "./data"))
        check_compatibility(self.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = open_database_path(self.data_dir)
        self.schema_backup_path = migrate_database(self._db_path)
        self._tombstone_key: bytes | None = None
        self._thread_local = threading.local()
        self.migrate_v1_facts()
        with self._connect() as connection:
            if connection.execute("SELECT 1 " + _ORPHAN_NODE_VECTORS + " LIMIT 1").fetchone():
                with connection:
                    prune_orphan_node_vectors(connection)

            with connection:
                connection.execute("BEGIN")
                legacy = connection.execute(
                    """SELECT 1 FROM lifecycle_events e WHERE event_type='source_deleted'
                       AND from_status IN ('rejected','superseded') AND to_status='needs_revalidation'
                       AND NOT EXISTS (SELECT 1 FROM lifecycle_events later WHERE later.claim_kind=e.claim_kind
                           AND later.claim_id=e.claim_id AND later.id>e.id) LIMIT 1"""
                ).fetchone()
                patterns = [r[0] for r in connection.execute("SELECT value FROM boundaries WHERE kind='never_store'")]
                cleanup = bool(patterns) or connection.execute(
                    "SELECT 1 FROM claim_evidence WHERE source_state!='active' AND rationale IS NOT NULL LIMIT 1"
                ).fetchone()
                needed = legacy or (cleanup and derived.plan(connection, patterns, inactive=True).changes)
            if needed:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    self.repair_decisions(connection)

    def repair_decisions(self, connection: sqlite3.Connection) -> None:
        """Run under the upgrade or restore writer, after installing the owner's rules."""
        from therapy.database import bump_owner_memory_revision

        patterns = [r[0] for r in connection.execute("SELECT value FROM boundaries WHERE kind='never_store'")]
        plan = derived.plan(connection, patterns, inactive=True)
        plan.apply(connection)
        repaired = False
        for event in connection.execute(
            """SELECT * FROM lifecycle_events e WHERE event_type='source_deleted'
               AND from_status IN ('rejected','superseded') AND to_status='needs_revalidation'
               AND NOT EXISTS (SELECT 1 FROM lifecycle_events later WHERE later.claim_kind=e.claim_kind
                               AND later.claim_id=e.claim_id AND later.id>e.id)"""
        ).fetchall():
            kind = event["claim_kind"]
            table = "nodes" if kind == "node" else "edges"
            if connection.execute(
                f"UPDATE {table} SET status=? WHERE id=? AND status='needs_revalidation'",
                (event["from_status"], event["claim_id"]),
            ).rowcount:
                self._record_event(connection, kind, event["claim_id"], "needs_revalidation",
                                   event["from_status"], "source_deletion_repaired")
                repaired = True
        if repaired or plan.changes:
            bump_owner_memory_revision(connection)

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
                confined_sqlite_path(self._db_path), timeout=sqlite_timeout(30.0), factory=FencedConnection
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA busy_timeout=30000")
            # Disable auto-checkpoint; maintenance truncates the WAL explicitly.
            connection.execute("PRAGMA wal_autocheckpoint=0")
            self._thread_local.conn = connection
        try:
            with sqlite_busy_timeout(connection):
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

    def _require_tombstone_key(self, connection: sqlite3.Connection | None = None) -> bytes:
        self._tombstone_key = load_or_create_tombstone_key(self.data_dir, connection=connection)
        return self._tombstone_key

    def reload_tombstone_key(self) -> None:
        """Discard keyed deletion identity after a validated owner-data restore."""
        self._tombstone_key = None

    def digest(self, value: str) -> str:
        """`value` under this model's tombstone key, as a tombstone records it."""
        return tombstone_digest(self._require_tombstone_key(), value)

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
        key = read_verified_tombstone_key(self.data_dir, connection)
        if key is None:
            return False
        row = connection.execute(
            "SELECT 1 FROM tombstones WHERE digest = ? AND claim_kind = ?",
            (tombstone_digest(key, signature), claim_kind),
        ).fetchone()
        return row is not None

    def _tombstone(
        self, connection: sqlite3.Connection, claim_kind: ClaimKind, signature: str
    ) -> None:
        from therapy.memory.store import record_tombstone_key_identity

        key = self._require_tombstone_key(connection)
        record_tombstone_key_identity(connection, key)
        connection.execute(
            """
            INSERT OR IGNORE INTO tombstones (digest, claim_kind, created_at)
            VALUES (?, ?, ?)
            """,
            (tombstone_digest(key, signature), claim_kind, _utc_now()),
        )

    def _withhold_sources(
        self, connection: sqlite3.Connection, claim_kind: ClaimKind, claim_id: int
    ) -> None:
        """Remember which conversations a forgotten claim came from, not what it said."""
        for (session_id,) in connection.execute(
            "SELECT DISTINCT source_session_id FROM claim_evidence "
            "WHERE claim_kind = ? AND claim_id = ? AND source_session_id IS NOT NULL",
            (claim_kind, claim_id),
        ).fetchall():
            self._tombstone(connection, claim_kind, _forgotten_source(str(session_id)))

    @staticmethod
    def withdrawn_sources(
        data_dir: Path, db: sqlite3.Connection, now: str, *, outreach: bool = False, key: bytes | None = None,
    ) -> tuple[set[tuple[str, int]], set[str]]:
        rows = db.execute(
            """WITH blocked(kind, id) AS (
                   SELECT claim_kind, claim_id FROM pending_insights AS p
                   WHERE (state='dismissed' OR (state='snoozed' AND snoozed_until > ?))
                   AND proposal_event_id = (SELECT max(proposal_event_id) FROM pending_insights
                       WHERE claim_kind=p.claim_kind AND claim_id=p.claim_id)
                   UNION SELECT 'node', id FROM nodes WHERE user_edited=1
                       OR status IN ('rejected','superseded','needs_revalidation')
                       OR (? AND (never_initiate=1 OR sensitivity='crisis'))
                   UNION SELECT 'edge', id FROM edges WHERE user_edited=1
                       OR status IN ('rejected','superseded','needs_revalidation')
               )
               SELECT DISTINCT b.kind, b.id, e.source_session_id FROM blocked b
               LEFT JOIN claim_evidence e ON e.claim_kind=b.kind AND e.claim_id=b.id""",
            (now, outreach),
        ).fetchall()
        return (
            {(kind, claim) for kind, claim, _ in rows},
            {sid for _, _, sid in rows if sid is not None} | UserModel.forgotten_sources(data_dir, db, key=key),
        )

    @staticmethod
    def forgotten_sources(data_dir: Path, connection: sqlite3.Connection, *, key: bytes | None = None) -> set[str]:
        """The conversations a claim the owner forgot was learned from."""
        digests = {str(row[0]) for row in connection.execute("SELECT digest FROM tombstones")}
        if not digests:
            return set()
        key = key or read_verified_tombstone_key(data_dir, connection)
        if key is None:
            raise TombstoneKeyUnavailable()
        return {
            str(session_id)
            for (session_id,) in connection.execute("SELECT id FROM sessions")
            if tombstone_digest(key, _forgotten_source(str(session_id))) in digests
        }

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
        if not cleaned or len(cleaned) > MAX_BOUNDARY_CHARS:
            raise ValueError(f"Boundary value must contain 1..{MAX_BOUNDARY_CHARS} characters")
        folded = fold_boundary_text(cleaned)
        if sum(ch.isalnum() for ch in folded) < MIN_BOUNDARY_ALNUM_CHARS:
            raise ValueError(
                f"Boundary value must contain at least {MIN_BOUNDARY_ALNUM_CHARS} letters or digits"
            )
        return cast(Literal["never_store", "never_initiate"], kind), cleaned

    def _scan_boundary_matches(
        self, connection: sqlite3.Connection, value: str, *, include_research: bool = True,
    ) -> tuple[
        set[int],
        set[int],
        list[int],
        dict[str, set[str]],
        Sequence[object],
        list[_UnverifiedFingerprint],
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
        research_ids, unverified_docs = (
            self._matching_research_ids(connection, value) if include_research else ([], [])
        )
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
            unverified_docs,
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
            unverified_docs,
            matching_sessions_kept,
            samples,
        ) = self._scan_boundary_matches(connection, value)
        if kind != "never_store":
            unverified_docs = []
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

        cleanup = derived.plan(
            connection, [value], removed={("node", i) for i in node_ids} | {("edge", i) for i in edge_ids},
        ) if kind == "never_store" else derived.Cleanup()
        token_payload = json.dumps(
            {
                "generation": owner_generation(connection),
                "erasure_text_version": ERASURE_TEXT_VERSION,
                "kind": kind,
                "value": value,
                "derived": derived_count,
                "cleanup": cleanup.changes,
                "nodes": node_fingerprints,
                "edges": edge_fingerprints,
                "inbox": inbox_fingerprints,
                "summaries": summary_fingerprints,
                "research_documents": research_documents,
                "docs": doc_fingerprints,
                "unverified_docs": unverified_docs,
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
            "unverified_research_documents": len(unverified_docs),
            "unverified_research_document_ids": [doc[0] for doc in unverified_docs],
            "unverified_research_filenames": [doc[1] for doc in unverified_docs],
            "html_documents": html_documents,
            "approval_token": approval_token,
            "cleanup": cleanup.counts,
            "matching_sessions_kept": matching_sessions_kept,
            "total": total,
            "sample_statements": samples,
        }

    def preview_boundary(self, kind: str, value: str) -> BoundaryPreview:
        """Read-only preview of what adding a boundary would match/purge."""
        valid_kind, cleaned = self._validate_boundary_inputs(kind, value)
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN")
                return self._build_preview(connection, valid_kind, cleaned)

    def add_boundary(
        self,
        kind: str,
        value: str,
        *,
        expected_total: int | None = None,
        expected_research_documents: int | None = None,
        expected_research_document_ids: Sequence[int] | None = None,
        expected_unverified_research_documents: int | None = None,
        expected_approval_token: str | None = None,
        require_original_approval: bool = False,
    ) -> dict[str, int]:
        """Add boundary and synchronously purge matching data for `never_store`."""
        counts, _created, _unverified = self.add_boundary_with_status(
            kind,
            value,
            expected_total=expected_total,
            expected_research_documents=expected_research_documents,
            expected_research_document_ids=expected_research_document_ids,
            expected_unverified_research_documents=expected_unverified_research_documents,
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
        expected_unverified_research_documents: int | None = None,
        expected_approval_token: str | None = None,
        expected_cleanup: dict[str, int] | None = None,
        require_original_approval: bool = False,
    ) -> tuple[dict[str, int], bool, list[UnverifiedResearchDocument]]:
        """Add the rule and report purged rows and originals that require manual review."""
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
        unverified: list[UnverifiedResearchDocument] = []
        approved_research_ids: list[int] = []
        from therapy.memory.store import (
            literal_purge_digest,
            observation_write,
            privacy_history_exists,
            record_tombstone_key_identity,
            stamp_observation_seal,
            tombstone_key_fingerprint,
        )

        try:
            with self._connect() as connection:
                sealed = valid_kind == "never_store" and self._has_observation_state(connection)
                if valid_kind == "never_store":
                    connection.execute("PRAGMA secure_delete=ON")
                if (
                    sealed and privacy_history_exists(connection)
                    and read_existing_tombstone_key(self.data_dir, connection=connection) is None
                ):
                    self._require_tombstone_key(connection)
                with connection, (
                    observation_write(connection, self.data_dir) if sealed else nullcontext()
                ):
                    if not sealed:
                        connection.execute("BEGIN IMMEDIATE")
                    read_verified_tombstone_key(self.data_dir, connection)
                    if valid_kind == "never_store":
                        if self._table_exists(connection, "research_original_text"):
                            from therapy.knowledge.research import (
                                ensure_research_original_text_columns,
                            )

                            ensure_research_original_text_columns(connection)
                        live_preview = self._build_preview(connection, valid_kind, value)
                        if require_original_approval and any(live_preview["cleanup"].values()) and (
                            expected_cleanup != live_preview["cleanup"] or not expected_approval_token
                        ):
                            raise BoundaryPreviewMismatch(live_preview, "Review changes to explanations and scheduled topics.")
                        live_derived = (
                            live_preview["graph_claims"]
                            + live_preview["inbox_rows"]
                            + live_preview["summaries"]
                        )
                        missing_unverified_approval = (
                            live_preview["unverified_research_documents"] > 0
                            and (
                                expected_approval_token is None
                                or (
                                    expected_total is not None
                                    and expected_unverified_research_documents is None
                                )
                            )
                        )
                        unverified_mismatch = (
                            expected_unverified_research_documents is not None
                            and live_preview["unverified_research_documents"]
                            != expected_unverified_research_documents
                        )
                        missing_orig_approval = (
                            require_original_approval
                            and live_preview["total"] > 0
                            and expected_approval_token is None
                        )
                        token_mismatch = (
                            expected_approval_token is not None
                            and expected_approval_token != live_preview["approval_token"]
                        )
                        total_grew = expected_total is not None and live_preview["total"] > expected_total
                        docs_grew = (
                            expected_research_documents is not None
                            and live_preview["research_documents"] > expected_research_documents
                        )
                        derived_grew = (
                            expected_total is not None
                            and expected_research_documents is not None
                            and live_derived > max(0, expected_total - expected_research_documents)
                        )
                        new_doc_ids = (
                            expected_research_document_ids is not None
                            and not set(live_preview["research_document_ids"]).issubset(
                                set(expected_research_document_ids)
                            )
                        )
                        if missing_unverified_approval:
                            raise BoundaryPreviewMismatch(
                                live_preview, "Review uploaded originals with unreadable metadata before saving this rule",
                            )
                        if missing_orig_approval:
                            raise BoundaryPreviewMismatch(
                                live_preview, "refresh and review matching uploaded originals before erasing",
                            )
                        if token_mismatch or total_grew or docs_grew or derived_grew or new_doc_ids or unverified_mismatch:
                            raise BoundaryPreviewMismatch(live_preview)
                        approved_research_ids = live_preview["research_document_ids"]
                        unverified = [
                            {"id": doc_id, "filename": filename}
                            for doc_id, filename in zip(
                                live_preview["unverified_research_document_ids"],
                                live_preview["unverified_research_filenames"],
                                strict=True,
                            )
                        ]
                    cursor = connection.execute(
                        """
                        INSERT INTO boundaries (kind, value, created_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(kind, value) DO NOTHING
                        """,
                        (valid_kind, value, _utc_now()),
                    )
                    created = cursor.rowcount > 0
                    if valid_kind == "never_initiate":
                        derived.withdraw(connection, topic=value)
                    counts = {
                        "graph_claims_removed": 0,
                        "inbox_rows_removed": 0,
                        "summaries_removed": 0,
                        "research_documents_removed": 0,
                    }
                    if valid_kind == "never_store":
                        key = self._require_tombstone_key(connection)
                        record_tombstone_key_identity(connection, key)
                        counts, paths_to_unlink = self._purge_boundary(
                            connection, value, suppression_counts,
                            approved_research_ids=approved_research_ids,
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
                                literal_purge_digest(key, value),
                                counts["graph_claims_removed"],
                                counts["inbox_rows_removed"],
                                counts["summaries_removed"],
                                counts["research_documents_removed"],
                                _utc_now(),
                            ),
                        )
                        if sealed:
                            stamp_observation_seal(
                                connection, key_fingerprint=tombstone_key_fingerprint(key),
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
            from therapy.knowledge.research import reconcile_research_sources

            reconcile_research_sources(self._connect, self.data_dir)
            for table_class, count in suppression_counts.items():
                _record_suppression(table_class, count)
            _record_graph_mutation("purge", "success")
        return counts, created, unverified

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
        *,
        approved_research_ids: Sequence[int],
    ) -> tuple[dict[str, int], list[Path]]:
        (
            node_ids,
            edge_ids,
            inbox_ids,
            session_field_matches,
            _research_ids,
            _unverified_docs,
            _matching_sessions_kept,
            _samples,
        ) = self._scan_boundary_matches(connection, value, include_research=False)
        derived.plan(
            connection, [value], removed={("node", i) for i in node_ids} | {("edge", i) for i in edge_ids},
        ).apply(connection)
        if connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='memory_translations'"
        ).fetchone():
            matches = [
                (row[0],) for row in connection.execute(
                    "SELECT rowid, translated FROM memory_translations WHERE translated IS NOT NULL"
                ) if boundary_matches(value, row[1])
            ]
            connection.executemany("UPDATE memory_translations SET translated = '' WHERE rowid = ?", matches)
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
        self._seal_matching_user_turns(connection, value)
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
            connection, approved_research_ids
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

    def _artifact_boundary_match(
        self,
        artifact_root: Path,
        artifact_path: str,
        filename: str,
        media_type: str,
        value: str,
        *,
        raise_on_error: bool = False,
    ) -> tuple[bool, str]:
        artifact = (self.data_dir / artifact_path).resolve()
        if not artifact.is_relative_to(artifact_root) or not artifact.is_file():
            return False, ""
        try:
            raw = artifact.read_bytes()
        except OSError:
            if raise_on_error:
                raise BoundaryEvaluationUnavailableError(
                    f"Cannot read preserved research document {filename or artifact.name!r} to evaluate privacy boundary"
                ) from None
            return False, ""
        from therapy.knowledge.research_ingest import extract_source_erasure_profile

        try:
            searchable, unreadable = extract_source_erasure_profile(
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
            return False, ""
        return bool(searchable and boundary_matches(value, searchable)), unreadable

    def _has_observation_state(self, connection: sqlite3.Connection) -> bool:
        return self._table_exists(connection, "turns") and any(
            str(col["name"]) == "observation_state"
            for col in connection.execute("PRAGMA table_info(turns)")
        )

    def _seal_matching_user_turns(
        self, connection: sqlite3.Connection, pattern: str
    ) -> int:
        """Make unobserved user turns covered by a never_store rule terminal."""
        if not pattern or not self._has_observation_state(connection):
            return 0
        turn_ids = [
            int(row["id"])
            for row in connection.execute(
                """
                SELECT id, text FROM turns
                WHERE role = 'user'
                  AND (observation_state IS NULL OR observation_state IN ('pending', 'purge_unresolved'))
                """
            )
            if pattern.casefold() in str(row["text"] or "").casefold()
            or boundary_matches(pattern, str(row["text"] or ""))
        ]
        if turn_ids:
            placeholders = ",".join("?" for _ in turn_ids)
            connection.execute(
                f"UPDATE turns SET observation_state = 'recorded' WHERE id IN ({placeholders})",
                tuple(turn_ids),
            )
        return len(turn_ids)

    def _matching_research_ids(
        self, connection: sqlite3.Connection, value: str,
    ) -> tuple[list[int], list[_UnverifiedFingerprint]]:
        if not self._table_exists(connection, "research_documents"):
            return [], []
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
            return [], []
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
        from hashlib import sha256

        orig_cols = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(research_original_text)")
        }
        version_col = "extractor_version" if "extractor_version" in orig_cols else "1"
        unreadable_col = "unreadable_text" if "unreadable_text" in orig_cols else "''"
        matched: list[int] = []
        unverified: list[_UnverifiedFingerprint] = []
        for row in connection.execute("SELECT * FROM research_documents ORDER BY id"):
            orig_row = (
                connection.execute(
                    f"SELECT text, {version_col} AS extractor_version, {unreadable_col} AS unreadable_text "
                    "FROM research_original_text WHERE doc_id = ?",
                    (row["id"],),
                ).fetchone()
                if orig_cols
                else None
            )
            orig_ver = int(orig_row["extractor_version"]) if orig_row is not None else 1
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
            unreadable = ""
            if not block_match and not doc_text_match:
                if cache_is_current and orig_row is not None:
                    artifact_match = boundary_matches(value, str(orig_row["text"]))
                    unreadable = str(orig_row["unreadable_text"])
                else:
                    # Stale pre-current cache or missing cache: re-extract the
                    # preserved artifact via the current format-aware extractor
                    # rather than trusting stale positives (e.g. v3 HTML joining
                    # "Car"+"pet" -> "Carpet") or stale negatives, and fail closed
                    # if extraction/OCR is unavailable on disk.
                    artifact_checked = False
                    if has_disk_artifact:
                        artifact_checked = True
                        artifact_match, unreadable = self._artifact_boundary_match(
                            artifact_root,
                            str(row["artifact_path"]),
                            str(row["filename"] or "") if "filename" in columns else "",
                            str(row["media_type"] or "") if "media_type" in columns else "",
                            value,
                            raise_on_error=True,
                        )
                    if not artifact_checked and orig_row is not None:
                        artifact_match = boundary_matches(value, str(orig_row["text"]))
                        unreadable = str(orig_row["unreadable_text"])
            if block_match or artifact_match or doc_text_match:
                matched.append(int(row["id"]))
            elif is_html_doc and unreadable and boundary_matches(value, unreadable):
                unverified.append((
                    int(row["id"]),
                    str(row["filename"] or "") if "filename" in columns else "",
                    str(row["content_hash"] or "") if "content_hash" in columns else "",
                    sha256(unreadable.encode("utf-8")).hexdigest(),
                ))
        return matched, unverified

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
        from therapy.memory.store import literal_purge_digest

        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            key = read_verified_tombstone_key(self.data_dir, connection)
            removed = connection.execute(
                "DELETE FROM boundaries WHERE kind = ? AND value = ?", (kind, value)
            ).rowcount > 0
            if removed and kind == "never_store":
                self._seal_matching_user_turns(connection, value)
                if connection.execute(
                    "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='memory_translations'"
                ).fetchone():
                    connection.execute("DELETE FROM memory_translations WHERE translated = ''")
            if removed and kind == "never_store" and key is not None:
                digests = {
                    literal_purge_digest(key, value),
                    tombstone_digest(key, f"boundary:{value}"),
                }
                # Several active rules can share a folded or whitespace-normalized digest.
                for row in connection.execute("SELECT value FROM boundaries WHERE kind = 'never_store'"):
                    active = str(row[0])
                    digests.discard(literal_purge_digest(key, active))
                    digests.discard(tombstone_digest(key, f"boundary:{active}"))
                withdrawn_at = _utc_now()
                connection.executemany(
                    "UPDATE privacy_purge_events SET withdrawn_at = ? "
                    "WHERE boundary_digest = ? AND withdrawn_at IS NULL",
                    [(withdrawn_at, digest) for digest in digests],
                )
            if removed:
                from therapy.database import bump_owner_memory_revision

                bump_owner_memory_revision(connection)
        return removed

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
        require_stored_session: bool = False,
        expected_generation: str | None = None,
        adopt_unkeyed: bool = False,
        source_turn_id: int | None = None,
        require_pending_source_turn: bool = False,
        busy_timeout_ms: int | None = None,
    ) -> int | None:
        """Append or resolve a session-scoped observation unless blocked.

        A legacy source turn (NULL observation_state) settles against the rows of
        its words no turn is known to own, whatever `adopt_unkeyed` says.
        """
        del adopt_unkeyed
        text = text.strip()
        if not text or len(text) > MAX_QUOTE_CHARS:
            return None
        from therapy.memory.store import (
            PURGE_UNRESOLVED,
            ensure_observation_sources,
            observation_write,
        )

        def _mark_turn_recorded(
            connection: sqlite3.Connection, source: int | None, has_obs_state: bool
        ) -> None:
            if source is None or not has_obs_state:
                return
            connection.execute(
                "UPDATE turns SET observation_state = 'recorded' WHERE id = ?",
                (source,),
            )

        def _link(
            connection: sqlite3.Connection, observation: int, source: int | None, linked: bool
        ) -> None:
            if source is not None and linked and session_id is not None:
                connection.execute(
                    "INSERT OR IGNORE INTO observation_sources (observation_id, turn_id) "
                    "VALUES (?, ?)",
                    (observation, source),
                )

        with self._connect() as connection, sqlite_busy_timeout(connection, busy_timeout_ms):
            has_obs_state = self._has_observation_state(connection)
            with connection, (
                observation_write(connection, self.data_dir) if has_obs_state else nullcontext()
            ):
                if not has_obs_state:
                    connection.execute("BEGIN IMMEDIATE")
                if expected_generation is not None:
                    from therapy.database import owner_generation

                    if owner_generation(connection) != expected_generation:
                        return None
                if require_stored_session and session_id is not None:
                    session_row = connection.execute(
                        "SELECT 1 FROM sessions WHERE id = ?",
                        (session_id,),
                    ).fetchone()
                    if session_row is None:
                        return None
                linked = ensure_observation_sources(connection)
                source = source_turn_id
                legacy_source = False
                if source is None and client_turn_id is not None and has_obs_state:
                    owner_row = connection.execute(
                        "SELECT id FROM turns WHERE client_turn_id = ? AND role = 'user'",
                        (client_turn_id,),
                    ).fetchone()
                    if owner_row is not None:
                        source = int(owner_row["id"])
                if source is not None and has_obs_state:
                    turn_row = connection.execute(
                        "SELECT session_id, observation_state FROM turns WHERE id = ?",
                        (source,),
                    ).fetchone()
                    if turn_row is None:
                        return None
                    if (
                        session_id is not None
                        and str(turn_row["session_id"]) != session_id
                    ):
                        return None
                    obs_state = (
                        str(turn_row["observation_state"])
                        if turn_row["observation_state"] is not None
                        else None
                    )
                    if obs_state == PURGE_UNRESOLVED:
                        return None
                    if obs_state == "recorded":
                        if client_turn_id is not None:
                            done_obs = connection.execute(
                                "SELECT id FROM observation_inbox WHERE client_turn_id = ?",
                                (client_turn_id,),
                            ).fetchone()
                            if done_obs is not None:
                                return cast(int, done_obs["id"])
                        return None
                    if require_pending_source_turn and obs_state != "pending":
                        return None
                    legacy_source = obs_state is None
                if has_obs_state and (source is not None or session_id is not None):
                    self._drain_pending_turns_tx(
                        connection,
                        session_id=session_id if source is None else None,
                        before_turn_id=source,
                    )
                boundary_rows = connection.execute(
                    "SELECT value FROM boundaries WHERE kind = 'never_store'"
                ).fetchall()
                lowered = text.casefold()
                if any(
                    str(row["value"]).casefold() in lowered
                    or boundary_matches(str(row["value"]), text)
                    for row in boundary_rows
                ):
                    _record_suppression("turn")
                    _mark_turn_recorded(connection, source, has_obs_state)
                    return None
                if legacy_source and source is not None and session_id is not None and linked:
                    settled, resolved = self._settle_legacy_observation(
                        connection, source, session_id, text, language
                    )
                    if settled:
                        return resolved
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
                    _mark_turn_recorded(connection, source, has_obs_state)
                    _link(connection, cast(int, inserted["id"]), source, linked)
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
                _mark_turn_recorded(connection, source, has_obs_state)
                _link(connection, cast(int, existing["id"]), source, linked)
                return cast(int, existing["id"])

    def _settle_legacy_observation(
        self,
        connection: sqlite3.Connection,
        source: int,
        session_id: str,
        text: str,
        language: str | None,
    ) -> tuple[bool, int | None]:
        """Settle a legacy turn against same-words rows no turn is known to own.

        Older builds wrote these rows without naming their turn. A row is given an
        owner only when every maximum matching of turns to the rows written at or
        after them uses that pairing. Otherwise rows stay unowned and the count
        decides: a turn that some maximum matching leaves without a row inserts its
        own; one every maximum matching covers is recorded without a new row.
        Returns (True, id) when settled here, (False, None) when the caller inserts.
        """
        from therapy.memory.store import privacy_history_exists

        turns = [
            row
            for row in connection.execute(
                """
                SELECT id, ts, modality, client_turn_id, observation_state, text,
                    EXISTS (SELECT 1 FROM ambiguous_observation_turns WHERE turn_id = turns.id)
                    AS ambiguous
                FROM turns
                WHERE role = 'user' AND session_id = ? AND language IS ?
                ORDER BY id ASC
                """,
                (session_id, language),
            ).fetchall()
            if str(row["text"] or "").strip() == text
        ]
        rows = [
            row
            for row in connection.execute(
                """
                SELECT id, created_at, client_turn_id, text,
                    EXISTS (
                        SELECT 1 FROM ambiguous_observations WHERE observation_id = observation_inbox.id
                    ) AS ambiguous
                FROM observation_inbox
                WHERE session_id = ? AND language IS ?
                ORDER BY id ASC
                """,
                (session_id, language),
            ).fetchall()
            if str(row["text"] or "").strip() == text
        ]
        linked_rows: dict[int, int] = {
            int(link["observation_id"]): int(link["turn_id"])
            for link in connection.execute(
                """
                SELECT observation_sources.observation_id, observation_sources.turn_id
                FROM observation_sources
                JOIN turns ON turns.id = observation_sources.turn_id
                WHERE turns.session_id = ?
                """,
                (session_id,),
            )
        }
        linked_turns = {turn: row for row, turn in linked_rows.items()}

        def keyed_row(turn: sqlite3.Row) -> int | None:
            own = cast(str | None, turn["client_turn_id"])
            key = self._pending_turn_key(
                session_id, int(turn["id"]), str(turn["modality"]), own
            )
            names = [name for name in (key, own) if name is not None]
            if not names:
                return None
            found = connection.execute(
                f"SELECT id FROM observation_inbox WHERE client_turn_id IN ({','.join('?' for _ in names)})",  # noqa: S608 - placeholders only
                names,
            ).fetchone()
            return None if found is None else int(found["id"])

        own_turn = next((turn for turn in turns if int(turn["id"]) == source), None)
        own_key = (
            None
            if own_turn is None
            else self._pending_turn_key(
                session_id, source, str(own_turn["modality"]),
                cast(str | None, own_turn["client_turn_id"]),
            )
        )
        own_row = linked_turns.get(source)
        if own_row is not None and not any(
            int(row["id"]) == own_row
            and (row["client_turn_id"] is None or row["client_turn_id"] == own_key)
            for row in rows
        ):
            connection.execute("DELETE FROM observation_sources WHERE turn_id = ?", (source,))
            if own_key is not None:
                connection.execute(
                    "UPDATE observation_inbox SET client_turn_id = NULL "
                    "WHERE id = ? AND client_turn_id = ?",
                    (own_row, own_key),
                )
            del linked_rows[own_row]
            del linked_turns[source]
            own_row = None
        if own_row is None and own_turn is not None:
            own_row = keyed_row(own_turn)
        if own_row is not None:
            if own_key is not None and connection.execute(
                "SELECT 1 FROM observation_inbox WHERE client_turn_id = ?", (own_key,)
            ).fetchone() is None:
                connection.execute(
                    "UPDATE observation_inbox SET client_turn_id = ? "
                    "WHERE id = ? AND client_turn_id IS NULL",
                    (own_key, own_row),
                )
            connection.execute(
                "UPDATE turns SET observation_state = 'recorded' WHERE id = ?", (source,)
            )
            connection.execute(
                "INSERT OR IGNORE INTO observation_sources (observation_id, turn_id) VALUES (?, ?)",
                (own_row, source),
            )
            return True, own_row

        unowned = [
            row
            for row in rows
            if row["client_turn_id"] is None and int(row["id"]) not in linked_rows
        ]
        last_purge: str | None = None
        if privacy_history_exists(connection) and self._table_exists(
            connection, "privacy_purge_events"
        ):
            purge_row = connection.execute(
                "SELECT MAX(created_at) FROM privacy_purge_events"
            ).fetchone()
            last_purge = None if purge_row is None else cast(str | None, purge_row[0])
        open_turns: list[sqlite3.Row] = []
        settled_turns: list[sqlite3.Row] = []
        keyed_writes: dict[int, tuple[int, str]] = {}
        keyed_ids = {int(row["id"]) for row in rows if row["client_turn_id"] is not None}
        ambiguous_rows = [row for row in unowned if row["ambiguous"]]
        for turn in turns:
            turn_id = int(turn["id"])
            known_row = linked_turns.get(turn_id) or keyed_row(turn)
            if known_row is not None:
                if known_row in keyed_ids:
                    keyed_writes[turn_id] = known_row, str(turn["ts"])
                continue
            if turn["observation_state"] is None:
                open_turns.append(turn)
            elif turn["observation_state"] == "recorded" and (
                (turn["ambiguous"] and ambiguous_rows)
                or (turn["modality"] == "voice" and turn["client_turn_id"] is None)
            ) and (
                last_purge is None or str(turn["ts"]) >= last_purge
                or any(str(row["created_at"]) >= str(turn["ts"]) for row in unowned)
            ):
                settled_turns.append(turn)
        if not any(int(turn["id"]) == source for turn in open_turns):
            return False, None
        competing = sorted([*open_turns, *settled_turns], key=lambda turn: int(turn["id"]))
        competing_ids = {int(turn["id"]) for turn in competing}.union(keyed_writes)
        stamps = [str(turn["ts"]) for turn in turns if int(turn["id"]) in competing_ids]
        # A clock that moved back makes no turn's window trustworthy: any turn
        # may have written any of these rows.
        rolled_back = any(
            earlier > later for earlier, later in zip(stamps, stamps[1:], strict=False)
        ) or any(str(row["created_at"]) < min(stamps) for row in unowned)
        adjacency: dict[int, list[int]] = {
            int(turn["id"]): [
                int(row["id"])
                for row in (ambiguous_rows if turn["ambiguous"] else unowned)
                if rolled_back or str(row["created_at"]) >= str(turn["ts"])
            ]
            for turn in competing
        }
        keys = {
            int(turn["id"]): self._pending_turn_key(
                session_id,
                int(turn["id"]),
                str(turn["modality"]),
                cast(str | None, turn["client_turn_id"]),
            )
            for turn in open_turns
        }
        open_ids = [int(turn["id"]) for turn in open_turns]

        def record_ambiguous(turn_ids: Sequence[int]) -> None:
            values = [(turn_id,) for turn_id in turn_ids]
            connection.executemany(
                "INSERT OR IGNORE INTO ambiguous_observation_turns (turn_id) VALUES (?)",
                values,
            )
            connection.executemany(
                "UPDATE turns SET observation_state = 'recorded' WHERE id = ?",
                values,
            )

        size = _matching_size(adjacency, adjacency)
        assignable = {int(row["id"]) for row in unowned if not row["ambiguous"]}
        # An older retry could insert its keyed row even after writing an unkeyed
        # one. The later row proves delivery, but cannot prove who wrote the first.
        possibly_retried = {
            int(row["id"])
            for row in unowned
            if any(
                int(row["id"]) < keyed_id and (rolled_back or str(row["created_at"]) >= ts)
                for keyed_id, ts in keyed_writes.values()
            )
        }
        forced = [
            (turn_id, row_id)
            for turn_id in open_ids
            for row_id in adjacency[turn_id]
            if row_id in assignable and row_id not in possibly_retried
            and _matching_size(adjacency, adjacency, skip_edge=(turn_id, row_id)) < size
        ]
        taken = {row_id for _, row_id in forced}
        connection.executemany(
            "INSERT OR IGNORE INTO ambiguous_observations (observation_id) VALUES (?)",
            [(row_id,) for row_id in assignable - taken],
        )
        adopted: int | None = None
        for turn_id, row_id in forced:
            key = keys[turn_id]
            if key is not None:
                connection.execute(
                    "UPDATE observation_inbox SET client_turn_id = ? "
                    "WHERE id = ? AND client_turn_id IS NULL",
                    (key, row_id),
                )
            connection.execute(
                "INSERT OR IGNORE INTO observation_sources (observation_id, turn_id) VALUES (?, ?)",
                (row_id, turn_id),
            )
            connection.execute(
                "UPDATE turns SET observation_state = 'recorded' WHERE id = ?", (turn_id,),
            )
            if turn_id == source:
                adopted = row_id
        if adopted is not None:
            return True, adopted
        adopted_turns = {turn_id for turn_id, _ in forced}
        remaining = {
            turn_id: [row_id for row_id in rows_of if row_id not in taken]
            for turn_id, rows_of in adjacency.items()
            if turn_id not in adopted_turns
        }
        open_ids = [turn_id for turn_id in open_ids if turn_id in remaining]
        size = _matching_size(remaining, remaining)
        others = [turn_id for turn_id in remaining if turn_id != source]
        if _matching_size(remaining, others) == size:
            # Some maximum matching leaves this turn without a row: it inserts its
            # own. Turns whose whole component the rows still cover are done.
            for component in _components(remaining, others):
                if _matching_size(remaining, component) == len(component):
                    record_ambiguous([turn_id for turn_id in component if turn_id in open_ids])
            return False, None
        record_ambiguous(
            [
                turn_id
                for turn_id in open_ids
                if _matching_size(
                    remaining, [other for other in remaining if other != turn_id]
                )
                < size
            ]
        )
        return True, None

    @staticmethod
    def _pending_turn_key(
        session_id: str, turn_id: int, modality: str, client_turn_id: str | None
    ) -> str | None:
        """The key the turn's live writer uses; None for an unnamed voice turn."""
        if modality == "voice":
            return client_turn_id
        if (client_turn_id or "").startswith("webrtc-text:"):
            return client_turn_id
        return f"http-turn:{session_id}:{turn_id}"

    @staticmethod
    def observation_matches_turn(
        observation: Mapping[str, object], turn: Mapping[str, object]
    ) -> bool:
        """Whether an archived observation agrees with the turn it names."""
        sid, tid, own_key = turn.get("session_id"), turn.get("id"), turn.get("client_turn_id")
        if not isinstance(sid, str) or type(tid) is not int:
            return False
        key = observation.get("client_turn_id")
        return (
            observation.get("session_id") == sid
            and str(observation.get("text") or "").strip() == str(turn.get("text") or "").strip()
            and observation.get("language") == turn.get("language")
            and (
                key is None or key == UserModel._pending_turn_key(
                    sid, tid, str(turn.get("modality")), own_key if isinstance(own_key, str) else None,
                )
            )
        )

    def _drain_pending_turns_tx(
        self,
        connection: sqlite3.Connection,
        *,
        session_id: str | None = None,
        before_turn_id: int | None = None,
    ) -> int:
        """Record earlier pending turn observations in turn order inside the caller's write."""
        if before_turn_id is not None:
            rows = connection.execute(
                """
                SELECT id, session_id, text, language, modality, client_turn_id FROM turns
                WHERE role = 'user' AND observation_state = 'pending' AND id < ?
                ORDER BY id ASC
                """,
                (before_turn_id,),
            ).fetchall()
        elif session_id is not None:
            rows = connection.execute(
                """
                SELECT id, session_id, text, language, modality, client_turn_id FROM turns
                WHERE role = 'user' AND observation_state = 'pending' AND session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT id, session_id, text, language, modality, client_turn_id FROM turns
                WHERE role = 'user' AND observation_state = 'pending'
                ORDER BY id ASC
                """
            ).fetchall()
        if not rows:
            return 0
        from therapy.memory.store import ensure_observation_sources

        linked = ensure_observation_sources(connection)
        patterns = [
            str(row["value"])
            for row in connection.execute(
                "SELECT value FROM boundaries WHERE kind = 'never_store'"
            )
            if row["value"]
        ]
        drained = 0
        for row in rows:
            turn_id = int(row["id"])
            sid = str(row["session_id"])
            own_key = cast(str | None, row["client_turn_id"])
            key = self._pending_turn_key(sid, turn_id, str(row["modality"]), own_key)
            cleaned = str(row["text"] or "").strip()
            lowered = cleaned.casefold()
            if any(
                pattern.casefold() in lowered or boundary_matches(pattern, cleaned)
                for pattern in patterns
            ):
                _record_suppression("turn")
            elif (
                cleaned
                and len(cleaned) <= MAX_QUOTE_CHARS
                and connection.execute(
                    "SELECT 1 FROM sessions WHERE id = ?", (sid,)
                ).fetchone()
                is not None
                # An unnamed voice turn has no key to check; marking it recorded
                # in this transaction keeps it to one row.
                and (
                    key is None
                    or connection.execute(
                        "SELECT 1 FROM observation_inbox WHERE client_turn_id IN (?, ?)",
                        (key, own_key),
                    ).fetchone()
                    is None
                )
            ):
                inserted = connection.execute(
                    """
                    INSERT INTO observation_inbox
                        (session_id, text, language, client_turn_id, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(client_turn_id) WHERE client_turn_id IS NOT NULL
                    DO NOTHING
                    RETURNING id
                    """,
                    (sid, cleaned, row["language"], key, _utc_now()),
                ).fetchone()
                if inserted is not None and linked:
                    connection.execute(
                        "INSERT OR IGNORE INTO observation_sources (observation_id, turn_id) "
                        "VALUES (?, ?)",
                        (int(inserted["id"]), turn_id),
                    )
                drained += 1
            connection.execute(
                "UPDATE turns SET observation_state = 'recorded' WHERE id = ?",
                (turn_id,),
            )
        return drained

    def drain_pending_turn_observations(
        self,
        *,
        before_turn_id: int | None = None,
        expected_generation: str | None = None,
        busy_timeout_ms: int | None = None,
    ) -> int:
        """Deliver durable pending turn observations surviving crashes or retry exhaustion."""
        from therapy.database import owner_generation

        pending_rows: list[tuple[int, str, str, str | None, str, str | None]] = []
        effective_generation: str | None = expected_generation
        with self._connect() as connection, sqlite_busy_timeout(connection, busy_timeout_ms):
            connection.execute("BEGIN")
            try:
                if not self._has_observation_state(connection):
                    return 0
                read_generation = owner_generation(connection)
                if (
                    expected_generation is not None
                    and read_generation != expected_generation
                ):
                    return 0
                effective_generation = expected_generation or read_generation
                rows = connection.execute(
                    """
                    SELECT id, session_id, text, language, modality, client_turn_id FROM turns
                    WHERE role = 'user' AND observation_state = 'pending'
                      AND (? IS NULL OR id < ?)
                    ORDER BY id ASC
                    """,
                    (before_turn_id, before_turn_id),
                ).fetchall()
                for row in rows:
                    pending_rows.append(
                        (
                            int(row["id"]),
                            str(row["session_id"]),
                            str(row["text"] or ""),
                            str(row["language"]) if row["language"] is not None else None,
                            str(row["modality"]),
                            cast(str | None, row["client_turn_id"]),
                        )
                    )
            finally:
                if connection.in_transaction:
                    connection.rollback()
        # Each write first records every earlier pending turn in its own
        # transaction, so the inbox keeps turn order whichever writer runs first.
        drained = 0
        for tid, sid, text, lang, modality, own_key in pending_rows:
            self.add_observation(
                text,
                session_id=sid,
                language=lang,
                client_turn_id=self._pending_turn_key(sid, tid, modality, own_key),
                require_stored_session=True,
                expected_generation=effective_generation,
                source_turn_id=tid,
                require_pending_source_turn=True,
                busy_timeout_ms=busy_timeout_ms,
            )
            drained += 1
        return drained

    @staticmethod
    def synthesize_pending_turn_observations(
        raw_turns: Sequence[Mapping[str, object]],
        inbox_rows: Sequence[Mapping[str, object]],
        boundary_rows: Sequence[Mapping[str, object]],
        links: dict[int, int] | None = None,
    ) -> list[dict[str, object]]:
        """Materialize unresolved pending turn observations from one consistent snapshot.

        `links` receives each materialized observation id and the turn it came from.
        """
        existing_keys: set[str] = {
            str(row["client_turn_id"])
            for row in inbox_rows
            if row.get("client_turn_id") is not None
        }
        existing_ids: list[int] = [
            raw_id
            for row in inbox_rows
            if isinstance((raw_id := row.get("id")), int) and not isinstance(raw_id, bool)
        ]
        next_id = max(existing_ids, default=0) + 1
        suppressed_values = [
            str(row["value"])
            for row in boundary_rows
            if row.get("kind") == "never_store" and row.get("value")
        ]
        pending_turns = sorted(
            (
                turn
                for turn in raw_turns
                if turn.get("role") == "user"
                and turn.get("observation_state") == "pending"
                and type(turn.get("id")) is int
            ),
            key=lambda turn: cast(int, turn.get("id")),
        )
        synthesized: list[dict[str, object]] = []
        for turn in pending_turns:
            tid = cast(int, turn.get("id"))
            sid = turn.get("session_id")
            if not isinstance(sid, str):
                continue
            raw_key = turn.get("client_turn_id")
            own_key = raw_key if isinstance(raw_key, str) else None
            key = UserModel._pending_turn_key(sid, tid, str(turn.get("modality")), own_key)
            if (key is not None and key in existing_keys) or (
                own_key is not None and own_key in existing_keys
            ):
                continue
            cleaned = str(turn.get("text") or "").strip()
            if not cleaned or len(cleaned) > MAX_QUOTE_CHARS:
                continue
            lowered = cleaned.casefold()
            if any(
                val.casefold() in lowered or boundary_matches(val, cleaned)
                for val in suppressed_values
            ):
                continue
            if key is not None:
                existing_keys.add(key)
            synthesized.append(
                {
                    "id": next_id,
                    "session_id": sid,
                    "text": cleaned,
                    "language": turn.get("language"),
                    "client_turn_id": key,
                    "created_at": str(turn.get("ts") or _utc_now()),
                    "processed_at": None,
                    "distillation_run_id": None,
                }
            )
            if links is not None:
                links[next_id] = tid
            next_id += 1
        return synthesized

    def pending_observations(
        self,
        session_id: str | None = None,
        *,
        include_processed: bool = False,
        include_pending_sources: bool = False,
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
        from therapy.memory.store import observation_seal_current, observation_write

        def read(connection: sqlite3.Connection) -> list[dict[str, object]]:
            rows = [dict(row) for row in connection.execute(query, tuple(params))]
            if include_pending_sources:
                from therapy.memory.store import pending_distillation_sources

                sources = {
                    link["observation_id"]: link["turn_id"]
                    for link in pending_distillation_sources(connection, session_id)
                }
                for row in rows:
                    row["source_turn_id"] = sources.get(row["id"])
            return rows

        with self._connect() as connection:
            connection.execute("BEGIN")
            try:
                if not self._has_observation_state(connection) or observation_seal_current(
                    connection, self.data_dir,
                ):
                    return read(connection)
            finally:
                connection.rollback()
            with observation_write(connection, self.data_dir):
                return read(connection)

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
                connection.execute("BEGIN IMMEDIATE")
                expired = connection.execute(
                    "SELECT id, session_id, text, language, client_turn_id "
                    "FROM observation_inbox "
                    "WHERE processed_at IS NOT NULL AND processed_at < ?",
                    (threshold,),
                ).fetchall()
                linked = (
                    {
                        int(row[0])
                        for row in connection.execute(
                            "SELECT observation_id FROM observation_sources"
                        )
                    }
                    if self._table_exists(connection, "observation_sources")
                    else set[int]()
                )
                def group(row: sqlite3.Row) -> tuple[str, str, str | None]:
                    return (
                        str(row["session_id"]), str(row["text"] or "").strip(),
                        cast(str | None, row["language"]),
                    )

                open_groups: set[tuple[str, str, str | None]] = set()
                if self._has_observation_state(connection):
                    open_groups = {
                        group(row)
                        for row in connection.execute(
                            "SELECT session_id, text, language FROM turns "
                            "WHERE role = 'user' AND observation_state IS NULL"
                        )
                    }
                # An unowned row stays while a legacy turn of its words may still
                # settle against it. An expiring keyed retry can also be evidence
                # that an earlier unowned row has more than one possible writer.
                doomed: list[int] = []
                retired_retries: dict[tuple[str, str, str | None], int] = {}
                for row in expired:
                    row_id = int(row["id"])
                    cohort = group(row)
                    if row["client_turn_id"] is not None and cohort in open_groups:
                        retired_retries[cohort] = max(row_id, retired_retries.get(cohort, 0))
                    if row["client_turn_id"] is not None or row_id in linked or cohort not in open_groups:
                        doomed.append(row_id)
                if retired_retries:
                    from therapy.memory.store import ensure_observation_sources

                    ensure_observation_sources(connection)
                    connection.executemany(
                        "INSERT OR IGNORE INTO ambiguous_observations (observation_id) VALUES (?)",
                        [
                            (row_id,)
                            for row in connection.execute(
                                "SELECT id, session_id, text, language FROM observation_inbox "
                                "WHERE client_turn_id IS NULL AND id < ?",
                                (max(retired_retries.values()),),
                            )
                            if (row_id := int(row["id"])) not in linked
                            and row_id < retired_retries.get(group(row), 0)
                        ],
                    )
                for start in range(0, len(doomed), 500):
                    chunk = doomed[start : start + 500]
                    connection.execute(
                        f"DELETE FROM observation_inbox WHERE id IN ({','.join('?' for _ in chunk)})",  # noqa: S608 - placeholders only
                        chunk,
                    )
        return len(doomed)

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
            if not text or len(text) > MAX_QUOTE_CHARS or not language:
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
        raw_rationale = quote.get("rationale") if quote is not None else None
        rationale = raw_rationale.strip()[:1_000] if isinstance(raw_rationale, str) and raw_rationale.strip() else None
        if rationale and self._is_never_store_tx(connection, rationale):
            rationale = None
        # Missing dates on imported turns must not acquire the import date.
        observed_at = quote.get("observed_at") if quote is not None else None
        if observed_at is None:
            observed_at = "" if turn_id is not None else _utc_now()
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
                source_turn_id, observed_at, language, quote_text, rationale,
                source_state, extractor_version, evidence_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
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
                rationale,
                extractor_version,
                evidence_key,
            ),
        )
        return cursor.rowcount > 0

    def _refresh_counts(
        self, connection: sqlite3.Connection, claim_kind: ClaimKind, claim_id: int
    ) -> None:
        table = "nodes" if claim_kind == "node" else "edges"
        evidence = connection.execute(
            """
            SELECT id, source_session_id, source_turn_id, source_marker, source_state
            FROM claim_evidence
            WHERE claim_kind = ? AND claim_id = ?
            """,
            (claim_kind, claim_id),
        ).fetchall()
        total, auditable = _occurrence_counts(evidence)
        sessions = {row["source_session_id"] or row["source_marker"] for row in evidence}
        active_sessions = {
            row["source_session_id"] for row in evidence if row["source_state"] == "active"
        }
        connection.execute(
            f"""
            UPDATE {table}
            SET n_occurrences = ?, n_sessions = ?,
                n_auditable_occurrences = ?, n_auditable_sessions = ?
            WHERE id = ?
            """,
            (
                total,
                len(sessions - {None}),
                auditable,
                len(active_sessions - {None}),
                claim_id,
            ),
        )

    def _revalidation_due(self, type_: str, seen_at: str) -> str | None:
        days = {"thread": 14, "pattern": 56, "strategy": 90}.get(type_)
        if days is None:
            return None
        return (_parse_timestamp(seen_at) + timedelta(days=days)).isoformat()

    def _claim_dates(
        self, row: sqlite3.Row | None, node_type: str | None, now: str,
        quotes: list[GraphQuote], *, appended: bool, preserve_observed_at: bool = False,
    ) -> tuple[str, str, str | None]:
        first = str(row["first_seen"]) if row is not None else now
        last = now
        if appended or preserve_observed_at:
            # verify_quotes attaches source timestamps, independently of the extractor.
            dates = [
                _parse_timestamp(obs).astimezone(UTC)
                for q in quotes
                if isinstance((obs := q.get("observed_at")), str) and obs.strip()
            ]
            if dates:
                latest = max(dates)
                first = min(dates).isoformat()
                last = latest.isoformat()
                if row is not None:
                    if row["user_edited"] or row["source"] == "user-stated":
                        first = str(row["first_seen"])
                    else:
                        first = min(first, str(row["first_seen"]), key=_parse_timestamp)
                    if latest <= _parse_timestamp(str(row["last_seen"])):
                        return first, str(row["last_seen"]), row["revalidation_due_at"]
        due = (
            self._revalidation_due(node_type, last)
            if node_type is not None
            else (_parse_timestamp(last) + timedelta(days=56)).isoformat()
        )
        return first, last, due

    def upsert_node(
        self,
        type_: str,
        statement: str,
        *,
        source: str = "conversation",
        quotes: list[GraphQuote] | None = None,
        session_id: str | None = None,
        never_initiate: bool = False,
        sensitivity: Literal["normal", "crisis"] = "normal",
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
                sensitivity=sensitivity,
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
        sensitivity: Literal["normal", "crisis"] = "normal",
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
                    sensitivity=sensitivity,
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
        sensitivity: Literal["normal", "crisis"] = "normal",
        extractor_version: str,
        evidence_key: str | None,
        direct: bool,
        appended: bool = False,
        preserve_observed_at: bool = False,
        drop_rejected: bool = False,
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
        first, last, due = self._claim_dates(
            row,
            node_type,
            now,
            quotes,
            appended=appended,
            preserve_observed_at=preserve_observed_at,
        )
        sens_value: Literal["normal", "crisis"] = "crisis" if sensitivity == "crisis" else "normal"
        if row is None:
            status = "confirmed" if direct else "observation"
            cursor = connection.execute(
                """
                INSERT INTO nodes (
                    type, statement, statement_key, status, source,
                    never_initiate, sensitivity, user_edited, first_seen, last_seen,
                    revalidation_due_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    node_type,
                    statement,
                    normalize_statement(statement),
                    status,
                    source,
                    int(never_initiate),
                    sens_value,
                    first,
                    last,
                    due,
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
            row_status = str(row["status"])
            reopened = False
            if drop_rejected and row_status == "rejected":
                return None
            if not direct and row_status == "needs_revalidation":
                prior_terminal = connection.execute(
                    """
                    SELECT to_status FROM lifecycle_events
                    WHERE claim_kind = 'node' AND claim_id = ?
                      AND to_status IN ('proposed', 'confirmed', 'rejected')
                    """,
                    (node_id,),
                ).fetchall()
                prior_statuses = {str(item["to_status"]) for item in prior_terminal}
                if drop_rejected and "rejected" in prior_statuses:
                    return None
                if not prior_statuses and (
                    due is None or _parse_timestamp(due) > _parse_timestamp(now)
                ):
                    status = "observation"
                    reopened = True
                else:
                    status = row_status
            else:
                status = "confirmed" if direct else row_status
            source_value = "user-stated" if direct else str(row["source"])
            prev_never_initiate = int(bool(row["never_initiate"]))
            next_never_initiate = int(never_initiate or bool(row["never_initiate"]))
            existing_sens = str(row["sensitivity"]) if "sensitivity" in row.keys() else "normal"
            next_sens = "crisis" if (existing_sens == "crisis" or sens_value == "crisis") else "normal"
            connection.execute(
                """
                UPDATE nodes SET first_seen = ?, last_seen = ?, never_initiate = ?,
                    sensitivity = ?, status = ?, source = ?, revalidation_due_at = ?
                WHERE id = ?
                """,
                (
                    first,
                    last,
                    next_never_initiate,
                    next_sens,
                    status,
                    source_value,
                    due,
                    node_id,
                ),
            )
            if (
                next_never_initiate != prev_never_initiate
                or reopened
                or (direct and row_status != "confirmed")
            ):
                from therapy.database import bump_owner_memory_revision

                bump_owner_memory_revision(connection)
            if reopened:
                self._record_event(
                    connection,
                    "node",
                    node_id,
                    "needs_revalidation",
                    "observation",
                    "reopened",
                    session_id=session_id,
                )
            elif direct and row_status != "confirmed":
                self._record_event(
                    connection,
                    "node",
                    node_id,
                    row_status,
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
        appended: bool = False,
        preserve_observed_at: bool = False,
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
        first, last, due = self._claim_dates(
            row,
            None,
            now,
            quotes,
            appended=appended,
            preserve_observed_at=preserve_observed_at,
        )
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
                    first,
                    last,
                    due,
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
                UPDATE edges SET first_seen = ?, last_seen = ?, status = ?, source = ?,
                    revalidation_due_at = ? WHERE id = ?
                """,
                (
                    first,
                    last,
                    status,
                    source_value,
                    due,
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
        expected_run_id: str | None = None,
        on_dropped_edge: Callable[[DroppedEdgeReason], None] | None = None,
        preserve_observed_at: bool = False,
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
                expected_run_id=expected_run_id,
                on_dropped_edge=on_dropped_edge,
                preserve_observed_at=preserve_observed_at,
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
        expected_run_id: str | None,
        on_dropped_edge: Callable[[DroppedEdgeReason], None] | None,
        preserve_observed_at: bool = False,
    ) -> tuple[str, list[int], list[int]]:
        """Atomically apply validated candidates, evidence, and inbox consumption."""
        if not session_id:
            raise ValueError("session_id is required for distillation")
        if not extractor_version or len(extractor_version) > 200:
            raise ValueError("extractor_version must contain 1..200 characters")
        run_id = expected_run_id or self._begin_distillation_run(session_id, extractor_version)
        try:
            with self._connect() as connection:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    self._require_lease(
                        connection,
                        None if lease_g is None else SessionLease(session_id, lease_g),
                    )
                    locked_run = connection.execute(
                        "SELECT state, result_json FROM distillation_runs "
                        "WHERE id = ? AND session_id = ? AND extractor_version = ?",
                        (run_id, session_id, extractor_version),
                    ).fetchone()
                    if locked_run is None:
                        raise ValueError("distillation run no longer exists")
                    succeeded = locked_run["state"] == "succeeded"
                    placeholders = ",".join("?" for _ in inbox_ids)
                    if inbox_ids:
                        rows = connection.execute(
                            f"SELECT processed_at, distillation_run_id FROM observation_inbox "
                            f"WHERE id IN ({placeholders}) AND session_id = ?",
                            (*inbox_ids, session_id),
                        ).fetchall()
                        if len(rows) != len(set(inbox_ids)):
                            raise ValueError("inbox rows must belong to the session")
                        if all(row["processed_at"] is None for row in rows):
                            succeeded = False
                        elif not succeeded or not all(
                            row["distillation_run_id"] == run_id for row in rows
                        ):
                            raise ValueError("distillation inbox changed during extraction")
                    if succeeded:
                        locked_result = json.loads(
                            str(locked_run["result_json"] or "{}")
                        )
                        return (
                            run_id,
                            [int(item) for item in locked_result.get("node_ids", [])],
                            [int(item) for item in locked_result.get("edge_ids", [])],
                        )
                    batch_key = f"{run_id}:{min(inbox_ids)}" if inbox_ids else run_id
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
                        if candidate.get("resolution_dropped"):
                            continue
                        try:
                            statement = self._validate_content(
                                str(candidate["statement"]), quotes
                            )
                        except PermissionError:
                            _record_suppression("node")
                            continue
                        resolved_id = candidate.get("resolved_target_id")
                        resolved_stmt = candidate.get("resolved_target_statement")
                        if isinstance(resolved_id, int) and not isinstance(resolved_id, bool):
                            node_id, outcome = self._merge_resolved_node_tx(
                                connection,
                                target_id=resolved_id,
                                expected_statement=str(resolved_stmt or ""),
                                candidate_type=canonical_node_type(str(candidate["type"])),
                                candidate_statement=statement,
                                quotes=quotes,
                                session_id=session_id,
                                never_initiate=bool(candidate.get("never_initiate", False)),
                                extractor_version=extractor_version,
                                evidence_key=f"{batch_key}:node:{index}",
                                appended=locked_run["state"] == "succeeded",
                                preserve_observed_at=preserve_observed_at,
                            )
                            from therapy.observability import telemetry

                            telemetry.record_metric(
                                "therapy_distillation_resolutions_total",
                                1,
                                {"outcome": outcome},
                            )
                            if node_id is None:
                                continue
                            node_ids.append(node_id)
                            references[normalize_statement(statement)] = node_id
                            if resolved_stmt:
                                references[normalize_statement(str(resolved_stmt))] = node_id
                            for alias in cast(
                                Sequence[Mapping[str, object]], candidate.get("aliases", [])
                            ):
                                alias_text = str(alias.get("text", "")).strip()
                                if alias_text:
                                    references[normalize_statement(alias_text)] = node_id
                            continue
                        node_sens: Literal["normal", "crisis"] = (
                            "crisis" if candidate.get("sensitivity") == "crisis" else "normal"
                        )
                        node_id = self._upsert_node_tx(
                            connection,
                            canonical_node_type(str(candidate["type"])),
                            statement,
                            source="conversation",
                            quotes=quotes,
                            session_id=session_id,
                            never_initiate=bool(candidate.get("never_initiate", False)),
                            sensitivity=node_sens,
                            extractor_version=extractor_version,
                            evidence_key=f"{batch_key}:node:{index}",
                            direct=False,
                            appended=locked_run["state"] == "succeeded",
                            preserve_observed_at=preserve_observed_at,
                            drop_rejected=True,
                        )
                        if node_id is None:
                            continue
                        node_ids.append(node_id)
                        references[normalize_statement(statement)] = node_id
                        raw_opposites = candidate.get("opposite_target_ids")
                        if isinstance(raw_opposites, Sequence) and not isinstance(raw_opposites, str):
                            for opp_id in cast(Sequence[object], raw_opposites):
                                if isinstance(opp_id, int) and not isinstance(opp_id, bool) and opp_id != node_id:
                                    self._mark_contradicted_tx(
                                        connection, opp_id, session_id=session_id, contradicting_node_id=node_id
                                    )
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
                            evidence_key=f"{batch_key}:edge:{index}",
                            direct=False,
                            appended=locked_run["state"] == "succeeded",
                            preserve_observed_at=preserve_observed_at,
                        )
                        if edge_id is not None:
                            edge_ids.append(edge_id)
                    if endpoint_errors and len(endpoint_errors) == len(candidates):
                        raise endpoint_errors[0]
                    if inbox_ids:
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
            self.fail_distillation_run(run_id, error)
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

    def node_had_status(self, node_id: int, status: str) -> bool:
        """Return True when `node_id` has ever transitioned to `status` in lifecycle_events."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1 FROM lifecycle_events
                WHERE claim_kind = 'node' AND claim_id = ? AND to_status = ?
                LIMIT 1
                """,
                (node_id, status),
            ).fetchone()
        return row is not None

    def resolution_candidates(self, node_type: str) -> list[dict[str, object]]:
        """Return non-superseded nodes compatible with `node_type` for claim resolution."""
        allowed_types = compatible_resolution_types(node_type)
        placeholders = ", ".join("?" for _ in allowed_types)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT id, type, statement, statement_key, status, first_seen
                FROM nodes
                WHERE type IN ({placeholders}) AND status != 'superseded'
                ORDER BY first_seen ASC, id ASC
                """,
                allowed_types,
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "type": str(row["type"]),
                "statement": str(row["statement"]),
                "statement_key": str(row["statement_key"]),
                "status": str(row["status"]),
                "first_seen": str(row["first_seen"]),
            }
            for row in rows
        ]

    def candidate_blocked_for_resolution(
        self, node_type: str, statement: str, quotes: Sequence[GraphQuote]
    ) -> bool:
        """Return whether tombstone or never_store rules block a candidate before resolution."""
        allowed_types = compatible_resolution_types(node_type)
        with self._connect() as connection:
            if self._is_never_store_tx(connection, statement, quotes):
                return True
            return any(
                self._is_tombstoned(
                    connection, "node", self._node_signature(compatible_type, statement)
                )
                for compatible_type in allowed_types
            )

    def _merge_resolved_node_tx(
        self,
        connection: sqlite3.Connection,
        *,
        target_id: int,
        expected_statement: str,
        candidate_type: str,
        candidate_statement: str,
        quotes: list[GraphQuote],
        session_id: str | None,
        never_initiate: bool,
        extractor_version: str,
        evidence_key: str,
        appended: bool,
        preserve_observed_at: bool = False,
    ) -> tuple[int | None, Literal["merged", "dropped_rejected", "dropped_changed"]]:
        """Fail-closed attachment of candidate quotes onto an existing resolved node."""
        if self._is_never_store_tx(connection, candidate_statement, quotes):
            _record_suppression("node")
            return None, "dropped_changed"
        allowed_types = compatible_resolution_types(candidate_type)
        if any(
            self._is_tombstoned(
                connection,
                "node",
                self._node_signature(compatible_type, candidate_statement),
            )
            for compatible_type in allowed_types
        ):
            return None, "dropped_changed"
        row = connection.execute("SELECT * FROM nodes WHERE id = ?", (target_id,)).fetchone()
        if row is None:
            return None, "dropped_changed"
        status = str(row["status"])
        if status == "rejected":
            return None, "dropped_rejected"
        if (
            status == "superseded"
            or str(row["type"]) not in allowed_types
            or (expected_statement and str(row["statement"]) != expected_statement)
        ):
            return None, "dropped_changed"
        now = _utc_now()
        first, last, due = self._claim_dates(
            row,
            str(row["type"]),
            now,
            quotes,
            appended=appended,
            preserve_observed_at=preserve_observed_at,
        )
        next_status = status
        reopened = False
        if status == "needs_revalidation":
            prior_terminal = connection.execute(
                """
                SELECT to_status FROM lifecycle_events
                WHERE claim_kind = 'node' AND claim_id = ?
                  AND to_status IN ('proposed', 'confirmed', 'rejected')
                """,
                (target_id,),
            ).fetchall()
            prior_statuses = {str(item["to_status"]) for item in prior_terminal}
            if "rejected" in prior_statuses:
                return None, "dropped_rejected"
            if not prior_statuses and (
                due is None or _parse_timestamp(due) > _parse_timestamp(now)
            ):
                next_status = "observation"
                reopened = True
        prev_never_initiate = int(bool(row["never_initiate"]))
        next_never_initiate = int(never_initiate or bool(row["never_initiate"]))
        connection.execute(
            """
            UPDATE nodes SET first_seen = ?, last_seen = ?, never_initiate = ?,
                status = ?, revalidation_due_at = ?
            WHERE id = ?
            """,
            (first, last, next_never_initiate, next_status, due, target_id),
        )
        if next_never_initiate != prev_never_initiate or reopened:
            from therapy.database import bump_owner_memory_revision

            bump_owner_memory_revision(connection)
        if reopened:
            self._record_event(
                connection,
                "node",
                target_id,
                "needs_revalidation",
                "observation",
                "reopened",
                session_id=session_id,
            )
        inserted_evidence_ids: list[str] = []
        for idx, quote in enumerate(quotes):
            item_key = f"{evidence_key}:q{idx}"
            inserted = self._insert_evidence(
                connection,
                claim_kind="node",
                claim_id=target_id,
                source_type="conversation",
                session_id=session_id,
                quote=quote,
                extractor_version=extractor_version,
                evidence_key=item_key,
            )
            if inserted:
                ev_row = connection.execute(
                    "SELECT id FROM claim_evidence WHERE claim_kind = 'node' AND claim_id = ? AND evidence_key = ?",
                    (target_id, item_key),
                ).fetchone()
                if ev_row is not None:
                    inserted_evidence_ids.append(str(ev_row["id"]))
        self._refresh_counts(connection, "node", target_id)
        self._record_event(
            connection,
            "node",
            target_id,
            status,
            next_status,
            "merged",
            session_id=session_id,
            details={"evidence_ids": inserted_evidence_ids},
        )
        return target_id, "merged"

    def _mark_contradicted_tx(
        self,
        connection: sqlite3.Connection,
        target_id: int,
        *,
        session_id: str | None,
        contradicting_node_id: int,
    ) -> None:
        """Move an observation or proposed claim to needs_revalidation on contradiction."""
        row = connection.execute(
            "SELECT status FROM nodes WHERE id = ?", (target_id,)
        ).fetchone()
        if row is None:
            return
        status = str(row["status"])
        if status not in {"observation", "proposed"}:
            return
        connection.execute(
            "UPDATE nodes SET status = 'needs_revalidation' WHERE id = ?",
            (target_id,),
        )
        self._record_event(
            connection,
            "node",
            target_id,
            status,
            "needs_revalidation",
            "contradicted",
            session_id=session_id,
            details={"contradicting_node_id": contradicting_node_id},
        )
        from therapy.database import bump_owner_memory_revision

        bump_owner_memory_revision(connection)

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
        if evidence:
            node["n_occurrences"], node["n_auditable_occurrences"] = _occurrence_counts(evidence)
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
        if evidence:
            edge["n_occurrences"], edge["n_auditable_occurrences"] = _occurrence_counts(evidence)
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

    def record_crisis_arc(
        self,
        session_id: str,
        severity: Literal["resolved_low", "heavy_crisis", "acute_crisis"],
        *,
        recorded_at: str | None = None,
        source: str = "core_arc",
        summary_note: str | None = None,
    ) -> None:
        """Persist one conversation's crisis arc assessment."""
        stamp = recorded_at or _utc_now()
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO crisis_arcs (session_id, severity, recorded_at, source, summary_note)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    severity = excluded.severity,
                    recorded_at = excluded.recorded_at,
                    source = excluded.source,
                    summary_note = COALESCE(excluded.summary_note, crisis_arcs.summary_note)
                """,
                (session_id, severity, stamp, source, summary_note),
            )

    def recent_crisis_arcs(self, *, since_iso: str | None = None) -> list[dict[str, object]]:
        """Return crisis arc records, newest first."""
        with self._connect() as connection:
            if since_iso is not None:
                rows = connection.execute(
                    "SELECT * FROM crisis_arcs WHERE recorded_at >= ? ORDER BY recorded_at DESC",
                    (since_iso,),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM crisis_arcs ORDER BY recorded_at DESC LIMIT 50"
                ).fetchall()
        return [dict(row) for row in rows]

    def mark_caring_followup_sent(
        self, session_id: str, *, sent_at: str | None = None
    ) -> bool:
        """Record that the 24h caring check-in was delivered for `session_id`."""
        stamp = sent_at or _utc_now()
        with self._connect() as connection, connection:
            cursor = connection.execute(
                """
                UPDATE crisis_arcs
                SET caring_followup_sent_at = ?
                WHERE session_id = ? AND caring_followup_sent_at IS NULL
                """,
                (stamp, session_id),
            )
        return cursor.rowcount > 0

    def crisis_sensitive_nodes(self) -> list[GraphNode]:
        """Return active nodes stored under the dedicated `sensitivity='crisis'` track."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM nodes
                WHERE sensitivity = 'crisis'
                  AND status NOT IN ('rejected', 'superseded')
                ORDER BY last_seen DESC, id DESC
                """
            ).fetchall()
        return [self._shape_node(row) for row in rows]

    def set_claim_never_initiate(
        self, claim_kind: ClaimKind, claim_id: int, enabled: bool
    ) -> bool:
        """Toggle the per-theme never_initiate flag (reversible Limits entry)."""
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if claim_kind == "node":
                cursor = connection.execute(
                    "UPDATE nodes SET never_initiate = ? WHERE id = ?",
                    (int(enabled), claim_id),
                )
            else:
                edge = connection.execute(
                    "SELECT src FROM edges WHERE id = ?", (claim_id,)
                ).fetchone()
                if edge is None:
                    return False
                cursor = connection.execute(
                    "UPDATE nodes SET never_initiate = ? WHERE id = ?",
                    (int(enabled), int(edge["src"])),
                )
            if cursor.rowcount == 0:
                return False
            from therapy.database import bump_owner_memory_revision

            bump_owner_memory_revision(connection)
        return True

    def muted_themes(self) -> list[dict[str, object]]:
        """Return themes muted via per-theme never_initiate, labelled with verbatim quotes."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, type, statement, status, last_seen
                FROM nodes
                WHERE never_initiate = 1 AND status != 'superseded'
                ORDER BY last_seen DESC, id DESC
                """
            ).fetchall()
            node_ids = [int(row["id"]) for row in rows]
            ev_map = self._bulk_evidence(connection, "node", node_ids)
        themes: list[dict[str, object]] = []
        for row in rows:
            nid = int(row["id"])
            quotes = [
                str(ev["quote_text"]).strip()
                for ev in ev_map.get(nid, [])
                if ev.get("source_state") == "active"
                and isinstance(ev.get("quote_text"), str)
                and str(ev["quote_text"]).strip()
            ][:3]
            themes.append(
                {
                    "claim_kind": "node",
                    "claim_id": nid,
                    "type": str(row["type"]),
                    "statement": str(row["statement"]),
                    "status": str(row["status"]),
                    "quotes": quotes,
                }
            )
        return themes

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

    @contextmanager
    def translation_snapshot(
        self, items: Sequence[tuple[ClaimKind, int, str]], *, write: bool = False,
    ) -> Generator[tuple[sqlite3.Connection, tuple[str, int, int] | None]]:
        """Fence display reads and publication against the exact live claims."""
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            for kind, claim_id, statement in items:
                query = (
                    "SELECT statement FROM nodes WHERE id = ?" if kind == "node"
                    else "SELECT statement FROM edges WHERE id = ?"
                )
                row = connection.execute(query, (claim_id,)).fetchone()
                if row is None or row[0] != statement or self._is_never_store_tx(connection, statement):
                    yield connection, None
                    return
            yield connection, owner_memory_revision(connection)

    def check_statements(
        self, items: Sequence[tuple[ClaimKind, int, str]],
    ) -> tuple[str, int, int] | None:
        with self.translation_snapshot(items) as (_, revision):
            return revision

    def release_translation(self, lease: str) -> None:
        with self._connect() as connection, connection:
            connection.execute("DELETE FROM memory_translations WHERE lease = ?", (lease,))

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
        if not include_evidence:
            query = """
                SELECT nodes.*, latest.observed_at AS latest_source_at,
                       latest.source_session_id AS latest_source_session_id
                FROM nodes LEFT JOIN claim_evidence AS latest ON latest.id = (
                    SELECT id FROM claim_evidence
                    WHERE claim_kind = 'node' AND claim_id = nodes.id
                      AND source_state = 'active' AND source_turn_id IS NOT NULL
                      AND quote_text IS NOT NULL
                    ORDER BY observed_at DESC, id DESC LIMIT 1
                )
            """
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
        query += " ORDER BY nodes.id"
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
        expected_last_seen: str | None = None,
        expected_statement: str | None = None,
        dismiss_proposals: bool = False,
    ) -> bool:
        """Apply an owner edit and record its bounded mutation outcome."""
        try:
            changed = self._edit_node(
                node_id,
                statement=statement,
                never_initiate=never_initiate,
                expected_last_seen=expected_last_seen,
                expected_statement=expected_statement, dismiss_proposals=dismiss_proposals,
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
        expected_last_seen: str | None = None,
        expected_statement: str | None = None,
        dismiss_proposals: bool = False,
    ) -> bool:
        """Apply authoritative owner edit, tombstoning prior identity."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM nodes WHERE id = ?", (node_id,)
                ).fetchone()
                if row is None or not _matches_card(row, (expected_statement, expected_last_seen)):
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
                        raise DuplicateClaimError(
                            "edited statement conflicts with existing node"
                        )
                from therapy.knowledge.insight import InsightService

                if dismiss_proposals:
                    InsightService.dismiss_for_edit(connection, "node", node_id)
                derived.withdraw(connection, claim=("node", node_id))
                if statement is not None:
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

    def edit_edge(
        self, edge_id: int, *, statement: str, expected_last_seen: str | None = None,
        expected_statement: str | None = None,
        dismiss_proposals: bool = False,
    ) -> bool:
        """Apply an owner edge edit and record its bounded mutation outcome."""
        try:
            changed = self._edit_edge(
                edge_id, statement=statement, expected_last_seen=expected_last_seen,
                expected_statement=expected_statement, dismiss_proposals=dismiss_proposals,
            )
        except (PermissionError, ValueError, sqlite3.IntegrityError):
            _record_graph_mutation("edit", "rejected")
            raise
        except Exception as error:
            _record_graph_mutation("edit", _graph_error_outcome(error))
            raise
        _record_graph_mutation("edit", "success" if changed else "rejected")
        return changed

    def _edit_edge(
        self, edge_id: int, *, statement: str, expected_last_seen: str | None = None,
        expected_statement: str | None = None,
        dismiss_proposals: bool = False,
    ) -> bool:
        """Apply authoritative owner edit to an edge claim."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM edges WHERE id = ?", (edge_id,)
                ).fetchone()
                if row is None or not _matches_card(row, (expected_statement, expected_last_seen)):
                    return False
                try:
                    new_statement = self._validate_content(statement, [])
                except PermissionError:
                    _record_suppression("edge")
                    return False
                if self._is_never_store_tx(connection, new_statement):
                    _record_suppression("edge")
                    return False
                if connection.execute(
                    "SELECT 1 FROM edges WHERE src=? AND dst=? AND type=? AND statement_key=? AND id!=?",
                    (row["src"], row["dst"], row["type"], normalize_statement(new_statement), edge_id),
                ).fetchone():
                    raise DuplicateClaimError("edited statement conflicts with existing edge")
                from therapy.knowledge.insight import InsightService

                if dismiss_proposals:
                    InsightService.dismiss_for_edit(connection, "edge", edge_id)
                derived.withdraw(connection, claim=("edge", edge_id))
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

    def delete_edge(self, edge_id: int, *, expected: ClaimVersion | None = None) -> bool:
        """Delete an edge and record its bounded mutation outcome."""
        try:
            changed = self._delete_edge(edge_id, expected=expected)
        except Exception as error:
            _record_graph_mutation("delete", _graph_error_outcome(error))
            raise
        _record_graph_mutation("delete", "success" if changed else "rejected")
        return changed

    def _delete_edge(self, edge_id: int, *, expected: ClaimVersion | None = None) -> bool:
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
                if row is None or not _matches_card(row, expected):
                    return False
                derived.withdraw(connection, claim=("edge", edge_id))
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
                self._withhold_sources(connection, "edge", edge_id)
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

    def delete_node(self, node_id: int, *, expected: ClaimVersion | None = None) -> bool:
        """Delete a node and record its bounded mutation outcome."""
        try:
            changed = self._delete_node(node_id, expected=expected)
        except Exception as error:
            _record_graph_mutation("delete", _graph_error_outcome(error))
            raise
        _record_graph_mutation("delete", "success" if changed else "rejected")
        return changed

    def _delete_node(self, node_id: int, *, expected: ClaimVersion | None = None) -> bool:
        """Delete node/incident edges and write privacy-safe tombstones."""
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM nodes WHERE id = ?", (node_id,)
                ).fetchone()
                if row is None or not _matches_card(row, expected):
                    return False
                derived.withdraw(connection, claim=("node", node_id))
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
                    self._withhold_sources(connection, "edge", int(edge["id"]))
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
                self._withhold_sources(connection, "node", node_id)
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
        return self.judgment_snapshot()[1]

    def judgment_snapshot(
        self,
    ) -> tuple[tuple[str, int, int], list[tuple[ClaimKind, GraphNode | GraphEdge, list[str]]]]:
        self.revalidate_stale()
        results: list[tuple[ClaimKind, GraphNode | GraphEdge, list[str]]] = []
        with self._connect() as connection:
            connection.execute("BEGIN")
            try:
                revision = owner_memory_revision(connection)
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
        return revision, results

    def _propose(
        self,
        claim_kind: ClaimKind,
        claim_id: int,
        lease: SessionLease | None,
        *,
        expected_evidence_ids: Sequence[str] | None = None,
        expected_revision: tuple[str, int, int] | None = None,
    ) -> bool:
        table = "nodes" if claim_kind == "node" else "edges"
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                self._require_lease(connection, lease)
                if expected_revision is not None and owner_memory_revision(connection) != expected_revision:
                    return False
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
                # Older archives counted quote spans. Recheck the floor under the write lease.
                self._refresh_counts(connection, claim_kind, claim_id)
                row = connection.execute(
                    f"SELECT * FROM {table} WHERE id = ?", (claim_id,)
                ).fetchone()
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
                        if int(details.get("evidence_count", -1)) >= int(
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
        if "evidence_ids" in details:
            recorded_ids = [str(item) for item in details["evidence_ids"]]
            return recorded_ids != current_ids
        return int(details.get("evidence_count", -1)) != int(
            claim["n_auditable_occurrences"]
        )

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
        expected_revision: tuple[str, int, int] | None = None,
    ) -> bool:
        """Durably record negative longitudinal judgment for the observed evidence snapshot."""
        table = "nodes" if claim_kind == "node" else "edges"
        with self._connect() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                self._require_lease(connection, lease)
                if expected_revision is not None and owner_memory_revision(connection) != expected_revision:
                    return False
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
        expected_revision: tuple[str, int, int] | None = None,
    ) -> bool:
        """Compatibility alias for evidence-gated node proposal."""
        return self._propose(
            "node", node_id, lease, expected_evidence_ids=expected_evidence_ids,
            expected_revision=expected_revision,
        )

    def propose_edge(
        self,
        edge_id: int,
        *,
        lease: SessionLease | None = None,
        expected_evidence_ids: Sequence[str] | None = None,
        expected_revision: tuple[str, int, int] | None = None,
    ) -> bool:
        """Propose eligible edge after explicit longitudinal judgment."""
        return self._propose(
            "edge", edge_id, lease, expected_evidence_ids=expected_evidence_ids,
            expected_revision=expected_revision,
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
        observation_statement: str | None = None,
        expected: ClaimVersion | None = None,
        raise_endpoint_error: bool = False,
    ) -> bool:
        """Resolve one claim + validation evidence inside a caller-owned transaction."""
        table = "nodes" if claim_kind == "node" else "edges"
        row = connection.execute(
            f"SELECT * FROM {table} WHERE id = ?", (claim_id,)
        ).fetchone()
        allowed_from = (
            {"proposed"}
            if require_proposed
            else {"proposed", "needs_revalidation"}
        )
        if observation_statement is not None:
            if require_proposed or row is None or row["statement"] != observation_statement:
                return False
            allowed_from = {"observation"}
        if row is None or not _matches_card(row, expected) or str(row["status"]) not in allowed_from:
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
                if require_proposed
                else {"rejected", "superseded"}
            )
            if (
                src is None
                or dst is None
                or str(src["status"]) in disallowed
                or str(dst["status"]) in disallowed
            ):
                if raise_endpoint_error:
                    raise EndpointUnavailableError("Connected memory is no longer active")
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
                f"UPDATE {table} SET status = ?, last_seen = ?, revalidation_due_at = NULL WHERE id = ?",
                (target, now, claim_id),
            )
        if target == "rejected":
            derived.withdraw(connection, claim=(claim_kind, claim_id))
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

    def resolve_claim(
        self,
        claim_kind: ClaimKind,
        claim_id: int,
        target: Literal["confirmed", "rejected"],
        *,
        session_id: str | None,
        delivery_id: str | None,
        observation_statement: str | None = None,
        expected: ClaimVersion | None = None,
        raise_endpoint_error: bool = False,
    ) -> bool:
        release_same_thread_handoff()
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
                    observation_statement=observation_statement,
                    raise_endpoint_error=raise_endpoint_error,
                    expected=expected,
                )

    def review_observation(
        self,
        claim_kind: ClaimKind,
        claim_id: int,
        target: Literal["confirmed", "rejected"],
        statement: str,
        *,
        expected_last_seen: str | None = None,
        raise_endpoint_error: bool = False,
    ) -> bool:
        """Only resolve the observation the owner actually reviewed."""
        return self.resolve_claim(
            claim_kind,
            claim_id,
            target,
            session_id=None,
            delivery_id=None,
            observation_statement=statement,
            raise_endpoint_error=raise_endpoint_error,
            expected=(statement, expected_last_seen),
        )

    def confirm_node(
        self,
        node_id: int,
        *,
        session_id: str | None = None,
        delivery_id: str | None = None,
    ) -> bool:
        """Confirm only the proposed node explicitly raised to owner."""
        return self.resolve_claim(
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
        return self.resolve_claim(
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
        return self.resolve_claim(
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
        return self.resolve_claim(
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
            due = ("revalidation_due_at <= ? AND status IN ('observation','proposed','confirmed')")
            if not connection.execute(
                f"SELECT 1 FROM nodes WHERE {due} UNION ALL SELECT 1 FROM edges WHERE {due} LIMIT 1",
                (current.isoformat(), current.isoformat()),
            ).fetchone():
                return 0
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                for table, kind in (("nodes", "node"), ("edges", "edge")):
                    rows = connection.execute(
                        f"""
                        SELECT id, status FROM {table}
                        WHERE {due}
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
                connection.execute("BEGIN IMMEDIATE")
                rows = connection.execute(
                    """
                    SELECT id, claim_kind, claim_id, quote_text FROM claim_evidence
                    WHERE source_session_id = ? AND (? OR source_state != 'deleted')
                    """,
                    (session_id, remove_derived),
                ).fetchall()
                derived.withdraw(connection, session=session_id)
                deleted_evidence_ids: set[str] = set()
                for row in rows:
                    deleted_evidence_ids.add(str(row["id"]))
                    affected.add(
                        (cast(ClaimKind, row["claim_kind"]), int(row["claim_id"]))
                    )
                    if row["claim_kind"] == "node" and row["quote_text"]:
                        alias_key = normalize_statement(str(row["quote_text"]))
                        if alias_key:
                            connection.execute(
                                "DELETE FROM node_aliases WHERE node_id = ? AND alias_key = ?",
                                (int(row["claim_id"]), alias_key),
                            )
                    if remove_derived:
                        connection.execute(
                            "DELETE FROM claim_evidence WHERE id = ?", (row["id"],)
                        )
                    else:
                        connection.execute(
                            """
                            UPDATE claim_evidence SET quote_text = NULL, rationale = NULL,
                                source_state = 'deleted', source_deleted_at = ?,
                                source_marker = ? WHERE id = ?
                            """,
                            (
                                now,
                                tombstone_digest(
                                    self._require_tombstone_key(connection), f"deleted-source:{session_id}:{row['id']}",
                                ),
                                row["id"],
                            ),
                        )
                if affected:
                    derived.plan(connection, (), affected=affected, deleted_ids=deleted_evidence_ids).apply(connection)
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
                    if claim["status"] in {"observation", "proposed"} and not self.is_eligible(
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
                try:
                    connection.execute(
                        "DELETE FROM crisis_arcs WHERE session_id = ?", (session_id,)
                    )
                except sqlite3.OperationalError:
                    pass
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
                    "WHERE (entity_kind = 'episode' AND entity_id = ?) "
                    "   OR (entity_kind = 'turn_chunk' AND entity_id LIKE ?)",
                    (session_id, f"{session_id}:%"),
                )
                if removed_claims:
                    prune_orphan_node_vectors(connection)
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
        selected = limit_observations(node for _, node in scored)[:k]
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
            if node["status"] == "confirmed" and visible(node)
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
                connection.execute("DROP TABLE IF EXISTS tombstone_key_identity")
        key_path = owner_key_directory(self.data_dir) / TOMBSTONE_KEY_FILE
        key_path.unlink(missing_ok=True)
        self.reload_tombstone_key()


def render_walk_block(assembled: GraphContext) -> str:
    """Keep the source date and interpretation with the claims under clipping."""
    by_id = {
        node["id"]: node
        for section in ("identity", "preferences", "goals", "threads")
        for node in assembled[section]
    }
    lines: list[str] = []
    for node in assembled["walk_nodes"]:
        if node["id"] in by_id:
            continue
        by_id[node["id"]] = node
        observed = node.get("latest_source_at")
        stamp = f"[{observed[:10]}] " if observed else ""
        lines.append(f"- {stamp}({node['status']}) {node['statement']}")
    for edge in assembled["walk_edges"]:
        src = by_id.get(edge["src"])
        dst = by_id.get(edge["dst"])
        if src is not None and dst is not None:
            lines.append(
                f"- {src['statement']} - {edge['statement']} -> {dst['statement']}"
            )
    if not lines:
        return ""
    return (
        "Past as of dates shown. No pending plans implied. Honor corrections.\n"
        + "\n".join(lines)
    )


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
    for heading, nodes in sections:
        if not nodes:
            continue
        parts.append(
            heading
            + ":\n"
            + "\n".join(f"- ({node['status']}) {node['statement']}" for node in nodes)
        )
    walk_block = render_walk_block(assembled)
    if walk_block:
        parts.append(walk_block)
    if assembled["never_initiate"]:
        parts.append(
            "Never initiate protected topics unless the current user text explicitly "
            "raises one. Application filtering has already omitted their private values."
        )
    parts.append(GRAPH_PRECEDENCE)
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
    "DuplicateClaimError",
    "EndpointUnavailableError",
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
    "render_walk_block",
]
