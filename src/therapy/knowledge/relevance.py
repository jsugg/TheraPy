"""Ground a turn's historical context in what the owner actually raised."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta

from therapy.knowledge.embeddings import EmbeddingBackend, cosine_similarity
from therapy.knowledge.user_model import (
    boundary_matches,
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
_MORE = re.compile(
    r"\b(?:(?:and )?what else(?: do you remember|$)|"
    r"(?:e )?(?:(?:o|do) )?que mais(?: (?:voce )?(?:se )?lembra|$)|"
    r"(?:y )?(?:de )?que mas(?: recuerdas| te acuerdas|$))\b"
)
_EVIDENCE_LIMIT = re.compile(
    r"[?!.;,]\s*(?:(?:stick to|limit yourself to|(?:use )?only) what i (?:actually )?"
    r"(?:said|told you|shared)|(?:apenas|so|somente) o que (?:eu )?(?:te )?(?:disse|contei)|"
    r"(?:solo|solamente) lo que (?:te )?(?:dije|conte))$"
)
_NO_RECALL = re.compile(
    r"(?:(?:sorry[, ]+)?i (?:don't|do not|can't|cannot) (?:remember|recall|have (?:any|a specific))|"
    r"(?:eu )?nao (?:me )?(?:lembro|recordo)|no (?:recuerdo|me acuerdo))\b"
    r"[^,;:.!?]*(?:[.?!]\s*(?:please (?:tell|remind)|(?:can|could) you (?:tell|remind)|"
    r"(?:pode|puedes) me|puedes contarme)\b[^.?!]*)?[.?!]*"
)
_RECALL_REQUEST = re.compile(
    r"(?:what (?:do you remember|did (?:we|i) (?:discuss|say|talk|tell))|do you remember|"
    r"(?:o )?que (?:voce (?:se )?lembra|lembra|eu te contei|falamos)|"
    r"que (?:recuerdas|hablamos)|te acuerdas)\b"
)
_COMPOUND_QUOTE = re.compile(
    r"[.!?;:,\n…](?=.*\w)|\s(?:and|but|while|e|mas|enquanto|y|pero|mientras)\s", re.I | re.S,
)
_BEFORE_LAST = re.compile(
    r"\b(?:before (?:(?:our|the) )?(?:previous|last) (?:conversation|session)|"
    r"antes (?:da|de) (?:nossa )?(?:ultima|anterior) (?:conversa|sessao)|"
    r"antes de (?:(?:nuestra|la) )?(?:ultima|anterior) (?:conversacion|sesion))$"
)
_INDIRECT = re.compile(
    r"\b(?:translate|traduz|traduza|traduzir|traducir|traduzca|traduce|don't answer|do not answer|"
    r"nao responda|no respondas|(?:she|he|they|someone) (?:asked|said)|"
    r"(?:ela|ele|ella|el) (?:disse|perguntou|dijo|pregunto))\b"
)
_REPORTED_QUESTION = re.compile(
    r"""(?:["'“‘«]\s*¿?|\b(?:asked|said|wrote|perguntou|disse|escreveu|pregunto|dijo|escribio)\b"""
    r"[^.!?]{0,80})"
    r"(?:what (?:do you remember|did (?:we|i))|do you remember|(?:o )?que (?:voce )?lembra|"
    r"voce lembra|(?:que )?recuerdas|te acuerdas|what else|que mais|que mas)\b"
)
_ACCESS = re.compile(
    r"\b(?:how does (?:your )?memory work|como funciona (?:sua |a |tu |la )?memoria)\b|"
    r"\b(?:can you (?:access|see|read|search)|do you have access|tem acesso|consegue (?:ver|acessar|ler)|"
    r"tienes acceso|puedes (?:acceder|leer|ver))\b"
    r".*\b(?:memory|memories|history|conversations?|chats?|sessions?|memorias?|"
    r"lembrancas|conversas?|recordacoes|recuerdos?|conversacion(?:es)?|historial|historico)\b"
)
_ASSISTANT_QUESTION = re.compile(
    r"\b(?:assistant|assistente|asistente|luna|nico|therapist|terapeuta) "
    r"(?:asked|wondered|inquired|perguntou|quis saber|pregunto|quiso saber)\b"
)
_CALENDAR = re.compile(
    r"\b(?:(?P<yesterday>yesterday|ontem|ayer)|(?P<week>last week|(?:na )?semana passada|"
    r"(?:la )?semana pasada)|(?P<month>last month|(?:no )?mes passado|(?:el )?mes pasado)|"
    r"(?P<day>\d{4} \d{2} \d{2}))$"
)
_LAST_TWO = re.compile(
    r"\b(?:(?:(?:in|during|from|about) )?(?:(?:our|the) )?(?:last|previous) (?:two|2) "
    r"(?:chats|conversations|sessions)|"
    r"(?:(?:nas|nos|das|dos) )?(?:noss[ao]s )?"
    r"(?:ultim[ao]s (?:dois|duas|2)|(?:dois|duas|2) ultim[ao]s) (?:papos|conversas|sessoes)|"
    r"(?:(?:en|de) )?(?:(?:las|nuestras) )?"
    r"(?:ultimas (?:dos|2)|(?:dos|2) ultimas) (?:charlas|conversaciones|sesiones))$"
)
_LAST_SESSION = re.compile(
    r"\b(?:(?:(?:in|during|from) )?(?:(?:our|the) )?(?:last|previous) (?:conversation|session)|"
    r"last time|(?:(?:na|da) )?(?:nossa )?ultima (?:conversa|sessao)|"
    r"(?:(?:en|de) )?(?:(?:la|nuestra) )?ultima (?:vez|conversacion|sesion))$"
)


def _recall_clause(request: str) -> str:
    # Keep the full turn for boundary checks. Only the final question defines the subject.
    clause = re.split(r"[.?!;]\s*", request)[-1].lstrip(" ¿¡")
    clause = re.sub(r"^(?:alias|por cierto|by the way)[, ]+", "", clause)
    if opening := _OPENING.match(clause):
        clause = clause[opening.end():]
    return re.sub(r"\blembraa+\b", "lembra", clause)


# Use only the narrow concept families for retrieval. For example, a sibling
# and a parent are both family, but one is not an invitation to raise the other.
_SPECIFIC = {"lunch_meal", "dinner", "sleep"}
# Broader families such as music or family merge distinct instruments or relatives.
_DETAILS = {word: concept for word, concept in TOKEN_TO_CONCEPT.items()
            if concept in _SPECIFIC | {"skip_miss", "avoid", "train"}}
_PERSONAL_TOPIC = re.compile(
    r"\b(?:talk about my|discuss my|hablar (?:sobre|de) mi|"
    r"falar (?:sobre (?:[ao] )?|d[ao] )(?:meu|minha))\b"
)
_HELP_QUESTION = re.compile(
    r"^(?:what helps me (?:with|during|in)|(?:o )?que me (?:ajuda|ayuda) "
    r"(?:com|con|no|na|nos|nas|en|durante))\s+"
)
_PLAN = re.compile(
    r"\b(?:tomorrow|amanha|manana|next (?:week|month)|proxim[ao] (?:semana|mes)|"
    r"plans? to|planning to|scheduled|marked for|planej[oa]|planea|marcad[oa]|programad[oa])\b"
)
_SUBJECT = r"(?:(?:the|my|that|o|a|meu|minha|el|la|mi|ese|esa) )?(?P<subject>\w+(?: \w+){0,3})"
_CLOSED = re.compile(
    _SUBJECT + r" (?:already (?:happened|passed|finished)|is over|was cancell?ed|"
    r"ja (?:aconteceu|passou|terminou)|ya (?:paso|ocurrio|termino)|foi cancelad[oa]|se cancelo)"
)
_CANCELLED = re.compile(
    r"(?:i (?:already )?(?:cancell?ed|completed|finished)|(?:eu )?(?:ja )?cancelei|"
    r"(?:yo )?(?:ya )?cancele) " + _SUBJECT
)
_REOPENED = re.compile(
    _SUBJECT + r" (?:is back on|is still happening|was rescheduled|foi remarcad[oa]|se reprogramo)"
)


_POSITIVE = re.compile(
    r"^(?:i (?:like|love|enjoy)|(?:the )?user (?:likes|loves|enjoys)|likes|loves|enjoys|"
    r"(?:eu )?gosto de|(?:o usuario |a usuaria )?gosta de|me gusta|le gusta)\b"
)
_DISLIKED = re.compile(
    r"(?:i (?:no longer|don't|do not) (?:like|love|enjoy)|(?:eu )?nao gosto mais de|"
    r"(?:yo )?ya no me gusta) " + _SUBJECT
)
_NO_LONGER = re.compile(
    r"(?:i used to (?:like|enjoy|love)|antes (?:eu )?gostava de|antes me gustaba) "
    + _SUBJECT + r",? (?:but not any ?more|mas nao (?:gosto )?mais|pero ya no)"
)
_LIKED_AGAIN = re.compile(
    r"(?:i (?:like|love|enjoy)|(?:eu )?voltei a gostar de|me vuelve a gustar) " + _SUBJECT
)


def _owner_update(text: str) -> tuple[str, str, bool] | None:
    folded = fold_boundary_text(text).rstrip(".! ")
    if _INDIRECT.search(folded) or _REPORTED_QUESTION.search(folded):
        return None
    clauses = re.split(r"[.!]\s+", folded, maxsplit=1)
    folded = re.sub(r" (?:yesterday|ontem|ayer)$", "", clauses[0])
    reopened = _REOPENED.fullmatch(folded)
    match = reopened or _CLOSED.fullmatch(folded) or _CANCELLED.fullmatch(folded)
    kind = "plan"
    if not match:
        kind = "preference"
        reopened = _LIKED_AGAIN.fullmatch(folded.removesuffix(" again"))
        match = reopened or _NO_LONGER.fullmatch(folded) or _DISLIKED.fullmatch(
            re.sub(r" any ?more$", "", folded)
        )
    if reopened and len(clauses) > 1:
        return None
    if not match or not meaningful_tokens(match["subject"]):
        return None
    return kind, match["subject"], reopened is not None


def _subjects(terms: set[str]) -> set[str]:
    subjects = {TOKEN_TO_CONCEPT.get(term, "") for term in terms - {"rest"}} & _SPECIFIC
    # Long cognates with different number or gender inflections (e.g.
    # "ceramics" and "cerámica") can still anchor a translated claim.
    for term in terms:
        if len(term) >= 7:
            subjects.add(term.removesuffix("s").removesuffix("a"))
    return subjects


def _details(text: str) -> set[str]:
    return {
        _DETAILS.get(term, term)
        for term in meaningful_tokens(text) - _NON_TOPICAL - {"user", "usuario", "assistant"}
    }


@dataclass(frozen=True, slots=True)
class RecallCue:
    topic: str
    terms: set[str]
    subjects: set[str]
    previous_session: bool
    personal_overview: bool = False
    offered: tuple[set[str], ...] | None = None
    before_last: bool = False
    overview_rounds: int = 0
    calendar: str = ""
    indirect: bool = False
    corrections: tuple[tuple[str, str, datetime], ...] = ()
    recent_count: int = 1

    def with_recent_updates(
        self, turns: Iterable[tuple[str, str]], boundaries: Sequence[str],
    ) -> RecallCue:
        latest: dict[tuple[str, str], tuple[datetime, bool]] = {}
        for stamp, text in turns:
            update = _owner_update(text)
            if update is None or any(boundary_matches(pattern, text) for pattern in boundaries):
                continue
            kind, subject, reopened = update
            try:
                observed = datetime.fromisoformat(stamp)
            except ValueError:
                continue
            key = (kind, subject)
            if observed.tzinfo and (key not in latest or latest[key][0] < observed):
                latest[key] = observed, reopened
        return replace(self, corrections=tuple(
            (kind, subject, seen) for (kind, subject), (seen, reopened) in latest.items() if not reopened
        ))

    def stale_statement(self, statement: str, source_date: str) -> bool:
        if not self.corrections:
            return False
        try:
            observed = datetime.fromisoformat(source_date)
        except ValueError:
            return False
        folded = fold_boundary_text(statement)
        return observed.tzinfo is not None and any(
            observed < stamp and boundary_matches(subject, statement)
            and (_PLAN if kind == "plan" else _POSITIVE).search(folded)
            for kind, subject, stamp in self.corrections
        )

    def contradicts(self, statement: str) -> bool:
        if update := _owner_update(self.topic):
            return not update[2] and boundary_matches(update[1], statement)
        folded = fold_boundary_text(self.topic)
        if not _CORRECTION.search(folded):
            return False
        return bool(_details(_CORRECTION.sub("", folded)) & _details(statement))

    @property
    def period_instruction(self) -> str:
        if not self.previous_session:
            return ""
        if self.calendar:
            return "Use only sources from sessions in the requested local calendar period."
        if self.recent_count == 2:
            return (
                "Use only evidence from the two preceding conversations. Summaries are newest first, "
                "even on the same date. Distinguish the conversations and mention any missing evidence. "
                "Session order does not establish event dates."
            )
        when = (
            "before the immediately preceding conversation, excluding that conversation itself"
            if self.before_last else "in the immediately preceding conversation"
        )
        return (
            f"Verified session order: all supplied historical evidence was recorded {when}. "
            "Even on the same date, this order is known. State it confidently if relevant. "
            "It establishes the source order only, not the event date."
        )

    def date_range(self, today: date) -> tuple[date, date]:
        if self.calendar == "week":
            monday = today - timedelta(days=today.weekday())
            return monday - timedelta(days=7), monday
        if self.calendar == "month":
            first = today.replace(day=1)
            return (first - timedelta(days=1)).replace(day=1), first
        if self.calendar == "yesterday":
            return today - timedelta(days=1), today
        try:
            day = date.fromisoformat(self.calendar)
            return day, day + timedelta(days=1)
        except (ValueError, OverflowError):
            return today, today

    @classmethod
    def from_turn(cls, topic: str) -> RecallCue:
        folded = fold_boundary_text(topic)
        spoken = folded.strip(" ¿¡?!.,")
        if _INDIRECT.search(spoken) or _REPORTED_QUESTION.search(spoken) or _ACCESS.search(spoken):
            return cls(topic, set(), set(), False, indirect=True)
        if _CORRECTION.search(folded) or ((update := _owner_update(spoken)) and not update[2]):
            return cls(topic, set(), set(), False)
        before_last = _BEFORE_LAST.search(spoken)
        pair = _LAST_TWO.search(spoken)
        if period := before_last or pair or _CALENDAR.search(spoken) or _LAST_SESSION.search(spoken):
            request = spoken[:period.start()].rstrip(" ¿¡?!.,")
            if pair:
                request = _recall_clause(request)
            elif opening := _OPENING.match(request):
                request = request[opening.end():]
            if _RECALL_REQUEST.match(request) or _MORE.match(request) or (pair and request == "voce lembra"):
                calendar = period.lastgroup or ""
                if calendar == "day":
                    calendar = period.group().replace(" ", "-")
                subject = cls.from_turn(request)
                return replace(subject, topic=topic, previous_session=True, calendar=calendar,
                               before_last=bool(before_last), recent_count=2 if pair else 1, personal_overview=False)
            if before_last or pair:
                return cls(topic, set(), set(), False)
        if more := _MORE.search(spoken):
            prefix = spoken[:more.start()]
            suffix = _EVIDENCE_LIMIT.sub("", spoken[more.end():])
            if suffix in {" about it", " about that", " disso", " sobre isso", " de eso", " sobre eso"}:
                suffix = ""
            if (prefix and not _OPENING.fullmatch(prefix)) or (
                suffix and not suffix.startswith((" about ", " de ", " sobre ", " da ", " do "))
            ):
                return cls(topic, set(), set(), False)
            if suffix in {" about me", " de mim", " sobre mim", " de mi", " sobre mi"}:
                return cls(topic, set(), set(), False, personal_overview=True, offered=())
            terms = meaningful_tokens(suffix) - _NON_TOPICAL
            return cls(topic, terms, _subjects(terms), False, offered=())
        if overview := _PERSONAL_OVERVIEW.search(spoken):
            # A quoted, negated or otherwise qualified question is not an invitation.
            prefix = spoken[:overview.start()]
            if prefix and not _OPENING.fullmatch(prefix):
                return cls(topic, set(), set(), False)
            return cls(overview.group(), set(), set(), False, personal_overview=True)
        terms = meaningful_tokens(_HELP_QUESTION.sub("", spoken)) - _NON_TOPICAL
        if terms in ({"luna"}, {"nico"}) and re.search(r"\b(?:oi|ola|hola|hello|hi|hey|bom|boa|buenos|buenas|good)\b", folded):
            return cls(topic, set(), set(), False)
        previous_session = not terms and bool(_PRIOR_CONVERSATION.search(folded))
        return cls(topic, terms, _subjects(terms), previous_session)

    def continue_exchange(self, newest_first: Iterable[tuple[str, str]]) -> RecallCue:
        """Only a contiguous series of user recall requests can carry a subject."""
        answers: list[set[str]] = []
        pending: set[str] | None = None
        scope = self
        overview_rounds = 0
        for index, (role, text) in enumerate(newest_first):
            if role == "assistant":
                if pending is None:
                    pending = set()
                folded = fold_boundary_text(text)
                if not _NO_RECALL.fullmatch(folded) or re.search(r"\b(?:but|however|mas|pero)\b", folded):
                    pending.update(_details(text))
                continue
            if index == 0 and text == self.topic:
                continue  # Text turns are already stored. Voice turns may not be.
            if pending is None:
                break
            prior = RecallCue.from_turn(text)
            spoken = fold_boundary_text(text).strip(" ¿¡?!.,")
            if opening := _OPENING.match(spoken):
                spoken = spoken[opening.end():]
            if (prior.offered is None and not prior.personal_overview and prior.recent_count == 1
                    and not _RECALL_REQUEST.match(spoken)):
                break
            if prior.terms or prior.personal_overview or prior.previous_session:
                if (scope.terms or scope.personal_overview or scope.previous_session) and (
                    scope.terms != prior.terms or scope.personal_overview != prior.personal_overview
                    or scope.before_last != prior.before_last or scope.previous_session != prior.previous_session
                    or scope.calendar != prior.calendar or scope.recent_count != prior.recent_count
                ):
                    break
                scope = prior
            if pending:
                answers.append(pending)
            pending = None
            if scope.personal_overview:
                overview_rounds = len(answers)
            if prior.offered is None:
                break
        if not (scope.terms or scope.personal_overview or scope.previous_session):
            if not _PRIOR_CONVERSATION.search(fold_boundary_text(self.topic)):
                return replace(self, offered=None)
        return replace(scope, offered=tuple(answers), overview_rounds=overview_rounds)

    def already_offered(self, text: str) -> bool:
        if not self.offered:
            return False
        # The subject itself is not a repeat: a kiln and a wheel can both be ceramics.
        terms = _details(text)
        details = terms - {_DETAILS.get(term, term) for term in self.terms} or terms
        return any(details and (details <= reply or len(details & reply) >= 2) for reply in self.offered)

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

    @property
    def invites_source_recall(self) -> bool:
        if self.previous_session or self.before_last:
            return False
        if self.personal_overview:
            return True
        spoken = fold_boundary_text(self.topic).strip(" ¿¡?!.,")
        if opening := _OPENING.match(spoken):
            spoken = spoken[opening.end():]
        return bool(self.terms and (_RECALL_REQUEST.match(spoken) or _MORE.match(spoken)))

    def matches_source(self, quote: str) -> bool:
        # Multiple claims can cite the same turn. A sibling clause is not an anchor.
        return (
            not _COMPOUND_QUOTE.search(quote)
            and bool(self.terms & meaningful_tokens(quote))
            and meaningful_topic_overlap(self.topic, quote)
            and not self.already_offered(quote)
        )

    def episode_excerpt(self, summary: str, recorded_at: str = "") -> str:
        return " ".join(
            sentence
            for sentence in re.split(r"(?<=[.!?])\s+", summary)
            if ((self.previous_session and not self.terms) or self.matches(sentence))
            and not _ASSISTANT_QUESTION.search(fold_boundary_text(sentence))
            and not self.stale_statement(sentence, recorded_at)
            and not self.already_offered(sentence)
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
