"""Conservative checks for explicit qualifiers in English, Portuguese and Spanish."""

import re

CLAUSE_BREAK = re.compile(
    r"(?<=[.!?;])\s+|\n+|\s+(?=(?:but|mas|pero|and i|e eu|y yo|y me)\b)", re.I,
)
SCENARIO = re.compile(
    r"\b(?:fictional|fictitious|fict[ií]ci[oa]|hypothetical|hipot[eé]tic[oa]|"
    r"role[ -]?play(?:ing)?(?! games?\b)|juego de rol|faz de conta|faça de conta|"
    r"pretend|fingir|finja|finge|imagine|imagina|imaginemos|suppose|suponha|supongamos)\b", re.I,
)
SCENARIO_INTRO = re.compile(
    r"(?:let['’]s role[ -]?play|let['’]s pretend|imagine this|vamos fingir|"
    r"imagine isso|imagina esto|hagamos un juego de rol)[.!:]?", re.I,
)
_PAST = re.compile(
    r"\b(?:used to|formerly|previously|in the past|antes(?!\s+(?:de|del|da|do|das|dos)\b)|antigamente|anteriormente|"
    r"costumava|sol[ií]a|gustaba|gostava)\b", re.I,
)
_POSSIBLE = re.compile(
    r"\b(?:might|maybe|perhaps|possibly|"
    r"may (?:be|have|enjoy|like|visit|feel|need|want|prefer|struggle|worry|find|get|miss|tend|experience)|"
    r"talvez|tal vez|quiz[aá]s?|pode ser|puede que|possivelmente|posiblemente)\b", re.I,
)
_NEGATION = re.compile(
    r"n['’]t\b|\b(?:not|never|no longer|n[aã]o|nunca|jam[aá]s|ya no|"
    r"no (?:me|soy|tengo|quiero|le|lo|se|disfruto|es|puedo|tiene|estoy))\b", re.I,
)
_RELATIONSHIPS = (
    r"sister|irmã|hermana", r"brother|irmão|hermano", r"daughter|filha|hija",
    r"son|filho|hijo", r"mother|mãe|madre", r"father|pai|padre",
)
_NAMED = re.compile(
    r"\b(?:called|named|se chama|se llama|nombre es|nome [eé]|name is) "
    r"([A-ZÀ-Þ][^\W\d_]*)\b"
)


def lost_qualifier(source: str, rendered: str) -> bool:
    return any(pattern.search(source) and not pattern.search(rendered) for pattern in (_PAST, _POSSIBLE))


def standalone_no(text: str, language: str) -> bool:
    """Portuguese 'no' contracts 'em o'. Stored owner edits may lack a language tag."""
    code = language.casefold().split("-")[0]
    if code == "pt":
        return False
    if code not in {"es", "en"}:
        text = re.sub(
            r"\bno\s+(?:domingo|s[áa]bado|fim|in[ií]cio|dia|ano|m[eê]s|trabalho|"
            r"escrit[oó]rio|parque|Brasil|Porto|Rio|futuro|passado|momento)\b", "", text, flags=re.I,
        )
    return bool(re.search(r"\bno\b", text, re.I))


def translation_conflict(source: str, rendered: str, language: str = "") -> bool:
    """Reject readily detectable changes without sending evidence to another model."""
    if lost_qualifier(source, rendered):
        return True
    original_negative = bool(_NEGATION.search(source)) or standalone_no(source, "")
    rendered_negative = bool(_NEGATION.search(rendered)) or standalone_no(rendered, language)
    if original_negative != rendered_negative:
        return True
    if sorted(re.findall(r"\d+", source)) != sorted(re.findall(r"\d+", rendered)):
        return True
    if any(not re.search(rf"\b{re.escape(name)}\b", rendered) for name in _NAMED.findall(source)):
        return True
    for terms in _RELATIONSHIPS:
        pattern = rf"\b(?:{terms})\b"
        if re.search(pattern, source, re.I) and not re.search(pattern, rendered, re.I):
            return True
    return False


def episode_source(text: str) -> str:
    """Omit explicit role-play without rewriting the transcript or its evidence."""
    if not SCENARIO.search(text):
        return text
    clauses = CLAUSE_BREAK.split(text)
    return " ".join(
        clause for i, clause in enumerate(clauses)
        if not SCENARIO.search(clause)
        and not (i and SCENARIO_INTRO.fullmatch(clauses[i - 1].strip()))
    ).strip()
