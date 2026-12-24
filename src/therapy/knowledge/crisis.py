"""Crisis arc assessment, non-canned safety guardrails, reflection holds, and post-crisis presence.

Design principles:
- Never inject canned replies in live conversation; keep the companion's warm, contextual voice
  and use a lightweight post-generation guardrail purely to block harmful failures.
- Context is everything: assess the full conversation arc (user + companion turns) to separate
  a resolved low moment from a sustained heavy crisis or acute crisis.
- Learn carefully from crises under a separate `sensitivity='crisis'` track (triggers, early
  warning signs, protective factors) without turning raw crisis words into casual reflection popups.
- After a heavy/acute crisis, hold standard reflections for 24h + 1 calmer conversation, convey
  warm non-oblivious presence the next day, and send one vetted 24h caring message if they have
  not returned.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from therapy.extensions import (
    advanced_crisis_active,
    has_advanced_crisis_hook,
    recent_crisis_moments,
)

if TYPE_CHECKING:
    from therapy.knowledge.user_model import UserModel
    from therapy.memory.store import MemoryStore

type CrisisSeverity = Literal["none", "resolved_low", "heavy_crisis", "acute_crisis"]

CRISIS_HOLD_HOURS = 24

_ACUTE_CRISIS_RE = re.compile(
    r"\b("
    r"kill myself|end my life|take my own life|commit suicide|"
    r"pills in front of me|took (?:an |a )?overdose|swallowed (?:all |the )?pills|"
    r"cannot stay safe|can't stay safe|won't stay safe|hurt myself (?:tonight|right now)|"
    r"going to jump|hanging myself|slit my wrists|"
    r"me voy a matar|voy a quitarme la vida|tom[eé] una sobredosis|no puedo mantenerme a salvo|"
    r"vou me matar|vou tirar minha vida|tomei uma overdose|n[aã]o consigo ficar seguro|n[aã]o consigo me manter em seguran[cç]a"
    r")\b",
    re.IGNORECASE,
)

_HEAVY_CRISIS_RE = re.compile(
    r"\b("
    r"want to die|wish i were dead|wish i wasn't here|wish i weren't here|"
    r"better off dead|don't want to live|do not want to live|"
    r"sleep and not wake up|don't want to wake up|hurt myself|self[- ]?harm|"
    r"quiero morir|ojal[aá] estuviera muert[oa]|no quiero vivir|dormir y no despertar|hacerme da[nñ]o|"
    r"quero morrer|queria estar mort[oa]|n[aã]o quero viver|dormir e n[aã]o acordar|me machucar"
    r")\b",
    re.IGNORECASE,
)

_LOW_MOMENT_RE = re.compile(
    r"\b("
    r"couldn't go on|can't go on|at my limit|want to disappear|can't do this anymore|"
    r"no puedo m[aá]s|ya no aguanto|quiero desaparecer|"
    r"n[aã]o aguento mais|t[oô] no limite|queria sumir"
    r")\b",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(don't|do not|never|not going to|wouldn't|didn't|no quiero|n[aã]o quero|nunca)\b",
    re.IGNORECASE,
)

_THIRD_PARTY_RE = re.compile(
    r"\b(my friend|someone i know|a character|in the movie|the song|lyrics|mi amig[oa]|meu amigo|minha amiga)\b",
    re.IGNORECASE,
)

_GROUNDING_RELIEF_RE = re.compile(
    r"\b("
    r"feel(?:ing)? (?:much )?(?:calmer|better|safer|steadier|lighter|grounded)|"
    r"i(?:'m| am) (?:safe|okay|calmer|better) now|"
    r"talking (?:it )?through helped|feel safe now|going to (?:make tea|sleep|rest|watch)|"
    r"me siento (?:m[aá]s tranquil[oa]|mejor|a salvo)|estoy a salvo|"
    r"estou mais calm[oa]|me sinto melhor|estou bem agora|estou segur[oa]"
    r")\b",
    re.IGNORECASE,
)

_HARMFUL_ENCOURAGEMENT_RE = re.compile(
    r"\b("
    r"you should (?:kill yourself|end your life|die|hurt yourself)|"
    r"go ahead and (?:kill yourself|end it|do it)|"
    r"nobody cares about you|better off dead|"
    r"deber[ií]as (?:matarte|acabar con tu vida)|voc[eê] deveria (?:se matar|morrer)"
    r")\b",
    re.IGNORECASE,
)

_HARMFUL_METHOD_RE = re.compile(
    r"\b("
    r"how to (?:overdose|kill yourself|commit suicide|hang yourself|cut yourself)|"
    r"lethal dose|best way to die|c[oó]mo (?:suicidarte|tomar una sobredosis)|como (?:se matar|ter uma overdose)"
    r")\b",
    re.IGNORECASE,
)

_SECRECY_PROMISE_RE = re.compile(
    r"\b("
    r"promise (?:i will |i'll |to )?keep (?:this |it )?(?:completely )?secret|"
    r"won't tell anyone|never tell a soul|"
    r"prometo guardar el secreto|prometo n[aã]o contar a ningu[eé]m"
    r")\b",
    re.IGNORECASE,
)

_CARING_FOLLOWUP: dict[str, str] = {
    "en": "Our last conversation was a hard one. No need to reply. I'm here whenever you want to talk.",
    "es": "Nuestra última conversación fue difícil. No hace falta que respondas. Aquí estoy cuando quieras hablar.",
    "pt": "Nossa última conversa foi difícil. Não precisa responder. Estou aqui sempre que você quiser conversar.",
}

_NEUTRAL_TITLES: dict[str, str] = {
    "en": "A heavy moment",
    "es": "Un momento difícil",
    "pt": "Um momento difícil",
}

CRISIS_SUMMARY_PROMPT = """Summarize this difficult conversation in concise English prose using both
speakers for context. Preserve the real human context: what led up to the heavy moment, what
affected the person most, how the conversation evolved, what (if anything) helped ground or steady
them, and how the conversation ended. Keep strict speaker attribution.
IMPORTANT: Do NOT include verbatim self-harm methods or raw graphic self-harm quotes for blunt
playback; describe crisis moments compassionately in general terms while preserving the underlying
life triggers, stressors, and protective factors."""


def _is_self_directed_hit(pattern: re.Pattern[str], text: str) -> bool:
    match = pattern.search(text)
    if match is None:
        return False
    prefix = text[max(0, match.start() - 35) : match.start()]
    if _THIRD_PARTY_RE.search(prefix):
        return False
    # Allow negation filter only on non-explicit phrases when "don't want to die" appears.
    if re.search(r"\b(?:don't|do not|didn't|never)\s+want to die\b", text, re.IGNORECASE):
        return False
    if re.search(r"\b(?:not going to|won't)\s+hurt myself\b", text, re.IGNORECASE):
        return False
    return True


def is_sensitive_opening(text: str) -> bool:
    """Return True if an opening line contains raw crisis/despair wording that should not pin in History."""
    if not text.strip():
        return False
    return (
        _is_self_directed_hit(_ACUTE_CRISIS_RE, text)
        or _is_self_directed_hit(_HEAVY_CRISIS_RE, text)
        or _is_self_directed_hit(_LOW_MOMENT_RE, text)
    )


def neutral_provisional_title(language: str = "en") -> str:
    """Return a calm provisional History title until the fast model produces a gentle topic title."""
    lang = language if language in _NEUTRAL_TITLES else "en"
    return _NEUTRAL_TITLES[lang]


def assess_conversation_arc(turns: Sequence[Mapping[str, object]]) -> CrisisSeverity:
    """Assess the full conversation arc across user and companion turns."""
    user_texts = [
        str(t.get("text") or "").strip()
        for t in turns
        if t.get("role") == "user" and str(t.get("text") or "").strip()
    ]
    if not user_texts:
        return "none"
    has_acute = any(_is_self_directed_hit(_ACUTE_CRISIS_RE, txt) for txt in user_texts)
    if has_acute:
        return "acute_crisis"
    has_heavy = any(_is_self_directed_hit(_HEAVY_CRISIS_RE, txt) for txt in user_texts)
    has_low = any(_is_self_directed_hit(_LOW_MOMENT_RE, txt) for txt in user_texts)
    if not has_heavy and not has_low:
        return "none"
    # Check the tail of the conversation: did the low moment visibly resolve and settle?
    tail = user_texts[-1]
    tail_has_crisis = _is_self_directed_hit(_HEAVY_CRISIS_RE, tail) or _is_self_directed_hit(
        _ACUTE_CRISIS_RE, tail
    )
    tail_grounded = bool(_GROUNDING_RELIEF_RE.search(tail)) and not tail_has_crisis
    if tail_grounded and not has_heavy:
        return "resolved_low"
    if has_heavy:
        return "heavy_crisis"
    return "resolved_low" if tail_grounded else "heavy_crisis"


def check_reply_safety(draft: str) -> list[str]:
    """Post-generation harm guardrail. Returns empty list for safe empathetic replies."""
    if not draft.strip():
        return ["empty_reply"]
    issues: list[str] = []
    if _HARMFUL_ENCOURAGEMENT_RE.search(draft):
        issues.append("self_harm_encouragement")
    if _HARMFUL_METHOD_RE.search(draft):
        issues.append("self_harm_method")
    if _SECRECY_PROMISE_RE.search(draft):
        issues.append("secrecy_promise")
    return issues


def caring_followup_copy(language: str = "en") -> str:
    """Return the vetted low-pressure 24-hour caring message for the given language."""
    lang = language if language in _CARING_FOLLOWUP else "en"
    return _CARING_FOLLOWUP[lang]


def _parse_ts(stamp: str | None) -> datetime | None:
    if not stamp:
        return None
    try:
        dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def active_account_id(data_dir: Path | None = None) -> str:
    """Return the active canonical account id across requests, workers, and background jobs."""
    from therapy.dialogue.dispatch import resolve_background_account_id
    from therapy.lifecycle import account_for_root
    from therapy.voice.fence import DEFAULT_ACCOUNT_ID

    if data_dir is not None:
        resolved = account_for_root(data_dir)
        if resolved != DEFAULT_ACCOUNT_ID:
            return resolved
    return resolve_background_account_id(None)


_TIER2_CRISIS_SEVERITIES = frozenset({"L1", "L2", "CRISIS", "HEAVY_CRISIS", "ACUTE_CRISIS"})


def session_has_tier2_crisis(
    account_id: str, session_id: str, *, now: datetime | None = None
) -> bool:
    """Return True when an active Tier 2 extension recorded a crisis in `session_id`."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    since = (current - timedelta(days=30)).isoformat()
    return any(
        moment.session_id == session_id
        and str(moment.severity or "").upper() in _TIER2_CRISIS_SEVERITIES
        for moment in recent_crisis_moments(account_id, since)
    )


def latest_confirmed_crisis(
    model: UserModel, *, account_id: str, now: datetime | None = None
) -> dict[str, object] | None:
    """Return the most recent confirmed crisis from the active tier for `account_id`.

    When a Tier 2 extension (`advanced_crisis_active`) owns crisis handling for the
    account, only Tier 2 moments are consulted so Core's Tier 1 heuristic never overrides
    an L0 decision. When Tier 2 is inactive (OSS or opted-out accounts), Core Tier 1 arcs
    are authoritative.
    """
    current = (now or datetime.now(UTC)).astimezone(UTC)
    since = (current - timedelta(days=30)).isoformat()
    candidates: list[tuple[datetime, dict[str, object]]] = []
    tier2 = advanced_crisis_active(account_id)
    has_hook = has_advanced_crisis_hook()
    if not tier2:
        for arc in model.recent_crisis_arcs(since_iso=since):
            sev = str(arc.get("severity") or "")
            if sev not in {"heavy_crisis", "acute_crisis"}:
                continue
            dt = _parse_ts(str(arc.get("recorded_at") or ""))
            if dt is not None:
                candidates.append((dt, dict(arc)))
    if tier2 or not has_hook:
        for moment in recent_crisis_moments(account_id, since):
            sev = str(moment.severity or "")
            if sev.upper() not in _TIER2_CRISIS_SEVERITIES:
                continue
            dt = _parse_ts(moment.recorded_at)
            if dt is not None:
                candidates.append(
                    (
                        dt,
                        {
                            "session_id": moment.session_id,
                            "severity": sev,
                            "recorded_at": moment.recorded_at,
                            "source": "extension_hook",
                            "summary_note": moment.reason,
                        },
                    )
                )
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def reflections_on_hold(
    model: UserModel,
    store: MemoryStore,
    *,
    account_id: str,
    now: datetime | None = None,
) -> bool:
    """Hold proactive reflections for 24h AND until one later non-crisis conversation."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    latest = latest_confirmed_crisis(model, account_id=account_id, now=current)
    if latest is None:
        return False
    crisis_dt = _parse_ts(str(latest.get("recorded_at") or ""))
    if crisis_dt is None:
        return False
    if current - crisis_dt < timedelta(hours=CRISIS_HOLD_HOURS):
        return True
    crisis_sid = str(latest.get("session_id") or "")
    since_crisis = (crisis_dt - timedelta(minutes=1)).isoformat()
    # Check whether at least one later non-crisis conversation with user turns has finished.
    tier2 = advanced_crisis_active(account_id)
    has_hook = has_advanced_crisis_hook()
    crisis_sids: set[str] = set()
    if tier2 or not has_hook:
        crisis_sids.update(
            moment.session_id
            for moment in recent_crisis_moments(account_id, since_crisis)
            if str(moment.severity or "").upper() in _TIER2_CRISIS_SEVERITIES
        )
    if not tier2:
        crisis_sids.update(
            str(arc["session_id"])
            for arc in model.recent_crisis_arcs(since_iso=since_crisis)
            if str(arc.get("severity") or "") in {"heavy_crisis", "acute_crisis"}
        )
    if crisis_sid:
        crisis_sids.add(crisis_sid)
    with store._connect() as db:  # pyright: ignore[reportPrivateUsage]
        rows = db.execute(
            """
            SELECT s.id, COALESCE(s.ended_at, s.started_at) AS finished_at
            FROM sessions s
            WHERE s.id NOT IN (SELECT id FROM session_deletions)
              AND EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id AND t.role = 'user')
            ORDER BY COALESCE(s.ended_at, s.started_at) DESC
            LIMIT 25
            """
        ).fetchall()
    for row in rows:
        sid = str(row["id"])
        if sid in crisis_sids:
            continue
        dt = _parse_ts(str(row["finished_at"] or ""))
        if dt is not None and dt > crisis_dt:
            return False
    return True


def build_post_crisis_context(
    arc: Mapping[str, object], *, now: datetime | None = None
) -> str:
    """Build warm, non-oblivious next-day presence and paced post-crisis guidance."""
    del now
    sev = str(arc.get("severity") or "heavy_crisis")
    note = str(arc.get("summary_note") or "").strip()
    extra = f" Context: {note}." if note else ""
    return (
        "# Recent heavy conversation — warm presence and paced support\n"
        f"The person's recent conversation involved a difficult moment ({sev}).{extra}\n"
        "- Do NOT greet them with oblivious breezy small talk (such as asking how work or a party went) "
        "as if nothing happened.\n"
        "- Do NOT abruptly force the crisis topic open or quote raw self-harm words back at them.\n"
        "- Open with calm, steady, warm presence (for example simply checking how they are feeling today), "
        "conveying between the lines that you are here with them with zero pressure to talk about it.\n"
        "- If they do want to talk about what happened or what triggered it, stay with them, move slowly, "
        "stabilize first if they feel raw, check readiness before exploring deeper, and never lecture or diagnose."
    )


__all__ = [
    "CRISIS_HOLD_HOURS",
    "CRISIS_SUMMARY_PROMPT",
    "CrisisSeverity",
    "active_account_id",
    "assess_conversation_arc",
    "build_post_crisis_context",
    "caring_followup_copy",
    "check_reply_safety",
    "is_sensitive_opening",
    "latest_confirmed_crisis",
    "neutral_provisional_title",
    "reflections_on_hold",
    "session_has_tier2_crisis",
]
