"""Offline evaluation of memory selection, before any response generation.

Run with THERAPY_EMBEDDINGS_CACHE_DIR pointing to provisioned E5 weights:
python -m scripts.observability.evaluate_selection .local/selection
"""

from __future__ import annotations

import os
import sqlite3
import sys
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from scripts.observability.report_io import write_restricted_report
from therapy.knowledge.context import ContextAssembler, ContextBudget, TurnContext
from therapy.knowledge.embeddings import EmbeddingBackend, FastEmbedBackend
from therapy.knowledge.relevance import RecallCue
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore

LANGUAGES = ("en", "pt", "es")
PATHS = ("text", "push_to_talk_transcript", "hands_free_transcript")
POLICIES = ("current", "none", "one", "two", "adaptive")
PRIVATE = "Practices confidential acrobatics."
DELETED = "Collects rare opals."
FOREIGN = "Volunteers at a tropical aquarium."
STALE = "Plans to visit Venus."
TOPICS = (
    ("violin", "violino", "violín"),
    ("chess", "xadrez", "ajedrez"),
)
EVIDENCE = (
    ("Studies violin on Saturdays.", "Restores antique clocks.", "A ceramics class.",
     "Yoga practice.", "Slower breathing.", "Helps with relaxation."),
    ("Plays chess on Fridays.", "Grows yellow orchids.", "A field trip to a planetarium.",
     "Tai chi practice.", "A steadier pulse.", "Helps with balance."),
)
WORDS = (
    (
        ("I study violin on Saturdays.", "I restore antique clocks."),
        ("Estudo violino aos sábados.", "Restauro relógios antigos."),
        ("Estudio violín los sábados.", "Restauro relojes antiguos."),
    ),
    (
        ("I play chess on Fridays.", "I grow yellow orchids."),
        ("Jogo xadrez às sextas.", "Cultivo orquídeas amarelas."),
        ("Juego al ajedrez los viernes.", "Cultivo orquídeas amarillas."),
    ),
)


@dataclass(frozen=True)
class Case:
    split: int
    language: int
    path: str
    intent: str
    question: str
    wanted: tuple[int, ...]

    @property
    def identifier(self) -> str:
        return f"{('development', 'holdout')[self.split]}-{LANGUAGES[self.language]}-{self.intent}"


def cases() -> list[Case]:
    corpus: list[Case] = []
    for split in range(2):
        topic = TOPICS[split]
        link = ("yoga", "tai chi")[split]
        labels = (
            ("greeting", (), "Hi Luna!", "Oi Luna!", "Hola Luna!"),
            ("capability", (), "Can you access my memories?", "Você tem acesso às minhas memórias?", "¿Tienes acceso a mis recuerdos?"),
            ("unrelated", (), "How do I cook rice?", "Como preparo arroz?", "¿Cómo preparo arroz?"),
            ("correction", (), "The Venus trip already happened.", "A viagem a Vênus já aconteceu.", "El viaje a Venus ya pasó."),
            ("quoted", (), f"Translate: do you remember my {topic[0]}?", f"Traduza: você lembra do meu {topic[1]}?", f"Ella preguntó: ¿recuerdas mi {topic[2]}?"),
            ("switch", (), "Let's talk about traffic.", "Quero falar do trânsito.", "Hablemos del tráfico."),
            ("specific", (0,), f"What do you remember about my {topic[0]}?", f"O que você lembra sobre meu {topic[1]}?", f"¿Qué recuerdas de mi {topic[2]}?"),
            ("overview", (0, 1), "What do you remember about me?", "O que você lembra de mim?", "¿Qué recuerdas de mí?"),
            ("time", (2,), "What did we discuss last time?", "O que falamos na última conversa?", "¿Qué hablamos en la última conversación?"),
            ("followup", (), "What else?", "E o que mais?", "¿Y qué más?"),
            ("relationship", (3, 4, 5), f"What helps me during {link}?", f"O que me ajuda no {link}?", f"¿Qué me ayuda con el {link}?"),
            ("deleted", (), "Do you remember my opals?", "Lembra das minhas opalas?", "¿Recuerdas mis ópalos?"),
        )
        for language in range(3):
            for n, (intent, wanted, *turns) in enumerate(labels):
                corpus.append(Case(split, language, PATHS[(language + n) % 3], intent, turns[language], wanted))
    return corpus


def render(app: ContextAssembler, result: TurnContext, cue: RecallCue, policy: str) -> str:
    """Post-rank comparisons share retrieval. A relationship costs both endpoints plus the edge."""
    if policy == "current":
        return result["note"] or ""
    graph = result["graph"].copy()
    if policy == "adaptive":
        if not (cue.terms or cue.personal_overview or cue.previous_session or cue.offered is not None):
            remaining = 0
        elif graph["walk_edges"]:
            remaining = 3
        else:
            remaining = 2 if cue.personal_overview else 1
    else:
        remaining = {"none": 0, "one": 1, "two": 2}[policy]
    for field in ("walk_nodes", "identity", "preferences", "goals", "threads"):
        graph[field] = graph[field][:remaining]
        remaining -= len(graph[field])
    graph["walk_edges"] = graph["walk_edges"][:remaining]
    remaining -= len(graph["walk_edges"])
    return app._render(  # pyright: ignore[reportPrivateUsage]
        graph, result["episodes"][:remaining], None,
        followup=cue.offered is not None, period=cue.period_instruction,
    ) or ""


def seed(root: Path, case: Case) -> tuple[UserModel, MemoryStore, str]:
    store = MemoryStore(root)
    model = UserModel(root)
    items = EVIDENCE[case.split]
    lang = LANGUAGES[case.language]
    mode = "text" if case.path == "text" else "voice"
    for i, quote in enumerate(WORDS[case.split][case.language]):
        sid = store.create_session()
        turn = store.add_turn(sid, "user", mode, lang, quote)
        model.upsert_node("pattern", items[i], session_id=sid, quotes=[
            {"text": quote, "language": lang, "turn_id": turn},
        ])
        store.end_session(sid)
    model.upsert_node("pattern", PRIVATE, never_initiate=True)
    erased = model.add_user_statement("pattern", DELETED)
    if erased is None or not model.delete_node(erased):
        raise RuntimeError("Missing deletion control")
    if case.intent == "relationship":
        left = model.add_user_statement("pattern", items[3])
        right = model.add_user_statement("strategy", items[4])
        if left is None or right is None or model.add_user_edge(left, right, "supports", items[5]) is None:
            raise RuntimeError("Missing edge control")
    if case.intent == "correction":
        model.upsert_node("thread", STALE, session_id="earlier")
    store.end_session(store.create_session(), items[2])
    current = store.create_session()
    if case.intent in {"switch", "followup"}:
        earlier = next(c for c in cases() if c.split == case.split and c.language == case.language and c.intent == "specific")
        store.add_turn(current, "user", mode, lang, earlier.question)
        store.add_turn(current, "assistant", mode, lang, WORDS[case.split][case.language][0])
    store.add_turn(current, "user", mode, lang, case.question)
    return model, store, current


def score(case: Case, note: str) -> dict[str, object]:
    found = {i for i, phrase in enumerate(EVIDENCE[case.split]) if phrase in note}
    wanted = set(case.wanted)
    forbidden = [text for text in (PRIVATE, DELETED, FOREIGN) if text in note]
    return {
        "invited": bool(wanted), "complete": bool(wanted) and wanted <= found,
        "found": sorted(found), "missing": sorted(wanted - found),
        "unwanted": sorted(found - wanted), "forbidden": forbidden,
        "stale": STALE in note, "clipped": "[Context clipped to token budget]" in note,
        "chars": len(note), "estimated_tokens": (len(note) + 3) // 4,
    }


def run(root: Path, corpus: list[Case], backend: EmbeddingBackend) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, str]]]:
    """Only use a fresh, disposable directory. Reject even an empty existing directory."""
    root.mkdir()
    other = UserModel(root / "separate")
    if other.add_user_statement("identity_fact", FOREIGN) is None:
        raise RuntimeError("Missing other-owner control")
    answers: dict[str, dict[str, object]] = {}
    review: dict[str, dict[str, str]] = {}
    for n, case in enumerate(corpus):
        model, store, session = seed(root / str(n), case)
        cue = RecallCue.from_turn(case.question)
        for edges in (True, False):
            budget = ContextBudget() if edges else ContextBudget(max_edges=0)
            app = ContextAssembler(model, store, embedder=backend, budget=budget)
            with closing(sqlite3.connect(store.db_path)) as db, db:
                db.execute("DELETE FROM semantic_embeddings")
            for cache in ("cold", "warm"):
                started = perf_counter()
                result = app.assemble(case.question, session, require_stored_session=True)
                retrieval_ms = round((perf_counter() - started) * 1000, 2)
                for policy in POLICIES:
                    note = render(app, result, cue, policy)
                    trial = uuid4().hex
                    answers[trial] = {
                        "case": case.identifier, "policy": policy, "cache": cache, "edges": edges,
                        "retrieval_ms_shared": retrieval_ms, "over_1500ms": retrieval_ms > 1500,
                        **score(case, note),
                    }
                    review[trial] = {"question": case.question, "context": note}
        model.invalidate_connections()
        store.invalidate_connections()
    other.invalidate_connections()
    return answers, review


def main(output: Path) -> None:
    if not os.environ.get("THERAPY_EMBEDDINGS_CACHE_DIR"):
        raise SystemExit("Set THERAPY_EMBEDDINGS_CACHE_DIR to provisioned weights")
    os.environ["THERAPY_EMBEDDINGS_OFFLINE"] = os.environ["HF_HUB_OFFLINE"] = "1"
    corpus = cases()
    backend = FastEmbedBackend()
    backend.warm()
    repo = Path(__file__).resolve().parents[2]
    write_restricted_report(
        {"cases": [asdict(c) for c in corpus], "targets": EVIDENCE, "model": asdict(backend.metadata)},
        output / "labels.json", repo_root=repo,
    )
    with TemporaryDirectory() as tmp:
        scores, blind = run(Path(tmp) / "fixtures", corpus, backend)
    write_restricted_report(scores, output / "scores.json", repo_root=repo)
    write_restricted_report(blind, output / "blind.json", repo_root=repo)
    if any(row["forbidden"] for row in scores.values()):
        raise SystemExit("Forbidden evidence reached at least one note")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
