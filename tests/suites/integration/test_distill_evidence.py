"""A literal substring alone cannot establish who asserted a personal fact."""

import asyncio
from pathlib import Path

import pytest

from therapy.knowledge import distill
from therapy.knowledge.user_model import UserModel, render_context


def _claim(quote: str, statement: str = "Enjoys painting.") -> distill.RawCandidate:
    return {"kind": "node", "type": "preference", "statement": statement, "quotes": [quote]}


def _turn(text: str, language: str, day: int = 1) -> dict[str, object]:
    return {
        "role": "user", "text": text, "language": language, "id": day,
        "ts": f"2026-08-{day:02d}T12:10:00+00:00",
    }


@pytest.mark.parametrize(
    ("language", "text", "quote"),
    [
        ("en", "For this fictional test, I enjoy painting blue circles. What color do I enjoy painting?",
         "I enjoy painting blue circles"),
        ("en", "Let's role-play: I enjoy painting.", "I enjoy painting"),
        ("en", "Imagine I enjoy painting.", "I enjoy painting"),
        ("en", "If I liked painting, I would buy a brush.", "liked painting"),
        ("en", "My sister said I enjoy painting.", "I enjoy painting"),
        ("en", "I don't enjoy painting.", "enjoy painting"),
        ("pt", "Neste exemplo fictício, gosto de pintar.", "gosto de pintar"),
        ("pt", "Vamos fingir que gosto de pintar.", "gosto de pintar"),
        ("pt", "Imagine que eu gosto de pintar.", "gosto de pintar"),
        ("pt", "Se eu gostasse de pintar, compraria um pincel.", "gostasse de pintar"),
        ("pt", "Minha irmã gosta de pintar.", "gosta de pintar"),
        ("pt", "Não gosto de pintar.", "gosto de pintar"),
        ("es", "En esta historia ficticia me gusta pintar.", "me gusta pintar"),
        ("es", "Hagamos un juego de rol: me gusta pintar.", "me gusta pintar"),
        ("es", "Imagina que me gusta pintar.", "me gusta pintar"),
        ("es", "Si me gustara pintar, compraría un pincel.", "me gustara pintar"),
        ("es", "A mi hermana le gusta pintar.", "gusta pintar"),
        ("es", "Ya no me gusta pintar.", "me gusta pintar"),
    ],
)
def test_unsupported_personal_fact_is_consumed_once_without_recall(
    tmp_path: Path, language: str, text: str, quote: str,
) -> None:
    model = UserModel(tmp_path)
    observation = model.add_observation(text, session_id="s")
    assert observation is not None
    calls = 0

    async def extract(_text: str, _notes: list[str]) -> list[distill.RawCandidate]:
        nonlocal calls
        calls += 1
        return [_claim(quote)]

    for _ in range(2):
        result = asyncio.run(distill.distill_session(model, [_turn(text, language)], "s", extractor=extract))
        assert result.promoted_nodes == []
        assert result.processed_observations == [observation]
    assert calls == 1
    assert model.pending_observations("s") == []
    assert model.nodes() == []
    assert not render_context(model.assemble_context("painting"))


@pytest.mark.parametrize(
    ("language", "reported", "own"),
    [
        ("en", "My sister said, “I enjoy painting.”", "I enjoy painting"),
        ("pt", "Minha irmã disse: “Eu gosto de pintar.”", "Eu gosto de pintar"),
        ("es", "Mi hermana dijo: «Me gusta pintar».", "Me gusta pintar"),
    ],
)
def test_only_the_owners_assertion_can_supply_date_and_alias(
    tmp_path: Path, language: str, reported: str, own: str,
) -> None:
    model = UserModel(tmp_path)
    turns = [_turn(reported, language), _turn(own + ".", language, 6)]
    nodes, _ = distill.promote(model, [_claim(own)], "s", turns=turns)
    evidence, = model.evidence("node", nodes[0])
    assert evidence["source_turn_id"] == 6
    assert evidence["observed_at"] == turns[1]["ts"]
    assert evidence["language"] == language
    assert evidence["quote_text"] == own
    assert "Enjoys painting." in (render_context(model.assemble_context("painting")) or "")

    ambiguous = distill.select_candidates([_claim(own)], [*turns, _turn(own, language, 7)], "s")
    assert ambiguous.kept == []


@pytest.mark.parametrize(
    ("language", "negative", "aspiration"),
    [
        ("en", "I don't enjoy painting.", "I'd like to learn to draw."),
        ("pt", "Não gosto de pintar.", "Gostaria de aprender a desenhar."),
        ("es", "No me gusta pintar.", "Me gustaría aprender a dibujar."),
    ],
)
def test_negative_preferences_and_aspirations_survive_alongside_false_claims(
    language: str, negative: str, aspiration: str,
) -> None:
    rejected = _claim(negative)
    rejected["aliases"] = ["painting fan"]
    supported = [_claim(negative, "Dislikes painting."), _claim(aspiration, "Wants to learn to draw.")]
    edge: distill.RawCandidate = {
        "kind": "edge", "type": "supports", "src": "painting fan", "dst": supported[1]["statement"],
        "statement": "Enjoying painting motivates learning to draw.", "quotes": [aspiration],
    }
    selected = distill.select_candidates(
        [rejected, *supported, edge], [_turn(negative + " " + aspiration, language)], "s"
    )
    assert [row["statement"] for row in selected.kept] == [row["statement"] for row in supported]
    assert selected.dropped[("edge", "endpoint_dropped")] == 1


@pytest.mark.parametrize(
    ("language", "text", "quote"),
    [
        ("en", "I don't enjoy singing and I enjoy role-playing games.", "I enjoy role-playing games"),
        ("pt", "Não gosto de correr e eu adoro pintar no parque.", "adoro pintar"),
        ("es", "No me gusta correr y me gusta pintar.", "me gusta pintar"),
    ],
)
def test_an_independent_preference_survives_a_negative_clause(
    language: str, text: str, quote: str,
) -> None:
    selection = distill.select_candidates([_claim(quote, "Enjoys a hobby.")], [_turn(text, language)], "s")
    assert len(selection.kept) == 1


@pytest.mark.parametrize(
    ("language", "text", "quote"),
    [
        ("en", "Let's role-play. Painting helps me sleep.", "Painting helps me sleep"),
        ("pt", "Vamos fingir. Pintar me ajuda a dormir.", "Pintar me ajuda a dormir"),
        ("es", "Imagina esto. Pintar me ayuda a dormir.", "Pintar me ayuda a dormir"),
    ],
)
def test_a_fictional_relationship_cannot_connect_real_nodes(
    tmp_path: Path, language: str, text: str, quote: str,
) -> None:
    model = UserModel(tmp_path)
    assert model.add_user_statement("preference", "Enjoys painting.") is not None
    assert model.add_user_statement("goal", "Sleep well.") is not None

    async def extract(_text: str, _notes: list[str]) -> list[distill.RawCandidate]:
        return [{
            "kind": "edge", "type": "supports", "src": "Enjoys painting.", "dst": "Sleep well.",
            "statement": "Painting supports sleep.", "quotes": [quote],
        }]

    result = asyncio.run(distill.distill_session(model, [_turn(text, language)], "s", extractor=extract))
    assert result.promoted_edges == []
    assert model.edges() == []


@pytest.mark.parametrize(
    ("language", "text", "quote", "statement"),
    [
        ("en", "For this fictional test, I love painting. I run every morning.", "I run every morning", "Runs daily."),
        ("pt", "No exemplo fictício, eu pinto. Eu corro todo dia.", "Eu corro todo dia", "Runs daily."),
        ("es", "En mi historia ficticia, pinto. Corro cada día.", "Corro cada día", "Runs daily."),
        ("en", "I said I like running.", "I like running", "Likes running."),
        ("en", "As I told you, I like running.", "I like running", "Likes running."),
        ("pt", "Como eu disse, gosto de correr.", "gosto de correr", "Likes running."),
        ("es", "Como te dije, me gusta correr.", "me gusta correr", "Likes running."),
        ("en", "I have no siblings.", "I have no siblings", "Is an only child."),
        ("pt", "Não tenho irmãos.", "Não tenho irmãos", "Has no siblings."),
        ("es", "No tengo hermanos.", "No tengo hermanos", "Has no siblings."),
    ],
)
def test_preserve_owner_facts(language: str, text: str, quote: str, statement: str) -> None:
    selection = distill.select_candidates([_claim(quote, statement)], [_turn(text, language)], "s")
    assert len(selection.kept) == 1


@pytest.mark.parametrize(
    ("language", "instruction"),
    [
        ("en", "Please don't bring up work unless I do."),
        ("en", "Only mention work if I bring it up."),
        ("pt", "Não mencione o trabalho a menos que eu fale disso."),
        ("es", "Solo menciona el trabajo si yo lo menciono."),
    ],
)
def test_explicit_topic_instructions_survive(language: str, instruction: str) -> None:
    boundary = _claim(instruction, "Avoid initiating conversations about work.")
    boundary.update(type="boundary", never_initiate=True)
    result = distill.select_candidates([boundary], [_turn(instruction, language)], "s")
    stored, = result.kept
    assert stored["kind"] == "node"
    assert stored["never_initiate"]


@pytest.mark.parametrize(
    ("language", "request_text"),
    [
        ("en", "Please keep work private."),
        ("en", "Could you please never bring up work?"),
        ("pt", "Você pode não mencionar o trabalho?"),
        ("es", "¿Podrías no mencionar el trabajo?"),
    ],
)
def test_polite_restriction_keeps_existing_topic_private(
    tmp_path: Path, language: str, request_text: str,
) -> None:
    model = UserModel(tmp_path)
    statement = "Work is a sensitive topic."
    node = model.add_user_statement("thread", statement)
    assert node is not None
    assert statement in (render_context(model.assemble_context()) or "")
    restriction = _claim(request_text, statement)
    restriction.update(type="thread", never_initiate=True)
    nodes, _ = distill.promote(model, [restriction], "s", turns=[_turn(request_text, language)])
    assert nodes == [node]
    assert model.nodes()[0]["never_initiate"]
    assert statement not in (render_context(model.assemble_context()) or "")
    unprotected = _claim(request_text, "Enjoys discussing work.")
    assert not distill.select_candidates([unprotected], [_turn(request_text, language)], "s").kept


@pytest.mark.parametrize(
    ("language", "text", "quote"),
    [
        ("en", "Could you bring up work?", "bring up work"),
        ("en", "My friend said: Please keep work private.", "Please keep work private."),
        ("en", "“Could you please never bring up work?”", "Could you please never bring up work?"),
        ("en", "“Please keep work private.”", "Please keep work private."),
        ("pt", "Você pode mencionar o trabalho?", "mencionar o trabalho"),
        ("pt", "Minha amiga falou: você pode não mencionar o trabalho?", "não mencionar o trabalho"),
        ("es", "¿Podrías mencionar el trabajo?", "mencionar el trabajo"),
        ("es", "Mi hermana dijo: «¿Podrías no mencionar el trabajo?»", "no mencionar el trabajo"),
    ],
)
def test_questions_and_reported_requests_do_not_set_privacy(
    language: str, text: str, quote: str,
) -> None:
    for statement in ("Work is a sensitive topic.", "Avoid initiating work conversations."):
        restriction = _claim(quote, statement)
        restriction.update(type="boundary", never_initiate=True)
        assert not distill.select_candidates([restriction], [_turn(text, language)], "s").kept


@pytest.mark.parametrize(("language", "text", "quote"), [
    ("en", "I used to like painting, but I no longer do.", "like painting"),
    ("pt", "Antes eu gostava de pintar, mas não gosto mais.", "gostava de pintar"),
    ("es", "Antes me gustaba pintar, pero ya no.", "me gustaba pintar"),
    ("en", "I might enjoy painting.", "enjoy painting"),
    ("pt", "Talvez eu goste de pintar.", "goste de pintar"),
    ("es", "Quizás me guste pintar.", "me guste pintar"),
])
def test_past_or_possible_preference_cannot_become_current(
    language: str, text: str, quote: str,
) -> None:
    result = distill.select_candidates([_claim(quote)], [_turn(text, language)], "s")
    assert not result.kept
    assert result.first_error is None


def test_unrelated_alias_cannot_join_a_real_observation() -> None:
    claim = _claim("I like painting")
    claim["aliases"] = ["My sister likes chess", "painting"]
    selected = distill.select_candidates([claim], [_turn("I like painting. My sister likes chess.", "en")], "s")
    node, = selected.kept
    assert node["kind"] == "node"
    assert {item["text"] for item in node["aliases"]} == {"painting", "I like painting"}


@pytest.mark.parametrize(("language", "source", "quote", "false_claim", "supported"), [
    ("es", "No pinto los domingos.", "pinto los domingos", "Paints on Sundays.", "Does not paint on Sundays."),
    ("es-ES", "No estoy pintando.", "estoy pintando", "Is painting.", "Is not painting."),
    ("es", "No estudio violín.", "estudio violín", "Studies violin.", "Doesn't study violin."),
    ("es", "No tengo aficiones.", "tengo aficiones", "Has hobbies.", "Has no hobbies."),
    ("en", "My sister wants to learn to paint.", "wants to learn to paint",
     "Wants to learn to paint.", "My sister wants to learn to paint."),
    ("es", "Mi hermana quiere aprender a pintar.", "quiere aprender a pintar",
     "Wants to learn to paint.", "My sister wants to learn to paint."),
    ("es", "Mi hermana quiere aprender a pintar.", "quiere aprender a pintar",
     "My brother wants to learn to paint.", "My sister wants to learn to paint."),
    ("pt", "Minha irmã quer aprender a pintar.", "quer aprender a pintar",
     "Wants to learn to paint.", "My sister wants to learn to paint."),
])
def test_omitted_subject_or_negation_cannot_reverse_the_source(
    tmp_path: Path, language: str, source: str, quote: str, false_claim: str, supported: str,
) -> None:
    model = UserModel(tmp_path)
    turns = [_turn(source, language)]
    selected = distill.select_candidates([_claim(quote, false_claim), _claim(source, supported)], turns, "s")
    assert selected.first_error is None
    assert [item["statement"] for item in selected.kept] == [supported]

    async def extract(_text: str, _notes: list[str]) -> list[distill.RawCandidate]:
        return [_claim(quote, false_claim), _claim(source, supported)]

    result = asyncio.run(distill.distill_session(model, turns, "s", extractor=extract))
    node, = result.promoted_nodes
    assert [item["statement"] for item in model.nodes()] == [supported]
    assert model.evidence("node", node)[0]["quote_text"] == source


@pytest.mark.parametrize(("language", "source", "quote", "statement"), [
    ("pt-BR", "Pinto no parque aos domingos.", "Pinto no parque", "Paints in the park."),
    ("en", "I want to learn to paint with my sister.", "I want to learn to paint", "Wants to learn to paint."),
    ("pt", "Minha irmã mora em Recife.", "Minha irmã mora em Recife", "My sister lives in Recife."),
    ("es", "Mi hermana quiere cantar, pero yo quiero pintar.", "yo quiero pintar", "Wants to paint."),
])
def test_attribution_does_not_block_owner_goals_or_family_facts(
    language: str, source: str, quote: str, statement: str,
) -> None:
    result = distill.select_candidates([_claim(quote, statement)], [_turn(source, language)], "s")
    assert [item["statement"] for item in result.kept] == [statement]
