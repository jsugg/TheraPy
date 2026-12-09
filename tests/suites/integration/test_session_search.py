"""Searching conversations finds what you remember *saying*.

The original report: a word spoken mid-conversation returned nothing, because
search covered only the title and `preview`, and `preview` is the last message
— so the middle of every conversation was invisible. That much is fixed, and
the tests that pin it are still here.

The machinery underneath was rebuilt too. Search used to scan every turn of
every conversation in Python on each keystroke, match the first occurrence only,
and hand the client three finished strings — `before`, `match`, `after` — so the
client could not render a second match even when one was right there in the same
line. Results used to come back newest-first, so the conversation a search term
was genuinely *about* lost to one that mentioned it once yesterday.

These tests pin where it landed: one index in SQLite, relevance ranking, and a
snippet that is one string plus the ranges to emphasise in it.

**The ranges are the part with a trap in it.** They are offsets, and an
off-by-one in an offset does not raise — it silently slices at the wrong place
and renders a replacement character. Python indexes strings by code point;
JavaScript indexes them by UTF-16 code unit. Every emoji in a conversation makes
those two disagree by one, from that point on. So the ranges are specified,
built and tested in the space the client actually slices in, and one test below
exists purely to fail if that ever quietly stops being true.
"""

from __future__ import annotations

import sqlite3
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import cast

import httpx
import pytest
from fastapi.testclient import TestClient

from therapy.memory import MemoryStore
from therapy.memory.search import normalize_query

# Every FTS5 expression operator, each one a thing a person might plausibly
# type into a search box while looking for a word they said out loud.
FTS_OPERATORS = ['"', "*", "-", ":", "^", "(", ")", "AND", "OR", "NOT", "NEAR"]


@pytest.fixture
def seeded(data_dir: Path, client: TestClient) -> TestClient:
    """One conversation whose match is buried in the middle, as reported."""
    assert data_dir.exists()  # isolation: the store must be the temp one
    store = MemoryStore()

    def say(sid: str, role: str, text: str) -> None:
        store.add_turn(sid, role, "text", "pt", text)

    session_id = store.create_session()
    say(session_id, "user", "Boa tarde, hoje foi um dia difícil.")
    say(session_id, "assistant", "O que pesou mais?")
    # the only occurrence: middle of the conversation, not the title and not the
    # last message, which is exactly the shape that used to be unfindable
    say(session_id, "user", "Voltei a tocar guitarra ao fim da tarde.")
    say(session_id, "assistant", "Isso soa a descanso a sério.")
    say(session_id, "user", "Amanhã tento outra vez.")
    store.set_title(session_id, "Uma terça-feira tranquila")

    other = store.create_session()
    say(other, "user", "Falámos do meu irmão e da reunião.")
    store.set_title(other, "Conversa com o irmão")
    return client


def _get(client: TestClient, query: str | None = None) -> httpx.Response:
    """Single typed seam: TestClient.get is untyped in this environment."""
    params = {} if query is None else {"q": query}
    # starlette's TestClient carries no usable return type for `get` here, so
    # the unknown is pinned to this one line rather than every call site.
    get = cast(
        Callable[..., httpx.Response],
        client.get,  # pyright: ignore[reportUnknownMemberType]
    )
    return get("/api/sessions", params=params)


def _payload(client: TestClient, query: str | None = None) -> list[dict[str, object]]:
    response = _get(client, query)
    assert response.status_code == 200
    body = cast(dict[str, list[dict[str, object]]], response.json())
    return body["sessions"]


def _ids(client: TestClient, query: str) -> list[str]:
    return [str(item["id"]) for item in _payload(client, query)]


def _snippet(client: TestClient, query: str) -> dict[str, object]:
    """The first result's snippet, or a failure that says what came back."""
    results = _payload(client, query)
    assert results, f"nothing matched {query!r}"
    snippet = results[0].get("snippet")
    assert isinstance(snippet, dict), f"no snippet on the first result: {results[0]}"
    return cast(dict[str, object], snippet)


def _ranges(snippet: dict[str, object]) -> list[list[int]]:
    ranges = snippet.get("ranges")
    assert isinstance(ranges, list), f"snippet carries no ranges: {snippet}"
    return cast(list[list[int]], ranges)


def _utf16_slice(text: str, start: int, end: int) -> str:
    """Cut `text` the way `String.prototype.slice` would, in UTF-16 units.

    The client indexes in UTF-16 code units. Python indexes in code points.
    Round-tripping through UTF-16 here is what makes the assertion a statement
    about the browser rather than about Python.
    """
    units = text.encode("utf-16-le")
    return units[start * 2 : end * 2].decode("utf-16-le")


# --- the corpus: what search covers -----------------------------------------


def test_a_word_said_mid_conversation_is_found(seeded: TestClient) -> None:
    """The original report, reduced to a fixture."""
    assert len(_ids(seeded, "guitarra")) == 1, "the conversation that mentions it"


def test_search_without_accents_still_matches(seeded: TestClient) -> None:
    """A phone keyboard in PT/ES rarely produces the accent."""
    assert _ids(seeded, "irmao") == _ids(seeded, "irmão")
    assert _ids(seeded, "irmao"), "unaccented query found nothing"
    assert _ids(seeded, "TERÇA") == _ids(seeded, "terca")


@pytest.mark.parametrize(
    ("stored", "typed"),
    [
        ("Comi pão às três", "pao"),  # tilde and grave
        ("Comi pão às três", "as"),
        ("Comi pão às três", "tres"),  # acute
        ("Foi uma sessão difícil", "sessao"),
        ("Foi uma sessão difícil", "dificil"),
        ("O avô esteve cá", "avo"),  # circumflex
        ("Almoço em família", "almoco"),  # cedilla
        ("Mañana con el niño", "manana"),  # eñe
        ("Mañana con el niño", "nino"),
        ("Un pingüino en agüero", "pinguino"),  # diaeresis
        ("Ǻrhus foi longe", "arhus"),  # ring *and* acute: two substitutions
        ("Ǖber alles", "uber"),  # diaeresis *and* macron
        ("TERÇA-feira cansada", "terca"),  # case and diacritic together
        ("Já não sei", "JA"),  # typed in caps, stored lower
    ],
)
def test_the_folding_matrix(
    data_dir: Path, client: TestClient, stored: str, typed: str
) -> None:
    """Every accent a PT/ES/EN keyboard drops has to fold to the same thing.

    The last two rows of the alphabet cases carry more weight than they look
    like they do: `Ǻ` and `Ǖ` need more than one codepoint substitution, and the
    tokenizer's older folding mode silently leaves exactly those alone. Downgrade
    `remove_diacritics 2` to `1` and only these two fail, which is the point of
    having them.
    """
    assert data_dir.exists()
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "pt", stored)

    assert _ids(client, typed) == [session_id], f"{typed!r} did not find {stored!r}"


def test_titles_and_previews_still_match(seeded: TestClient) -> None:
    assert _ids(seeded, "tranquila"), "title match regressed"
    assert _ids(seeded, "Amanhã tento"), "preview match regressed"


def test_a_half_typed_word_finds_the_whole_one(seeded: TestClient) -> None:
    """Results appear while you type, or the field feels broken until the end.

    Search runs on every keystroke, so every intermediate prefix of a word is a
    real query someone sees results for. `guitarr` finding nothing on the way to
    `guitarra` reads as "we don't have it".
    """
    assert _ids(seeded, "guit"), "a prefix of a word in the conversation"
    assert _ids(seeded, "guitarr") == _ids(seeded, "guitarra")


def test_no_match_returns_an_empty_list_not_an_error(seeded: TestClient) -> None:
    assert _payload(seeded, "xilofone") == []


def test_response_shape_is_untouched_without_a_query(seeded: TestClient) -> None:
    sessions = _payload(seeded)

    assert len(sessions) == 2
    assert all("snippet" not in item for item in sessions)


# --- the snippet contract ----------------------------------------------------


def test_a_snippet_is_one_string_and_the_ranges_to_mark_in_it(
    seeded: TestClient,
) -> None:
    """A pin: a snippet is one string and the ranges to mark in it.

    `before`/`match`/`after` was a rendering decision taken in the wrong process.
    One string plus ranges says the same thing, carries any number of matches,
    and leaves the client free to mark them however it likes.
    """
    snippet = _snippet(seeded, "guitarra")

    assert set(snippet) == {"text", "ranges", "role"}, (
        f"the snippet is still pre-split into fragments: {sorted(snippet)}"
    )
    assert snippet["role"] == "user"
    text = cast(str, snippet["text"])
    assert "tocar" in text, "the line leading up to the match"
    assert "fim da tarde" in text, "the line following the match"
    assert _utf16_slice(text, *_ranges(snippet)[0]) == "guitarra"


def test_a_snippet_offers_every_match_in_its_window(
    data_dir: Path, client: TestClient
) -> None:
    """A pin: a snippet offers every match in its window, not just the first.

    Not a corner case — repeating the word you are dwelling on is how people
    talk. The pre-split shape had exactly one slot, so the second occurrence was
    unrenderable no matter what the client did.
    """
    assert data_dir.exists()
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(
        session_id, "user", "text", "pt", "Toquei guitarra, e a guitarra ajudou."
    )

    snippet = _snippet(client, "guitarra")
    text = cast(str, snippet["text"])
    ranges = _ranges(snippet)

    assert len(ranges) == 2, f"only {len(ranges)} of the two matches is markable"
    assert [_utf16_slice(text, *pair) for pair in ranges] == ["guitarra", "guitarra"]


def test_ranges_index_the_string_the_client_slices(
    data_dir: Path, client: TestClient
) -> None:
    """A pin: the ranges index the string the client actually slices.

    An emoji is one code point and two UTF-16 code units, so Python and the
    browser disagree about every offset after it. Nothing raises: the client
    slices one unit early, `<mark>` opens mid-character, and the row renders a
    replacement glyph next to a word cut short. This asserts the range is usable
    where it is used, and then asserts the naive answer would have been wrong —
    so the test still fails if someone "simplifies" it back.
    """
    assert data_dir.exists()
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(
        session_id, "user", "text", "pt", "🎸 Voltei a tocar guitarra ontem."
    )

    snippet = _snippet(client, "guitarra")
    text = cast(str, snippet["text"])
    (start, end), *_ = _ranges(snippet)

    assert _utf16_slice(text, start, end) == "guitarra"
    assert text[start:end] != "guitarra", (
        "code-point and UTF-16 offsets agree here, so this text no longer "
        "exercises the surrogate pair it was chosen for"
    )


def test_ranges_never_cut_a_combining_mark_off_its_letter(
    data_dir: Path, client: TestClient
) -> None:
    """A pin: a range never cuts a combining mark off its letter.

    `guitarra` matches `guitarrá`, and when that á is stored decomposed the
    accent is a separate code point sitting after the letter. A range that ends
    where the query ends would leave the mark outside `<mark>`, rendering a bare
    combining accent against whatever character follows.
    """
    assert data_dir.exists()
    store = MemoryStore()
    session_id = store.create_session()
    # Built rather than typed: a literal is at the mercy of whatever
    # normalization an editor applies to this file, and the test would go on
    # passing while quietly no longer testing a decomposed accent at all.
    decomposed = unicodedata.normalize("NFD", "Toquei guitarrá ontem.")
    assert len(decomposed) > len("Toquei guitarra ontem."), "the accent stands apart"
    store.add_turn(session_id, "user", "text", "pt", decomposed)

    snippet = _snippet(client, "guitarra")
    text = cast(str, snippet["text"])
    marked = _utf16_slice(text, *_ranges(snippet)[0])

    assert marked == unicodedata.normalize("NFD", "guitarrá"), (
        f"the accent was left outside the mark: {marked!r}"
    )


def test_the_snippet_never_carries_markup(data_dir: Path, client: TestClient) -> None:
    """The server half of keeping conversation text data rather than markup.

    The client is responsible for building DOM, but it can only be trusted to if
    what it receives is plain text. A server that ever emitted `<mark>` would
    make the client's escaping the only thing standing between a conversation
    and script execution.
    """
    assert data_dir.exists()
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(
        session_id, "user", "text", "pt", "Escrevi <img src=x onerror=alert(1)> hoje."
    )

    snippet = _snippet(client, "img")

    assert "<mark>" not in cast(str, snippet["text"])
    assert "<img src=x onerror=alert(1)>" in cast(str, snippet["text"]), (
        "the markup must survive as literal text, neither escaped nor stripped"
    )


# --- ranking -----------------------------------------------------------------


def test_the_conversation_it_is_about_beats_the_one_that_mentioned_it(
    data_dir: Path, client: TestClient
) -> None:
    """A pin: the conversation a search is about beats a passing mention.

    Someone searching a word is looking for the conversation that was *about*
    it. Ordering by date put yesterday's passing mention above the hour spent
    on the subject last month, and the one they wanted was below the fold.
    """
    assert data_dir.exists()
    store = MemoryStore()

    about_it = store.create_session()
    store.add_turn(about_it, "user", "text", "pt", "Guitarra, guitarra, só guitarra.")

    mentioned_it = store.create_session()  # newer: created second
    store.add_turn(
        mentioned_it,
        "user",
        "text",
        "pt",
        "Falei do trabalho, da casa, do cansaço, e a certa altura da guitarra, "
        "mas voltámos logo ao resto da semana e ao que falta fazer.",
    )

    assert _ids(client, "guitarra") == [about_it, mentioned_it]


# --- the index behind it -----------------------------------------------------


def test_a_deleted_conversation_leaves_nothing_to_find(
    data_dir: Path, client: TestClient
) -> None:
    """Deleting a conversation has to delete it from the search index too.

    An index that outlives its rows is not a stale cache in a therapy app — it
    is the deleted conversation, still quoted back in a snippet. The rows go via
    a foreign-key cascade, which is exactly the path an index is easiest to
    forget on.
    """
    assert data_dir.exists()
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "pt", "Uma coisa que quero apagar.")
    assert _ids(client, "apagar") == [session_id]

    store.delete_session(session_id)

    assert _payload(client, "apagar") == [], (
        "a deleted conversation is still searchable"
    )


def test_a_renamed_conversation_is_found_by_its_new_title(
    data_dir: Path, client: TestClient
) -> None:
    """Renaming is a search-visible edit, and titles are indexed separately."""
    assert data_dir.exists()
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "pt", "Alguma coisa qualquer.")
    store.set_title(session_id, "Primeiro nome")

    store.set_title(session_id, "Segundo nome")

    assert _ids(client, "Segundo") == [session_id]
    assert _payload(client, "Primeiro") == [], "the old title still matches"


def test_conversations_written_before_the_index_existed_are_searchable(
    data_dir: Path, client: TestClient
) -> None:
    """A pin: conversations written before the index existed are searchable.

    Every conversation the owner has had predates this change. If the migration
    creates the index without backfilling it, search returns nothing for all of
    them and the failure looks like "search is broken" rather than "the index is
    empty".
    """
    assert data_dir.exists()
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(
        session_id, "user", "text", "pt", "Uma memória antiga sobre guitarra."
    )

    # Reduce the database to what it looked like before the index existed, which
    # is what the owner's machine will actually present on the next start.
    with sqlite3.connect(data_dir / "therapy-v2.db") as raw:
        for table in ("turn_search", "session_search"):
            raw.execute(f"DROP TABLE IF EXISTS {table}")
        raw.execute("PRAGMA user_version = 0")

    MemoryStore()  # opening the store is what migrates it

    assert _ids(client, "guitarra") == [session_id], "history was left out of the index"


# --- hostile input -----------------------------------------------------------


@pytest.mark.parametrize("operator", FTS_OPERATORS)
def test_an_index_query_operator_is_searched_for_as_a_word(
    data_dir: Path, client: TestClient, operator: str
) -> None:
    """The search box takes prose, not an expression language.

    Binding a parameter stops SQL injection but not this: the index parses the
    bound string as its own query syntax, so a quote or a bare `*` changes the
    meaning of the search, and malformed syntax raises rather than returning
    nothing. Someone searching for what they said about a bracket is not
    attacking anything.
    """
    assert data_dir.exists()
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(
        session_id, "user", "text", "pt", f"Eu disse {operator} em voz alta."
    )

    response = _get(client, operator)

    assert response.status_code == 200, response.text
    if any(character.isalnum() for character in operator):
        assert _ids(client, operator) == [session_id], "the word was not matched"


@pytest.mark.parametrize(
    "hostile",
    ['"', "%", "_", "a OR b", "NEAR(a b)", "*", "'; DROP TABLE turns; --", "\\", "^*"],
)
def test_hostile_queries_answer_cleanly(seeded: TestClient, hostile: str) -> None:
    response = _get(seeded, hostile)

    assert response.status_code == 200, response.text
    assert isinstance(_payload(seeded, hostile), list)


def test_a_wildcard_does_not_match_everything(seeded: TestClient) -> None:
    assert _ids(seeded, "%") == [], "'%' behaved as a wildcard"
    assert _ids(seeded, "_") == [], "'_' behaved as a wildcard"
    assert _ids(seeded, "*") == [], "'*' behaved as a wildcard"


def test_an_oversized_query_is_bounded(seeded: TestClient) -> None:
    assert _get(seeded, "a" * 10_000).status_code == 200
    assert len(normalize_query("a" * 10_000)) <= 128


def test_the_data_survives_a_search(seeded: TestClient) -> None:
    """Search is a read; the injection attempts above must not have landed."""
    assert len(_payload(seeded)) == 2
