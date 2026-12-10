"""A per-turn read of a long conversation carries only what changed since the last one.

The page reads `/api/sessions/{id}` several times per turn. Returning the whole
conversation each time made every turn cost the phone the full history. A read that
names the cursor of the previous one gets the new rows, the rows it names and the
utterances still being worked on; merged onto the previous read, it is the full read.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from tests.utils.conversation_rounds import (
    begin_voice_exchange,
    settle_voice_reply,
    text_exchange,
)
from tests.utils.presentation_order import SENT_ORDER, seed_reply_between_two_utterances
from tests.utils.type_contracts import HttpTestClient
from therapy.memory import MemoryStore

SESSION = uuid.uuid4().hex


def _read(client: HttpTestClient, **params: object) -> dict[str, object]:
    response = client.get(f"/api/sessions/{SESSION}", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _turns(detail: dict[str, object]) -> list[dict[str, object]]:
    return list(detail["turns"])  # type: ignore[call-overload]


def _merged(previous: dict[str, object], delta: dict[str, object]) -> list[dict[str, object]]:
    """The client's merge: rows keyed by id, newer copies win, presentation order."""
    rows = {turn["id"]: turn for turn in _turns(previous)}
    rows.update({turn["id"]: turn for turn in _turns(delta)})
    return sorted(rows.values(), key=lambda t: (t["presentation_seq"], t["id"]))


@pytest.fixture
def store(data_dir: Path) -> MemoryStore:
    store = MemoryStore(data_dir)
    store.ensure_session(SESSION)
    return store


def test_a_turn_in_a_200_turn_conversation_reads_only_the_new_turns(
    store: MemoryStore, client: HttpTestClient
) -> None:
    for index in range(100):
        text_exchange(store, SESSION, f"words {index}", f"reply {index}")
    before = _read(client)
    assert len(_turns(before)) == 200

    text_exchange(store, SESSION, "new words", "new reply")
    delta = _read(client, after=before["cursor"])

    assert delta["delta"] is True
    assert [turn["text"] for turn in _turns(delta)] == ["new words", "new reply"]
    assert delta["voice_intakes"] == []
    assert _merged(before, delta) == _turns(_read(client))


def test_a_read_with_nothing_new_carries_no_turns(
    store: MemoryStore, client: HttpTestClient
) -> None:
    text_exchange(store, SESSION, "words", "reply")
    before = _read(client)

    again = _read(client, after=before["cursor"])

    assert again["delta"] is True
    assert _turns(again) == []
    assert again["cursor"] == before["cursor"]


def test_utterances_answered_out_of_order_merge_into_the_full_read(
    store: MemoryStore, client: HttpTestClient
) -> None:
    text_exchange(store, SESSION, "earlier", "earlier reply")
    before = _read(client)

    seed_reply_between_two_utterances(store, SESSION)
    delta = _read(client, after=before["cursor"])

    merged = _merged(before, delta)
    assert [turn["text"] for turn in merged][2:] == list(SENT_ORDER)
    assert merged == _turns(_read(client))


def test_a_reply_whose_voice_lands_later_is_read_again_once_settled(
    store: MemoryStore, client: HttpTestClient
) -> None:
    text_exchange(store, SESSION, "earlier", "earlier reply")
    exchange = begin_voice_exchange(store, SESSION, "utterance-1", "heard", "answered")
    unsettled = _read(client)
    [intake] = unsettled["voice_intakes"]  # type: ignore[misc]
    assert intake["status"] == "processing"
    [reply] = [turn for turn in _turns(unsettled) if turn["id"] == exchange.reply_id]
    assert reply["has_audio"] is False

    settle_voice_reply(store, SESSION, exchange)
    # The page names the utterance it last saw in progress.
    delta = _read(client, after=unsettled["cursor"], intake="utterance-1")

    [intake] = delta["voice_intakes"]  # type: ignore[misc]
    assert intake["status"] == "completed"
    [reply] = _turns(delta)
    assert reply["id"] == exchange.reply_id
    assert reply["has_audio"] is True
    assert _merged(unsettled, delta) == _turns(_read(client))


def test_a_named_turn_is_read_again_whatever_the_cursor(
    store: MemoryStore, client: HttpTestClient
) -> None:
    exchange = begin_voice_exchange(store, SESSION, "utterance-1", "heard", "answered")
    unsettled = _read(client)
    settle_voice_reply(store, SESSION, exchange)

    delta = _read(client, after=unsettled["cursor"], turn=exchange.reply_id)

    [reply] = _turns(delta)
    assert reply["id"] == exchange.reply_id
    assert reply["has_audio"] is True


def test_an_utterance_still_in_progress_is_always_carried(
    store: MemoryStore, client: HttpTestClient
) -> None:
    begin_voice_exchange(store, SESSION, "utterance-1", "heard", "answered")
    first = _read(client)

    again = _read(client, after=first["cursor"])

    assert [intake["turn_id"] for intake in again["voice_intakes"]] == ["utterance-1"]  # type: ignore[union-attr]
    assert [turn["role"] for turn in _turns(again)] == ["assistant"]


def test_a_new_utterance_is_carried_even_once_it_settled(
    store: MemoryStore, client: HttpTestClient
) -> None:
    text_exchange(store, SESSION, "earlier", "earlier reply")
    before = _read(client)

    exchange = begin_voice_exchange(store, SESSION, "utterance-1", "heard", "answered")
    settle_voice_reply(store, SESSION, exchange)
    delta = _read(client, after=before["cursor"])

    assert [intake["status"] for intake in delta["voice_intakes"]] == ["completed"]  # type: ignore[union-attr]
    assert [turn["text"] for turn in _turns(delta)] == ["heard", "answered"]


@pytest.mark.parametrize(
    "cursor",
    [
        "not-a-cursor",
        "original.999999.0",
        "original.1.999",
        "0123456789abcdef0123456789abcdef.2.0",
        "original.-1.0",
        "original.2",
        "original.99999999999999999999.0",
        "original.0.99999999999999999999",
    ],
    ids=[
        "garbage", "unknown-turn", "unknown-intake", "other-generation", "negative", "short",
        "turn-past-sqlite-integer", "ordinal-past-sqlite-integer",
    ],
)
def test_a_cursor_the_server_does_not_recognise_gets_the_full_read(
    store: MemoryStore, client: HttpTestClient, cursor: str
) -> None:
    text_exchange(store, SESSION, "words", "reply")
    full = _read(client)

    answer = _read(client, after=cursor)

    assert "delta" not in answer
    assert _turns(answer) == _turns(full)
    assert answer["cursor"] == full["cursor"]


def test_a_cursor_from_another_conversation_gets_the_full_read(
    store: MemoryStore, client: HttpTestClient
) -> None:
    other = store.create_session()
    store.add_turn(other, "user", "text", "en", "elsewhere")
    elsewhere = client.get(f"/api/sessions/{other}").json()
    text_exchange(store, SESSION, "words", "reply")

    answer = _read(client, after=elsewhere["cursor"])

    assert "delta" not in answer
    assert [turn["text"] for turn in _turns(answer)] == ["words", "reply"]


def test_too_many_named_rows_get_the_full_read(
    store: MemoryStore, client: HttpTestClient
) -> None:
    text_exchange(store, SESSION, "words", "reply")
    full = _read(client)

    answer = client.get(
        f"/api/sessions/{SESSION}",
        params=[("after", full["cursor"]), *(("turn", str(n)) for n in range(1, 100))],
    ).json()

    assert "delta" not in answer
    assert _turns(answer) == _turns(full)


def test_a_retryable_failure_is_always_carried(
    store: MemoryStore, client: HttpTestClient
) -> None:
    store.accept_voice_intake(SESSION, "utterance-1", b"\x01\x00" * 800, 16_000)
    [claim] = store.claim_pending_voice_intakes(SESSION, claimant="test")
    assert store.finish_voice_intake("utterance-1", "failed", claim_token=claim.claim_token or "")
    text_exchange(store, SESSION, "words", "reply")
    first = _read(client)

    again = _read(client, after=first["cursor"])

    [intake] = again["voice_intakes"]  # type: ignore[misc]
    assert intake["turn_id"] == "utterance-1"
    assert intake["retryable"] is True
