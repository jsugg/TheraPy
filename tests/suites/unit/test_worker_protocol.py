"""The conversation worker's `hello`, and the slot numbers it may carry."""

from __future__ import annotations

import asyncio

import pytest

from therapy.inference.protocol import ProtocolError
from therapy.inference.protocol import encode_frame as encode_shared_frame
from therapy.voice.workers.protocol import PROTOCOL_VERSION, encode_frame, read_frame
from therapy.voice.workers.settings import (
    VOICE_WORKERS_ENV,
    WorkerPoolSettings,
    voice_worker_count,
)


def _answer(index: int) -> dict[str, object]:
    return {
        "type": "hello",
        "v": PROTOCOL_VERSION,
        "warm": True,
        "pid": 321,
        "index": index,
        "incarnation": "a" * 32,
        "boot_id": "b" * 32,
        "checks": {"pipeline": "ready", "inference": "ready"},
    }


def _decoded(encoded: bytes, worker_count: int) -> dict[str, object]:
    async def decode() -> dict[str, object]:
        reader = asyncio.StreamReader()
        reader.feed_data(encoded)
        reader.feed_eof()
        return (await read_frame(reader, worker_count=worker_count)).header

    return asyncio.run(decode())


@pytest.mark.parametrize("version", [None, 1, 999, True])
def test_hello_refuses_an_incompatible_worker_before_control(version: object) -> None:
    """The old bare hello and a different revision cannot admit conversations."""
    header = {**_answer(1), "v": version}
    if version is None:
        del header["v"]
    with pytest.raises(ProtocolError, match="protocol version mismatch") as refused:
        _decoded(encode_shared_frame(header, validator=lambda _header, _payload: None), 2)
    assert refused.value.kind == "version"


def test_the_question_and_the_answer_round_trip_and_nothing_else_passes() -> None:
    question = encode_frame({"type": "hello"}, worker_count=2)
    answer = encode_frame(_answer(2), worker_count=2)

    assert _decoded(question, 2) == {"type": "hello", "payload_bytes": 0}
    assert _decoded(answer, 2) == {**_answer(2), "payload_bytes": 0}
    with pytest.raises(ProtocolError, match="pid must be a positive integer"):
        encode_frame({**_answer(1), "pid": True}, worker_count=2)
    with pytest.raises(ProtocolError, match="message fields"):
        encode_frame({**_answer(1), "unexpected": "field"}, worker_count=2)
    with pytest.raises(ProtocolError, match="incarnation"):
        encode_frame({**_answer(1), "incarnation": "A" * 32}, worker_count=2)
    with pytest.raises(ProtocolError, match="checks"):
        encode_frame({**_answer(1), "checks": {"pipeline": "done"}}, worker_count=2)


def test_a_future_hello_with_new_fields_is_a_version_mismatch() -> None:
    header = {**_answer(1), "v": 3, "future_field": True}
    with pytest.raises(ProtocolError, match="protocol version mismatch") as refused:
        _decoded(encode_shared_frame(header, validator=lambda _header, _payload: None), 2)
    assert refused.value.kind == "version"


def test_a_check_that_does_not_apply_to_the_worker_is_carried_as_such() -> None:
    """C2 §6.4 (S6): a test-mode worker's `inference` check is `not_applicable`.

    Test mode starts no inference service, so the check is neither ready nor
    failed. RED at 9a246e1: the worker could not even send that hello (`checks
    contain an invalid entry`). Mutation: drop it from `CHECK_STATES` -> RED.
    """
    answer = {
        **_answer(1),
        "checks": {"turn_detection": "ready", "inference": "not_applicable"},
    }

    decoded = _decoded(encode_frame(answer, worker_count=1), 1)

    assert decoded == {**answer, "payload_bytes": 0}


@pytest.mark.parametrize("configured", [1, 2, 3])
def test_an_answer_names_a_slot_from_one_to_the_configured_count(
    configured: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`THERAPY_VOICE_WORKERS` bounds the slot an answer may come from."""
    monkeypatch.setenv(VOICE_WORKERS_ENV, str(configured))
    worker_count = voice_worker_count()

    accepted = [
        _decoded(encode_frame(_answer(index), worker_count=worker_count), worker_count)
        for index in range(1, configured + 1)
    ]

    assert [header["index"] for header in accepted] == list(range(1, configured + 1))
    for outside in (0, configured + 1, True):
        with pytest.raises(ProtocolError, match="index must identify"):
            encode_frame(_answer(outside), worker_count=worker_count)
    # Read side too: a peer configured for more slots cannot answer as one of them.
    wider = encode_frame(_answer(configured + 1), worker_count=configured + 1)
    with pytest.raises(ProtocolError, match="index must identify"):
        _decoded(wider, worker_count)


@pytest.mark.parametrize("raw", ["0", "65", "two", "-1"])
def test_a_worker_count_outside_its_range_is_refused(
    raw: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VOICE_WORKERS_ENV, raw)

    with pytest.raises(ValueError, match=VOICE_WORKERS_ENV):
        voice_worker_count()


def test_two_workers_unless_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(VOICE_WORKERS_ENV, raising=False)

    assert voice_worker_count() == 2
    assert voice_worker_count({VOICE_WORKERS_ENV: "64"}) == 64


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("THERAPY_WORKER_HELLO_MISSES", "0"),
        ("THERAPY_WORKER_HELLO_INTERVAL_S", "0"),
        ("THERAPY_WORKER_WARM_TIMEOUT_S", "-1"),
        ("THERAPY_WORKER_WARM_TIMEOUT_S", "soon"),
    ],
)
def test_a_worker_pool_setting_out_of_range_is_refused_in_a_workers_terms(
    name: str, raw: str
) -> None:
    """Checked with the count, at once; the refusal names no other service."""
    with pytest.raises(ValueError, match=r"liveness|WARM_TIMEOUT") as refused:
        WorkerPoolSettings.from_env({name: raw})

    print(f"[settings] {name}={raw!r}: {refused.value}")
    assert "inference" not in str(refused.value)
    defaults = WorkerPoolSettings.from_env({})
    assert (defaults.worker_count, defaults.warm_timeout_s) == (2, 240.0)


@pytest.mark.parametrize(
    "header",
    [{"type": "hello", "id": "hello-1"}, {**_answer(2), "id": "hello-1"}],
    ids=["named-question", "named-answer"],
)
def test_a_hello_may_name_itself_and_its_answer_may_echo_the_name(
    header: dict[str, object],
) -> None:
    assert _decoded(encode_frame(header, worker_count=2), 2) == {**header, "payload_bytes": 0}


@pytest.mark.parametrize(
    "header",
    [
        {"type": "hello", "id": ""},
        {"type": "hello", "id": 7},
        {**_answer(2), "id": "x" * 4096},
        {"type": "hello", "id": "hello-1", "warm": True},
    ],
    ids=["empty-id", "numeric-id", "oversized-id", "half-an-answer"],
)
def test_a_hello_with_a_malformed_name_is_refused(header: dict[str, object]) -> None:
    with pytest.raises(ProtocolError):
        encode_frame(header, worker_count=2)
