"""Boundary tests for the recall messages of the local inference wire format."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from therapy.inference.protocol import (
    MAX_RECALL_ITEMS,
    Frame,
    ProtocolError,
    encode_frame,
    read_frame,
    read_frame_blocking,
    recall_texts,
)

_DIMENSION = 384


def _read(encoded: bytes) -> Frame:
    async def receive() -> Frame:
        reader = asyncio.StreamReader()
        reader.feed_data(encoded)
        reader.feed_eof()
        return await read_frame(reader)

    return asyncio.run(receive())


def _embed(**overrides: object) -> dict[str, object]:
    header: dict[str, object] = {
        "type": "embed",
        "id": "recall-1",
        "account_id": "default",
        "priority": "live_recall",
        "kind": "query",
        "count": 1,
        "deadline_s": 5.0,
    }
    header.update(overrides)
    return header


def _without(header: dict[str, object], key: str) -> dict[str, object]:
    return {name: value for name, value in header.items() if name != key}


def _texts(*texts: object) -> bytes:
    return json.dumps(list(texts)).encode("utf-8")


def _rows(count: int) -> bytes:
    return np.ones((count, _DIMENSION), dtype="<f4").tobytes()


def test_a_recall_request_and_its_answer_round_trip() -> None:
    request = _read(encode_frame(_embed(session_id="s-1"), _texts("how was the week")))
    answer = _read(
        encode_frame(
            {
                "type": "embedding",
                "id": "recall-1",
                "count": 2,
                "dimension": _DIMENSION,
            },
            _rows(2),
        )
    )

    assert request.header["session_id"] == "s-1"
    assert recall_texts(request.payload) == ["how was the week"]
    assert answer.payload == _rows(2)


@pytest.mark.parametrize(
    ("header", "payload"),
    [
        (_embed(unexpected="field"), _texts("q")),
        (_without(_embed(), "account_id"), _texts("q")),
        (_embed(priority="live_stt"), _texts("q")),
        (_embed(kind="passages"), _texts("q")),
        (_embed(count=2), _texts("a", "b")),
        (_embed(kind="documents", count=2), _texts("a")),
        (
            _embed(kind="documents", count=MAX_RECALL_ITEMS + 1),
            _texts(*["a"] * (MAX_RECALL_ITEMS + 1)),
        ),
        (_embed(), _texts("   ")),
        (_embed(), b"not json"),
        (_embed(), json.dumps([7]).encode("utf-8")),
        (_embed(), b""),
        (_embed(deadline_s=0.0), _texts("q")),
        (
            {
                "type": "embedding",
                "id": "recall-1",
                "count": 2,
                "dimension": _DIMENSION,
            },
            _rows(1),
        ),
        (
            {
                "type": "embedding",
                "id": "recall-1",
                "count": 1,
                "dimension": _DIMENSION,
                "extra": 1,
            },
            _rows(1),
        ),
        (
            {
                "type": "hello",
                "warm": True,
                "pid": 7,
                "models": {"stt": "ready", "tts": "ready"},
            },
            b"",
        ),
    ],
    ids=[
        "embed-extra-field",
        "embed-without-account",
        "embed-speech-priority",
        "embed-unknown-kind",
        "query-of-two-texts",
        "documents-count-mismatch",
        "documents-over-the-bound",
        "blank-query",
        "texts-not-json",
        "texts-not-strings",
        "no-texts",
        "no-deadline",
        "embedding-short-payload",
        "embedding-extra-field",
        "hello-without-recall",
    ],
)
def test_recall_messages_outside_the_contract_are_refused(
    header: dict[str, object], payload: bytes
) -> None:
    """Exact keys, a recall priority, bounded texts that match their count.

    Mutation: drop `_require_exact_keys` from `_validate_embed` -> the
    extra-field request is accepted -> RED.
    """
    with pytest.raises(ProtocolError, match="invalid_message"):
        encode_frame(header, payload)


def test_a_hello_names_the_recall_model_beside_speech() -> None:
    frame = _read(
        encode_frame(
            {
                "type": "hello",
                "warm": True,
                "pid": 7,
                "models": {"stt": "ready", "tts": "ready", "recall": "failed"},
            }
        )
    )

    assert frame.header["models"] == {
        "stt": "ready",
        "tts": "ready",
        "recall": "failed",
    }


def test_the_blocking_reader_reads_what_the_stream_reader_reads() -> None:
    encoded = encode_frame(_embed(kind="documents", count=2), _texts("a", "b"))
    offset = 0

    def read_exactly(size: int) -> bytes:
        nonlocal offset
        chunk = encoded[offset : offset + size]
        if len(chunk) < size:
            raise ProtocolError("truncated_frame", "short read")
        offset += size
        return chunk

    assert read_frame_blocking(read_exactly) == _read(encoded)
    assert offset == len(encoded)
