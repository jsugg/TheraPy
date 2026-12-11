"""Blocking requests to the inference service's recall lane.

Recall is asked from executor threads (`ContextAssembler.assemble` runs in the
realtime pool), never from an event loop, so it cannot share the loop-bound
`InferenceClient`. Each request opens its own connection: a Unix-socket connect
costs microseconds, the service orders work by priority rather than by
connection, and a caller that gives up closes its socket, which the service
reads as a cancel.
"""

from __future__ import annotations

import json
import socket
import time
import uuid
from collections.abc import Sequence
from typing import cast

import numpy as np
from numpy.typing import NDArray

from therapy.inference.client import InferenceUnavailable, owner_fields
from therapy.inference.protocol import (
    ProtocolError,
    RecallKind,
    encode_frame,
    read_frame_blocking,
)


def _receive_exactly(connection: socket.socket, size: int, deadline: float) -> bytes:
    received = bytearray()
    while len(received) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError
        connection.settimeout(remaining)
        chunk = connection.recv(min(size - len(received), 1 << 20))
        if not chunk:
            raise ProtocolError("truncated_frame", "the service closed mid-frame")
        received += chunk
    return bytes(received)


def embed(
    socket_path: str,
    *,
    kind: RecallKind,
    texts: Sequence[str],
    priority: str,
    deadline_s: float,
) -> NDArray[np.float32]:
    """Embed `texts` in the service: one row per text, in order.

    The request names the calling thread's conversation (`session_owner`).
    Raises `InferenceUnavailable` for anything short of an answer.
    """
    request_id = uuid.uuid4().hex
    try:
        request = encode_frame(
            {
                "type": "embed",
                "id": request_id,
                **owner_fields(),
                "priority": priority,
                "kind": kind,
                "count": len(texts),
                "deadline_s": deadline_s,
            },
            json.dumps(list(texts), ensure_ascii=False).encode("utf-8"),
        )
    except ProtocolError as exc:
        raise InferenceUnavailable("invalid_request") from exc
    deadline = time.monotonic() + deadline_s
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(deadline_s)
            try:
                connection.connect(socket_path)
            except OSError as exc:
                raise InferenceUnavailable("connect") from exc
            connection.sendall(request)
            frame = read_frame_blocking(
                lambda size: _receive_exactly(connection, size, deadline)
            )
    except TimeoutError as exc:
        raise InferenceUnavailable("deadline") from exc
    except (OSError, ProtocolError) as exc:
        raise InferenceUnavailable("socket") from exc
    header = frame.header
    if header.get("id") != request_id:
        raise InferenceUnavailable("protocol")
    if header["type"] == "error":
        raise InferenceUnavailable(str(header["kind"]))
    if header["type"] != "embedding" or header["count"] != len(texts):
        raise InferenceUnavailable("protocol")
    dimension = cast(int, header["dimension"])
    return (
        np.frombuffer(frame.payload, dtype="<f4")
        .reshape(len(texts), dimension)
        .astype(np.float32)
    )
