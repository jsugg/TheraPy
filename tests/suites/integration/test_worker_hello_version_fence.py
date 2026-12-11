"""A worker with an incompatible codec is refused before serving conversations."""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import tempfile
from pathlib import Path
from typing import cast

import pytest

from therapy.inference.protocol import ProtocolError
from therapy.inference.protocol import encode_frame as encode_shared_frame
from therapy.voice.workers.client import WorkerClient, WorkerUnavailable
from therapy.voice.workers.protocol import PROTOCOL_VERSION, read_frame, write_frame


@pytest.mark.parametrize("version", [None, 1, 3, 999, True, "private-peer-text"])
def test_the_main_client_refuses_a_mismatched_hello(
    version: object, broad_log: io.StringIO,
) -> None:
    """The initial hello, not the first provisional frame, refuses the pairing."""
    # macOS caps AF_UNIX paths at 104 bytes; pytest's tmp_path there is longer.
    directory = Path(tempfile.mkdtemp(prefix="therapy-fence-", dir="/tmp"))

    async def scenario() -> None:
        header: dict[str, object] = {
            "type": "hello", "v": version, "warm": True, "pid": 321,
            "index": 1, "incarnation": "a" * 32, "boot_id": "b" * 32,
            "checks": {"pipeline": "ready"},
        }
        if version is None:
            del header["v"]
        if version == 3:
            header["future_field"] = True
        connected = asyncio.Event()
        finished = asyncio.Event()

        async def peer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await reader.read(1024)
                writer.write(encode_shared_frame(header, validator=lambda _header, _payload: None))
                await writer.drain()
                connected.set()
                await reader.read()
            finally:
                writer.close()
                await writer.wait_closed()
                finished.set()

        socket = directory / "w.sock"
        assert len(str(socket).encode()) <= 104
        server = await asyncio.start_unix_server(peer, path=socket)
        client = WorkerClient(socket, worker_count=2)
        try:
            async with server:
                try:
                    for _attempt in range(2):
                        with pytest.raises(WorkerUnavailable) as refused:
                            await client.hello(deadline_s=5.0)
                        assert connected.is_set()
                        assert refused.value.kind == "version"
                        assert isinstance(refused.value.__cause__, ProtocolError)
                        assert "protocol version mismatch" in str(refused.value.__cause__)
                finally:
                    await asyncio.wait_for(client.close(), 5.0)
        finally:
            server.close()
            await server.wait_closed()
            await asyncio.wait_for(finished.wait(), 5.0)

    try:
        asyncio.run(scenario())
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    events = [cast("dict[str, object]", json.loads(line))
              for line in broad_log.getvalue().splitlines()]
    mismatches = [event for event in events if event.get("event.name") == "worker.protocol_version_mismatch"]
    assert len(mismatches) == 1
    assert mismatches[0]["severity"] == "ERROR"
    assert mismatches[0]["expected_version"] == PROTOCOL_VERSION
    expected_version = version if type(version) is int else "missing" if version is None else "invalid"
    assert mismatches[0]["received_version"] == expected_version
    assert "private-peer-text" not in broad_log.getvalue()


def test_a_late_answer_to_an_abandoned_hello_never_answers_the_next_one() -> None:
    """R4ft6d addendum 2 (c): a worker's `hello` answer goes to the `hello` that asked.

    The real client against a socket that reads two questions and answers neither
    until both were read (events, no sleeps): the first question's 50 ms deadline
    gives up on it, the second is asked, and only then is the first answered, warm,
    and the second after it, not warm.

    Window: the second `hello`, from its question to its return, under a 10 s hang
    guard. Reddening value: `warm` True in what it returns (before this: the first
    question's answer completed the second's waiter). Mutation: the reader hands an
    answer to whoever waits, whatever its id.
    """
    guard_s = 10.0
    directory = Path(tempfile.mkdtemp(prefix="therapy-fence-", dir="/tmp"))

    async def scenario() -> tuple[str, dict[str, object]]:
        both_asked = asyncio.Event()
        answer_now = asyncio.Event()

        async def peer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                abandoned = await read_frame(reader, worker_count=2)
                current = await read_frame(reader, worker_count=2)
                both_asked.set()
                await answer_now.wait()
                for question, warm in ((abandoned, True), (current, False)):
                    await write_frame(
                        writer,
                        {
                            "type": "hello",
                            **({"id": question.header["id"]} if "id" in question.header else {}),
                            "v": PROTOCOL_VERSION, "warm": warm, "pid": 321, "index": 1,
                            "incarnation": "a" * 32, "boot_id": "b" * 32,
                            "checks": {"pipeline": "ready"},
                        },
                        worker_count=2,
                    )
                await reader.read()
            finally:
                writer.close()

        socket = directory / "s.sock"
        server = await asyncio.start_unix_server(peer, path=str(socket))
        client = WorkerClient(socket, worker_count=2)
        try:
            try:
                await client.hello(deadline_s=0.05)
            except WorkerUnavailable as given_up:
                first = given_up.kind
            else:
                first = "answered"
            second = asyncio.ensure_future(client.hello(deadline_s=guard_s))
            await asyncio.wait_for(both_asked.wait(), guard_s)
            answer_now.set()
            return first, await asyncio.wait_for(second, guard_s)
        finally:
            await client.close()
            server.close()
            await server.wait_closed()

    first, second = asyncio.run(scenario())
    print(f"[worker hello] first={first} second={second} reddening=(second warm True)")
    assert first == "deadline", "the first hello was not given up on at its deadline"
    assert second.get("warm") is False, (
        f"the second hello was answered with another question's answer: {second}"
    )
    assert "id" not in second
