"""The loop heartbeat channel a supervisor reads from another process (AC-15).

The supervisor decides to dump a frozen server from one number in a shared
file, so the number must never be read torn, stale from a previous child, or
attributed to a process that is not the server. Each test pins one of those.
"""

from __future__ import annotations

import mmap
import os
import struct
from pathlib import Path

import pytest

from therapy.observability.loop_heartbeat import (
    HEARTBEAT_PATH_ENV,
    INFERENCE_LOOP,
    RECORD_SIZE,
    SERVER_LOOP,
    HeartbeatRecord,
    LoopHeartbeatReader,
    LoopHeartbeatWriter,
    ancestors,
    descends_from,
    stat_fields,
    supervisor_channel_path,
)

pytestmark = pytest.mark.unit

_SEQ_AT = 24


class _Tree:
    """A process tree given as child -> parent."""

    def __init__(self, parents: dict[int, int]) -> None:
        self._parents = parents

    def starttime(self, pid: int) -> int | None:
        return 1 if pid in self._parents else None

    def parent(self, pid: int) -> int | None:
        return self._parents.get(pid)


def _record(
    *, beat_ns: int | None, declared: int = 0, outcome: int = 0
) -> HeartbeatRecord:
    return HeartbeatRecord(
        pid=4242,
        starttime=77,
        beat_ns=beat_ns,
        declared_tracer_pid=declared,
        declaration_outcome=outcome,
    )


@pytest.fixture
def channel(tmp_path: Path) -> LoopHeartbeatReader:
    reader = LoopHeartbeatReader(tmp_path / "heartbeat")
    reader.recreate()
    return reader


def test_a_published_beat_is_read_back_with_its_writer(
    channel: LoopHeartbeatReader,
) -> None:
    writer = LoopHeartbeatWriter(channel.path, pid=4242, starttime=77)

    assert channel.read() == _record(beat_ns=0)
    writer.beat(123_456_789)
    assert channel.read() == _record(beat_ns=123_456_789)
    writer.beat(223_456_789)
    assert channel.read() == _record(beat_ns=223_456_789)


def test_the_tracer_grant_travels_both_ways(channel: LoopHeartbeatReader) -> None:
    writer = LoopHeartbeatWriter(channel.path, pid=4242, starttime=77)
    assert writer.requested_tracer() == 0

    channel.request_tracer(900)
    assert writer.requested_tracer() == 900
    writer.acknowledge_tracer(900, 2)

    assert channel.read() == _record(beat_ns=0, declared=900, outcome=2)


def test_a_channel_nobody_has_published_to_reads_as_nothing(
    channel: LoopHeartbeatReader,
) -> None:
    assert channel.read() is None


def test_a_beat_caught_mid_write_is_never_read(channel: LoopHeartbeatReader) -> None:
    """The identity stays readable; only the beat is withheld while torn."""
    writer = LoopHeartbeatWriter(channel.path, pid=4242, starttime=77)
    writer.beat(1_000)
    with (
        channel.path.open("r+b") as handle,
        mmap.mmap(handle.fileno(), RECORD_SIZE) as raw,
    ):
        (seq,) = struct.unpack_from("<Q", raw, _SEQ_AT)
        # An odd sequence is the writer between its two stores.
        struct.pack_into("<Q", raw, _SEQ_AT, seq + 1)

        assert channel.read() == _record(beat_ns=None)

        struct.pack_into("<Q", raw, _SEQ_AT, seq + 2)
    assert channel.read() == _record(beat_ns=1_000)


def test_a_recreated_channel_cannot_hear_the_previous_child(
    channel: LoopHeartbeatReader,
) -> None:
    previous = LoopHeartbeatWriter(channel.path, pid=4242, starttime=77)
    previous.beat(1_000)

    channel.recreate()
    previous.beat(2_000)

    assert channel.read() is None


def test_a_channel_smaller_than_a_record_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "short"
    path.write_bytes(b"\0" * (RECORD_SIZE - 1))

    with pytest.raises(ValueError, match="smaller than a record"):
        LoopHeartbeatWriter(path, pid=1, starttime=1)


def test_an_unsupervised_server_opens_no_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(HEARTBEAT_PATH_ENV, raising=False)

    assert LoopHeartbeatWriter.from_env() is None


def test_a_supervised_server_publishes_its_own_pid(
    channel: LoopHeartbeatReader, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(HEARTBEAT_PATH_ENV, str(channel.path))

    writer = LoopHeartbeatWriter.from_env()

    assert writer is not None
    try:
        record = channel.read()
    finally:
        writer.close()
    assert record is not None
    assert record.pid == os.getpid()


def test_a_named_channel_that_does_not_exist_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(HEARTBEAT_PATH_ENV, str(tmp_path / "missing"))

    with pytest.raises(FileNotFoundError):
        LoopHeartbeatWriter.from_env()


def test_removing_the_channel_deletes_the_file(channel: LoopHeartbeatReader) -> None:
    channel.remove()

    assert not channel.path.exists()
    assert channel.read() is None


def test_the_server_descends_from_the_launcher_through_the_shim() -> None:
    # supervisor 10 -> uv shim 20 -> server 30 -> helper 40; dumper 11 beside.
    tree = _Tree({40: 30, 30: 20, 20: 10, 10: 1, 11: 10})

    assert ancestors(40, tree) == [30, 20, 10, 1]
    assert descends_from(30, 20, tree)
    assert descends_from(20, 20, tree)
    assert not descends_from(11, 20, tree)
    assert not descends_from(20, 30, tree)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("30 (python) S 20 30 20 0", ["S", "20", "30", "20", "0"]),
        ("30 (a) b) c) R 20", ["R", "20"]),
        ("garbage", None),
    ],
)
def test_proc_stat_is_split_after_the_last_parenthesis(
    text: str, expected: list[str] | None
) -> None:
    assert stat_fields(text) == expected


# --- a channel per loop ----------------------------------------------------------


def test_the_server_keeps_its_channel_and_the_inference_loop_sits_beside_it(
    tmp_path: Path,
) -> None:
    server = supervisor_channel_path(tmp_path, 1234, SERVER_LOOP)
    inference = supervisor_channel_path(tmp_path, 1234, INFERENCE_LOOP)

    assert server == tmp_path / "therapy-loop-heartbeat-1234"
    assert inference == tmp_path / "therapy-loop-heartbeat-1234-inference"


def test_the_inference_loop_publishes_its_own_channel_beside_the_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Named nothing of its own, it derives its file from the server's, and makes it."""
    server_channel = LoopHeartbeatReader(tmp_path / "therapy-loop-heartbeat-1234")
    server_channel.recreate()
    monkeypatch.setenv(HEARTBEAT_PATH_ENV, str(server_channel.path))

    writer = LoopHeartbeatWriter.from_env(INFERENCE_LOOP)

    assert writer is not None
    channel = LoopHeartbeatReader(tmp_path / "therapy-loop-heartbeat-1234-inference")
    try:
        assert channel.follow()
        writer.beat(5_000)
        record = channel.read()
    finally:
        writer.close()
        channel.close()
    assert record is not None
    assert (record.pid, record.beat_ns) == (os.getpid(), 5_000)
    assert server_channel.read() is None, "the server's channel was written to"
    server_channel.remove()


def test_a_followed_channel_hears_only_its_latest_publisher(tmp_path: Path) -> None:
    channel = LoopHeartbeatReader(tmp_path / "heartbeat-inference")
    assert channel.follow() is False
    assert channel.read() is None

    first = LoopHeartbeatWriter.publish(channel.path, pid=4242, starttime=77)
    assert channel.follow() is True
    first.beat(1_000)
    assert channel.follow() is False
    assert channel.read() == _record(beat_ns=1_000)

    second = LoopHeartbeatWriter.publish(channel.path, pid=4343, starttime=78)
    first.beat(2_000)
    assert channel.follow() is True
    channel.request_tracer(900)
    record = channel.read()

    assert record is not None
    assert (record.pid, record.starttime, record.beat_ns) == (4343, 78, 0)
    assert second.requested_tracer() == 900
    assert first.requested_tracer() == 0
    first.close()
    second.close()
    channel.remove()
