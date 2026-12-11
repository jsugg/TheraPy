"""The stack's one recall model lives in the shared inference process (C2 S1, LD9).

The service builds it at start-up, before it says warm, and answers recall in a
lane of its own that gives way to live speech. The server reaches it through
`InferenceEmbeddingBackend` and never reads the weights itself; each request
names whose conversation it serves and how urgently.

Stand-in models throughout: `inference_synthesizer_fixture` for speech and
`inference_recall_fixture` for recall, as in the other inference tests.

RED at 175ada5: there is no `embed` message, no recall lane, no
`InferenceEmbeddingBackend` and no `models.serving` record, and the server
spawns a `therapy-embeddings` child for a copy of the weights of its own. (The
`tts.voice.load` witness is not what reds: inference emits it since 056229a.)
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import sys
import time
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from tests.suites.integration import inference_recall_fixture as recall_fixture
from tests.suites.integration.inference_synthesizer_fixture import read_markers
from tests.utils.inference_warm import started, warm_hello
from therapy.inference.client import InferenceClient, SynthesisStream

_SPEECH = "tests.suites.integration.inference_synthesizer_fixture"
_RECALL = "tests.suites.integration.inference_recall_fixture"
_VOICE = {"language": "en-us", "voice": "af_heart"}
#: Long enough for a recall the lane wrongly let through to have run.
_SETTLE_S = 0.3


def _pcm(marker: str) -> bytes:
    encoded = marker.encode("ascii")
    return encoded if len(encoded) % 2 == 0 else encoded + b"\0"


async def _wait_for(
    predicate: Callable[[], bool], message: str, timeout: float = 5.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(message)


@dataclass(slots=True)
class _Service:
    socket_path: Path
    speech_log: Path
    recall_log: Path
    releases: Path
    output: list[str] = field(default_factory=list[str])
    hello: dict[str, object] = field(default_factory=dict[str, object])
    #: The recall markers on disk the moment the service first said warm.
    built_at_warm: tuple[str, ...] = ()

    @property
    def pid(self) -> int:
        return cast(int, self.hello["pid"])

    def release(self, marker: str) -> None:
        (self.releases / marker).touch()

    def speech_markers(self) -> list[str]:
        return read_markers(self.speech_log)

    def recall_markers(self) -> list[str]:
        return recall_fixture.read_markers(self.recall_log)

    def records(self) -> list[dict[str, object]]:
        found: list[dict[str, object]] = []
        for line in self.output:
            with suppress(json.JSONDecodeError):
                record = json.loads(line)
                if isinstance(record, dict):
                    found.append(cast("dict[str, object]", record))
        return found

    def events(self, name: str) -> list[dict[str, object]]:
        return [record for record in self.records() if record.get("event.name") == name]

    def loads(self) -> list[dict[str, object]]:
        """Every `<something>.load` record: what AC-14's matcher reads."""
        return [
            record
            for record in self.records()
            if str(record.get("event.name", "")).endswith(".load")
        ]


async def _drain(stream: asyncio.StreamReader, lines: list[str]) -> None:
    while line := await stream.readline():
        lines.append(line.decode("utf-8", errors="replace"))


@asynccontextmanager
async def _service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[_Service]:
    releases = tmp_path / "releases"
    releases.mkdir()
    service = _Service(
        socket_path=Path("/tmp") / f"therapy-recall-{uuid.uuid4().hex}.sock",
        speech_log=tmp_path / "speech.log",
        recall_log=tmp_path / "recall.log",
        releases=releases,
    )
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setenv("THERAPY_INFERENCE_DECODER_FACTORY", f"{_SPEECH}:create_decoder")
    monkeypatch.setenv(
        "THERAPY_INFERENCE_SYNTHESIZER_FACTORY", f"{_SPEECH}:create_synthesizer"
    )
    monkeypatch.setenv(
        "THERAPY_INFERENCE_EMBEDDER_FACTORY", f"{_RECALL}:create_embedder"
    )
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_LOG_PATH", str(service.speech_log))
    monkeypatch.setenv(recall_fixture.RECALL_LOG_ENV, str(service.recall_log))
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_RELEASE_DIR", str(releases))
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "therapy.inference",
        "--socket",
        str(service.socket_path),
        stdout=asyncio.subprocess.PIPE,
    )
    assert process.stdout is not None
    drain = asyncio.create_task(_drain(process.stdout, service.output))
    probe = InferenceClient(service.socket_path, deadline_s=2.0)
    try:
        await started(service.socket_path.exists, "service socket was not created")
        hello = await warm_hello(probe)
        service.built_at_warm = tuple(service.recall_markers())
        service.hello = hello
        yield service
    finally:
        await probe.close()
        if process.returncode is None:
            process.terminate()
            with suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), 3.0)
        if process.returncode is None:
            process.kill()
            await process.wait()
        with suppress(TimeoutError):
            await asyncio.wait_for(drain, 3.0)


async def _collect(stream: SynthesisStream) -> int:
    return len([batch async for batch in stream])


def test_recall_is_answered_by_the_inference_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A query and a documents batch longer than one chunk, embedded over there.

    Mutation: drop the `embed` dispatch in `InferenceService._connection` -> no
    answer arrives -> `InferenceUnavailable("deadline")` -> RED.
    """
    from therapy.knowledge.embeddings import InferenceEmbeddingBackend

    passages = [f"note {index}" for index in range(20)]

    async def exercise() -> tuple[_Service, np.ndarray, list[np.ndarray]]:
        async with _service(tmp_path, monkeypatch) as service:
            backend = InferenceEmbeddingBackend(
                str(service.socket_path), deadline_s=5.0
            )
            query = await asyncio.to_thread(backend.embed_query, "how was the week")
            documents = await asyncio.to_thread(backend.embed_documents, passages)
            return service, query, documents

    service, query, documents = asyncio.run(exercise())

    np.testing.assert_allclose(
        query, recall_fixture.stand_in_vector("query: how was the week"), atol=1e-6
    )
    assert len(documents) == len(passages)
    for text, vector in zip(passages, documents, strict=True):
        np.testing.assert_allclose(
            vector, recall_fixture.stand_in_vector(f"passage: {text}"), atol=1e-6
        )
    assert service.recall_markers() == [
        f"build:{service.pid}",
        f"embed:{service.pid}:how was the week",
        *(f"embed:{service.pid}:{text}" for text in passages),
    ]


def test_the_server_reads_no_recall_weights_beside_the_inference_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Main's start-up recall warm-up, and a recall after it, both ask the service.

    Mutation: `backend_for` ignores `THERAPY_INFERENCE_SOCKET` -> main builds an
    `_EmbeddingWorker`, its own `therapy-embeddings` child -> RED.
    """
    from therapy.knowledge import embeddings
    from therapy.server import app as app_mod

    spawned: list[str] = []

    class _RefusedChild:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            spawned.append("therapy-embeddings child")
            raise AssertionError("the server spawned a recall model of its own")

    def _refused_read(_backend: object) -> object:
        spawned.append("in-process weights")
        raise AssertionError("the server read the recall weights itself")

    monkeypatch.setattr(embeddings, "_EmbeddingWorker", _RefusedChild)
    monkeypatch.setattr(embeddings.FastEmbedBackend, "_read_weights", _refused_read)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv("THERAPY_INFERENCE_PROCESS", raising=False)

    async def exercise() -> tuple[_Service, bool, list[np.ndarray]]:
        async with _service(tmp_path, monkeypatch) as service:
            monkeypatch.setenv("THERAPY_INFERENCE_SOCKET", str(service.socket_path))
            warmed = await app_mod._prewarm_memory()  # pyright: ignore[reportPrivateUsage]
            backend = embeddings.backend_for(tmp_path)
            vectors = await asyncio.to_thread(
                backend.embed_documents, ["a first note", "a second note"]
            )
            return service, warmed, vectors

    service, warmed, vectors = asyncio.run(exercise())

    assert spawned == []
    assert warmed is True
    assert len(vectors) == 2
    assert not [
        child
        for child in multiprocessing.active_children()
        if child.name == "therapy-embeddings"
    ]
    assert service.recall_markers()[1:] == [
        f"embed:{service.pid}:warm",
        f"embed:{service.pid}:a first note",
        f"embed:{service.pid}:a second note",
    ]


def test_the_recall_model_is_built_before_warm_and_never_on_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One build, at start-up, labelled ``startup``; requests after warm build nothing.

    Mutation: `_load` skips `_build_embedder` and `_serve_recall` builds it on
    first use -> no build when the service says warm, and the first request's
    `embeddings.load` reads ``connection`` -> RED.
    """
    from therapy.knowledge.embeddings import InferenceEmbeddingBackend

    async def exercise() -> _Service:
        async with _service(tmp_path, monkeypatch) as service:
            backend = InferenceEmbeddingBackend(
                str(service.socket_path), deadline_s=5.0
            )
            for text in ("the first turn", "the second turn"):
                await asyncio.to_thread(backend.embed_query, text)
            await asyncio.to_thread(backend.embed_documents, ["a note"])
            await _wait_for(
                lambda: len(service.events("inference.request")) >= 3,
                "the service did not report its recall requests",
            )
            return service

    service = asyncio.run(exercise())

    builds = [
        marker for marker in service.recall_markers() if marker.startswith("build:")
    ]
    recall_loads = [
        (load.get("operation"), load.get("outcome"))
        for load in service.loads()
        if load.get("event.name") == "embeddings.load"
    ]
    assert cast("dict[str, object]", service.hello["models"])["recall"] == "ready"
    assert service.built_at_warm == (f"build:{service.pid}",)
    assert builds == [f"build:{service.pid}"]
    assert recall_loads == [("startup", "success")]
    assert [
        load for load in service.loads() if load.get("operation") == "connection"
    ] == []


def test_the_inference_process_records_once_that_it_is_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record AC-14 requires from the inference process (harness M3).

    Mutation: `_settle` calls `declare_serving()` rather than `announce_serving`
    -> serving is declared and nothing says so -> RED.
    """

    async def exercise() -> _Service:
        async with _service(tmp_path, monkeypatch) as service:
            await _wait_for(
                lambda: bool(service.events("models.serving")),
                "the service never recorded that it is serving",
            )
            return service

    service = asyncio.run(exercise())

    assert [
        (record.get("component"), record.get("pid"), record.get("operation"))
        for record in service.events("models.serving")
    ] == [("inference", service.pid, "startup")]


def test_a_recall_request_names_whose_conversation_it_serves_and_how_urgently(
    tmp_path: Path,
) -> None:
    """Account and session per request, from the calling thread's context.

    Mutation: drop `**owner_fields()` from the `embed` header -> the request is
    refused at encode (`account_id` is required) -> RED.
    """
    from therapy.inference.protocol import read_frame, write_frame
    from therapy.knowledge.embeddings import InferenceEmbeddingBackend, recall_priority
    from therapy.voice.fence import DEFAULT_ACCOUNT_ID, own_session

    del tmp_path
    session_id = uuid.uuid4().hex
    headers: list[dict[str, object]] = []

    async def answer(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            frame = await read_frame(reader)
            headers.append(dict(frame.header))
            count = cast(int, frame.header["count"])
            rows = np.tile(recall_fixture.stand_in_vector("any"), (count, 1))
            await write_frame(
                writer,
                {
                    "type": "embedding",
                    "id": frame.header["id"],
                    "count": count,
                    "dimension": recall_fixture.DIMENSION,
                },
                rows.astype("<f4").tobytes(),
            )
        finally:
            writer.close()

    async def exercise() -> None:
        socket_path = Path("/tmp") / f"therapy-recall-owner-{uuid.uuid4().hex}.sock"
        backend = InferenceEmbeddingBackend(str(socket_path), deadline_s=5.0)

        async def live_turn() -> None:
            own_session(session_id)
            with recall_priority("live_recall"):
                await asyncio.to_thread(backend.embed_query, "how was the week")

        server = await asyncio.start_unix_server(answer, path=str(socket_path))
        try:
            async with server:
                await asyncio.create_task(live_turn())
                await asyncio.to_thread(backend.embed_documents, ["a note"])
        finally:
            socket_path.unlink(missing_ok=True)

    asyncio.run(exercise())

    live, unowned = headers
    assert (
        live["account_id"],
        live.get("session_id"),
        live["priority"],
        live["kind"],
    ) == (DEFAULT_ACCOUNT_ID, session_id, "live_recall", "query")
    assert (
        unowned["account_id"],
        unowned.get("session_id"),
        unowned["priority"],
        unowned["kind"],
    ) == (DEFAULT_ACCOUNT_ID, None, "background", "documents")


def test_a_background_recall_waits_out_a_live_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent native work costs the sum here; the live decode goes alone.

    Mutation: `InferenceService._next_unit` starts a unit on a free model
    beside one short of its suspect time (no one slot) -> the recall runs while
    the decode is held -> RED.
    """
    from therapy.knowledge.embeddings import InferenceEmbeddingBackend

    async def exercise() -> tuple[_Service, list[str]]:
        async with _service(tmp_path, monkeypatch) as service:
            client = InferenceClient(service.socket_path, deadline_s=5.0)
            backend = InferenceEmbeddingBackend(
                str(service.socket_path), deadline_s=5.0
            )
            try:
                decode = asyncio.create_task(
                    client.transcribe(
                        _pcm("hold-live"), no_speech=0.6, priority="live_stt"
                    )
                )
                await _wait_for(
                    lambda: "decode:hold-live" in service.speech_markers(),
                    "the live decode did not start",
                )
                recall = asyncio.create_task(
                    asyncio.to_thread(backend.embed_query, "after the decode")
                )
                await asyncio.sleep(_SETTLE_S)
                during = service.recall_markers()
                service.release("hold-live")
                await decode
                await recall
            finally:
                await client.close()
            return service, during

    service, during = asyncio.run(exercise())

    assert f"embed:{service.pid}:after the decode" not in during
    assert f"embed:{service.pid}:after the decode" in service.recall_markers()


def test_a_departing_reply_lets_a_live_recall_go_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§6.4: a live recall comes ahead of a departing conversation's reply.

    Mutation: `InferenceService._next_unit` starts a unit on a free model
    beside one short of its suspect time (no one slot) -> the departing reply
    binds and synthesizes while the recall is held -> RED.
    """
    from therapy.knowledge.embeddings import InferenceEmbeddingBackend, recall_priority

    async def exercise() -> tuple[_Service, list[str], int]:
        async with _service(tmp_path, monkeypatch) as service:
            client = InferenceClient(service.socket_path, deadline_s=5.0)
            backend = InferenceEmbeddingBackend(
                str(service.socket_path), deadline_s=5.0
            )

            async def live_recall() -> np.ndarray:
                with recall_priority("live_recall"):
                    return await asyncio.to_thread(backend.embed_query, "hold-recall")

            try:
                recall = asyncio.create_task(live_recall())
                await _wait_for(
                    lambda: (
                        f"embed:{service.pid}:hold-recall" in service.recall_markers()
                    ),
                    "the live recall did not start",
                )
                reply = asyncio.create_task(
                    _collect(
                        client.synthesize(
                            "departing|reply", **_VOICE, priority="departing"
                        )
                    )
                )
                await asyncio.sleep(_SETTLE_S)
                during = [
                    *service.speech_markers(),
                    *read_markers(service.speech_log.with_suffix(".binds")),
                ]
                service.release("hold-recall")
                await recall
                batches = await reply
            finally:
                await client.close()
            return service, during, batches

    service, during, batches = asyncio.run(exercise())

    assert during == []
    assert batches == 2
    assert service.speech_markers() == ["batch:departing", "batch:reply"]
