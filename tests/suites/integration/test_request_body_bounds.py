"""Preflight and streaming bounds for API request bodies."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import IO, TYPE_CHECKING, Any, Protocol, cast

import pytest
from starlette.requests import ClientDisconnect

if TYPE_CHECKING:
    from fastapi.testclient import TestClient


class _HttpResponse(Protocol):
    status_code: int

    def json(self) -> Any: ...


class HttpTestClient(Protocol):
    def post(
        self,
        url: str,
        *,
        content: Iterable[bytes] | bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> _HttpResponse: ...

    def request(
        self,
        method: str,
        url: str,
        *,
        content: Iterable[bytes] | bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> _HttpResponse: ...

_MIB = 1024 * 1024
_CHUNK = 64 * 1024


def _chunks(body: bytes) -> Iterator[bytes]:
    for start in range(0, len(body), _CHUNK):
        yield body[start : start + _CHUNK]


@dataclass
class _Arrival:
    status: int | None
    body: bytes
    pulled: int
    reads: int
    seconds: float
    open_at_response: int | None
    open_at_end: int | None


def _drive(
    client: HttpTestClient,
    path: str,
    headers: dict[str, str],
    pieces: Iterable[bytes],
    *,
    ending: str = "eof",
    method: str = "POST",
    spools: _Spools | None = None,
    chunk_delay_s: float = 0,
    fast_pieces: int = 0,
) -> _Arrival:
    """Run one request through the app's ASGI callable, counting every read.

    `ending` is what follows the last piece: the end of the body (`eof`), the
    client going away (`disconnect`), or nothing for five seconds (`stall`).
    With `spools`, it also counts the spool files still open as the response
    starts and as the app returns, before garbage collection can close them.
    """
    from therapy.server import app as app_mod

    pulled = reads = 0
    status: int | None = None
    open_at_response: int | None = None
    open_at_end: int | None = None
    sent: list[bytes] = []
    remaining = iter(pieces)

    async def receive() -> dict[str, object]:
        nonlocal pulled, reads
        reads += 1
        piece = next(remaining, None)
        if piece is not None:
            if reads > fast_pieces and chunk_delay_s:
                await asyncio.sleep(chunk_delay_s)
            pulled += len(piece)
            return {"type": "http.request", "body": piece, "more_body": True}
        if ending == "stall":
            await asyncio.sleep(5)
            return {"type": "http.disconnect"}
        if ending == "disconnect":
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: MutableMapping[str, Any]) -> None:
        nonlocal status, open_at_response
        if message["type"] == "http.response.start":
            status = int(message["status"])
            if spools is not None:
                open_at_response = sum(1 for file in spools.files if not file.closed)
        elif message["type"] == "http.response.body":
            sent.append(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            *(
                (name.lower().encode(), value.encode())
                for name, value in headers.items()
            ),
        ],
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
        "state": {},
    }
    portal = cast("TestClient", client).portal
    assert portal is not None

    async def run() -> None:
        nonlocal open_at_end
        try:
            await app_mod.app(scope, receive, send)
        except ClientDisconnect:
            if ending != "disconnect":
                raise
        finally:
            if spools is not None:
                open_at_end = sum(1 for file in spools.files if not file.closed)

    started = time.monotonic()
    portal.call(run)
    return _Arrival(
        status,
        b"".join(sent),
        pulled,
        reads,
        time.monotonic() - started,
        open_at_response,
        open_at_end,
    )


class _SpoolFile:
    """A spool's on-disk file that remembers how large it was when closed."""

    def __init__(self, file: IO[bytes]) -> None:
        self._file = file
        self.size_at_close: int | None = None

    def __getattr__(self, name: str) -> object:
        return getattr(self._file, name)

    @property
    def closed(self) -> bool:
        return self._file.closed

    def close(self) -> None:
        if not self._file.closed:
            self._file.flush()
            self.size_at_close = os.fstat(self._file.fileno()).st_size
        self._file.close()


@dataclass
class _Spools:
    directory: Path
    files: list[_SpoolFile]

    def open_descriptors(self) -> list[str]:
        links: list[str] = []
        for fd in os.listdir("/proc/self/fd"):
            try:
                links.append(os.readlink(f"/proc/self/fd/{fd}"))
            except OSError:
                continue
        return [link for link in links if link.startswith(str(self.directory))]


@pytest.fixture
def spools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Spools:
    """Every file a multipart spool rolls over to disk, made in `tmp_path`."""
    directory = tmp_path / "spool"
    directory.mkdir()
    made: list[_SpoolFile] = []
    real = tempfile.TemporaryFile

    def record(*args: Any, **kwargs: Any) -> _SpoolFile:
        kwargs["dir"] = directory
        file = _SpoolFile(cast("IO[bytes]", real(*args, **kwargs)))
        made.append(file)
        return file

    monkeypatch.setattr(tempfile, "TemporaryFile", record)
    return _Spools(directory, made)


def _arrive(
    client: HttpTestClient, path: str, content_type: str, body: bytes
) -> tuple[int | None, int]:
    """POST `body` in chunks with no declared length; the status, and bytes pulled."""
    from therapy.server import app as app_mod

    pulled = 0
    status: int | None = None
    pieces = _chunks(body)

    async def receive() -> dict[str, object]:
        nonlocal pulled
        piece = next(pieces, None)
        if piece is None:
            return {"type": "http.request", "body": b"", "more_body": False}
        pulled += len(piece)
        return {"type": "http.request", "body": piece, "more_body": True}

    async def send(message: MutableMapping[str, Any]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", b"testserver"), (b"content-type", content_type.encode())],
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
        "state": {},
    }
    portal = cast("TestClient", client).portal
    assert portal is not None
    portal.call(app_mod.app, scope, receive, send)
    return status, pulled


def _turn_body(size: int) -> bytes:
    head = json.dumps({"text": "hola"}).encode()
    return head[:-1] + b" " * (size - len(head)) + b"}"


class _Turns:
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def turn(self, text: str, *_args: object, **_kwargs: object) -> object:
        self.texts.append(text)
        raise KeyError("no such session")


@pytest.fixture
def turns(monkeypatch: pytest.MonkeyPatch) -> _Turns:
    from therapy.server import app as app_mod

    service = _Turns()
    monkeypatch.setattr(app_mod, "_text_turn_service", lambda: service)
    return service


def test_a_text_turn_at_the_bound_reaches_its_handler(
    client: HttpTestClient, turns: _Turns
) -> None:
    from therapy.server.app import MAX_API_BODY_BYTES

    response = client.post(
        "/api/turn",
        content=_chunks(_turn_body(MAX_API_BODY_BYTES)),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 404
    assert turns.texts == ["hola"]


def test_a_streamed_text_turn_past_the_bound_is_refused_unread(
    client: HttpTestClient, turns: _Turns
) -> None:
    from therapy.server.app import MAX_API_BODY_BYTES

    status, pulled = _arrive(
        client, "/api/turn", "application/json", _turn_body(4 * MAX_API_BODY_BYTES)
    )

    assert status == 413
    assert turns.texts == []
    assert pulled <= MAX_API_BODY_BYTES + _CHUNK


def test_a_declared_length_past_the_bound_is_refused_before_reading(
    client: HttpTestClient, turns: _Turns
) -> None:
    from therapy.server.app import MAX_API_BODY_BYTES

    body = _turn_body(MAX_API_BODY_BYTES + 1)
    arrival = _drive(
        client,
        "/api/turn",
        {"Content-Type": "application/json", "Content-Length": str(len(body))},
        _chunks(body),
    )

    assert arrival.status == 413
    assert json.loads(arrival.body) == {"detail": "Request body is too large"}
    assert turns.texts == []
    assert arrival.reads == 0


@pytest.mark.parametrize(
    ("path", "content_type", "declared"),
    [
        ("/api/research/41/reindex", "application/json", 1024 * 1024 + 1),
        ("/api/research/ingest", "multipart/form-data; boundary=b", 26 * _MIB),
        ("/api/data/restore", "multipart/form-data; boundary=b", 721 * _MIB),
    ],
)
def test_a_declared_length_past_any_api_limit_is_refused_with_no_read(
    client: HttpTestClient, path: str, content_type: str, declared: int
) -> None:
    arrival = _drive(
        client,
        path,
        {"Content-Type": content_type, "Content-Length": str(declared)},
        _chunks(b"x" * (2 * _CHUNK)),
    )

    assert arrival.status == 413
    assert arrival.reads == 0


def test_declared_oversize_precedes_research_admission(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_MAX_RESEARCH_UPLOADS", 0)
    path = "/api/research/ingest"
    headers = {
        "Content-Type": "multipart/form-data; boundary=b",
        "Content-Length": str(25 * _MIB + _CHUNK + 1),
    }

    arrival = _drive(client, path, headers, (b"data",))

    assert arrival.status == 413
    assert arrival.reads == 0
    headers["Content-Length"] = "4"
    busy = _drive(client, path, headers, (b"data",))
    assert busy.status == 503
    assert busy.reads == 0


def test_declared_oversize_precedes_research_rate_limit(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.server import app as app_mod
    from therapy.server.limits import load

    limits = load({"THERAPY_RATE_RESEARCH": "1/3600"})
    assert limits.retry_after("research", "testclient") is None
    monkeypatch.setattr(app_mod, "_expensive_limits", limits)
    headers = {"Content-Type": "application/json", "Content-Length": str(_MIB + 1)}

    arrival = _drive(client, "/api/research/41/reindex", headers, (b"{}",))

    assert arrival.status == 413
    assert arrival.reads == 0


def test_declared_oversize_precedes_restore_freeze(
    client: HttpTestClient,
) -> None:
    from therapy.server import app as app_mod

    freeze = app_mod._destructive_freeze  # pyright: ignore[reportPrivateUsage]
    token = freeze.acquire()
    assert token is not None
    try:
        arrival = _drive(
            client,
            "/api/data/restore",
            {
                "Content-Type": "multipart/form-data; boundary=b",
                "Content-Length": str(721 * _MIB),
            },
            (b"data",),
        )
        assert freeze.held
    finally:
        assert freeze.release(token)

    assert arrival.status == 413
    assert json.loads(arrival.body) == {"detail": "Restore snapshot is too large"}
    assert arrival.reads == 0


@pytest.mark.parametrize(
    ("path", "limit", "detail"),
    [
        ("/api/offer", 256 * 1024, "Offer body is too large"),
        ("/api/voice/candidate", 4 * 1024, "Candidate body is too large"),
        ("/api/telemetry/client", 16 * 1024, "telemetry batch too large"),
    ],
)
def test_a_route_limit_precedes_other_request_checks(
    client: HttpTestClient,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    limit: int,
    detail: str,
) -> None:
    from therapy.server import app as app_mod

    monkeypatch.setenv("THERAPY_CLIENT_TELEMETRY", "0")
    monkeypatch.setattr(app_mod, "_require_prewarm_done", lambda: None)
    monkeypatch.setitem(
        app_mod.app.dependency_overrides, app_mod.get_voice_gateway, lambda: object()
    )
    freeze = app_mod._destructive_freeze  # pyright: ignore[reportPrivateUsage]
    token = freeze.acquire() if path == "/api/offer" else None
    if path == "/api/offer":
        assert token is not None
    try:
        arrival = _drive(
            client,
            path,
            {"Content-Type": "application/json", "Content-Length": str(limit + 1)},
            (b"{}",),
        )
    finally:
        if token is not None:
            assert freeze.release(token)
    assert arrival.status == 413
    assert json.loads(arrival.body) == {"detail": detail}
    assert arrival.reads == 0


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("PATCH", "/api/sessions/s1"),
        ("PATCH", "/api/research/1/blocks/a"),
        ("POST", "/api/push/subscriptions"),
        ("POST", "/api/graph/boundaries"),
        ("POST", "/api/timezone"),
        ("DELETE", "/api/data"),
    ],
)
def test_every_json_route_shares_the_bound(
    client: HttpTestClient, method: str, path: str
) -> None:
    from therapy.server.app import MAX_API_BODY_BYTES

    response = client.request(
        method,
        path,
        content=_chunks(b"{" + b" " * MAX_API_BODY_BYTES + b"}"),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413


class _Research:
    def __init__(self) -> None:
        self.received: list[int] = []
        self.accept_uploads = False

    def ingest_bytes(
        self, payload: bytes, *_args: object, **_kwargs: object
    ) -> dict[str, str]:
        self.received.append(len(payload))
        if not self.accept_uploads:
            raise ValueError("not a source")
        return {"document_id": "test-source"}

    def document(self, document_id: str) -> dict[str, str]:
        return {"id": document_id}


@pytest.fixture
def research(monkeypatch: pytest.MonkeyPatch) -> _Research:
    from therapy.server import app as app_mod

    kb = _Research()
    monkeypatch.setattr(app_mod, "_research", lambda: kb)
    return kb


def _multipart(payload: bytes) -> tuple[bytes, str]:
    boundary = "therapy-bound"
    head = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="source.txt"\r\n'
        "Content-Type: text/plain\r\n\r\n"
    ).encode()
    return head + payload + f"\r\n--{boundary}--\r\n".encode(), boundary


def test_a_research_source_at_its_own_limit_reaches_the_ingest(
    client: HttpTestClient, research: _Research
) -> None:
    from therapy.knowledge.research_ingest import MAX_SOURCE_BYTES

    body, boundary = _multipart(b"a" * MAX_SOURCE_BYTES)
    response = client.post(
        "/api/research/ingest",
        content=_chunks(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )

    assert response.status_code == 422
    assert research.received == [MAX_SOURCE_BYTES]


def test_a_streamed_research_upload_past_its_limit_spools_at_most_the_limit_and_frees_it(
    client: HttpTestClient, research: _Research, spools: _Spools
) -> None:
    limit = 25 * _MIB + _CHUNK
    body, boundary = _multipart(b"a" * (limit + 4 * _MIB))
    arrival = _drive(
        client,
        "/api/research/ingest",
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        _chunks(body),
        spools=spools,
    )

    assert arrival.status == 413
    assert json.loads(arrival.body) == {"detail": "Request body is too large"}
    assert research.received == []
    assert spools.files
    assert arrival.open_at_response == 0
    assert all(file.closed for file in spools.files)
    assert all((file.size_at_close or 0) <= limit for file in spools.files)
    assert arrival.pulled <= limit + _CHUNK
    assert spools.open_descriptors() == []
    assert list(spools.directory.iterdir()) == []


def test_a_research_upload_whose_sender_goes_away_leaves_no_spool(
    client: HttpTestClient, research: _Research, spools: _Spools
) -> None:
    body, boundary = _multipart(b"a" * (4 * _MIB))
    arrival = _drive(
        client,
        "/api/research/ingest",
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        _chunks(body[: 3 * _MIB]),
        ending="disconnect",
        spools=spools,
    )

    assert research.received == []
    assert spools.files
    assert arrival.open_at_end == 0
    assert all(file.closed for file in spools.files)
    assert spools.open_descriptors() == []
    assert list(spools.directory.iterdir()) == []


def test_a_research_upload_that_stops_arriving_is_refused_and_freed(
    client: HttpTestClient,
    research: _Research,
    spools: _Spools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_BODY_IDLE_DEADLINE_S", 0.2)
    body, boundary = _multipart(b"a" * (4 * _MIB))
    arrival = _drive(
        client,
        "/api/research/ingest",
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        _chunks(body[: 3 * _MIB]),
        ending="stall",
        spools=spools,
    )

    assert arrival.status == 408
    assert arrival.seconds < 4
    assert research.received == []
    assert arrival.open_at_response == 0
    assert all(file.closed for file in spools.files)
    assert spools.open_descriptors() == []
    assert list(spools.directory.iterdir()) == []


@pytest.mark.parametrize("with_rate_guard", [True, False])
def test_parallel_research_uploads_cannot_spool_past_the_research_ceiling(
    client: HttpTestClient,
    research: _Research,
    spools: _Spools,
    monkeypatch: pytest.MonkeyPatch,
    with_rate_guard: bool,
) -> None:
    from therapy.server import app as app_mod

    if not with_rate_guard:
        monkeypatch.setattr(app_mod, "_expensive_limits", None)
    ceiling = 2
    body, boundary = _multipart(b"a" * (2 * _MIB))
    headers = [
        (b"host", b"testserver"),
        (b"content-type", f"multipart/form-data; boundary={boundary}".encode()),
    ]
    statuses: list[int] = []
    reads: list[int] = []
    stalled = 0
    release = asyncio.Event()

    async def upload(index: int) -> None:
        nonlocal stalled
        pieces = _chunks(body)
        count = 0

        async def receive() -> dict[str, object]:
            nonlocal count, stalled
            count += 1
            piece = next(pieces, None)
            if count == 24:
                stalled += 1
                await release.wait()
            if piece is None:
                return {"type": "http.request", "body": b"", "more_body": False}
            return {"type": "http.request", "body": piece, "more_body": True}

        async def send(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                statuses.append(int(message["status"]))
                reads.append(count)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/research/ingest",
            "raw_path": b"/api/research/ingest",
            "root_path": "",
            "query_string": b"",
            "headers": headers,
            "client": (f"192.0.2.{index}", 50000),
            "server": ("testserver", 80),
            "state": {},
        }
        await app_mod.app(scope, receive, send)

    async def run() -> None:
        uploads = [asyncio.create_task(upload(i)) for i in range(ceiling + 2)]
        try:
            async with asyncio.timeout(10):
                while len(statuses) + stalled < len(uploads):
                    await asyncio.sleep(0.01)
            assert sum(1 for file in spools.files if not file.closed) == ceiling
        finally:
            release.set()
            await asyncio.gather(*uploads)

    portal = cast("TestClient", client).portal
    assert portal is not None
    portal.call(run)

    assert sorted(statuses) == [422] * ceiling + [503, 503]
    assert sorted(reads)[:2] == [0, 0]
    assert all(file.closed for file in spools.files)


    admitted = _drive(
        client,
        "/api/research/ingest",
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        _chunks(body),
    )
    assert admitted.status == 422
    assert admitted.reads > 0


_RESTORE_SCALED_CAP = 2 * _MIB


@pytest.fixture
def restores(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Snapshot sizes the real restore parser handed over, at a 2 MiB cap."""
    from therapy.server import app as app_mod

    seen: list[int] = []

    def prepare(
        payload: bytes, _received_digest: bytes
    ) -> Callable[[], dict[str, bool]]:
        def restore() -> dict[str, bool]:
            seen.append(len(payload))
            return {"synthetic": True}

        return restore

    monkeypatch.setattr(app_mod, "_RESTORE_MAX_BYTES", _RESTORE_SCALED_CAP)
    monkeypatch.setattr(app_mod, "_prepare_restore", prepare)
    return seen


def _restore(
    client: HttpTestClient,
    payload: bytes,
    *,
    cut: int | None = None,
    ending: str = "eof",
    spools: _Spools | None = None,
) -> _Arrival:
    body, boundary = _multipart(payload)
    return _drive(
        client,
        "/api/data/restore",
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        _chunks(body if cut is None else body[:cut]),
        ending=ending,
        spools=spools,
    )


def test_a_restore_upload_keeps_its_own_larger_limit(
    client: HttpTestClient, restores: list[int], spools: _Spools
) -> None:
    from therapy.server.app import MAX_API_BODY_BYTES

    assert _RESTORE_SCALED_CAP > MAX_API_BODY_BYTES
    arrival = _restore(client, b" " * _RESTORE_SCALED_CAP)

    assert arrival.status == 200
    assert restores == [_RESTORE_SCALED_CAP]
    assert all(file.closed for file in spools.files)


def test_a_restore_upload_past_the_real_parsers_limit_is_refused_and_freed(
    client: HttpTestClient, restores: list[int], spools: _Spools
) -> None:
    arriving = _RESTORE_SCALED_CAP + _CHUNK
    arrival = _restore(client, b" " * (arriving + 4 * _MIB), spools=spools)

    assert arrival.status == 413
    assert json.loads(arrival.body) == {"detail": "Restore snapshot is too large"}
    assert restores == []
    assert spools.files
    assert arrival.open_at_response == 0
    assert all(file.closed for file in spools.files)
    assert all((file.size_at_close or 0) <= arriving for file in spools.files)
    assert arrival.pulled <= arriving + _CHUNK
    assert spools.open_descriptors() == []
    assert list(spools.directory.iterdir()) == []
    assert _restore(client, b" " * _MIB).status == 200


def test_a_restore_file_one_byte_over_its_cap_is_refused_inside_the_envelope(
    client: HttpTestClient, restores: list[int], spools: _Spools
) -> None:
    arrival = _restore(client, b" " * (_RESTORE_SCALED_CAP + 1), spools=spools)

    assert arrival.status == 413
    assert json.loads(arrival.body) == {"detail": "Restore snapshot is too large"}
    assert restores == []
    assert spools.files
    assert arrival.open_at_response == 0
    assert spools.open_descriptors() == []
    assert list(spools.directory.iterdir()) == []


def test_a_restore_upload_that_stops_arriving_meets_the_real_deadline(
    client: HttpTestClient,
    restores: list[int],
    spools: _Spools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_RESTORE_IDLE_DEADLINE_S", 0.2)
    arrival = _restore(
        client,
        b" " * _RESTORE_SCALED_CAP,
        cut=3 * _MIB // 2,
        ending="stall",
        spools=spools,
    )

    assert arrival.status == 408
    assert arrival.seconds < 4
    assert restores == []
    assert spools.files
    assert arrival.open_at_response == 0
    assert all(file.closed for file in spools.files)
    assert spools.open_descriptors() == []
    assert list(spools.directory.iterdir()) == []
    assert _restore(client, b" " * _MIB).status == 200


def test_a_restore_upload_whose_sender_goes_away_leaves_no_spool_or_freeze(
    client: HttpTestClient, restores: list[int], spools: _Spools
) -> None:
    arrival = _restore(
        client,
        b" " * _RESTORE_SCALED_CAP,
        cut=3 * _MIB // 2,
        ending="disconnect",
        spools=spools,
    )

    assert restores == []
    assert spools.files
    assert arrival.open_at_end == 0
    assert all(file.closed for file in spools.files)
    assert spools.open_descriptors() == []
    assert list(spools.directory.iterdir()) == []
    assert _restore(client, b" " * _MIB).status == 200


@pytest.mark.parametrize(
    ("path", "file_mib", "seconds"),
    [("/api/research/ingest", 25, 900), ("/api/data/restore", 720, 24_000)],
)
def test_default_deadline_fits_the_upload_envelope_at_256_kbit(
    path: str, file_mib: int, seconds: int
) -> None:
    from therapy.server import app as app_mod

    _, default = app_mod._UPLOAD_DEADLINE_SETTINGS[path]  # pyright: ignore[reportPrivateUsage]
    assert default == seconds
    assert 32_000 * default > file_mib * _MIB + _CHUNK


def test_a_second_restore_is_refused_unread_and_voice_resumes_after_timeout(
    client: HttpTestClient, restores: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.server import app as app_mod
    from therapy.voice.contracts import (
        OfferOrderingToken,
        SessionTarget,
        WebRTCAnswer,
        WebRTCOffer,
    )

    class Gateway:
        async def negotiate(
            self,
            offer: WebRTCOffer,
            target: SessionTarget,
            ordering: OfferOrderingToken | None = None,
        ) -> WebRTCAnswer:
            return WebRTCAnswer(sdp="answer-sdp", type="answer", pc_id="synthetic")

    monkeypatch.setitem(app_mod.app.dependency_overrides, app_mod.get_voice_gateway, Gateway)
    monkeypatch.setattr(app_mod, "_require_prewarm_done", lambda: None)
    monkeypatch.setattr(app_mod, "_RESTORE_IDLE_DEADLINE_S", 2.0)
    body, boundary = _multipart(b"{}")
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    receiving = Event()

    def incoming() -> Iterator[bytes]:
        receiving.set()
        yield body[:32]

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(
            _drive, client, "/api/data/restore", headers, incoming(), ending="stall"
        )
        assert receiving.wait(5)
        competing = _drive(client, "/api/data/restore", headers, [body])
        offer = client.post(
            "/api/offer?new_session=1",
            content=b'{"sdp":"offer-sdp","type":"offer"}',
            headers={"Content-Type": "application/json"},
        )
        assert not first.done()

    assert competing.status == 409
    assert competing.reads == 0
    assert offer.status_code == 200
    assert first.result().status == 408
    assert restores == []
    assert _restore(client, b"{}").status == 200
    offer = client.post(
        "/api/offer?new_session=1",
        content=b'{"sdp":"offer-sdp","type":"offer"}',
        headers={"Content-Type": "application/json"},
    )
    assert offer.status_code == 200


@dataclass
class _DeadlineUpload:
    path: str
    detail: str
    received: list[int]

    def send(
        self, client: HttpTestClient, spools: _Spools, *, slow: bool
    ) -> _Arrival:
        payload = b"{}" + b" " * (_RESTORE_SCALED_CAP - 2)
        body, boundary = _multipart(payload)
        prefix = 3 * _MIB // 2
        pieces = (body[:prefix], body[prefix:-_CHUNK], body[-_CHUNK:])
        return _drive(
            client,
            self.path,
            {"Content-Type": f"multipart/form-data; boundary={boundary}"},
            pieces if slow else _chunks(body),
            spools=spools,
            chunk_delay_s=0.5 if slow else 0,
        )


@pytest.fixture(params=["research", "restore"])
def deadline_upload(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    research: _Research,
    restores: list[int],
) -> _DeadlineUpload:
    from therapy.server import app as app_mod

    monkeypatch.setenv("THERAPY_RESEARCH_UPLOAD_DEADLINE_S", "1.25")
    monkeypatch.setenv("THERAPY_RESTORE_UPLOAD_DEADLINE_S", "1.25")
    monkeypatch.setenv("THERAPY_INFLIGHT_RESEARCH", "1")
    monkeypatch.setattr(app_mod, "_MAX_RESEARCH_UPLOADS", 1)
    monkeypatch.setattr(app_mod, "_BODY_IDLE_DEADLINE_S", 3.0)
    monkeypatch.setattr(app_mod, "_RESTORE_IDLE_DEADLINE_S", 3.0)
    research.accept_uploads = True
    if request.param == "research":
        return _DeadlineUpload(
            "/api/research/ingest", "Research upload deadline exceeded", research.received
        )
    return _DeadlineUpload(
        "/api/data/restore", "Restore upload deadline exceeded", restores
    )


def test_an_upload_deadline_refuses_the_body_and_releases_resources(
    deadline_upload: _DeadlineUpload, client: HttpTestClient, spools: _Spools
) -> None:
    expired = deadline_upload.send(client, spools, slow=True)

    assert expired.status == 408
    assert json.loads(expired.body) == {"detail": deadline_upload.detail}
    assert deadline_upload.received == []
    assert spools.files
    assert expired.open_at_response == expired.open_at_end == 0
    assert all(file.closed for file in spools.files)
    assert spools.open_descriptors() == []
    assert list(spools.directory.iterdir()) == []

    retry = deadline_upload.send(client, spools, slow=False)
    assert retry.status == 200
    assert deadline_upload.received == [_RESTORE_SCALED_CAP]


def test_the_same_large_upload_succeeds_within_the_deadline(
    deadline_upload: _DeadlineUpload, client: HttpTestClient, spools: _Spools
) -> None:
    within_deadline = deadline_upload.send(client, spools, slow=False)
    beyond_deadline = deadline_upload.send(client, spools, slow=True)

    assert within_deadline.status == 200
    assert beyond_deadline.status == 408
    assert deadline_upload.received == [_RESTORE_SCALED_CAP]


@pytest.mark.parametrize(
    "name", ["THERAPY_RESEARCH_UPLOAD_DEADLINE_S", "THERAPY_RESTORE_UPLOAD_DEADLINE_S"]
)
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
def test_an_invalid_upload_deadline_fails_startup(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    from fastapi.testclient import TestClient

    from therapy.server import app as app_mod

    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"{name} must be a positive, finite number"):
        with TestClient(app_mod.app):
            pytest.fail("invalid upload deadline allowed startup")


@pytest.mark.parametrize(
    ("path", "setting", "expected", "override", "minimum_bit_rate"),
    [
        ("/api/research/ingest", "THERAPY_RESEARCH_UPLOAD_DEADLINE_S", 900, False, 256_000),
        ("/api/data/restore", "THERAPY_RESTORE_UPLOAD_DEADLINE_S", 24_000, False, 256_000),
        ("/api/data/restore", "THERAPY_RESTORE_UPLOAD_DEADLINE_S", 12_600, True, 512_000),
    ],
)
def test_upload_deadlines_fit_the_full_envelope_at_their_minimum_rate(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    setting: str,
    expected: int,
    override: bool,
    minimum_bit_rate: int,
) -> None:
    from fastapi.testclient import TestClient

    from therapy.server import app as app_mod

    if override:
        monkeypatch.setenv(setting, str(expected))
    else:
        monkeypatch.delenv(setting, raising=False)
    api_body_limit: Callable[[str], int] = vars(app_mod)["_api_body_limit"]
    with TestClient(app_mod.app):
        deadlines: dict[str, float] = vars(app_mod)["_upload_deadlines"]
        deadline = deadlines[path]

    assert deadline * minimum_bit_rate >= api_body_limit(path) * 8
    assert deadline == expected


def test_a_declared_oversize_offer_is_refused_before_busy_admission(
    client: HttpTestClient,
) -> None:
    from therapy.server import app as app_mod
    from therapy.server.limits import Limits

    limits: Limits | None = vars(app_mod)["_expensive_limits"]
    assert limits is not None
    entered = 0
    try:
        for _ in range(limits.inflight["offer"]):
            assert limits.enter("offer")
            entered += 1
        arrival = _drive(
            client,
            "/api/offer",
            {"Content-Length": str(app_mod.MAX_OFFER_BODY_BYTES + 1)},
            [],
        )
    finally:
        for _ in range(entered):
            limits.leave("offer")

    assert arrival.status == 413
    assert json.loads(arrival.body) == {"detail": "Offer body is too large"}
    assert arrival.reads == 0


@pytest.mark.parametrize("path", ["/api/offer", "/api/telemetry/client"])
def test_a_streamed_body_stops_at_its_route_specific_limit(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_require_prewarm_done", lambda: None)
    monkeypatch.setitem(
        app_mod.app.dependency_overrides, app_mod.get_voice_gateway, object
    )
    monkeypatch.setenv("THERAPY_CLIENT_TELEMETRY", "1")
    cap, detail = (
        (app_mod.MAX_OFFER_BODY_BYTES, "Offer body is too large")
        if path == "/api/offer"
        else (app_mod.MAX_CLIENT_TELEMETRY_BYTES, "telemetry batch too large")
    )
    arrival = _drive(
        client,
        path,
        {"Content-Type": "application/json", "Origin": "http://testserver"},
        [b"x" * cap, b"x", b"should stay unread"],
    )

    assert arrival.status == 413
    assert json.loads(arrival.body) == {"detail": detail}
    assert arrival.pulled == cap + 1
    assert arrival.reads == 2


@pytest.fixture
def short_upload_deadline(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(str(request.param), "0.4")


@pytest.mark.parametrize(
    ("path", "short_upload_deadline", "success"),
    [
        ("/api/research/ingest", "THERAPY_RESEARCH_UPLOAD_DEADLINE_S", 422),
        ("/api/data/restore", "THERAPY_RESTORE_UPLOAD_DEADLINE_S", 200),
    ],
    indirect=["short_upload_deadline"],
)
def test_an_upload_with_regular_progress_meets_its_overall_deadline(
    short_upload_deadline: None,
    client: HttpTestClient,
    research: _Research,
    restores: list[int],
    spools: _Spools,
    path: str,
    success: int,
) -> None:
    body, boundary = _multipart(b"x" * (2 * _MIB))
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}

    refused = _drive(
        client,
        path,
        headers,
        _chunks(body),
        fast_pieces=24,
        chunk_delay_s=0.08,
        spools=spools,
    )

    assert refused.status == 408
    assert "deadline" in json.loads(refused.body)["detail"]
    assert _MIB < refused.pulled < len(body)
    assert spools.files
    assert refused.open_at_response == 0
    assert spools.open_descriptors() == []
    assert list(spools.directory.iterdir()) == []
    assert research.received == restores == []

    admitted = _drive(client, path, headers, _chunks(body))
    assert admitted.status == success
    assert admitted.pulled == len(body)


class _MemoryTransport(asyncio.Transport):
    def __init__(self) -> None:
        super().__init__()
        self.output = bytearray()
        self.reading = True
        self.closed = False

    def write(self, data: bytes | bytearray | memoryview) -> None:
        self.output.extend(data)

    def pause_reading(self) -> None:
        self.reading = False

    def resume_reading(self) -> None:
        self.reading = True

    def close(self) -> None:
        self.closed = True

    def is_closing(self) -> bool:
        return self.closed


def _take_wire_response(transport: _MemoryTransport, status: int) -> bytes:
    headers, delimiter, body = bytes(transport.output).partition(b"\r\n\r\n")
    assert delimiter
    status_line, *fields = headers.split(b"\r\n")
    assert status_line.split(b" ", 2)[:2] == [b"HTTP/1.1", str(status).encode()]
    headers_by_name = dict(field.lower().split(b":", 1) for field in fields)
    assert len(body) == int(headers_by_name[b"content-length"])
    transport.output.clear()
    return body


def _format_top_allocations(snapshot: tracemalloc.Snapshot, limit: int = 10) -> str:
    return "\n".join(str(stat) for stat in snapshot.statistics("lineno")[:limit])


@pytest.mark.parametrize("protocol", ["h11", "httptools"])
@pytest.mark.parametrize("refused", [False, True], ids=["unread", "refused"])
def test_an_unread_body_stays_in_its_http_request(
    data_dir: Path,
    clean_app_singletons: None,
    monkeypatch: pytest.MonkeyPatch,
    spools: _Spools,
    protocol: str,
    refused: bool,
) -> None:
    """Verify unread/refused bodies stay bounded without concurrent TestClient prewarm noise."""
    from uvicorn import Config
    from uvicorn.protocols.http.h11_impl import H11Protocol
    from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol
    from uvicorn.server import ServerState

    from therapy import __version__
    from therapy.server import app as app_mod
    from therapy.server.limits import load as load_limits

    class _Reindexing:
        def document(self, document_id: int) -> dict[str, int]:
            return {"id": document_id}

        def reindex(self, _document_id: int) -> int:
            return 1

    del data_dir, clean_app_singletons
    monkeypatch.setattr(app_mod, "_expensive_limits", load_limits(os.environ))
    monkeypatch.setattr(app_mod, "_research", _Reindexing)
    paths: list[str] = []
    reads = 0
    path = "/api/offer" if refused else "/api/research/41/reindex"
    status = 413 if refused else 200

    async def counted(scope: dict[str, Any], receive: Any, send: Any) -> None:
        paths.append(scope["path"])

        async def counting() -> dict[str, Any]:
            nonlocal reads
            reads += 1
            return await receive()

        await app_mod.app(scope, counting, send)

    async def run(body_size: int, *, measure: bool) -> bytes:
        paths.clear()
        config = Config(counted, http=protocol, ws="none", log_config=None)
        config.load()
        state = ServerState()
        protocol_class = H11Protocol if protocol == "h11" else HttpToolsProtocol
        connection = protocol_class(config, state, {})
        transport = _MemoryTransport()
        connection.connection_made(transport)
        chunk = b"x" * _CHUNK
        start = f"POST {path} HTTP/1.1\r\nHost: localhost\r\n".encode()
        framing = (
            f"Content-Length: {body_size}\r\n\r\n".encode()
            if refused
            else b"Transfer-Encoding: chunked\r\n\r\n"
        )
        frame = chunk if refused else b"%x\r\n" % len(chunk) + chunk + b"\r\n"
        peak = 0
        top_allocations = ""
        try:
            baseline = 0
            if measure:
                tracemalloc.start()
                baseline, _ = tracemalloc.get_traced_memory()
            try:
                connection.data_received(start + framing + frame)
                async with asyncio.timeout(4):
                    await asyncio.gather(*state.tasks)
                assert reads == 0
                first_output = bytes(transport.output)
                assert json.loads(_take_wire_response(transport, status)) == (
                    {"detail": "Offer body is too large"}
                    if refused
                    else {"chunks_indexed": 1}
                )
                assert not transport.is_closing()

                initially_buffered = len(connection.cycle.body)
                assert initially_buffered <= _CHUNK
                for _ in range(body_size // len(chunk) - 1):
                    assert transport.reading
                    connection.data_received(frame)
                    assert len(connection.cycle.body) == initially_buffered
                assert paths == [path]
                assert transport.output == b""
                if measure:
                    peak = tracemalloc.get_traced_memory()[1] - baseline
                    top_allocations = (
                        _format_top_allocations(tracemalloc.take_snapshot())
                        if peak >= 2 * _MIB
                        else ""
                    )
            finally:
                if measure:
                    tracemalloc.stop()
            if measure:
                assert peak < 2 * _MIB, f"peak={peak} bytes >= {2 * _MIB}\n{top_allocations}"

            end = b"" if refused else b"0\r\n\r\n"
            connection.data_received(end + b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            async with asyncio.timeout(4):
                await asyncio.gather(*state.tasks)
            output = first_output + bytes(transport.output)
            assert json.loads(_take_wire_response(transport, 200)) == {
                "status": "ok",
                "version": __version__,
            }
            assert transport.output == b""
            return output
        finally:
            connection.connection_lost(None)

    async def run_with_warmup() -> bytes:
        # Warm up first-entry coverage.sysmon code_infos registration and linecache
        # on the exact same protocol and route before measuring 16 MiB peak memory.
        await run(8 * _CHUNK, measure=False)
        return await run(16 * _MIB, measure=True)

    output = asyncio.run(run_with_warmup())

    assert paths == [path, "/health"]
    assert reads == 0
    assert spools.files == []
    if refused:
        assert output.count(b"HTTP/1.1 413 Request Entity Too Large\r\n") == 1
        assert output.count(b"HTTP/1.1 200 OK\r\n") == 1
    else:
        assert output.count(b"HTTP/1.1 200 OK\r\n") == 2
        assert b'{"chunks_indexed":1}' in output


@pytest.mark.parametrize("protocol", ["h11", "httptools"])
@pytest.mark.parametrize("idle", [False, True], ids=["whole-body", "idle"])
def test_an_incomplete_upload_408_closes_its_http1_transport(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, protocol: str, idle: bool
) -> None:
    from uvicorn import Config
    from uvicorn.protocols.http.h11_impl import H11Protocol
    from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol
    from uvicorn.server import ServerState

    from therapy import __version__
    from therapy.server import app as app_mod

    path = "/api/data/restore"
    if idle:
        monkeypatch.setattr(app_mod, "_RESTORE_IDLE_DEADLINE_S", 0.05)
    else:
        deadlines: dict[str, float] = vars(app_mod)["_upload_deadlines"]
        monkeypatch.setitem(deadlines, path, 0.05)
    detail = "Request body stopped arriving" if idle else "Restore upload deadline exceeded"

    async def run() -> None:
        config = Config(app_mod.app, http=protocol, ws="none", log_config=None)
        config.load()
        state = ServerState()
        protocol_class = H11Protocol if protocol == "h11" else HttpToolsProtocol
        connection = protocol_class(config, state, {})
        transport = _MemoryTransport()
        connection.connection_made(transport)
        try:
            connection.data_received(
                b"POST /api/data/restore HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Type: multipart/form-data; boundary=b\r\n"
                b"Content-Length: 4096\r\n\r\n--b\r\n"
            )
            async with asyncio.timeout(4):
                await asyncio.gather(*state.tasks)
            assert json.loads(_take_wire_response(transport, 408)) == {"detail": detail}
            assert transport.is_closing()
        finally:
            connection.connection_lost(None)

        fresh = protocol_class(config, state, {})
        fresh_transport = _MemoryTransport()
        fresh.connection_made(fresh_transport)
        try:
            fresh.data_received(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            async with asyncio.timeout(4):
                await asyncio.gather(*state.tasks)
            assert json.loads(_take_wire_response(fresh_transport, 200)) == {
                "status": "ok",
                "version": __version__,
            }
            assert not fresh_transport.is_closing()
        finally:
            fresh.connection_lost(None)

    asyncio.run(run())


@pytest.mark.parametrize("protocol", ["h11", "httptools"])
@pytest.mark.parametrize("complete", [False, True], ids=["incomplete", "complete"])
def test_a_chunked_body_past_its_cap_413_closes_its_http1_transport(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, protocol: str, complete: bool
) -> None:
    from uvicorn import Config
    from uvicorn.protocols.http.h11_impl import H11Protocol
    from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol
    from uvicorn.server import ServerState

    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_require_prewarm_done", lambda: None)
    monkeypatch.setitem(
        app_mod.app.dependency_overrides, app_mod.get_voice_gateway, object
    )

    async def run() -> None:
        config = Config(app_mod.app, http=protocol, ws="none", log_config=None)
        config.load()
        state = ServerState()
        protocol_class = H11Protocol if protocol == "h11" else HttpToolsProtocol
        connection = protocol_class(config, state, {})
        transport = _MemoryTransport()
        connection.connection_made(transport)
        chunk = b"x" * _CHUNK
        try:
            connection.data_received(
                b"POST /api/offer HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Type: application/json\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                + (b"%x\r\n" % len(chunk) + chunk + b"\r\n") * 5
                + (b"0\r\n\r\n" if complete else b"")
            )
            async with asyncio.timeout(4):
                await asyncio.gather(*state.tasks)
            head = bytes(transport.output).partition(b"\r\n\r\n")[0].lower()
            assert json.loads(_take_wire_response(transport, 413)) == {
                "detail": "Offer body is too large"
            }
            assert (b"\r\nx-therapy-upload-cut: 1" in head) is not complete
            assert transport.is_closing() is not complete
        finally:
            connection.connection_lost(None)

    asyncio.run(run())


@pytest.mark.parametrize("protocol", ["h11", "httptools"])
@pytest.mark.parametrize("refused", [False, True], ids=["unread", "refused"])
def test_a_discarded_body_stays_in_its_http_request(
    data_dir: Path,
    clean_app_singletons: None,
    monkeypatch: pytest.MonkeyPatch,
    spools: _Spools,
    protocol: str,
    refused: bool,
) -> None:
    """Verify discarded bodies stay bounded without concurrent TestClient prewarm noise."""
    from uvicorn import Config
    from uvicorn.protocols.http.h11_impl import H11Protocol
    from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol
    from uvicorn.server import ServerState

    from therapy import __version__
    from therapy.server import app as app_mod
    from therapy.server.limits import load as load_limits

    class _Reindexing:
        def document(self, document_id: int) -> dict[str, int]:
            return {"id": document_id}

        def reindex(self, _document_id: int) -> int:
            return 1

    del data_dir, clean_app_singletons
    monkeypatch.setattr(app_mod, "_expensive_limits", load_limits(os.environ))
    monkeypatch.setattr(app_mod, "_research", _Reindexing)
    paths: list[str] = []
    reads = 0

    async def counted(scope: dict[str, Any], receive: Any, send: Any) -> None:
        paths.append(scope["path"])

        async def counting() -> dict[str, Any]:
            nonlocal reads
            reads += 1
            return await receive()

        await app_mod.app(scope, counting, send)

    async def run(body_size: int, *, measure: bool) -> None:
        paths.clear()
        config = Config(counted, http=protocol, ws="none", log_config=None)
        config.load()
        state = ServerState()
        protocol_class = H11Protocol if protocol == "h11" else HttpToolsProtocol
        connection = protocol_class(config, state, {})
        transport = _MemoryTransport()
        connection.connection_made(transport)
        chunk = b"x" * _CHUNK
        path = "/api/offer" if refused else "/api/research/41/reindex"
        start = f"POST {path} HTTP/1.1\r\nHost: localhost\r\n".encode()
        framing = (
            f"Content-Length: {body_size}\r\n\r\n".encode()
            if refused
            else b"Transfer-Encoding: chunked\r\n\r\n"
        )
        frame = chunk if refused else b"%x\r\n" % len(chunk) + chunk + b"\r\n"
        end = b"" if refused else b"0\r\n\r\n"
        peak = 0
        top_allocations = ""
        try:
            baseline = 0
            if measure:
                tracemalloc.start()
                baseline, _ = tracemalloc.get_traced_memory()
            try:
                connection.data_received(start + framing + frame)
                async with asyncio.timeout(4):
                    await asyncio.gather(*state.tasks)
                assert reads == 0
                if refused:
                    assert json.loads(_take_wire_response(transport, 413)) == {
                        "detail": "Offer body is too large",
                    }
                else:
                    assert json.loads(_take_wire_response(transport, 200)) == {
                        "chunks_indexed": 1,
                    }

                initially_buffered = len(connection.cycle.body)
                assert initially_buffered <= _CHUNK
                for _ in range(body_size // len(chunk) - 1):
                    assert transport.reading
                    connection.data_received(frame)
                    assert len(connection.cycle.body) == initially_buffered
                if end:
                    connection.data_received(end)
                assert paths == [path]
                assert transport.output == b""
                if measure:
                    peak = tracemalloc.get_traced_memory()[1] - baseline
                    top_allocations = (
                        _format_top_allocations(tracemalloc.take_snapshot())
                        if peak >= 2 * _MIB
                        else ""
                    )
            finally:
                if measure:
                    tracemalloc.stop()
            if measure:
                assert peak < 2 * _MIB, f"peak={peak} bytes >= {2 * _MIB}\n{top_allocations}"

            connection.data_received(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            async with asyncio.timeout(4):
                await asyncio.gather(*state.tasks)
            assert json.loads(_take_wire_response(transport, 200)) == {
                "status": "ok",
                "version": __version__,
            }
            assert transport.output == b""
            assert paths == [path, "/health"]
        finally:
            connection.connection_lost(None)

    async def run_with_warmup() -> None:
        # Warm up first-entry coverage.sysmon code_infos registration and linecache
        # on the exact same protocol and route before measuring 16 MiB peak memory.
        await run(8 * _CHUNK, measure=False)
        await run(16 * _MIB, measure=True)

    asyncio.run(run_with_warmup())

    assert reads == 0
    assert spools.files == []


def test_research_deadline_fits_a_full_upload_at_256_kbit() -> None:
    from therapy.server import app as app_mod

    setting, seconds = app_mod._UPLOAD_DEADLINE_SETTINGS["/api/research/ingest"]  # pyright: ignore[reportPrivateUsage]
    assert setting == "THERAPY_RESEARCH_UPLOAD_DEADLINE_S"
    assert seconds == 900
    assert 32_000 * seconds > 25 * _MIB + _CHUNK
