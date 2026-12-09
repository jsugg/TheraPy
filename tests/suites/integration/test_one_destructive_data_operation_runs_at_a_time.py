"""Restore and delete-all run one at a time, and never under a live conversation.

C2 §6.1, LD19 and LD13 (step S4). Restore reserves one slot through upload
and validation. Restore apply and delete-all take the exclusive voice freeze
before their final live-session check. Only the holder can release the freeze.
"Live" is main's own metadata (§6.5, LD15): any slot, stored session or not.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import threading
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Iterator,
    Mapping,
)
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from starlette.types import Message, Receive, Scope, Send

from tests.utils.hosted_session import hosted_session
from tests.utils.type_contracts import HttpTestClient
from therapy.data import DataSovereignty
from therapy.memory.store import MemoryStore
from therapy.server.freeze import DestructiveFreeze
from therapy.voice.contracts import (
    OfferOrderingToken,
    SessionTarget,
    WebRTCAnswer,
    WebRTCOffer,
)

#: Far beyond one in-process request against an empty data directory.
_WITHIN_S = 10.0
_OFFER = {"sdp": "v=0", "type": "offer"}
_DELETE_EVERYTHING = {"confirmation": "DELETE EVERYTHING"}


def _delete_all(client: HttpTestClient) -> httpx.Response:
    return client.request(
        "DELETE", "/api/data", json={"confirmation": "DELETE EVERYTHING"}
    )


def _restore(client: HttpTestClient, snapshot: bytes) -> httpx.Response:
    return client.post(
        "/api/data/restore",
        files={"file": ("snapshot.json", snapshot, "application/json")},
    )


def test_a_second_destructive_request_is_refused_and_the_first_keeps_its_freeze(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, client: HttpTestClient
) -> None:
    """R1 is held mid-operation; R2 and then R3 are refused; R1 ends its own freeze.

    R3 is the witness that R2's refusal left R1's freeze alone: had R2 ended it,
    R3 would have been admitted while R1 was still running.
    """
    del data_dir  # the fixture's isolation is its effect
    entered = threading.Event()
    release = threading.Event()
    delete_all = DataSovereignty.delete_all
    held: list[bool] = []

    def held_the_first_time(self: DataSovereignty) -> None:
        if not held:
            held.append(True)
            entered.set()
            release.wait(_WITHIN_S)
        delete_all(self)

    monkeypatch.setattr(DataSovereignty, "delete_all", held_the_first_time)
    snapshot = client.get("/api/data/export").content
    first: list[int] = []
    running = threading.Thread(
        target=lambda: first.append(_delete_all(client).status_code),
        name="first-destructive-request",
    )
    running.start()
    try:
        assert entered.wait(_WITHIN_S), "the first request never reached its work"
        second = _restore(client, snapshot)
        third = _delete_all(client)
    finally:
        release.set()
        running.join(_WITHIN_S)
    after = _delete_all(client).status_code

    print(
        f"[freeze] first={first} second={second.status_code}:{second.text} "
        f"third={third.status_code}:{third.text} after={after}"
    )
    assert (first, second.status_code, third.status_code, after) == (
        [200],
        409,
        409,
        200,
    )


def test_a_request_refused_while_a_conversation_is_live_leaves_no_freeze_behind(
    data_dir: Path, client: HttpTestClient
) -> None:
    """A live conversation that was never stored still refuses; the refusal frees.

    The session has no row yet (a conversation is not stored before its first
    turn), which the old check, reading stored sessions only, could not see.
    """
    del data_dir  # the fixture's isolation is its effect
    with hosted_session(uuid.uuid4().hex):
        refused = _delete_all(client)
    admitted = _delete_all(client).status_code

    print(f"[freeze] refused={refused.status_code}:{refused.text} admitted={admitted}")
    assert (refused.status_code, admitted) == (409, 200)


class _Gateway:
    """A voice gateway that answers every offer it is handed."""

    def __init__(self) -> None:
        self.negotiated = 0

    async def negotiate(
        self,
        offer: WebRTCOffer,
        target: SessionTarget,
        ordering: OfferOrderingToken | None = None,
    ) -> WebRTCAnswer:
        del offer, target, ordering
        self.negotiated += 1
        return WebRTCAnswer(sdp="v=0", type="answer", pc_id=f"peer-{self.negotiated}")


class _Pool:
    """The worker pool, as far as a destructive operation reaches it."""

    def __init__(self) -> None:
        self.recycled = 0

    def recycle(self) -> None:
        self.recycled += 1


def _fresh_data_services() -> None:
    """Drop the app's cached data services, pinned to whichever directory built them."""
    from therapy.server import app as app_mod

    for name in (
        "_store",
        "_model",
        "_research",
        "_insights",
        "proactivity_service",
        "_data",
    ):
        cached = getattr(app_mod, name, None)
        if cached is not None and hasattr(cached, "cache_clear"):
            cached.cache_clear()


@pytest.fixture
def served(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> Iterator[tuple[_Gateway, _Pool]]:
    """The app's handlers, without its lifespan: a stand-in gateway and pool.

    Requests go through `httpx.ASGITransport`, which hands the app its request
    body as it arrives, so a test can hold an upload half sent.
    """
    from therapy.server import app as app_mod

    del data_dir  # the fixture's isolation is its effect
    gateway, pool = _Gateway(), _Pool()
    monkeypatch.setattr(app_mod, "_voice_gateway", gateway)
    monkeypatch.setattr(app_mod, "_worker_pool", pool)
    monkeypatch.setattr(app_mod, "_prewarm_done", True)
    monkeypatch.setattr(app_mod, "_voice_recycle_failed", False)
    monkeypatch.setattr(app_mod, "_voice_reload_reason", None)
    monkeypatch.setattr(app_mod, "_children_stopping", False)
    monkeypatch.setattr(app_mod, "_WORKER_RELOAD_RETRY_S", 0.01)
    monkeypatch.setattr(app_mod, "_WORKER_RELOAD_MAX_PAUSE_S", 0.04)
    monkeypatch.setattr(app_mod, "_destructive_freeze", DestructiveFreeze())
    monkeypatch.setattr(app_mod, "_restore_upload_slot", DestructiveFreeze())
    _fresh_data_services()
    yield gateway, pool
    _fresh_data_services()


def _client(*, raise_app_exceptions: bool = True) -> httpx.AsyncClient:
    from therapy.server import app as app_mod

    return httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=app_mod.app, raise_app_exceptions=raise_app_exceptions
        ),
        base_url="http://therapy",
    )


def _reason(response: httpx.Response) -> object:
    """The named reason of a refusal, or its detail when it names none."""
    detail = cast("dict[str, object]", response.json()).get("detail")
    if isinstance(detail, dict):
        return cast("dict[str, object]", detail).get("reason")
    return detail


async def _held_after(
    first: bytes, rest: bytes, arriving: asyncio.Event, release: asyncio.Event
) -> AsyncIterator[bytes]:
    """A request body sent in two parts, the second only once released."""
    yield first
    arriving.set()
    await release.wait()
    yield rest


def test_an_offer_being_admitted_holds_off_a_destructive_operation(
    served: tuple[_Gateway, _Pool],
) -> None:
    """C2 §6.1: an offer that passed the freeze first is a conversation starting.

    The offer is held while its body arrives, past the point where it was let
    in and before its peer exists. A delete-all then must be refused; the offer,
    once its body is in, is answered.
    """
    gateway, _pool = served
    body = json.dumps(_OFFER).encode()

    async def scenario() -> tuple[int, int, int]:
        arriving, release = asyncio.Event(), asyncio.Event()
        async with _client() as client:
            offer = asyncio.create_task(
                client.post(
                    "/api/offer?new_session=1",
                    content=_held_after(body[:4], body[4:], arriving, release),
                    headers={"content-type": "application/json"},
                )
            )
            try:
                await asyncio.wait_for(arriving.wait(), _WITHIN_S)
                deleted = await client.request(
                    "DELETE", "/api/data", json=_DELETE_EVERYTHING
                )
            finally:
                release.set()
            answered = await asyncio.wait_for(offer, _WITHIN_S)
        return deleted.status_code, answered.status_code, gateway.negotiated

    deleted, answered, negotiated = asyncio.run(scenario())

    print(f"[freeze] deleted={deleted} answered={answered} negotiated={negotiated}")
    assert (deleted, answered, negotiated) == (409, 200, 1)


def test_offers_wait_only_while_a_restore_is_applying(
    served: tuple[_Gateway, _Pool], monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    from therapy import data as data_module

    store = MemoryStore(data_dir)
    session = store.create_session()
    store.add_turn(
        session,
        "user",
        "voice",
        "en",
        "Only in the uploaded archive.",
        audio=b"\x00\x00\x01\x00",
    )
    store.end_session(session, "Archived.")
    validating, allow_validation = threading.Event(), threading.Event()
    applying, allow_apply = threading.Event(), threading.Event()
    validate = DataSovereignty._validate_snapshot  # pyright: ignore[reportPrivateUsage]
    validated: list[object] = []
    validate_wav = data_module._validate_wav  # pyright: ignore[reportPrivateUsage]
    stage_files = DataSovereignty._stage_restore_files  # pyright: ignore[reportPrivateUsage]

    def held_validation(self: DataSovereignty, snapshot: Mapping[str, object]):
        validated.append(snapshot)
        return validate(self, snapshot)

    def held_media_validation(payload: bytes) -> None:
        validating.set()
        assert allow_validation.wait(_WITHIN_S)
        validate_wav(payload)

    def held_apply(
        self: DataSovereignty,
        files: Mapping[str, bytes],
        references: list[tuple[str, dict[str, object]]],
        key_root: Path,
        staged: list[Path],
    ) -> None:
        stage_files(self, files, references, key_root, staged)
        applying.set()
        assert allow_apply.wait(_WITHIN_S)

    monkeypatch.setattr(DataSovereignty, "_validate_snapshot", held_validation)
    monkeypatch.setattr(data_module, "_validate_wav", held_media_validation)
    monkeypatch.setattr(DataSovereignty, "_stage_restore_files", held_apply)

    async def scenario() -> None:
        arriving, release = asyncio.Event(), asyncio.Event()
        boundary = "s4-restore"
        headers = {"content-type": f"multipart/form-data; boundary={boundary}"}
        async with _client() as client:
            snapshot = (await client.get("/api/data/export")).content
            erased = await client.request(
                "DELETE", "/api/data", json=_DELETE_EVERYTHING
            )
            assert erased.status_code == 200
            assert store.sessions() == []
            half = len(snapshot) // 2
            restore = asyncio.create_task(
                client.post(
                    "/api/data/restore",
                    content=_held_after(
                        _multipart_head(boundary) + snapshot[:half],
                        snapshot[half:] + f"\r\n--{boundary}--\r\n".encode(),
                        arriving,
                        release,
                    ),
                    headers=headers,
                )
            )
            second_reads = 0

            async def second_body() -> AsyncIterator[bytes]:
                nonlocal second_reads
                second_reads += 1
                yield b""

            try:
                await asyncio.wait_for(arriving.wait(), _WITHIN_S)
                during_upload = await client.post(
                    "/api/offer?new_session=1", json=_OFFER
                )
                busy_upload = await client.post(
                    "/api/data/restore", content=second_body(), headers=headers
                )
                delete_during_upload = await client.request(
                    "DELETE", "/api/data", json=_DELETE_EVERYTHING
                )
                release.set()
                assert await asyncio.to_thread(validating.wait, _WITHIN_S)
                during_validation = await client.post(
                    "/api/offer?new_session=1", json=_OFFER
                )
                busy_validation = await client.post(
                    "/api/data/restore", content=second_body(), headers=headers
                )
                allow_validation.set()
                assert await asyncio.to_thread(applying.wait, _WITHIN_S)
                during_apply = await client.post(
                    "/api/offer?new_session=1", json=_OFFER
                )
                busy_apply = await client.post(
                    "/api/data/restore", content=second_body(), headers=headers
                )
            finally:
                release.set()
                allow_validation.set()
                allow_apply.set()
                restored = await asyncio.wait_for(restore, _WITHIN_S)
            after_apply = await client.post("/api/offer?new_session=1", json=_OFFER)

        assert (
            during_upload.status_code
            == during_validation.status_code
            == after_apply.status_code
            == 200
        )
        assert (during_apply.status_code, _reason(during_apply)) == (503, "warming")
        assert (
            busy_upload.status_code
            == busy_validation.status_code
            == busy_apply.status_code
            == delete_during_upload.status_code
            == 409
        )
        assert "restore" in str(_reason(busy_upload)).lower()
        assert "restore" in str(_reason(busy_apply)).lower()
        assert second_reads == 0
        assert restored.status_code == 200
        assert validated == [json.loads(snapshot)]
        assert [row["id"] for row in store.sessions()] == [session]
        assert [turn["text"] for turn in store.session_transcript(session)] == [
            "Only in the uploaded archive."
        ]
        assert served[0].negotiated == 3

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "ending", ["call_ends", "wait_expires", "cancel", "disconnect"]
)
def test_restore_waits_for_the_call_without_admitting_another(
    served: tuple[_Gateway, _Pool], monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    from starlette import formparsers

    from therapy.server import app as app_mod

    monkeypatch.setenv(
        "THERAPY_RESTORE_VOICE_WAIT_S", "0.4" if ending == "wait_expires" else "2"
    )
    monkeypatch.setattr(formparsers.MultiPartParser, "spool_max_size", 1)
    freeze = app_mod._destructive_freeze  # pyright: ignore[reportPrivateUsage]
    make_spool = formparsers.SpooledTemporaryFile  # pyright: ignore[reportPrivateImportUsage]
    spools: list[tempfile.SpooledTemporaryFile[bytes]] = []

    def track_spool(*args: Any, **kwargs: Any) -> tempfile.SpooledTemporaryFile[bytes]:
        spool = make_spool(*args, **kwargs)
        spools.append(spool)
        return spool

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", track_spool)

    async def scenario() -> None:
        arriving, release, disconnected = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )

        async def asgi(scope: Scope, receive: Receive, send: Send) -> None:
            eof = False

            async def receive_until_disconnect() -> Message:
                nonlocal eof
                if eof:
                    await disconnected.wait()
                    return {"type": "http.disconnect"}
                message = await receive()
                eof = message["type"] == "http.request" and not message.get(
                    "more_body", False
                )
                return message

            await app_mod.app(scope, receive_until_disconnect, send)

        boundary = "s4-restore-wait"
        async with (
            _client() as client,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=asgi), base_url="http://therapy"
            ) as uploader,
        ):
            snapshot = (await client.get("/api/data/export")).content
            request = asyncio.create_task(
                uploader.post(
                    "/api/data/restore",
                    content=_held_after(
                        _multipart_head(boundary),
                        snapshot + f"\r\n--{boundary}--\r\n".encode(),
                        arriving,
                        release,
                    ),
                    headers={
                        "content-type": f"multipart/form-data; boundary={boundary}"
                    },
                )
            )
            try:
                await asyncio.wait_for(arriving.wait(), _WITHIN_S)
                with hosted_session(uuid.uuid4().hex):
                    release.set()
                    async with asyncio.timeout(_WITHIN_S):
                        while not freeze.held and not request.done():
                            await asyncio.sleep(0.005)
                    assert freeze.held
                    assert not request.done()
                    assert spools
                    assert all(file.closed for file in spools)
                    with monkeypatch.context() as patch:
                        patch.setitem(
                            app_mod.app.dependency_overrides,
                            app_mod.get_voice_gateway,
                            lambda: served[0],
                        )
                        blocked = await client.post(
                            "/api/offer?new_session=1", json=_OFFER
                        )
                    assert (blocked.status_code, _reason(blocked)) == (503, "warming")
                    if ending == "wait_expires":
                        refused = await asyncio.wait_for(request, 1.5)
                        assert refused.status_code == 409
                        assert (
                            _reason(refused)
                            == "A voice call is in progress; try again when it has ended."
                        )
                    elif ending == "cancel":
                        request.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await request
                    elif ending == "disconnect":
                        disconnected.set()
                        abandoned = await asyncio.wait_for(request, 1)
                        assert abandoned.status_code == 499
                if ending == "call_ends":
                    completed = await asyncio.wait_for(request, 1)
                    assert completed.status_code == 200
                assert served[1].recycled == (1 if ending == "call_ends" else 0)
                assert not freeze.held
                offered = await client.post("/api/offer?new_session=1", json=_OFFER)
                retry = await client.post(
                    "/api/data/restore", files={"file": ("snapshot.json", snapshot)}
                )
                assert offered.status_code == retry.status_code == 200
            finally:
                release.set()
                disconnected.set()
                await _settled(request)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "fault",
    [
        "voice_check",
        "task_start",
        "dispatch",
        "stage_files",
        "file_sync",
        "database_clear",
        "table_sessions",
        "after_insert",
        "activate",
        "cleanup_staged_files",
        "refresh_keys",
        "recycle",
    ],
)
def test_restore_fault_leaves_the_next_voice_offer_and_restore_available(
    served: tuple[_Gateway, _Pool],
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    fault: str,
) -> None:
    from therapy import data as data_module
    from therapy.memory import finalizer
    from therapy.observability import telemetry
    from therapy.observability.model import WorkloadClass
    from therapy.server import app as app_mod

    store = MemoryStore(data_dir)
    archived = store.create_session()
    store.add_turn(archived, "user", "voice", "en", "Archived", audio=b"\x00\x00")
    store.end_session(archived, "Archived")
    stage_context = data_module._sovereignty_stage  # pyright: ignore[reportPrivateUsage]
    insert_rows = DataSovereignty._insert_snapshot_rows  # pyright: ignore[reportPrivateUsage]
    voice_check = finalizer.finalization_pending
    dispatch = telemetry.run_in_thread
    freeze = app_mod._destructive_freeze  # pyright: ignore[reportPrivateUsage]

    def fail_voice_check() -> bool:
        if freeze.held:
            raise RuntimeError("Injected voice-state check fault")
        return voice_check()

    def fail_dispatch(
        workload: WorkloadClass,
        work: Callable[..., object],
        *args: Any,
        **kwargs: Any,
    ) -> Awaitable[object]:
        if freeze.held:
            raise RuntimeError("Injected apply dispatch fault")
        return dispatch(workload, work, *args, **kwargs)

    def fail_sync(_fd: int) -> None:
        raise OSError("Injected file sync fault")

    recycle_failed = False

    def fail_recycle() -> None:
        nonlocal recycle_failed
        if not recycle_failed:
            recycle_failed = True
            raise RuntimeError("Injected synchronous recycle fault")
        served[1].recycled += 1

    def fail_after_insert(
        connection: sqlite3.Connection, tables: Mapping[str, list[dict[str, object]]]
    ) -> None:
        insert_rows(connection, tables)
        raise sqlite3.IntegrityError("Injected post-insert fault")

    @contextmanager
    def fail_stage(
        operation: data_module.SovereigntyOperation, stage: str
    ) -> Generator[object]:
        if operation == "restore" and (
            fault == stage or fault == "cleanup_staged_files" and stage == "activate"
        ):
            raise RuntimeError(f"Injected {stage} fault")
        with stage_context(operation, stage) as span:
            yield span

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        create_task = loop.create_task

        def fail_task_start(
            coroutine: Coroutine[Any, Any, object], *args: Any, **kwargs: Any
        ) -> asyncio.Task[object]:
            if freeze.held:
                raise RuntimeError("Injected apply task-start fault")
            return create_task(coroutine, *args, **kwargs)

        async with _client(raise_app_exceptions=False) as client:
            archive = (await client.get("/api/data/export")).content
            current = store.create_session()
            files = {"file": ("snapshot.json", archive)}
            with monkeypatch.context() as patch:
                if fault == "voice_check":
                    patch.setattr(finalizer, "finalization_pending", fail_voice_check)
                elif fault == "task_start":
                    patch.setattr(loop, "create_task", fail_task_start)
                elif fault == "dispatch":
                    patch.setattr(telemetry, "run_in_thread", fail_dispatch)
                elif fault == "recycle":
                    patch.setattr(served[1], "recycle", fail_recycle)
                elif fault == "file_sync":
                    patch.setattr(data_module.os, "fsync", fail_sync)
                elif fault == "after_insert":
                    patch.setattr(
                        DataSovereignty,
                        "_insert_snapshot_rows",
                        staticmethod(fail_after_insert),
                    )
                else:
                    patch.setattr(data_module, "_sovereignty_stage", fail_stage)
                failed = await client.post("/api/data/restore", files=files)
            assert failed.status_code == (
                200 if fault == "recycle" else 422 if fault == "after_insert" else 500
            )
            assert not freeze.held
            assert (current in {row["id"] for row in store.sessions()}) == (
                fault not in {"refresh_keys", "recycle"}
            )
            offered = await client.post("/api/offer?new_session=1", json=_OFFER)
            retried = await client.post("/api/data/restore", files=files)
            assert offered.status_code == retried.status_code == 200

    asyncio.run(scenario())


def test_pool_reload_failure_surfaces_and_a_successful_reload_restores_admission(
    served: tuple[_Gateway, _Pool], monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.server import app as app_mod

    attempts = 0

    def recycle() -> None:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise RuntimeError("Injected worker reload fault")

    monkeypatch.setattr(served[1], "recycle", recycle)

    async def scenario() -> None:
        async with _client() as client:
            snapshot = (await client.get("/api/data/export")).content
            restored = await client.post(
                "/api/data/restore", files={"file": ("snapshot.json", snapshot)}
            )
            offered = await client.post("/api/offer?new_session=1", json=_OFFER)
        assert restored.status_code == offered.status_code == 200
        assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]
        assert attempts == 3

    asyncio.run(scenario())


def test_restore_rejects_a_valid_same_size_archive_substituted_on_spool_read(
    served: tuple[_Gateway, _Pool], monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    from starlette.datastructures import UploadFile

    store = MemoryStore(data_dir)
    archived = store.create_session()
    store.add_turn(archived, "user", "text", "en", "Original archive turn")
    read = UploadFile.read

    async def replace_read(self: UploadFile, size: int = -1) -> bytes:
        data = await read(self, size)
        return data.replace(b"Original archive turn", b"Replaced archive turn")

    async def scenario() -> None:
        async with _client() as client:
            archive = (await client.get("/api/data/export")).content
            assert b"Original archive turn" in archive
            current = store.create_session()
            files = {"file": ("snapshot.json", archive)}
            with monkeypatch.context() as patch:
                patch.setattr(UploadFile, "read", replace_read)
                refused = await client.post("/api/data/restore", files=files)
            assert refused.status_code == 422
            assert current in {row["id"] for row in store.sessions()}
            assert (
                store.session_transcript(archived)[0]["text"] == "Original archive turn"
            )
            retry = await client.post("/api/data/restore", files=files)
            assert retry.status_code == 200

    asyncio.run(scenario())


def test_failed_restore_apply_releases_the_freeze_and_allows_a_retry(
    served: tuple[_Gateway, _Pool], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_apply(*_args: object) -> None:
        raise ValueError("Synthetic restore staging failure")

    async def scenario() -> None:
        async with _client() as client:
            archive = (await client.get("/api/data/export")).content
            files = {"file": ("snapshot.json", archive)}
            with monkeypatch.context() as patch:
                patch.setattr(DataSovereignty, "_stage_restore_files", fail_apply)
                failed = await client.post("/api/data/restore", files=files)
            offered = await client.post("/api/offer?new_session=1", json=_OFFER)
            retried = await client.post("/api/data/restore", files=files)
        assert failed.status_code == 422
        assert offered.status_code == retried.status_code == 200

    asyncio.run(scenario())


def test_cancelled_restore_apply_finishes_once_and_releases_its_freeze(
    served: tuple[_Gateway, _Pool], monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    from therapy.server import app as app_mod

    store = MemoryStore(data_dir)
    archived = store.create_session()
    entered, release = threading.Event(), threading.Event()
    stage = DataSovereignty._stage_restore_files  # pyright: ignore[reportPrivateUsage]
    freeze = app_mod._destructive_freeze  # pyright: ignore[reportPrivateUsage]

    def held_stage(self: DataSovereignty, *args: Any) -> None:
        entered.set()
        assert release.wait(_WITHIN_S)
        stage(self, *args)

    monkeypatch.setattr(DataSovereignty, "_stage_restore_files", held_stage)

    async def scenario() -> None:
        async with _client() as client:
            archive = (await client.get("/api/data/export")).content
            current = store.create_session()
            request = asyncio.create_task(
                client.post(
                    "/api/data/restore", files={"file": ("snapshot.json", archive)}
                )
            )
            try:
                assert await asyncio.to_thread(entered.wait, _WITHIN_S)
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
                blocked = await client.post("/api/offer?new_session=1", json=_OFFER)
                assert blocked.status_code == 503
                assert current in {row["id"] for row in store.sessions()}
            finally:
                release.set()
                await _settled(request)
                async with asyncio.timeout(_WITHIN_S):
                    while freeze.held:
                        await asyncio.sleep(0.005)
            offered = await client.post("/api/offer?new_session=1", json=_OFFER)
        assert offered.status_code == 200
        assert served[1].recycled == 1
        assert [row["id"] for row in store.sessions()] == [archived]

    asyncio.run(scenario())


def test_a_cancelled_destructive_request_holds_its_freeze_until_its_work_ends(
    monkeypatch: pytest.MonkeyPatch, served: tuple[_Gateway, _Pool]
) -> None:
    """A thread doing the erasure is not stopped by its request going away.

    The request is cancelled while its delete-all runs. Until that work ends the
    freeze still holds (an offer is told `warming`); once it ends, the workers
    are recycled and the freeze is let go.
    """
    from therapy.server import app as app_mod

    _gateway, pool = served
    entered, release = threading.Event(), threading.Event()
    delete_all = DataSovereignty.delete_all

    def held(self: DataSovereignty) -> None:
        entered.set()
        release.wait(_WITHIN_S)
        delete_all(self)

    monkeypatch.setattr(DataSovereignty, "delete_all", held)

    async def scenario() -> tuple[bool, int, bool, int]:
        async with _client() as client:
            request = asyncio.create_task(
                client.request("DELETE", "/api/data", json=_DELETE_EVERYTHING)
            )
            try:
                assert await asyncio.to_thread(entered.wait, _WITHIN_S)
                request.cancel()
                with suppress(asyncio.CancelledError):
                    await request
                frozen = app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]
                offered = await client.post("/api/offer?new_session=1", json=_OFFER)
            finally:
                release.set()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _WITHIN_S
            while app_mod._destructive_freeze.held and loop.time() < deadline:  # pyright: ignore[reportPrivateUsage]
                await asyncio.sleep(0.01)
            still = app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]
        return frozen, offered.status_code, still, pool.recycled

    frozen, offered, still, recycled = asyncio.run(scenario())

    print(
        f"[freeze] frozen_after_cancel={frozen} offered={offered} "
        f"held_after_work={still} recycled={recycled}"
    )
    assert (frozen, offered, still, recycled) == (True, 503, False, 1)


def _multipart_head(boundary: str) -> bytes:
    return (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="s.json"\r\n'
        "Content-Type: application/json\r\n\r\n"
    ).encode()


async def _status_within(
    request: asyncio.Task[httpx.Response], seconds: float
) -> int | None:
    """The request's status if it is answered within `seconds`, else None."""
    done, _ = await asyncio.wait({request}, timeout=seconds)
    return request.result().status_code if done else None


async def _settled(request: asyncio.Task[httpx.Response]) -> None:
    """Let a request still waiting on its held body end, however it ends."""
    with suppress(Exception, asyncio.CancelledError):
        await asyncio.wait_for(request, _WITHIN_S)


def test_an_offer_whose_body_stalls_is_refused_and_lets_go_of_its_place(
    monkeypatch: pytest.MonkeyPatch, served: tuple[_Gateway, _Pool]
) -> None:
    """An offer let in holds back destructive operations only while it arrives."""
    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_OFFER_BODY_DEADLINE_S", 0.2, raising=False)
    body = json.dumps(_OFFER).encode()

    async def scenario() -> tuple[int | None, int]:
        arriving, release = asyncio.Event(), asyncio.Event()
        async with _client() as client:
            offer = asyncio.create_task(
                client.post(
                    "/api/offer?new_session=1",
                    content=_held_after(body[:4], body[4:], arriving, release),
                    headers={"content-type": "application/json"},
                )
            )
            try:
                await asyncio.wait_for(arriving.wait(), _WITHIN_S)
                refused = await _status_within(offer, 1.0)
                deleted = await client.request(
                    "DELETE", "/api/data", json=_DELETE_EVERYTHING
                )
            finally:
                release.set()
                await _settled(offer)
        return refused, deleted.status_code

    refused, deleted = asyncio.run(scenario())

    print(f"[deadline] offer={refused} deleted_after={deleted}")
    assert (refused, deleted) == (408, 200)


def _a_restore_that_stalls(
    first: Callable[[bytes], bytes],
) -> tuple[int | None, int | None, int]:
    """Send an offer during an unfinished upload and another after it ends."""

    async def scenario() -> tuple[int | None, int | None, int]:
        arriving, release = asyncio.Event(), asyncio.Event()
        boundary = "s4-stalled"
        async with _client() as client:
            snapshot = (await client.get("/api/data/export")).content
            restore = asyncio.create_task(
                client.post(
                    "/api/data/restore",
                    content=_held_after(
                        _multipart_head(boundary) + first(snapshot),
                        f"\r\n--{boundary}--\r\n".encode(),
                        arriving,
                        release,
                    ),
                    headers={
                        "content-type": f"multipart/form-data; boundary={boundary}"
                    },
                )
            )
            try:
                # Mid-upload, or already answered: a refusal on size can come
                # before the rest of the upload is ever asked for.
                midway = asyncio.ensure_future(arriving.wait())
                await asyncio.wait(
                    {midway, restore},
                    timeout=_WITHIN_S,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                midway.cancel()
                during = None
                if not restore.done():
                    during = (
                        await client.post("/api/offer?new_session=1", json=_OFFER)
                    ).status_code
                refused = await _status_within(restore, 2.0)
                offered = await client.post("/api/offer?new_session=1", json=_OFFER)
            finally:
                release.set()
                await _settled(restore)
        return refused, during, offered.status_code

    return asyncio.run(scenario())


def test_a_stalled_restore_upload_never_blocks_offers(
    monkeypatch: pytest.MonkeyPatch, served: tuple[_Gateway, _Pool]
) -> None:
    """The voice gate stays open throughout a stalled upload and its idle refusal."""
    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_RESTORE_IDLE_DEADLINE_S", 0.6, raising=False)

    refused, during, offered = _a_restore_that_stalls(
        lambda snapshot: snapshot[: len(snapshot) // 2]
    )

    print(f"[deadline] restore={refused} offered_after={offered}")
    assert (refused, during, offered) == (408, 200, 200)


def test_a_restore_upload_too_large_is_refused_as_soon_as_it_is(
    monkeypatch: pytest.MonkeyPatch, served: tuple[_Gateway, _Pool]
) -> None:
    """The size limit is enforced on the bytes arriving, not after all of them."""
    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_RESTORE_MAX_BYTES", 1024, raising=False)

    refused, _during, offered = _a_restore_that_stalls(
        lambda snapshot: b" " * (256 * 1024)
    )

    print(f"[deadline] restore={refused} offered_after={offered}")
    assert (refused, offered) == (413, 200)


def test_shutdown_waits_for_a_destructive_operation_and_its_recycle(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """The server stopping mid-erasure lets the erasure end first, then recycles.

    Its thread cannot be stopped, so stopping the server around it would leave
    the data half-changed under a freeze already let go, and the workers never
    recycled.
    """
    from fastapi.testclient import TestClient

    from therapy.server import app as app_mod
    from therapy.voice.workers import supervisor as workers_supervisor

    del data_dir  # the fixture's isolation is its effect

    async def nothing() -> None:
        return None

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", nothing)
    monkeypatch.setattr(app_mod, "_warm_the_sentence_splitter", lambda: None)
    monkeypatch.setattr(app_mod, "_freeze_the_startup_heap", nothing)
    order: list[str] = []
    entered, release, ended = threading.Event(), threading.Event(), threading.Event()
    delete_all = DataSovereignty.delete_all

    def held(self: DataSovereignty) -> None:
        entered.set()
        release.wait(_WITHIN_S)
        delete_all(self)
        order.append("work ended")
        ended.set()

    class _StoppingPool:
        """The pool test mode starts from S6, standing in for real workers."""

        def __init__(self, **settings: object) -> None:
            del settings

        def begin_stopping(self) -> None:
            return None

        def recycle(self) -> None:
            order.append("workers recycled")

        async def run(self) -> None:
            await asyncio.Event().wait()

        async def stop(self) -> None:
            return None

    monkeypatch.setattr(DataSovereignty, "delete_all", held)
    monkeypatch.setattr(workers_supervisor, "WorkerPoolSupervisor", _StoppingPool)

    def delete_quietly(client: HttpTestClient) -> None:
        with suppress(Exception):
            _delete_all(client)

    _fresh_data_services()
    request: threading.Thread | None = None
    try:
        with TestClient(app_mod.app) as started:
            client = cast(HttpTestClient, started)
            request = threading.Thread(target=delete_quietly, args=(client,))
            request.start()
            assert entered.wait(_WITHIN_S), "the erasure never began"
            threading.Timer(0.3, release.set).start()
        order.append("shut down")
    finally:
        release.set()
        ended.wait(_WITHIN_S)
        if request is not None:
            request.join(_WITHIN_S)
        _fresh_data_services()

    print(f"[shutdown] order={order}")
    assert order == ["work ended", "workers recycled", "shut down"]


@pytest.mark.parametrize("boundary", ["zero", "last_moment"])
def test_restore_wait_checks_voice_at_its_deadline(
    served: tuple[_Gateway, _Pool], monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    from fastapi import HTTPException, Request

    from therapy.server import app as app_mod

    monkeypatch.setenv(
        "THERAPY_RESTORE_VOICE_WAIT_S", "0" if boundary == "zero" else "0.255"
    )
    active = True
    monkeypatch.setattr(app_mod, "_voice_is_in_use", lambda: active)

    async def scenario() -> None:
        nonlocal active

        async def receive() -> Message:
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        request = Request({"type": "http"}, receive)
        started = asyncio.get_running_loop().time()
        if boundary == "zero":
            with pytest.raises(HTTPException) as caught:
                await app_mod._wait_for_restore_voice(request)  # pyright: ignore[reportPrivateUsage]
            assert caught.value.status_code == 409
            assert (
                caught.value.detail
                == "A voice call is in progress; try again when it has ended."
            )
            assert asyncio.get_running_loop().time() - started < 0.1
        else:

            async def end_call() -> None:
                nonlocal active
                await asyncio.sleep(0.235)
                active = False

            ending = asyncio.create_task(end_call())
            try:
                await app_mod._wait_for_restore_voice(request)  # pyright: ignore[reportPrivateUsage]
            finally:
                await ending
            assert not active

    asyncio.run(scenario())


def test_restore_waits_for_the_earlier_departure_after_the_newer_call_ends(
    served: tuple[_Gateway, _Pool], monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.server import app as app_mod
    from therapy.voice.fence import DEFAULT_ACCOUNT_ID
    from therapy.voice.workers.dispatch_state import (
        AccountId,
        Offer,
        PcId,
        Reserved,
        SessionId,
    )

    monkeypatch.setenv("THERAPY_RESTORE_VOICE_WAIT_S", "2")
    freeze = app_mod._destructive_freeze  # pyright: ignore[reportPrivateUsage]

    async def scenario() -> None:
        async with _client() as client:
            archive = (await client.get("/api/data/export")).content
            with hosted_session("earlier") as dispatcher:
                state = dispatcher._state  # pyright: ignore[reportPrivateUsage]
                account = AccountId(DEFAULT_ACCOUNT_ID)
                earlier = state.session_slots(account, SessionId("earlier"))[0]

                def make_live(slot_id: Any, peer: str) -> None:
                    state.answered(slot_id, PcId(peer), 1)
                    state.peer_connected(slot_id, 2)
                    slot = state.slot(slot_id)
                    assert slot is not None
                    assert slot.g is not None
                    state.built(slot_id, g=slot.g, v=3, lease_g=1)
                    state.committed(slot_id, 4)

                make_live(earlier.id, "earlier")
                state.departure_started(earlier.id, 5)
                newer = state.offer(
                    Offer(
                        account=account,
                        session=SessionId("newer"),
                        pc_id=None,
                        ordering=None,
                        shows_ack=False,
                        now=0.1,
                    )
                )
                assert isinstance(newer, Reserved)
                newer_slot = state.session_slots(account, SessionId("newer"))[0]
                make_live(newer_slot.id, "newer")
                dispatcher._publish()  # pyright: ignore[reportPrivateUsage]
                request = asyncio.create_task(
                    client.post(
                        "/api/data/restore", files={"file": ("snapshot.json", archive)}
                    )
                )
                try:
                    async with asyncio.timeout(1):
                        while not freeze.held:
                            await asyncio.sleep(0.005)
                    state.retired(newer_slot.id, now=0.2)
                    dispatcher._publish()  # pyright: ignore[reportPrivateUsage]
                    await asyncio.sleep(0.15)
                    assert dispatcher.lane_counts().departures == 1
                    assert not request.done()
                    assert served[1].recycled == 0
                    with monkeypatch.context() as patch:
                        patch.setitem(
                            app_mod.app.dependency_overrides,
                            app_mod.get_voice_gateway,
                            lambda: served[0],
                        )
                        blocked = await client.post(
                            "/api/offer?new_session=1", json=_OFFER
                        )
                    assert (blocked.status_code, _reason(blocked)) == (503, "warming")
                finally:
                    state.retired(earlier.id, now=0.3)
                    dispatcher._publish()  # pyright: ignore[reportPrivateUsage]
                restored = await asyncio.wait_for(request, 1)
            assert restored.status_code == 200
            assert served[1].recycled == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "fault",
    [
        "set_registration",
        "callback_registration",
        "refresh_keys",
        "recycle",
        "replacement",
    ],
)
def test_restore_recovers_after_commit_without_a_second_restore(
    served: tuple[_Gateway, _Pool],
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    fault: str,
) -> None:
    import socket

    from therapy.server import app as app_mod
    from therapy.voice.workers.supervisor import WorkerPoolSupervisor

    store = MemoryStore(data_dir)
    archived = store.create_session()
    monkeypatch.setattr(app_mod, "_WORKER_RELOAD_RETRY_S", 0.01, raising=False)
    monkeypatch.setattr(app_mod, "_WORKER_RELOAD_MAX_PAUSE_S", 0.04, raising=False)
    monkeypatch.setattr(app_mod, "_children_stopping", False)
    attempts: list[float] = []
    recovered = asyncio.Event()
    allow_recovery = threading.Event()
    refresh = DataSovereignty._refresh_keys  # pyright: ignore[reportPrivateUsage]
    tasks: list[asyncio.Task[Any]] = []
    injected = False

    def no_connection(*_args: object, **_kwargs: object) -> None:
        raise OSError("No network in this test")

    monkeypatch.setattr(socket, "create_connection", no_connection)

    def recycle() -> None:
        attempts.append(asyncio.get_running_loop().time())
        if fault in {"recycle", "replacement"} and (
            len(attempts) < 5 or not allow_recovery.is_set()
        ):
            if fault == "recycle":
                raise RuntimeError("Injected repeated worker recycle failure")
            return
        served[1].recycled += 1
        recovered.set()

    def refresh_keys(self: DataSovereignty) -> None:
        if fault == "refresh_keys" and not allow_recovery.is_set():
            raise RuntimeError("Injected postcommit key refresh failure")
        refresh(self)

    class FailingSet(set[asyncio.Future[object]]):
        def add(self, element: asyncio.Future[object]) -> None:
            nonlocal injected
            injected = True
            raise MemoryError("Injected task registration failure")

    monkeypatch.setattr(served[1], "recycle", recycle)
    if fault == "replacement":
        pool = object.__new__(WorkerPoolSupervisor)
        monkeypatch.setattr(pool, "recycle", recycle)
        monkeypatch.setattr(
            WorkerPoolSupervisor,
            "health",
            property(lambda self: "ready" if recovered.is_set() else "unavailable"),
        )
        monkeypatch.setattr(app_mod, "_worker_pool", pool)
    monkeypatch.setattr(DataSovereignty, "_refresh_keys", refresh_keys)
    if fault == "set_registration":
        monkeypatch.setattr(app_mod, "_destructive_operations", FailingSet())

    async def scenario() -> None:
        nonlocal injected
        loop = asyncio.get_running_loop()
        create_task = loop.create_task

        class FailingTask(asyncio.Task[Any]):
            def add_done_callback(self, callback: Any, *, context: Any = None) -> None:
                nonlocal injected
                if fault == "callback_registration" and not injected:
                    injected = True
                    raise MemoryError("Injected callback registration failure")
                super().add_done_callback(callback, context=context)

        def track_task(
            coro: Coroutine[Any, Any, Any], **kwargs: Any
        ) -> asyncio.Task[Any]:
            code = getattr(coro, "cr_code", None)
            if code is not None and code.co_name == "apply_and_recycle":
                task = FailingTask(coro, loop=loop, **kwargs)
                tasks.append(task)
                return task
            return create_task(coro, **kwargs)

        monkeypatch.setattr(loop, "create_task", track_task)
        async with _client(raise_app_exceptions=False) as client:
            archive = (await client.get("/api/data/export")).content
            current = store.create_session()
            request = asyncio.create_task(
                client.post(
                    "/api/data/restore", files={"file": ("snapshot.json", archive)}
                )
            )
            try:
                if fault in {"refresh_keys", "recycle", "replacement"}:
                    async with asyncio.timeout(1):
                        while not app_mod._voice_recycle_failed:  # pyright: ignore[reportPrivateUsage]
                            if request.done():
                                pytest.fail(
                                    "Restore ended without a worker recovery fence"
                                )
                            await asyncio.sleep(0.005)
                    readiness = (await client.get("/ready")).json()
                    assert readiness["checks"]["voice"] == "unavailable"
                    assert "reload" in readiness["voice_reload_reason"].lower()
                    blocked = await client.post("/api/offer?new_session=1", json=_OFFER)
                    assert blocked.status_code == 503
                    if fault in {"recycle", "replacement"}:
                        async with asyncio.timeout(1):
                            while len(attempts) < 4:
                                await asyncio.sleep(0.005)
                    allow_recovery.set()
                else:
                    allow_recovery.set()
                async with asyncio.timeout(2):
                    await recovered.wait()
                    while any(not task.done() for task in tasks):
                        await asyncio.sleep(0.005)
                response = await request
                assert response.status_code in {200, 500}
                assert not app_mod._destructive_freeze.held  # pyright: ignore[reportPrivateUsage]
                offered = await client.post("/api/offer?new_session=1", json=_OFFER)
                assert offered.status_code == 200
                assert current not in {row["id"] for row in store.sessions()}
                assert archived in {row["id"] for row in store.sessions()}
                assert served[1].recycled == 1
                if fault in {"recycle", "replacement"}:
                    gaps = [
                        b - a for a, b in zip(attempts[:3], attempts[1:4], strict=True)
                    ]
                    assert gaps[0] >= 0.009
                    assert gaps[1] >= 0.019
                    assert gaps[2] >= 0.039
                if fault in {"set_registration", "callback_registration"}:
                    assert injected
            finally:
                allow_recovery.set()
                with suppress(Exception):
                    await request
                for task in tasks:
                    with suppress(Exception):
                        await task

    asyncio.run(scenario())
