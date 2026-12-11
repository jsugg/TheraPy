"""After a restore, what a worker digests is digested with the restored key (LD14).

The tombstone key is read once per `UserModel`, and a hosted pipeline's model is
cached per process: a restore that replaced the key under a worker would leave it
writing and checking tombstones nobody else can match. So every worker is replaced.

A real test-mode server with a real worker process, read from outside: each worker
says what `pipeline`'s own cached model makes of one value. S4b holds that workers are
replaced; this holds what that is for, with hosting.

**Finding, for the record:** no pipeline writes a tombstone. `_tombstone` is reached
from main's routes and `never_store`; in a worker a key is only read, by the
distillation a finalizer applies (`_is_tombstoned`). The digest asked here is that
key, through that model.

Mutation: skip the recycle -> the old process answers with the old key -> RED.

Container-only: a real worker process, and the pipecat stack.
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx
import pytest

from therapy.database import owner_key_directory
from therapy.knowledge.schema import TOMBSTONE_KEY_FILE, tombstone_digest
from therapy.voice.lifecycle_seams import LIFECYCLE_FAULT_ENV

pytestmark = [pytest.mark.integration, pytest.mark.needs_container]

_WORKERS = 1
#: A real test-mode warm-up (C2 §6.4), once for the server and once per recycle.
_WARM_WITHIN_S = 60.0
_STOP_WITHIN_S = 20.0
_REQUEST_WITHIN_S = 30.0
_VALUE = "a claim the owner deleted"
_KEY_BYTES = 32
_DIGESTS_PATH = "/api/testing/worker-digests"
_NOT_INHERITED = ("THERAPY_WORKER_WARMUP_FACTORY", "THERAPY_INFERENCE_SOCKET")


@dataclass(frozen=True, slots=True)
class _Server:
    base_url: str
    data_dir: Path
    process: subprocess.Popen[bytes]

    def key(self) -> bytes:
        return (owner_key_directory(self.data_dir) / TOMBSTONE_KEY_FILE).read_bytes()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return cast("int", probe.getsockname()[1])


@pytest.fixture
def server(tmp_path: Path) -> Iterator[_Server]:
    socket_root = Path(tempfile.mkdtemp(prefix="s7g-", dir="/tmp"))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    port = _free_port()
    environment = {
        key: value for key, value in os.environ.items() if key not in _NOT_INHERITED
    } | {
        "THERAPY_DATA_DIR": str(data_dir),
        "THERAPY_TEST_MODE": "1",
        "THERAPY_ENVIRONMENT": "test",
        "THERAPY_VOICE_WORKERS": str(_WORKERS),
        "THERAPY_INTERACTION_BACKEND": "journal",
        "THERAPY_OTEL_ENABLED": "0",
        "THERAPY_HOST": "127.0.0.1",
        "THERAPY_PORT": str(port),
        "THERAPY_TURN_PROBE_HOST": "127.0.0.1",
        "PYTHONUNBUFFERED": "1",
        "TMPDIR": str(socket_root),
        LIFECYCLE_FAULT_ENV: "1",
    }
    with (tmp_path / "server.log").open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "therapy.server"],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        yield _Server(f"http://127.0.0.1:{port}", data_dir, process)
    finally:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=_STOP_WITHIN_S)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        shutil.rmtree(socket_root, ignore_errors=True)


def _worker_digests(client: httpx.Client) -> list[dict[str, object]]:
    """Each attached worker's word; asked until one is attached and warm."""
    deadline = time.monotonic() + _WARM_WITHIN_S
    while True:
        try:
            ready = client.get("/ready").json()["checks"].get("workers") == "ready"
            response = client.get(_DIGESTS_PATH, params={"value": _VALUE})
        except httpx.TransportError:
            ready = False
            response = None
        if ready and response is not None and response.status_code == 200:
            digests = cast("list[dict[str, object]]", response.json())
            if len(digests) == _WORKERS:
                return digests
        assert time.monotonic() < deadline, "no worker became warm and attached"
        time.sleep(0.1)


def _carrying_another_key(snapshot: bytes) -> tuple[bytes, bytes]:
    """The snapshot with a key the running workers have never read, and that key."""
    decoded = cast("dict[str, list[dict[str, object]]]", json.loads(snapshot))
    key = secrets.token_bytes(_KEY_BYTES)
    (entry,) = [file for file in decoded["files"] if file["path"] == TOMBSTONE_KEY_FILE]
    entry["content_base64"] = base64.b64encode(key).decode("ascii")
    entry["size"] = len(key)
    return json.dumps(decoded).encode(), key


def test_after_a_restore_a_workers_digest_is_the_restored_keys(server: _Server) -> None:
    with httpx.Client(base_url=server.base_url, timeout=_REQUEST_WITHIN_S) as client:
        before = _worker_digests(client)
        replaced_key = server.key()
        snapshot, restored_key = _carrying_another_key(
            client.get("/api/data/export").content
        )
        restored = client.post(
            "/api/data/restore",
            files={"file": ("snapshot.json", snapshot, "application/json")},
        )
        assert restored.status_code == 200, restored.text
        after = _worker_digests(client)

    wanted = tombstone_digest(restored_key, _VALUE)
    print(f"[recycle] before={before} after={after} wanted={wanted}", flush=True)
    assert server.key() == restored_key, "this restore did not replace the key"
    assert before[0]["digest"] == tombstone_digest(replaced_key, _VALUE)
    assert [worker["digest"] for worker in after] == [wanted], (
        "a worker digests with a key the restore replaced"
    )
    assert after[0]["incarnation"] != before[0]["incarnation"]
