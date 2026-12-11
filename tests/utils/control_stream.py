"""A real worker's control socket, served in this process (C2 §3, S7c).

No conversation runs here: a test registers the prefixes it needs on the
worker's real executor and talks to it over a real Unix-domain socket.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from therapy.voice.workers.client import WorkerClient
from therapy.voice.workers.protocol import ControlEnvelope
from therapy.voice.workers.service import WorkerService

BOOT_ID: Final = "b" * 32
#: Bounds a wait on something the test expects to happen; never a pacing delay.
WITHIN_S: Final = 5.0


@dataclass(frozen=True, slots=True)
class ServedWorker:
    """A worker answering on `socket_path`, and the envelope it answers under."""

    service: WorkerService
    socket_path: Path
    envelope: ControlEnvelope


@asynccontextmanager
async def served_worker(
    *, boot_id: str = BOOT_ID
) -> AsyncGenerator[ServedWorker, None]:
    """The worker's own `_answer` on a socket in a short path of its own."""
    directory = Path(tempfile.mkdtemp(prefix="therapy-control-", dir="/tmp"))
    socket_path = directory / "worker.sock"
    service = WorkerService(socket_path, index=1, worker_count=1, boot_id=boot_id)
    server = await asyncio.start_unix_server(
        service._answer,  # pyright: ignore[reportPrivateUsage]
        path=str(socket_path),
    )
    client = WorkerClient(socket_path, worker_count=1)
    try:
        hello = await client.hello()
        yield ServedWorker(
            service=service,
            socket_path=socket_path,
            envelope=ControlEnvelope(
                boot_id=BOOT_ID,
                worker_index=1,
                incarnation=cast(str, hello["incarnation"]),
            ),
        )
    finally:
        await client.close()
        await service.executor.close()
        server.close()
        shutil.rmtree(directory, ignore_errors=True)
