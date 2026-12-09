"""A fresh server's first negotiation spends the loop on the connection only.

The first `voice.negotiate` of a process carried three costs that are not the
connection's (R-B profile, `.e2e-tmp/rb-profile-py-*`): the peer's DTLS
certificate, an EC key and a signature made in aiortc's peer constructor; the
first import of cryptography's OpenSSL backend behind it; and this server's own
per-thread CPU accounting, which read `/proc/self/task/*/stat` on the loop at
the start and the end of signaling. The connect segments' 500 ms answer-leg
budget was spent on them under load. Each is paid elsewhere now: the first two
before the server accepts offers, the third by the stall watcher's thread.
"""

from __future__ import annotations

import asyncio
import builtins
import json
import os
import pathlib
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import Any, cast

import pytest

from tests.suites.integration.test_pipecat_runtime import (
    FakeRequestHandler,
    make_gateway,
)
from therapy.integrations.pipecat.runtime import (
    Connection,
    SessionTarget,
    WebRTCOffer,
)

pytestmark = [pytest.mark.integration]

#: A fresh interpreter: a worker's warm steps that run before it says it is warm,
#: then the peer construction pipecat performs on the loop when an offer arrives.
#: What it prints is what happened on the loop thread.
_FRESH_PROCESS_FIRST_PEER = r"""
import asyncio, json, sys, threading
from cryptography.hazmat.primitives.asymmetric import ec
from therapy.voice.workers import service

async def main():
    await asyncio.to_thread(service._warm_hot_modules)
    await asyncio.to_thread(service._fill_certificates)
    loop_thread = threading.get_ident()
    keys_on_loop = []
    real_keygen = ec.generate_private_key

    def keygen(*args, **kwargs):
        if threading.get_ident() == loop_thread:
            keys_on_loop.append(1)
        return real_keygen(*args, **kwargs)

    ec.generate_private_key = keygen
    from aiortc import RTCPeerConnection

    backends_before = {n for n in sys.modules if n.startswith("cryptography.hazmat.backends.openssl")}
    peer = RTCPeerConnection()
    backends_loaded = sorted(
        n for n in sys.modules
        if n.startswith("cryptography.hazmat.backends.openssl") and n not in backends_before
    )
    # Whatever tops the pool up runs after the answer and off the loop.
    await asyncio.sleep(0.3)
    await peer.close()
    print(json.dumps({"keys_on_loop": len(keys_on_loop), "backends_loaded_on_loop": backends_loaded}))

asyncio.run(main())
"""


def _first_peer_in_a_fresh_process() -> dict[str, Any]:
    environment = {**os.environ}
    environment.pop("THERAPY_TEST_MODE", None)
    done = subprocess.run(
        [sys.executable, "-c", _FRESH_PROCESS_FIRST_PEER],
        capture_output=True,
        text=True,
        timeout=300,
        env=environment,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return cast("dict[str, Any]", json.loads(done.stdout.strip().splitlines()[-1]))


def test_the_first_peer_of_a_fresh_process_makes_no_certificate_on_the_loop() -> None:
    """Observation window: the first peer construction after start-up.

    Reddening value: any EC key generated on the loop thread for it.
    """
    seen = _first_peer_in_a_fresh_process()
    assert seen["keys_on_loop"] == 0, (
        f"the first peer made its DTLS certificate on the event loop: {seen}"
    )


def test_the_first_peer_of_a_fresh_process_loads_no_crypto_backend_on_the_loop() -> (
    None
):
    """Observation window: the first peer construction after start-up.

    Reddening value: any `cryptography.hazmat.backends.openssl` module first
    loaded while the loop built that peer.
    """
    seen = _first_peer_in_a_fresh_process()
    assert seen["backends_loaded_on_loop"] == [], (
        f"the first peer loaded cryptography's OpenSSL backend on the loop: {seen}"
    )


def test_a_slow_negotiate_reads_no_proc_files_on_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observation window: one negotiate slow enough to be reported (300 ms).

    Reddening value: any `/proc` listing or read on the loop thread.
    """
    loop_thread: list[int] = []
    reads: list[str] = []
    real_listdir: Callable[..., list[str]] = os.listdir
    real_read_text: Callable[..., str] = pathlib.Path.read_text
    real_open: Callable[..., Any] = builtins.open

    def on_loop(path: object) -> None:
        if loop_thread and threading.get_ident() == loop_thread[0]:
            if str(path).startswith("/proc"):
                reads.append(str(path))

    def listdir(path: str = ".") -> list[str]:
        on_loop(path)
        return real_listdir(path)

    def read_text(self: pathlib.Path, *args: Any, **kwargs: Any) -> str:
        on_loop(self)
        return real_read_text(self, *args, **kwargs)

    def open_(file: Any, *args: Any, **kwargs: Any) -> Any:
        on_loop(file)
        return real_open(file, *args, **kwargs)

    async def scenario() -> None:
        handler = FakeRequestHandler()
        handler.delay = 0.3
        stop = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            await stop.wait()

        gateway = make_gateway(handler, run_pipeline)
        loop_thread.append(threading.get_ident())
        monkeypatch.setattr(os, "listdir", listdir)
        monkeypatch.setattr(pathlib.Path, "read_text", read_text)
        monkeypatch.setattr(builtins, "open", open_)
        try:
            await gateway.negotiate(
                WebRTCOffer("one", "offer"),
                SessionTarget(session_id=None, new_session=True),
            )
        finally:
            monkeypatch.undo()
        stop.set()
        await gateway.close()

    asyncio.run(scenario())

    assert reads == [], (
        f"the negotiate read /proc on the event loop: {sorted(set(reads))}"
    )
