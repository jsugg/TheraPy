"""Bootstrap the shared SER interpreter before numerical libraries create threads."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import signal
import sys
import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path


def _watch_owner(cleanup: Callable[[], None]) -> None:
    # stdin is exclusively the server's lifeline. Worker connections use the socket.
    try:
        while os.read(0, 1):
            pass
    finally:
        try:
            cleanup()
        finally:
            os.killpg(0, signal.SIGKILL)


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from therapy.owned_sockets import OwnedSocket
    from therapy.perception.ser_child import arm_owner_death_signal

    options = json.loads(sys.argv[1])

    directory = Path(options["socket_directory"])
    owned = OwnedSocket(options["directory_fd"], "ser.sock")

    def cleanup() -> None:
        with suppress(FileNotFoundError):
            owned.capture()
            owned.cleanup()
        with suppress(FileNotFoundError):
            if os.path.samestat(directory.lstat(), os.fstat(owned.descriptor)):
                directory.rmdir()

    arm_owner_death_signal(options["owner_pid"], cleanup)
    # ORT's threads inherit scheduling from the creating thread.
    with suppress(AttributeError, OSError):
        os.setpriority(os.PRIO_PROCESS, 0, 19)
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    threading.Thread(target=_watch_owner, args=(cleanup,), name="ser-owner", daemon=True).start()
    cache = Path(options["cache_dir"])
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not os.access(cache, os.W_OK):
        raise PermissionError("unwritable SER cache")
    os.environ["NUMBA_CACHE_DIR"] = str(cache)

    # Use this server's source with the configured interpreter's SER and native wheels.
    if importlib.util.find_spec("ser") is None:
        raise ModuleNotFoundError("ser")
    if list(sys.version_info[:2]) == options["host_python_version"]:
        sys.path.extend(p for p in options["host_site_packages"] if p not in sys.path)

    from therapy.perception.ser_streaming import run_sidecar

    async def serve() -> None:
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        assert task is not None
        # Normal drain closes native sessions and flushes OTel. The supervisor
        # bounds it; death signal and owner-pipe EOF still reap immediately.
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
        try:
            await run_sidecar(Path(options["socket_path"]), options)
        finally:
            loop.remove_signal_handler(signal.SIGTERM)

    try:
        asyncio.run(serve())
    except asyncio.CancelledError:
        os.killpg(0, signal.SIGKILL)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Model-library exceptions may include private input or local paths.
        raise SystemExit(3) from None
