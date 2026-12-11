"""POSIX subprocess ownership that reserves the group ID until signalling ends.

Asyncio's child watcher reaps before publishing Process.returncode. Use Popen
without a watcher and observe exit with WNOWAIT; reap only after the final
group signal. A zombie leader therefore still reserves its PID and group ID.
"""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import subprocess
from contextlib import suppress


class OwnedProcess:
    def __init__(
        self,
        process: subprocess.Popen[bytes],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        self._process = process
        self._owns_pid = True
        self.stdout = reader
        self.stdin = writer
        self.read_lock = asyncio.Lock()

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def returncode(self) -> int | None:
        return self._process.returncode

    def exited(self) -> bool:
        if not self._owns_pid:
            return True
        try:
            return (
                os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                is not None
            )
        except ChildProcessError:
            self._owns_pid = False
            return True

    def signal_group(self, signum: int) -> None:
        self.exited()
        if self._owns_pid:
            with suppress(ProcessLookupError):
                os.killpg(self.pid, signum)

    async def wait(self) -> int:
        """Reap after all group signals, relinquishing signalling authority first."""
        self._owns_pid = False
        return await asyncio.to_thread(self._process.wait)

    def kill(self) -> None:
        self.signal_group(signal.SIGKILL)

    async def communicate(self) -> None:
        async with self.read_lock:
            while await self.stdout.read(64 * 1024):
                pass
        await self.wait()
        self.stdin.close()
        with suppress(BrokenPipeError, ConnectionResetError):
            await self.stdin.wait_closed()


def _launch(
    args: tuple[str, ...], env: dict[str, str]
) -> tuple[subprocess.Popen[bytes], socket.socket]:
    parent, child = socket.socketpair()
    try:
        process = subprocess.Popen(
            args,
            stdin=child.fileno(),
            stdout=child.fileno(),
            env=env,
            start_new_session=True,
        )
    except BaseException:
        parent.close()
        raise
    finally:
        child.close()
    return process, parent


async def spawn_process(*args: str, env: dict[str, str]) -> OwnedProcess:
    if not hasattr(os, "WNOWAIT"):
        raise RuntimeError("TTS worker requires waitid(WNOWAIT)")
    process, channel = await asyncio.to_thread(_launch, args, env)
    try:
        reader, writer = await asyncio.open_connection(sock=channel)
    except BaseException:
        channel.close()
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        await asyncio.to_thread(process.wait)
        raise
    return OwnedProcess(process, reader, writer)
