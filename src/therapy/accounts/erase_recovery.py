"""Run a marked erase in a process that can be stopped before lifting its suspension."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from contextlib import suppress
from typing import Final

from therapy.supervision import die_with_parent

_PARENT_PID: Final = "THERAPY_ERASE_RECOVERY_PARENT_PID"


async def recover_erase(
    account_id: str, timeout: float, ownership_fds: tuple[int, ...]
) -> bool:
    if len(ownership_fds) != 1:
        raise ValueError("an erase requires verified data-directory ownership")
    (lock_fd,) = ownership_fds
    async with asyncio.timeout(timeout):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "therapy.accounts.erase_recovery",
            account_id,
            str(timeout),
            str(lock_fd),
            env={**os.environ, _PARENT_PID: str(os.getpid()), "THERAPY_EXTENSIONS": ""},
            pass_fds=ownership_fds,
        )
        try:
            return await process.wait() == 0
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()


def main() -> None:
    account_id, timeout, lock_fd = sys.argv[1:]
    die_with_parent(_PARENT_PID)
    # Bound the lifetime of the inherited data-directory lock if main dies.
    signal.setitimer(signal.ITIMER_REAL, float(timeout))

    from therapy.server.app import (
        _worker_record_path,  # pyright: ignore[reportPrivateUsage]
        erase_marked_member,
    )
    from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

    ownership = DataDirOwnership(int(lock_fd))
    if not ownership.subprocess_fds(ownership_lock(_worker_record_path())):
        raise SystemExit(1)
    raise SystemExit(0 if erase_marked_member(account_id) else 1)


if __name__ == "__main__":
    main()
