"""A test's look at the bytes on disk must leave this process's SQLite locks alone.

Closing any descriptor on a SQLite file drops every POSIX lock the process holds on
that file (https://sqlite.org/howtocorrupt.html, 2.2). Without its lock on the -shm,
the next process to open the database takes itself for the first one, shortens the
-shm and rebuilds it under this process's mapping: a bus error, or a WAL index reset
under live connections. The sequence runs in a child so a red does not kill the runner.
"""

from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

_REPOSITORY = Path(__file__).resolve().parents[3]

_SEQUENCE = r"""
import importlib, sqlite3, subprocess, sys
from pathlib import Path

module, name, data_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
scan = getattr(importlib.import_module(module), name)
database = data_dir / "therapy-v2.db"
holder = sqlite3.connect(database, isolation_level=None)
holder.execute("PRAGMA journal_mode=WAL")
holder.execute("PRAGMA wal_autocheckpoint=0")
holder.execute("CREATE TABLE pages (body BLOB)")


def fill_two_index_regions():
    holder.execute("BEGIN")
    for _ in range(4200):
        holder.execute("INSERT INTO pages VALUES (zeroblob(4000))")
    holder.execute("COMMIT")


fill_two_index_regions()
holder.execute("PRAGMA wal_checkpoint(TRUNCATE)")
scan(data_dir)
subprocess.run(
    [
        sys.executable,
        "-c",
        "import sqlite3, sys; "
        "sqlite3.connect(sys.argv[1]).execute('SELECT count(*) FROM pages').fetchone()",
        str(database),
    ],
    check=True,
)
fill_two_index_regions()
"""


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (
            "tests.suites.integration.test_an_erase_a_reader_holds_back_is_partial",
            "_files_holding_the_marker",
        ),
        ("tests.suites.integration.test_accounts_data", "_bytes_under"),
    ],
)
def test_a_scan_of_the_data_directory_leaves_the_database_usable(
    tmp_path: Path, module: str, name: str
) -> None:
    child = subprocess.run(
        [
            sys.executable,
            "-X",
            "faulthandler",
            "-c",
            _SEQUENCE,
            module,
            name,
            str(tmp_path),
        ],
        cwd=_REPOSITORY,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert child.returncode != -signal.SIGBUS, child.stderr[-3000:]
    assert child.returncode == 0, child.stderr[-3000:]
