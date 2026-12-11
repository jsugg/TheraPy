"""Read files on disk from a child process.

Closing a descriptor drops every POSIX lock this process holds on that file, SQLite's
included (https://sqlite.org/howtocorrupt.html, 2.2). A test that reads a database, its
-wal or its -shm while a store or server in this process has it open reads it here.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

_READ = """
import pathlib, pickle, sys
found = {}
for root in map(pathlib.Path, sys.argv[1:]):
    for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
        if path.is_file():
            found[str(path)] = path.read_bytes()
sys.stdout.buffer.write(pickle.dumps(found))
"""

# Bound at import: a test that fakes subprocess.Popen must not catch this read.
_POPEN = subprocess.Popen


def files_under(*roots: Path) -> dict[Path, bytes]:
    """Each regular file under the roots (or each root that is a file), in rglob order."""
    command = [sys.executable, "-I", "-c", _READ, *map(str, roots)]
    with _POPEN(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        stdout, stderr = child.communicate()
    if child.returncode:
        raise subprocess.CalledProcessError(child.returncode, command, stdout, stderr)
    found: dict[str, bytes] = pickle.loads(stdout)
    return {Path(path): data for path, data in found.items()}


def read_bytes(path: Path) -> bytes:
    found = files_under(path)
    if path not in found:
        raise FileNotFoundError(path)
    return found[path]
