"""The pre-commit hook type-checks the Python files a commit stages."""

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.meta

HOOKS = Path(__file__).resolve().parents[3] / ".githooks"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _repo(tmp_path: Path, *, types_pass: bool) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    shutil.copytree(HOOKS, repo / ".githooks")
    tools = repo / ".venv" / "bin"
    tools.mkdir(parents=True)
    seen = tmp_path / "type-checked"
    (tools / "python").write_text("#!/bin/sh\n")
    (tools / "ruff").write_text("#!/bin/sh\nexit 0\n")
    (tools / "pyright").write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" > "{seen}"\nexit {0 if types_pass else 1}\n'
    )
    for tool in tools.iterdir():
        tool.chmod(0o755)
    return repo, seen


def _commit_hook(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["sh", ".githooks/pre-commit"], cwd=repo, capture_output=True, text=True, check=False
    )


def test_a_type_error_in_a_staged_file_stops_the_commit(tmp_path: Path) -> None:
    repo, seen = _repo(tmp_path, types_pass=False)
    (repo / "changed.py").write_text("x: int = 'one'\n")
    (repo / "untouched.py").write_text("y = 1\n")
    _git(repo, "add", "changed.py")
    result = _commit_hook(repo)
    assert result.returncode != 0, result.stderr
    checked = seen.read_text().splitlines()
    assert "changed.py" in checked
    assert "untouched.py" not in checked


def test_staged_files_that_type_check_are_committed(tmp_path: Path) -> None:
    repo, seen = _repo(tmp_path, types_pass=True)
    (repo / "changed.py").write_text("x: int = 1\n")
    _git(repo, "add", "changed.py")
    result = _commit_hook(repo)
    assert result.returncode == 0, result.stderr
    assert "changed.py" in seen.read_text().splitlines()


def test_a_commit_without_python_runs_no_type_check(tmp_path: Path) -> None:
    repo, seen = _repo(tmp_path, types_pass=False)
    (repo / "notes.md").write_text("words\n")
    _git(repo, "add", "notes.md")
    result = _commit_hook(repo)
    assert result.returncode == 0, result.stderr
    assert not seen.exists()
