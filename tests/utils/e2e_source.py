"""Run isolated e2e servers on another checkout's `src`.

`THERAPY_E2E_SOURCE_TREE=<checkout>` copies that checkout's `src` under the
scratch root the container already mounts and puts the copy first on the
server's `PYTHONPATH`. Only isolated e2e servers start from it: the `therapy`
service and whatever it serves on `:8000` keep the mounted checkout.

Every interpreter of such a server records where it imported `therapy` from
(`e2e_source_witness.py`); `faults` reads those records beside the server's
live processes and names each one that did not run the selected tree.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from tests.utils import e2e_source_witness

SOURCE_ENV: Final = "THERAPY_E2E_SOURCE_TREE"
#: "1" accepts uncommitted changes under the tree's `src`; the copy's name says so.
DIRTY_ENV: Final = "THERAPY_E2E_SOURCE_ALLOW_DIRTY"
COPIES: Final = "e2e-source"
IMPORTS: Final = "source-imports"
WITNESS: Final = "source-witness"
#: What a server runs besides `src`. These come from the harness checkout, which
#: the container mounts, so a selected tree must hold them as that checkout does.
RUNTIME_INPUTS: Final = (
    "uv.lock",
    "pyproject.toml",
    "scripts",
    "deploy",
    "Dockerfile",
    "compose.yaml",
)
_COPY_HASH: Final = "src.sha256"
#: Roles (`marker_processes.primary_role`) that import the package by definition.
_REQUIRED: Final = ("server", "inference", "worker", "supervisor")
_HERE: Final = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Selection:
    """One source tree at one state, copied to `root`."""

    tree: Path
    commit: str
    dirty: tuple[str, ...]
    root: Path
    #: Paths under `tests/` that differ between this commit and the harness's own.
    tests_differ: tuple[str, ...] | None
    #: `RUNTIME_INPUTS` the tree holds differently from the harness checkout;
    #: None when the two could not be compared.
    inputs_differ: tuple[str, ...] | None

    @property
    def key(self) -> str:
        return self.root.name

    def inputs_fault(self) -> str | None:
        """Why the run would not be this tree's outside `src`; None when it would."""
        if self.inputs_differ is None:
            return (
                f"its {', '.join(RUNTIME_INPUTS)} could not be compared with the "
                "harness checkout's, which are the ones a server runs on"
            )
        if self.inputs_differ:
            return (
                "a server would run the harness checkout's "
                f"{', '.join(self.inputs_differ)}, which this tree holds differently"
            )
        return None

    def install_witness(self, data_dir: Path) -> None:
        """Put this harness's import witness where the server's launch names it."""
        witness = data_dir / WITNESS
        witness.mkdir(exist_ok=True)
        shutil.copyfile(Path(e2e_source_witness.__file__), witness / "sitecustomize.py")

    def server_env(
        self, in_container: Callable[[Path], str], data_dir: Path
    ) -> dict[str, str]:
        """What the server's launch adds so it and all it starts import the copy."""
        return {
            "PYTHONPATH": f"{in_container(data_dir / WITNESS)}:{in_container(self.root / 'src')}",
            # The copy is shared by every server run on it and is not the server's to write.
            "PYTHONDONTWRITEBYTECODE": "1",
            e2e_source_witness.IMPORTS_ENV: in_container(data_dir / IMPORTS),
        }


def _git(tree: Path, *arguments: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(tree), *arguments], capture_output=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{SOURCE_ENV}={tree}: git {arguments[0]} failed: "
            f"{result.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout


def _names(listing: bytes) -> list[str]:
    return [name.decode() for name in listing.split(b"\0") if name]


def _extract_commit(tree: Path, commit: str, into: Path) -> None:
    archive = _git(tree, "archive", "--format=tar", commit, "src")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(into, filter="data")


def _copy_working_files(tree: Path, names: Sequence[str], into: Path) -> None:
    for name in names:
        source = tree / name
        if source.is_file():
            target = into / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def _differ(harness: Path, commit: str, *paths: str) -> tuple[str, ...] | None:
    """Which of `paths` the harness's working tree holds differently from `commit`."""
    try:
        return tuple(
            _names(_git(harness, "diff", "--name-only", "-z", commit, "--", *paths))
        )
    except RuntimeError:
        return None


def _copy_hash(src: Path) -> str:
    state = hashlib.sha256()
    for path in sorted(item for item in src.rglob("*") if item.is_file()):
        state.update(
            path.relative_to(src).as_posix().encode() + b"\0" + path.read_bytes()
        )
    return state.hexdigest()


def select(
    scratch_root: Path,
    environ: Mapping[str, str] | None = None,
    harness: Path | None = None,
) -> Selection | None:
    """The tree `THERAPY_E2E_SOURCE_TREE` names, copied; None when it is unset.

    `harness` is the checkout the lane runs from, whose files outside `src` the
    container mounts.
    """
    env = os.environ if environ is None else environ
    named = env.get(SOURCE_ENV, "").strip()
    if not named:
        return None
    tree = Path(named).resolve()
    harness = _HERE if harness is None else harness
    commit = _git(tree, "rev-parse", "HEAD").decode().strip()
    dirty = tuple(_names(_git(tree, "status", "--porcelain", "-z", "--", "src")))
    if dirty and env.get(DIRTY_ENV) != "1":
        raise RuntimeError(
            f"{SOURCE_ENV}={tree} has uncommitted changes under src ({', '.join(dirty)}): "
            f"commit them, or set {DIRTY_ENV}=1 to run the tree as it stands"
        )
    key = commit[:12]
    names: list[str] = []
    if dirty:
        names = sorted(
            _names(
                _git(
                    tree,
                    "ls-files",
                    "-z",
                    "--cached",
                    "--others",
                    "--exclude-standard",
                    "src",
                )
            )
        )
        state = hashlib.sha256()
        for name in names:
            path = tree / name
            state.update(
                name.encode() + b"\0" + (path.read_bytes() if path.is_file() else b"")
            )
        key = f"{key}-dirty-{state.hexdigest()[:12]}"
    copies = scratch_root / COPIES
    root = copies / key
    if not root.is_dir():
        copies.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=copies))
        if dirty:
            _copy_working_files(tree, names, staging)
        else:
            _extract_commit(tree, commit, staging)
        (staging / _COPY_HASH).write_text(_copy_hash(staging / "src"), encoding="ascii")
        staging.chmod(0o755)
        try:
            staging.rename(root)
        except OSError:
            # Another server of this run copied the same state first.
            shutil.rmtree(staging)
    if not (root / "src" / e2e_source_witness.PACKAGE / "__init__.py").is_file():
        raise RuntimeError(
            f"{SOURCE_ENV}={tree} holds no src/{e2e_source_witness.PACKAGE} package"
        )
    try:
        copied = (root / _COPY_HASH).read_text(encoding="ascii")
    except OSError:
        copied = ""
    if copied != _copy_hash(root / "src"):
        raise RuntimeError(
            f"{root} is no longer the source that was copied there: remove it and run again"
        )
    inputs = _differ(harness, commit, *RUNTIME_INPUTS)
    ahead = _names(_git(tree, "status", "--porcelain", "-z", "--", *RUNTIME_INPUTS))
    if inputs is not None:
        inputs = tuple(sorted({*inputs, *(entry[3:] for entry in ahead)}))
    return Selection(
        tree, commit, dirty, root, _differ(harness, commit, "tests"), inputs
    )


def _required(role: str) -> bool:
    """Whether a role names the package's own process, not a helper it started."""
    return "." not in role and role.split("-")[0] in _REQUIRED


def faults(
    expected_src: str,
    inspected: Mapping[str, object],
    *,
    require_server: bool,
) -> list[str]:
    """Every way `inspected` fails to show the server ran the tree at `expected_src`.

    `inspected` is `marker_processes.source_sample`: the server's live processes
    with their roles, and every import record its processes left, dead ones
    included. `expected_src` is the copy's `src` as the container names it.
    """
    package = f"{expected_src}/{e2e_source_witness.PACKAGE}/"
    processes = cast("list[dict[str, object]]", inspected.get("processes") or [])
    records = cast("list[dict[str, object]]", inspected.get("records") or [])
    found: list[str] = []
    for record in records:
        origin = record.get("origin")
        if not isinstance(origin, str) or not origin.startswith(package):
            found.append(f"pid {record.get('pid')} imported therapy from {origin}")
    by_identity = {(record.get("pid"), record.get("starttime")) for record in records}
    roles = [str(process.get("role")) for process in processes]
    for process in processes:
        role = str(process.get("role"))
        if (
            _required(role)
            and (process.get("pid"), process.get("starttime")) not in by_identity
        ):
            found.append(
                f"{role} (pid {process.get('pid')}) left no record of where it imported therapy from"
            )
    if require_server and "server" not in roles:
        found.append("no live server process was found to vouch for")
    if not records:
        found.append("no process recorded where it imported therapy from")
    return found
