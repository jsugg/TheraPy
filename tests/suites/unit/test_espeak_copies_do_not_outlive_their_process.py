"""A process's espeak library copies do not outlive it for good.

phonemizer copies `libespeak-ng` into a fresh temp directory for every wrapper it
builds and removes the copy only at interpreter shutdown. Our processes end by
`os._exit` or a signal, so each left its copies behind: about five thousand
directories in eight days of test runs (VERIFICATION, 2026-11-19 "NEW DEFECT").

Real phonemizer, real espeak, real processes; each child's temp directory is this
test's own (`TMPDIR`), so what is counted is only what the children left.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

_CHILD: Final = """
import json, os, sys, tempfile
from kokoro_onnx.tokenizer import Tokenizer
from therapy.speech import espeak_copies

tokenizer = Tokenizer()
said = [espeak_copies.phonemize(tokenizer, "Hello there.", "en-us") for _ in range(2)]
print(json.dumps({"said": said, "tempdir": tempfile.gettempdir()}), flush=True)
if sys.argv[1] == "waits":
    sys.stdin.readline()
if sys.argv[1] == "orderly":
    sys.exit(0)
os._exit(0)
"""


def _copies(temp: Path) -> list[str]:
    return sorted(
        str(path.relative_to(temp))
        for path in temp.rglob("libespeak-ng*")
        if path.is_file()
    )


def _speak(temp: Path, ending: str) -> subprocess.Popen[str]:
    """A fresh process that phonemizes twice, has said so, and ends as `ending`."""
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD, ending],
        env={**os.environ, "TMPDIR": str(temp)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout is not None
    spoken = json.loads(child.stdout.readline())
    assert spoken["said"][0], spoken
    assert spoken["said"][0] == spoken["said"][1], spoken
    assert Path(spoken["tempdir"]).resolve() == temp.resolve(), spoken
    return child


def _ended(child: subprocess.Popen[str]) -> None:
    assert child.wait(timeout=60) == 0


def test_processes_that_end_abruptly_do_not_pile_up_library_copies(
    tmp_path: Path,
) -> None:
    """Window: four processes in turn, each phonemizing through the app's entry
    point; three end by `os._exit` (as a wedged service and a worker do), the last
    in order. The copies under their temp directory are counted after each.

    Reddening values: the count growing with each abrupt process (at e481663: 2,
    4, 6, each process leaving both of its own for good), or anything left after
    the orderly one. Positive witness: each process did phonemize, and an abrupt
    one does leave copies for its successor to remove (the count is never 0 before
    the orderly process). Mutation: no sweep of abandoned directories.
    """
    left: list[int] = []
    for _ in range(3):
        _ended(_speak(tmp_path, "abrupt"))
        left.append(len(_copies(tmp_path)))
    _ended(_speak(tmp_path, "orderly"))
    after_an_orderly_exit = _copies(tmp_path)
    remaining = sorted(
        path.name for path in tmp_path.iterdir() if path.name != "therapy-espeak"
    )
    owned = sorted(path.name for path in (tmp_path / "therapy-espeak").iterdir())
    print(
        f"[espeak-copies] left_after_each_abrupt_process={left} "
        f"after_an_orderly_exit={after_an_orderly_exit} strays={remaining} owned={owned}"
    )

    assert left[0] > 0, "an abrupt process left nothing: the stimulus leaks no copy"
    assert left == [left[0]] * 3, f"abandoned copies pile up: {left}"
    assert after_an_orderly_exit == [], after_an_orderly_exit
    assert owned == [], f"an orderly exit left its claim behind: {owned}"
    assert not [name for name in remaining if name.startswith("tmp")], remaining


def test_a_starting_process_leaves_a_living_ones_copies_alone(tmp_path: Path) -> None:
    """The sweep removes only what nobody owns: a second process starting while the
    first still speaks must not pull its library out from under it.

    Order by pipes, no sleeps: the first has phonemized and waits; the second
    phonemizes (sweeping) and ends; the first's copies are counted, then it is let
    go. Reddening value: fewer copies under the first's directory after the second
    ran than before it.
    """
    first = _speak(tmp_path, "waits")
    try:
        before = _copies(tmp_path)
        _ended(_speak(tmp_path, "abrupt"))
        after = _copies(tmp_path)
    finally:
        assert first.stdin is not None
        first.stdin.write("go\n")
        first.stdin.close()
    _ended(first)

    assert before, "the living process holds no copy: nothing was at stake"
    assert set(before) <= set(after), (before, after)


def test_the_synthesizer_phonemizes_only_through_the_owned_copies() -> None:
    """All three of the pipeline's phonemize calls go through `espeak_copies.phonemize`.

    Reddening value: a `.tokenizer.phonemize(` call left in the pipeline (at
    e481663: two; after speculative RAM PCM synthesis: three), whose wrapper
    would copy the library into the shared temp dir.
    """
    source = (
        Path(__file__).resolve().parents[3]
        / "src/therapy/integrations/pipecat/pipeline.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    direct = [
        call.lineno
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "phonemize"
        and not (
            isinstance(call.func.value, ast.Name)
            and call.func.value.id == "espeak_copies"
        )
    ]
    owned = [
        call.lineno
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "phonemize"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "espeak_copies"
    ]
    assert direct == [], f"pipeline.py phonemizes around the owned copies at {direct}"
    assert len(owned) == 3, owned


_EARLIER_FINALIZER_CHILD: Final = """
import json, sys, tempfile, weakref

class Unrelated:
    pass

unrelated = Unrelated()
# Anything of the app's that used `weakref.finalize` first: its one `atexit`
# dispatcher is registered here, ahead of everything `espeak_copies` does.
weakref.finalize(unrelated, lambda: None)

from kokoro_onnx.tokenizer import Tokenizer
from therapy.speech import espeak_copies

said = espeak_copies.phonemize(Tokenizer(), "Hello there.", "en-us")
print(json.dumps({"said": said}), flush=True)
sys.exit(0)
"""


def test_an_orderly_exit_removes_its_directory_after_the_copies_inside_it(
    tmp_path: Path,
) -> None:
    """Addendum 3 item 12a: the cleanup must not depend on who used `atexit` first.

    Window: one process that made an unrelated `weakref.finalize` before it ever
    phonemized, from its first phonemize to its orderly exit. Reddening values:
    anything on stderr at shutdown (before this: phonemizer's own finalizer, run
    after ours, `FileNotFoundError` on its copy's directory), or anything left.
    Mutation: the directory is removed from `atexit` again.
    """
    done = subprocess.run(
        [sys.executable, "-c", _EARLIER_FINALIZER_CHILD],
        env={**os.environ, "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert json.loads(done.stdout.splitlines()[-1])["said"], done.stdout
    assert done.returncode == 0, done.stderr
    assert "Error" not in done.stderr, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    assert _copies(tmp_path) == []
    assert sorted(path.name for path in (tmp_path / "therapy-espeak").iterdir()) == []


def test_a_claim_whose_directory_cannot_be_made_leaks_no_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Addendum 3 item 12b: a failed claim gives everything back, every time.

    Twenty claims, each under a name whose directory exists already (a real
    `FileExistsError` from `mkdir`). Reddening values: this process's open
    descriptors growing (before this: one per failure, the locked file left open),
    or a lock file left beside the directories.
    """
    from therapy.speech import espeak_copies

    names = [f"{index:032x}" for index in range(20)]
    for name in names:
        (tmp_path / name).mkdir()
    pending = iter(names)

    class _Named:
        def __init__(self) -> None:
            self.hex = next(pending)

    monkeypatch.setattr(espeak_copies.uuid, "uuid4", _Named)
    before = len(os.listdir("/dev/fd"))
    for _ in names:
        with pytest.raises(FileExistsError):
            espeak_copies._claim(tmp_path)  # pyright: ignore[reportPrivateUsage]
    after = len(os.listdir("/dev/fd"))

    assert after == before, (
        f"{after - before} descriptors left open by 20 failed claims"
    )
    assert sorted(path.name for path in tmp_path.iterdir()) == names


_FORKING_CHILD: Final = """
import json, os, sys, tempfile
from pathlib import Path
from therapy.speech import espeak_copies


class Copies:
    # Stands in for the tokenizer: one temp directory per call, as a wrapper makes.
    def phonemize(self, text, language):
        made = Path(tempfile.mkdtemp())
        (made / "libespeak-ng.so").write_text(language)
        return str(made)


parents = Path(espeak_copies.phonemize(Copies(), "x", "en-us"))
pid = os.fork()
if pid == 0:
    childs = Path(espeak_copies.phonemize(Copies(), "x", "fr-fr"))
    print(json.dumps({"childs_dir": str(childs.parent)}), flush=True)
    sys.exit(0)  # orderly: every inherited finalizer runs in the child too
os.waitpid(pid, 0)
print(json.dumps({
    "parents_dir": str(parents.parent),
    "parents_copy_survives_the_child": (parents / "libespeak-ng.so").is_file(),
    "parents_lock_survives_the_child": parents.parent.with_name(parents.parent.name + ".lock").is_file(),
}), flush=True)
sys.exit(0)
"""


def test_a_forked_child_leaves_its_parents_directory_alone(tmp_path: Path) -> None:
    """Addendum 3 item 12c: a fork inherits the names and the exit hook, not the claim.

    Window: a parent that has phonemized forks; the child phonemizes another
    language and exits in order; the parent then looks, and exits in order.
    Reddening values: the child's copies in the parent's directory, or the
    parent's directory, copy or lock gone when the child has exited (before this:
    the child's inherited cleanup removed them). Mutation: no owner check.
    """
    done = subprocess.run(
        [sys.executable, "-c", _FORKING_CHILD],
        env={**os.environ, "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    child, parent = (json.loads(line) for line in done.stdout.splitlines()[-2:])
    assert child["childs_dir"] != parent["parents_dir"], (child, parent)
    assert parent["parents_copy_survives_the_child"], parent
    assert parent["parents_lock_survives_the_child"], parent
