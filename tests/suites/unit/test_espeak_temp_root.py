from __future__ import annotations

import os
import tempfile
import time
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from therapy.speech import espeak_copies as copies

# pyright: reportPrivateUsage=false


@pytest.fixture(autouse=True)
def isolated_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(copies, "_own", None)
    monkeypatch.setattr(copies, "_owner_pid", None)
    monkeypatch.setattr(copies, "_claim_fd", None)
    monkeypatch.setattr(copies, "_built", set[str]())
    monkeypatch.setattr(copies, "_claims", [])
    monkeypatch.setattr(copies, "_retry_after", 0.0, raising=False)
    monkeypatch.setattr(copies, "_retry_pid", None, raising=False)
    finalizers: list[weakref.finalize[..., object]] = []
    finalize = weakref.finalize

    def track(
        obj: object, func: Callable[..., object], *args: object, **kwargs: object
    ) -> weakref.finalize[..., object]:
        result = finalize(obj, func, *args, **kwargs)
        finalizers.append(result)
        return result

    monkeypatch.setattr(copies.weakref, "finalize", track)
    yield
    for finalizer in finalizers:
        finalizer()


class CopyingTokenizer:
    def __init__(self) -> None:
        self.directories: list[Path] = []

    def phonemize(self, text: str, language: str) -> str:
        self.directories.append(Path(tempfile.mkdtemp()))
        return f"{language}:{text}"


@pytest.mark.parametrize("unsafe", ["symlink", "foreign-owner", "writable", "readable"])
def test_an_untrusted_root_is_not_swept_or_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unsafe: str
) -> None:
    root = tmp_path / copies.ROOT_NAME
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    if unsafe == "symlink":
        root.symlink_to(target, target_is_directory=True)
    else:
        root.mkdir(mode=0o700)
    (root / "abandoned").mkdir()
    sentinel = root / "abandoned" / "library"
    sentinel.write_text("keep")
    (root / "abandoned.lock").touch()
    if unsafe == "foreign-owner":
        monkeypatch.setattr(copies.os, "geteuid", lambda: os.stat(root).st_uid + 1)
    elif unsafe == "writable":
        root.chmod(0o722)
    elif unsafe == "readable":
        root.chmod(0o744)
    tokenizer = CopyingTokenizer()

    assert copies.phonemize(tokenizer, "Hello", "en-us") == "en-us:Hello"

    assert sentinel.is_file(), "the untrusted root was swept"
    assert tokenizer.directories[0].parent == tmp_path


def test_a_private_owned_root_holds_new_copies(tmp_path: Path) -> None:
    tokenizer = CopyingTokenizer()
    assert copies.phonemize(tokenizer, "Hello", "en-us") == "en-us:Hello"
    own = tokenizer.directories[0].parent
    assert own.parent == tmp_path / copies.ROOT_NAME
    assert own.stat().st_uid == os.geteuid()
    assert (own.parent.stat().st_mode & 0o777) == 0o700


def test_failed_claims_retry_and_log_only_after_a_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = [100.0]
    monkeypatch.setattr(copies, "time", time, raising=False)
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    root = tmp_path / copies.ROOT_NAME
    root.write_text("cannot be a directory")
    tokenizer = CopyingTokenizer()
    attempts: list[Path] = []
    mkdir = Path.mkdir

    def count_mkdir(
        path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        if path == root:
            attempts.append(path)
        mkdir(path, mode, parents, exist_ok)

    monkeypatch.setattr(Path, "mkdir", count_mkdir)
    for _ in range(5):
        assert copies.phonemize(tokenizer, "Hello", "en-us") == "en-us:Hello"
    assert len(attempts) == 1
    assert len(caplog.records) == 1
    root.unlink()
    clock[0] += 59.0
    copies.phonemize(tokenizer, "Hello", "en-us")
    assert not root.exists()
    clock[0] += 1.0
    copies.phonemize(tokenizer, "Hello", "en-us")
    assert len(attempts) == 2
    assert tokenizer.directories[-1].parent.parent == root


def test_a_child_does_not_inherit_the_parents_failure_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / copies.ROOT_NAME
    root.write_text("blocked")
    tokenizer = CopyingTokenizer()
    copies.phonemize(tokenizer, "Hello", "en-us")
    root.unlink()
    parent = os.getpid()
    monkeypatch.setattr(copies.os, "getpid", lambda: parent + 1)
    copies.phonemize(tokenizer, "Hello", "en-us")
    assert tokenizer.directories[-1].parent.parent == root


@pytest.mark.parametrize("nested", [False, True])
def test_a_nonsticky_shared_ancestor_is_refused_before_sweeping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o777)
    shared.chmod(0o777)
    parent = shared / "private" if nested else shared
    if nested:
        parent.mkdir(mode=0o700)
    monkeypatch.setattr(tempfile, "tempdir", str(parent))
    root = parent / copies.ROOT_NAME
    root.mkdir(mode=0o700)
    (root / "abandoned").mkdir()
    sentinel = root / "abandoned" / "library"
    sentinel.write_text("keep")
    (root / "abandoned.lock").touch()
    tokenizer = CopyingTokenizer()

    assert copies.phonemize(tokenizer, "Hello", "en-us") == "en-us:Hello"
    assert sentinel.is_file(), "swept a root under a replaceable ancestor"
    assert tokenizer.directories[-1].parent == parent


@pytest.mark.parametrize("mode", [0o700, 0o1777])
def test_a_private_or_sticky_owned_parent_can_hold_managed_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    parent = tmp_path / "trusted"
    parent.mkdir()
    parent.chmod(mode)
    monkeypatch.setattr(tempfile, "tempdir", str(parent))
    tokenizer = CopyingTokenizer()
    copies.phonemize(tokenizer, "Hello", "en-us")
    assert tokenizer.directories[-1].parent.parent == parent / copies.ROOT_NAME


def test_a_cached_claim_is_not_reused_under_a_newly_shared_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "parent"
    parent.mkdir(mode=0o700)
    monkeypatch.setattr(tempfile, "tempdir", str(parent))
    tokenizer = CopyingTokenizer()
    copies.phonemize(tokenizer, "Hello", "en-us")
    parent.chmod(0o777)
    copies.phonemize(tokenizer, "Hola", "es")
    assert tokenizer.directories[-1].parent == parent


def test_cleanup_refuses_a_replaceable_path_but_releases_its_descriptor(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "parent"
    parent.mkdir(mode=0o700)
    root = parent / copies.ROOT_NAME
    root.mkdir(mode=0o700)
    fd, own = copies._claim(root)
    sentinel = own / "library"
    sentinel.write_text("keep")
    parent.chmod(0o777)
    copies._leave(fd, own, os.getpid())
    assert sentinel.is_file(), "cleanup traversed a replaceable ancestor"
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(fd)
