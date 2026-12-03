from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts import backup_install


def test_acl_preview_refuses_widening_and_prints_exact_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "_data"
    source.mkdir(mode=0o700)
    original = "user::rwx\nuser:1234:rwx\ngroup::---\nmask::---\nother::---\n"
    tool = tmp_path / "getfacl"
    tool.write_text(f"#!{sys.executable}\nprint({original!r}, end='')\n")
    tool.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backup_install.py",
            "--release",
            "/opt/therapy-backup/releases/reviewed",
            "--volume-parent",
            str(tmp_path),
            "--destination-ip",
            "100.64.0.2",
        ],
    )
    before = source.stat()
    assert backup_install.main() == 1
    change = json.loads(capsys.readouterr().out)["source_ACL_changes"][0]
    assert change["before"] == original
    assert "user:therapy-backup:--x\n" in change["after"]
    assert "mask::--x\n" in change["after"]
    assert "user:1234:rwx\n" in change["after"]
    assert source.stat().st_ctime_ns == before.st_ctime_ns


def test_acl_uses_unchanged_mask_and_refuses_drift_before_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = (
        "user::rwx\nuser:1234:rwx\ngroup::---\nmask::--x\nother::---\n"
        "default:user::rwx\ndefault:group::---\ndefault:other::---\n"
    )
    acl = before
    tmp_path.chmod(0o710)

    def read_acl(_descriptor: int) -> str:
        return acl

    def set_acl(argv: list[str], *, input: str, **_options: object) -> None:
        nonlocal acl
        assert "--no-mask" in argv
        acl = input

    monkeypatch.setattr(backup_install, "read_source_acl", read_acl)
    monkeypatch.setattr(backup_install.subprocess, "run", set_acl)
    change = backup_install.preview_source_acl(tmp_path)
    assert change.allowed
    backup_install.change_source_acl(change, undo=False)
    assert acl == change.after
    assert backup_install.acl_entries(acl)["mask:"] == "--x"
    assert backup_install.acl_entries(acl)["default:other:"] == "---"
    unrelated_change = acl.replace("user:1234:rwx", "user:1234:rw-")
    acl = unrelated_change
    with pytest.raises(ValueError, match="ACL changed"):
        backup_install.change_source_acl(change, undo=True)
    assert acl == unrelated_change
    acl = change.after
    backup_install.change_source_acl(change, undo=True)
    assert acl == before


@pytest.mark.parametrize(
    ("old_mode", "new_mode", "group_rights", "masked_user"),
    [
        (0o700, 0o710, "---", False),
        (0o750, 0o750, "r-x", False),
        (0o700, 0o710, "---", True),
    ],
    ids=["plain-0700", "plain-0750", "masked-user-would-gain-search"],
)
def test_real_acl_preserves_effective_rights_and_exactly_undoes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    old_mode: int,
    new_mode: int,
    group_rights: str,
    masked_user: bool,
) -> None:
    import shutil
    import stat
    import subprocess

    if not shutil.which("getfacl") or not shutil.which("setfacl"):
        pytest.skip("getfacl and setfacl are required for the kernel ACL round trip")

    source = tmp_path / "_data"
    source.mkdir()
    source.chmod(old_mode)
    if masked_user:
        subprocess.run(
            ["setfacl", "--no-mask", "-m", "u:daemon:rwx,m::---", "--", str(source)],
            check=True,
        )

    def read_acl() -> str:
        return subprocess.check_output(
            ["getfacl", "-cEp", "--", str(source)],
            text=True,
        )

    before = read_acl()
    monkeypatch.setattr(backup_install, "READER", "nobody")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backup_install.py",
            "--release",
            "/opt/therapy-backup/releases/reviewed",
            "--volume-parent",
            str(tmp_path),
            "--destination-ip",
            "100.64.0.2",
        ],
    )
    assert backup_install.main() == int(masked_user)
    plan = json.loads(capsys.readouterr().out)["source_ACL_changes"][0]
    old_effective = {"user:": "rwx", "group:": group_rights, "other:": "---"}
    new_effective = {**old_effective, "user:nobody": "--x"}
    if masked_user:
        old_effective["user:daemon"] = "---"
        new_effective["user:daemon"] = "--x"
    assert plan["effective_before"] == old_effective
    assert plan["effective_after"] == new_effective
    assert (
        f"{old_mode:04o} → {new_mode:04o}, group effective unchanged: {group_rights}"
        == plan["displayed_mode_change"]
    )
    assert read_acl() == before

    change = backup_install.AclChange(**plan)
    if masked_user:
        for undo in (False, True):
            with pytest.raises(ValueError, match="unapproved"):
                backup_install.change_source_acl(change, undo=undo)
    else:
        source.chmod(old_mode | stat.S_ISVTX)
        with pytest.raises(ValueError, match="source mode changed"):
            backup_install.change_source_acl(change, undo=False)
        assert stat.S_IMODE(source.stat().st_mode) == (old_mode | stat.S_ISVTX)
        source.chmod(old_mode)

        subprocess.run(
            ["setfacl", "-m", "u:daemon:---", "--", str(source)],
            check=True,
        )
        drifted = read_acl()
        with pytest.raises(ValueError, match="source ACL changed"):
            backup_install.change_source_acl(change, undo=False)
        assert read_acl() == drifted
        subprocess.run(["setfacl", "-b", "--", str(source)], check=True)
        assert read_acl() == before

        backup_install.change_source_acl(change, undo=False)
        assert stat.S_IMODE(source.stat().st_mode) == new_mode
        assert backup_install.acl_entries(read_acl()) == backup_install.acl_entries(
            plan["after"]
        )
        backup_install.change_source_acl(change, undo=True)
        assert "mask::" not in read_acl()
    assert read_acl() == before
    assert stat.S_IMODE(source.stat().st_mode) == old_mode


@pytest.mark.parametrize("group_entry", ["group:", "group:nogroup"])
def test_acl_search_mask_must_not_widen_any_group(group_entry: str) -> None:
    entries = {"user:": "rwx", "group:": "---", "mask:": "---", "other:": "---"}
    entries[group_entry] = "--x"
    before = "".join(f"{key}:{rights}\n" for key, rights in entries.items())
    after, allowed = backup_install.proposed_acl(before)
    assert backup_install.effective_acl(entries)[group_entry] == "---"
    assert (
        backup_install.effective_acl(backup_install.acl_entries(after))[group_entry]
        == "--x"
    )
    assert not allowed
