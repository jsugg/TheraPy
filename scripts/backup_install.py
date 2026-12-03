"""Reviewable installation plan and atomic release pointer for the backup reader."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import stat
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast
from uuid import uuid4


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def switch_release(current: Path, release: Path) -> None:
    if current.exists() and not current.is_symlink():
        raise ValueError("current must be a symlink")
    temporary = current.with_name(".current-" + uuid4().hex)
    try:
        temporary.symlink_to(release.resolve(), target_is_directory=True)
        os.replace(temporary, current)
        sync_directory(current.parent)
    finally:
        temporary.unlink(missing_ok=True)


READER = "therapy-backup"


@dataclass(frozen=True)
class AclChange:
    directory: str
    device: int
    inode: int
    before: str
    after: str
    allowed: bool
    effective_before: dict[str, str]
    effective_after: dict[str, str]
    mode_before: str
    mode_after: str
    displayed_mode_change: str


def acl_entries(acl: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for entry in acl.splitlines():
        if not entry:
            continue
        key, _, rights = entry.rpartition(":")
        if (
            not re.fullmatch(r"(?:default:)?(?:user|group|mask|other):[^:#\s,]*", key)
            or not re.fullmatch(r"[r-][w-][x-]", rights)
            or key in entries
        ):
            raise ValueError("unsupported source ACL entry")
        entries[key] = rights
    if not {"user:", "group:", "other:"} <= entries.keys():
        raise ValueError("incomplete source ACL")
    return entries


def effective_acl(entries: dict[str, str]) -> dict[str, str]:
    effective: dict[str, str] = {}
    for key, rights in entries.items():
        scope = "default:" if key.startswith("default:") else ""
        subject = key.removeprefix(scope)
        if subject == "mask:":
            continue
        if subject.startswith("group:") or (
            subject.startswith("user:") and subject != "user:"
        ):
            mask = entries.get(scope + "mask:", "rwx")
            rights = "".join(
                right if right == limit else "-"
                for right, limit in zip(rights, mask, strict=True)
            )
        effective[key] = rights
    return effective


def displayed_mode(entries: dict[str, str], original_mode: int) -> int:
    rights = (
        entries["user:"] + entries.get("mask:", entries["group:"]) + entries["other:"]
    )
    permissions = sum(
        1 << bit for bit, right in enumerate(reversed(rights)) if right != "-"
    )
    return (original_mode & 0o7000) | permissions


def proposed_acl(before: str) -> tuple[str, bool]:
    original = acl_entries(before)
    reader = "user:" + READER
    entries = dict(original)
    entries[reader] = "--x"
    mask = entries.get("mask:", entries["group:"])
    entries["mask:"] = mask[:2] + "x"
    effective_before, effective_after = effective_acl(original), effective_acl(entries)
    allowed = all(
        effective_after.get(key) == rights for key, rights in effective_before.items()
    )
    allowed = allowed and (
        effective_after.keys() - effective_before.keys() <= {reader}
        and effective_after[reader] == "--x"
    )
    # Preserve the default ACL, if any. Put the new access entries before it.
    after = "".join(
        f"{key}:{entries[key]}\n"
        for key in (
            *[key for key in entries if not key.startswith("default:")],
            *[key for key in entries if key.startswith("default:")],
        )
    )
    return after, allowed


def read_source_acl(descriptor: int) -> str:
    return subprocess.check_output(
        [
            "getfacl",
            "--absolute-names",
            "--omit-header",
            "--no-effective",
            "--",
            f"/proc/self/fd/{descriptor}",
        ],
        pass_fds=(descriptor,),
        text=True,
        timeout=10,
    )


def preview_source_acl(directory: Path) -> AclChange:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        metadata = os.fstat(descriptor)
        before = read_source_acl(descriptor)
        after, allowed = proposed_acl(before)
        old_entries, new_entries = acl_entries(before), acl_entries(after)
        effective_before, effective_after = (
            effective_acl(old_entries),
            effective_acl(new_entries),
        )
        original_mode = stat.S_IMODE(metadata.st_mode)
        if displayed_mode(old_entries, original_mode) != original_mode:
            raise ValueError("source mode and ACL changed during preview")
        mode_before = f"{original_mode:04o}"
        mode_after = f"{displayed_mode(new_entries, original_mode):04o}"
        old_group, new_group = effective_before["group:"], effective_after["group:"]
        group_change = (
            f"group effective unchanged: {old_group}"
            if old_group == new_group
            else f"group effective {old_group} → {new_group}"
        )
        return AclChange(
            str(directory),
            metadata.st_dev,
            metadata.st_ino,
            before,
            after,
            allowed,
            effective_before,
            effective_after,
            mode_before,
            mode_after,
            f"{mode_before} → {mode_after}, {group_change}",
        )
    finally:
        os.close(descriptor)


def change_source_acl(change: AclChange, *, undo: bool) -> None:
    after, allowed = proposed_acl(change.before)
    if not allowed or acl_entries(after) != acl_entries(change.after):
        raise ValueError("unapproved source ACL changes")
    mode_before, mode_after = int(change.mode_before, 8), int(change.mode_after, 8)
    if (
        not 0 <= mode_before <= 0o7777
        or displayed_mode(acl_entries(change.before), mode_before) != mode_before
        or displayed_mode(acl_entries(after), mode_before) != mode_after
    ):
        raise ValueError("unapproved source mode changes")
    directory = Path(change.directory)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        metadata = os.fstat(descriptor)
        if (metadata.st_dev, metadata.st_ino) != (change.device, change.inode):
            raise ValueError("source directory inode changed")
        expected, desired = (
            (change.after, change.before) if undo else (change.before, change.after)
        )
        expected_mode, desired_mode = (
            (mode_after, mode_before) if undo else (mode_before, mode_after)
        )
        if acl_entries(read_source_acl(descriptor)) != acl_entries(expected):
            raise ValueError("source ACL changed since the recorded preview")
        if stat.S_IMODE(os.fstat(descriptor).st_mode) != expected_mode:
            raise ValueError("source mode changed since the recorded preview")
        subprocess.run(
            [
                "setfacl",
                "--no-mask",
                "--set-file=-",
                "--",
                f"/proc/self/fd/{descriptor}",
            ],
            pass_fds=(descriptor,),
            input=desired,
            text=True,
            timeout=10,
            check=True,
        )
        if (
            acl_entries(read_source_acl(descriptor)) != acl_entries(desired)
            or stat.S_IMODE(os.fstat(descriptor).st_mode) != desired_mode
        ):
            raise ValueError(
                "source ACL or mode after write differs from the approved plan"
            )
    finally:
        os.close(descriptor)


def preview_timers(witness: Path) -> int:
    try:
        raw: object = json.loads(witness.read_text())
        if not isinstance(raw, dict):
            raise ValueError("expected the owner's witness record")
        record = cast(dict[str, object], raw)
        restored = record.get("first_real_drill")
        drill = cast(dict[str, object], restored) if isinstance(restored, dict) else {}
        run_id = drill.get("run_id")
        if (
            record.get("ssh_pilot") is not True
            or record.get("phone_alert") is not True
            or drill.get("ok") is not True
            or not isinstance(run_id, str)
            or not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{32}", run_id)
        ):
            raise ValueError(
                "record the witnessed SSH pilot, phone alert and first successful real drill"
            )
    except (OSError, ValueError) as error:
        print(f"Timer preview refused: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "timers_enabled": False,
                "owner_confirmation_required": True,
                "first_real_drill_run_id": run_id,
                "schedule_utc": {
                    "therapy-nightly-backup.timer": "03:30",
                    "therapy-backup-freshness.timer": "04:30",
                },
                "enable_command": [
                    "systemctl",
                    "enable",
                    "--now",
                    "therapy-nightly-backup.timer",
                    "therapy-backup-freshness.timer",
                ],
                "instruction": "Stop here and obtain separate owner approval to enable these timers.",
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--volume-parent", type=Path)
    parser.add_argument("--destination-ip")
    acl_action = parser.add_mutually_exclusive_group()
    acl_action.add_argument("--apply-acl", type=Path)
    acl_action.add_argument("--undo-acl", type=Path)
    acl_action.add_argument("--preview-timers", type=Path)
    parser.add_argument("--owner-confirmed", action="store_true")
    parser.add_argument("--canary-version")
    args = parser.parse_args()
    if args.preview_timers is not None:
        return preview_timers(args.preview_timers)
    if approved := args.apply_acl or args.undo_acl:
        if not args.owner_confirmed:
            parser.error("confirm the owner approved this exact ACL ledger")
        try:
            entry = json.loads(approved.read_text())["source_ACL_changes"][0]
            change_source_acl(AclChange(**entry), undo=args.undo_acl is not None)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as error:
            print(f"Source ACL refused: {error}", file=sys.stderr)
            return 1
        return 0
    if (
        args.release is None
        or args.volume_parent is None
        or args.destination_ip is None
    ):
        parser.error("preview requires --release, --volume-parent and --destination-ip")
    address = ipaddress.ip_address(args.destination_ip)
    tailnet = ipaddress.ip_network(
        "100.64.0.0/10" if address.version == 4 else "fd7a:115c:a1e0::/48"
    )
    if address not in tailnet:
        parser.error("the destination must use a verified tailnet IP")
    if not args.volume_parent.is_absolute() or args.release.parent != Path(
        "/opt/therapy-backup/releases"
    ):
        parser.error("use absolute source and reviewed release paths")
    canary_version = args.canary_version or args.release.name
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", canary_version):
        parser.error("invalid canary version")
    canary_directory = "/var/lib/therapy-backup/canary-" + canary_version
    units = (
        "therapy-nightly-backup.service",
        "therapy-nightly-backup.timer",
        "therapy-backup-freshness.service",
        "therapy-backup-freshness.timer",
        "therapy-backup-alert.service",
        "therapy-backup-drill.socket",
        "therapy-backup-drill@.service",
        "therapy-nightly-backup.service.d/10-site.conf",
        "therapy-backup-drill@.service.d/10-run.conf",
    )
    config = (
        "recipient.txt",
        "recipient-proof.json",
        "producer.key",
        "producer.pub",
        "upload",
        "upload.pub",
        "check-upload",
        "known_hosts",
    )
    try:
        source_acl = preview_source_acl(args.volume_parent / "_data")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Cannot read source ACL: {error}", file=sys.stderr)
        return 1
    plan = {
        "account_command": [
            "useradd",
            "--system",
            "--user-group",
            "--no-create-home",
            "--home-dir",
            "/nonexistent",
            "--shell",
            "/usr/sbin/nologin",
            "therapy-backup",
        ],
        "root_owned_paths": [
            str(args.release),
            "/opt/therapy-backup/current",
            "/opt/therapy-backup/python",
            "/etc/therapy-backup",
            "/var/lib/therapy-backup/jail",
            canary_directory,
            canary_directory + "/canary.age",
            canary_directory + "/challenge.json",
            "/etc/therapy-backup/source-acl.json",
            *("/etc/therapy-backup/" + name for name in config),
            *("/etc/systemd/system/" + name for name in units),
        ],
        "read_only_source_bind": str(args.volume_parent) + " -> /source",
        "source_ACL_changes": [asdict(source_acl)],
        "capabilities": ["CAP_DAC_READ_SEARCH, producer only, inside RootDirectory"],
        "network_allow": str(address) + "/" + str(address.max_prefixlen),
        "private_tmpfs": "/run/therapy-backup, noswap, 512 MiB, owned by reader",
        "live_data_writes": [],
        "timers_enabled": False,
        "timer_enable_requires_separate_owner_confirmation": True,
        "instruction": "Preview only. Close the independent review and obtain owner confirmation before applying the reviewed runbook.",
    }
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    if not source_acl.allowed:
        print(
            "Source ACL refused: an existing effective permission would change or the reader would gain rights beyond search.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
