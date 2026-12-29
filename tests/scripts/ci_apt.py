"""Keep a CI job from stalling on one Ubuntu mirror, and read the pinned Playwright version."""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import cast

APT_RESILIENCE_CONF = (
    'Acquire::Retries "3";\n'
    'Acquire::http::Timeout "20";\n'
    'Acquire::https::Timeout "20";\n'
    'Acquire::ForceIPv4 "true";\n'
    'DPkg::Lock::Timeout "30";\n'
)
FALLBACK_MIRRORS = (
    "https://mirrors.edge.kernel.org/ubuntu/",
    "http://archive.ubuntu.com/ubuntu/",
)
HOSTED_MIRRORS = (
    "http://azure.archive.ubuntu.com/ubuntu",
    "https://azure.archive.ubuntu.com/ubuntu",
)
TIMEOUT_EXIT_CODE = 124

APT_CONF_PATH = Path("/etc/apt/apt.conf.d/99-ci-resilience")
APT_MIRRORS_FILE = Path("/etc/apt/apt-mirrors.txt")
APT_SOURCES_FILE = Path("/etc/apt/sources.list")
APT_SOURCES_DIR = Path("/etc/apt/sources.list.d")


def read_playwright_version(lockfile: Path) -> str:
    """Return the version of the `playwright` package pinned in a uv lockfile."""
    data = tomllib.loads(lockfile.read_text(encoding="utf-8"))
    packages = cast(object, data.get("package"))
    if isinstance(packages, list):
        for package in cast(list[object], packages):
            if not isinstance(package, dict):
                continue
            entry = cast(dict[str, object], package)
            version = entry.get("version")
            if entry.get("name") == "playwright" and isinstance(version, str) and version:
                return version
    raise ValueError(f"{lockfile}: no pinned playwright package")


def _write_text(path: Path, text: str) -> None:
    if os.access(path if path.exists() else path.parent, os.W_OK):
        path.write_text(text, encoding="utf-8")
        return
    subprocess.run(
        ["sudo", "tee", str(path)], input=text, text=True, stdout=subprocess.DEVNULL, check=True,
    )


def _archive_pattern() -> re.Pattern[str]:
    urls = (*HOSTED_MIRRORS, *(mirror.rstrip("/") for mirror in FALLBACK_MIRRORS))
    return re.compile("(?:" + "|".join(re.escape(url) for url in urls) + r")/?(?![\w.-])")


def rewrite_ubuntu_mirrors(
    target_mirror: str, *, mirrors_file: Path, sources_file: Path, sources_dir: Path,
) -> list[Path]:
    """Point every Ubuntu archive entry at `target_mirror`; return the files that changed."""
    pattern = _archive_pattern()
    replacement = target_mirror.rstrip("/") + "/"
    candidates = [mirrors_file, sources_file]
    if sources_dir.is_dir():
        candidates += sorted((*sources_dir.glob("*.sources"), *sources_dir.glob("*.list")))
    changed: list[Path] = []
    for path in candidates:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        rewritten = pattern.sub(lambda _: replacement, text)
        if rewritten != text:
            _write_text(path, rewritten)
            changed.append(path)
    return changed


def write_apt_resilience_conf(path: Path = APT_CONF_PATH) -> None:
    _write_text(path, APT_RESILIENCE_CONF)


def recover_apt() -> None:
    """Stop stray apt/dpkg processes, drop partial files, and finish interrupted installs."""
    for name in ("apt-get", "apt", "dpkg"):
        subprocess.run(["sudo", "pkill", "-KILL", "-x", name], check=False)
    subprocess.run(
        [
            "sudo",
            "bash",
            "-c",
            "rm -rf /var/lib/apt/lists/partial/* /var/cache/apt/archives/partial/*",
        ],
        check=False,
    )
    subprocess.run(["sudo", "dpkg", "--configure", "-a"], check=False)


def _rewrite_system_mirrors(mirror: str) -> list[Path]:
    changed = rewrite_ubuntu_mirrors(
        mirror,
        mirrors_file=APT_MIRRORS_FILE,
        sources_file=APT_SOURCES_FILE,
        sources_dir=APT_SOURCES_DIR,
    )
    print(f"ci_apt: {mirror} now serves {', '.join(map(str, changed)) or 'no file'}", flush=True)
    return changed


def run_attempt(command: Sequence[str], timeout_s: int, *, privileged_children: bool = False) -> int:
    """Run `command` with its output on ours; on a timeout, kill all it started."""
    process = subprocess.Popen(list(command), start_new_session=True)
    try:
        return process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        if process.pid <= 1:
            raise
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            privileged_children = False
        except PermissionError:
            privileged_children = True
        if privileged_children and os.geteuid() != 0:
            subprocess.run(
                ["sudo", "-n", "kill", "-KILL", "--", f"-{process.pid}"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        process.wait()
        raise


# Signaling the shell can succeed while its root-owned apt children survive.
_run_apt_attempt = partial(run_attempt, privileged_children=True)


def run_with_mirror_failover(
    command: Sequence[str],
    *,
    per_attempt_timeout_s: int,
    run_attempt: Callable[[Sequence[str], int], int] = _run_apt_attempt,
    write_conf: Callable[[], None] = write_apt_resilience_conf,
    recover: Callable[[], None] = recover_apt,
    rewrite: Callable[[str], list[Path]] = _rewrite_system_mirrors,
) -> int:
    """Run `command` on the hosted mirror, then on each fallback mirror; return the last code."""
    write_conf()
    mirrors = (None, *FALLBACK_MIRRORS)
    code = 1
    for number, mirror in enumerate(mirrors, start=1):
        if mirror is not None:
            print(f"ci_apt: attempt {number - 1} failed; switching to {mirror}", flush=True)
            recover()
            rewrite(mirror)
        print(f"ci_apt: attempt {number}/{len(mirrors)}: {' '.join(command)}", flush=True)
        try:
            code = run_attempt(command, per_attempt_timeout_s)
        except subprocess.TimeoutExpired:
            print(
                f"ci_apt: attempt {number}/{len(mirrors)} timed out after {per_attempt_timeout_s}s",
                file=sys.stderr, flush=True,
            )
            code = TIMEOUT_EXIT_CODE
        if code == 0:
            return 0
        print(f"ci_apt: attempt {number}/{len(mirrors)} exited {code}", file=sys.stderr, flush=True)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command_name", required=True)
    version = commands.add_parser("playwright-version")
    version.add_argument("--lockfile", type=Path, required=True)
    version.add_argument("--github-output", type=Path)
    run = commands.add_parser("run")
    run.add_argument("--per-attempt-timeout", type=int, required=True)
    run.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    if args.command_name == "playwright-version":
        pinned = read_playwright_version(cast(Path, args.lockfile))
        print(pinned)
        output = cast(Path | None, args.github_output)
        if output is not None:
            with output.open("a", encoding="utf-8") as handle:
                handle.write(f"version={pinned}\n")
        return 0

    command = cast(list[str], args.command)
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("run needs a command after --")
    return run_with_mirror_failover(
        command, per_attempt_timeout_s=cast(int, args.per_attempt_timeout),
    )


if __name__ == "__main__":
    sys.exit(main())
