"""Owner workstation command. Never run this on a server or recorded terminal."""

from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path


def generate(
    public: Path, prompt: Callable[[str], str], display: Callable[[str], object]
) -> None:
    if public.exists():
        raise ValueError("refusing to overwrite an existing public recipient")
    result = subprocess.run(["age-keygen"], capture_output=True, check=True, timeout=10)
    identity = next(
        line
        for line in result.stdout.decode().splitlines()
        if line.startswith("AGE-SECRET-KEY-")
    )
    recipient = (
        subprocess.check_output(
            ["age-keygen", "-y"], input=(identity + "\n").encode(), timeout=10
        )
        .decode()
        .strip()
    )
    display(
        "Save this private line in your password manager and on paper. It is displayed once.\n"
        + identity
    )
    for location in ("password manager", "paper copy"):
        if (
            prompt(
                "Type the private line retrieved from your " + location + " (hidden): "
            ).strip()
            != identity
        ):
            raise ValueError(
                "custody verification failed; no public recipient was saved"
            )
    with public.open("x") as output:
        output.write(recipient + "\n")
    display("Custody checks passed. Public recipient: " + recipient)


def decrypt_canary(ciphertext: Path, prompt: Callable[[str], str]) -> str:
    identity = prompt("Private age identity from your password manager, hidden: ")
    if not identity.startswith("AGE-SECRET-KEY-") or "\n" in identity:
        raise ValueError("one private identity line required")
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, (identity + "\n").encode())
        os.close(write_fd)
        write_fd = -1
        result = subprocess.run(
            ["age", "-d", "-i", f"/dev/fd/{read_fd}", str(ciphertext)],
            pass_fds=(read_fd,),
            capture_output=True,
            check=True,
            timeout=10,
        )
        response = result.stdout.decode().strip()
        if len(response) != 64 or any(c not in "0123456789abcdef" for c in response):
            raise ValueError("invalid synthetic canary response")
        return response
    finally:
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--public-output", type=Path)
    choice.add_argument("--decrypt-canary", type=Path)
    parser.add_argument(
        "--unrecorded-owner-workstation", action="store_true", required=True
    )
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("use your own unrecorded terminal")
    if args.decrypt_canary is not None:
        print(decrypt_canary(args.decrypt_canary, getpass.getpass))
    else:
        generate(args.public_output, getpass.getpass, print)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
