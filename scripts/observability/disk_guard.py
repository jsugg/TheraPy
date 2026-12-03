#!/usr/bin/env python3
"""How full the observability volume is, from `du` and `df` run inside `lgtm`.

Reads, on stdin, the output of

    sh -c 'du -sk /data/*; df -Pk /data'

and prints each store's size, then two findings: the stack's own size against
its cap, and the host's free space against its floor. `/data` is the host's
root filesystem, so the host can run short for reasons outside the stack.
The `du` and `df` parts are read independently. Each must have the exact
shape those commands produce: `du` lines are a size, a tab and a directory
directly in /data; `df` is the `-P` header and one row of /data with sane
numbers. Anything else, including an extra line, makes that part
unreadable. The exit status follows this precedence:

    1  the stack was read and is over its cap, even if the reading misses a
       store or `df` could not be read;
    2  either part could not be read, or the reading misses a store;
    3  everything was read and only the host is short;
    0  both findings are ok.

A part that cannot be read is reported as "no reading" and one fixed message
goes to stderr; nothing from the input is echoed. Through `make obs-disk-guard`
any of 1, 2 or 3 makes Make itself exit 2. It deletes nothing.

    make obs-disk-guard
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from typing import IO, NoReturn

KIB_PER_GIB = 1024 * 1024
# 15 digits of KiB is about 900 PiB; anything longer is not a disk.
MAX_DIGITS = 15
_THRESHOLD = re.compile(r"[0-9]{1,6}(\.[0-9]{1,3})?")
_DU_LINE = re.compile(r"([0-9]+)\t/data/([^/\s]+)")
DF_HEADER: tuple[str, ...] = (
    "Filesystem",
    "1024-blocks",
    "Used",
    "Available",
    "Capacity",
    "Mounted",
    "on",
)
_CAPACITY = re.compile(r"([0-9]{1,3})%")

EXPECTED_STORES: tuple[str, ...] = (
    "grafana",
    "loki",
    "prometheus",
    "pyroscope",
    "tempo",
)


class Unreadable(ValueError):
    pass


@dataclass(frozen=True)
class Usage:
    stores: dict[str, int]
    size_kib: int
    available_kib: int

    @property
    def data_kib(self) -> int:
        return sum(self.stores.values())

    @property
    def free_percent(self) -> float:
        return 100.0 * self.available_kib / self.size_kib


def _kib(text: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise Unreadable("has a size that is not a whole number")
    if len(text) > MAX_DIGITS:
        raise Unreadable("is unreadable: a size has more digits than any disk")
    return int(text)


def _split(text: str) -> tuple[list[str], list[str] | None]:
    """The `du` lines, and the `df` lines from its header on (None without one)."""
    lines = text.splitlines()
    header = next(
        (index for index, line in enumerate(lines) if line.startswith("Filesystem")),
        None,
    )
    if header is None:
        return lines, None
    return lines[:header], lines[header:]


def read_stores(lines: list[str]) -> dict[str, int]:
    stores: dict[str, int] = {}
    for line in lines:
        size, _, path = line.partition("\t")
        if not path:
            raise Unreadable("has a line without a path")
        matched = _DU_LINE.fullmatch(line)
        if matched is None:
            raise Unreadable("has a line that is not a directory directly in /data")
        name = matched.group(2)
        if name in stores:
            raise Unreadable("names a store twice")
        stores[name] = _kib(size)
    if not stores:
        raise Unreadable("has no store lines")
    return stores


def read_host(lines: list[str] | None) -> tuple[int, int]:
    if lines is None:
        raise Unreadable("has no df header")
    if tuple(lines[0].split()) != DF_HEADER:
        raise Unreadable("has a header that is not df -Pk's")
    if len(lines) != 2:
        raise Unreadable("does not have exactly one filesystem line")
    fields = lines[1].split()
    if len(fields) != 6:
        raise Unreadable("has a filesystem line that is not six fields")
    size_kib, used_kib, available_kib = (_kib(text) for text in fields[1:4])
    capacity = _CAPACITY.fullmatch(fields[4])
    if capacity is None or int(capacity.group(1)) > 100:
        raise Unreadable("has a capacity that is not a percentage")
    if fields[5] != "/data":
        raise Unreadable("is not of /data")
    if size_kib == 0:
        raise Unreadable("is of an empty filesystem")
    allocatable = used_kib + available_kib
    if allocatable > size_kib:
        raise Unreadable("uses and has available more than the filesystem holds")
    if (
        not allocatable
        or int(capacity.group(1)) != (100 * used_kib + allocatable - 1) // allocatable
    ):
        raise Unreadable("has a capacity that disagrees with used and available space")
    return size_kib, available_kib


def read_usage(text: str) -> Usage:
    du, df = _split(text)
    size_kib, available_kib = read_host(df)
    return Usage(stores=read_stores(du), size_kib=size_kib, available_kib=available_kib)


class _Refused(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _Refused


def _limit(text: str) -> float:
    if not _THRESHOLD.fullmatch(text):
        raise argparse.ArgumentTypeError("not in its fixed form")
    return float(text)


def _gib(kib: int) -> str:
    return f"{kib / KIB_PER_GIB:.1f} GiB"


def main(
    argv: list[str] | None = None,
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
) -> int:
    parser = _Parser(
        allow_abbrev=False,
        description="How full the observability volume is, from du and df.",
    )
    parser.add_argument("--max-stack-gib", type=_limit, default=10.0)
    parser.add_argument("--min-host-free-gib", type=_limit, default=10.0)
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    try:
        args = parser.parse_args(argv)
    except _Refused:
        print(
            "disk_guard: invalid arguments; thresholds are GiB as digits, "
            "up to 6 before the point and 3 after.",
            file=err,
        )
        raise SystemExit(2) from None
    du, df = _split((stdin or sys.stdin).read())
    stores: dict[str, int] | None = None
    host: tuple[int, int] | None = None
    try:
        stores = read_stores(du)
    except Unreadable as error:
        print(f"disk_guard: the du reading {error.args[0]}.", file=err)
    try:
        host = read_host(df)
    except Unreadable as error:
        print(f"disk_guard: the df reading {error.args[0]}.", file=err)
    if stores is None and host is None:
        return 2
    stack_over = missing = False
    if stores is None:
        print("stack: no reading", file=out)
    else:
        stack_over, missing = _stack(stores, args.max_stack_gib, out)
    host_low = False
    if host is None:
        print("host free: no reading", file=out)
    else:
        size_kib, available_kib = host
        host_low = available_kib < args.min_host_free_gib * KIB_PER_GIB
        print(
            f"host free {_gib(available_kib)} ({100.0 * available_kib / size_kib:.1f}%), "
            f"floor {args.min_host_free_gib:g} GiB: " + ("LOW" if host_low else "ok"),
            file=out,
        )
    if stack_over:
        return 1
    if stores is None or host is None or missing:
        return 2
    return 3 if host_low else 0


def _stack(stores: dict[str, int], cap_gib: float, out: IO[str]) -> tuple[bool, bool]:
    """Print each store and the stack finding; say whether it is over its cap
    and whether a store is missing from the reading."""
    others = {name: kib for name, kib in stores.items() if name not in EXPECTED_STORES}
    for name in EXPECTED_STORES:
        if name in stores:
            print(f"{name} {_gib(stores[name])}", file=out)
    if others:
        print(
            f"other {_gib(sum(others.values()))} ({len(others)} directories)", file=out
        )
    missing = [name for name in EXPECTED_STORES if name not in stores]
    data_kib = sum(stores.values())
    over = data_kib > cap_gib * KIB_PER_GIB
    stack = "OVER" if over else "PARTIAL" if missing else "ok"
    if missing:
        stack += f" (missing {', '.join(missing)})"
    print(f"stack {_gib(data_kib)}, cap {cap_gib:g} GiB: {stack}", file=out)
    return over, bool(missing)


if __name__ == "__main__":
    sys.exit(main())
