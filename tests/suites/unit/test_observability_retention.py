"""Loki keeps weeks of turn records, and the disk under them is watched.

The retention lives in an overlay compose file, so `compose.yaml` stays the
file every end-to-end tree carries; the guard reads what `du` and `df` say
inside the `lgtm` container and only reports.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
from datetime import timedelta
from importlib import import_module
from pathlib import Path
from typing import Protocol, TextIO, cast

import pytest

from scripts.observability import disk_guard

ROOT = Path(__file__).resolve().parents[3]
OVERLAY = ROOT / "deploy/observability/compose.retention.yaml"
WEEKS_OF_USE = timedelta(days=35)


class _YamlModule(Protocol):
    def safe_load(self, stream: TextIO) -> object: ...


YAML = cast(_YamlModule, import_module("yaml"))


def _load(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as stream:
        loaded = YAML.safe_load(stream)
    assert isinstance(loaded, dict)
    return cast("dict[str, object]", loaded)


def _service(document: dict[str, object], name: str) -> dict[str, object]:
    services = document["services"]
    assert isinstance(services, dict)
    service = cast("dict[str, object]", services)[name]
    assert isinstance(service, dict)
    return cast("dict[str, object]", service)


def _loki_flags() -> dict[str, str]:
    environment = _service(_load(OVERLAY), "lgtm")["environment"]
    assert isinstance(environment, dict)
    arguments = cast("dict[str, object]", environment)["LOKI_EXTRA_ARGS"]
    assert isinstance(arguments, str)
    flags: dict[str, str] = {}
    for argument in arguments.split():
        name, _, value = argument.partition("=")
        assert name.startswith("-"), argument
        assert value, argument
        flags[name.lstrip("-")] = value
    return flags


def _duration(text: str) -> timedelta:
    match = re.fullmatch(r"(\d+)([hdw])", text)
    assert match, text
    hours = {"h": 1, "d": 24, "w": 168}[match.group(2)]
    return timedelta(hours=int(match.group(1)) * hours)


def test_the_overlay_touches_nothing_but_the_lgtm_environment() -> None:
    overlay = _load(OVERLAY)
    assert set(overlay) == {"services"}
    services = overlay["services"]
    assert isinstance(services, dict)
    assert set(cast("dict[str, object]", services)) == {"lgtm"}
    assert set(_service(overlay, "lgtm")) == {"environment"}


def test_loki_keeps_turn_records_for_the_weeks_of_use_and_no_longer_than_asked() -> (
    None
):
    flags = _loki_flags()
    assert flags["compactor.retention-enabled"] == "true"
    assert flags["compactor.delete-request-store"] == "filesystem"
    assert _duration(flags["store.retention"]) == WEEKS_OF_USE


def test_the_compactor_works_inside_the_volume_the_base_compose_mounts() -> None:
    working = Path(_loki_flags()["compactor.working-directory"])
    volumes = _service(_load(ROOT / "compose.yaml"), "lgtm")["volumes"]
    assert isinstance(volumes, list)
    mounts = [
        Path(str(volume).split(":")[1])
        for volume in cast("list[object]", volumes)
        if str(volume).startswith("lgtm-data:")
    ]
    assert mounts
    assert working.is_relative_to(mounts[0])


INSIDE = """\
812\t/data/grafana
5242880\t/data/loki
1048576\t/data/prometheus
2097152\t/data/pyroscope
524288\t/data/tempo
Filesystem     1024-blocks     Used Available Capacity Mounted on
overlay          104857600 52428800  52428800      50% /data
"""


def _run(text: str, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = disk_guard.main(list(argv), stdin=io.StringIO(text), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_the_guard_reads_every_store_and_the_free_space() -> None:
    usage = disk_guard.read_usage(INSIDE)
    assert usage.stores == {
        "grafana": 812,
        "loki": 5242880,
        "prometheus": 1048576,
        "pyroscope": 2097152,
        "tempo": 524288,
    }
    assert usage.data_kib == 8913708
    assert usage.free_percent == 50.0


NETCUP = """\
188416\t/data/grafana
61108\t/data/loki
281460\t/data/prometheus
136980\t/data/pyroscope
46216\t/data/tempo
Filesystem     1024-blocks      Used Available Capacity Mounted on
/dev/vda3        262806408 234435856  17577832      94% /data
"""
"""What `lgtm` said on netcup on 2026-11-28: a small stack on a host disk 94% full."""


def test_the_stack_and_the_host_are_two_findings_and_netcup_passes_both() -> None:
    code, out, err = _run(NETCUP)

    assert (code, err) == (0, "")
    assert out.splitlines() == [
        "grafana 0.2 GiB",
        "loki 0.1 GiB",
        "prometheus 0.3 GiB",
        "pyroscope 0.1 GiB",
        "tempo 0.0 GiB",
        "stack 0.7 GiB, cap 10 GiB: ok",
        "host free 16.8 GiB (6.7%), floor 10 GiB: ok",
    ]


def test_a_short_host_is_its_own_finding_and_leaves_the_stack_ok() -> None:
    code, out, _ = _run(NETCUP, "--min-host-free-gib", "20")

    assert code == 3
    assert "stack 0.7 GiB, cap 10 GiB: ok" in out
    assert "host free 16.8 GiB (6.7%), floor 20 GiB: LOW" in out


@pytest.mark.parametrize("host_floor", ["10", "20"])
def test_a_stack_over_its_cap_fails_whatever_the_host(host_floor: str) -> None:
    code, out, _ = _run(
        INSIDE, "--max-stack-gib", "8", "--min-host-free-gib", host_floor
    )

    assert code == 1
    assert "stack 8.5 GiB, cap 8 GiB: OVER" in out


@pytest.mark.parametrize(
    "text",
    ["", "no such file\n", "12\t/data/loki\nnot df\n"],
)
def test_the_guard_refuses_input_it_cannot_read(text: str) -> None:
    code, out, err = _run(text)
    assert code == 2
    assert out == ""
    assert err.startswith("disk_guard: ")


@pytest.mark.parametrize(
    "argv",
    [
        ("--max-stack-gib", "nan"),
        ("--max-stack-gib", "inf"),
        ("--max-stack-gib", "-1"),
        ("--min-host-free-gib", "nan"),
        ("--min-host-free-gib", "-inf"),
        ("--min-host-free-gib", "-0.5"),
    ],
)
def test_the_guard_refuses_a_threshold_that_is_not_a_finite_size(
    argv: tuple[str, str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        _run(INSIDE, *argv)
    assert stopped.value.code == 2


def test_a_reading_missing_a_store_is_partial_not_ok() -> None:
    reading = "".join(
        line + "\n"
        for line in NETCUP.splitlines()
        if not line.endswith(("/loki", "/tempo"))
    )
    code, out, _ = _run(reading)

    assert code == 2
    assert "stack 0.6 GiB, cap 10 GiB: PARTIAL (missing loki, tempo)" in out
    assert ": ok" not in out.splitlines()[-2]


def test_a_partial_reading_already_over_its_cap_is_over() -> None:
    reading = INSIDE.replace("812\t/data/grafana\n", "")
    code, out, _ = _run(reading, "--max-stack-gib", "8")

    assert code == 1
    assert "stack 8.5 GiB, cap 8 GiB: OVER (missing grafana)" in out


REPO = Path(__file__).resolve().parents[3]
DF = "\n".join(NETCUP.splitlines()[-2:])


def _make_guard(tmp_path: Path, du_exit: int, compose_exit: int) -> tuple[int, str]:
    """`make obs-disk-guard` with Compose running the script on stub du and df."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "du": f"printf '%s' '{NETCUP.split('Filesystem')[0]}'\nexit {du_exit}\n",
        "df": f"printf '%s\\n' '{DF}'\n",
        "compose": f'shift 5\nPATH={bin_dir}:$PATH sh -c "$1"\n'
        f"status=$?\n[ {compose_exit} -ne 0 ] && exit {compose_exit}\nexit $status\n",
    }
    for name, body in stubs.items():
        stub = bin_dir / name
        stub.write_text("#!/bin/sh\n" + body)
        stub.chmod(0o755)
    done = subprocess.run(
        [
            "make",
            "-s",
            "-C",
            str(REPO),
            "obs-disk-guard",
            f"COMPOSE={bin_dir / 'compose'}",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return done.returncode, done.stdout + done.stderr


_REQUIRES_MAKE = pytest.mark.skipif(
    shutil.which("make") is None,
    reason="make CLI not installed in this environment",
)


@_REQUIRES_MAKE
def test_make_guard_passes_a_complete_reading(tmp_path: Path) -> None:
    code, out = _make_guard(tmp_path, du_exit=0, compose_exit=0)

    assert code == 0, out
    assert "stack 0.7 GiB, cap 10 GiB: ok" in out


@_REQUIRES_MAKE
@pytest.mark.parametrize(("du_exit", "compose_exit"), [(1, 0), (0, 17)])
def test_make_guard_fails_when_du_or_compose_fails(
    tmp_path: Path, du_exit: int, compose_exit: int
) -> None:
    code, out = _make_guard(tmp_path, du_exit=du_exit, compose_exit=compose_exit)

    assert code != 0
    assert ": ok" not in out
    assert "obs-disk-guard: measuring inside lgtm failed" in out


# After R38b: duplicates, bounded numbers, and du/df read independently.

OVER = INSIDE.replace("5242880\t/data/loki", "9437184\t/data/loki")
"""A 12.5 GiB stack, over the default 10 GiB cap."""
DU_OF = INSIDE.split("Filesystem")[0]
DU_OVER = OVER.split("Filesystem")[0]
CANARY = "CANARY-7f3e"


def test_a_store_named_twice_is_unreadable_not_overwritten() -> None:
    reading = "12\t/data/loki\n" + OVER
    code, out, err = _run(reading)

    assert code == 2
    assert "stack" in out
    assert "no reading" in out.splitlines()[-2]
    assert err == "disk_guard: the du reading names a store twice.\n"


@pytest.mark.parametrize(
    "reading",
    [
        INSIDE.replace("812\t", "9" * 5000 + "\t"),
        INSIDE.replace("52428800  52428800", "52428800  " + "9" * 5000),
    ],
    ids=["du", "df"],
)
def test_a_reading_with_an_oversized_number_is_unreadable(reading: str) -> None:
    code, _, err = _run(reading)

    assert code == 2
    assert "a size has more digits than any disk" in err


@pytest.mark.parametrize(
    "df",
    [
        "",
        "Filesystem 1024-blocks\nshort\n",
        "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/x 10 x y 1% /\n",
    ],
)
def test_a_readable_stack_over_its_cap_is_over_when_the_host_reading_failed(
    df: str,
) -> None:
    code, out, err = _run(DU_OVER + df)

    assert code == 1
    assert "stack 12.5 GiB, cap 10 GiB: OVER" in out
    assert out.splitlines()[-1] == "host free: no reading"
    assert err.startswith("disk_guard: the df reading")


def test_a_readable_stack_under_its_cap_with_no_host_reading_is_unreadable() -> None:
    code, out, _ = _run(DU_OF)

    assert code == 2
    assert "stack 8.5 GiB, cap 10 GiB: ok" in out
    assert out.splitlines()[-1] == "host free: no reading"


@pytest.mark.parametrize("floor", ["10", "60"])
def test_a_readable_host_with_no_stack_reading_is_unreadable(floor: str) -> None:
    reading = "garbage\n" + INSIDE.split("\n", 5)[5]
    code, out, err = _run(reading, "--min-host-free-gib", floor)

    assert code == 2
    assert out.splitlines() == [
        "stack: no reading",
        f"host free 50.0 GiB (50.0%), floor {floor} GiB: "
        + ("LOW" if floor == "60" else "ok"),
    ]
    assert err.startswith("disk_guard: the du reading")


def test_a_partial_du_with_no_df_is_partial_and_unreadable() -> None:
    code, out, _ = _run("12\t/data/loki\n")

    assert code == 2
    assert "PARTIAL (missing grafana, prometheus, pyroscope, tempo)" in out
    assert out.splitlines()[-1] == "host free: no reading"


@pytest.mark.parametrize(
    "argv",
    [
        ("--max-stack-gib", "9" * 5000),
        ("--max-stack-gib", "1e308"),
        ("--max-stack-gib", CANARY),
        ("--min-host-free-gib", CANARY),
        (CANARY,),
    ],
    ids=["digits", "exponent", "cap-canary", "floor-canary", "positional-canary"],
)
def test_a_threshold_outside_its_fixed_form_is_refused_without_echo(
    argv: tuple[str, ...],
) -> None:
    out, err = io.StringIO(), io.StringIO()
    with pytest.raises(SystemExit) as stopped:
        disk_guard.main(list(argv), stdin=io.StringIO(INSIDE), stdout=out, stderr=err)

    assert stopped.value.code == 2
    assert out.getvalue() == ""
    assert err.getvalue() == (
        "disk_guard: invalid arguments; thresholds are GiB as digits, "
        "up to 6 before the point and 3 after.\n"
    )


# After R38c: only the shapes `du -sk /data/*` and `df -Pk /data` produce.

HEADER = "Filesystem 1024-blocks Used Available Capacity Mounted on"
FULL = "\n".join(f"100\t/data/{name}" for name in disk_guard.EXPECTED_STORES)
GOOD = "dev 20000000 5000000 15000000 25% /data"


@pytest.mark.parametrize(
    ("reading", "code"),
    [
        ("12\t/data/loki\nnot df", 2),
        ("12000000\t/data/loki\nnot df", 2),
        (f"12000000\t/data/loki\n{HEADER}\nnot df", 1),
        (f"{FULL}\n{HEADER}\n{GOOD}\nstray", 2),
        (f"{FULL}\n{HEADER}\n{GOOD}\ndev 20000000 1 0 100% /data", 2),
        (f"{FULL}\n{HEADER}\ndev 1 rubbish 15000000 nope /not-data", 2),
        (FULL.replace("/data/", "/wrong/") + f"\n{HEADER}\n{GOOD}", 2),
    ],
    ids=[
        "stray-partial-du",
        "stray-over-cap-du",
        "over-cap-du-bad-df",
        "df-then-stray",
        "df-then-contradictory-df",
        "impossible-df",
        "stores-outside-data",
    ],
)
def test_the_reviewers_malformed_readings_are_not_healthy(
    reading: str, code: int
) -> None:
    exit_code, out, err = _run(reading + "\n")

    assert exit_code == code
    assert out == "" or "no reading" in out
    assert err.startswith("disk_guard: ")


def test_the_reviewers_good_reading_is_healthy() -> None:
    code, out, err = _run(f"{FULL}\n{HEADER}\n{GOOD}\n")

    assert (code, err) == (0, "")
    assert out.splitlines()[-1] == "host free 14.3 GiB (75.0%), floor 10 GiB: ok"


@pytest.mark.parametrize(
    "df",
    [
        f"Filesystem 1K-blocks Used Available Use% Mounted on\n{GOOD}",
        f"{HEADER} extra\n{GOOD}",
        f"{HEADER}\n{HEADER}\n{GOOD}",
        HEADER,
        f"{HEADER}\ndev 20000000 1 15000000 15% /data extra",
        f"{HEADER}\n{GOOD.removesuffix('data')}",
        f"{HEADER}\n{GOOD}/loki",
        f"{HEADER}\ndev 20000000 1 15000000 15 /data",
        f"{HEADER}\ndev 20000000 1 15000000 101% /data",
        f"{HEADER}\ndev 20000000 10000000 15000000 15% /data",
        f"{HEADER}\ndev 0 0 0 0% /data",
        f"{HEADER}\ndev 20000000 -1 15000000 15% /data",
    ],
    ids=[
        "other-header",
        "longer-header",
        "two-headers",
        "no-row",
        "seven-fields",
        "root-mount",
        "child-mount",
        "capacity-without-percent",
        "capacity-over-100",
        "used-and-available-exceed-size",
        "empty-filesystem",
        "negative-used",
    ],
)
def test_a_df_reading_of_any_other_shape_is_unreadable(df: str) -> None:
    code, out, err = _run(f"{FULL}\n{df}\n")

    assert code == 2
    assert out.splitlines()[-1] == "host free: no reading"
    assert err.startswith("disk_guard: the df reading ")


@pytest.mark.parametrize(
    "line",
    [
        "100\t/data/loki/chunks",
        "100\t/data/",
        "100\tdata/loki",
        "100 /data/loki",
        "100\t/data/loki\t",
        "+100\t/data/loki",
        "100\t/data/loki extra",
    ],
)
def test_a_du_line_that_is_not_a_direct_child_of_data_is_unreadable(line: str) -> None:
    code, out, err = _run(f"{line}\n{HEADER}\n{GOOD}\n")

    assert code == 2
    assert out.splitlines()[0] == "stack: no reading"
    assert err.startswith("disk_guard: the du reading ")


def test_a_canary_in_the_reading_is_never_printed() -> None:
    for reading in [
        f"100\t/data/{CANARY}\n{HEADER}\n{GOOD}\n",
        f"{FULL}\n{HEADER}\n{CANARY} 20000000 1 15000000 15% /data\n",
        f"{FULL}\n{HEADER}\n{GOOD}\n{CANARY}\n",
    ]:
        _, out, err = _run(reading)
        assert CANARY not in out + err


@pytest.mark.parametrize(
    "df",
    [
        f"{HEADER}\n{GOOD}\n\n",
        f"{HEADER}\n\n{GOOD}\n",
        f"{HEADER}\ndev 20000000 1 15000000 99% /data\n",
    ],
)
def test_extra_df_rows_and_contradictory_capacity_are_unreadable(df: str) -> None:
    code, out, _ = _run(f"{FULL}\n{df}")

    assert code == 2
    assert out.splitlines()[-1] == "host free: no reading"
