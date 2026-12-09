"""`make test`'s half verdicts: 0 is PASS, 98 is VOID, anything else is FAIL.

The real recipe runs with stand-ins for the three commands it launches: the
container's pytest (`RUN`), the host's interpreter (`PY`, which also prints the
integration partition and passes the launch-context guard) and the reachability probe (`EXEC`). Nothing here starts
a test run; each stand-in answers with the exit it is given.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Final

import pytest

_REPO: Final = Path(__file__).resolve().parents[3]
_MARKER: Final = re.compile(r"^=== make test: container=(\w+) host=(\w+) ===$", re.M)
_RECIPE_STATUS: Final = re.compile(
    r"^g?make(?:\[\d+\])?: \*\*\* \[[^\]]+\] Error (\d+)$", re.M
)

#: A run launched from inside `make test` must not inherit the outer make's state.
_OUTER_MAKE: Final = frozenset({"MAKEFLAGS", "MAKELEVEL", "MFLAGS", "MAKEOVERRIDES"})

_STAND_IN: Final = r"""#!/bin/sh
case "$*" in *-m\ pytest*) echo "stand-in: $*" ;; esac
case "$*" in
  *launch_context.py*) exit 0 ;;
  *--print-partition\ container-exclusive*) echo tests/suites/integration/test_exclusive.py ;;
  *--print-partition\ container-parallel*) echo tests/suites/integration/test_parallel.py ;;
  *--print-partition\ host*) echo tests/suites/integration/test_host.py ;;
  *--lane=container-exclusive*) exit "$EXCLUSIVE_RC" ;;
  *--lane=container-parallel*) exit "$CONTAINER_RC" ;;
  *tests/suites/unit*) exit "$HOST_RC" ;;
  *realtime_audio*) exit "$REALTIME_RC" ;;
  *) exit 99 ;;
esac
"""


def _run_make_test(
    tmp_path: Path, *, container: int, realtime: int, host: int,
    exclusive: int = 0, args: str = "",
) -> subprocess.CompletedProcess[str]:
    stand_in = tmp_path / "stand-in"
    stand_in.write_text(_STAND_IN, encoding="utf-8")
    stand_in.chmod(0o755)
    completed = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-C",
            str(_REPO),
            "test",
            "EXEC=true",
            f"RUN={stand_in}",
            f"PY={stand_in}",
            f"ARGS={args}",
        ],
        env={
            **{k: v for k, v in os.environ.items() if k not in _OUTER_MAKE},
            "TMPDIR": str(tmp_path),
            "CONTAINER_RC": str(container),
            "EXCLUSIVE_RC": str(exclusive),
            "REALTIME_RC": str(realtime),
            "HOST_RC": str(host),
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return completed


def _make_test(
    tmp_path: Path, *, container: int, realtime: int, host: int, exclusive: int = 0
) -> tuple[str, str, int, int | None]:
    completed = _run_make_test(
        tmp_path, container=container, realtime=realtime, host=host, exclusive=exclusive
    )
    output = completed.stdout + completed.stderr
    for filename in ("test_exclusive.py", "test_parallel.py"):
        assert output.count(f"stand-in: python -m pytest /app/tests/suites/integration/{filename}") == 1, output
    markers = _MARKER.findall(output)
    assert len(markers) == 1, output
    statuses = _RECIPE_STATUS.findall(output)
    recipe = int(statuses[-1]) if statuses else None
    return markers[0][0], markers[0][1], completed.returncode, recipe


@pytest.mark.parametrize(
    ("container", "realtime", "host", "verdicts", "recipe"),
    [
        (0, 0, 0, ("PASS", "PASS"), None),
        (98, 0, 0, ("VOID", "PASS"), 98),
        (0, 98, 0, ("PASS", "VOID"), 98),
        (0, 0, 98, ("PASS", "VOID"), 98),
        (98, 0, 98, ("VOID", "VOID"), 98),
        (1, 0, 0, ("FAIL", "PASS"), 1),
        (0, 0, 1, ("PASS", "FAIL"), 1),
        (0, 98, 1, ("PASS", "FAIL"), 1),
        (1, 0, 98, ("FAIL", "VOID"), 1),
        (98, 2, 0, ("VOID", "FAIL"), 1),
    ],
)
def test_each_half_reads_pass_void_or_fail_and_any_fail_wins(
    tmp_path: Path,
    container: int,
    realtime: int,
    host: int,
    verdicts: tuple[str, str],
    recipe: int | None,
) -> None:
    """Ruling 2026-11-08 (3): a VOID is never green and never a red; a FAIL wins."""
    marked_container, marked_host, returncode, status = _make_test(
        tmp_path, container=container, realtime=realtime, host=host
    )

    assert (marked_container, marked_host) == verdicts
    assert status == recipe
    assert returncode == (0 if recipe is None else 2)


@pytest.mark.parametrize("exclusive", [0, 1, 2, 5, 98, 127])
@pytest.mark.parametrize("parallel", [0, 1, 2, 5, 98, 127])
def test_container_subruns_combine_verdicts_without_hiding_failures(
    tmp_path: Path, exclusive: int, parallel: int
) -> None:
    """A failing exclusive pass must not prevent the parallel pass from reporting."""
    container, host, returncode, recipe = _make_test(
        tmp_path, exclusive=exclusive, container=parallel, realtime=0, host=0
    )
    codes = (exclusive, parallel)
    expected = "FAIL" if any(rc not in (0, 98) for rc in codes) else (
        "VOID" if 98 in codes else "PASS"
    )
    assert (container, host) == (expected, "PASS")
    assert recipe == {"PASS": None, "VOID": 98, "FAIL": 1}[expected]
    assert returncode == (0 if expected == "PASS" else 2)


def test_container_subruns_use_distinct_files_flags_and_one_log(tmp_path: Path) -> None:
    """The recipe orders both container passes before either host pass."""
    completed = _run_make_test(
        tmp_path, container=0, realtime=0, host=0, args="-k harness --durations=3"
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    output = completed.stdout
    container_output = output.split("=== container output ===", 1)[1].split(
        "=== host output ===", 1
    )[0]
    calls = [shlex.split(line.removeprefix("stand-in: ")) for line in
             container_output.splitlines() if line.startswith("stand-in: ")]
    assert calls == [
        ["python", "-m", "pytest", "/app/tests/suites/integration/test_exclusive.py",
         "-n", "0", "--lane=container-exclusive", "-p", "no:cacheprovider",
         "-k", "harness", "--durations=3"],
        ["python", "-m", "pytest", "/app/tests/suites/integration/test_parallel.py",
         "-n", "2", "--dist", "loadfile", "--max-worker-restart=0",
         "--lane=container-parallel", "-p", "no:cacheprovider",
         "-k", "harness", "--durations=3"],
    ]


@pytest.mark.parametrize(
    ("exclusive", "parallel", "signal"), [(139, 0, 139), (98, 143, 143), (1, 130, 130)]
)
def test_container_signal_still_aborts_before_host(
    tmp_path: Path, exclusive: int, parallel: int, signal: int
) -> None:
    completed = _run_make_test(
        tmp_path, exclusive=exclusive, container=parallel, realtime=0, host=0
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 2
    assert _RECIPE_STATUS.findall(output) == [str(signal)]
    assert f"container half took signal {signal}" in output
    assert "=== make test: host half" not in output
    assert ("stand-in: python -m pytest /app/tests/suites/integration/test_parallel.py"
            in output) == (exclusive < 128)
