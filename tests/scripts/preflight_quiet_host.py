#!/usr/bin/env -S uv run python
"""Quiet-host pre-flight gate for the canonical 3x e2e/test run.

BLOCKS (exit 2) only on CORRECTNESS preconditions — conditions under which a
run measures nothing: Ollama unreachable (required machinery,
THERAPY_LLM=ollama; verified responsive, never killed), a second gate already
running, a required container unsettled, or something still holding the e2e
profile.

**CPU percentages never block.** Owner ruling: host load and CPU draw are
ATTRIBUTION ANNOTATIONS, and relaxed ones. A production server never holds a
swiss-clock load, so "the host was busy" neither disbelieves a green nor excuses
a red — a bound that only holds on a quiet machine is a defective BOUND, which
is the test's problem and not the harness's. The competing-process probes below
therefore NAME what they find and pass; they do not gate. Do not reintroduce a
threshold here, and do not hand-write a load wait around a launch.
"""

from __future__ import annotations

import ast
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from therapy import llm_defaults  # noqa: E402

PROBE_TIMEOUT = 40
LATENCY_CEIL = 20
COMP_PROCS = "Google Chrome|Safari|Firefox|Microsoft Edge|Wispr|Arc|Brave|Opera"
# Non-GUI machinery the quiet-host gate could not previously see. The Android
# emulator is launched from `android-commandlinetools` — its `qemu-system-*`
# binary has no `.app/` in its path, so the GUI-only rule below missed it and the
# gate's own T2 lane co-loaded 16 cores with the real-voice lane (the 08-18 ->
# 08-19 `signaling` tail step). Flag these on far lower CPU than a GUI browser
# because an idle emulator still reserves cores and an `adb`/stray-`pytest` in
# flight is competing by definition.
NONGUI_COMP_PROCS = (
    "qemu-system-",        # Android emulator VM
    "emulator-x86",        # emulator binary name
    "adb",                 # Android debug bridge
)
# The emulator launcher is `/opt/android/cmdline-tools/emulator` (segment at end
# of path) or `/opt/android/emulator/emulator` (nested); match the path segment
# bounded by a slash and either end-of-string, a slash, or a hyphen/dot so a
# sibling like `/emulator-files/...` does not trip the gate.
_EMULATOR_SEGMENT = re.compile(r"/emulator(?:/|$|[.\-_])")
# The emulator's own JVM shows up as `java` with emulator/avd/android in its
# command line; match the compound, not bare `java`, or every unrelated JVM on
# the host would trip the gate.
NONGUI_JAVA_MARKERS = ("emulator", "avd", "android")
# The CPU floor a competitor must clear to be worth NAMING in the trail. It is a
# reporting threshold, not a gate: nothing below it is interesting enough to
# print, and nothing above it blocks anything.
NONGUI_CPU_REPORT_FLOOR = 5.0
GUI_CPU_REPORT_FLOOR = 30.0
# Anything else burning most of a core is named too: a runaway matching no
# known competitor sat at 100% for 27 days unseen (2026-10-09). The lane's own
# processes are excluded by name, the model server above all.
UNKNOWN_HEAVY_CPU_REPORT_FLOOR = 50.0
LANE_OWNED_MARKERS = (
    "ollama",
    "llama-server",
    "orbstack",
    "com.docker",
    "chrome",
    "chromium",
    "headless_shell",
    "playwright",
    "windowserver",
    "kernel_task",
)


def _is_nongui_competitor(executable: str, arguments: Sequence[str] = ()) -> bool:
    """Classify the executable and its separate argument tokens."""
    lowered = executable.lower()
    name = os.path.basename(lowered)
    if name == "adb" or any(name.startswith(token) for token in NONGUI_COMP_PROCS[:2]):
        return True
    if _EMULATOR_SEGMENT.search(lowered):
        return True
    relevant = " ".join(
        word for word in arguments
        if not re.match(r"[A-Za-z_][A-Za-z_0-9]*=", word)
    ).lower()
    return name == "java" and any(m in relevant for m in NONGUI_JAVA_MARKERS)


# The two containers a voice e2e run rides on: the app and the TURN relay.
# A restart under a gate never announces itself -- it arrives as WebRTC
# failures inside whatever test was running when it happened, and reads as a
# test bug (gate m42, where the relay was restarted minutes into the run and
# every red after it was false). Cheaper to refuse to start than to work out
# afterwards which reds were the relay's.
REQUIRED_CONTAINERS = ("therapy", "turn")
# Long enough that a container which is going to die on startup already has.
MIN_CONTAINER_UPTIME_MIN = 5.0
# The persistent Chromium profile the e2e lane launches against. A SIGKILLed
# shard leaves a browser on it, and the next launch spends its whole 180s
# ceiling waiting for a singleton lock that will never be released (gate m43).
E2E_PROFILE_MARK = "e2e-profile"
SYSTEM_DAEMONS = (
    "searchpartyd|windowserver|kernel_task|searchd|suggestd|mds|mdworker|"
    "Spotlight|Finder|Dock|SystemUIServer|cfprefsd|launchd"
)


@dataclass(frozen=True, slots=True)
class PreflightResult:
    ok: bool
    detail: str


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True)


def _probe_ollama() -> PreflightResult:
    # The voice pipeline calls Ollama's OpenAI-compatible chat endpoint, not the
    # legacy `/api/generate` (see `_ollama_text_client` in pipeline.py, which posts
    # to `{base_url}/chat/completions`). Probing the same path the SUT actually
    # speaks on is the only honest liveness check for the AC-13 gate; the legacy
    # generate route can wedge in this Ollama build while chat works fine.
    url = f"{llm_defaults.OLLAMA_BASE_URL.rstrip('/')}/chat/completions"
    model = llm_defaults.OLLAMA_MODEL
    for _attempt in (1, 2):
        start = time.time()
        result = _run(
            [
                "curl",
                "-s",
                "-m",
                str(PROBE_TIMEOUT),
                "-X",
                "POST",
                url,
                "-H",
                "Content-Type: application/json",
                "-d",
                f'{{"model":"{model}","messages":[{{"role":"user","content":"reply with the single word ok"}}],"stream":false}}',
            ]
        )
        dt = int(time.time() - start)
        if result.returncode == 0 and '"choices"' in result.stdout:
            if dt > LATENCY_CEIL:
                return PreflightResult(
                    True,
                    f"Ollama responsive in {dt}s (cold; above {LATENCY_CEIL}s ceiling, not blocking)",
                )
            return PreflightResult(
                True, f"Ollama responsive in {dt}s — required path OK"
            )
    return PreflightResult(False, f"Ollama not responsive on {model}")


def _cpu_processes() -> list[tuple[float, str, list[str]]]:
    result = _run(["ps", "-A", "-o", "pid=,pcpu="])
    processes: list[tuple[float, str, list[str]]] = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) != 2:
            continue
        try:
            pid, cpu = int(fields[0]), float(fields[1])
        except ValueError:
            continue
        if cpu < min(NONGUI_CPU_REPORT_FLOOR, GUI_CPU_REPORT_FLOOR):
            continue
        try:
            process = psutil.Process(pid)
            # Public exe() can guess from argv[0] after native lookup fails.
            executable = process._proc.exe()
            if not executable:
                continue
            processes.append((cpu, executable, process.cmdline()))
        except psutil.Error:
            continue
    return processes


def _competing_gui() -> PreflightResult:
    """NAME any competing GUI app. Always passes — CPU draw is an annotation."""
    for cpu, executable, argv in _cpu_processes():
        if cpu <= GUI_CPU_REPORT_FLOOR:
            continue
        if not any(re.search(p, executable, re.I) for p in COMP_PROCS.split("|")):
            continue
        if ".app/" not in executable:
            continue
        if any(d.lower() in executable.lower() for d in SYSTEM_DAEMONS.split("|")):
            continue
        cmd = shlex.join(argv) if argv else executable
        return PreflightResult(
            True, f"NOTE competing GUI: {cmd} ({cpu}% CPU) — annotation, not blocking"
        )
    return PreflightResult(
        True, f"no competing GUI >{GUI_CPU_REPORT_FLOOR:.0f}% CPU"
    )


def _competing_nongui() -> PreflightResult:
    """NAME non-GUI competitors. Always passes — CPU draw is an annotation.

    This probe used to BLOCK, and cost gate m49 a launch over an `adb` daemon at
    6.2% CPU. Naming it is the useful half; refusing to start on it was the
    stale half.
    """
    # Same process table as the GUI probe; the non-GUI competitors (Android
    # emulator VM, its launcher, adb, AVD-parented java) carry no `.app/` in
    # their path so the GUI rule silently skips them. They also need far less CPU
    # to be contending: a parked emulator still reserves cores, and an `adb` or
    # stray `pytest` from another checkout is competing the instant it starts.
    notes: list[str] = []
    for cpu, executable, argv in _cpu_processes():
        if cpu < NONGUI_CPU_REPORT_FLOOR:
            continue
        cmd = shlex.join(argv) if argv else executable
        if _is_nongui_competitor(executable, argv[1:]):
            notes.append(f"NOTE competing non-GUI: {cmd} ({cpu}% CPU)")
        elif cpu >= UNKNOWN_HEAVY_CPU_REPORT_FLOOR and not any(
            marker in executable.lower() for marker in LANE_OWNED_MARKERS
        ):
            notes.append(f"NOTE unknown process burning a core: {cmd} ({cpu}% CPU)")
    if notes:
        return PreflightResult(True, "; ".join(notes) + " — annotation, not blocking")
    return PreflightResult(True, "no competing non-GUI load")


_UPTIME_PATTERN = re.compile(
    r"^Up\s+(?:(?P<about>About\s+an?)|(?P<count>\d+)|Less\s+than\s+an?)\s+"
    r"(?P<unit>second|minute|hour|day|week)",
    re.I,
)
_UPTIME_UNIT_MINUTES = {
    "second": 1 / 60,
    "minute": 1.0,
    "hour": 60.0,
    "day": 1440.0,
    "week": 10080.0,
}


def _uptime_minutes(status: str) -> float | None:
    """Minutes this container has been up, or None if it is not up at all.

    `docker ps` renders the same fact several ways -- `Up 12 hours`, `Up About
    a minute`, `Up Less than a second` -- and anything that is not `Up ...`
    (`Exited`, `Restarting`) has no uptime to report and must not be read as
    zero-and-therefore-young: it is a different failure and says so separately.
    """
    match = _UPTIME_PATTERN.match(status.strip())
    if match is None:
        return None
    unit = _UPTIME_UNIT_MINUTES[match["unit"].lower()]
    if match["count"] is not None:
        return int(match["count"]) * unit
    # `About a minute` is one unit, `Less than a second` is none of one. Both
    # sit far below any floor worth setting, so the difference is academic.
    return unit if match["about"] else 0.0


def _container_named(
    service: str, rows: list[tuple[str, str]]
) -> tuple[str, str] | None:
    """Find the row for a compose service, whatever project prefix it carries."""
    suffix = re.compile(rf"(?:^|-){re.escape(service)}-\d+$")
    for name, status in rows:
        if name == service or suffix.search(name):
            return name, status
    return None


def _container_uptime() -> PreflightResult:
    result = _run(["docker", "ps", "--format", "{{.Names}}\t{{.Status}}"])
    rows: list[tuple[str, str]] = []
    for line in result.stdout.splitlines():
        name, _, status = line.partition("\t")
        if name and status:
            rows.append((name.strip(), status.strip()))

    unsettled: list[str] = []
    for service in REQUIRED_CONTAINERS:
        row = _container_named(service, rows)
        if row is None:
            unsettled.append(f"{service}: not running")
            continue
        name, status = row
        minutes = _uptime_minutes(status)
        if minutes is None:
            unsettled.append(f"{name}: {status}")
        elif "(unhealthy)" in status.lower():
            unsettled.append(f"{name}: {status}")
        elif minutes < MIN_CONTAINER_UPTIME_MIN:
            unsettled.append(
                f"{name}: up {minutes:.1f}min, under the "
                f"{MIN_CONTAINER_UPTIME_MIN:.0f}min floor ({status})"
            )
    if unsettled:
        return PreflightResult(False, "container not settled: " + "; ".join(unsettled))
    return PreflightResult(
        True,
        f"{len(REQUIRED_CONTAINERS)} required containers healthy and up "
        f">{MIN_CONTAINER_UPTIME_MIN:.0f}min",
    )


def _ancestor_process_ids() -> set[int]:
    """Return this process and its ancestors so pre-flight does not flag itself."""
    ancestors: set[int] = set()
    process_id = os.getpid()
    while process_id > 1 and process_id not in ancestors:
        ancestors.add(process_id)
        result = _run(["ps", "-o", "ppid=", "-p", str(process_id)])
        try:
            process_id = int(result.stdout.strip())
        except ValueError:
            break
    return ancestors


_PYTHON_EXECUTABLE = re.compile(r"python(?:\d+(?:\.\d+)?)?", re.IGNORECASE)
_GATE_SCRIPTS = frozenset({"run_e2e_shards.py", "run_canonical_gate.py", "loaded_arm.py"})
_PYTEST_EXECUTABLES = frozenset({"pytest", "py.test"})
_PYTEST_SUITE_PATH = re.compile(r"(?:^|/)tests/suites/(?:e2e|dom)(?:/|::|$)")
_PYTEST_SUITE_MARKERS = frozenset({"e2e", "dom"})
_PYTEST_PATH_EXCLUSION_FLAGS = frozenset({"--deselect", "--ignore", "--ignore-glob"})
_PYTHON_VALUE_FLAGS = frozenset({"-W", "-X"})
_UV_RUN_VALUE_FLAGS = frozenset(
    {
        "-C",
        "-p",
        "-w",
        "--cache-dir",
        "--color",
        "--config-file",
        "--default-index",
        "--directory",
        "--env-file",
        "--extra",
        "--find-links",
        "--group",
        "--index",
        "--package",
        "--project",
        "--python",
        "--with",
        "--with-editable",
        "--with-requirements",
    }
)


def _has_positive_suite_marker(node: ast.AST, *, negated: bool = False) -> bool:
    if isinstance(node, ast.Expression):
        return _has_positive_suite_marker(node.body, negated=negated)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _has_positive_suite_marker(node.operand, negated=not negated)
    if isinstance(node, ast.BoolOp):
        return any(
            _has_positive_suite_marker(value, negated=negated) for value in node.values
        )
    if isinstance(node, ast.Name):
        return not negated and node.id in _PYTEST_SUITE_MARKERS
    return False


def _marker_expression_selects_e2e_or_dom(words: list[str]) -> bool:
    expression = " ".join(words)
    if not expression:
        return False
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return False
    return _has_positive_suite_marker(tree)


def _pytest_targets_e2e_or_dom(pytest_args: list[str]) -> bool:
    """True when pytest selects the e2e or dom suite by path or marker."""
    index = 0
    while index < len(pytest_args):
        token = pytest_args[index]
        if token in _PYTEST_PATH_EXCLUSION_FLAGS:
            index += 2
            continue
        if token == "-m" or (token.startswith("-m") and not token.startswith("--")):
            expr_words: list[str] = []
            if len(token) > 2:
                expr_words.append(token[2:])
            index += 1
            while index < len(pytest_args):
                word = pytest_args[index]
                if word.startswith("-") or "/" in word or ".py" in word:
                    break
                expr_words.append(word)
                index += 1
            if _marker_expression_selects_e2e_or_dom(expr_words):
                return True
            continue
        if not token.startswith("-") and _PYTEST_SUITE_PATH.search(token):
            return True
        index += 1
    return False


def _unwrap_uv_run(args: list[str]) -> list[str] | None:
    """Return the command tokens after `uv run [options...]`, or None."""
    if not args or args[0] != "run":
        return None
    index = 1
    while index < len(args):
        token = args[index]
        if token == "--":
            return args[index + 1 :]
        if token in _UV_RUN_VALUE_FLAGS:
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        return args[index:]
    return None


def _is_stray_gate_command(tokens: list[str]) -> bool:
    """True when argv tokens (without pid) are a competing gate or browser suite."""
    if len(tokens) < 2:
        return False
    executable = os.path.basename(tokens[0])
    args = tokens[1:]
    if executable in {"make", "gmake"}:
        return args[0].split("-", 1)[0] in {"e2e", "test", "gate"}
    if executable == "uv":
        inner = _unwrap_uv_run(args)
        return bool(inner) and _is_stray_gate_command(inner)
    if executable in _PYTEST_EXECUTABLES:
        return _pytest_targets_e2e_or_dom(args)
    if not _PYTHON_EXECUTABLE.fullmatch(executable):
        return False
    index = 0
    while index < len(args):
        token = args[index]
        if token == "-c":
            return False
        if token == "-m":
            return (
                index + 1 < len(args)
                and args[index + 1] == "pytest"
                and _pytest_targets_e2e_or_dom(args[index + 2 :])
            )
        if token in _PYTHON_VALUE_FLAGS:
            index += 2
            continue
        if token == "--":
            index += 1
            break
        if token.startswith("-"):
            index += 1
            continue
        break
    if index >= len(args):
        return False
    entry = os.path.basename(args[index])
    if entry in _GATE_SCRIPTS:
        return True
    if entry in _PYTEST_EXECUTABLES:
        return _pytest_targets_e2e_or_dom(args[index + 1 :])
    return False


def _stray_gate() -> PreflightResult:
    result = _run(["ps", "-ww", "-axo", "pid=,args="])
    if result.returncode:
        return PreflightResult(False, f"cannot list gate processes: {result.stderr.strip()}")
    ancestors = _ancestor_process_ids()
    stray: list[str] = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) < 3 or not fields[0].isdigit():
            continue
        if int(fields[0]) in ancestors:
            continue
        if _is_stray_gate_command(fields[1:]):
            stray.append(line.strip())
    if stray:
        return PreflightResult(False, "prior gate process: " + "; ".join(stray))
    return PreflightResult(True, "no stray gate/test process")


def _profile_holder() -> PreflightResult:
    """Refuse to start while anything still has the persistent e2e profile open.

    The symptom this prevents is not a red test but a dead one: the launch
    blocks on the profile's singleton lock and the shard burns its whole
    timeout before any assertion runs.
    """
    result = _run(["pgrep", "-fl", E2E_PROFILE_MARK])
    ancestors = _ancestor_process_ids()
    holders: list[str] = []
    for line in result.stdout.splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or not fields[0].isdigit():
            continue
        if int(fields[0]) in ancestors:
            continue
        if "pgrep" in fields[1]:
            continue
        holders.append(line.strip())
    if holders:
        return PreflightResult(
            False, "still holding the e2e profile: " + "; ".join(holders)
        )
    return PreflightResult(True, "nothing holding the e2e profile")


type NamedCheck = tuple[str, PreflightResult]


def _run_checks() -> tuple[NamedCheck, ...]:
    """Run each host pre-flight probe exactly once."""
    return (
        ("Ollama", _probe_ollama()),
        ("competing GUI", _competing_gui()),
        ("competing non-GUI", _competing_nongui()),
        ("stray gate", _stray_gate()),
        ("container uptime", _container_uptime()),
        ("e2e profile", _profile_holder()),
    )


def _summarize(checks: tuple[NamedCheck, ...]) -> PreflightResult:
    failures = [result for _, result in checks if not result.ok]
    if failures:
        return PreflightResult(False, "; ".join(c.detail for c in failures))
    return PreflightResult(True, "no correctness precondition violated")


def check() -> PreflightResult:
    """Return the aggregate quiet-host pre-flight result."""
    return _summarize(_run_checks())


def main() -> int:
    print(f"=== PRE-FLIGHT @ {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===")
    checks = _run_checks()
    result = _summarize(checks)
    for label, probe in checks:
        print(f"-- {label}: {probe.detail}")
    if result.ok:
        print("=== PRE-FLIGHT: PASS ===")
        return 0
    print(f"=== PRE-FLIGHT: BLOCK — {result.detail} ===")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
