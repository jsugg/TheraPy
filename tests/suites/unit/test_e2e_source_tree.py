"""An isolated e2e server named a source tree runs that tree in every process, or the run says so.

The stand-in for the container is the host interpreter: `therapy` is importable
there from this checkout, as it is from the mounted checkout in the container,
so a process that falls back to "the default tree" imports this one.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO, cast

import pytest

from tests.utils import (
    e2e_source,
    e2e_source_witness,
    gate_void,
    isolated_server,
    marker_processes,
)

_SELECTED = 'WHERE = "selected"\n'


def _git(tree: Path, *arguments: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
    result = subprocess.run(
        ["git", "-C", str(tree), *identity, *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A checkout whose `src/therapy` says it is the selected one."""
    root = tmp_path / "checkout"
    package = root / "src" / "therapy"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(_SELECTED, encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "note.txt").write_text("committed\n", encoding="utf-8")
    (root / "scripts").mkdir()
    (root / "scripts" / "watchdog.py").write_text("# supervises\n", encoding="utf-8")
    (root / "uv.lock").write_text("locked = 1\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "selected")
    return root


@pytest.fixture(autouse=True)
def harness(tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The checkout the lane runs from: a clone of the tree, at the same commit."""
    clone = tmp_path / "harness"
    subprocess.run(["git", "clone", "-q", str(tree), str(clone)], check=True)
    monkeypatch.setattr(e2e_source, "_HERE", clone)
    return clone


def _select(tree: Path, scratch: Path, **extra: str) -> e2e_source.Selection:
    selection = e2e_source.select(scratch, {e2e_source.SOURCE_ENV: str(tree), **extra})
    assert selection is not None
    return selection


def test_no_tree_is_selected_unless_one_is_named(tmp_path: Path) -> None:
    assert e2e_source.select(tmp_path, {}) is None
    assert not (tmp_path / e2e_source.COPIES).exists()


def test_the_named_tree_is_copied_once_at_its_commit(
    tree: Path, tmp_path: Path
) -> None:
    (tree / "tests" / "note.txt").write_text("changed outside src\n", encoding="utf-8")
    commit = _git(tree, "rev-parse", "HEAD")

    selection = _select(tree, tmp_path / "scratch")

    assert (selection.commit, selection.dirty, selection.key) == (
        commit,
        (),
        commit[:12],
    )
    assert selection.root == tmp_path / "scratch" / e2e_source.COPIES / commit[:12]
    copied = selection.root / "src" / "therapy" / "__init__.py"
    assert copied.read_text(encoding="utf-8") == _SELECTED
    assert (selection.inputs_differ, selection.inputs_fault()) == ((), None)
    stamp = copied.stat().st_mtime_ns
    assert _select(tree, tmp_path / "scratch").root == selection.root
    assert copied.stat().st_mtime_ns == stamp, "the same commit was copied twice"


def test_a_tree_with_uncommitted_source_is_refused_by_name(
    tree: Path, tmp_path: Path
) -> None:
    (tree / "src" / "therapy" / "__init__.py").write_text(
        'WHERE = "edited"\n', encoding="utf-8"
    )
    (tree / "src" / "therapy" / "new.py").write_text("", encoding="utf-8")

    with pytest.raises(RuntimeError) as refused:
        _select(tree, tmp_path / "scratch")

    message = str(refused.value)
    assert "src/therapy/__init__.py" in message
    assert "src/therapy/new.py" in message
    assert e2e_source.DIRTY_ENV in message
    assert not (tmp_path / "scratch" / e2e_source.COPIES).exists()


def test_a_tree_with_uncommitted_source_runs_as_it_stands_when_told(
    tree: Path, tmp_path: Path
) -> None:
    (tree / "src" / "therapy" / "__init__.py").write_text(
        'WHERE = "edited"\n', encoding="utf-8"
    )
    (tree / "src" / "therapy" / "new.py").write_text("", encoding="utf-8")

    selection = _select(tree, tmp_path / "scratch", **{e2e_source.DIRTY_ENV: "1"})

    assert selection.key.startswith(f"{selection.commit[:12]}-dirty-")
    assert sorted(name.split()[-1] for name in selection.dirty) == [
        "src/therapy/__init__.py",
        "src/therapy/new.py",
    ]
    package = selection.root / "src" / "therapy"
    assert (package / "__init__.py").read_text(encoding="utf-8") == 'WHERE = "edited"\n'
    assert (package / "new.py").is_file()


def test_a_copy_changed_after_it_was_made_is_refused(
    tree: Path, tmp_path: Path
) -> None:
    """Mutation: reuse a copy without comparing it with what was copied -> RED, it is run."""
    selection = _select(tree, tmp_path / "scratch")
    (selection.root / "src" / "therapy" / "__init__.py").write_text(
        'WHERE = "edited in the copy"\n', encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="no longer the source that was copied"):
        _select(tree, tmp_path / "scratch")


def test_a_file_added_to_a_copy_is_refused(tree: Path, tmp_path: Path) -> None:
    selection = _select(tree, tmp_path / "scratch")
    (selection.root / "src" / "therapy" / "extra.py").write_text("", encoding="utf-8")

    with pytest.raises(RuntimeError, match=str(selection.root)):
        _select(tree, tmp_path / "scratch")


def _commit(tree: Path, files: dict[str, str]) -> None:
    for name, body in files.items():
        (tree / name).write_text(body, encoding="utf-8")
    _git(tree, "add", "-A")
    _git(tree, "commit", "-q", "-m", "changed")


def test_a_tree_whose_lock_or_watchdog_differs_from_the_harness_is_named(
    tree: Path, harness: Path, tmp_path: Path
) -> None:
    """RED at 2131c43: only `src` was looked at, so such a tree ran and was vouched for.

    Mutation: compare nothing outside `src` -> RED, no path is named.
    """
    _commit(tree, {"uv.lock": "locked = 2\n", "scripts/watchdog.py": "# other\n"})
    _git(harness, "fetch", "-q", "origin")

    selection = _select(tree, tmp_path / "scratch")

    assert selection.inputs_differ == ("scripts/watchdog.py", "uv.lock")
    fault = selection.inputs_fault()
    assert fault is not None
    assert "scripts/watchdog.py, uv.lock" in fault


def test_a_harness_edit_to_what_a_server_runs_counts_as_a_difference(
    tree: Path, harness: Path, tmp_path: Path
) -> None:
    """The container mounts the harness's working tree, not its commit."""
    (harness / "uv.lock").write_text("locked = 3\n", encoding="utf-8")

    assert _select(tree, tmp_path / "scratch").inputs_differ == ("uv.lock",)


def test_an_uncommitted_edit_in_the_tree_to_what_a_server_runs_counts_too(
    tree: Path, tmp_path: Path
) -> None:
    (tree / "scripts" / "watchdog.py").write_text("# edited\n", encoding="utf-8")

    assert _select(tree, tmp_path / "scratch").inputs_differ == ("scripts/watchdog.py",)


def test_a_tree_the_harness_cannot_compare_with_is_not_vouched_for(
    tree: Path, tmp_path: Path
) -> None:
    """The harness checkout does not hold the tree's commit."""
    _commit(tree, {"tests/note.txt": "a commit the harness never fetched\n"})

    selection = _select(tree, tmp_path / "scratch")

    assert selection.inputs_differ is None
    fault = selection.inputs_fault()
    assert fault is not None
    assert "could not be compared" in fault


def test_a_later_process_given_the_same_pid_adds_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: name a record by its pid alone -> RED, the first record is replaced."""
    witness = hashlib.sha256(Path(e2e_source_witness.__file__).read_bytes()).hexdigest()
    starts = iter([7, 8])
    monkeypatch.setattr(e2e_source_witness, "_starttime", lambda: next(starts))

    e2e_source_witness._record(str(tmp_path), "/app/src/therapy/__init__.py")  # pyright: ignore[reportPrivateUsage]
    e2e_source_witness._record(str(tmp_path), "/copy/src/therapy/__init__.py")  # pyright: ignore[reportPrivateUsage]

    records = marker_processes.source_sample(
        "none", tmp_path, proc=tmp_path / "no-proc"
    )["records"]
    argv = [
        item.decode()
        for item in Path("/proc/self/cmdline").read_bytes().split(b"\0")
        if item
    ]
    assert sorted(
        cast("list[dict[str, object]]", records),
        key=lambda record: str(record["starttime"]),
    ) == [
        {
            "pid": os.getpid(),
            "starttime": 7,
            "origin": "/app/src/therapy/__init__.py",
            "argv": argv,
            "witness_sha256": witness,
        },
        {
            "pid": os.getpid(),
            "starttime": 8,
            "origin": "/copy/src/therapy/__init__.py",
            "argv": argv,
            "witness_sha256": witness,
        },
    ]


def _cpus_allowed() -> str:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return line.split(":", 1)[1].strip()
    raise AssertionError("no Cpus_allowed_list")


def test_a_main_records_the_startup_attempt_it_announces(
    tree: Path, tmp_path: Path
) -> None:
    """Only the process that sets the attempt records it; a child born with one does not.

    Each import record also carries its process's own command line, which is
    what names its role, and the hash of the witness copy that wrote it, taken
    by that copy in the process that ran it.

    Mutation: hash the harness's witness in the harness -> a changed copy goes unseen -> RED.
    """
    selection = _select(tree, tmp_path / "scratch")
    data_dir = tmp_path / "supervised-fault-abc"
    data_dir.mkdir()
    selection.install_witness(data_dir)
    installed = data_dir / e2e_source.WITNESS / "sitecustomize.py"
    installed.write_text(
        installed.read_text(encoding="utf-8") + "# this copy, not the harness's\n",
        encoding="utf-8",
    )
    copy = hashlib.sha256(installed.read_bytes()).hexdigest()
    env = {"PATH": os.environ["PATH"], **selection.server_env(str, data_dir)}
    child = "import os, therapy; os.environ['THERAPY_E2E_STARTUP_ATTEMPT'] = 'other'"
    main = (
        "import os, subprocess, sys, therapy\n"
        "os.environ['THERAPY_E2E_STARTUP_ATTEMPT'] = 'attempt-1'\n"
        f"subprocess.run([sys.executable, '-c', {child!r}], check=True)\n"
        "print(os.getpid())\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", main],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    imports = data_dir / e2e_source.IMPORTS
    (record_path,) = (imports / e2e_source_witness.INCARNATIONS).glob("*.json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    pid = int(result.stdout)
    assert record_path.name == f"{pid}-{record['starttime']}.json"
    assert record == {
        "pid": pid,
        "starttime": record["starttime"],
        "attempt": "attempt-1",
        "argv": [sys.executable, "-c", main],
        "cpus": _cpus_allowed(),
        "witness_sha256": copy,
    }
    argvs = sorted(
        json.loads(path.read_text(encoding="utf-8"))["argv"]
        for path in imports.glob("*.json")
    )
    assert argvs == sorted(
        [[sys.executable, "-c", main], [sys.executable, "-c", child]]
    )
    assert {
        json.loads(path.read_text(encoding="utf-8"))["witness_sha256"]
        for path in imports.glob("*.json")
    } == {copy}


def _run_a_server(
    selection: e2e_source.Selection, data_dir: Path, *, worker_path: str | None
) -> dict[str, object]:
    """A parent that imports `therapy` and starts one child that does; what each recorded."""
    selection.install_witness(data_dir)
    env = {
        "PATH": os.environ["PATH"],
        **selection.server_env(str, data_dir),
    }
    worker_env = env if worker_path is None else {**env, "PYTHONPATH": worker_path}
    parent = (
        "import json, subprocess, sys, therapy\n"
        "subprocess.run([sys.executable, '-c', 'import therapy'],"
        " env=json.loads(sys.argv[1]), check=True)\n"
    )
    subprocess.run(
        [sys.executable, "-c", parent, json.dumps(worker_env)], env=env, check=True
    )
    return marker_processes.source_sample(
        "no-live-process", data_dir / e2e_source.IMPORTS, proc=data_dir / "no-proc"
    )


def test_every_process_started_on_the_tree_records_importing_it(
    tree: Path, tmp_path: Path
) -> None:
    """RED before the knob: nothing put the copy on the path, so no process ran it.

    Mutation: leave the copy's `src` off the server's `PYTHONPATH` -> RED, both
    records name this checkout.
    """
    selection = _select(tree, tmp_path / "scratch")
    data_dir = tmp_path / "real-voice-abc"
    data_dir.mkdir()

    inspected = _run_a_server(selection, data_dir, worker_path=None)

    expected = str(selection.root / "src")
    records = cast("list[dict[str, object]]", inspected["records"])
    assert [record["origin"] for record in records] == [
        f"{expected}/therapy/__init__.py"
    ] * 2
    assert e2e_source.faults(expected, inspected, require_server=False) == []


def test_a_worker_that_inherits_the_default_tree_makes_the_run_mis_sourced(
    tree: Path, tmp_path: Path
) -> None:
    """The server ran the selected tree; the process it started imported this checkout.

    Mutation: judge only the server's own record -> RED, no fault is found.
    """
    selection = _select(tree, tmp_path / "scratch")
    data_dir = tmp_path / "real-voice-abc"
    data_dir.mkdir()

    inspected = _run_a_server(
        selection, data_dir, worker_path=str(data_dir / e2e_source.WITNESS)
    )

    (fault,) = e2e_source.faults(
        str(selection.root / "src"), inspected, require_server=False
    )
    here = Path(__file__).resolve().parents[3] / "src" / "therapy" / "__init__.py"
    assert fault.endswith(f"imported therapy from {here}")


_SRC = "/e2e-tmp/e2e-source/abc/src"


def _record(
    pid: int, starttime: int = 7, origin: str = f"{_SRC}/therapy/__init__.py"
) -> dict[str, object]:
    return {"pid": pid, "starttime": starttime, "origin": origin}


def _process(pid: int, role: str, starttime: int = 7) -> dict[str, object]:
    return {"pid": pid, "starttime": starttime, "role": role}


def _faults(
    processes: Sequence[dict[str, object]], records: Sequence[dict[str, object]]
) -> list[str]:
    inspected = {"processes": list(processes), "records": list(records)}
    return e2e_source.faults(_SRC, inspected, require_server=True)


_SERVER = [
    _process(1, "launcher"),
    _process(2, "server"),
    _process(3, "inference"),
    _process(4, "worker-1"),
    _process(5, "worker-1.child"),
]


def test_a_server_whose_every_process_ran_the_tree_has_no_fault() -> None:
    assert _faults(_SERVER, [_record(2), _record(3), _record(4)]) == []


@pytest.mark.parametrize(
    ("records", "fault"),
    [
        (
            [_record(2), _record(3), _record(4, origin="/app/src/therapy/__init__.py")],
            "pid 4 imported therapy from /app/src/therapy/__init__.py",
        ),
        (
            [_record(2), _record(3)],
            "worker-1 (pid 4) left no record of where it imported therapy from",
        ),
        (
            [_record(2), _record(3, starttime=1), _record(4)],
            "inference (pid 3) left no record of where it imported therapy from",
        ),
        (
            [
                _record(2),
                _record(3),
                _record(4),
                _record(5, origin="/app/src/therapy/__init__.py"),
            ],
            "pid 5 imported therapy from /app/src/therapy/__init__.py",
        ),
    ],
    ids=[
        "worker_on_the_mounted_tree",
        "worker_unrecorded",
        "a_pid_reused",
        "helper_on_the_mounted_tree",
    ],
)
def test_one_process_off_the_tree_is_named(
    records: list[dict[str, object]], fault: str
) -> None:
    assert _faults(_SERVER, records) == [fault]


def test_a_supervisor_is_vouched_for_like_the_processes_it_starts() -> None:
    """`scripts/watchdog.py` imports `therapy.observability`, so it leaves a record."""
    supervised = [_process(1, "supervisor"), _process(2, "server")]

    assert _faults(supervised, [_record(1), _record(2)]) == []
    assert _faults(supervised, [_record(2)]) == [
        "supervisor (pid 1) left no record of where it imported therapy from"
    ]


def test_a_server_that_cannot_be_seen_is_not_vouched_for() -> None:
    assert _faults([], []) == [
        "no live server process was found to vouch for",
        "no process recorded where it imported therapy from",
    ]


class _Server:
    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        return None


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    tree: Path,
    scratch: Path,
    *inspections: Mapping[str, object] | None,
) -> tuple[Iterator[str], list[dict[str, str]], Path]:
    """`_serve_isolated` on `tree`, with docker stood in for; the env each launch was given.

    `inspections` answer the harness's looks at the server's processes, in
    order; the last answers every later look.
    """
    launched: list[dict[str, str]] = []
    looks = list(inspections)

    start = subprocess.Popen

    def spawn(args: Sequence[str], **options: Any) -> Any:
        if list(args[:2]) != ["docker", "compose"]:
            return start(args, **options)  # git, selecting the tree
        launched.append(
            dict(
                args[index + 1].split("=", 1)
                for index, flag in enumerate(args[:-1])
                if flag == "-e" and "=" in args[index + 1]
            )
        )
        return _Server()

    def in_container(path: Path) -> str:
        return f"/e2e-tmp/{path.relative_to(scratch)}"

    def nothing(*_: object, **__: object) -> None:
        return None

    def inspect(*arguments: str) -> dict[str, object] | None:
        assert arguments[0] == "sources"
        inspected = looks.pop(0) if len(looks) > 1 else looks[0]
        return None if inspected is None else dict(inspected)

    def stop(marker: str, server_log: TextIO | None = None) -> bool:
        return True

    monkeypatch.setenv(e2e_source.SOURCE_ENV, str(tree))
    monkeypatch.setattr(isolated_server, "_SCRATCH_ROOT", scratch)
    monkeypatch.setattr(isolated_server, "_free_port", lambda: 8_100)
    monkeypatch.setattr(isolated_server, "_in_container", in_container)
    monkeypatch.setattr(isolated_server, "_server_cpu_prefix", lambda: list[str]())
    monkeypatch.setattr(isolated_server.subprocess, "Popen", spawn)
    monkeypatch.setattr(isolated_server, "_check_image_environment", nothing)
    monkeypatch.setattr(isolated_server, "_await_health", nothing)
    monkeypatch.setattr(isolated_server, "_inspected_object", inspect)
    monkeypatch.setattr(isolated_server, "_stop_container_server", stop)
    for name in (
        "THERAPY_E2E_RESOURCE_ARM",
        "THERAPY_E2E_SERVER_CPUS",
        "THERAPY_DUMP_HELD_TURNS",
    ):
        monkeypatch.delenv(name, raising=False)
    data_dir = scratch / "real-voice-abc"
    data_dir.mkdir(parents=True)
    server = isolated_server._serve_isolated(data_dir, log_path=data_dir / "server.log")
    return server, launched, data_dir


def test_a_server_named_a_tree_is_launched_on_its_copy_and_vouched_for(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _git(tree, "rev-parse", "HEAD")[:12]
    src = f"/e2e-tmp/{e2e_source.COPIES}/{key}/src"
    inspected = {
        "processes": [_process(2, "server")],
        "records": [_record(2, origin=f"{src}/therapy/__init__.py")],
    }
    server, launched, data_dir = _serve(
        monkeypatch, tree, tmp_path / "scratch", inspected
    )

    next(server)
    assert next(server, None) is None

    (env,) = launched
    assert env["PYTHONPATH"] == f"/e2e-tmp/real-voice-abc/{e2e_source.WITNESS}:{src}"
    assert (data_dir / e2e_source.WITNESS / "sitecustomize.py").read_bytes() == Path(
        e2e_source_witness.__file__
    ).read_bytes()
    assert (
        env[e2e_source_witness.IMPORTS_ENV]
        == f"/e2e-tmp/real-voice-abc/{e2e_source.IMPORTS}"
    )
    evidence = json.loads((data_dir / "source-tree.json").read_text(encoding="utf-8"))
    assert (evidence["copy"], evidence["faults"]) == (src, [])
    assert evidence["runtime_inputs"] == {
        "compared": list(e2e_source.RUNTIME_INPUTS),
        "differ_from_harness": [],
    }
    assert f"source {key} from {tree}: 1 live processes, all on it" in (
        data_dir / "server.log"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize("seen", ["the_mounted_tree", "nothing"])
def test_a_server_that_ran_another_tree_never_serves_a_test(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seen: str
) -> None:
    """Setup declares a setup void, so no test body runs against the wrong source.

    Mutations: do not judge the server before handing it out -> RED, it serves;
    fail setup with a plain error -> RED, the run would read as a red.
    """
    inspected = (
        {
            "processes": [_process(2, "server")],
            "records": [_record(2, origin="/app/src/therapy/__init__.py")],
        }
        if seen == "the_mounted_tree"
        else None
    )
    server, _, data_dir = _serve(monkeypatch, tree, tmp_path / "scratch", inspected)

    with pytest.raises(pytest.fail.Exception) as void:
        next(server)

    declaration = gate_void.declaration_of(void.value)
    assert declaration is not None
    assert (declaration.kind, declaration.rule.void_class) == ("source", "setup")
    assert str(void.value).startswith(
        "VOID_SOURCE MIS-SOURCED, not a result: real-voice-abc"
    )
    assert declaration.record.parent == tmp_path / "scratch" / "gate-void"
    assert declaration.record.is_file()

    evidence = json.loads((data_dir / "source-tree.json").read_text(encoding="utf-8"))
    assert evidence["faults"] == (
        ["pid 2 imported therapy from /app/src/therapy/__init__.py"]
        if seen == "the_mounted_tree"
        else ["its processes could not be inspected"]
    )


def test_a_tree_that_differs_outside_src_never_starts_a_server(
    tree: Path, harness: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its `src` would run on the harness checkout's lock file: a setup void, named.

    Mutation: start the server whatever the comparison says -> RED, it launches.
    """
    _commit(tree, {"uv.lock": "locked = 2\n"})
    _git(harness, "fetch", "-q", "origin")
    server, launched, data_dir = _serve(monkeypatch, tree, tmp_path / "scratch", None)

    with pytest.raises(pytest.fail.Exception) as void:
        next(server)

    declaration = gate_void.declaration_of(void.value)
    assert declaration is not None
    assert declaration.kind == "source"
    assert "harness checkout's uv.lock" in str(void.value)
    assert launched == []
    evidence = json.loads((data_dir / "source-tree.json").read_text(encoding="utf-8"))
    assert evidence["runtime_inputs"]["differ_from_harness"] == ["uv.lock"]
    assert len(evidence["faults"]) == 1


def test_a_worker_respawned_on_the_mounted_tree_after_the_handout_fails_the_run(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every process was on the tree when the server was handed out; one is not at teardown.

    Mutation: do not look again at teardown -> RED, the run ends clean.
    """
    key = _git(tree, "rev-parse", "HEAD")[:12]
    on_the_tree = _record(
        2, origin=f"/e2e-tmp/{e2e_source.COPIES}/{key}/src/therapy/__init__.py"
    )
    handed_out = {"processes": [_process(2, "server")], "records": [on_the_tree]}
    at_teardown = {
        "processes": [_process(2, "server"), _process(9, "worker-1")],
        "records": [on_the_tree, _record(9, origin="/app/src/therapy/__init__.py")],
    }
    server, _, data_dir = _serve(
        monkeypatch, tree, tmp_path / "scratch", handed_out, at_teardown
    )
    next(server)

    with pytest.raises(RuntimeError, match="MIS-SOURCED, not a result: real-voice-abc"):
        next(server, None)

    evidence = json.loads((data_dir / "source-tree.json").read_text(encoding="utf-8"))
    assert evidence["faults"] == [
        "pid 9 imported therapy from /app/src/therapy/__init__.py"
    ]
