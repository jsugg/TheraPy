"""Fake-only controls for the queued-clock isolated-source controller.

Nothing here starts a server, a container, a model or the carrier. The one real
process is a host interpreter importing a throwaway package, which is how the
import witness is shown to report the code a process executes rather than the
bytes that happen to be on disk.
"""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import py_compile
import shutil
import subprocess
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Never, cast

import pytest

from tests.scripts import run_queued_clock_control as control
from tests.suites.e2e.queued_voice_server import QUEUED_VOICE_FAULT_ENV
from tests.utils import (
    isolated_server,
    queued_clock_import_witness,
    queued_clock_process_census,
)
from tests.utils import queued_clock_isolation_pytest as plugin
from tests.utils.queued_clock_import_witness import WITNESS_DIR_ENV
from tests.utils.queued_clock_isolation import (
    AUTHORIZES,
    AUTHORIZES_RESTORED,
    LAUNCH_REFUSAL_NAME,
    MANIFEST_NAME,
    PIPELINE,
    RECORDS_DIR,
    RESTORED_DIR,
    SELECTION_COMPLETION_NAME,
    SELECTION_NAME,
    SESSION_CLAIM_NAME,
    SNAPSHOT_DIR,
    Edit,
    IsolationRefused,
    apply_declared_edit,
    census,
    census_problems,
    load_manifest,
    make_snapshot,
    parse_serving,
    plan_sha256,
    read_witness_records,
    require_snapshot,
    snapshot_problems,
    tree_sha256,
    witness_problems,
)

_BASELINE = (
    b"def note(phase, clock):\n"
    b"    if phase == 'running':\n"
    b"        clock.resume()\n"
    b"    else:\n"
    b"        clock.pause()\n"
)
_OLD = b"    else:\n        clock.pause()\n"
_NEW = b"    else:\n        pass\n"
_EDIT = Edit(
    PIPELINE,
    _OLD,
    _NEW,
    hashlib.sha256(_BASELINE).hexdigest(),
    hashlib.sha256(_BASELINE.replace(_OLD, _NEW)).hexdigest(),
)
_RESTORED = Edit(
    PIPELINE,
    b"",
    b"",
    _EDIT.baseline_sha256,
    _EDIT.baseline_sha256,
    mode="restored",
    snapshot_dir=RESTORED_DIR,
)
_WITNESS_SOURCE = Path(queued_clock_import_witness.__file__)


def _package(root: Path) -> Path:
    """A small stand-in for `src/therapy`, caches and a binary asset included."""
    files: dict[str, bytes] = {
        "__init__.py": b"",
        "integrations/__init__.py": b"",
        "integrations/pipecat/__init__.py": b"",
        PIPELINE: _BASELINE,
        "server/static/app.js": b"console.log('static');\n",
        "server/static/icon.png": bytes(range(256)),
        "__pycache__/__init__.cpython-312.pyc": b"cache",
        ".DS_Store": b"finder",
    }
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def _snapshot(
    tmp_path: Path, edit: Edit = _EDIT
) -> tuple[Path, Path, dict[str, object]]:
    canonical = _package(tmp_path / "repo/src/therapy")
    packet = tmp_path / "packet"
    manifest = make_snapshot(
        canonical,
        packet,
        expected_tree_sha256=tree_sha256(census(canonical, strict=False)),
        witness_source=_WITNESS_SOURCE,
        edit=edit,
    )
    return canonical, packet, manifest


# --- snapshot and manifest ---------------------------------------------------


def test_the_snapshot_is_every_source_file_with_exactly_the_declared_edit(
    tmp_path: Path,
) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    copied = packet / SNAPSHOT_DIR / "therapy"

    assert manifest["differing"] == [PIPELINE]
    assert (copied / PIPELINE).read_bytes() == _BASELINE.replace(_OLD, _NEW)
    assert (canonical / PIPELINE).read_bytes() == _BASELINE
    assert (copied / "server/static/icon.png").read_bytes() == bytes(range(256))
    assert sorted(census(copied, strict=True)) == [
        "__init__.py",
        "integrations/__init__.py",
        "integrations/pipecat/__init__.py",
        PIPELINE,
        "server/static/app.js",
        "server/static/icon.png",
    ]
    assert not list(copied.rglob("__pycache__"))
    assert not list(copied.rglob(".DS_Store"))
    assert all(
        path.stat().st_nlink == 1 for path in copied.rglob("*") if path.is_file()
    )
    assert load_manifest(packet) == manifest
    assert snapshot_problems(manifest, canonical, packet, _EDIT) == []


def test_an_extra_snapshot_file_is_refused(tmp_path: Path) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    (packet / SNAPSHOT_DIR / "therapy/extra.py").write_bytes(b"x = 1\n")

    with pytest.raises(IsolationRefused, match=r"extra\.py"):
        require_snapshot(manifest, canonical, packet, _EDIT)


def test_a_missing_snapshot_file_is_refused(tmp_path: Path) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    (packet / SNAPSHOT_DIR / "therapy/server/static/app.js").unlink()

    with pytest.raises(IsolationRefused, match=r"app\.js"):
        require_snapshot(manifest, canonical, packet, _EDIT)


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("server/static/app.js", b"console.log('second edit');\n"),
        (PIPELINE, _BASELINE.replace(_OLD, _NEW).replace(b"resume", b"pause")),
    ],
    ids=["another-file", "same-file"],
)
def test_a_second_edit_is_refused(tmp_path: Path, name: str, data: bytes) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    (packet / SNAPSHOT_DIR / "therapy" / name).write_bytes(data)

    with pytest.raises(IsolationRefused, match=name.rsplit("/", 1)[-1]):
        require_snapshot(manifest, canonical, packet, _EDIT)


def test_a_snapshot_symlink_is_refused_not_followed(tmp_path: Path) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    target = packet / SNAPSHOT_DIR / "therapy/server/static/app.js"
    target.unlink()
    target.symlink_to(canonical / "server/static/app.js")

    with pytest.raises(IsolationRefused, match="symlink"):
        require_snapshot(manifest, canonical, packet, _EDIT)


def test_a_snapshot_hard_link_is_refused(tmp_path: Path) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    target = packet / SNAPSHOT_DIR / "therapy/server/static/app.js"
    target.unlink()
    os.link(canonical / "server/static/app.js", target)

    with pytest.raises(IsolationRefused, match="hard link"):
        require_snapshot(manifest, canonical, packet, _EDIT)


@pytest.mark.parametrize(
    "name",
    ["integrations/__pycache__/x.cpython-312.pyc", "integrations/stale.pyc"],
    ids=["cache-directory", "stray-bytecode"],
)
def test_snapshot_bytecode_is_refused(tmp_path: Path, name: str) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    bytecode = packet / SNAPSHOT_DIR / "therapy" / name
    bytecode.parent.mkdir(exist_ok=True)
    bytecode.write_bytes(b"stale")

    with pytest.raises(IsolationRefused, match="cache or bytecode"):
        require_snapshot(manifest, canonical, packet, _EDIT)


def test_another_importable_beside_the_snapshot_package_is_refused(
    tmp_path: Path,
) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    shadow = packet / SNAPSHOT_DIR / "pipecat"
    shadow.mkdir()
    (shadow / "__init__.py").write_bytes(b"")

    with pytest.raises(IsolationRefused, match="not only therapy"):
        require_snapshot(manifest, canonical, packet, _EDIT)


def test_a_witness_that_is_not_the_pinned_one_is_refused(tmp_path: Path) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    (packet / "witness/sitecustomize.py").write_bytes(b"# says nothing\n")

    with pytest.raises(IsolationRefused, match="import witness"):
        require_snapshot(manifest, canonical, packet, _EDIT)


def test_canonical_source_changing_after_the_snapshot_is_refused(
    tmp_path: Path,
) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    (canonical / "server/static/app.js").write_bytes(b"console.log('drift');\n")

    with pytest.raises(IsolationRefused, match="canonical"):
        require_snapshot(manifest, canonical, packet, _EDIT)


def test_canonical_source_off_its_expected_baseline_makes_no_packet(
    tmp_path: Path,
) -> None:
    canonical = _package(tmp_path / "repo/src/therapy")
    packet = tmp_path / "packet"

    with pytest.raises(IsolationRefused, match="expected baseline"):
        make_snapshot(
            canonical,
            packet,
            expected_tree_sha256="0" * 64,
            witness_source=_WITNESS_SOURCE,
            edit=_EDIT,
        )
    assert not packet.exists()


def test_a_canonical_symlink_makes_no_packet(tmp_path: Path) -> None:
    canonical = _package(tmp_path / "repo/src/therapy")
    (canonical / "linked.py").symlink_to(canonical / "__init__.py")
    packet = tmp_path / "packet"

    with pytest.raises(IsolationRefused, match="symlink"):
        make_snapshot(
            canonical,
            packet,
            expected_tree_sha256="0" * 64,
            witness_source=_WITNESS_SOURCE,
            edit=_EDIT,
        )
    assert not packet.exists()


def test_an_existing_packet_is_a_spent_attempt(tmp_path: Path) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    before = (packet / MANIFEST_NAME).read_bytes()

    with pytest.raises(IsolationRefused, match="already exists"):
        make_snapshot(
            canonical,
            packet,
            expected_tree_sha256=str(manifest["canonical_tree_sha256"]),
            witness_source=_WITNESS_SOURCE,
            edit=_EDIT,
        )
    assert (packet / MANIFEST_NAME).read_bytes() == before


@pytest.mark.parametrize(
    "baseline",
    [_BASELINE.replace(_OLD, b""), _BASELINE + _OLD],
    ids=["anchor-absent", "anchor-twice"],
)
def test_an_edit_that_does_not_apply_exactly_once_is_refused(baseline: bytes) -> None:
    with pytest.raises(IsolationRefused, match="exactly once"):
        apply_declared_edit(baseline, _EDIT)


def test_a_restored_snapshot_is_canonical_with_no_edit_at_all(tmp_path: Path) -> None:
    canonical, packet, manifest = _snapshot(tmp_path, _RESTORED)
    copied = packet / RESTORED_DIR / "therapy"

    assert manifest["mode"] == "restored"
    assert manifest["differing"] == []
    assert (copied / PIPELINE).read_bytes() == _BASELINE
    assert census(copied, strict=True) == census(canonical, strict=False)
    assert not (packet / SNAPSHOT_DIR).exists()
    assert snapshot_problems(manifest, canonical, packet, _RESTORED) == []

    (copied / PIPELINE).write_bytes(_BASELINE.replace(_OLD, _NEW))
    with pytest.raises(IsolationRefused, match="not exactly"):
        require_snapshot(manifest, canonical, packet, _RESTORED)


def test_a_packet_is_only_checked_as_the_mode_it_declares(tmp_path: Path) -> None:
    canonical, packet, manifest = _snapshot(tmp_path)
    (packet / SNAPSHOT_DIR).rename(packet / RESTORED_DIR)
    (packet / RESTORED_DIR / "therapy" / PIPELINE).write_bytes(_BASELINE)

    with pytest.raises(IsolationRefused, match="declares mode 'mutant'"):
        require_snapshot(manifest, canonical, packet, _RESTORED)


# --- plugin selection --------------------------------------------------------

_MARKER = "queued-voice-fault-abc123"
_COMMAND = ["uv", "run", "--frozen", "python", "scripts/watchdog.py"]
_FAULT_ENV = {
    "THERAPY_E2E_STALL_FAULT": "1",
    "THERAPY_INFERENCE_HANG_SYNTHESIS_S": "90",
}


def _server_env(marker: str = _MARKER) -> dict[str, str]:
    return {
        "THERAPY_DATA_DIR": f"/e2e-tmp/{marker}",
        **_FAULT_ENV,
        "THERAPY_E2E_SERVER_ID": marker,
        "THERAPY_PORT": "8100",
    }


class _Launches:
    """Stands where `_container_launch` stands, and keeps what it was handed."""

    def __init__(self) -> None:
        self.envs: list[dict[str, str]] = []

    def __call__(
        self, env: Mapping[str, str], command: Sequence[str]
    ) -> tuple[list[str], dict[str, str]]:
        self.envs.append(dict(env))
        return isolated_server._container_launch(env, command)  # pyright: ignore[reportPrivateUsage]


_TEST_SESSION_ID = "test-session"


def _selection(
    tmp_path: Path,
    host_environ: Mapping[str, str] | None = None,
    edit: Edit = _EDIT,
) -> tuple[plugin.Selection, _Launches, Path]:
    canonical, packet, _ = _snapshot(tmp_path, edit)
    launches = _Launches()
    selection = plugin.Selection(
        packet,
        session_id=_TEST_SESSION_ID,
        original=launches,
        in_container=lambda path: "/e2e-tmp/" + path.relative_to(tmp_path).as_posix(),
        expected_command=_COMMAND,
        expected_env=_FAULT_ENV,
        canonical=canonical,
        host_environ={"HOME": "/home/x"} if host_environ is None else host_environ,
        edit=edit,
    )
    return selection, launches, packet


def test_only_the_marked_servers_exec_gains_the_snapshot(tmp_path: Path) -> None:
    selection, _, packet = _selection(tmp_path)
    host_before = dict(os.environ)
    base_argv, base_host = isolated_server._container_launch(  # pyright: ignore[reportPrivateUsage]
        _server_env(), _COMMAND
    )

    argv, host_env = selection.launch(_server_env(), _COMMAND)

    added = [
        "-e",
        "PYTHONPATH=/e2e-tmp/packet/mutant-src:/e2e-tmp/packet/witness",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        f"{WITNESS_DIR_ENV}=/e2e-tmp/packet/witness-records",
    ]
    at = base_argv.index("THERAPY_PORT=8100") + 1
    assert argv == [*base_argv[:at], *added, *base_argv[at:]]
    assert argv[argv.index("therapy") :] == ["therapy", *_COMMAND]
    assert host_env == base_host
    assert not {"PYTHONPATH", "PYTHONDONTWRITEBYTECODE", WITNESS_DIR_ENV} & set(
        host_env
    )
    assert dict(os.environ) == host_before
    recorded = json.loads((packet / SELECTION_NAME).read_text())
    assert recorded["marker"] == _MARKER
    assert recorded["argv"] == argv
    assert selection.launches == 1


def test_a_restored_packet_selects_its_own_snapshot_directory(tmp_path: Path) -> None:
    selection, _, packet = _selection(tmp_path, edit=_RESTORED)

    argv, _ = selection.launch(_server_env(), _COMMAND)

    assert "PYTHONPATH=/e2e-tmp/packet/restored-src:/e2e-tmp/packet/witness" in argv
    assert not any("mutant-src" in flag for flag in argv)
    assert json.loads((packet / SELECTION_NAME).read_text())["marker"] == _MARKER


def test_a_packet_of_no_known_mode_selects_nothing(tmp_path: Path) -> None:
    _, packet, manifest = _snapshot(tmp_path)
    original = isolated_server._container_launch  # pyright: ignore[reportPrivateUsage]
    (packet / MANIFEST_NAME).write_text(json.dumps({**manifest, "mode": "other"}))

    with (
        pytest.raises(IsolationRefused, match="no known mode"),
        plugin.selected(packet, session_id=_TEST_SESSION_ID),
    ):
        raise AssertionError("nothing may be selected")
    assert isolated_server._container_launch is original  # pyright: ignore[reportPrivateUsage]


def test_an_unrelated_server_gets_nothing_and_stops_the_run(tmp_path: Path) -> None:
    selection, launches, packet = _selection(tmp_path)

    with pytest.raises(IsolationRefused, match="not the queued-voice server"):
        selection.launch(_server_env("e2e-data-zzz"), _COMMAND)

    assert launches.envs == []
    assert selection.launches == 0
    assert not (packet / SELECTION_NAME).exists()


def test_a_second_queued_voice_server_stops_the_run(tmp_path: Path) -> None:
    selection, launches, packet = _selection(tmp_path)
    selection.launch(_server_env(), _COMMAND)
    handed = len(launches.envs)

    with pytest.raises(IsolationRefused, match="second"):
        selection.launch(_server_env("queued-voice-fault-other"), _COMMAND)

    assert len(launches.envs) == handed
    assert selection.launches == 1
    assert json.loads((packet / "launch-refusal.json").read_text()) == {
        "marker": "queued-voice-fault-other",
        "reason": "a second queued-voice server launch, 'queued-voice-fault-other'",
    }


@pytest.mark.parametrize(
    "key", ["PYTHONPATH", "PYTHONDONTWRITEBYTECODE", WITNESS_DIR_ENV]
)
def test_a_launch_already_carrying_a_selected_variable_is_refused(
    tmp_path: Path, key: str
) -> None:
    selection, launches, _ = _selection(tmp_path)

    with pytest.raises(IsolationRefused, match=key):
        selection.launch({**_server_env(), key: "/elsewhere"}, _COMMAND)

    assert launches.envs == []


def test_a_host_that_already_exports_pythonpath_is_refused(tmp_path: Path) -> None:
    selection, launches, _ = _selection(tmp_path, {"PYTHONPATH": "/host/src"})

    with pytest.raises(IsolationRefused, match="host"):
        selection.launch(_server_env(), _COMMAND)

    assert launches.envs == []


@pytest.mark.parametrize(
    ("env", "command", "reason"),
    [
        (_server_env(), ["uv", "run", "python", "-m", "therapy.server"], "command"),
        (
            {k: v for k, v in _server_env().items() if k != "THERAPY_E2E_STALL_FAULT"},
            _COMMAND,
            "THERAPY_E2E_STALL_FAULT",
        ),
        ({**_server_env(), "THERAPY_TEST_MODE": "1"}, _COMMAND, "THERAPY_TEST_MODE"),
        ({**_server_env(), "THERAPY_DATA_DIR": "/e2e-tmp/other"}, _COMMAND, "data dir"),
    ],
    ids=["bare-server", "fault-env-missing", "test-mode", "foreign-data-dir"],
)
def test_a_marked_launch_of_an_unexpected_shape_is_refused(
    tmp_path: Path, env: dict[str, str], command: list[str], reason: str
) -> None:
    selection, launches, _ = _selection(tmp_path)

    with pytest.raises(IsolationRefused, match=reason):
        selection.launch(env, command)

    assert launches.envs == []


def test_a_snapshot_changed_before_the_launch_is_refused(tmp_path: Path) -> None:
    selection, launches, packet = _selection(tmp_path)
    (packet / SNAPSHOT_DIR / "therapy/extra.py").write_bytes(b"x = 1\n")

    with pytest.raises(IsolationRefused, match=r"extra\.py"):
        selection.launch(_server_env(), _COMMAND)

    assert launches.envs == []


@pytest.mark.parametrize(
    ("meddles_with", "reason"),
    [("host", "host environment"), ("argv", "more than its own exec flags")],
)
def test_a_launch_that_changes_more_than_the_three_flags_is_refused(
    tmp_path: Path, meddles_with: str, reason: str
) -> None:
    canonical, packet, _ = _snapshot(tmp_path)

    def meddling(
        env: Mapping[str, str], command: Sequence[str]
    ) -> tuple[list[str], dict[str, str]]:
        argv, host_env = isolated_server._container_launch(env, command)  # pyright: ignore[reportPrivateUsage]
        if "PYTHONPATH" not in env:
            return argv, host_env
        if meddles_with == "host":
            return argv, {**host_env, "PYTHONPATH": env["PYTHONPATH"]}
        return [*argv, "--reload"], host_env

    selection = plugin.Selection(
        packet,
        session_id=_TEST_SESSION_ID,
        original=meddling,
        in_container=lambda path: "/e2e-tmp/" + path.relative_to(tmp_path).as_posix(),
        expected_command=_COMMAND,
        expected_env=_FAULT_ENV,
        canonical=canonical,
        host_environ={},
        edit=_EDIT,
    )

    with pytest.raises(IsolationRefused, match=reason):
        selection.launch(_server_env(), _COMMAND)
    assert not (packet / SELECTION_NAME).exists()
    assert selection.launches == 0


def test_the_wrapper_lasts_exactly_as_long_as_the_session_block(
    tmp_path: Path,
) -> None:
    _, packet, _ = _snapshot(tmp_path)
    original = isolated_server._container_launch  # pyright: ignore[reportPrivateUsage]

    with plugin.selected(packet, session_id=_TEST_SESSION_ID) as selection:
        assert isolated_server._container_launch == selection.launch  # pyright: ignore[reportPrivateUsage]
    assert isolated_server._container_launch is original  # pyright: ignore[reportPrivateUsage]

    _, second_packet, _ = _snapshot(tmp_path / "failing")
    with (
        pytest.raises(KeyError),
        plugin.selected(second_packet, session_id=_TEST_SESSION_ID),
    ):
        raise KeyError("a failing session")
    assert isolated_server._container_launch is original  # pyright: ignore[reportPrivateUsage]


def test_a_second_session_cannot_replace_the_completion_record(tmp_path: Path) -> None:
    _, packet, _ = _snapshot(tmp_path)
    completion = packet / SELECTION_COMPLETION_NAME
    completion.write_text("a previous session's record")

    with (
        pytest.raises(FileExistsError),
        plugin.selected(packet, session_id=_TEST_SESSION_ID),
    ):
        assert completion.read_text() == "a previous session's record"

    assert completion.read_text() == "a previous session's record"


class _Config:
    def __init__(self, packet: str | None, workers: int | None = None) -> None:
        self._options = {plugin.PACKET_OPTION: packet, "numprocesses": workers}
        self.stash = pytest.Stash()

    def getoption(self, name: str, default: object = None) -> object:
        return self._options.get(name, default)


@pytest.mark.parametrize(
    ("packet", "workers", "reason"),
    [
        (None, None, "requires"),
        ("missing", None, "unusable"),
        ("packet", 2, "one process"),
    ],
    ids=["no-packet", "no-manifest", "xdist"],
)
def test_the_plugin_refuses_a_session_it_cannot_account_for(
    tmp_path: Path, packet: str | None, workers: int | None, reason: str
) -> None:
    _snapshot(tmp_path)
    config = _Config(None if packet is None else str(tmp_path / packet), workers)

    with pytest.raises(pytest.UsageError, match=reason):
        plugin.pytest_configure(config)  # pyright: ignore[reportArgumentType]


_SESSION_PROBE = """
import pytest

from tests.utils import isolated_server


def test_the_session_runs_behind_the_selection():
    launch = isolated_server._container_launch
    assert type(launch.__self__).__name__ == "Selection"
    with pytest.raises(RuntimeError, match="not the queued-voice server"):
        launch({"THERAPY_E2E_SERVER_ID": "e2e-data-zzz"}, ["uv", "run"])
    assert launch.__self__.launches == 0
"""


def _pytest_session(tmp_path: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """A real host pytest over a throwaway probe: no server, container or suite."""
    probe = tmp_path / "probe/test_probe.py"
    probe.parent.mkdir(parents=True)
    probe.write_text(_SESSION_PROBE)
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(probe),
            "-p",
            "no:cacheprovider",
            "-p",
            "no:randomly",
            "-q",
            *options,
        ],
        cwd=control.REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_naming_the_plugin_and_its_packet_selects_for_the_whole_session(
    tmp_path: Path,
) -> None:
    _, packet, _ = _snapshot(tmp_path)

    done = _pytest_session(
        tmp_path, "-p", control.PLUGIN, f"{plugin.PACKET_OPTION}={packet}"
    )

    assert done.returncode == 0, done.stdout + done.stderr
    assert "1 passed" in done.stdout
    claim_path = packet / SESSION_CLAIM_NAME
    assert claim_path.is_file()
    claim = json.loads(claim_path.read_text())
    assert claim["pid"] > 0
    assert claim["started_ns"] > 0
    assert claim["session_id"]
    assert json.loads((packet / SELECTION_COMPLETION_NAME).read_text()) == {
        "session_id": claim["session_id"],
        "launches": 0,
        "refusals": 1,
        "marker": None,
    }


def test_a_second_pytest_session_is_refused_at_configure(tmp_path: Path) -> None:
    _, packet, _ = _snapshot(tmp_path)
    options = ("-p", control.PLUGIN, f"{plugin.PACKET_OPTION}={packet}")
    first = _pytest_session(tmp_path, *options)
    assert first.returncode == 0, first.stdout + first.stderr
    before = _files(packet)

    second = _pytest_session(tmp_path / "second", *options)

    assert second.returncode == pytest.ExitCode.USAGE_ERROR, (
        second.stdout + second.stderr
    )
    assert "already claimed" in second.stderr
    assert _files(packet) == before


def test_configure_fails_closed_if_the_session_claim_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, packet, _ = _snapshot(tmp_path)

    def fail_write(*_: object, **__: object) -> Never:
        raise OSError(errno.ENOSPC, "no space for the claim")

    monkeypatch.setattr(plugin.json, "dump", fail_write)
    with pytest.raises(pytest.UsageError, match="no space for the claim"):
        plugin.pytest_configure(_Config(str(packet)))  # pyright: ignore[reportArgumentType]


def test_an_unselected_session_launches_exactly_as_before(tmp_path: Path) -> None:
    done = _pytest_session(tmp_path)

    assert done.returncode == 1, done.stdout + done.stderr
    assert "AttributeError" in done.stdout
    assert "__self__" in done.stdout


def test_the_plugin_named_without_a_packet_stops_before_collection(
    tmp_path: Path,
) -> None:
    done = _pytest_session(tmp_path, "-p", control.PLUGIN)

    assert done.returncode == 4, done.stdout + done.stderr
    assert f"requires {plugin.PACKET_OPTION}" in done.stderr


# --- import witness ----------------------------------------------------------

_MODULE = (
    b"from therapy.observability.logging import SERVICE_INSTANCE_ID\n\n"
    b"LIMIT = 20\n\n\ndef note(phase):\n"
    b"    return ('paused', LIMIT, SERVICE_INSTANCE_ID) if phase else None\n"
)


def _importing_process(
    tmp_path: Path,
    *,
    witness: bool = True,
    stale: bytes | None = None,
    after: str = "",
) -> tuple[Path, list[dict[str, object]]]:
    """Import a throwaway `therapy...pipeline` in a real interpreter; its records."""
    source_root = tmp_path / "mutant-src"
    module = source_root / "therapy/integrations/pipecat/pipeline.py"
    module.parent.mkdir(parents=True)
    logging_module = source_root / "therapy/observability/logging.py"
    logging_module.parent.mkdir()
    logging_module.write_bytes(b"SERVICE_INSTANCE_ID = 'instance-of-this-process'\n")
    for package in (
        module.parent,
        module.parent.parent,
        module.parent.parent.parent,
        logging_module.parent,
    ):
        (package / "__init__.py").write_bytes(b"")
    if stale is not None:
        module.write_bytes(stale)
        py_compile.compile(
            str(module),
            cfile=importlib.util.cache_from_source(str(module)),
            invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
            doraise=True,
        )
    module.write_bytes(_MODULE)
    hook = tmp_path / "witness"
    hook.mkdir()
    (hook / "sitecustomize.py").write_bytes(_WITNESS_SOURCE.read_bytes())
    records = tmp_path / "records"
    records.mkdir()
    idle = tmp_path / "cwd"
    idle.mkdir()
    env = {
        "PATH": os.environ["PATH"],
        "PYTHONPATH": os.pathsep.join([str(source_root), str(hook)]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "THERAPY_E2E_SERVER_ID": _MARKER,
    }
    if witness:
        env[WITNESS_DIR_ENV] = str(records)
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "from therapy.integrations.pipecat import pipeline\n"
            "import os\nprint(pipeline.__file__, os.getpid())\n" + after,
        ],
        cwd=idle,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert done.stdout.split()[0] == str(module), done.stdout
    assert not list(idle.iterdir()), "the process wrote where nobody asked it to"
    return module, read_witness_records(records)


def test_a_process_reports_the_pipeline_it_executed_at_its_normal_import(
    tmp_path: Path,
) -> None:
    module, records = _importing_process(tmp_path)

    boot, executed, imported = records
    assert [record["event"] for record in records] == ["boot", "exec", "imported"]
    assert boot["already_loaded"] is False
    assert boot["dont_write_bytecode"] is True
    assert executed["filename"] == str(module)
    assert executed["source_sha256"] == hashlib.sha256(_MODULE).hexdigest()
    assert executed["code_sha256"] == executed["compiled_sha256"]
    assert imported["module_file"] == str(module)
    assert imported["service_instance_id"] == "instance-of-this-process"
    assert len({record["pid"] for record in records}) == 1
    assert boot["marker"] == _MARKER
    argv = boot["argv"]
    assert isinstance(argv, list)
    assert any(
        "therapy.integrations.pipecat" in str(part)
        for part in cast("list[object]", argv)
    )


def test_the_witness_does_nothing_without_its_test_only_switch(tmp_path: Path) -> None:
    _, records = _importing_process(tmp_path, witness=False)

    assert records == []


def test_code_that_is_not_the_bytes_on_disk_is_reported_as_such(tmp_path: Path) -> None:
    # Same length: only the function's own constant differs, no line table.
    stale = _MODULE.replace(b"'paused'", b"'spends'")

    _, records = _importing_process(tmp_path, stale=stale)

    executed = next(record for record in records if record["event"] == "exec")
    assert executed["source_sha256"] == hashlib.sha256(_MODULE).hexdigest()
    assert executed["code_sha256"] != executed["compiled_sha256"]
    assert _problems(
        [
            *_witnessed(100, _SERVER_ARGV, executed=False),
            *_witnessed(200, _INFERENCE_ARGV),
            *_witnessed(301, _worker_argv(1), stale=True),
        ]
    ) == ["pid 301 executed code that is not a compile of its source file"]


def test_a_second_execution_in_the_same_process_is_reported_too(
    tmp_path: Path,
) -> None:
    _, records = _importing_process(
        tmp_path, after="import importlib\nimportlib.reload(pipeline)\n"
    )

    assert [record["event"] for record in records] == [
        "boot",
        "exec",
        "imported",
        "exec",
        "imported",
    ]


def test_a_forked_child_claims_no_import_of_its_own(tmp_path: Path) -> None:
    _, records = _importing_process(
        tmp_path,
        after=(
            "import sys\nsys.stdout.flush()\nchild = os.fork()\n"
            "if child == 0:\n    os._exit(0)\nos.waitpid(child, 0)\n"
        ),
    )

    forked = [record for record in records if record["event"] == "fork"]
    assert len(forked) == 1
    assert forked[0]["pid"] != records[0]["pid"]
    assert forked[0]["ppid"] == records[0]["pid"]
    child = {**forked[0], "boot_id": _BOOT_ID, "marker": _MARKER}
    assert _problems([*_tree(), child], _TREE_SERVING) == []
    assert _problems(
        [*_tree(), child],
        [*_TREE_SERVING, _serving(int(str(child["pid"])), "worker", 1)],
    ) == [
        f"serving worker pid {child['pid']} (instance instance-{child['pid']}) "
        "has no import witness of its own"
    ]


def test_a_process_is_identified_by_pid_start_time_and_kernel_boot(
    tmp_path: Path,
) -> None:
    (tmp_path / "self").mkdir()
    (tmp_path / "self/stat").write_text(
        "77 (python) worker) S 1 77 77 0 -1 4194560 " + "0 " * 12 + "424242 9 9\n"
    )
    (tmp_path / "sys/kernel/random").mkdir(parents=True)
    (tmp_path / "sys/kernel/random/boot_id").write_text(_BOOT_ID + "\n")

    identity = queued_clock_import_witness.process_identity(tmp_path)

    assert identity["start_ticks"] == 424242
    assert identity["boot_id"] == _BOOT_ID
    assert identity["pid"] == os.getpid()
    assert (
        queued_clock_import_witness.process_identity(tmp_path / "absent")["start_ticks"]
        is None
    )


_ROOT = "/e2e-tmp/packet/mutant-src"
_EXPECTED_PATH = f"{_ROOT}/therapy/{PIPELINE}"
_BOOT_ID = "0f8b5a52-0000-4000-8000-000000000001"
_SERVER_ARGV = ["/app/.venv/bin/python", "-m", "therapy.server"]
_INFERENCE_ARGV = ["/app/.venv/bin/python", "-m", "therapy.inference", "--socket", "s"]
_STARTED = datetime(2026, 11, 21, 15, 38, 0, tzinfo=UTC)


def _worker_argv(index: int) -> list[str]:
    return [
        "/app/.venv/bin/python",
        "-m",
        "therapy.voice.workers",
        "--index",
        str(index),
        "--boot-id",
        "b",
    ]


def _ns(seconds: float) -> int:
    return int((_STARTED.timestamp() + seconds) * 1_000_000_000)


def _witnessed(
    pid: int,
    argv: list[str],
    *,
    executed: bool = True,
    imported: bool = True,
    root: str = _ROOT,
    path: str | None = None,
    sha: str = _EDIT.mutant_sha256,
    stale: bool = False,
    at: float = 5.0,
    boot: Mapping[str, object] | None = None,
) -> list[dict[str, object]]:
    path = f"{root}/therapy/{PIPELINE}" if path is None else path
    identity: dict[str, object] = {
        "pid": pid,
        "ppid": 1,
        "start_ticks": 1000 + pid,
        "boot_id": _BOOT_ID,
        "marker": _MARKER,
        "argv": argv,
        "record_file": f"{pid}-1.jsonl",
    }
    records: list[dict[str, object]] = [
        {
            **identity,
            "event": "boot",
            "time_ns": _ns(1.0),
            "pythonpath": f"{root}:{root.rsplit('/', 1)[0]}/witness",
            "dont_write_bytecode": True,
            "already_loaded": False,
            **({} if boot is None else boot),
        }
    ]
    if executed:
        records.append(
            {
                **identity,
                "event": "exec",
                "time_ns": _ns(at),
                "filename": path,
                "source_sha256": sha,
                "code_sha256": "c" * 64,
                "compiled_sha256": ("d" if stale else "c") * 64,
            }
        )
        if imported:
            records.append(
                {
                    **identity,
                    "event": "imported",
                    "time_ns": _ns(at + 1),
                    "module_file": path,
                    "service_instance_id": f"instance-{pid}",
                }
            )
    return records


def _serving(
    pid: int, component: str, index: int | None = None, at: float = 30.0
) -> dict[str, object]:
    stamp = datetime.fromtimestamp(_STARTED.timestamp() + at, UTC)
    record: dict[str, object] = {
        "event.name": "models.serving",
        "component": component,
        "pid": pid,
        "service.instance.id": f"instance-{pid}",
        "timestamp": stamp.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
    }
    if index is not None:
        record |= {"index": index, "incarnation": f"incarnation-{pid}"}
    return record


_TREE_SERVING = [
    _serving(200, "inference"),
    _serving(301, "worker", 1),
    _serving(302, "worker", 2),
]


def _tree(root: str = _ROOT, sha: str = _EDIT.mutant_sha256) -> list[dict[str, object]]:
    return [
        *_witnessed(100, _SERVER_ARGV, executed=False, root=root, sha=sha),
        *_witnessed(200, _INFERENCE_ARGV, root=root, sha=sha),
        *_witnessed(301, _worker_argv(1), root=root, sha=sha),
        *_witnessed(302, _worker_argv(2), root=root, sha=sha),
    ]


def _problems(
    records: Sequence[Mapping[str, object]],
    serving: Sequence[Mapping[str, object]] | None = None,
) -> list[str]:
    return witness_problems(
        records,
        _TREE_SERVING[:2] if serving is None else serving,
        expected_path=_EXPECTED_PATH,
        expected_sha256=_EDIT.mutant_sha256,
        marker=_MARKER,
    )


def test_a_fully_witnessed_server_tree_is_admitted() -> None:
    assert _problems(_tree(), _TREE_SERVING) == []


def test_a_main_server_that_did_import_the_pipeline_must_have_imported_the_snapshot() -> (
    None
):
    tree = [*_witnessed(100, _SERVER_ARGV), *_tree()[1:]]
    assert _problems(tree, _TREE_SERVING) == []

    canonical = "/app/src/therapy/" + PIPELINE
    tree = [*_witnessed(100, _SERVER_ARGV, path=canonical), *_tree()[1:]]
    assert _problems(tree, _TREE_SERVING) == [
        f"pid 100 executed {canonical}, not the snapshot"
    ]


def test_a_process_that_executed_another_path_is_detected() -> None:
    canonical = "/app/src/therapy/" + PIPELINE
    tree = [*_tree()[:-3], *_witnessed(302, _worker_argv(2), path=canonical)]

    assert _problems(tree, _TREE_SERVING) == [
        f"pid 302 executed {canonical}, not the snapshot"
    ]


def test_a_process_that_executed_other_bytes_is_detected() -> None:
    tree = [*_tree()[:-3], *_witnessed(302, _worker_argv(2), sha=_EDIT.baseline_sha256)]

    assert _problems(tree, _TREE_SERVING) == [
        f"pid 302 executed source {_EDIT.baseline_sha256}, not the expected bytes"
    ]


def test_a_serving_process_with_no_witness_is_detected() -> None:
    assert _problems(_tree()[:-3], _TREE_SERVING) == [
        "serving worker pid 302 (instance instance-302) has no import witness "
        "of its own"
    ]


def test_a_silent_same_pid_replacement_is_refused() -> None:
    """The witnessed 302 is gone; another process took its pid and says nothing."""
    silent = {
        **_serving(302, "worker", 2, at=90.0),
        "service.instance.id": "instance-of-a-replacement",
        "incarnation": "incarnation-of-a-replacement",
    }

    assert _problems(_tree(), [*_TREE_SERVING[:2], silent]) == [
        "serving worker pid 302 (instance instance-of-a-replacement) has no "
        "import witness of its own"
    ]
    assert _problems(_tree(), [*_TREE_SERVING, silent]) == [
        "pid 302 declared serving as 2 different processes",
        "serving worker pid 302 (instance instance-of-a-replacement) has no "
        "import witness of its own",
    ]


def test_a_serving_record_that_names_no_instance_is_refused() -> None:
    nameless = {
        key: value
        for key, value in _TREE_SERVING[2].items()
        if key != "service.instance.id"
    }

    assert _problems(_tree(), [*_TREE_SERVING[:2], nameless]) == [
        "serving worker pid 302 names no service instance"
    ]


def test_an_instance_witnessed_under_another_pid_is_refused() -> None:
    elsewhere = {**_TREE_SERVING[2], "pid": 999}

    assert _problems(_tree(), [*_TREE_SERVING[:2], elsewhere]) == [
        "serving worker pid 999 is instance instance-302, witnessed as pid 302"
    ]


def test_an_incarnation_claimed_by_two_processes_is_refused() -> None:
    twin = {**_serving(417, "worker", 2, at=90.0), "incarnation": "incarnation-302"}
    tree = [*_tree(), *_witnessed(417, _worker_argv(2), at=70.0)]

    assert _problems(tree, [*_TREE_SERVING, twin]) == [
        "incarnation incarnation-302 is claimed by 2 processes"
    ]


def test_a_worker_that_declares_no_incarnation_is_refused() -> None:
    bare = {
        key: value for key, value in _TREE_SERVING[2].items() if key != "incarnation"
    }

    assert _problems(_tree(), [*_TREE_SERVING[:2], bare]) == [
        "serving worker pid 302 names no incarnation"
    ]


def test_a_replacement_is_a_new_pid_that_needs_its_own_witness() -> None:
    replaced = [*_TREE_SERVING, _serving(417, "worker", 2, at=90.0)]

    assert _problems(_tree(), replaced) == [
        "serving worker pid 417 (instance instance-417) has no import witness "
        "of its own"
    ]
    assert (
        _problems([*_tree(), *_witnessed(417, _worker_argv(2), at=70.0)], replaced)
        == []
    )


def test_a_witness_from_another_slot_does_not_cover_a_serving_worker() -> None:
    tree = [*_tree()[:-3], *_witnessed(302, _worker_argv(1))]

    assert _problems(tree, _TREE_SERVING) == [
        "serving worker pid 302 was witnessed as worker-1, not worker-2"
    ]


def test_an_import_that_started_and_never_finished_is_detected() -> None:
    tree = [*_tree()[:-3], *_witnessed(302, _worker_argv(2), imported=False)]

    assert _problems(tree, _TREE_SERVING) == [
        "pid 302 began executing the pipeline and never finished importing it"
    ]


def test_a_pipeline_executed_twice_in_one_process_is_detected() -> None:
    again = _witnessed(302, _worker_argv(2))[1]

    assert _problems([*_tree(), again], _TREE_SERVING) == [
        "pid 302 executed the pipeline 2 times"
    ]


def test_an_import_reported_only_after_serving_is_detected() -> None:
    tree = [*_tree()[:-3], *_witnessed(302, _worker_argv(2), at=45.0)]

    assert _problems(tree, _TREE_SERVING) == [
        "pid 302 finished importing the pipeline only after it declared serving"
    ]


def test_records_that_name_no_kernel_boot_are_refused() -> None:
    tree = _tree()
    for record in tree:
        record["boot_id"] = None

    assert _problems(tree, _TREE_SERVING) == ["the records name no kernel boot"]


def test_a_reused_pid_is_ambiguous_and_refused() -> None:
    stale = _witnessed(302, _worker_argv(2))
    for record in stale:
        record["start_ticks"] = 9
    assert _problems([*_tree(), *stale], _TREE_SERVING) == [
        "pid 302 was witnessed as 2 different processes"
    ]


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("marker", "queued-voice-fault-other", "pid 302 carries marker"),
        ("boot_id", "another-boot", "more than one kernel boot"),
        ("start_ticks", None, "pid 302 has no start time"),
    ],
)
def test_a_witness_not_bound_to_this_servers_process_is_refused(
    field: str, value: object, reason: str
) -> None:
    tree = _tree()
    for record in tree[-3:]:
        record[field] = value

    (problem,) = _problems(tree, _TREE_SERVING)
    assert reason in problem


@pytest.mark.parametrize(
    ("boot", "reason"),
    [
        ({"dont_write_bytecode": False}, "pid 302 could write bytecode"),
        (
            {"already_loaded": True},
            "pid 302 had the pipeline loaded before its witness",
        ),
        ({"pythonpath": "/app/src"}, "pid 302 did not start with the snapshot first"),
    ],
)
def test_a_process_that_started_outside_the_selection_is_refused(
    boot: dict[str, object], reason: str
) -> None:
    tree = [*_tree()[:-3], *_witnessed(302, _worker_argv(2), boot=boot)]

    (problem,) = _problems(tree, _TREE_SERVING)
    assert reason in problem


def test_a_witness_that_failed_inside_a_process_is_refused() -> None:
    failed = {**_tree()[-1], "event": "error", "error": "OSError"}

    assert _problems([*_tree(), failed], _TREE_SERVING) == [
        "pid 302 reported a witness error: OSError"
    ]


@pytest.mark.parametrize(
    ("records", "serving", "reason"),
    [
        (_tree(), [], "no inference process declared serving"),
        (_tree(), _TREE_SERVING[:1], "no worker process declared serving"),
        (_tree()[1:], _TREE_SERVING, "no main server process was witnessed"),
        ([], _TREE_SERVING, "no main server process was witnessed"),
    ],
    ids=["no-serving", "no-worker", "no-main", "no-records"],
)
def test_silence_is_not_admitted_as_proof(
    records: list[dict[str, object]], serving: list[dict[str, object]], reason: str
) -> None:
    assert reason in _problems(records, serving)


def test_serving_records_are_read_from_the_servers_own_log() -> None:
    log = "\n".join(
        [
            "plain text line models.serving",
            json.dumps({"event.name": "tts.voice.load", "pid": 1}),
            json.dumps(_TREE_SERVING[0]),
            '{"event.name": "models.serving", truncated',
            json.dumps(_TREE_SERVING[1]),
        ]
    )

    assert parse_serving(log) == _TREE_SERVING[:2]


# --- process census ----------------------------------------------------------


def _fake_proc(root: Path, processes: Mapping[int, Sequence[str]]) -> Path:
    """A `/proc` holding these pids' environments."""
    for pid, environ in processes.items():
        entry = root / str(pid)
        entry.mkdir(parents=True)
        (entry / "stat").write_text(
            f"{pid} (python) x) S 1 " + "0 " * 17 + f"{9000 + pid} 9 9\n"
        )
        (entry / "cmdline").write_bytes(b"python\0-m\0therapy.server\0")
        (entry / "environ").write_bytes("\0".join(environ).encode())
    (root / "self").mkdir(exist_ok=True)
    (root / "sys").mkdir(exist_ok=True)
    return root


def _census(
    tmp_path: Path, processes: Mapping[int, Sequence[str]]
) -> dict[str, object]:
    probe = f"{queued_clock_process_census.PROBE_KEY}=token-1"
    proc = _fake_proc(tmp_path / "proc", {7: ["HOME=/root", probe], **processes})
    return queued_clock_process_census.scan(_MARKER, "token-1", proc, own_pid=7)


def test_the_census_finds_exactly_the_marked_processes(tmp_path: Path) -> None:
    mark = f"THERAPY_E2E_SERVER_ID={_MARKER}"

    report = _census(
        tmp_path,
        {
            41: ["A=1", mark],
            42: [mark + "-other"],
            43: ["X=" + mark],
            44: ["THERAPY_E2E_SERVER_ID=e2e-data-zzz"],
        },
    )

    assert report["processes"] == [
        {"pid": 41, "start_ticks": 9041, "argv": ["python", "-m", "therapy.server"]}
    ]
    assert (report["scanned"], report["denied"], report["probe_seen"]) == (5, 0, True)
    assert (report["complete"], report["errors"]) == (True, [])
    assert (report["vanished"], report["appeared"], report["changed"]) == ([], [], [])
    assert census_problems(report, _MARKER, "token-1") == []


def test_an_empty_census_that_saw_itself_is_a_positive_answer(tmp_path: Path) -> None:
    report = _census(tmp_path, {44: ["THERAPY_E2E_SERVER_ID=e2e-data-zzz"]})

    assert report["processes"] == []
    assert census_problems(report, _MARKER, "token-1") == []


def test_a_census_denied_an_environment_cannot_say_none_remain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_bytes = Path.read_bytes

    def denied(path: Path) -> bytes:
        # Root reads everything, so the refusal is raised rather than arranged.
        if path.parts[-2:] == ("41", "environ"):
            raise PermissionError(13, "denied", str(path))
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", denied)
    report = _census(tmp_path, {41: [f"THERAPY_E2E_SERVER_ID={_MARKER}"]})

    assert report["denied"] == 1
    assert census_problems(report, _MARKER, "token-1") == [
        "the census was denied 1 process environments"
    ]


def _during_the_read_of(
    monkeypatch: pytest.MonkeyPatch, pid: int, happens: Callable[[Path], None]
) -> None:
    """Run `happens` once, when the scan reaches this pid's environment."""
    read_bytes = Path.read_bytes
    pending = [happens]

    def reading(path: Path) -> bytes:
        if path.parts[-2:] == (str(pid), "environ") and pending:
            pending.pop()(path.parent)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", reading)


def test_a_parent_that_forks_and_exits_during_the_enumeration_is_an_incomplete_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The listing was taken before the child existed; the parent is gone at its read."""
    mark = f"THERAPY_E2E_SERVER_ID={_MARKER}"

    def fork_then_exit(parent: Path) -> None:
        _fake_proc(parent.parent, {45: [mark]})
        shutil.rmtree(parent)

    _during_the_read_of(monkeypatch, 41, fork_then_exit)
    report = _census(tmp_path, {41: [mark]})

    assert report["processes"] == []
    assert (report["vanished"], report["appeared"]) == ([41], [45])
    assert report["complete"] is False
    assert census_problems(report, _MARKER, "token-1") == [
        "the scan is incomplete: processes came, went or changed during it"
    ]


def test_a_process_that_disappears_during_the_scan_is_churn_not_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _during_the_read_of(monkeypatch, 41, shutil.rmtree)
    report = _census(tmp_path, {41: ["HOME=/root"]})

    assert (report["vanished"], report["errors"], report["complete"]) == (
        [41],
        [],
        False,
    )
    assert census_problems(report, _MARKER, "token-1") == [
        "the scan is incomplete: processes came, went or changed during it"
    ]


def test_each_listed_parent_lost_before_stat_invalidates_the_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mark = f"THERAPY_E2E_SERVER_ID={_MARKER}"
    read_text = Path.read_text

    def handing_off(
        path: Path, encoding: str | None = None, errors: str | None = None
    ) -> str:
        if path.name == "stat" and path.parent.name in {"41", "42"}:
            parent = path.parent
            _fake_proc(parent.parent, {int(parent.name) + 1: [mark]})
            shutil.rmtree(parent)
        return read_text(path, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", handing_off)
    report = _census(tmp_path, {41: [mark]})

    assert (tmp_path / "proc/43/environ").read_text() == mark
    assert report["vanished"] == [41, 42]
    assert report["complete"] is False
    assert census_problems(report, _MARKER, "token-1")


@pytest.mark.parametrize("eno", [errno.ENOENT, errno.ESRCH])
def test_missing_environ_of_a_stable_pid_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, eno: int
) -> None:
    def fail(entry: Path) -> None:
        raise OSError(eno, os.strerror(eno), str(entry / "environ"))

    _during_the_read_of(monkeypatch, 41, fail)
    report = _census(tmp_path, {41: [f"THERAPY_E2E_SERVER_ID={_MARKER}"]})

    assert report["vanished"] == []
    assert report["errors"] == [
        {"pid": 41, "errno": eno, "error": type(OSError(eno, "")).__name__}
    ]
    assert report["complete"] is False
    assert census_problems(report, _MARKER, "token-1") == [
        "the census could not read 1 processes",
        "the scan is incomplete: not all reads were accounted for",
    ]


def _proc_stat(entry: Path, state: str, ppid: int, threads: int = 1) -> None:
    pid = int(entry.name)
    (entry / "stat").write_text(
        f"{pid} (python) x) {state} {ppid} "
        + "0 " * 15
        + f"{threads} 0 {9000 + pid} 9 9\n"
    )


def _scan_fake_proc(proc: Path) -> dict[str, object]:
    return queued_clock_process_census.scan(_MARKER, "token-1", proc, own_pid=7)


@pytest.mark.parametrize("env", [[], ["HOME=/"]], ids=["empty", "replaced"])
def test_markerless_descendants_count_even_after_exec_and_setsid(
    tmp_path: Path, env: list[str]
) -> None:
    mark = f"THERAPY_E2E_SERVER_ID={_MARKER}"
    probe = f"{queued_clock_process_census.PROBE_KEY}=token-1"
    proc = _fake_proc(
        tmp_path / "proc", {7: [probe], 41: [mark], 42: env, 43: ["HOME=/"]}
    )
    _proc_stat(proc / "42", "S", 41)
    _proc_stat(proc / "43", "S", 42)
    (proc / "42/task/42").mkdir(parents=True)
    (proc / "42/cmdline").write_bytes(b"renamed-helper\0")

    report = _scan_fake_proc(proc)

    assert [p["pid"] for p in cast("list[dict[str, object]]", report["processes"])] == [
        41,
        42,
        43,
    ]
    assert census_problems(report, _MARKER, "token-1") == []


def test_an_orphan_mapping_the_snapshot_counts_without_a_marker(tmp_path: Path) -> None:
    probe = f"{queued_clock_process_census.PROBE_KEY}=token-1"
    proc = _fake_proc(tmp_path / "proc", {7: [probe], 41: ["HOME=/"], 42: ["HOME=/"]})
    (proc / "7/maps").touch()
    root = "/e2e-tmp/pinned packet/mutant-src"
    for pid, mapped in [(41, root + "/therapy/lib.so"), (42, root + "-other/lib.so")]:
        (proc / str(pid) / "maps").write_text(
            f"1000-2000 r--p 0 00:01 1 {mapped} (deleted)\n"
        )

    report = queued_clock_process_census.scan(
        _MARKER, "token-1", proc, own_pid=7, snapshot=root
    )

    assert [p["pid"] for p in cast("list[dict[str, object]]", report["processes"])] == [
        41
    ]
    assert census_problems(report, _MARKER, "token-1", root) == []


def test_empty_leader_environment_does_not_hide_a_live_thread(tmp_path: Path) -> None:
    mark = f"THERAPY_E2E_SERVER_ID={_MARKER}"
    probe = f"{queued_clock_process_census.PROBE_KEY}=token-1"
    proc = _fake_proc(tmp_path / "proc", {7: [probe], 41: [], 42: []})
    _proc_stat(proc / "41", "Z", 1, threads=2)
    _proc_stat(proc / "42", "Z", 1)
    task = proc / "41/task/43"
    task.mkdir(parents=True)
    _proc_stat(task, "S", 1)
    (task / "environ").write_bytes(mark.encode())

    report = _scan_fake_proc(proc)

    assert [p["pid"] for p in cast("list[dict[str, object]]", report["processes"])] == [
        41
    ]
    assert census_problems(report, _MARKER, "token-1") == []


def test_unreadable_empty_live_leader_is_not_clean(tmp_path: Path) -> None:
    report = _census(tmp_path, {41: []})

    assert report["processes"] == []
    assert census_problems(report, _MARKER, "token-1")


def test_a_pid_that_changes_hands_during_the_scan_is_an_incomplete_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reuse(entry: Path) -> None:
        (entry / "stat").write_text("41 (python) S 1 " + "0 " * 17 + "777777 9 9\n")

    _during_the_read_of(monkeypatch, 41, reuse)
    report = _census(tmp_path, {41: ["HOME=/root"]})

    assert (report["changed"], report["complete"]) == ([41], False)
    assert census_problems(report, _MARKER, "token-1") == [
        "the scan is incomplete: processes came, went or changed during it"
    ]


def test_an_environment_that_cannot_be_read_is_reported_not_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EIO on a live process: nothing came or went, and nothing is known of it."""

    def fail(entry: Path) -> None:
        raise OSError(errno.EIO, "Input/output error", str(entry / "environ"))

    _during_the_read_of(monkeypatch, 41, fail)
    report = _census(tmp_path, {41: [f"THERAPY_E2E_SERVER_ID={_MARKER}"]})

    assert report["processes"] == []
    assert report["errors"] == [{"pid": 41, "errno": errno.EIO, "error": "OSError"}]
    assert (report["vanished"], report["complete"]) == ([], True)
    assert census_problems(report, _MARKER, "token-1") == [
        "the census could not read 1 processes"
    ]


def test_a_census_that_cannot_find_itself_is_blind(tmp_path: Path) -> None:
    proc = _fake_proc(tmp_path / "proc", {7: ["HOME=/root"]})

    report = queued_clock_process_census.scan(_MARKER, "token-1", proc, own_pid=7)

    assert report["probe_seen"] is False
    assert census_problems(report, _MARKER, "token-1") == [
        "the census did not find itself by its own token"
    ]


def test_the_token_on_some_other_process_is_not_the_census_seeing_itself(
    tmp_path: Path,
) -> None:
    probe = f"{queued_clock_process_census.PROBE_KEY}=token-1"
    proc = _fake_proc(tmp_path / "proc", {7: ["HOME=/root"], 8: [probe]})

    report = queued_clock_process_census.scan(_MARKER, "token-1", proc, own_pid=7)

    assert report["probe_seen"] is False


_GOOD_CENSUS: dict[str, object] = {
    "schema": queued_clock_process_census.SCHEMA,
    "marker": _MARKER,
    "token": "token-1",
    "probe_seen": True,
    "scanned": 40,
    "denied": 0,
    "errors": [],
    "vanished": [],
    "appeared": [],
    "changed": [],
    "complete": True,
    "processes": [],
}


_CENSUS_DEFECTS: list[tuple[dict[str, object], str]] = [
    ({"marker": "queued-voice-fault-other"}, "another marker"),
    ({"token": "token-0"}, "another token"),
    ({"snapshot": "/e2e-tmp/wrong"}, "another snapshot"),
    ({"scanned": 0}, "scanned no process"),
    ({"processes": None}, "lists no processes"),
    ({"processes": [{"argv": []}]}, "names no pid"),
    ({"schema": 1}, "schema"),
    ({"vanished": [41]}, "incomplete"),
    ({"appeared": [45]}, "incomplete"),
    ({"changed": [41]}, "incomplete"),
    ({"complete": False}, "incomplete"),
    ({"vanished": None}, "does not say"),
    ({"errors": [{"pid": 41, "errno": 5}]}, "could not read"),
    ({"errors": None}, "does not say"),
]


@pytest.mark.parametrize(
    ("change", "reason"),
    _CENSUS_DEFECTS,
    ids=[
        "marker",
        "token",
        "snapshot",
        "nothing-scanned",
        "no-list",
        "no-pid",
        "schema",
        "vanished",
        "appeared",
        "changed",
        "not-complete",
        "no-churn-lists",
        "read-errors",
        "no-error-list",
    ],
)
def test_a_census_report_that_is_not_this_question_answered_is_refused(
    change: dict[str, object], reason: str
) -> None:
    (problem,) = census_problems({**_GOOD_CENSUS, **change}, _MARKER, "token-1")
    assert reason in problem


def test_the_census_prints_one_object_and_only_reads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    source = Path(queued_clock_process_census.__file__).read_text()

    assert queued_clock_process_census.main([_MARKER]) == 2
    assert capsys.readouterr().out == ""
    assert not {"kill", "signal", "write_", "unlink", "subprocess"} & {
        word for word in source.replace("(", " ").replace(".", " ").split()
    }
    expected = _census(tmp_path, {})

    def scan(*args: object, **kwargs: object) -> dict[str, object]:
        assert args[:2] == (_MARKER, "token-1")
        assert kwargs["snapshot"] == _ROOT
        return expected

    monkeypatch.setattr(queued_clock_process_census, "scan", scan)
    assert queued_clock_process_census.main([_MARKER, "token-1", _ROOT]) == 0
    assert json.loads(capsys.readouterr().out) == expected


# --- plan and authorization --------------------------------------------------


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    _package(repo / "src/therapy")
    for name in (control.WITNESS_SOURCE, "tests/scripts/repeat_e2e.sh"):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            _WITNESS_SOURCE.read_bytes()
            if name == control.WITNESS_SOURCE
            else b"echo runner\n"
        )
    (repo / ".e2e-tmp/isolation").mkdir(parents=True)
    return repo


def _tracked(repo: Path) -> list[str]:
    """What git would list here: every file but the ignored run output."""
    return sorted(
        path.relative_to(repo).as_posix()
        for path in repo.rglob("*")
        if path.is_file() and ".e2e-tmp" not in path.parts
    )


def _plan(
    repo: Path, edit: Edit = _EDIT, mutant_packet: Path | None = None
) -> dict[str, object]:
    return control.build_plan(repo, ".e2e-tmp/isolation", edit, _tracked, mutant_packet)


_SURVIVOR: dict[str, object] = {"pid": 301, "start_ticks": 1301, "argv": ["python"]}
_RESTORED_MARKER = "queued-voice-fault-restored"


class _World:
    """Fake lock, preflight, carrier run and process census; counts what ran."""

    def __init__(
        self,
        repo: Path,
        *,
        edit: Edit = _EDIT,
        marker: str = _MARKER,
        held: bool = True,
        ready: int = 0,
        witnessed: bool = True,
        fails: bool = False,
        mutant_packet: Path | None = None,
    ) -> None:
        self.repo = repo
        self.edit = edit
        self.marker = marker
        self.held = held
        self.ready = ready
        self.witnessed = witnessed
        self.fails = fails
        self.mutant_packet = mutant_packet
        self.locks = 0
        self.preflights = 0
        self.runs: list[list[str]] = []
        self.envs: list[dict[str, str]] = []
        self.events: list[str] = []
        self.pauses: list[float] = []
        self.tokens = 0
        #: Per marker, the process list each successive census sees; the last repeats.
        self.remaining: dict[str, list[list[dict[str, object]]]] = {}
        #: Changes applied to every census report; an exception is raised instead.
        self.census_fault: dict[str, object] | Exception | None = None
        #: Changes applied to successive reports, one each, then none.
        self.scan_faults: list[dict[str, object]] = []
        #: The runner's record lines; None leaves no run pointer at all.
        self.record: str | None = (
            "--- RUN 1 exit={exit} verdict={verdict} server={server} 2026-11-21T20:00:00Z ---"
        )
        self.witness_root: str | None = None
        self.selection_root: str | None = None
        self.second_launch = False
        self.select: Callable[[Path], None] | None = None
        self.on_lock: list[object] = []
        self.after_run: list[object] = []

    @contextmanager
    def _lock(self) -> Generator[bool]:
        self.locks += 1
        self.events.append("lock")
        for act in self.on_lock:
            act()  # pyright: ignore[reportCallIssue]
        yield self.held
        self.events.append("unlock")

    def _preflight(self, log: Path) -> int:
        self.preflights += 1
        log.write_text("PREFLIGHT\n")
        return self.ready

    def _run(self, argv: Sequence[str], log: Path, env: Mapping[str, str]) -> int:
        self.runs.append(list(argv))
        self.envs.append(dict(env))
        self.events.append("run")
        log.write_text("carrier output\n")
        if self.fails:
            raise OSError("the runner could not start")
        label = argv[1]
        packet = self.repo / argv[-1].partition("=")[2]
        root = "/e2e-tmp/" + packet.relative_to(self.repo / ".e2e-tmp").as_posix()
        source = f"{root}/{self.edit.snapshot_dir}"
        if self.witnessed:
            added = {"PYTHONPATH": f"{self.selection_root or source}:{root}/witness"}
            (packet / SESSION_CLAIM_NAME).write_text(
                json.dumps({"session_id": _TEST_SESSION_ID, "pid": 1, "started_ns": 1})
            )
            if self.select is None:
                (packet / SELECTION_NAME).write_text(
                    json.dumps({"marker": self.marker, "added": added})
                )
                (packet / SELECTION_COMPLETION_NAME).write_text(
                    json.dumps(
                        {
                            "session_id": _TEST_SESSION_ID,
                            "launches": 1,
                            "refusals": 0,
                            "marker": self.marker,
                        }
                    )
                )
            else:
                self.select(packet)
            tree = _tree(self.witness_root or source, self.edit.mutant_sha256)
            (packet / RECORDS_DIR / "all.jsonl").write_text(
                "".join(
                    json.dumps(
                        {
                            **record,
                            "marker": self.marker,
                            # Every process did start on the selected path.
                            **(
                                {"pythonpath": added["PYTHONPATH"]}
                                if record["event"] == "boot"
                                else {}
                            ),
                        }
                    )
                    + "\n"
                    for record in tree
                )
            )
            server = self.repo / ".e2e-tmp" / self.marker
            server.mkdir()
            (server / "server.log").write_text(
                "\n".join(json.dumps(line) for line in _TREE_SERVING) + "\n"
            )
        if self.second_launch:
            # Challenge the refusal file independently of the clean synthetic summary.
            selection = plugin.Selection(
                packet,
                session_id=_TEST_SESSION_ID,
                original=_Launches(),
                in_container=lambda path: f"{root}/{path.relative_to(packet)}",
                expected_command=_COMMAND,
                expected_env=_FAULT_ENV,
                canonical=self.repo / "src/therapy",
                host_environ={},
                edit=self.edit,
            )
            selection.launches = 1
            with pytest.raises(IsolationRefused, match="second"):
                selection.launch(_server_env("queued-voice-fault-other"), _COMMAND)
        if self.record is not None:
            run_dir = self.repo / ".e2e-tmp" / f"{label}-20261121-200000"
            run_dir.mkdir()
            passing = self.edit.mode == "restored"
            (run_dir / "run.log").write_text(
                f"=== {label} 1x ===\n"
                + self.record.format(
                    exit=0 if passing else 2,
                    verdict="PASS" if passing else "RED",
                    server=f".e2e-tmp/{self.marker}" if self.witnessed else "none",
                )
                + "\n"
            )
            (self.repo / ".e2e-tmp" / f"{label}-latest").write_text(
                f".e2e-tmp/{run_dir.name}\n"
            )
        for act in self.after_run:
            act()  # pyright: ignore[reportCallIssue]
        # The count-one wrapper ends on its own echo, whatever the carrier did.
        return 0

    def _census(self, marker: str, token: str, snapshot: str) -> Mapping[str, object]:
        self.events.append(f"census:{marker}")
        if isinstance(self.census_fault, Exception):
            raise self.census_fault
        queue = self.remaining.get(marker, [[]])
        processes = queue.pop(0) if len(queue) > 1 else queue[0]
        return {
            **_GOOD_CENSUS,
            "marker": marker,
            "token": token,
            "snapshot": snapshot,
            "processes": processes,
            **(self.census_fault or {}),
            **(self.scan_faults.pop(0) if self.scan_faults else {}),
        }

    def _token(self) -> str:
        self.tokens += 1
        return f"token-{self.tokens}"

    def hooks(self) -> control.Hooks:
        return control.Hooks(
            gate_lock=self._lock,
            preflight=self._preflight,
            run=self._run,
            census=self._census,
            token=self._token,
            pause=self.pauses.append,
        )

    def plan(self) -> dict[str, object]:
        return _plan(self.repo, self.edit, self.mutant_packet)

    def packet(self) -> Path:
        return self.repo / str(self.plan()["packet"])

    def result(self, packet: Path) -> dict[str, Any]:
        return json.loads((packet / "result.json").read_text())


def _authorize(world: _World | Path, **changes: object) -> Path:
    plan = _plan(world) if isinstance(world, Path) else world.plan()
    record = {
        "plan_sha256": plan_sha256(plan),
        "authorizes": plan["authorizes"],
        **changes,
    }
    repo = world if isinstance(world, Path) else world.repo
    path = repo.parent / f"authorization-{plan['mode']}.json"
    path.write_text(json.dumps(record))
    return path


def _execute(
    world: _World, authorization: Path | None, environ: Mapping[str, str] | None = None
) -> int:
    return control.execute(
        world.repo,
        authorization,
        world.hooks(),
        {} if environ is None else environ,
        ".e2e-tmp/isolation",
        world.edit,
        _tracked,
        world.mutant_packet,
    )


def _attempt(world: _World) -> tuple[int, Path]:
    """One authorized attempt; its exit and its packet (named before it ran)."""
    packet = world.packet()
    return _execute(world, _authorize(world)), packet


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_planning_reads_and_writes_nothing(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    before = _files(tmp_path)

    plan = _plan(repo)

    assert _plan(repo) == plan
    assert _files(tmp_path) == before
    assert plan["blockers"] == []
    command = plan["command"]
    assert isinstance(command, list)
    assert command[:4] == [
        "tests/scripts/repeat_e2e.sh",
        plan["label"],
        "1",
        control.NODE,
    ]
    assert command[4:] == [
        "-p",
        "tests.utils.queued_clock_isolation_pytest",
        f"--queued-clock-packet={plan['packet']}",
    ]


def test_the_default_mode_prints_the_plan_and_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def never(*_: object, **__: object) -> control.Hooks:
        raise AssertionError("planning must not reach the attempt's hooks")

    def run_nothing(*_: object, **__: object) -> None:
        raise AssertionError("planning must not start a process")

    monkeypatch.setattr(control, "_real_hooks", never)
    monkeypatch.setattr(control, "execute", never)
    monkeypatch.setattr(control.subprocess, "run", run_nothing)
    monkeypatch.setattr(control.subprocess, "Popen", run_nothing)

    assert control.main([], tracked=lambda _: [control.WITNESS_SOURCE]) == 0

    printed = json.loads(capsys.readouterr().out)
    assert printed["will_execute"] is False
    assert printed["plan_sha256"] == plan_sha256(printed["plan"])
    assert "no authorization file was named" in printed["would_refuse"]
    assert printed["plan"]["command"][2:4] == ["1", control.NODE]
    assert printed["plan"]["mode"] == "mutant"

    assert control.main(["--restored"], tracked=lambda _: []) == 0
    restored = json.loads(capsys.readouterr().out)
    assert restored["plan"]["mode"] == "restored"
    assert "the restored run names no mutant packet" in restored["would_refuse"]


def test_a_plan_over_a_pipeline_that_is_not_the_pinned_baseline_is_blocked(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path)
    (repo / "src/therapy" / PIPELINE).write_bytes(_BASELINE + b"# drift\n")
    world = _World(repo)

    assert _execute(world, _authorize(world)) == 2

    blockers = _plan(repo)["blockers"]
    assert blockers == ["canonical pipeline is not the pinned baseline"]
    assert (world.locks, world.preflights, world.runs) == (0, 0, [])


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        {"plan_sha256": "0" * 64},
        {"authorizes": "something-else"},
        {"plan_sha256": None},
        "not json",
        "[]",
        "absent",
    ],
    ids=[
        "none",
        "other-plan",
        "other-purpose",
        "no-hash",
        "malformed",
        "not-object",
        "missing-file",
    ],
)
def test_execution_is_refused_without_an_authorization_naming_this_plan(
    tmp_path: Path, authorization: object
) -> None:
    repo = _repo(tmp_path)
    world = _World(repo)
    path: Path | None
    if authorization is None:
        path = None
    elif isinstance(authorization, dict):
        path = _authorize(world, **authorization)  # pyright: ignore[reportUnknownArgumentType]
    elif authorization == "absent":
        path = tmp_path / "nowhere.json"
    else:
        path = tmp_path / "authorization.json"
        path.write_text(str(authorization))
    before = _files(repo)

    assert _execute(world, path) == 2

    assert (world.locks, world.preflights, world.runs) == (0, 0, [])
    assert _files(repo) == before


def test_an_authorized_attempt_runs_once_and_its_packet_is_the_latch(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path)
    world = _World(repo)
    authorization = _authorize(world)
    plan = world.plan()
    source_before = _files(repo / "src")

    assert _execute(world, authorization) == 0

    packet = repo / str(plan["packet"])
    result = world.result(packet)
    assert world.runs == [plan["command"]]
    assert result["status"] == "EVIDENCE_ADMITTED"
    assert result["marker"] == _MARKER
    assert result["witnessed_processes"] == 4
    assert [
        (
            bound["role"],
            bound["serving"]["incarnation"],
            bound["service_instance_id"],
            bound["start_ticks"],
            bound["source_sha256"],
        )
        for bound in result["bindings"]
    ] == [
        ("inference", None, "instance-200", 1200, _EDIT.mutant_sha256),
        ("worker-1", "incarnation-301", "instance-301", 1301, _EDIT.mutant_sha256),
        ("worker-2", "incarnation-302", "instance-302", 1302, _EDIT.mutant_sha256),
    ]
    assert result["plan_sha256"] == plan_sha256(plan)
    assert _files(repo / "src") == source_before
    assert (packet / SNAPSHOT_DIR / "therapy" / PIPELINE).read_bytes() != _BASELINE
    assert not (packet / control.RECOVERY_NAME).exists()

    assert _execute(world, authorization) == 2
    assert len(world.runs) == 1
    assert (world.locks, world.preflights) == (1, 1)


def test_a_changed_pin_voids_the_authorization(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    world = _World(repo)
    authorization = _authorize(world)
    (repo / "tests/scripts/repeat_e2e.sh").write_bytes(b"echo changed\n")

    assert _execute(world, authorization) == 2
    assert world.runs == []


@pytest.mark.parametrize(
    "refusal", ["host-pythonpath", "label-in-use", "gate-lock-held"]
)
def test_an_attempt_that_cannot_be_isolated_is_refused_before_it_starts(
    tmp_path: Path, refusal: str
) -> None:
    repo = _repo(tmp_path)
    world = _World(repo, held=refusal != "gate-lock-held")
    authorization = _authorize(world)
    plan = world.plan()
    environ = {"PYTHONPATH": "/host/src"} if refusal == "host-pythonpath" else {}
    if refusal == "label-in-use":
        (repo / ".e2e-tmp" / f"{plan['label']}-latest").write_text("earlier\n")

    assert _execute(world, authorization, environ) == 2

    assert world.runs == []
    assert world.preflights == 0
    assert not (repo / str(plan["packet"])).exists()


@pytest.mark.parametrize(
    ("world_options", "reason"),
    [
        ({"ready": 2}, "the carrier did not run"),
        ({"witnessed": False}, "no queued-voice server launch was selected"),
        ({"fails": True}, "the carrier did not run"),
    ],
    ids=["preflight-blocked", "nothing-selected", "runner-error"],
)
def test_an_attempt_without_complete_evidence_is_not_admitted(
    tmp_path: Path, world_options: dict[str, bool | int], reason: str
) -> None:
    repo = _repo(tmp_path)
    world = _World(repo, **world_options)  # pyright: ignore[reportArgumentType]

    code, packet = _attempt(world)

    result = world.result(packet)
    assert code == 3
    assert result["status"] == "EVIDENCE_NOT_ADMITTED"
    assert reason in result["not_admitted"]
    assert len(world.runs) == (0 if world_options.get("ready") else 1)
    assert bool(result["errors"]) == bool(world_options.get("fails"))


@pytest.mark.parametrize(
    ("rewritten", "reasons"),
    [
        ("witness", ["the packet's import witness is not the planned one"]),
        (
            "source",
            [
                "canonical source changed since the manifest was made",
                "the packet was not made from the planned canonical source",
            ],
        ),
    ],
)
def test_a_packet_rewritten_with_its_own_manifest_is_not_admitted(
    tmp_path: Path, rewritten: str, reasons: list[str]
) -> None:
    repo = _repo(tmp_path)
    world = _World(repo)
    packet = world.packet()

    def rewrite() -> None:
        manifest = load_manifest(packet)
        if rewritten == "witness":
            swapped = b"# another witness\n"
            (packet / "witness/sitecustomize.py").write_bytes(swapped)
            manifest["witness_sha256"] = hashlib.sha256(swapped).hexdigest()
        else:
            manifest["canonical_tree_sha256"] = "0" * 64
        (packet / MANIFEST_NAME).write_text(json.dumps(manifest))

    world.after_run.append(rewrite)

    assert _attempt(world)[0] == 3
    assert world.result(packet)["not_admitted"] == reasons


def test_source_changing_between_the_plan_and_the_snapshot_starts_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    world = _World(repo)
    world.on_lock.append(
        lambda: (repo / "src/therapy/server/static/app.js").write_bytes(b"drift\n")
    )

    code, packet = _attempt(world)

    assert code == 2
    assert json.loads(capsys.readouterr().out)["refused"] == [
        "the repository is not the one the plan authorized"
    ]
    assert (world.preflights, world.runs) == (0, [])
    assert not packet.exists()


def test_any_repository_file_changing_between_the_plan_and_the_launch_starts_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    world = _World(repo)
    world.on_lock.append(
        lambda: (repo / "tests/scripts/repeat_e2e.sh").write_bytes(b"echo other\n")
    )

    code, packet = _attempt(world)

    assert code == 2
    assert json.loads(capsys.readouterr().out)["refused"] == [
        "the repository is not the one the plan authorized"
    ]
    assert (world.preflights, world.runs) == (0, [])
    assert not packet.exists()


def test_a_saved_census_that_is_not_the_authorized_one_is_not_admitted(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path)
    world = _World(repo)
    packet = world.packet()

    def forget_a_file() -> None:
        saved = json.loads((packet / control.REPO_CENSUS_NAME).read_text())
        del saved["tests/scripts/repeat_e2e.sh"]
        (packet / control.REPO_CENSUS_NAME).write_text(json.dumps(saved))

    world.after_run.append(forget_a_file)

    assert _attempt(world)[0] == 3
    assert world.result(packet)["not_admitted"] == [
        "the repository is not the one the plan authorized",
        "the repository changed during the attempt: ['tests/scripts/repeat_e2e.sh']",
    ]


def test_any_repository_file_changing_during_the_attempt_is_not_admitted(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path)
    world = _World(repo)

    def edit_the_harness() -> None:
        (repo / "tests/scripts/repeat_e2e.sh").write_bytes(b"echo changed\n")
        (repo / "tests/scripts/new_helper.py").write_bytes(b"x = 1\n")

    world.after_run.append(edit_the_harness)
    code, packet = _attempt(world)

    assert code == 3
    assert world.result(packet)["not_admitted"] == [
        "the repository changed during the attempt: "
        "['tests/scripts/new_helper.py', 'tests/scripts/repeat_e2e.sh']"
    ]


def test_canonical_source_changing_during_the_attempt_is_not_admitted(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path)
    world = _World(repo)
    world.after_run.append(
        lambda: (repo / "src/therapy/server/static/app.js").write_bytes(b"drift\n")
    )

    code, packet = _attempt(world)

    assert code == 3
    not_admitted = world.result(packet)["not_admitted"]
    assert any("canonical" in problem for problem in not_admitted)
    assert (repo / "src/therapy/server/static/app.js").read_bytes() == b"drift\n"


# --- the carrier's own verdict -------------------------------------------------


def test_the_carriers_own_exit_and_verdict_are_kept_apart_from_the_wrappers(
    tmp_path: Path,
) -> None:
    world = _World(_repo(tmp_path))

    code, packet = _attempt(world)

    result = world.result(packet)
    label = str(world.plan()["label"])
    run_log = f".e2e-tmp/{label}-20261121-200000/run.log"
    assert code == 0
    assert result["wrapper_exit"] == 0
    assert result["carrier"] == {
        "exit": 2,
        "verdict": "RED",
        "server": f".e2e-tmp/{_MARKER}",
        "run_log": run_log,
        "run_log_sha256": hashlib.sha256(
            (world.repo / run_log).read_bytes()
        ).hexdigest(),
    }
    assert result["status"] == "EVIDENCE_ADMITTED"
    assert str(result["adjudication"]).startswith("PENDING")
    assert "negative" not in json.dumps(result["status"])


_RUN = "--- RUN {n} exit=0 verdict=PASS server={{server}} 2026-11-21T20:00:00Z ---"


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (None, "the count-one runner left no run pointer"),
        (
            _RUN.format(n=1) + "\n" + _RUN.format(n=2),
            "the run log holds 2 run records, not exactly one",
        ),
        (
            "--- STOP before RUN 1: VOID, launch context refused 2026 ---",
            "the run log holds 0 run records, not exactly one",
        ),
        (_RUN.format(n=2), "the run log's one record is run 2, not run 1"),
        (
            _RUN.format(n=1).replace("{server}", ".e2e-tmp/queued-voice-fault-zz"),
            "the run used .e2e-tmp/queued-voice-fault-zz, not the selected server",
        ),
    ],
    ids=["no-pointer", "two-runs", "refused-launch", "another-run", "another-server"],
)
def test_a_run_log_without_one_unique_run_of_the_selected_server_is_not_admitted(
    tmp_path: Path, record: str | None, reason: str
) -> None:
    world = _World(_repo(tmp_path))
    world.record = record

    code, packet = _attempt(world)

    assert code == 3
    assert world.result(packet)["not_admitted"] == [reason]


def test_a_run_pointer_naming_another_labels_run_is_not_admitted(
    tmp_path: Path,
) -> None:
    world = _World(_repo(tmp_path))
    label = str(world.plan()["label"])

    def repoint() -> None:
        other = world.repo / ".e2e-tmp/someone-elses-run-20261121-200000"
        other.mkdir()
        (other / "run.log").write_text(_RUN.format(n=1).format(server="none") + "\n")
        (world.repo / ".e2e-tmp" / f"{label}-latest").write_text(
            f".e2e-tmp/{other.name}\n"
        )

    world.after_run.append(repoint)
    code, packet = _attempt(world)

    assert code == 3
    assert world.result(packet)["not_admitted"] == [
        "the run pointer names someone-elses-run-20261121-200000, not this label's run"
    ]


def test_every_outcomes_artifacts_are_kept(tmp_path: Path) -> None:
    world = _World(_repo(tmp_path))

    _attempt(world)

    assert world.envs == [{"THERAPY_E2E_KEEP_ARTIFACTS": "1"}]
    assert world.plan()["run_env"] == {"THERAPY_E2E_KEEP_ARTIFACTS": "1"}


# --- confirmed teardown ---------------------------------------------------------


def test_evidence_is_admitted_only_after_the_servers_processes_are_shown_gone(
    tmp_path: Path,
) -> None:
    world = _World(_repo(tmp_path))

    code, packet = _attempt(world)

    (teardown,) = world.result(packet)["teardown"]
    assert code == 0
    assert (teardown["marker"], teardown["confirmed"], teardown["attempts"]) == (
        _MARKER,
        True,
        2,
    )
    assert world.events == ["lock", "run", *[f"census:{_MARKER}"] * 2, "unlock"]


def test_evidence_is_not_admitted_while_the_servers_processes_remain(
    tmp_path: Path,
) -> None:
    world = _World(_repo(tmp_path))
    world.remaining[_MARKER] = [[_SURVIVOR]]

    code, packet = _attempt(world)

    result = world.result(packet)
    recovery = json.loads((packet / control.RECOVERY_NAME).read_text())
    assert code == 3
    assert result["status"] == "EVIDENCE_NOT_ADMITTED"
    assert result["not_admitted"] == [f"teardown of {_MARKER} is not confirmed"]
    assert recovery["state"] == "STOP_TEARDOWN_UNCONFIRMED"
    assert [
        (report["marker"], report["survivors"], report["attempts"])
        for report in recovery["unconfirmed"]
    ] == [(_MARKER, [_SURVIVOR], control.TEARDOWN_ATTEMPTS)]
    assert world.pauses == [control.TEARDOWN_PAUSE_S] * (control.TEARDOWN_ATTEMPTS - 1)
    assert world.events.count(f"census:{_MARKER}") == control.TEARDOWN_ATTEMPTS
    assert world.events[-1] == "unlock"
    assert set(world.events) == {"lock", "run", f"census:{_MARKER}", "unlock"}


def test_a_server_that_exits_within_the_bound_is_confirmed_gone(
    tmp_path: Path,
) -> None:
    world = _World(_repo(tmp_path))
    world.remaining[_MARKER] = [[_SURVIVOR], [_SURVIVOR], []]

    code, packet = _attempt(world)

    (teardown,) = world.result(packet)["teardown"]
    assert code == 0
    assert (teardown["confirmed"], teardown["attempts"]) == (True, 4)
    assert len(world.pauses) == 3
    assert not (packet / control.RECOVERY_NAME).exists()


def test_one_empty_census_is_not_yet_an_answer(tmp_path: Path) -> None:
    """Empty once, then a process the first scan missed: never two in a row."""
    world = _World(_repo(tmp_path))
    world.remaining[_MARKER] = [[], [_SURVIVOR]]

    code, packet = _attempt(world)

    assert code == 3
    assert world.result(packet)["not_admitted"] == [
        f"teardown of {_MARKER} is not confirmed"
    ]
    assert world.events.count(f"census:{_MARKER}") == control.TEARDOWN_ATTEMPTS


def test_census_budget_follows_fixture_timeout_and_confirmation() -> None:
    assert control.TEARDOWN_ATTEMPTS == (
        30 / control.TEARDOWN_PAUSE_S + control.CONSECUTIVE_SCANS
    )
    assert control.PRELAUNCH_ATTEMPTS == control.CONSECUTIVE_SCANS


def test_teardown_keeps_both_reports_that_confirmed_absence(tmp_path: Path) -> None:
    world = _World(_repo(tmp_path))
    world.scan_faults = [{"vanished": [41], "complete": False}]

    code, packet = _attempt(world)

    assert code == 0
    (teardown,) = world.result(packet)["teardown"]
    assert [report["token"] for report in teardown.get("confirming_reports", [])] == [
        "token-2",
        "token-3",
    ]


def test_recorded_second_launch_vetoes_admission_even_with_carrier_red(
    tmp_path: Path,
) -> None:
    world = _World(_repo(tmp_path))
    world.second_launch = True

    code, packet = _attempt(world)

    result = world.result(packet)
    assert code == 3
    assert result["carrier"]["verdict"] == "RED"
    assert result["marker"] == _MARKER
    assert result["not_admitted"] == ["the selector refused a launch"]
    assert result["launch_refusal"]["marker"] == "queued-voice-fault-other"


@pytest.mark.parametrize(
    "failed_write", [False, True], ids=["one-launch", "disk-error"]
)
def test_the_selector_completes_with_the_observed_launches_and_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_write: bool
) -> None:
    world = _World(_repo(tmp_path))
    monkeypatch.setattr(
        isolated_server, "__file__", str(world.repo / "tests/utils/isolated_server.py")
    )

    def in_container(path: Path) -> str:
        return "/e2e-tmp/" + path.relative_to(world.repo / ".e2e-tmp").as_posix()

    monkeypatch.setattr(isolated_server, "_in_container", in_container)
    monkeypatch.delenv("PYTHONPATH", raising=False)

    def select(packet: Path) -> None:
        def refuse_write(path: Path, mode: str, *, encoding: str) -> Never:
            assert (path, mode, encoding) == (
                packet / LAUNCH_REFUSAL_NAME,
                "x",
                "utf-8",
            )
            raise OSError(errno.ENOSPC, "no space for the refusal record")

        with plugin.selected(packet, _EDIT, session_id=_TEST_SESSION_ID) as selection:
            selection.launch({**_server_env(), **QUEUED_VOICE_FAULT_ENV}, _COMMAND)
            assert not (packet / SELECTION_COMPLETION_NAME).exists()
            if failed_write:
                with monkeypatch.context() as patch:
                    patch.setattr(Path, "open", refuse_write)
                    with pytest.raises(
                        OSError, match="no space for the refusal record"
                    ):
                        selection.launch(
                            {
                                **_server_env("queued-voice-fault-other"),
                                **QUEUED_VOICE_FAULT_ENV,
                            },
                            _COMMAND,
                        )

    world.select = select
    code, packet = _attempt(world)

    result = world.result(packet)
    assert result["errors"] == []
    assert result["carrier"]["verdict"] == "RED"
    assert not (packet / LAUNCH_REFUSAL_NAME).exists()
    assert code == (3 if failed_write else 0)
    assert result["not_admitted"] == (
        ["the selector did not complete with exactly one launch and zero refusals"]
        if failed_write
        else []
    )
    assert json.loads((packet / SELECTION_COMPLETION_NAME).read_text()) == {
        "session_id": _TEST_SESSION_ID,
        "launches": 1,
        "refusals": int(failed_write),
        "marker": _MARKER,
    }


@pytest.mark.parametrize(
    ("proof", "reason"),
    [
        (None, "the selector left no completion record"),
        ("{", "the selector completion record is unreadable"),
        ("[]", "the selector completion record is not an object"),
        (
            json.dumps({"launches": 2, "refusals": 1, "marker": _MARKER}),
            "the selector did not complete with exactly one launch and zero refusals",
        ),
        (
            json.dumps({"launches": 2, "refusals": 0, "marker": _MARKER}),
            "the selector did not complete with exactly one launch and zero refusals",
        ),
        (
            json.dumps({"launches": True, "refusals": 0, "marker": _MARKER}),
            "the selector did not complete with exactly one launch and zero refusals",
        ),
        (
            json.dumps({"launches": 1, "refusals": False, "marker": _MARKER}),
            "the selector did not complete with exactly one launch and zero refusals",
        ),
        (
            json.dumps(
                {"launches": 1, "refusals": 0, "marker": "queued-voice-fault-other"}
            ),
            "the selector completion marker does not match the selection",
        ),
    ],
    ids=[
        "missing",
        "malformed",
        "not-an-object",
        "two-launches-one-refusal",
        "two-launches",
        "boolean-launches",
        "boolean-refusals",
        "wrong-marker",
    ],
)
def test_admission_requires_a_valid_completion_for_the_selected_server(
    tmp_path: Path, proof: str | None, reason: str
) -> None:
    world = _World(_repo(tmp_path))
    completion = world.packet() / SELECTION_COMPLETION_NAME

    def change_completion() -> None:
        if proof is None:
            completion.unlink()
        else:
            completion.write_text(proof)

    world.after_run.append(change_completion)
    code, packet = _attempt(world)

    result = world.result(packet)
    assert result["carrier"]["verdict"] == "RED"
    assert result["errors"] == []
    assert not (packet / LAUNCH_REFUSAL_NAME).exists()
    assert code == 3
    assert result["not_admitted"] == [reason]


@pytest.mark.parametrize(
    ("claim", "reason"),
    [
        (None, "the selector left no session claim"),
        ("{", "the selector session claim is unreadable"),
        ("[]", "the selector session claim is invalid"),
        (
            '{"session_id":"other-session","pid":1,"started_ns":1}',
            "the selector completion session does not match the claim",
        ),
    ],
    ids=["missing", "partial", "not-one-object", "mismatch"],
)
def test_admission_requires_the_completing_sessions_claim(
    tmp_path: Path, claim: str | None, reason: str
) -> None:
    world = _World(_repo(tmp_path))
    claim_path = world.packet() / SESSION_CLAIM_NAME

    def change_claim() -> None:
        if claim is None:
            claim_path.unlink()
        else:
            claim_path.write_text(claim)

    world.after_run.append(change_claim)
    code, packet = _attempt(world)

    result = world.result(packet)
    assert result["errors"] == []
    assert result["carrier"]["verdict"] == "RED"
    assert code == 3
    assert result["not_admitted"] == [reason]


@pytest.mark.parametrize(
    ("faults", "attempts"),
    [
        ([{"vanished": [41], "complete": False}], 3),
        ([{}, {"appeared": [45], "complete": False}], 4),
        ([{}, {"errors": [{"pid": 41, "errno": 5}]}], 4),
    ],
    ids=["churn-first", "churn-between-two-empties", "read-error-between"],
)
def test_an_incomplete_scan_is_retried_and_never_counted_as_an_empty_one(
    tmp_path: Path, faults: list[dict[str, object]], attempts: int
) -> None:
    world = _World(_repo(tmp_path))
    world.scan_faults = list(faults)

    code, packet = _attempt(world)

    (teardown,) = world.result(packet)["teardown"]
    assert code == 0
    assert (teardown["confirmed"], teardown["attempts"]) == (True, attempts)


@pytest.mark.parametrize(
    "fault",
    [
        OSError("docker is not answering"),
        {"vanished": [41], "complete": False},
        {"errors": [{"pid": 41, "errno": 5}]},
        {"probe_seen": False},
        {"denied": 3},
        {"marker": "queued-voice-fault-other"},
        {"token": "an-earlier-token"},
        {"processes": None},
    ],
    ids=[
        "raises",
        "always-churning",
        "read-error",
        "blind",
        "denied",
        "another-marker",
        "stale-token",
        "no-list",
    ],
)
def test_a_census_that_cannot_answer_confirms_nothing(
    tmp_path: Path, fault: dict[str, object] | Exception
) -> None:
    world = _World(_repo(tmp_path))
    world.census_fault = fault

    code, packet = _attempt(world)

    recovery = json.loads((packet / control.RECOVERY_NAME).read_text())
    assert code == 3
    assert world.result(packet)["not_admitted"] == [
        f"teardown of {_MARKER} is not confirmed"
    ]
    assert recovery["unconfirmed"][0]["problems"]
    assert recovery["unconfirmed"][0]["attempts"] == control.TEARDOWN_ATTEMPTS


def test_a_run_that_failed_keeps_its_primary_error_beside_the_teardown_state(
    tmp_path: Path,
) -> None:
    world = _World(_repo(tmp_path), fails=True)

    code, packet = _attempt(world)

    result = world.result(packet)
    recovery = json.loads((packet / control.RECOVERY_NAME).read_text())
    assert code == 3
    assert "the runner could not start" in result["errors"][0]
    assert recovery["primary_errors"] == result["errors"]
    assert recovery["unconfirmed"] == [
        {
            "marker": None,
            "confirmed": False,
            "attempts": 0,
            "problems": ["something was started and no marker is known to census"],
            "survivors": None,
        }
    ]


def test_a_server_the_selection_never_saw_is_still_censused(tmp_path: Path) -> None:
    """The plugin did not load; the runner's own record names what it started."""
    world = _World(_repo(tmp_path), witnessed=False)
    world.record = _RUN.format(n=1).replace("{server}", f".e2e-tmp/{_MARKER}")
    world.remaining[_MARKER] = [[_SURVIVOR]]

    code, packet = _attempt(world)

    assert code == 3
    assert (
        f"teardown of {_MARKER} is not confirmed"
        in world.result(packet)["not_admitted"]
    )
    assert (packet / control.RECOVERY_NAME).exists()


def test_an_attempt_that_started_nothing_has_no_teardown_to_confirm(
    tmp_path: Path,
) -> None:
    world = _World(_repo(tmp_path), ready=2)

    code, packet = _attempt(world)

    assert code == 3
    assert world.result(packet)["teardown"] == []
    assert not (packet / control.RECOVERY_NAME).exists()
    assert not any(event.startswith("census") for event in world.events)


def test_only_this_fixtures_own_marker_is_ever_censused(tmp_path: Path) -> None:
    world = _World(_repo(tmp_path), marker="e2e-data-dogfood")

    code, packet = _attempt(world)

    assert code == 3
    assert not any(event.startswith("census") for event in world.events)
    assert (
        "e2e-data-dogfood is not a queued-voice server's marker"
        in world.result(packet)["not_admitted"]
    )


# --- the restored pair ----------------------------------------------------------


def _mutant_done(tmp_path: Path, **options: object) -> tuple[Path, Path]:
    """A finished mutant attempt; its repository and its packet."""
    repo = _repo(tmp_path)
    world = _World(repo, **options)  # pyright: ignore[reportArgumentType]
    _, packet = _attempt(world)
    return repo, packet


def _restored(repo: Path, mutant_packet: Path | None) -> _World:
    return _World(
        repo, edit=_RESTORED, marker=_RESTORED_MARKER, mutant_packet=mutant_packet
    )


def test_the_restored_plan_is_its_own_authorization(tmp_path: Path) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    mutant_plan = _plan(repo)
    world = _restored(repo, mutant_packet)

    plan = world.plan()

    assert plan["blockers"] == []
    assert plan["authorizes"] == AUTHORIZES_RESTORED != AUTHORIZES
    assert plan_sha256(plan) != plan_sha256(mutant_plan)
    assert str(plan["packet"]).startswith(".e2e-tmp/isolation/restored-")
    assert plan["label"] != mutant_plan["label"]
    assert plan["pipeline_expected_sha256"] == _EDIT.baseline_sha256
    assert plan["mutant"] == {
        "packet": mutant_packet.relative_to(repo).as_posix(),
        "plan_sha256": plan_sha256(mutant_plan),
        "result_sha256": hashlib.sha256(
            (mutant_packet / "result.json").read_bytes()
        ).hexdigest(),
        "marker": _MARKER,
        "carrier": json.loads((mutant_packet / "result.json").read_text())["carrier"],
        "canonical_tree_sha256": mutant_plan["canonical_tree_sha256"],
        "repo_tree_sha256": mutant_plan["repo_tree_sha256"],
        "repo_census_sha256": hashlib.sha256(
            (mutant_packet / control.REPO_CENSUS_NAME).read_bytes()
        ).hexdigest(),
    }
    assert plan["canonical_tree_sha256"] == mutant_plan["canonical_tree_sha256"]
    assert plan["repo_tree_sha256"] == mutant_plan["repo_tree_sha256"]

    assert _execute(world, repo.parent / "authorization-mutant.json") == 2
    assert world.locks == 0


@pytest.mark.parametrize(
    ("spoil", "blocker"),
    [
        ("absent", "the restored run names no mutant packet"),
        ("unfinished", "has no result: that attempt is not finished"),
        ("not-admitted", "the mutant attempt's evidence was not admitted"),
        ("restored", "is not a mutant attempt"),
        ("foreign-marker", "names no queued-voice server of its own"),
        ("elsewhere", "is not under this repository"),
    ],
)
def test_a_restored_run_without_a_finished_admitted_mutant_attempt_is_blocked(
    tmp_path: Path, spoil: str, blocker: str
) -> None:
    repo, mutant_packet = _mutant_done(
        tmp_path, **({"witnessed": False} if spoil == "not-admitted" else {})
    )
    reference: Path | None = mutant_packet
    if spoil == "absent":
        reference = None
    elif spoil == "unfinished":
        (mutant_packet / "result.json").unlink()
    elif spoil == "restored":
        manifest = load_manifest(mutant_packet)
        (mutant_packet / MANIFEST_NAME).write_text(
            json.dumps({**manifest, "mode": "restored"})
        )
    elif spoil == "foreign-marker":
        result = json.loads((mutant_packet / "result.json").read_text())
        (mutant_packet / "result.json").write_text(
            json.dumps({**result, "marker": "e2e-data-dogfood"})
        )
    elif spoil == "elsewhere":
        reference = tmp_path / "copied-packet"
        mutant_packet.rename(reference)
    world = _restored(repo, reference)

    blockers = cast("list[str]", world.plan()["blockers"])
    assert len(blockers) == 1
    assert blocker in blockers[0]
    assert _execute(world, _authorize(world)) == 2
    assert (world.locks, world.runs) == (0, [])


def test_the_restored_run_witnesses_canonical_bytes_through_serving(
    tmp_path: Path,
) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    world = _restored(repo, mutant_packet)

    code, packet = _attempt(world)

    result = world.result(packet)
    manifest = load_manifest(packet)
    assert code == 0
    assert result["status"] == "EVIDENCE_ADMITTED"
    assert manifest["mode"] == "restored"
    assert manifest["differing"] == []
    assert (packet / RESTORED_DIR / "therapy" / PIPELINE).read_bytes() == _BASELINE
    assert {
        (bound["source_sha256"], RESTORED_DIR in bound["filename"])
        for bound in result["bindings"]
    } == {(_EDIT.baseline_sha256, True)}
    assert result["carrier"]["verdict"] == "PASS"
    assert str(result["adjudication"]).startswith("PENDING")
    assert result["mutant_gone_before_launch"]["confirmed"] is True
    assert [
        (report["marker"], report["confirmed"]) for report in result["teardown"]
    ] == [(_RESTORED_MARKER, True), (_MARKER, True)]
    assert world.events == [
        "lock",
        *[f"census:{_MARKER}"] * 2,
        "run",
        *[f"census:{_RESTORED_MARKER}"] * 2,
        *[f"census:{_MARKER}"] * 2,
        "unlock",
    ]


@pytest.mark.parametrize("cause", ["survivor", "blind"])
def test_a_mutant_process_not_shown_gone_stops_the_restored_run_before_launch(
    tmp_path: Path, cause: str
) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    world = _restored(repo, mutant_packet)
    if cause == "survivor":
        world.remaining[_MARKER] = [[_SURVIVOR]]
    else:
        world.census_fault = {"probe_seen": False}

    code, packet = _attempt(world)

    assert code == 2
    assert world.events == [
        "lock",
        *[f"census:{_MARKER}"] * control.PRELAUNCH_ATTEMPTS,
        "unlock",
    ]
    assert (world.preflights, world.runs) == (0, [])
    assert not packet.exists()


def test_a_mutant_process_alive_after_the_restored_run_is_not_admitted(
    tmp_path: Path,
) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    world = _restored(repo, mutant_packet)
    world.remaining[_MARKER] = [[], [], [_SURVIVOR]]

    code, packet = _attempt(world)

    recovery = json.loads((packet / control.RECOVERY_NAME).read_text())
    assert code == 3
    assert world.result(packet)["not_admitted"] == [
        f"teardown of {_MARKER} is not confirmed"
    ]
    assert [report["marker"] for report in recovery["unconfirmed"]] == [_MARKER]


def test_a_restored_process_that_ran_the_mutant_source_is_not_admitted(
    tmp_path: Path,
) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    world = _restored(repo, mutant_packet)
    mutant_root = (
        "/e2e-tmp/"
        + mutant_packet.relative_to(repo / ".e2e-tmp").as_posix()
        + f"/{SNAPSHOT_DIR}"
    )
    world.witness_root = mutant_root

    code, packet = _attempt(world)

    assert code == 3
    not_admitted = world.result(packet)["not_admitted"]
    assert f"pid 302 executed {mutant_root}/therapy/{PIPELINE}, not the snapshot" in (
        not_admitted
    )


def test_matching_selection_and_witness_from_a_wrong_root_are_not_admitted(
    tmp_path: Path,
) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    world = _restored(repo, mutant_packet)
    world.selection_root = world.witness_root = "/e2e-tmp/other/restored-src"

    code, packet = _attempt(world)

    assert code == 3
    assert (
        "the selector used a source root outside the planned packet"
        in (world.result(packet)["not_admitted"])
    )
    assert (
        "pid 302 did not start with the snapshot first on its path"
        in (world.result(packet)["not_admitted"])
    )


@pytest.mark.parametrize(
    ("splice", "reason"),
    [
        ("result-and-census", "its plan names another packet or mode"),
        ("manifest", "its manifest does not match its authorized plan"),
        ("marker", "its selector names another server or source root"),
    ],
)
def test_restored_cannot_adopt_another_packets_evidence(
    tmp_path: Path, splice: str, reason: str
) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    if splice == "result-and-census":
        # B ran on the current baseline; its result and census agree with each other.
        (repo / "tests/scripts/repeat_e2e.sh").write_text("echo newer runner\n")
        # Even a matching marker and unchanged canonical bytes are not enough.
        (repo / ".e2e-tmp" / _MARKER).rename(repo / ".e2e-tmp" / "first-server")
        other = _World(repo)
        code, other_packet = _attempt(other)
        assert code == 0
        assert other_packet != mutant_packet
        for name in ("result.json", control.REPO_CENSUS_NAME):
            shutil.copyfile(other_packet / name, mutant_packet / name)
    elif splice == "manifest":
        path = mutant_packet / MANIFEST_NAME
        path.write_text(
            json.dumps(
                {**load_manifest(mutant_packet), "canonical_tree_sha256": "0" * 64}
            )
        )
    else:
        path = mutant_packet / SELECTION_NAME
        selection = json.loads(path.read_text())
        path.write_text(json.dumps({**selection, "marker": "queued-voice-fault-other"}))
    world = _restored(repo, mutant_packet)

    code, packet = _attempt(world)

    assert code == 2
    assert any(
        reason in blocker for blocker in cast("list[str]", world.plan()["blockers"])
    )
    assert world.locks == 0
    assert not packet.exists()


def test_restored_requires_completion_proof_from_the_mutant(tmp_path: Path) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    (mutant_packet / SELECTION_COMPLETION_NAME).unlink()
    world = _restored(repo, mutant_packet)

    code, packet = _attempt(world)

    assert code == 2
    assert "the selector left no completion record" in cast(
        "list[str]", world.plan()["blockers"]
    )
    assert world.locks == 0
    assert not packet.exists()


def test_a_spent_packet_refuses_before_the_lock_even_with_no_run_pointer(
    tmp_path: Path,
) -> None:
    world = _World(_repo(tmp_path))
    world.record = None
    authorization = _authorize(world)

    assert _execute(world, authorization) == 3
    assert _execute(world, authorization) == 2

    assert (world.locks, len(world.runs)) == (1, 1)


def test_an_ignored_file_appearing_in_the_package_starts_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Git does not list it, so only the package's own census can refuse it."""
    repo = _repo(tmp_path)
    world = _World(repo)

    def listed(root: Path) -> list[str]:
        return [name for name in _tracked(root) if not name.endswith(".ignored")]

    world.on_lock.append(
        lambda: (repo / "src/therapy/scratch.ignored").write_bytes(b"x = 1\n")
    )
    plan = control.build_plan(repo, ".e2e-tmp/isolation", _EDIT, listed)
    authorization = tmp_path / "authorization.json"
    authorization.write_text(
        json.dumps({"plan_sha256": plan_sha256(plan), "authorizes": AUTHORIZES})
    )

    code = control.execute(
        repo, authorization, world.hooks(), {}, ".e2e-tmp/isolation", _EDIT, listed
    )

    assert code == 2
    assert json.loads(capsys.readouterr().out)["refused"] == [
        "canonical source is not its expected baseline"
    ]
    assert (world.preflights, world.runs) == (0, [])


# --- the restored run stands on the mutant run's own baseline ------------------


@pytest.mark.parametrize(
    ("drifted", "blockers"),
    [
        ("tests/scripts/repeat_e2e.sh", ["the repository is not the mutant attempt's"]),
        (
            "src/therapy/server/static/app.js",
            [
                "canonical source is not the mutant attempt's",
                "the repository is not the mutant attempt's",
            ],
        ),
        (
            "tests/scripts/added_since.py",
            ["the repository is not the mutant attempt's"],
        ),
    ],
    ids=["harness-file", "another-canonical-module", "new-file"],
)
def test_anything_changed_between_the_two_attempts_blocks_the_restored_run(
    tmp_path: Path, drifted: str, blockers: list[str]
) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    (repo / drifted).write_bytes(b"changed between the attempts\n")
    world = _restored(repo, mutant_packet)

    assert world.plan()["blockers"] == blockers
    assert _execute(world, _authorize(world)) == 2
    assert (world.locks, world.runs) == (0, [])


@pytest.mark.parametrize(
    ("tampered", "blocker"),
    [
        ("plan", "result does not hash to the plan it names"),
        ("census", "saved census is not the one its plan authorized"),
        ("no-census", "has no readable repository census"),
    ],
)
def test_a_mutant_packet_that_does_not_hold_its_own_baseline_is_blocked(
    tmp_path: Path, tampered: str, blocker: str
) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    saved = mutant_packet / control.REPO_CENSUS_NAME
    if tampered == "plan":
        result = json.loads((mutant_packet / "result.json").read_text())
        result["plan"]["repo_tree_sha256"] = "0" * 64
        (mutant_packet / "result.json").write_text(json.dumps(result))
    elif tampered == "census":
        census_now = json.loads(saved.read_text())
        census_now["tests/scripts/repeat_e2e.sh"] = "0" * 64
        saved.write_text(json.dumps(census_now))
    else:
        saved.unlink()
    world = _restored(repo, mutant_packet)

    blockers = cast("list[str]", world.plan()["blockers"])
    assert len(blockers) == 1
    assert blocker in blockers[0]
    assert _execute(world, _authorize(world)) == 2
    assert world.locks == 0


def test_a_mutant_reference_changed_between_the_plan_and_the_launch_starts_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    world = _restored(repo, mutant_packet)
    result = mutant_packet / "result.json"
    world.on_lock.append(lambda: result.write_text(result.read_text() + "\n"))
    capsys.readouterr()

    code, packet = _attempt(world)

    assert code == 2
    assert json.loads(capsys.readouterr().out)["refused"] == [
        "the mutant reference changed since the plan"
    ]
    assert world.events == ["lock", "unlock"]
    assert not packet.exists()


def test_a_mutant_reference_changed_during_the_restored_run_is_not_admitted(
    tmp_path: Path,
) -> None:
    repo, mutant_packet = _mutant_done(tmp_path)
    world = _restored(repo, mutant_packet)
    saved = mutant_packet / control.REPO_CENSUS_NAME
    world.after_run.append(lambda: saved.write_text(saved.read_text() + "\n"))

    code, packet = _attempt(world)

    assert code == 3
    assert world.result(packet)["not_admitted"] == [
        "the mutant reference changed during the attempt"
    ]
