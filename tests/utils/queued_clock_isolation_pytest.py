"""Select the mutant source snapshot for the one queued-voice server, and nothing else.

One-off diagnostic instrumentation for the queued-clock G-14 negative control.
Loaded only when named: `-p tests.utils.queued_clock_isolation_pytest
--queued-clock-packet=<packet>`, appended to the carrier's unchanged node by
`tests/scripts/repeat_e2e.sh`'s extra arguments.

For the session it replaces `tests.utils.isolated_server._container_launch`
with a wrapper that adds three variables to the `docker compose exec` of the
marked queued-voice server: the snapshot on `PYTHONPATH`, no bytecode writes,
and the import witness's record directory. They travel as `-e` flags of that one
exec, so the host pytest, every other process and the dogfood server never see
them. Anything but exactly one such launch stops the run before it starts.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import pytest

from tests.utils.queued_clock_import_witness import WITNESS_DIR_ENV
from tests.utils.queued_clock_isolation import (
    DECLARED_EDIT,
    EDITS,
    LAUNCH_REFUSAL_NAME,
    RECORDS_DIR,
    SELECTION_COMPLETION_NAME,
    SELECTION_NAME,
    SESSION_CLAIM_NAME,
    WITNESS_DIR,
    Edit,
    IsolationRefused,
    load_manifest,
    require_snapshot,
)

PACKET_OPTION = "--queued-clock-packet"
MARKER_KEY = "THERAPY_E2E_SERVER_ID"
MARKER_PREFIX = "queued-voice-fault-"
_SELECTED_KEYS = ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE", WITNESS_DIR_ENV)
_SESSION_ID = pytest.StashKey[str]()

type Launch = Callable[
    [Mapping[str, str], Sequence[str]], tuple[list[str], dict[str, str]]
]


class Selection:
    """The session's one wrapped launch, and the record of what it added."""

    def __init__(
        self,
        packet: Path,
        *,
        session_id: str,
        original: Launch,
        in_container: Callable[[Path], str],
        expected_command: Sequence[str],
        expected_env: Mapping[str, str],
        canonical: Path,
        host_environ: Mapping[str, str],
        edit: Edit = DECLARED_EDIT,
    ) -> None:
        self._packet = packet
        self._session_id = session_id
        self._original = original
        self._in_container = in_container
        self._expected_command = list(expected_command)
        self._expected_env = dict(expected_env)
        self._canonical = canonical
        self._host_environ = host_environ
        self._edit = edit
        self.launches = 0
        self._refusals = 0
        self._marker: str | None = None

    def added(self) -> dict[str, str]:
        """The three variables the marked server's exec gains."""
        return {
            "PYTHONPATH": os.pathsep.join(
                self._in_container(self._packet / name)
                for name in (self._edit.snapshot_dir, WITNESS_DIR)
            ),
            "PYTHONDONTWRITEBYTECODE": "1",
            WITNESS_DIR_ENV: self._in_container(self._packet / RECORDS_DIR),
        }

    def launch(
        self, env: Mapping[str, str], command: Sequence[str]
    ) -> tuple[list[str], dict[str, str]]:
        """`_container_launch`, with the snapshot selected for the marked server only."""
        refusal = self._packet / LAUNCH_REFUSAL_NAME
        try:
            if self._refusals or refusal.exists():
                raise IsolationRefused("the selector already refused a launch")
            return self._launch(env, command)
        except (IsolationRefused, OSError) as error:
            self._refusals += 1
            try:
                with refusal.open("x", encoding="utf-8") as handle:
                    json.dump(
                        {"marker": env.get(MARKER_KEY), "reason": str(error)}, handle
                    )
                    handle.write("\n")
            except FileExistsError:
                # The first refusal is sticky, even if the caller catches it.
                pass
            raise

    def complete(self) -> None:
        """Write the session's final launch counts once, even on failure."""
        record = {
            "session_id": self._session_id,
            "launches": self.launches,
            "refusals": self._refusals,
            "marker": self._marker,
        }
        with (self._packet / SELECTION_COMPLETION_NAME).open(
            "x", encoding="utf-8"
        ) as handle:
            json.dump(record, handle)
            handle.write("\n")

    def _launch(
        self, env: Mapping[str, str], command: Sequence[str]
    ) -> tuple[list[str], dict[str, str]]:
        marker = env.get(MARKER_KEY, "")
        if not marker.startswith(MARKER_PREFIX):
            raise IsolationRefused(f"launch {marker!r} is not the queued-voice server")
        if self.launches:
            raise IsolationRefused(f"a second queued-voice server launch, {marker!r}")
        if list(command) != self._expected_command:
            raise IsolationRefused(f"unexpected command {list(command)}")
        for key, value in self._expected_env.items():
            if env.get(key) != value:
                raise IsolationRefused(f"{key} is {env.get(key)!r}, not {value!r}")
        if "THERAPY_TEST_MODE" in env:
            raise IsolationRefused("THERAPY_TEST_MODE is set on the real-model server")
        if env.get("THERAPY_DATA_DIR", "").rpartition("/")[2] != marker:
            raise IsolationRefused(f"the data dir is not {marker}'s own")
        taken = [key for key in _SELECTED_KEYS if key in env]
        if taken:
            raise IsolationRefused(f"the launch already sets {taken}")
        if "PYTHONPATH" in self._host_environ:
            raise IsolationRefused("the host environment exports PYTHONPATH")
        require_snapshot(
            load_manifest(self._packet), self._canonical, self._packet, self._edit
        )
        added = self.added()
        flags = [
            flag for key, value in added.items() for flag in ("-e", f"{key}={value}")
        ]
        plain_argv, plain_host = self._original(env, command)
        argv, host_env = self._original({**env, **added}, command)
        if host_env != plain_host:
            raise IsolationRefused("the selection changed the exec's host environment")
        if not any(
            argv == [*plain_argv[:at], *flags, *plain_argv[at:]]
            for at in range(len(plain_argv) + 1)
        ):
            raise IsolationRefused("the selection changed more than its own exec flags")
        self.launches += 1
        record = {
            "marker": marker,
            "added": added,
            "command": list(command),
            "argv": argv,
            "time_ns": time.time_ns(),
        }
        with (self._packet / SELECTION_NAME).open("x", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, sort_keys=True)
            handle.write("\n")
        self._marker = marker
        return argv, host_env


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the packet this plugin selects; it does nothing without one."""
    parser.addoption(
        PACKET_OPTION,
        action="store",
        default=None,
        help="Packet directory made by tests/scripts/run_queued_clock_control.py.",
    )


def _packet(config: pytest.Config) -> Path:
    value = config.getoption(PACKET_OPTION)
    if not isinstance(value, str) or not value:
        raise pytest.UsageError(f"this plugin requires {PACKET_OPTION}=<packet>")
    return Path(value).resolve()


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Claim the validated packet before collection or any selected launch."""
    if hasattr(config, "workerinput") or config.getoption("numprocesses", None):
        raise pytest.UsageError("the queued-clock selection counts one process only")
    try:
        packet = _packet(config)
        load_manifest(packet)
    except (OSError, ValueError, IsolationRefused) as error:
        raise pytest.UsageError(f"unusable queued-clock packet: {error}") from error
    session_id = uuid4().hex
    claim = {"session_id": session_id, "pid": os.getpid(), "started_ns": time.time_ns()}
    try:
        with (packet / SESSION_CLAIM_NAME).open("x", encoding="utf-8") as handle:
            json.dump(claim, handle)
            handle.write("\n")
    except FileExistsError as error:
        raise pytest.UsageError(
            f"queued-clock packet already claimed: {packet}"
        ) from error
    except OSError as error:
        raise pytest.UsageError(
            f"cannot claim queued-clock packet {packet}: {error}"
        ) from error
    config.stash[_SESSION_ID] = session_id


@contextmanager
def selected(
    packet: Path, edit: Edit | None = None, *, session_id: str
) -> Generator[Selection]:
    """Wrap the harness's launch for as long as the block runs, then put it back.

    Which pinned edit applies is the packet's declared mode, never its contents.
    """
    if edit is None:
        mode = load_manifest(packet).get("mode")
        if not isinstance(mode, str) or mode not in EDITS:
            raise IsolationRefused(f"the packet declares no known mode: {mode!r}")
        edit = EDITS[mode]
    # Imported here: a `-p` plugin loads before the suite's own conftests.
    from tests.suites.e2e.queued_voice_server import QUEUED_VOICE_FAULT_ENV
    from tests.utils import isolated_server

    selection = Selection(
        packet,
        session_id=session_id,
        original=isolated_server._container_launch,  # pyright: ignore[reportPrivateUsage]
        in_container=isolated_server._in_container,  # pyright: ignore[reportPrivateUsage]
        expected_command=isolated_server._SUPERVISOR_COMMAND,  # pyright: ignore[reportPrivateUsage]
        expected_env=QUEUED_VOICE_FAULT_ENV,
        canonical=Path(isolated_server.__file__).resolve().parents[2] / "src/therapy",
        host_environ=os.environ,
        edit=edit,
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(isolated_server, "_container_launch", selection.launch)
            yield selection
    finally:
        selection.complete()


@pytest.fixture(scope="session", autouse=True)
def _queued_clock_mutant_selection(  # pyright: ignore[reportUnusedFunction]
    request: pytest.FixtureRequest,
) -> Iterator[None]:
    with selected(
        _packet(request.config), session_id=request.config.stash[_SESSION_ID]
    ):
        yield
