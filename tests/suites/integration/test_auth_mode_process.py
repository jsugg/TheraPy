"""Exercise the auth setting at the server and supervisor entry points."""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3]
SERVER = (sys.executable, "-m", "therapy.server")
WATCHDOG = ("uv", "run", "--frozen", "python", "scripts/watchdog.py")
REJECTED_MODES = (
    "require",
    "requred",
    "legacy1",
    "off",
    "on",
    "true",
    "0",
    "1",
    "Required !",
    '"required"',
    "requir\ned\r\t\x1b\u200b",
)


def _watchdog_exec(trace: Path) -> tuple[int, list[str]]:
    execs = [line for line in trace.read_text().splitlines() if " execve(" in line]
    for index, line in enumerate(execs):
        if '"scripts/watchdog.py"' in line and '"--frozen"' not in line:
            return int(line.split()[0]), execs[index + 1 :]
    raise AssertionError("The production command did not exec the watchdog")


@contextmanager
def _server(
    mode: str | None, data_dir: Path, *, watchdog: bool = False, traced: bool = False
) -> Generator[tuple[subprocess.Popen[bytes], httpx.Client, int], None, None]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "THERAPY_HOST": "127.0.0.1",
        "THERAPY_PORT": str(port),
        "THERAPY_DATA_DIR": str(data_dir),
        "THERAPY_TEST_MODE": "1",
        "THERAPY_ENVIRONMENT": "test",
        "THERAPY_VOICE_WORKERS": "1",
        "THERAPY_INTERACTION_BACKEND": "journal",
        "THERAPY_OTEL_ENABLED": "0",
        "THERAPY_STALL_DUMP": "0",
        "WATCHDOG_URL": f"{url}/health",
        "UV_NO_SYNC": "1",
    }
    env.pop("WATCHDOG_CMD", None)
    if mode is None:
        env.pop("THERAPY_AUTH", None)
    else:
        env["THERAPY_AUTH"] = mode

    cmd = WATCHDOG if watchdog else SERVER
    trace = data_dir / "startup.trace"
    if traced:
        strace = shutil.which("strace")
        if strace is None:
            pytest.skip("strace is required to observe the startup syscalls")
        cmd = (
            strace,
            "-f",
            "-qq",
            "-yy",
            "--kill-on-exit",
            "-e",
            "trace=bind,listen,execve,clone,clone3,fork,vfork",
            "-o",
            str(trace),
            *cmd,
        )

    with (
        (data_dir / "stdout").open("wb") as stdout,
        (data_dir / "stderr").open("wb") as stderr,
        subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, start_new_session=True
        ) as server,
        httpx.Client(base_url=url, timeout=1, trust_env=False) as client,
    ):
        try:
            yield server, client, port
        finally:
            if server.poll() is None:
                try:
                    pid = _watchdog_exec(trace)[0] if watchdog else server.pid
                except AssertionError:
                    pid = server.pid
                try:
                    if watchdog and pid != server.pid:
                        os.kill(pid, signal.SIGTERM)
                    else:
                        os.killpg(server.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def _listens(server: subprocess.Popen[bytes], client: httpx.Client) -> bool:
    deadline = time.monotonic() + 30
    while server.poll() is None:
        try:
            if client.get("/health").status_code == 200:
                return True
        except httpx.RequestError:
            pass
        if time.monotonic() >= deadline:
            pytest.fail("Server neither exited nor answered /health")
        time.sleep(0.05)
    return False


def _assert_no_http_listener(trace: Path, port: int) -> None:
    attempts = [
        line
        for line in trace.read_text().splitlines()
        if (" bind(" in line and f"htons({port})" in line)
        or (" listen(" in line and f"127.0.0.1:{port}" in line)
    ]
    assert not attempts, f"Rejected startup reached HTTP bind/listen: {attempts}"


def _diagnostic(mode: str) -> str:
    return f"Invalid THERAPY_AUTH={ascii(mode)}. Use empty, legacy, or required."


def _cpu_ticks(pid: int) -> int:
    stats = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    user_ticks, system_ticks = stats[11:13]
    return int(user_ticks) + int(system_ticks)


@pytest.mark.parametrize("mode", REJECTED_MODES)
def test_server_refuses_an_unknown_auth_mode(mode: str, tmp_path: Path) -> None:
    with _server(mode, tmp_path, traced=True) as (server, client, port):
        started = _listens(server, client)
        _assert_no_http_listener(tmp_path / "startup.trace", port)
        assert not started
        assert server.returncode == 1
        diagnostics = [
            line
            for line in (tmp_path / "stderr").read_text().splitlines()
            if "THERAPY_AUTH" in line
        ]
        assert diagnostics == [_diagnostic(mode)]


@pytest.mark.parametrize("mode", REJECTED_MODES)
def test_watchdog_idles_without_starting_a_child_for_unknown_auth_mode(
    mode: str, tmp_path: Path
) -> None:
    trace = tmp_path / "startup.trace"
    stdout = tmp_path / "stdout"
    stderr = tmp_path / "stderr"
    with _server(mode, tmp_path, watchdog=True, traced=True) as (server, _, port):
        deadline = time.monotonic() + 15
        while "THERAPY_AUTH" not in stderr.read_text() and server.poll() is None:
            assert time.monotonic() < deadline, (stdout.read_text(), stderr.read_text())
            time.sleep(0.05)

        pid, _ = _watchdog_exec(trace)
        cpu_ticks = _cpu_ticks(pid)
        time.sleep(2)
        assert server.poll() is None
        _, child_execs = _watchdog_exec(trace)
        assert not child_execs, f"Watchdog started a child: {child_execs[:3]}"
        forks = [
            line
            for line in trace.read_text().splitlines()
            if line.split(maxsplit=1)[0] == str(pid)
            and any(
                f" {call}(" in line for call in ("clone", "clone3", "fork", "vfork")
            )
        ]
        assert not forks, f"Watchdog created a process or thread: {forks}"
        _assert_no_http_listener(trace, port)
        assert _cpu_ticks(pid) - cpu_ticks <= os.sysconf("SC_CLK_TCK") / 10
        assert stdout.read_text() == ""
        assert stderr.read_text().splitlines() == [_diagnostic(mode)]
    assert server.returncode == 0


@pytest.mark.parametrize(
    ("mode", "sessions_status", "me_status"),
    [
        (None, 200, 404),
        ("", 200, 404),
        ("legacy", 200, 404),
        ("required", 401, 401),
        (" ReQuIrEd ", 401, 401),
    ],
)
def test_server_accepts_the_documented_auth_modes(
    mode: str | None, sessions_status: int, me_status: int, tmp_path: Path
) -> None:
    with _server(mode, tmp_path) as (server, client, _):
        assert _listens(server, client), f"Server exited with {server.returncode}"
        assert client.get("/api/sessions").status_code == sessions_status
        assert client.get("/api/auth/me").status_code == me_status


def test_watchdog_serves_an_accepted_auth_mode(tmp_path: Path) -> None:
    with _server("required", tmp_path, watchdog=True, traced=True) as (
        server,
        client,
        _,
    ):
        assert _listens(server, client), f"Watchdog exited with {server.returncode}"
        assert client.get("/api/sessions").status_code == 401
        assert client.get("/api/auth/me").status_code == 401
