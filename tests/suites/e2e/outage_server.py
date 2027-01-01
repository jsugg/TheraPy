"""The real server as a process of this host, to kill, freeze, stop and start again.

The shared e2e servers live in the app container, where a test cannot take the
whole server away and bring it back on the same port and data. This one is
`python -m therapy.server` with its own inference service and conversation workers and
a throwaway data directory: every process and every wire is the shipped one. The speech
engines (`outage_speech`) and the reply model (`ReplyModel`) stand in, through the seams
made for it. The model answers each message with its own words, so a reply names the
message it is for.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Final, cast

from tests.suites.e2e.outage_speech import FAULTS_ENV, PHRASES

_ROOT: Final = Path(__file__).resolve().parents[3]
_ENGINES: Final = "tests.suites.e2e.outage_speech"
_READY_WITHIN_S: Final = 180.0


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return cast(int, probe.getsockname()[1])


class ReplyModel:
    """An OpenAI-compatible model that answers "Heard: <all that was said since its last reply>"."""

    def __init__(self) -> None:
        self.failing = False
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if model.failing:
                    self.send_error(500)
                    return
                said: list[str] = []
                for message in request["messages"]:
                    content = message["content"]
                    parts = cast("list[dict[str, str]]", content or [])
                    text = content if isinstance(content, str) else " ".join(part.get("text", "") for part in parts)
                    if message["role"] == "assistant":
                        said = []
                    elif message["role"] == "user":
                        said += [words for _, words, _ in PHRASES.values() if words in text]
                reply = f"Heard: {' '.join(said)}"
                if not request.get("stream"):
                    self._send("application/json", json.dumps({
                        "id": "r", "object": "chat.completion", "model": "stand-in",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": reply}}],
                    }))
                    return
                chunks = [{"role": "assistant", "content": ""}, {"content": reply}, {}]
                body = "".join(
                    "data: " + json.dumps({
                        "id": "r", "object": "chat.completion.chunk", "model": "stand-in",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None if delta else "stop"}],
                    }) + "\n\n" for delta in chunks
                )
                self._send("text/event-stream", body + "data: [DONE]\n\n")

            def _send(self, kind: str, body: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.end_headers()
                self.wfile.write(body.encode())

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()


class OutageServer:
    """One server, across every stop and start of it."""

    def __init__(self, *, workers: int = 2, extra_env: dict[str, str] | None = None) -> None:
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        # Short, whatever TMPDIR is: a socket's path has 108 bytes at most.
        self.data = Path(tempfile.mkdtemp(prefix="outage-", dir="/tmp"))  # noqa: S108
        self.log = self.data / "server.log"
        self.model = ReplyModel()
        self._env = {
            **{key: value for key, value in os.environ.items() if not key.startswith("THERAPY_")},
            "PYTHONPATH": f"{_ROOT / 'src'}:{_ROOT}",
            "THERAPY_INFERENCE_DECODER_FACTORY": f"{_ENGINES}:create_decoder",
            "THERAPY_INFERENCE_SYNTHESIZER_FACTORY": f"{_ENGINES}:create_synthesizer",
            "THERAPY_INFERENCE_EMBEDDER_FACTORY": f"{_ENGINES}:create_embedder",
            "THERAPY_DATA_DIR": str(self.data / "data"),
            "THERAPY_ENVIRONMENT": "test",
            "THERAPY_LLM": "openai_compatible",
            "THERAPY_LLM_MODEL": "stand-in",
            "OPENAI_API_KEY": "stand-in",
            "OPENAI_BASE_URL": self.model.url,
            "THERAPY_HOST": "127.0.0.1",
            "THERAPY_PORT": str(self.port),
            "THERAPY_TURN_HOST": "127.0.0.1",
            "THERAPY_RESUME_WINDOW_SECS": "900",
            "THERAPY_VOICE_WORKERS": str(workers),
            FAULTS_ENV: str(self.data),
            "TMPDIR": str(self.data),
            **(extra_env or {}),
        }
        self._process: subprocess.Popen[bytes] | None = None

    def fail(self, part: str, failing: bool) -> None:
        """Have the reply model, the recogniser ("hearing") or the voice ("speaking") fail, or work again."""
        if part == "model":
            self.model.failing = failing
        elif failing:
            (self.data / part).touch()
        else:
            (self.data / part).unlink()

    def start(self, *, ready: bool = True) -> None:
        with self.log.open("ab") as log:
            self._process = subprocess.Popen(
                [sys.executable, "-m", "therapy.server"],
                env=self._env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        if ready:
            self.wait_ready()

    def wait_ready(self) -> None:
        deadline = time.monotonic() + _READY_WITHIN_S
        while time.monotonic() < deadline:
            assert self._process is not None
            if self._process.poll() is not None:
                raise AssertionError(f"the server ended at startup:\n{self.log.read_text()[-4000:]}")
            checks = self.checks()
            if all(checks.get(name) == "ready" for name in ("voice", "workers", "models")):
                return
            time.sleep(0.2)
        raise AssertionError(f"the server was not ready in time:\n{self.log.read_text()[-4000:]}")

    def checks(self) -> dict[str, str]:
        try:
            with urllib.request.urlopen(f"{self.url}/ready", timeout=2) as reply:  # noqa: S310
                return cast("dict[str, str]", json.load(reply)["checks"])
        except (OSError, ValueError):
            return {}

    def stop(self) -> None:
        """Take the whole server away at once, workers included."""
        process = self._process
        if process is None:
            return
        family = self._family()
        process.kill()
        for pid in family:
            if pid == process.pid:
                continue
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=30)
        self._process = None

    def workers(self) -> dict[int, int]:
        """Each conversation worker's slot and pid, from the process table."""
        return {
            int(argv[argv.index(b"--index") + 1]): pid
            for pid, argv in self._family().items() if b"therapy.voice.workers" in argv
        }

    def _family(self) -> dict[int, list[bytes]]:
        """Find this server's processes even when workers start their own sessions."""
        found: dict[int, list[bytes]] = {}
        proc = Path("/proc")
        if not proc.is_dir():
            import psutil

            process = self._process
            if process is None or process.poll() is not None:
                return found
            try:
                children = psutil.Process(process.pid).children(recursive=True)
            except psutil.Error:
                if process.poll() is None:
                    raise
                return found
            for child in children:
                try:
                    found[child.pid] = [os.fsencode(arg) for arg in child.cmdline()]
                except psutil.Error:
                    # Even a child whose argv is unavailable must be stopped.
                    found[child.pid] = []
            return found
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                environ = (entry / "environ").read_bytes()
                if f"THERAPY_PORT={self.port}\0".encode() in environ:
                    found[int(entry.name)] = (entry / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
        return found

    def records(self, name: str) -> list[dict[str, object]]:
        """Every record of one event this server has logged."""
        found: list[dict[str, object]] = []
        for line in self.log.read_text(errors="replace").splitlines():
            if f'"{name}"' not in line:
                continue
            try:
                record = cast("dict[str, object]", json.loads(line[line.index("{"):]))
            except ValueError:
                continue
            if record.get("event.name") == name:
                found.append(record)
        return found

    def worker_of_the_conversation(self) -> int:
        """The pid of the worker holding the newest connected peer."""
        promoted = [r for r in self.records("voice.dtls_transport") if r.get("outcome") == "connected"]
        assert promoted, "no peer has connected yet"
        return cast(int, promoted[-1]["pid"])

    def close(self) -> None:
        self.stop()
        self.model.close()
        if os.environ.get("THERAPY_OUTAGE_KEEP") != "1":
            shutil.rmtree(self.data, ignore_errors=True)


def wait_until(condition: Callable[[], object], within_s: float, what: str, tick: Callable[[], None]) -> None:
    """Wait for `condition`, letting `tick` keep the browser's events flowing."""
    deadline = time.monotonic() + within_s
    while not condition():
        assert time.monotonic() < deadline, f"not within {within_s:g} s: {what}"
        tick()
