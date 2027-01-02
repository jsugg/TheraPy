"""Real authenticated end-to-end voice transport parity across V2=0 (production) and V2=1 (staging).

Drives a real `OutageServer` subprocess with `THERAPY_AUTH=required` (real `peer_admission`)
behind a local TLS-terminating proxy (`THERAPY_PUBLIC_URL=https://localhost:<port>`),
a real voice worker process, real `SmallWebRTCTransport`, and real Chromium / WebKit browsers
in both production's buffered mode (`THERAPY_VOICE_STREAM_V2=0`) and streaming mode (`=1`),
including real hands-free -> manual handoff while the first upload is still in flight.
"""

from __future__ import annotations

import base64
import hashlib
import re
import shutil
import socket
import sqlite3
import ssl
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import (
    Browser,
    BrowserType,
    Page,
    Playwright,
    Request,
    Response,
    Route,
    WebSocket,
    expect,
)
from playwright.sync_api import (
    TimeoutError as PlaywrightTimeoutError,
)

from tests.suites.e2e.outage_server import OutageServer
from tests.suites.e2e.outage_speech import PHRASES
from tests.suites.e2e.test_an_outage_is_repaired_quietly_and_loses_nothing import (
    _AUDIO,  # pyright: ignore[reportPrivateUsage]
    _FRAMES_JS,  # pyright: ignore[reportPrivateUsage]
    _MICROPHONE_JS,  # pyright: ignore[reportPrivateUsage]
    _launch,  # pyright: ignore[reportPrivateUsage]
    _named,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.served_app import _certificate  # pyright: ignore[reportPrivateUsage]
from therapy.accounts.catalog import Catalog
from therapy.database import database_path
from therapy.memory.store import MemoryStore
from therapy.voice import stream_wire

pytestmark = pytest.mark.e2e

_ANSWERED_WITHIN_S: Final = 120.0
_VOICE_TURN_PATH: Final = re.compile(r"/api/sessions/([^/]+)/voice-turns/([^/?]+)")

_WIRE_OBSERVER_JS: Final = """
(() => {
  window.__dc_turns = {};
  window.__dc_acks = [];
  const create = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function (...args) {
    const channel = create.apply(this, args);
    const nativeSend = channel.send.bind(channel);
    channel.send = (data) => {
      try {
        const message = JSON.parse(data);
        if (message?.type === 'audio_turn' && typeof message.turn_id === 'string') {
          const turn = window.__dc_turns[message.turn_id] ||= {events: [], chunks: []};
          const pcmBytes = message.phase === 'chunk' && typeof message.pcm === 'string'
            ? atob(message.pcm).length
            : 0;
          turn.events.push({
            phase: message.phase ?? null,
            seq: typeof message.seq === 'number' ? message.seq : null,
            posted: message.posted === true,
            capture_mode: message.capture_mode ?? null,
            pcm_bytes: pcmBytes,
          });
          if (message.phase === 'chunk') {
            turn.chunks.push({
              seq: typeof message.seq === 'number' ? message.seq : null,
              pcm_bytes: pcmBytes,
              pcm_b64: typeof message.pcm === 'string' ? message.pcm : '',
            });
          }
        }
      } catch (_error) {}
      return nativeSend(data);
    };
    channel.addEventListener('message', (event) => {
      try {
        const message = JSON.parse(event.data);
        if (message?.type === 'audio_turn_ack') {
          window.__dc_acks.push({
            turn_id: message.turn_id ?? null,
            status: message.status ?? null,
            acceptance: message.acceptance ?? null,
            session_id: message.session_id ?? null,
            reason: message.reason ?? null,
          });
        }
      } catch (_error) {}
    });
    return channel;
  };
})();
"""


_DROP_SOCKET_JS: Final = """
(() => {
  const fault = "FAULT";
  window.__dropped = false;
  const Native = window.WebSocket;
  window.WebSocket = class extends Native {
    constructor(...args) {
      super(...args);
      if (!this.url.includes('/api/voice/stream')) return;
      this.addEventListener("message", event => {
        const message = JSON.parse(event.data);
        if (fault === "pcm" && window.__dropped) {
          event.stopImmediatePropagation();
        } else if (fault === "ack" && !window.__dropped &&
                   message.type === "audio_turn_ack" && message.acceptance === "durable_audio") {
          event.stopImmediatePropagation();
          window.__dropped = true;
          this.close(4000);
        }
      });
    }
    send(data) {
      super.send(data);
      if (fault === "pcm" && this.url.includes('/api/voice/stream') &&
          typeof data !== "string" && !window.__dropped) {
        window.__dropped = true;
        this.close(4000);
      }
    }
  };
})();
"""


class _LocalTlsProxy:
    """Terminate local HTTPS/WSS in front of `OutageServer`, matching production's proxy boundary.

    WebKit refuses `__Host-therapy_sid; Secure` cookies over `http://localhost`, and production
    terminates TLS at Caddy while setting `THERAPY_PUBLIC_URL=https://...` for `AccountMiddleware`
    and `admit_websocket`.
    """

    def __init__(self, cert_dir: Path) -> None:
        cert_dir.mkdir(parents=True, exist_ok=True)
        key_file, cert_file = _certificate(cert_dir)
        self._ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self._ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(64)
        self._listener.settimeout(0.5)
        self.port = cast(int, self._listener.getsockname()[1])
        self._backend_port = 0
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._sockets: set[socket.socket] = set()
        self._thread: threading.Thread | None = None

    def start(self, backend_port: int) -> None:
        self._backend_port = backend_port
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _track(self, sock: socket.socket) -> None:
        with self._lock:
            self._sockets.add(sock)

    def _untrack(self, sock: socket.socket) -> None:
        with self._lock:
            self._sockets.discard(sock)

    def _accept_loop(self) -> None:
        while not self._closed.is_set():
            try:
                client, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._serve_connection, args=(client,), daemon=True
            ).start()

    def _serve_connection(self, raw_client: socket.socket) -> None:
        tls_client: ssl.SSLSocket | None = None
        upstream: socket.socket | None = None
        try:
            raw_client.settimeout(10.0)
            tls_client = self._ctx.wrap_socket(raw_client, server_side=True)
            tls_client.settimeout(None)
            upstream = socket.create_connection(
                ("127.0.0.1", self._backend_port), timeout=10.0
            )
            upstream.settimeout(None)
            self._track(tls_client)
            self._track(upstream)

            def pump(src: socket.socket, dst: socket.socket) -> None:
                try:
                    while True:
                        chunk = src.recv(65536)
                        if not chunk:
                            break
                        dst.sendall(chunk)
                except OSError:
                    pass
                finally:
                    try:
                        dst.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass

            t1 = threading.Thread(target=pump, args=(tls_client, upstream), daemon=True)
            t2 = threading.Thread(target=pump, args=(upstream, tls_client), daemon=True)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
        except OSError:
            pass
        finally:
            for sock in (tls_client, upstream):
                if sock is not None:
                    self._untrack(sock)
                    try:
                        sock.close()
                    except OSError:
                        pass
            if tls_client is None:
                try:
                    raw_client.close()
                except OSError:
                    pass

    def close(self) -> None:
        self._closed.set()
        try:
            self._listener.close()
        except OSError:
            pass
        with self._lock:
            open_sockets = list(self._sockets)
            self._sockets.clear()
        for sock in open_sockets:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)


class _ParitySession:
    """One authenticated browser page exercising real microphone + WebRTC + HTTP/WS/DC delivery."""

    def __init__(
        self,
        page: Page,
        server: OutageServer,
        origin: str,
        invited_as: str,
        *,
        engine: str,
    ) -> None:
        self.page = page
        self.server = server
        self.engine = engine
        self.console: list[str] = []
        self.started = time.time()
        page.on(
            "console",
            lambda message: self.console.append(
                f"{time.time() - self.started:7.2f} {message.text[:240]}"
            ),
        )
        page.add_init_script(_MICROPHONE_JS)
        page.add_init_script(_FRAMES_JS)
        page.add_init_script(_WIRE_OBSERVER_JS)

        invitation, _ = Catalog(server.data / "data").create_invitation(
            ttl_seconds=3600
        )
        page.goto(f"{origin}/signin.html#invite={invitation}")
        page.locator("#email").fill(f"{invited_as}@example.test")
        for field in ("#password", "#confirm"):
            page.locator(field).fill("a synthetic passphrase")
        page.locator("#submit").click()
        about = page.locator("#profile-ask .profile-form")
        about.locator("[name=name]").fill(invited_as, timeout=60_000)
        about.locator("[name=day]").fill("17")
        about.locator("[name=month]").select_option("5")
        about.locator("[name=year]").fill("1990")
        about.locator("[type=submit]").click()
        page.locator("#therapy-lock-offer-later").click(timeout=60_000)

        page.wait_for_function(
            "() => typeof startConversation === 'function' && captureRuntime?.hydrated",
            timeout=90_000,
        )
        # Observe VAD readiness and local publication staging without modifying delivery behavior.
        page.evaluate("""() => {
          window.__vad_ready = false;
          window.__staged_turns = [];
          window.__parityDrafts = [];
          const origApply = window.applyGraphEffect;
          window.applyGraphEffect = (graph, effect) => {
            if (effect?.type === 'diagnostic' && effect.name === 'capture.vad' && effect.state === 'ready') {
              window.__vad_ready = true;
            }
            if (effect?.type === 'draft') {
              const {id, reason, disposition, continuity, pcm, rawCapture, missingPcm} = effect;
              window.__parityDrafts.push({
                id,
                reason,
                disposition,
                continuity,
                samples: pcm?.length ?? null,
                rawDiscarded: rawCapture?.discardedFrames ?? null,
                missingPcm: missingPcm ?? null,
              });
            }
            return origApply(graph, effect);
          };
          const origStage = captureRecoveryStore.stagePublication.bind(captureRecoveryStore);
          captureRecoveryStore.stagePublication = (intent) => {
            window.__staged_turns.push({
              id: intent.id,
              capture_mode: intent.captureMode ?? null,
              samples: intent.pcm?.length ?? 0,
            });
            return origStage(intent);
          };
        }""")
        # Mute spoken reply playback so consecutive test turns do not barge into TTS audio.
        page.locator("#speaker").click()
        page.wait_for_function("() => speakerOverride === false", timeout=10_000)
        # Warm the microphone while the conversation still has no stored turns.
        page.evaluate(
            "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"
        )
        page.wait_for_function(
            "() => Transport.state === 'connected' && channel?.readyState === 'open' "
            "&& Boolean(openSessionId)",
            timeout=60_000,
        )
        page.evaluate("() => startVoiceInput()")
        page.wait_for_function(
            "() => Boolean(micTrack && micTrack.readyState === 'live' "
            "&& captureGraph && captureSource !== null && voiceCaptureWasLive)",
            timeout=30_000,
        )

    def tick(self, milliseconds: int = 200) -> None:
        self.page.wait_for_timeout(milliseconds)

    def wait_not_speaking(self, timeout_ms: int = 20_000) -> None:
        self.page.wait_for_function(
            "() => document.getElementById('avatar-frame')?.dataset.presence !== 'speaking'",
            timeout=timeout_ms,
        )

    def play_phrase(self, phrase: str) -> None:
        encoded = base64.b64encode((_AUDIO / PHRASES[phrase][0]).read_bytes()).decode()
        self.page.evaluate("(encoded) => window.__say(encoded)", encoded)

    def enter_hands_free(self) -> None:
        self.wait_not_speaking()
        self.page.locator("#hands-free").click()
        expect(self.page.locator("#focus-mode")).to_be_visible(timeout=10_000)
        self.page.wait_for_function("() => window.__vad_ready === true", timeout=30_000)

    def exit_hands_free(self) -> None:
        self.page.locator("#focus-exit").click()
        expect(self.page.locator("#focus-mode")).to_be_hidden(timeout=10_000)

    def say(self, phrase: str, *, live_frames: dict[stream_wire.TurnKey, bytearray] | None = None) -> None:
        self.wait_not_speaking()
        # Linux Playwright WPE WebKit crashes WPEWebProcess on synthetic mouse.up() after
        # setPointerCapture(); narrow the Space workaround to Linux so macOS WebKit keeps pointer hold.
        use_keyboard = sys.platform == "linux" and self.engine == "webkit"
        if use_keyboard:
            self.page.locator("#mic").focus()
            self.page.keyboard.down(" ")
        else:
            box = self.page.locator("#mic").bounding_box()
            assert box is not None
            self.page.mouse.move(
                box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            )
            self.page.mouse.down()
        self.page.wait_for_function(
            "() => Turn.state === 'capturing' && micTrack?.readyState === 'live'",
            timeout=20_000,
        )
        self.tick(300)
        self.play_phrase(phrase)
        self.tick(400)
        if live_frames is not None:
            assert live_frames, "No microphone frames reached the socket before release"
        if use_keyboard:
            self.page.keyboard.up(" ")
        else:
            self.page.mouse.up()

    def rows(self) -> list[tuple[str, str]]:
        return [
            (row[0], row[1])
            for row in cast(
                "list[list[str]]",
                self.page.evaluate(
                    """() => [...document.querySelectorAll('#chat > .msg')].map(row => [
                        row.classList.contains('user') ? 'user' : 'assistant', row.textContent])"""
                ),
            )
        ]

    def wait_answered(self, phrase: str) -> None:
        deadline = time.monotonic() + _ANSWERED_WITHIN_S
        while not any(
            kind == "assistant" and phrase in _named(text) for kind, text in self.rows()
        ):
            assert time.monotonic() < deadline, (
                f"{phrase!r} was never answered: {self.rows()}\n"
                + "\n".join(self.console[-60:])
            )
            self.tick()
        self.wait_not_speaking()

    def frames(self) -> list[dict[str, Any]]:
        return cast("list[dict[str, Any]]", self.page.evaluate("() => window.__frames"))

    def dc_turns(self) -> dict[str, dict[str, Any]]:
        return cast(
            "dict[str, dict[str, Any]]", self.page.evaluate("() => window.__dc_turns")
        )

    def dc_acks(self) -> list[dict[str, Any]]:
        return cast(
            "list[dict[str, Any]]", self.page.evaluate("() => window.__dc_acks")
        )


def _invited_account_root(server: OutageServer) -> Path:
    data_root = server.data / "data"
    catalog = Catalog(data_root)
    accounts = [row.id for row in catalog.accounts()]
    assert len(accounts) == 1, accounts
    return catalog.active_account_root(accounts[0]) or data_root


def _assert_quiet_and_ordered_transcript(
    session: _ParitySession, phrases: list[str]
) -> None:
    session.tick(1500)
    told: list[dict[str, object]] = []
    most_user_rows = 0
    previous_order: list[tuple[str, str]] = []
    faults: list[str] = []

    for frame in session.frames():
        buttons = [button for row in frame["chat"] for button in row["buttons"]]
        notices = {
            name: value
            for name, value in (
                ("banner", frame["banner"]),
                (
                    "turn",
                    frame["turn"] if frame["turn"] != "Starting microphone…" else "",
                ),
                ("microphone", frame["microphone"]),
                ("toast", frame["toast"]),
                ("buttons", buttons),
                (
                    "words",
                    [
                        row["text"]
                        for row in frame["chat"]
                        if row["text"].startswith("Voice message")
                    ],
                ),
            )
            if value
        }
        if notices:
            told.append({"at": frame["at"], **notices})

        user_items: list[str] = []
        for row in frame["chat"]:
            if row["kind"] == "user":
                user_items += _named(row["text"]) or ["..."]
        known_users = [name for name in user_items if name != "..."]
        if len(user_items) < most_user_rows:
            faults.append(
                f"user count shrank from {most_user_rows} to {len(user_items)}"
            )
        most_user_rows = max(most_user_rows, len(user_items))
        if len(set(known_users)) != len(known_users):
            faults.append(f"duplicate user phrase: {known_users}")
        if known_users != sorted(known_users, key=phrases.index):
            faults.append(f"user phrases out of order: {known_users}")

        order = [
            (row["kind"], name) for row in frame["chat"] for name in _named(row["text"])
        ]
        if [item for item in previous_order if item in order] != [
            item for item in order if item in previous_order
        ]:
            faults.append(f"transcript reordered from {previous_order} to {order}")
        previous_order = order

    assert not told, (
        f"unexpected failure notice during self-repaired parity flow: {told[:4]}"
    )
    assert not faults, f"transcript moved or duplicated: {faults[:6]}"

    rows = session.rows()
    said = [name for kind, text in rows if kind == "user" for name in _named(text)]
    answered = [
        name for kind, text in rows if kind == "assistant" for name in _named(text)
    ]
    assert said == phrases, f"spoken {phrases}, on screen {rows}"
    assert answered == phrases, f"expected ordered replies {phrases}, on screen {rows}"


def _assert_dc_pcm_fallback(
    turn_id: str,
    session_id: str,
    expected_sha256: str,
    expected_capture_mode: str,
    dc_turns: dict[str, dict[str, Any]],
    dc_acks: list[dict[str, Any]],
) -> None:
    assert turn_id in dc_turns, (turn_id, list(dc_turns))
    events = cast("list[dict[str, Any]]", dc_turns[turn_id]["events"])
    chunks = cast("list[dict[str, Any]]", dc_turns[turn_id]["chunks"])
    phases = [event["phase"] for event in events]
    assert phases == ["begin"] + ["chunk"] * len(chunks) + ["end"], (turn_id, phases)
    assert events[0]["seq"] == 0, (turn_id, events[0])
    assert events[0]["capture_mode"] == expected_capture_mode, (turn_id, events[0])
    assert chunks, (turn_id, "expected non-empty DataChannel PCM chunks")
    expected_seqs = list(range(1, len(chunks) + 1))
    assert [c["seq"] for c in chunks] == expected_seqs, (turn_id, chunks)
    assert all(cast(int, c["pcm_bytes"]) > 0 for c in chunks), (turn_id, chunks)
    wire_pcm = b"".join(base64.b64decode(cast(str, c["pcm_b64"])) for c in chunks)
    assert hashlib.sha256(wire_pcm).hexdigest() == expected_sha256, (
        turn_id,
        expected_sha256,
    )
    end = events[-1]
    assert end["posted"] is False, (turn_id, end)
    assert end["seq"] == len(chunks) + 1, (turn_id, end, len(chunks))
    matching_acks = [
        ack
        for ack in dc_acks
        if ack["turn_id"] == turn_id
        and ack["status"] == "accepted"
        and ack["acceptance"] == "durable_audio"
        and ack["session_id"] == session_id
    ]
    assert matching_acks, (turn_id, session_id, dc_acks)


def _assert_ws_stream_turn(
    turn_id: str,
    session_id: str,
    expected_sha256: str,
    expected_capture_mode: str,
    ws_sent_text: list[stream_wire.Message],
    ws_sent_binary: dict[stream_wire.TurnKey, bytearray],
    ws_recv_text: list[stream_wire.Message],
    dc_turns: dict[str, dict[str, Any]],
) -> None:
    begins = [
        msg
        for msg in ws_sent_text
        if msg.get("type") == "turn_begin"
        and msg.get("turn_id") == turn_id
        and msg.get("session_id") == session_id
    ]
    assert begins, (turn_id, ws_sent_text)
    assert begins[0].get("capture_mode") == expected_capture_mode, (turn_id, begins[0])
    slot = begins[0].get("slot")
    assert isinstance(slot, int)
    ends = [
        msg
        for msg in ws_sent_text
        if msg.get("type") == "turn_end" and msg.get("turn_id") == turn_id
    ]
    assert ends, (turn_id, ws_sent_text)
    assert ends[-1].get("sha256") == expected_sha256, (
        turn_id,
        ends[-1],
        expected_sha256,
    )
    first_sample = ends[-1].get("first_sample")
    end_sample = ends[-1].get("end_sample")
    assert isinstance(first_sample, int)
    assert isinstance(end_sample, int)
    assert end_sample > first_sample
    assert (session_id, turn_id) in ws_sent_binary, (turn_id, slot, ws_sent_binary)
    ws_acks = [
        msg
        for msg in ws_recv_text
        if msg.get("type") == "audio_turn_ack"
        and msg.get("turn_id") == turn_id
        and msg.get("status") == "accepted"
        and msg.get("acceptance") == "durable_audio"
        and msg.get("session_id") == session_id
    ]
    assert ws_acks, (turn_id, ws_recv_text)
    assert dc_turns.get(turn_id, {}).get("chunks", []) == [], (turn_id, dc_turns)


def _launch_parity_browser(kind: BrowserType) -> Browser:
    if kind.name == "chromium":
        return kind.launch(
            args=[
                "--autoplay-policy=no-user-gesture-required",
                "--disable-dev-shm-usage",
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                "--disable-audio-output",
                "--disable-features=AudioServiceOutOfProcess",
            ]
        )
    return _launch(kind)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize(("stream", "first_mode", "fault"), [
    pytest.param("0", "manual", "", id="0"),
    pytest.param("1", "manual", "", id="1"),
    pytest.param("1", "hands_free", "", id="1-hands-free"),
    pytest.param("1", "manual", "pcm", id="1-drop-manual"),
    pytest.param("1", "hands_free", "pcm", id="1-drop-hands-free"),
    pytest.param("1", "manual", "ack", id="1-lost-ack"),
])
def test_authenticated_real_transport_voice_parity(
    playwright: Playwright,
    engine: str,
    stream: str,
    first_mode: str,
    fault: str,
) -> None:
    """Verify authenticated HTTPS/WSS/WebRTC + HTTP/WS/DC delivery including hands-free -> manual handoff."""
    with ExitStack() as cleanup:
        tls_dir = Path(tempfile.mkdtemp(prefix="parity-tls-", dir="/tmp"))  # noqa: S108
        cleanup.callback(shutil.rmtree, tls_dir, ignore_errors=True)
        proxy = _LocalTlsProxy(tls_dir)
        cleanup.callback(proxy.close)
        origin = f"https://localhost:{proxy.port}"
        server = OutageServer(
            workers=1,
            extra_env={
                # Match staging. Smart Turn's mel transform shares the host with the live microphone.
                "OPENBLAS_NUM_THREADS": "1",
                "THERAPY_AUTH": "required",
                "THERAPY_VOICE_STREAM_V2": stream,
                "THERAPY_PUBLIC_URL": origin,
            },
        )
        cleanup.callback(server.close)
        browser_type = (
            playwright.chromium if engine == "chromium" else playwright.webkit
        )
        browser = _launch_parity_browser(browser_type)
        cleanup.callback(browser.close)
        assert browser.browser_type.name == engine
        held_routes: list[Route] = []

        def abort_held_routes() -> None:
            for route in held_routes:
                try:
                    route.abort()
                except Exception:
                    pass

        cleanup.callback(abort_held_routes)
        proxy.start(server.port)
        server.start()
        context = browser.new_context(
            viewport={"width": 390, "height": 844},
            permissions=[] if engine == "webkit" else ["microphone"],
            ignore_https_errors=True,
            service_workers="block",
        )
        page = context.new_page()
        if fault:
            page.add_init_script(_DROP_SOCKET_JS.replace("FAULT", fault))

        http_posts: list[dict[str, object]] = []
        ws_stream_urls: list[str] = []
        ws_sent_text: list[stream_wire.Message] = []
        ws_sent_binary: dict[stream_wire.TurnKey, bytearray] = {}
        ws_slots: dict[tuple[WebSocket, int], stream_wire.TurnKey] = {}
        ws_recv_text: list[stream_wire.Message] = []
        ws_errors: list[str] = []
        hold_next_post = [False]
        fail_next_post = [False]

        def on_response(response: Response) -> None:
            if response.request.method != "POST":
                return
            parsed = urllib.parse.urlsplit(response.url)
            match = _VOICE_TURN_PATH.search(parsed.path)
            if not match:
                return
            query = urllib.parse.parse_qs(parsed.query)
            raw_body = response.request.post_data_buffer or b""
            http_posts.append(
                {
                    "status": response.status,
                    "session_id": match.group(1),
                    "turn_id": match.group(2),
                    "existing": query.get("existing", [""])[0],
                    "capture_mode": query.get("capture_mode", [""])[0],
                    "body_sha256": hashlib.sha256(raw_body).hexdigest(),
                    "body_len": len(raw_body),
                }
            )

        def on_websocket(ws: WebSocket) -> None:
            if "/api/voice/stream" not in ws.url:
                return
            ws_stream_urls.append(ws.url)

            def on_frame_sent(payload: str | bytes) -> None:
                try:
                    if isinstance(payload, bytes):
                        frame = stream_wire.decode_binary(payload)
                        if (owner := ws_slots.get((ws, frame.slot))) is not None:
                            ws_sent_binary.setdefault(owner, bytearray()).extend(frame.pcm)
                    else:
                        decoded = stream_wire.decode_text(payload)
                        if decoded is not None:
                            ws_sent_text.append(decoded)
                            if decoded["type"] in ("turn_begin", "turn_resume"):
                                key = (cast(str, decoded["session_id"]), cast(str, decoded["turn_id"]))
                                for binding, owner in list(ws_slots.items()):
                                    if owner == key:
                                        del ws_slots[binding]
                                ws_slots[ws, cast(int, decoded["slot"])] = key
                except Exception as exc:
                    ws_errors.append(f"sent:{exc!r}")

            def on_frame_received(payload: str | bytes) -> None:
                if isinstance(payload, bytes):
                    ws_errors.append(f"unexpected_server_binary:{len(payload)}")
                    return
                try:
                    decoded = stream_wire.decode_text(payload)
                    if decoded is not None:
                        ws_recv_text.append(decoded)
                        if decoded["type"] == "audio_turn_ack":
                            for binding, owner in list(ws_slots.items()):
                                if binding[0] is ws and owner[1] == decoded["turn_id"]:
                                    del ws_slots[binding]
                except Exception as exc:
                    ws_errors.append(f"recv:{exc!r}")

            ws.on("framesent", on_frame_sent)
            ws.on("framereceived", on_frame_received)

        def intercept_voice_post(route: Route, request: Request) -> None:
            if request.method == "POST":
                if hold_next_post[0]:
                    hold_next_post[0] = False
                    held_routes.append(route)
                    return
                if fail_next_post[0]:
                    fail_next_post[0] = False
                    route.fulfill(
                        status=503,
                        content_type="application/json",
                        body='{"detail":"forced"}',
                    )
                    return
            route.continue_()

        page.on("response", on_response)
        page.on("websocket", on_websocket)
        page.route("**/api/sessions/*/voice-turns/*", intercept_voice_post)

        session = _ParitySession(
            page, server, origin, invited_as=f"parity-{engine}-{stream}", engine=engine
        )

        if first_mode == "hands_free":
            session.enter_hands_free()
            session.play_phrase("before")
            assert ws_sent_binary
            assert not any(msg["type"] == "turn_end" for msg in ws_sent_text)
        else:
            session.say("before", live_frames=ws_sent_binary if stream == "1" else None)
        session.wait_answered("before")

        # Turn 2 (stored session, hands-free via real Silero VAD) -> Turn 3 (manual hold).
        if fault:
            assert page.evaluate("() => window.__dropped")
            if first_mode == "hands_free":
                session.exit_hands_free()
            session.tick(1000)
        elif first_mode != "hands_free":
            session.enter_hands_free()
        if not fault and stream == "0":
            # Hold Turn 2's hands-free POST in flight while switching to manual hold for Turn 3,
            # proving Turn 3 queues behind Turn 2 and preserves its own distinct PCM on 503 -> DC fallback.
            hold_next_post[0] = True
            session.play_phrase("during")
            deadline = time.monotonic() + 20.0
            while not held_routes:
                assert time.monotonic() < deadline, (
                    "hands-free Turn 2 POST never arrived",
                    http_posts,
                )
                session.tick(100)
            held_url = urllib.parse.urlsplit(held_routes[0].request.url)
            held_query = urllib.parse.parse_qs(held_url.query)
            assert held_query.get("existing") == ["1"], (
                "Turn 2 POST was not a live postReleasedTurn upload (e.g. retained draft)",
                held_routes[0].request.url,
                page.evaluate("() => window.__staged_turns"),
                page.evaluate("() => window.__parityDrafts"),
            )
            assert held_query.get("capture_mode") == ["hands_free"], held_routes[
                0
            ].request.url
            session.exit_hands_free()
            session.say("after")
            try:
                page.wait_for_function(
                    "() => window.__staged_turns.length === 3", timeout=15_000
                )
            except PlaywrightTimeoutError as exc:
                exc.add_note(
                    str(
                        page.evaluate(
                            "() => ({staged: window.__staged_turns, drafts: window.__parityDrafts})"
                        )
                    )
                )
                raise
            assert len(held_routes) == 1
            # Turn 3 must still be waiting behind the in-flight hands-free Turn 2 POST.
            held_turn_id = _VOICE_TURN_PATH.search(held_url.path)
            assert held_turn_id is not None
            assert not any(
                p["turn_id"] != held_turn_id.group(2) and p["capture_mode"] == "manual"
                for p in http_posts[1:]
            ), http_posts
            # Release Turn 2 to hit real HTTP 202 and force Turn 3's POST to 503 -> DC PCM fallback.
            fail_next_post[0] = True
            held_routes.pop(0).continue_()
            session.wait_answered("during")
            session.wait_answered("after")
        elif not fault:
            # Under V2=1, Turn 2 (hands_free) and Turn 3 (manual) both stream over /api/voice/stream.
            session.play_phrase("during")
            session.wait_answered("during")
            session.exit_hands_free()
            session.say("after")
            session.wait_answered("after")

        expected_phrases = ["before"] if fault else ["before", "during", "after"]
        _assert_quiet_and_ordered_transcript(session, expected_phrases)

        account_root = _invited_account_root(server)
        store = MemoryStore(account_root)
        db = database_path(account_root)
        assert db.is_file(), db

        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            intakes = conn.execute(
                "SELECT client_turn_id, session_id, state, sample_count, sha256, assistant_turn_id "
                "FROM voice_intake ORDER BY session_ordinal"
            ).fetchall()
            assert len(intakes) == len(expected_phrases), (engine, stream, intakes)
            if fault:
                assert conn.execute("SELECT COUNT(*) FROM turns WHERE role = 'assistant'").fetchone() == (1,)

            turn_ids: list[str] = []
            session_ids: set[str] = set()
            intake_sha_by_turn: dict[str, str] = {}
            for (
                turn_id,
                session_id,
                state,
                sample_count,
                intake_sha256,
                assistant_turn_id,
            ), phrase in zip(intakes, expected_phrases, strict=True):
                assert isinstance(turn_id, str)
                assert turn_id
                assert isinstance(session_id, str)
                assert session_id
                assert state == "completed", (turn_id, state)
                assert isinstance(sample_count, int)
                assert sample_count > 0
                assert isinstance(intake_sha256, str)
                assert len(intake_sha256) == 64
                assert isinstance(assistant_turn_id, int)
                turn_ids.append(turn_id)
                session_ids.add(session_id)
                intake_sha_by_turn[turn_id] = intake_sha256

                user_row = conn.execute(
                    "SELECT id, text FROM turns "
                    "WHERE session_id = ? AND role = 'user' AND client_turn_id = ?",
                    (session_id, turn_id),
                ).fetchone()
                assert user_row is not None, (session_id, turn_id)
                user_turn_id = cast(int, user_row[0])
                user_text = cast(str, user_row[1])
                assert PHRASES[phrase][1] in user_text, (phrase, user_text)

                wav_path = store.turn_audio_path(session_id, user_turn_id)
                assert wav_path is not None
                assert wav_path.is_file(), wav_path
                with wave.open(str(wav_path), "rb") as archived:
                    assert archived.getnchannels() == 1
                    assert archived.getsampwidth() == 2
                    assert archived.getframerate() == 16_000
                    pcm_bytes = archived.readframes(archived.getnframes())
                assert len(pcm_bytes) == sample_count * 2, (
                    turn_id,
                    len(pcm_bytes),
                    sample_count,
                )
                assert hashlib.sha256(pcm_bytes).hexdigest() == intake_sha256, (
                    turn_id,
                    intake_sha256,
                )

                assistant_row = conn.execute(
                    "SELECT text FROM turns WHERE id = ? AND session_id = ? AND role = 'assistant'",
                    (assistant_turn_id, session_id),
                ).fetchone()
                assert assistant_row is not None, (session_id, assistant_turn_id)
                assert PHRASES[phrase][1] in cast(str, assistant_row[0]), (
                    phrase,
                    assistant_row,
                )

        assert len(set(turn_ids)) == len(expected_phrases), turn_ids
        assert len(set(intake_sha_by_turn.values())) == len(expected_phrases), intake_sha_by_turn
        assert len(session_ids) == 1, session_ids
        only_session_id = next(iter(session_ids))
        dc_turns = session.dc_turns()
        dc_acks = session.dc_acks()

        turn_1 = turn_ids[0]
        turn_1_posts = [p for p in http_posts if p["turn_id"] == turn_1]
        if fault:
            assert not ws_errors
            assert ws_sent_binary[only_session_id, turn_1]
            if fault == "pcm":
                assert [p["status"] for p in turn_1_posts] == [404], http_posts
                assert turn_1_posts[0]["existing"] == "1"
                assert turn_1_posts[0]["capture_mode"] == first_mode
                assert turn_1_posts[0]["body_sha256"] == intake_sha_by_turn[turn_1]
                _assert_dc_pcm_fallback(
                    turn_1, only_session_id, intake_sha_by_turn[turn_1], first_mode, dc_turns, dc_acks,
                )
            else:
                assert not http_posts
                assert any(m["type"] == "turn_resume" and m["turn_id"] == turn_1 for m in ws_sent_text)
                _assert_ws_stream_turn(
                    turn_1, only_session_id, intake_sha_by_turn[turn_1], first_mode,
                    ws_sent_text, ws_sent_binary, ws_recv_text, dc_turns,
                )
                assert [e["posted"] for e in dc_turns[turn_1]["events"] if e["phase"] == "end"] == [True]
            return

        _, turn_2, turn_3 = turn_ids
        turn_2_posts = [p for p in http_posts if p["turn_id"] == turn_2]
        turn_3_posts = [p for p in http_posts if p["turn_id"] == turn_3]
        if stream == "0":
            assert any(
                p["status"] == 404
                and p["session_id"] == only_session_id
                and p["existing"] == "1"
                and p["capture_mode"] == "manual"
                and p["body_sha256"] == intake_sha_by_turn[turn_1]
                for p in turn_1_posts
            ), (engine, stream, turn_1, http_posts)
            assert not any(p["status"] == 202 for p in turn_1_posts), (
                engine,
                stream,
                turn_1_posts,
            )
            _assert_dc_pcm_fallback(
                turn_1,
                only_session_id,
                intake_sha_by_turn[turn_1],
                "manual",
                dc_turns,
                dc_acks,
            )

            assert ws_stream_urls == [], (engine, ws_stream_urls)
            assert any(
                p["status"] == 202
                and p["session_id"] == only_session_id
                and p["existing"] == "1"
                and p["capture_mode"] == "hands_free"
                and p["body_sha256"] == intake_sha_by_turn[turn_2]
                for p in turn_2_posts
            ), (engine, turn_2, http_posts)
            assert turn_2 in dc_turns, (turn_2, dc_turns)
            assert dc_turns[turn_2]["chunks"] == [], (engine, turn_2, dc_turns[turn_2])
            posted_ends = [
                ev
                for ev in cast("list[dict[str, Any]]", dc_turns[turn_2]["events"])
                if ev["phase"] == "end" and ev["posted"] is True and ev["seq"] == 1
            ]
            assert posted_ends, (engine, turn_2, dc_turns[turn_2])

            assert any(
                p["status"] == 503
                and p["session_id"] == only_session_id
                and p["existing"] == "1"
                and p["capture_mode"] == "manual"
                and p["body_sha256"] == intake_sha_by_turn[turn_3]
                for p in turn_3_posts
            ), (engine, turn_3, http_posts)
            assert not any(p["status"] == 202 for p in turn_3_posts), (
                engine,
                turn_3_posts,
            )
            _assert_dc_pcm_fallback(
                turn_3,
                only_session_id,
                intake_sha_by_turn[turn_3],
                "manual",
                dc_turns,
                dc_acks,
            )
        else:
            assert ws_errors == [], (engine, ws_errors)
            assert ws_stream_urls, (
                engine,
                "expected /api/voice/stream WebSocket under V2=1",
            )
            assert turn_1_posts == [], (
                engine, turn_1_posts, page.evaluate("() => [window.__parityDrafts, window.__staged_turns]"),
                [msg for msg in ws_sent_text if msg.get("turn_id") == turn_1 and msg["type"] == "turn_end"],
                [msg for msg in ws_recv_text if msg.get("turn_id") == turn_1 and msg["type"] == "audio_turn_ack"],
                session.console[-15:],
            )
            _assert_ws_stream_turn(
                turn_1, only_session_id, intake_sha_by_turn[turn_1], first_mode,
                ws_sent_text, ws_sent_binary, ws_recv_text, dc_turns,
            )
            # Scribe can reuse only the complete, untrimmed recording.
            wire_pcm = ws_sent_binary[only_session_id, turn_1]
            assert hashlib.sha256(wire_pcm).hexdigest() == intake_sha_by_turn[turn_1]
            assert store.session_lease(only_session_id) > 0
            assert turn_2_posts == [], (
                engine,
                "V2=1 hands-free turn must use WS",
                turn_2_posts,
                page.evaluate("() => window.__parityDrafts"),
            )
            assert turn_3_posts == [], (
                engine,
                "V2=1 manual turn must use WS",
                turn_3_posts,
                page.evaluate("() => window.__parityDrafts"),
            )
            _assert_ws_stream_turn(
                turn_2,
                only_session_id,
                intake_sha_by_turn[turn_2],
                "hands_free",
                ws_sent_text,
                ws_sent_binary,
                ws_recv_text,
                dc_turns,
            )
            _assert_ws_stream_turn(
                turn_3,
                only_session_id,
                intake_sha_by_turn[turn_3],
                "manual",
                ws_sent_text,
                ws_sent_binary,
                ws_recv_text,
                dc_turns,
            )
